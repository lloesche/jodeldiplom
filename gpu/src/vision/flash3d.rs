//! Flash3D (MIT) on the GPU: a picture and its metric depth (UniDepth's)
//! as two layers of 3D Gaussians, one a pixel each.
//!
//! The network as its authors' code runs it: the picture and its depth
//! (over 20) through a ResNet-50 (its batch norms folded into the
//! convolutions; the stem's output kept before its norm), then three
//! decoders of the same shape (a reflection-padded 3 × 3 convolution with
//! ELU, a nearest doubling, the encoder's level beside it, another such
//! convolution; five times): one for the second layer's depth behind the
//! first, one each for the two layers' 23 Gaussian channels. What those
//! channels mean, and where each Gaussian sits, is worked out on the CPU
//! ([`gaussians`]).

use jodel_tensors::{Tensors, TorchFile};

use super::camera::Camera;
use super::net::{Io, Net, SizedNet};
use super::ops::{ConvW, Img, Plan, ADD, ELU, REFLECT, RELU};
use super::{Named, Packer};
use crate::engine::OnDevice;
use crate::Footprint;

/// The tensor names' prefix.
const PRE: &str = "model.models.unidepth_extended.";
/// The encoder's levels' channels.
const ENC: [usize; 5] = [64, 256, 512, 1024, 2048];
/// The decoders' channels at each level.
const GAUSS: [usize; 5] = [32, 32, 64, 128, 256];
const DEPTH: [usize; 5] = [16, 32, 64, 128, 256];
/// A Gaussian's channels.
pub const CHANNELS: usize = 23;
/// The ResNet-50's blocks per layer.
const BLOCKS: [usize; 4] = [3, 4, 6, 3];

/// A convolution's weight and bias with the batch norm `bn` after it
/// folded in, under `name`.
fn conv_bn(
    t: &dyn Tensors,
    w: &mut Named,
    (conv, bn): (&str, &str),
    (ins, outs, k): (usize, usize, usize),
    bias: bool,
) -> Result<(), String> {
    let mut weight = t.get(&format!("{conv}.weight"), &[outs, ins, k, k])?;
    let mut b = if bias {
        t.get(&format!("{conv}.bias"), &[outs])?
    } else {
        vec![0.0; outs]
    };
    let g = t.get(&format!("{bn}.weight"), &[outs])?;
    let beta = t.get(&format!("{bn}.bias"), &[outs])?;
    let mean = t.get(&format!("{bn}.running_mean"), &[outs])?;
    let var = t.get(&format!("{bn}.running_var"), &[outs])?;
    let per = ins * k * k;
    for o in 0..outs {
        let s = g[o] / (var[o] + 1e-5).sqrt();
        for v in &mut weight[o * per..(o + 1) * per] {
            *v *= s;
        }
        b[o] = (b[o] - mean[o]) * s + beta[o];
    }
    let at = w.packer.conv(&weight, outs, ins, k);
    w.name(&format!("{conv}.weight"), at);
    w.put(&format!("{conv}.bias"), &b);
    Ok(())
}

/// A decoder's weights (`name.decoder.N.conv.conv`, N = 2·(4 − i) + j).
fn decoder_weights(
    t: &dyn Tensors,
    w: &mut Named,
    name: &str,
    ch: &[usize; 5],
) -> Result<(), String> {
    for i in (0..5).rev() {
        let first_in = if i == 4 { ENC[4] } else { ch[i + 1] };
        let second_in = ch[i] + if i > 0 { ENC[i - 1] } else { 0 };
        for (j, ins) in [first_in, second_in].into_iter().enumerate() {
            let n = format!("{name}.decoder.{}.conv.conv", 2 * (4 - i) + j);
            w.conv(t, &n, (ins, ch[i], 3), true)?;
        }
    }
    Ok(())
}

/// The checkpoint's tensors this port uses, read and packed.
fn read(t: &dyn Tensors) -> Result<Named, String> {
    let mut w = Named::default();
    let e = |n: &str| format!("{PRE}encoder.encoder.{n}");
    // The stem twice: as it is (its output is the first level) and with
    // its norm folded in (on the way on).
    w.conv(t, &e("conv1"), (4, 64, 7), true)?;
    let mut folded = Named::default();
    conv_bn(t, &mut folded, (&e("conv1"), &e("bn1")), (4, 64, 7), true)?;
    w.put("stem.weight", &folded.packer.data[..64 * 4 * 49]);
    w.put("stem.bias", &folded.packer.data[64 * 4 * 49..]);
    let mut ins = 64;
    for (l, &blocks) in BLOCKS.iter().enumerate() {
        let planes = 64 << l;
        for b in 0..blocks {
            let n = |s: &str| e(&format!("layer{}.{b}.{s}", l + 1));
            conv_bn(t, &mut w, (&n("conv1"), &n("bn1")), (ins, planes, 1), false)?;
            conv_bn(
                t,
                &mut w,
                (&n("conv2"), &n("bn2")),
                (planes, planes, 3),
                false,
            )?;
            conv_bn(
                t,
                &mut w,
                (&n("conv3"), &n("bn3")),
                (planes, 4 * planes, 1),
                false,
            )?;
            if b == 0 {
                conv_bn(
                    t,
                    &mut w,
                    (&n("downsample.0"), &n("downsample.1")),
                    (ins, 4 * planes, 1),
                    false,
                )?;
            }
            ins = 4 * planes;
        }
    }
    let depth = format!("{PRE}models.depth");
    decoder_weights(t, &mut w, &depth, &DEPTH)?;
    w.conv(
        t,
        &format!("{depth}.decoder.10.conv"),
        (DEPTH[0], 1, 3),
        true,
    )?;
    for g in 0..2 {
        let gauss = format!("{PRE}models.gauss_decoder_{g}");
        decoder_weights(t, &mut w, &gauss, &GAUSS)?;
        w.conv(t, &format!("{gauss}.out"), (GAUSS[0], CHANNELS, 1), true)?;
    }
    Ok(w)
}

/// The plan for a `width × height` input (both multiples of 32: the
/// picture and its depth, four channels normalised); its output the depth
/// decoder's raw output, then the two Gaussian decoders' (each a pixel's
/// channels side by side), and with `levels` the encoder's levels instead.
fn plan(w: &Named, (width, height): (usize, usize), levels: bool) -> (Plan, Io) {
    let mut p = Plan::new();
    let input = p.buffer(width * height * 4);
    let x = Img::new(input, 1, height, width, 4);
    let (h2, w2) = (height / 2, width / 2);
    let size = |l: usize| (height >> (l + 1), width >> (l + 1));
    let f: [Img; 5] = std::array::from_fn(|l| {
        let (h, wd) = size(l);
        Img::new(p.buffer(h * wd * ENC[l]), 1, h, wd, ENC[l])
    });
    let e = |n: &str| format!("{PRE}encoder.encoder.{n}");
    let cw = |name: &str, (ins, outs, k): (usize, usize, usize), stride: usize| ConvW {
        at: w.at(&format!("{name}.weight")),
        bias: Some(w.at(&format!("{name}.bias"))),
        cin: ins,
        cout: outs,
        k,
        stride,
        pad: k / 2,
        up: 1,
    };
    p.conv(x, &cw(&e("conv1"), (4, 64, 7), 2), f[0], 0);
    let stem = Img::new(p.buffer(h2 * w2 * 64), 1, h2, w2, 64);
    p.conv(x, &cw("stem", (4, 64, 7), 2), stem, RELU);
    let (h4, w4) = size(1);
    // Two buffers the blocks take turns in, and two for inside a block.
    let most = h4 * w4 * 256;
    let turns = [p.buffer(most), p.buffer(most)];
    let (a, b) = (p.buffer(most), p.buffer(most));
    let mut cur = Img::new(turns[0], 1, h4, w4, 64);
    p.maxpool(stem, cur);
    let mut turn = 1;
    let mut ins = 64;
    for (l, &blocks) in BLOCKS.iter().enumerate() {
        let planes = 64 << l;
        for blk in 0..blocks {
            let n = |s: &str| e(&format!("layer{}.{blk}.{s}", l + 1));
            let stride = if blk == 0 && l > 0 { 2 } else { 1 };
            let (oh, ow) = ((cur.h - 1) / stride + 1, (cur.w - 1) / stride + 1);
            let out = if blk == blocks - 1 {
                f[l + 1]
            } else {
                let o = Img::new(turns[turn], 1, oh, ow, 4 * planes);
                turn = 1 - turn;
                o
            };
            let t1 = Img::new(a, 1, cur.h, cur.w, planes);
            p.conv(cur, &cw(&n("conv1"), (ins, planes, 1), 1), t1, RELU);
            let t2 = Img::new(b, 1, oh, ow, planes);
            p.conv(t1, &cw(&n("conv2"), (planes, planes, 3), stride), t2, RELU);
            if blk == 0 {
                p.conv(
                    cur,
                    &cw(&n("downsample.0"), (ins, 4 * planes, 1), stride),
                    out,
                    0,
                );
            } else {
                p.copy_img(cur, out, false);
            }
            p.conv(
                t2,
                &cw(&n("conv3"), (planes, 4 * planes, 1), 1),
                out,
                ADD | RELU,
            );
            cur = out;
            ins = 4 * planes;
        }
    }
    if levels {
        let total: usize = f.iter().map(|l| l.pixels() * l.c).sum();
        let all = p.buffer(total);
        let mut at = 0;
        for l in f {
            p.copy_img(
                l,
                Img {
                    off: at,
                    ..Img::new(all, 1, l.h, l.w, l.c)
                },
                false,
            );
            at += l.pixels() * l.c;
        }
        let io = Io {
            input,
            output: all,
            count: total,
        };
        return (p, io);
    }

    let full = width * height;
    let output = p.buffer(full * (1 + 2 * CHANNELS));
    // The decoders' buffers: a block's output, and the doubled input
    // with its level beside it.
    let most = (full * GAUSS[0]).max(h2 * w2 * (GAUSS[1] + ENC[0]));
    let (y, cat) = (p.buffer(most), p.buffer(most));
    let half = p.buffer(h2 * w2 * GAUSS[0]);
    let decoders = [
        (format!("{PRE}models.depth"), DEPTH, 0),
        (format!("{PRE}models.gauss_decoder_0"), GAUSS, full),
        (
            format!("{PRE}models.gauss_decoder_1"),
            GAUSS,
            full * (1 + CHANNELS),
        ),
    ];
    for (name, ch, out_at) in &decoders {
        let mut x = f[4];
        for i in (0..5).rev() {
            let block = |j: usize| format!("{name}.decoder.{}.conv.conv", 2 * (4 - i) + j);
            let first = Img::new(half, 1, x.h, x.w, ch[i]);
            p.conv(x, &cw(&block(0), (x.c, ch[i], 3), 1), first, REFLECT | ELU);
            let skip = if i > 0 { ENC[i - 1] } else { 0 };
            let doubled = Img::new(cat, 1, 2 * x.h, 2 * x.w, ch[i] + skip);
            for dy in 0..2 {
                p.copy(
                    [x.h, x.w, 2, ch[i]],
                    (half, 0, [x.w * ch[i], ch[i], 0]),
                    (
                        cat,
                        dy * doubled.w * doubled.c,
                        [2 * doubled.w * doubled.c, 2 * doubled.c, doubled.c],
                    ),
                    false,
                );
            }
            if i > 0 {
                p.copy_img(
                    f[i - 1],
                    Img {
                        off: ch[i],
                        c: skip,
                        ..doubled
                    },
                    false,
                );
            }
            let second = Img::new(y, 1, doubled.h, doubled.w, ch[i]);
            p.conv(
                doubled,
                &cw(&block(1), (doubled.c, ch[i], 3), 1),
                second,
                REFLECT | ELU,
            );
            x = second;
        }
        let (outs, head, flags) = if *out_at == 0 {
            (1, format!("{name}.decoder.10.conv"), REFLECT)
        } else {
            (CHANNELS, format!("{name}.out"), 0)
        };
        let out = Img {
            off: *out_at,
            ..Img::new(output, 1, height, width, outs)
        };
        let k = if outs == 1 { 3 } else { 1 };
        p.conv(x, &cw(&head, (ch[0], outs, k), 1), out, flags);
    }
    let io = Io {
        input,
        output,
        count: full * (1 + 2 * CHANNELS),
    };
    (p, io)
}

/// Gaussians, as Flash3D's outputs mean them: two layers over a
/// `width × height` grid, layer-major, each layer's in rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Gaussians {
    pub width: usize,
    pub height: usize,
    /// The two layers' depths (metres along the camera's axis).
    pub depths: [Vec<f32>; 2],
    /// Centres in the camera's frame (x right, y down, z forward).
    pub means: Vec<[f32; 3]>,
    pub opacity: Vec<f32>,
    /// Standard deviations along the Gaussian's axes.
    pub scales: Vec<[f32; 3]>,
    /// Unit quaternions (w, x, y, z).
    pub rotations: Vec<[f32; 4]>,
    /// Spherical harmonics to degree 1: the constant term's red, green,
    /// blue, then the coefficients k = 1, 2, 3 each red, green, blue.
    pub colours: Vec<[f32; 12]>,
}

/// The Gaussians from a run's output ([`GpuFlash3d::raw`]) over a
/// `width × height` grid seen by `camera`, the first layer's depth `d0`.
pub fn gaussians(
    raw: &[f32],
    d0: &[f32],
    (width, height): (usize, usize),
    camera: &Camera,
) -> Gaussians {
    let full = width * height;
    assert_eq!((raw.len(), d0.len()), (full * (1 + 2 * CHANNELS), full));
    let d1: Vec<f32> = d0
        .iter()
        .zip(&raw[..full])
        .map(|(d, r)| d + r.clamp(-10.0, 6.0).exp())
        .collect();
    let n = 2 * full;
    let mut g = Gaussians {
        width,
        height,
        depths: [d0.to_vec(), d1],
        means: Vec::with_capacity(n),
        opacity: Vec::with_capacity(n),
        scales: Vec::with_capacity(n),
        rotations: Vec::with_capacity(n),
        colours: Vec::with_capacity(n),
    };
    for layer in 0..2 {
        let channels = &raw[full * (1 + layer * CHANNELS)..full * (1 + (layer + 1) * CHANNELS)];
        for (i, c) in channels.as_chunks::<CHANNELS>().0.iter().enumerate() {
            let (u, v) = ((i % width) as f32 + 0.5, (i / width) as f32 + 0.5);
            let d = g.depths[layer][i];
            let ray = [
                (u - camera.cx) / camera.fx,
                (v - camera.cy) / camera.fy,
                1.0,
            ];
            g.means.push(std::array::from_fn(|k| d * ray[k] + c[k]));
            g.opacity.push(1.0 / (1.0 + (-c[3]).exp()));
            g.scales.push(std::array::from_fn(|k| {
                c[4 + k].clamp(-80.0, 80.0).exp() * 0.01
            }));
            let q = [c[7], c[8], c[9], c[10]];
            let norm = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            g.rotations.push(q.map(|v| v / norm));
            g.colours.push(std::array::from_fn(|k| c[11 + k]));
        }
    }
    g
}

/// Flash3D on the GPU.
pub struct GpuFlash3d {
    weights: Named,
    net: SizedNet<(usize, usize, bool)>,
}

/// The input's mean and spread (every channel alike).
const MEAN: f32 = 0.45;
const STD: f32 = 0.225;

/// The network's input: `picture` (`h × w` of three channels in 0..=1)
/// and its depth over 20 beside it, normalised.
pub fn input(picture: &[f32], depth: &[f32]) -> Vec<f32> {
    assert_eq!(picture.len(), depth.len() * 3);
    picture
        .as_chunks::<3>()
        .0
        .iter()
        .zip(depth)
        .flat_map(|(rgb, d)| [rgb[0], rgb[1], rgb[2], d / 20.0].map(|v| (v - MEAN) / STD))
        .collect()
}

impl GpuFlash3d {
    /// What the model takes on the GPU for a `width × height` input, from
    /// the shapes in its checkpoint (`model_re10k_v2.pth`, not read).
    pub fn footprint(
        checkpoint: &TorchFile,
        (width, height): (usize, usize),
    ) -> Result<Footprint, String> {
        let weights: usize = checkpoint
            .names()
            .filter(|n| n.starts_with(PRE) && !n.contains("num_batches"))
            .filter_map(|n| checkpoint.shape(n))
            .map(|s| s.iter().product::<usize>())
            .sum();
        let (plan, io) = plan(&Named::stand_in(), (width, height), false);
        let planned: usize = plan.sizes.iter().sum::<usize>() + io.count;
        Ok(Footprint {
            resident: (weights * 4) as u64,
            working: ((planned + weights) * 4) as u64,
        })
    }

    /// The model from its checkpoint (`model_re10k_v2.pth`), its weights on
    /// the GPU (planned when it first runs).
    pub fn new(checkpoint: &dyn Tensors) -> Result<GpuFlash3d, String> {
        let mut weights = read(checkpoint)?;
        let values = weights.take_values();
        let net = Net::new("jodel-gpu flash3d", &values, 0)?;
        Ok(GpuFlash3d {
            weights,
            net: SizedNet::new("splat model", net),
        })
    }

    /// The bytes its weights take on the GPU, and its working buffers while
    /// it runs (the last plan's).
    pub fn gpu_sizes(&self) -> (u64, u64) {
        self.net.sizes()
    }

    /// Lets the plan's buffers go until it runs again (the weights stay).
    pub fn release(&self) {
        self.net.release();
    }

    /// A run on `input` ([`input`], `width × height`, both multiples of
    /// 32): the decoders' raw outputs, or with `levels` the encoder's.
    pub fn raw(
        &self,
        input: &[f32],
        (width, height): (usize, usize),
        levels: bool,
    ) -> Result<Vec<f32>, String> {
        if input.len() != width * height * 4
            || !width.is_multiple_of(32)
            || !height.is_multiple_of(32)
        {
            return Err(format!(
                "an input of {} values for {width} × {height}",
                input.len()
            ));
        }
        let planned = |_: &mut Packer| plan(&self.weights, (width, height), levels);
        self.net.run((width, height, levels), planned, input)
    }
}

impl OnDevice for GpuFlash3d {
    fn lost(&self) -> bool {
        self.net.lost()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_fits_the_gpus_numbers() {
        for levels in [true, false] {
            let (p, io) = plan(&Named::stand_in(), (896, 576), levels);
            assert!(p.sizes.iter().all(|&s| s * 4 < 1 << 31));
            assert!(p
                .ops
                .iter()
                .all(|op| op.params.iter().all(|&v| v < 1 << 32)));
            assert_eq!(p.sizes[io.input], 896 * 576 * 4);
        }
    }

    #[test]
    fn a_gaussian_sits_on_its_pixels_ray_at_its_depth() {
        let (w, h) = (2, 1);
        let mut raw = vec![0.0f32; w * h * (1 + 2 * CHANNELS)];
        raw[0] = 0.0; // the second layer one metre behind (e^0)
                      // Layer 0, pixel 1: offset (0.1, 0, 0), opacity 0.5, rotation w.
        let at = w * h + CHANNELS;
        raw[at] = 0.1;
        raw[at + 7] = 2.0;
        let camera = Camera {
            fx: 2.0,
            fy: 2.0,
            cx: 1.0,
            cy: 0.5,
        };
        let g = gaussians(&raw, &[4.0, 4.0], (w, h), &camera);
        assert_eq!(g.means.len(), 4);
        // Pixel 1's centre is at u = 1.5: x = 4 · 0.5 / 2 + 0.1.
        assert!((g.means[1][0] - 1.1).abs() < 1e-6);
        assert_eq!(g.means[1][2], 4.0);
        assert_eq!(g.opacity[1], 0.5);
        assert_eq!(g.rotations[1], [1.0, 0.0, 0.0, 0.0]);
        assert!((g.scales[1][0] - 0.01).abs() < 1e-7);
        assert_eq!(g.depths[1][0], 5.0);
        assert_eq!(g.means[2][2], 5.0);
    }
}
