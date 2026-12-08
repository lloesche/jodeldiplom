//! UniDepth v1 ViT-L/14 (CC BY-NC 4.0) on the GPU: a picture's metric depth
//! seen through a camera it is told (Flash3D's first layer).
//!
//! The network as its authors' code runs it with the camera given, its
//! camera head left out (the rays come from the camera): the picture
//! fitted into 462 × 616 (`camera.rs` does that, and the rest on the CPU);
//! a DINOv2 ViT-L/14 (1024 wide, 24 layers of 16 heads), each layer's
//! patches plus its class token kept as the largest over four runs of
//! layers (the levels); then its depth decoder: the levels adapted to 512
//! wide as tokens to attend to, latents from the levels' channels side by
//! side, attention to the levels and then to the rays (their spherical
//! harmonics through a small MLP), three attention layers, and three
//! upsamplings (two ConvNeXt blocks and a bilinear doubling each) with
//! attention across each token's heads between them, a depth out of each.

use jodel_tensors::{Tensors, TorchFile};

use super::camera::{self, Camera, HARMONICS};
use super::depth::bicubic_positions;
use super::net::{counting, packing, Io, Net, SizedNet, UPLOAD_PIECE};
use super::ops::{Attend, Img, Land, Plan, ADD, GELU};
use super::prep::resize_aa;
use super::{vit, At, Named, Shapes, Sizing};
use crate::engine::OnDevice;
use crate::Footprint;
use crate::Precision;

const C: usize = 1024;
const HEADS: usize = 16;
const LAYERS: usize = 24;
const GRID: usize = 37;
/// The network's input.
pub const HEIGHT: usize = 462;
pub const WIDTH: usize = 616;
const ROWS: usize = HEIGHT / 14;
const COLS: usize = WIDTH / 14;
const PATCHES: usize = ROWS * COLS;
/// The layers each level is the largest over.
const LEVELS: [std::ops::Range<usize>; 4] = [0..5, 5..12, 12..18, 18..24];
/// The decoder's width.
const D: usize = 512;
/// The tensor names' prefixes.
const ENC: &str = "pixel_encoder.";
const DEC: &str = "pixel_decoder.";
const DL: &str = "pixel_decoder.depth_layer.";

/// The input's f32s: the picture (rows × columns × 3, normalised), then
/// the rays' harmonics at the patches' grid, twice and four times it.
pub const INPUT: usize = HEIGHT * WIDTH * 3 + HARMONICS * PATCHES * (1 + 4 + 16);
/// The output's: the three depths before their exponential, at twice,
/// four and eight times the patches' grid.
pub const OUTPUT: usize = PATCHES * (4 + 16 + 64);

/// Where the harmonics at `scale` times the patches' grid start.
fn harmonics_at(scale: usize) -> usize {
    let before: usize = [1, 2, 4]
        .iter()
        .take_while(|&&s| s < scale)
        .map(|s| s * s)
        .sum();
    HEIGHT * WIDTH * 3 + HARMONICS * PATCHES * before
}

/// The decoder's attention blocks: their names, widths, heads, and
/// whether they attend across a token's heads (UniDepth's "Nyström"
/// blocks, which at so few heads attend exactly that).
const BLOCKS_16: [&str; 3] = ["layers_16.0", "layers_16.1", "layers_16.2"];
const BLOCKS_8: [&str; 2] = ["layers_8.0", "layers_8.1"];
const BLOCKS_4: [&str; 1] = ["layers_4.0"];

/// The checkpoint's tensors this port uses, read and packed into `w` (or
/// counted: [`Named::counting`]), and the constants its one input size
/// needs.
fn read(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    let e = |n: &str| format!("{ENC}{n}");
    let cls = t.get(&e("cls_token"), &[1, 1, C])?;
    let pos = t.get(&e("pos_embed"), &[1, GRID * GRID + 1, C])?;
    let first: Vec<f32> = cls.iter().zip(&pos).map(|(a, b)| a + b).collect();
    w.put("first", &first);
    w.put("positions", &bicubic_positions(&pos, C, ROWS, COLS));
    w.conv(t, &e("patch_embed.proj"), (3, C, 14), true)?;
    for l in 0..LAYERS {
        vit::block_weights(t, &mut w, &e(&format!("blocks.{l}")), C)?;
    }
    for l in 0..4 {
        let a = format!("{DEC}input_adapter.input_adapters.{l}");
        w.vector(t, &format!("{a}.0.weight"), C)?;
        w.vector(t, &format!("{a}.0.bias"), C)?;
        w.linear(t, &format!("{a}.1"), (C, D), true, None)?;
    }
    w.put("context positions", &context_positions(t)?);
    // The levels' channels side by side through one linear layer: four,
    // a level's part of its weight each.
    let cat = format!("{DL}features_channel_cat");
    let whole = t.get(&format!("{cat}.weight"), &[D, 4 * D])?;
    for l in 0..4 {
        let part: Vec<f32> = (0..D)
            .flat_map(|o| whole[o * 4 * D + l * D..o * 4 * D + (l + 1) * D].to_vec())
            .collect();
        w.put_linear(&format!("{cat}.weight.{l}"), &part, D, D);
    }
    w.vector(t, &format!("{cat}.bias"), D)?;
    mlp_weights(t, &mut w, &format!("{DL}to_latents"), (D, 2 * D, D), None)?;
    for (s, out) in [(16, D), (8, D / 2), (4, D / 4)] {
        let name = format!("{DL}project_rays{s}");
        mlp_weights(t, &mut w, &name, (HARMONICS, 4 * HARMONICS, out), None)?;
    }
    for name in ["aggregate_16", "prompt_camera"].iter().chain(&BLOCKS_16) {
        block_weights(t, &mut w, &format!("{DL}{name}"), D)?;
    }
    for name in BLOCKS_8 {
        block_weights(t, &mut w, &format!("{DL}{name}"), D / 2)?;
    }
    for name in BLOCKS_4 {
        block_weights(t, &mut w, &format!("{DL}{name}"), D / 4)?;
    }
    for (s, dim) in [(8, D), (4, D / 2), (2, D / 4)] {
        let up = format!("{DL}up{s}");
        for c in 0..2 {
            let n = format!("{up}.convs.{c}");
            let dw = t.get(&format!("{n}.dwconv.weight"), &[dim, 1, 7, 7])?;
            let mut packed = vec![0.0f32; dw.len()];
            for ch in 0..dim {
                for k in 0..49 {
                    packed[k * dim + ch] = dw[ch * 49 + k];
                }
            }
            w.put(&format!("{n}.dwconv.weight"), &packed);
            w.vector(t, &format!("{n}.dwconv.bias"), dim)?;
            w.vector(t, &format!("{n}.norm.weight"), dim)?;
            w.vector(t, &format!("{n}.norm.bias"), dim)?;
            let gamma = t.get(&format!("{n}.gamma"), &[dim])?;
            w.linear(t, &format!("{n}.pwconv1"), (dim, 4 * dim), true, None)?;
            w.linear(
                t,
                &format!("{n}.pwconv2"),
                (4 * dim, dim),
                true,
                Some(&gamma),
            )?;
        }
        w.conv(t, &format!("{up}.up.0"), (dim, dim / 2, 1), true)?;
        w.conv(t, &format!("{up}.up.2"), (dim / 2, dim / 2, 3), true)?;
        w.conv(t, &format!("{DL}out{s}"), (dim / 2, 1, 3), true)?;
    }
    Ok(w)
}

/// An MLP's weights (`name.norm`, `.proj1`, `.proj2`; `ins`, its hidden
/// width, `outs`), its second layer scaled by `scale`.
fn mlp_weights(
    t: &dyn Tensors,
    w: &mut Named,
    name: &str,
    (ins, hidden, outs): (usize, usize, usize),
    scale: Option<&[f32]>,
) -> Result<(), String> {
    w.vector(t, &format!("{name}.norm.weight"), ins)?;
    w.vector(t, &format!("{name}.norm.bias"), ins)?;
    w.linear(t, &format!("{name}.proj1"), (ins, hidden), true, None)?;
    w.linear(t, &format!("{name}.proj2"), (hidden, outs), true, scale)
}

/// An attention block's weights (`dim` wide, its layer scales folded in).
fn block_weights(t: &dyn Tensors, w: &mut Named, name: &str, dim: usize) -> Result<(), String> {
    for norm in ["norm_attnx", "norm_attnctx"] {
        w.vector(t, &format!("{name}.{norm}.weight"), dim)?;
        w.vector(t, &format!("{name}.{norm}.bias"), dim)?;
    }
    w.linear(t, &format!("{name}.q"), (dim, dim), true, None)?;
    w.linear(t, &format!("{name}.kv"), (dim, 2 * dim), true, None)?;
    let ls1 = t.get(&format!("{name}.ls1.gamma"), &[dim])?;
    let ls2 = t.get(&format!("{name}.ls2.gamma"), &[dim])?;
    w.linear(t, &format!("{name}.out"), (dim, dim), true, Some(&ls1))?;
    mlp_weights(
        t,
        w,
        &format!("{name}.mlp"),
        (dim, 4 * dim, dim),
        Some(&ls2),
    )
}

/// The levels' tokens' positions (added to their keys): each patch's sine
/// position plus its level's embedding (the level embeddings through their
/// two layers and a LayerNorm).
fn context_positions(t: &dyn Tensors) -> Result<Vec<f32>, String> {
    let get = |n: &str, shape: &[usize]| t.get(&format!("{DEC}{n}"), shape);
    let embeds = get("level_embeds", &[4, D])?;
    let (w0, b0) = (
        get("level_embed_layer.0.weight", &[D, D])?,
        get("level_embed_layer.0.bias", &[D])?,
    );
    let (w2, b2) = (
        get("level_embed_layer.2.weight", &[D, D])?,
        get("level_embed_layer.2.bias", &[D])?,
    );
    let (g, b) = (
        get("level_embed_layer.3.weight", &[D])?,
        get("level_embed_layer.3.bias", &[D])?,
    );
    let linear = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f64> {
        (0..D)
            .map(|o| {
                let row = &w[o * D..(o + 1) * D];
                f64::from(b[o])
                    + row
                        .iter()
                        .zip(x)
                        .map(|(a, v)| f64::from(*a) * f64::from(*v))
                        .sum::<f64>()
            })
            .collect()
    };
    let sines = sine_positions((ROWS, COLS), D / 2);
    let mut out = Vec::with_capacity(4 * PATCHES * D);
    for level in embeds.as_chunks::<D>().0 {
        let h: Vec<f32> = linear(level, &w0, &b0)
            .into_iter()
            .map(|v| gelu(v) as f32)
            .collect();
        let y = linear(&h, &w2, &b2);
        let mean = y.iter().sum::<f64>() / D as f64;
        let var = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / D as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let embed: Vec<f32> = (0..D)
            .map(|c| ((y[c] - mean) * inv * f64::from(g[c]) + f64::from(b[c])) as f32)
            .collect();
        for token in sines.as_chunks::<D>().0 {
            out.extend(token.iter().zip(&embed).map(|(s, e)| s + e));
        }
    }
    Ok(out)
}

/// DETR's sine positions of an `h × w` grid, `2 · half` channels a token:
/// the row's (its sines and cosines interleaved) and then the column's,
/// each position normalised to (0, 2π].
fn sine_positions((h, w): (usize, usize), half: usize) -> Vec<f32> {
    let tau = std::f32::consts::TAU;
    let dims: Vec<f32> = (0..half)
        .map(|i| 10000f32.powf((2 * (i / 2)) as f32 / half as f32))
        .collect();
    let line = |at: usize, n: usize| -> Vec<f32> {
        let e = (at + 1) as f32 / (n as f32 + 1e-6) * tau;
        dims.iter()
            .enumerate()
            .map(|(i, d)| {
                let v = e / d;
                if i % 2 == 0 {
                    v.sin()
                } else {
                    v.cos()
                }
            })
            .collect()
    };
    let mut out = Vec::with_capacity(h * w * 2 * half);
    for y in 0..h {
        let row = line(y, h);
        for x in 0..w {
            out.extend_from_slice(&row);
            out.extend(line(x, w));
        }
    }
    out
}

/// GELU with the error function (as PyTorch's), the error function by
/// Abramowitz and Stegun's 7.1.26 (within 1.5e-7).
fn gelu(x: f64) -> f64 {
    let z = x / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = (1.0 - poly * (-z * z).exp()).copysign(z);
    0.5 * x * (1.0 + erf)
}

/// The decoder's working buffers.
struct Work {
    /// Tokens normed (and the ConvNeXt blocks' depthwise output).
    normed: usize,
    /// The context normed (and a doubling's input).
    context: usize,
    q: usize,
    kv: usize,
    attended: usize,
    hidden: usize,
}

/// `x` through an attention block (`name`): to itself, or to `ctx` (its
/// keys moved by `kpos`), its queries moved by `qpos`; across each
/// token's heads where `across`.
#[allow(clippy::too_many_arguments)]
fn block(
    p: &mut Plan,
    w: &dyn At,
    b: &Work,
    name: &str,
    x: Img,
    (ctx, kpos): (Option<Img>, Option<Img>),
    qpos: Option<Img>,
    (heads, across): (usize, bool),
) {
    let at = |s: &str| w.at(&format!("{name}.{s}"));
    let (dim, nq) = (x.c, x.pixels());
    let xn = Img::rows(b.normed, nq, dim);
    p.layernorm(x, xn, at("norm_attnx.weight"), at("norm_attnx.bias"), 1e-5);
    let c = ctx.unwrap_or(x);
    let nk = c.pixels();
    let cn = Img::rows(b.context, nk, c.c);
    p.layernorm(
        c,
        cn,
        at("norm_attnctx.weight"),
        at("norm_attnctx.bias"),
        1e-5,
    );
    let q = Img::rows(b.q, nq, dim);
    p.linear(xn, at("q.weight"), Some(at("q.bias")), q, 0);
    if let Some(pos) = qpos {
        p.copy_img(pos, q, true);
    }
    let kv = Img::rows(b.kv, nk, 2 * dim);
    p.linear(cn, at("kv.weight"), Some(at("kv.bias")), kv, 0);
    let k = Img { c: dim, ..kv };
    let v = Img { off: dim, ..k };
    if let Some(pos) = kpos {
        p.copy_img(pos, k, true);
    }
    let out = Img::rows(b.attended, nq, dim);
    let d = dim / heads;
    let a = Attend {
        q,
        k,
        v,
        out,
        nq,
        nk,
        heads,
        d,
        scale: (d as f32).powf(-0.5),
    };
    if across {
        p.attend_heads(&a);
    } else {
        p.attend(&a);
    }
    p.linear(out, at("out.weight"), Some(at("out.bias")), x, ADD);
    mlp(p, w, b, &format!("{name}.mlp"), x, (4 * dim, x), ADD);
}

/// `out` (+)= the MLP `name` of `x` (`hidden` wide).
fn mlp(
    p: &mut Plan,
    w: &dyn At,
    b: &Work,
    name: &str,
    x: Img,
    (hidden, out): (usize, Img),
    flags: u32,
) {
    let at = |s: &str| w.at(&format!("{name}.{s}"));
    let n = x.pixels();
    let xn = Img::rows(b.normed, n, x.c);
    p.layernorm(x, xn, at("norm.weight"), at("norm.bias"), 1e-5);
    let h = Img::rows(b.hidden, n, hidden);
    p.linear(xn, at("proj1.weight"), Some(at("proj1.bias")), h, GELU);
    p.linear(h, at("proj2.weight"), Some(at("proj2.bias")), out, flags);
}

/// The grid `x` (changed in place) through the upsampling `name`: two
/// ConvNeXt blocks, a 1 × 1 convolution to half its width, a bilinear
/// doubling (the corners aligned), a 3 × 3 convolution into `out`.
fn upsample(p: &mut Plan, w: &dyn At, b: &Work, name: &str, x: Img, out: Img) {
    let dim = x.c;
    for c in 0..2 {
        let at = |s: &str| w.at(&format!("{name}.convs.{c}.{s}"));
        let t = Img::new(b.normed, 1, x.h, x.w, dim);
        p.dwconv(x, (at("dwconv.weight"), at("dwconv.bias"), 7), t);
        p.layernorm(t, t, at("norm.weight"), at("norm.bias"), 1e-5);
        let h = Img::rows(b.hidden, x.pixels(), 4 * dim);
        p.linear(t, at("pwconv1.weight"), Some(at("pwconv1.bias")), h, GELU);
        p.linear(h, at("pwconv2.weight"), Some(at("pwconv2.bias")), x, ADD);
    }
    let half = Img::new(b.q, 1, x.h, x.w, dim / 2);
    let up = |s: &str| format!("{name}.up.{s}");
    p.conv(x, &w.cw(&up("0"), (dim, dim / 2, 1), 1, 0, true), half, 0);
    let doubled = Img::new(b.context, 1, 2 * x.h, 2 * x.w, dim / 2);
    p.resize(half, doubled);
    p.conv(
        doubled,
        &w.cw(&up("2"), (dim / 2, dim / 2, 3), 1, 1, true),
        out,
        0,
    );
}

/// What a run gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// The three depths before their exponential ([`OUTPUT`]).
    Depths,
    /// The encoder's four levels (each patches × 1024; for checking).
    Levels,
}

/// The plan: the buffer the input goes to ([`INPUT`]) and what comes back.
fn plan(w: &dyn At, reading: Reading) -> (Plan, Io) {
    let n = 1 + PATCHES;
    let mut p = Plan::new();
    let input = p.buffer(INPUT);
    let bufs = vit::Buffers::new(&mut p, n, C);
    let x = bufs.x;
    let pc = p.buffer(PATCHES * C);
    let levels = p.buffer(4 * PATCHES * C);
    let rows = |buf: usize, c: usize| Img::rows(buf, n, c);
    let e = |s: &str| format!("{ENC}{s}");

    let patches = Img {
        off: C,
        ..Img::new(x, 1, ROWS, COLS, C)
    };
    let picture = Img::new(input, 1, HEIGHT, WIDTH, 3);
    p.conv(
        picture,
        &w.cw(&e("patch_embed.proj"), (3, C, 14), 14, 0, true),
        patches,
        0,
    );
    p.table(x, 0, C, w.at("first"), C, false);
    p.table(x, C, PATCHES * C, w.at("positions"), PATCHES * C, true);
    let level_img = |l: usize| Img::rows(levels, 4 * PATCHES, C).tokens(l * PATCHES, PATCHES);
    for l in 0..LAYERS {
        vit::block(
            &mut p,
            w,
            &e(&format!("blocks.{l}")),
            &bufs,
            (HEADS, 1e-6),
            |_| {},
        );
        // The patches plus the class token, onto their level.
        let summed = Img::rows(pc, PATCHES, C);
        p.copy_img(rows(x, C).tokens(1, PATCHES), summed, false);
        p.copy(
            [1, 1, PATCHES, C],
            (x, 0, [0, 0, 0]),
            (pc, 0, [0, 0, C]),
            true,
        );
        let level = LEVELS
            .iter()
            .position(|r| r.contains(&l))
            .expect("every layer in a level");
        let land = if LEVELS[level].start == l {
            Land::Set
        } else {
            Land::Max
        };
        p.land_img(summed, level_img(level), land);
    }
    if reading == Reading::Levels {
        let io = Io {
            input,
            output: levels,
            count: 4 * PATCHES * C,
        };
        return (p, io);
    }

    // The decoder. The largest of its token buffers: the levels' tokens,
    // and the finest grid's at a quarter of the width; the last doubling's
    // input twice that.
    let most = 4 * PATCHES * D;
    let b = Work {
        normed: p.buffer(most),
        context: p.buffer(2 * most),
        q: p.buffer(most),
        kv: p.buffer(2 * most),
        attended: p.buffer(most),
        hidden: p.buffer(4 * most),
    };
    let ctx = p.buffer(most);
    let context = Img::rows(ctx, 4 * PATCHES, D);
    for l in 0..4 {
        let a = |s: &str| w.at(&format!("{DEC}input_adapter.input_adapters.{l}.{s}"));
        let normed = Img::rows(pc, PATCHES, C);
        p.layernorm(level_img(l), normed, a("0.weight"), a("0.bias"), 1e-5);
        p.linear(
            normed,
            a("1.weight"),
            Some(a("1.bias")),
            context.tokens(l * PATCHES, PATCHES),
            GELU,
        );
    }
    // The rays' embeddings at the three grids.
    let rays: Vec<Img> = [(1, D), (2, D / 2), (4, D / 4)]
        .iter()
        .map(|&(s, dim)| {
            let tokens = PATCHES * s * s;
            let harmonics = Img {
                off: harmonics_at(s),
                ..Img::rows(input, tokens, HARMONICS)
            };
            let out = Img::rows(p.buffer(tokens * dim), tokens, dim);
            let name = format!("{DL}project_rays{}", 16 / s);
            mlp(&mut p, w, &b, &name, harmonics, (4 * HARMONICS, out), 0);
            out
        })
        .collect();
    // The latents: the levels' channels side by side, through an MLP.
    let cat = format!("{DL}features_channel_cat");
    let features = Img::rows(b.attended, PATCHES, D);
    for l in 0..4 {
        let bias = (l == 0).then(|| w.at(&format!("{cat}.bias")));
        let flags = if l == 0 { 0 } else { ADD };
        let weight = w.at(&format!("{cat}.weight.{l}"));
        p.linear(
            context.tokens(l * PATCHES, PATCHES),
            weight,
            bias,
            features,
            flags,
        );
    }
    let latents = Img::rows(p.buffer(PATCHES * D), PATCHES, D);
    let features_copy = Img::rows(pc, PATCHES, D);
    p.copy_img(features, features_copy, false);
    mlp(
        &mut p,
        w,
        &b,
        &format!("{DL}to_latents"),
        features_copy,
        (2 * D, latents),
        0,
    );

    let kpos = p.buffer(most);
    p.table(kpos, 0, most, w.at("context positions"), most, false);
    let kpos = Img::rows(kpos, 4 * PATCHES, D);
    let dl = |s: &str| format!("{DL}{s}");
    block(
        &mut p,
        w,
        &b,
        &dl("aggregate_16"),
        latents,
        (Some(context), Some(kpos)),
        None,
        (1, false),
    );
    block(
        &mut p,
        w,
        &b,
        &dl("prompt_camera"),
        latents,
        (Some(rays[0]), None),
        None,
        (1, false),
    );
    for name in BLOCKS_16 {
        block(
            &mut p,
            w,
            &b,
            &dl(name),
            latents,
            (None, None),
            Some(rays[0]),
            (8, false),
        );
    }

    // Three doublings, a depth out of each, attention across heads between.
    let grid = p.buffer(most);
    let output = p.buffer(OUTPUT);
    let mut tokens = latents;
    let mut out_at = 0;
    let stages: [(usize, &[&str]); 3] = [(1, &[]), (2, &BLOCKS_8), (4, &BLOCKS_4)];
    for (i, (s, names)) in stages.into_iter().enumerate() {
        let dim = D / s;
        for name in names {
            let heads = dim / 64;
            block(
                &mut p,
                w,
                &b,
                &dl(name),
                tokens,
                (None, None),
                Some(rays[i]),
                (heads, true),
            );
        }
        let (h, wd) = (ROWS * s, COLS * s);
        let g = Img::new(grid, 1, h, wd, dim);
        p.copy_img(tokens, g, false);
        p.copy_img(rays[i], g, true);
        let next = Img::new(p.buffer(4 * h * wd * dim / 2), 1, 2 * h, 2 * wd, dim / 2);
        let up = dl(&format!("up{}", 8 / s));
        upsample(&mut p, w, &b, &up, g, next);
        let depth = Img {
            off: out_at,
            ..Img::new(output, 1, 2 * h, 2 * wd, 1)
        };
        let out = dl(&format!("out{}", 8 / s));
        p.conv(next, &w.cw(&out, (dim / 2, 1, 3), 1, 1, true), depth, 0);
        out_at += 4 * h * wd;
        tokens = Img::rows(next.buf, 4 * h * wd, dim / 2);
    }
    let io = Io {
        input,
        output,
        count: OUTPUT,
    };
    (p, io)
}

/// How a picture sits in the network's input: its size there, and the
/// zeros left, right, above and below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub height: usize,
    pub width: usize,
    pub pads: [usize; 4],
}

impl Fit {
    /// The fit of an `h × w` picture, and the scale it is resized by; an error for an
    /// empty one.
    pub fn of((h, w): (usize, usize)) -> Result<(Fit, f32), String> {
        if h == 0 || w == 0 {
            return Err(format!("a picture of {w} × {h}"));
        }
        let ratio = if WIDTH as f64 / HEIGHT as f64 > w as f64 / h as f64 {
            HEIGHT as f64 / h as f64
        } else {
            WIDTH as f64 / w as f64
        };
        let side = |n: usize| (n as f64 * ratio - 0.5).ceil() as usize;
        let (rh, rw) = (side(h).min(HEIGHT), side(w).min(WIDTH));
        let (top, left) = ((HEIGHT - rh) / 2, (WIDTH - rw) / 2);
        let fit = Fit {
            height: rh,
            width: rw,
            pads: [left, WIDTH - rw - left, top, HEIGHT - rh - top],
        };
        Ok((fit, ratio as f32))
    }
}
/// ImageNet's mean and spread, per channel.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The network's input for `picture` (`h × w` pixels of three channels in
/// 0..=1) seen through `camera`: the picture normalised, resized and
/// padded, then its rays' harmonics; and how it sits there.
pub fn input(
    picture: &[f32],
    (h, w): (usize, usize),
    camera: &Camera,
) -> Result<(Vec<f32>, Fit), String> {
    let (fit, ratio) = Fit::of((h, w))?;
    let normal: Vec<f32> = picture
        .iter()
        .enumerate()
        .map(|(i, v)| (v - MEAN[i % 3]) / STD[i % 3])
        .collect();
    let resized = resize_aa(&normal, 3, (h, w), (fit.height, fit.width));
    let mut out = vec![0.0f32; INPUT];
    let [left, _, top, _] = fit.pads;
    for y in 0..fit.height {
        let from = &resized[y * fit.width * 3..(y + 1) * fit.width * 3];
        let at = ((top + y) * WIDTH + left) * 3;
        out[at..at + from.len()].copy_from_slice(from);
    }
    let seen = Camera {
        fx: camera.fx * ratio,
        fy: camera.fy * ratio,
        cx: camera.cx * ratio + left as f32,
        cy: camera.cy * ratio + top as f32,
    };
    let rays = camera::rays(&seen, (HEIGHT, WIDTH));
    for s in [1, 2, 4] {
        let harmonics = camera::ray_harmonics(&rays, (HEIGHT, WIDTH), (ROWS * s, COLS * s));
        let at = harmonics_at(s);
        out[at..at + harmonics.len()].copy_from_slice(&harmonics);
    }
    Ok((out, fit))
}

/// The three depths of a run ([`OUTPUT`]: before their exponential), each
/// held to e^±10 as the network does, at their own sizes.
pub fn depths(raw: &[f32]) -> [Vec<f32>; 3] {
    let mut at = 0;
    [4, 16, 64].map(|k| {
        let part: Vec<f32> = raw[at..at + k * PATCHES]
            .iter()
            .map(|v| v.clamp(-10.0, 10.0).exp())
            .collect();
        at += k * PATCHES;
        part
    })
}

/// The picture's depth (`h × w`, rows top to bottom, in metres) from a
/// run's output: the three depths resized to the input and averaged, the
/// padding cut, resized to the picture.
pub fn finish(raw: &[f32], fit: &Fit, (h, w): (usize, usize)) -> Vec<f32> {
    let mut mean = vec![0.0f32; HEIGHT * WIDTH];
    for (i, d) in depths(raw).iter().enumerate() {
        let s = 2 << i;
        let full = resize_aa(d, 1, (ROWS * s, COLS * s), (HEIGHT, WIDTH));
        for (m, v) in mean.iter_mut().zip(full) {
            *m += v;
        }
    }
    let [left, _, top, _] = fit.pads;
    let cut: Vec<f32> = (0..fit.height)
        .flat_map(|y| {
            let at = (top + y) * WIDTH + left;
            mean[at..at + fit.width]
                .iter()
                .map(|v| v / 3.0)
                .collect::<Vec<_>>()
        })
        .collect();
    resize_aa(&cut, 1, (fit.height, fit.width), (h, w))
}

/// UniDepth v1 ViT-L/14 on the GPU.
pub struct GpuUniDepth {
    weights: Named,
    net: SizedNet<Reading>,
}

impl GpuUniDepth {
    /// What the model takes on the GPU at `precision`, from the shapes in
    /// its checkpoint (`pytorch_model.bin`, not read): its weights as they
    /// are packed (counted); while it runs, its plan's buffers and
    /// read-back and, on the run that sets it up, a piece of its weights
    /// while they go up.
    pub fn footprint(checkpoint: &TorchFile, precision: Precision) -> Result<Footprint, String> {
        let weights = read(&Shapes(checkpoint), counting(precision))?.packer.len();
        let (plan, _) = plan(&Sizing::default(), Reading::Depths);
        let planned: usize = plan.sizes.iter().sum::<usize>() + OUTPUT;
        Ok(Footprint {
            resident: (weights * 4) as u64,
            working: ((planned + weights.min(UPLOAD_PIECE)) * 4) as u64,
        })
    }
    /// The model from its checkpoint (`pytorch_model.bin`), its weights on
    /// the GPU (planned when it first runs), its matrix multiplies on tensor
    /// cores where `precision` is fast and the GPU has them.
    pub fn new(checkpoint: &dyn Tensors, precision: Precision) -> Result<GpuUniDepth, String> {
        let mut weights = read(checkpoint, packing(precision))?;
        let values = weights.take_values();
        let net = Net::new(
            "jodel-gpu unidepth",
            (&values, weights.packer.halves()),
            0,
            precision,
        )?;
        Ok(GpuUniDepth {
            weights,
            net: SizedNet::new("depth model", net),
        })
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        self.net.name()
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

    /// A run on `input` ([`input`]), giving back what `reading` asks for.
    pub fn raw(&self, input: &[f32], reading: Reading) -> Result<Vec<f32>, String> {
        if input.len() != INPUT {
            return Err(format!("an input of {} values, not {INPUT}", input.len()));
        }
        self.net
            .run(reading, |_| plan(&self.weights, reading), input)
    }

    /// The metric depth of `picture` (`h × w` pixels of three channels in
    /// 0..=1, rows top to bottom) seen through `camera`, at its size.
    pub fn depth(
        &self,
        picture: &[f32],
        (h, w): (usize, usize),
        camera: &Camera,
    ) -> Result<Vec<f32>, String> {
        let (input, fit) = input(picture, (h, w), camera)?;
        let raw = self.raw(&input, Reading::Depths)?;
        Ok(finish(&raw, &fit, (h, w)))
    }
}

impl OnDevice for GpuUniDepth {
    fn lost(&self) -> bool {
        self.net.lost()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wide_picture_fits_the_width_and_is_padded_above_and_below() {
        let (fit, ratio) = Fit::of((576, 896)).unwrap();
        assert_eq!(ratio, 0.6875);
        assert_eq!(
            fit,
            Fit {
                height: 396,
                width: 616,
                pads: [0, 0, 33, 33]
            }
        );
        let (tall, _) = Fit::of((800, 400)).unwrap();
        assert_eq!((tall.height, tall.width), (462, 231));
        assert_eq!(tall.pads, [192, 193, 0, 0]);
        let (square, _) = Fit::of((300, 300)).unwrap();
        assert_eq!((square.height, square.width), (462, 462));
        assert_eq!(square.pads, [77, 77, 0, 0]);
        assert!(Fit::of((0, 400)).is_err());
    }

    #[test]
    fn sine_positions_start_with_the_row() {
        let p = sine_positions((2, 3), 4);
        assert_eq!(p.len(), 2 * 3 * 8);
        let tau = std::f32::consts::TAU;
        // Token (1, 2): the row's first sine at 2/2·2π, the column's at 3/3·2π.
        let t = &p[(3 + 2) * 8..(3 + 3) * 8];
        assert!((t[0] - (2.0 / (2.0 + 1e-6) * tau).sin()).abs() < 1e-5);
        assert!((t[1] - (2.0 / (2.0 + 1e-6) * tau).cos()).abs() < 1e-5);
        assert!((t[4] - (3.0 / (3.0 + 1e-6) * tau).sin()).abs() < 1e-5);
        // The third pair's frequency: 10000^(2/4).
        assert!((t[6] - (3.0 / (3.0 + 1e-6) * tau / 100.0).sin()).abs() < 1e-5);
    }

    #[test]
    fn the_plan_asks_only_for_what_is_read() {
        let w = read(&crate::vision::tests::Ones, Named::counting()).unwrap();
        let sizing = Sizing::default();
        for reading in [Reading::Levels, Reading::Depths] {
            plan(&sizing, reading);
        }
        let asked = sizing.asked();
        assert!(asked.len() > 300, "{}", asked.len());
        let missing: Vec<&String> = asked.iter().filter(|n| !w.has(n)).collect();
        assert!(missing.is_empty(), "{missing:?}");
    }

    #[test]
    fn gelu_is_pytorchs() {
        assert!((gelu(1.0) - 0.841_344_746).abs() < 1e-6);
        assert!((gelu(-0.5) + 0.154_268_8).abs() < 1e-6);
    }

    #[test]
    fn the_plan_fits_the_gpus_numbers() {
        // Every number of every dispatch within 32 bits, and the buffers
        // within what one binding may hold (2 GB).
        for reading in [Reading::Levels, Reading::Depths] {
            let (p, io) = plan(&Sizing::default(), reading);
            assert!(p.sizes.iter().all(|&s| s * 4 < 1 << 31));
            assert!(p
                .ops
                .iter()
                .all(|op| op.params.iter().all(|&v| v < 1 << 32)));
            assert_eq!(p.sizes[io.input], INPUT);
        }
    }
}
