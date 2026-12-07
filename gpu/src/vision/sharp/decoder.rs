//! SHARP's two decoders of the five encodings, both DPT's multi-resolution
//! convolutional decoder: the depth's (256 wide, then its head to two
//! disparities at 1536 × 1536) and the Gaussians' (128 wide, the picture
//! and its inverse depths fused in at 768 × 768, then two heads of
//! residual blocks with GroupNorm, one for the Gaussians' texture and one
//! for their geometry, and a 1 × 1 convolution each to their changes from
//! the initial Gaussians).

use jodel_tensors::Tensors;

use super::super::ops::{Img, Plan, ADD, RELU, RELU_IN};
use super::super::{At, Named};
use super::encoder::{deconv, deconv_weights, DIMS};

/// The depth model's and the Gaussian model's tensor names' prefixes.
const DEPTH: &str = "monodepth_model.monodepth_predictor.";
const GAUSS: &str = "feature_model.";
/// The Gaussians' heads' outputs, their changes' channels (each two
/// layers'), and GroupNorm's groups.
const HEAD: usize = 32;
pub(super) const GEOMETRY: usize = 6;
pub(super) const TEXTURE: usize = 22;
const GROUPS: usize = 8;

/// One of the two decoders: its name and width.
pub(super) struct Dpt {
    name: String,
    dim: usize,
}

impl Dpt {
    pub(super) fn depth() -> Dpt {
        Dpt {
            name: format!("{DEPTH}decoder"),
            dim: 256,
        }
    }

    pub(super) fn gaussians() -> Dpt {
        Dpt {
            name: format!("{GAUSS}decoder"),
            dim: 128,
        }
    }

    /// Level `i`'s projection to the decoder's width: none at the finest
    /// level where the widths are the same.
    fn projection(&self, i: usize) -> Option<(String, usize)> {
        let k = if i == 0 { 1 } else { 3 };
        (i > 0 || DIMS[0] != self.dim).then(|| (format!("{}.convs.{i}", self.name), k))
    }

    fn fusion(&self, i: usize) -> String {
        format!("{}.fusions.{i}", self.name)
    }

    fn read(&self, t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
        let d = self.dim;
        for (i, &dim) in DIMS.iter().enumerate() {
            if let Some((name, k)) = self.projection(i) {
                w.conv(t, &name, (dim, d, k), false)?;
            }
            let f = self.fusion(i);
            if i < 4 {
                residual_weights(t, w, &format!("{f}.resnet1"), d)?;
            }
            residual_weights(t, w, &format!("{f}.resnet2"), d)?;
            if i > 0 {
                deconv_weights(t, w, &format!("{f}.deconv"), (d, d), false)?;
            }
            w.conv(t, &format!("{f}.out_conv"), (d, d, 1), true)?;
        }
        Ok(())
    }

    /// The decoder over `enc` (finest first), in the three buffers `s`
    /// (each as large as the finest level's output); its output, in one of
    /// them.
    pub(super) fn plan(&self, p: &mut Plan, w: &dyn At, enc: &[Img; 5], s: [usize; 3]) -> Img {
        let d = self.dim;
        let [mut f, mut a, mut b] = s;
        let project = |p: &mut Plan, i: usize, out: Img| {
            let (name, k) = self.projection(i).expect("a projection");
            p.conv(
                enc[i],
                &w.cw(&name, (DIMS[i], d, k), 1, k / 2, false),
                out,
                0,
            );
        };
        let mut x = Img::new(f, 1, enc[4].h, enc[4].w, d);
        project(p, 4, x);
        for i in (0..5).rev() {
            let fu = self.fusion(i);
            if i < 4 {
                let skip = if self.projection(i).is_some() {
                    let s = Img::new(a, 1, enc[i].h, enc[i].w, d);
                    project(p, i, s);
                    s
                } else {
                    enc[i]
                };
                residual(p, w, &format!("{fu}.resnet1"), (skip, x), b);
            }
            residual(p, w, &format!("{fu}.resnet2"), (x, x), b);
            let up = if i > 0 {
                let u = Img::new(a, 1, 2 * x.h, 2 * x.w, d);
                p.conv(x, &deconv(w, &format!("{fu}.deconv"), (d, d), false), u, 0);
                u
            } else {
                x
            };
            let out = Img::new(b, 1, up.h, up.w, d);
            p.conv(
                up,
                &w.cw(&format!("{fu}.out_conv"), (d, d, 1), 1, 0, true),
                out,
                0,
            );
            x = out;
            (f, a, b) = (b, f, a);
        }
        x
    }
}

/// A residual block of DPT's fusions (`name.residual.1` and `.3`, 3 × 3
/// convolutions with ReLU before each).
fn residual_weights(t: &dyn Tensors, w: &mut Named, name: &str, d: usize) -> Result<(), String> {
    for c in [1, 3] {
        w.conv(t, &format!("{name}.residual.{c}"), (d, d, 3), true)?;
    }
    Ok(())
}

/// The residual block `name` of `from` (`from` and what its convolutions
/// add to it) into `onto`: in place if `onto` is `from`, else added to
/// what `onto` holds; its middle in buffer `tmp`.
fn residual(p: &mut Plan, w: &dyn At, name: &str, (from, onto): (Img, Img), tmp: usize) {
    let d = from.c;
    if from != onto {
        p.copy_img(from, onto, true);
    }
    let mid = Img::new(tmp, 1, from.h, from.w, d);
    let conv = |c: usize| w.cw(&format!("{name}.residual.{c}"), (d, d, 3), 1, 1, true);
    p.conv(from, &conv(1), mid, RELU_IN);
    p.conv(mid, &conv(3), onto, RELU_IN | ADD);
}

/// The depth model's head: a 3 × 3 convolution to half the width, a
/// transposed one doubling it, a 3 × 3 one to 32 and ReLU, a 1 × 1 one to
/// the two disparities and ReLU.
fn head_weights(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    let h = |i: usize| format!("{DEPTH}head.{i}");
    w.conv(t, &h(0), (256, 128, 3), true)?;
    deconv_weights(t, w, &h(1), (128, 128), true)?;
    w.conv(t, &h(2), (128, 32, 3), true)?;
    w.conv(t, &h(4), (32, 2, 1), true)
}

/// The depth model's head on the decoder's output `x` into `out` (two
/// disparities a pixel), in the buffers `spare` (as large as `x`'s) and
/// `big` (twice that).
pub(super) fn head(p: &mut Plan, w: &dyn At, x: Img, (spare, big): (usize, usize), out: Img) {
    let h = |i: usize| format!("{DEPTH}head.{i}");
    let half = Img::new(spare, 1, x.h, x.w, 128);
    p.conv(x, &w.cw(&h(0), (256, 128, 3), 1, 1, true), half, 0);
    let doubled = Img::new(big, 1, 2 * x.h, 2 * x.w, 128);
    p.conv(half, &deconv(w, &h(1), (128, 128), true), doubled, 0);
    let narrow = Img::new(x.buf, 1, doubled.h, doubled.w, 32);
    p.conv(
        doubled,
        &w.cw(&h(2), (128, 32, 3), 1, 1, true),
        narrow,
        RELU,
    );
    p.conv(narrow, &w.cw(&h(4), (32, 2, 1), 1, 0, true), out, RELU);
}

/// The Gaussian model's weights after its decoder: the picture's encoder
/// (a 2 × 2 convolution of stride 2), the fusion, the two heads and the
/// prediction's convolutions.
fn gauss_weights(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    let d = Dpt::gaussians().dim;
    w.conv(t, &format!("{GAUSS}image_encoder.conv"), (5, d, 2), true)?;
    residual_weights(t, w, &format!("{GAUSS}fusion.resnet1"), d)?;
    residual_weights(t, w, &format!("{GAUSS}fusion.resnet2"), d)?;
    w.conv(t, &format!("{GAUSS}fusion.out_conv"), (d, d, 1), true)?;
    for head in ["texture_head", "geometry_head"] {
        for block in 0..2 {
            let n = |i: usize| format!("{GAUSS}{head}.{block}.residual.{i}");
            w.vector(t, &format!("{}.weight", n(0)), d)?;
            w.vector(t, &format!("{}.bias", n(0)), d)?;
            w.conv(t, &n(2), (d, d / 2, 3), true)?;
            w.vector(t, &format!("{}.weight", n(3)), d / 2)?;
            w.vector(t, &format!("{}.bias", n(3)), d / 2)?;
            w.conv(t, &n(5), (d / 2, d, 3), true)?;
        }
        w.conv(t, &format!("{GAUSS}{head}.3"), (d, HEAD, 1), true)?;
    }
    w.conv(
        t,
        "prediction_head.geometry_prediction_head",
        (HEAD, GEOMETRY, 1),
        true,
    )?;
    w.conv(
        t,
        "prediction_head.texture_prediction_head",
        (HEAD, TEXTURE, 1),
        true,
    )
}

/// Both decoders' weights and the depth model's head.
pub(super) fn read(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    Dpt::depth().read(t, w)?;
    head_weights(t, w)?;
    Dpt::gaussians().read(t, w)?;
    gauss_weights(t, w)
}

/// The buffers the Gaussian model's last part works in: three of the
/// decoders' (`s`), a fourth (`big`), the two heads' outputs side by side
/// (`features`), GroupNorm's parts and statistics.
pub(super) struct GaussWork {
    pub(super) s: [usize; 3],
    pub(super) big: usize,
    pub(super) features: usize,
    pub(super) norms: (usize, usize),
}

/// A head's residual block `name` on `x` (in place): GroupNorm and ReLU,
/// a 3 × 3 convolution to half the width, GroupNorm and ReLU, a 3 × 3
/// convolution back, added; in the buffers `tmp` (two).
fn norm_block(
    p: &mut Plan,
    w: &dyn At,
    name: &str,
    x: Img,
    tmp: [usize; 2],
    norms: (usize, usize),
) {
    let d = x.c;
    let n = |i: usize| format!("{name}.residual.{i}");
    let at = |i: usize, s: &str| w.at(&format!("{}.{s}", n(i)));
    let normed = Img::new(tmp[0], 1, x.h, x.w, d);
    let gn = (GROUPS, 1e-5);
    p.group_norm(
        (x, normed),
        (at(0, "weight"), at(0, "bias")),
        gn,
        true,
        norms,
    );
    let mid = Img::new(tmp[1], 1, x.h, x.w, d / 2);
    p.conv(normed, &w.cw(&n(2), (d, d / 2, 3), 1, 1, true), mid, 0);
    let mid_normed = Img::new(tmp[0], 1, x.h, x.w, d / 2);
    p.group_norm(
        (mid, mid_normed),
        (at(3, "weight"), at(3, "bias")),
        gn,
        true,
        norms,
    );
    p.conv(mid_normed, &w.cw(&n(5), (d / 2, d, 3), 1, 1, true), x, ADD);
}

/// The Gaussian model on the encodings `enc` and the feature input `input`
/// (1536 × 1536 × 5): the two heads' outputs into `work.features` (32
/// each, texture first) and the changes into `out` (`GEOMETRY` then
/// `TEXTURE` channels a pixel).
pub(super) fn gaussians(
    p: &mut Plan,
    w: &dyn At,
    (enc, input): (&[Img; 5], Img),
    work: &GaussWork,
    out: Img,
) {
    let dpt = Dpt::gaussians();
    let d = dpt.dim;
    let x = dpt.plan(p, w, enc, work.s);
    let free: Vec<usize> = work.s.iter().copied().filter(|&b| b != x.buf).collect();
    let skip = Img::new(free[0], 1, x.h, x.w, d);
    let encode = w.cw(&format!("{GAUSS}image_encoder.conv"), (5, d, 2), 2, 0, true);
    p.conv(input, &encode, skip, 0);
    let g = |s: &str| format!("{GAUSS}{s}");
    residual(p, w, &g("fusion.resnet1"), (skip, x), free[1]);
    residual(p, w, &g("fusion.resnet2"), (x, x), free[1]);
    let fused = Img::new(work.big, 1, x.h, x.w, d);
    p.conv(
        x,
        &w.cw(&g("fusion.out_conv"), (d, d, 1), 1, 0, true),
        fused,
        0,
    );

    // The texture's head on a copy (in `x`'s buffer), the geometry's on
    // the fusion's output itself.
    let texture = Img::new(x.buf, 1, x.h, x.w, d);
    p.copy_img(fused, texture, false);
    let heads = [("texture_head", texture, 0), ("geometry_head", fused, HEAD)];
    for (head, h, at) in heads {
        for block in 0..2 {
            let name = g(&format!("{head}.{block}"));
            norm_block(p, w, &name, h, [free[0], free[1]], work.norms);
        }
        let o = Img {
            off: at,
            ld: 2 * HEAD,
            ..Img::new(work.features, 1, h.h, h.w, HEAD)
        };
        let conv = w.cw(&g(&format!("{head}.3")), (d, HEAD, 1), 1, 0, true);
        p.conv(h, &conv, o, RELU_IN | RELU);
    }
    let feature = |at: usize| Img {
        off: at,
        ld: 2 * HEAD,
        ..Img::new(work.features, 1, x.h, x.w, HEAD)
    };
    let deltas = |off: usize, c: usize| Img {
        off: out.off + off,
        c,
        ..out
    };
    let predict = |name: &str, outs: usize| {
        w.cw(
            &format!("prediction_head.{name}"),
            (HEAD, outs, 1),
            1,
            0,
            true,
        )
    };
    p.conv(
        feature(HEAD),
        &predict("geometry_prediction_head", GEOMETRY),
        deltas(0, GEOMETRY),
        0,
    );
    p.conv(
        feature(0),
        &predict("texture_prediction_head", TEXTURE),
        deltas(GEOMETRY, TEXTURE),
        0,
    );
}
