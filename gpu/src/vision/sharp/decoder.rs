//! SHARP's second decoder of Depth Pro's five encodings, the Gaussians'
//! (DPT's multi-resolution convolutional decoder, 128 wide, the picture
//! and its inverse depths fused in at 768 × 768), then two heads of
//! residual blocks with GroupNorm, one for the Gaussians' texture and one
//! for their geometry, and a 1 × 1 convolution each to their changes from
//! the initial Gaussians.

use jodel_tensors::Tensors;

use super::super::depth_pro::decoder::{residual, residual_weights, Dpt};
use super::super::ops::{Img, Plan, StatsScratch, ADD, RELU, RELU_IN};
use super::super::{At, Named};

/// The Gaussian model's tensor names' prefix.
const GAUSS: &str = "feature_model.";
/// The Gaussians' heads' outputs, their changes' channels (each two
/// layers'), and GroupNorm's groups.
const HEAD: usize = 32;
pub(super) const GEOMETRY: usize = 6;
pub(super) const TEXTURE: usize = 22;
const GROUPS: usize = 8;

/// The Gaussian model's decoder.
fn dpt() -> Dpt {
    Dpt::new(format!("{GAUSS}decoder"), 128)
}

/// The Gaussian model's weights after its decoder: the picture's encoder
/// (a 2 × 2 convolution of stride 2), the fusion, the two heads and the
/// prediction's convolutions.
fn gauss_weights(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    let d = dpt().dim;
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

/// The Gaussian model's weights, its decoder's first.
pub(super) fn read(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    dpt().read(t, w)?;
    gauss_weights(t, w)
}

/// The buffers the Gaussian model's last part works in: three of the
/// decoders' (`s`), a fourth (`big`), the two heads' outputs side by side
/// (`features`), GroupNorm's parts and statistics.
pub(super) struct GaussWork {
    pub(super) s: [usize; 3],
    pub(super) big: usize,
    pub(super) features: usize,
    pub(super) norms: StatsScratch,
}

/// A head's residual block `name` on `x` (in place): GroupNorm and ReLU,
/// a 3 × 3 convolution to half the width, GroupNorm and ReLU, a 3 × 3
/// convolution back, added; in the buffers `tmp` (two).
fn norm_block(p: &mut Plan, w: &dyn At, name: &str, x: Img, tmp: [usize; 2], norms: StatsScratch) {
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
    let dpt = dpt();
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
