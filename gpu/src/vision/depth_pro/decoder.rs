//! Depth Pro's decoder of the five encodings (DPT's multi-resolution
//! convolutional decoder, [`Dpt`]: 256 wide) and its head (to inverse
//! depths at 1536 × 1536); the decoder's parts are SHARP's second
//! decoder's too.

use jodel_tensors::Tensors;

use super::super::ops::{Img, Plan, ADD, RELU, RELU_IN};
use super::super::{At, Named};
use super::encoder::{deconv, deconv_weights, DIMS};
use super::DepthPro;

/// A DPT decoder: its tensors' name and its width.
pub(crate) struct Dpt {
    name: String,
    pub(crate) dim: usize,
}

impl Dpt {
    /// The decoder `name`, `dim` wide.
    pub(crate) fn new(name: String, dim: usize) -> Dpt {
        Dpt { name, dim }
    }

    /// Depth Pro's own.
    pub(crate) fn depth(dp: DepthPro) -> Dpt {
        Dpt::new(dp.name("decoder"), 256)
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

    pub(crate) fn read(&self, t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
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
    pub(crate) fn plan(&self, p: &mut Plan, w: &dyn At, enc: &[Img; 5], s: [usize; 3]) -> Img {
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
pub(crate) fn residual_weights(
    t: &dyn Tensors,
    w: &mut Named,
    name: &str,
    d: usize,
) -> Result<(), String> {
    for c in [1, 3] {
        w.conv(t, &format!("{name}.residual.{c}"), (d, d, 3), true)?;
    }
    Ok(())
}

/// The residual block `name` of `from` (`from` and what its convolutions
/// add to it) into `onto`: in place if `onto` is `from`, else added to
/// what `onto` holds; its middle in buffer `tmp`.
pub(crate) fn residual(p: &mut Plan, w: &dyn At, name: &str, (from, onto): (Img, Img), tmp: usize) {
    let d = from.c;
    if from != onto {
        p.copy_img(from, onto, true);
    }
    let mid = Img::new(tmp, 1, from.h, from.w, d);
    let conv = |c: usize| w.cw(&format!("{name}.residual.{c}"), (d, d, 3), 1, 1, true);
    p.conv(from, &conv(1), mid, RELU_IN);
    p.conv(mid, &conv(3), onto, RELU_IN | ADD);
}

/// The decoder's and the head's weights: the head a 3 × 3 convolution to
/// half the width, a transposed one doubling it, a 3 × 3 one to 32 and
/// ReLU, a 1 × 1 one to the inverse depths and ReLU.
pub(crate) fn read(t: &dyn Tensors, w: &mut Named, dp: DepthPro) -> Result<(), String> {
    Dpt::depth(dp).read(t, w)?;
    let h = |i: usize| dp.name(&format!("head.{i}"));
    w.conv(t, &h(0), (256, 128, 3), true)?;
    deconv_weights(t, w, &h(1), (128, 128), true)?;
    w.conv(t, &h(2), (128, 32, 3), true)?;
    w.conv(t, &h(4), (32, dp.outputs, 1), true)
}

/// The rows of the head's doubled map (of `doubled` rows) made at once in
/// `bands` bands: all of them in one; else a band's and the rows around it
/// its 3 × 3 convolution reads (a pair each side: the doubling makes rows
/// in pairs).
pub(crate) fn head_rows(doubled: usize, bands: usize) -> usize {
    match bands {
        0 | 1 => doubled,
        _ => doubled.div_ceil(bands) + 4,
    }
}

/// The head on the decoder's output `x` into `out` (the inverse depths
/// of a pixel side by side), in the buffers `spare` (as large as `x`'s)
/// and `big` (of [`head_rows`] of the doubled map), its doubled map made
/// in `bands` bands of rows: each band's rows doubled with a pair more on
/// each side, narrowed (in `x`'s buffer) and only its own rows carried to
/// `out`, so every row is made from the rows around it as when it is made
/// whole.
pub(crate) fn head(
    p: &mut Plan,
    w: &dyn At,
    dp: DepthPro,
    x: Img,
    (spare, big, bands): (usize, usize, usize),
    out: Img,
) {
    let h = |i: usize| dp.name(&format!("head.{i}"));
    let half = Img::new(spare, 1, x.h, x.w, 128);
    p.conv(x, &w.cw(&h(0), (256, 128, 3), 1, 1, true), half, 0);
    let up = deconv(w, &h(1), (128, 128), true);
    let narrowing = w.cw(&h(2), (128, 32, 3), 1, 1, true);
    let last = w.cw(&h(4), (32, dp.outputs, 1), 1, 0, true);
    let rows = 2 * x.h;
    let per = rows.div_ceil(bands.max(1));
    for from in (0..rows).step_by(per) {
        let to = (from + per).min(rows);
        // The half's rows the band's doubled rows and those around them
        // come from.
        let (first, end) = (from.saturating_sub(1) / 2, (to + 1).min(rows).div_ceil(2));
        let band = Img {
            off: first * x.w * 128,
            h: end - first,
            ..half
        };
        let doubled = Img::new(big, 1, 2 * band.h, 2 * x.w, 128);
        p.conv(band, &up, doubled, 0);
        let narrow = Img::new(x.buf, 1, doubled.h, doubled.w, 32);
        p.conv(doubled, &narrowing, narrow, RELU);
        let own = |img: Img, row: usize| Img {
            off: img.off + row * img.w * img.ld,
            h: to - from,
            ..img
        };
        p.conv(own(narrow, from - 2 * first), &last, own(out, from), RELU);
    }
}
