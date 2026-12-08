//! Depth Pro's encoder: two DINOv2-style ViT-L/16 at 384 × 384 (timm's, a
//! class token, learned positions, no registers) and the sliding pyramid
//! around them.
//!
//! The picture at 1536 × 1536, halved and quartered, is cut into 384 × 384
//! patches: 5 × 5 overlapping by a quarter at full size, 3 × 3 overlapping
//! by half at half size, and the quarter whole: 35 patches through the
//! patch encoder at once (each attending only within itself). Its tokens
//! after the last block (normed), and the full-size patches' raw tokens
//! after blocks 6 and 12, are merged back into grids (the overlaps cut
//! off), projected and doubled by transposed convolutions into the five
//! encodings: 256 wide at 768, 256 at 384, 512 at 192, 1024 at 96, and
//! 1024 at 48, the last fused with the image encoder's tokens of the
//! quarter (that ViT's weights are a network of their own, [`image_plan`]:
//! both would not fit one binding).

use jodel_tensors::Tensors;

use super::super::ops::{ConvW, Img, Plan};
use super::super::{vit, At, Named};
use super::{DepthPro, Input, SIDE};

/// The ViTs' width, heads, blocks, input side, patch side, tokens a side
/// and tokens (the class token first).
pub(crate) const C: usize = 1024;
const HEADS: usize = 16;
const LAYERS: usize = 24;
pub(crate) const PATCH: usize = 384;
const PATCH_SIDE: usize = 16;
pub(crate) const GRID: usize = PATCH / PATCH_SIDE;
pub(crate) const TOKENS: usize = GRID * GRID + 1;
/// The patches: 5 × 5 at full size, 3 × 3 at half, the quarter whole.
pub(crate) const VIEWS: usize = 25 + 9 + 1;
/// The blocks whose raw tokens (of the full-size patches) are kept.
const LATENTS: [usize; 2] = [5, 11];

/// The tensor names' prefixes after Depth Pro's own: the encoder's, its
/// patch encoder's and its image encoder's.
const SPN: &str = "encoder.";
const PATCHES: &str = "encoder.patch_encoder.";
const IMAGE: &str = "encoder.image_encoder.";

/// The encodings' widths and sides, finest first.
pub(crate) const DIMS: [usize; 5] = [256, 256, 512, 1024, 1024];
pub(crate) const SIDES: [usize; 5] = [768, 384, 192, 96, 48];

/// A ViT's weights (`prefix`): its patches' embedding, its positions (the
/// class token added to the first), its blocks and its last norm.
fn vit_weights(t: &dyn Tensors, w: &mut Named, prefix: &str) -> Result<(), String> {
    let n = |s: &str| format!("{prefix}{s}");
    let class = t.get(&n("cls_token"), &[1, 1, C])?;
    let mut positions = t.get(&n("pos_embed"), &[1, TOKENS, C])?;
    for (p, c) in positions.iter_mut().zip(&class) {
        *p += c;
    }
    w.put(&n("positions"), &positions);
    w.conv(t, &n("patch_embed.proj"), (3, C, PATCH_SIDE), true)?;
    for l in 0..LAYERS {
        vit::block_weights(t, w, &n(&format!("blocks.{l}")), C)?;
    }
    w.vector(t, &n("norm.weight"), C)?;
    w.vector(t, &n("norm.bias"), C)
}

/// A transposed convolution of stride and size 2 (`name.weight`,
/// `[ins][outs][2][2]`; its bias if `bias`).
pub(crate) fn deconv_weights(
    t: &dyn Tensors,
    w: &mut Named,
    name: &str,
    (ins, outs): (usize, usize),
    bias: bool,
) -> Result<(), String> {
    let weight = t.get(&format!("{name}.weight"), &[ins, outs, 2, 2])?;
    let at = w.packer.deconv(&weight, ins, outs, 2);
    w.name(&format!("{name}.weight"), at);
    if bias {
        w.vector(t, &format!("{name}.bias"), outs)?;
    }
    Ok(())
}

/// The transposed convolution `name` (stride and size 2).
pub(crate) fn deconv(w: &dyn At, name: &str, (ins, outs): (usize, usize), bias: bool) -> ConvW {
    ConvW {
        up: 2,
        ..w.cw(name, (ins, outs, 1), 1, 0, bias)
    }
}

/// A projection and its doublings (`name.0`, a 1 × 1 convolution to
/// `mid`; `name.1..`, transposed ones to `out`), none with a bias.
struct Upsample {
    name: String,
    mid: usize,
    out: usize,
    doublings: usize,
}

impl Upsample {
    /// The five: the two latents, the full- and half-size patches, the
    /// quarter.
    fn all(dp: DepthPro) -> [Upsample; 5] {
        let u = |name: &str, mid, out, doublings| Upsample {
            name: dp.name(&format!("{SPN}{name}")),
            mid,
            out,
            doublings,
        };
        [
            u("upsample_latent0", DIMS[1], DIMS[0], 3),
            u("upsample_latent1", DIMS[1], DIMS[1], 2),
            u("upsample0", DIMS[2], DIMS[2], 1),
            u("upsample1", DIMS[3], DIMS[3], 1),
            u("upsample2", DIMS[4], DIMS[4], 1),
        ]
    }

    fn read(&self, t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
        w.conv(t, &format!("{}.0", self.name), (C, self.mid, 1), false)?;
        for l in 1..=self.doublings {
            let ins = if l == 1 { self.mid } else { self.out };
            deconv_weights(t, w, &format!("{}.{l}", self.name), (ins, self.out), false)?;
        }
        Ok(())
    }

    /// `x` through it into `out`, the steps between in `scratch`.
    fn plan(&self, p: &mut Plan, w: &dyn At, x: Img, scratch: [usize; 2], out: Img) {
        let mut cur = Img::new(scratch[0], 1, x.h, x.w, self.mid);
        let project = w.cw(&format!("{}.0", self.name), (C, self.mid, 1), 1, 0, false);
        p.conv(x, &project, cur, 0);
        for l in 1..=self.doublings {
            let next = if l == self.doublings {
                out
            } else {
                Img::new(scratch[l % 2], 1, 2 * cur.h, 2 * cur.w, self.out)
            };
            let up = deconv(w, &format!("{}.{l}", self.name), (cur.c, self.out), false);
            p.conv(cur, &up, next, 0);
            cur = next;
        }
    }
}

/// The image encoder's weights.
pub(crate) fn read_image(t: &dyn Tensors, w: &mut Named, dp: DepthPro) -> Result<(), String> {
    vit_weights(t, w, &dp.name(IMAGE))
}

/// The patch encoder's and the pyramid's weights.
pub(crate) fn read(t: &dyn Tensors, w: &mut Named, dp: DepthPro) -> Result<(), String> {
    vit_weights(t, w, &dp.name(PATCHES))?;
    for u in Upsample::all(dp) {
        u.read(t, w)?;
    }
    deconv_weights(
        t,
        w,
        &dp.name(&format!("{SPN}upsample_lowres")),
        (C, C),
        true,
    )?;
    w.conv(
        t,
        &dp.name(&format!("{SPN}fuse_lowres")),
        (2 * C, C, 1),
        true,
    )
}

/// The ViT `prefix` over `pictures` (views of 384 × 384 × 3) in the
/// buffers `b` (its tokens left normed in `b.x`); `keep` is called after
/// each block with its index.
fn vit(
    p: &mut Plan,
    w: &dyn At,
    prefix: &str,
    pictures: Img,
    b: &vit::Buffers,
    mut keep: impl FnMut(&mut Plan, usize),
) {
    let n = |s: &str| format!("{prefix}{s}");
    let views = pictures.views;
    assert_eq!((b.n, b.views), (views * TOKENS, views));
    let embedded = Img::new(b.att, views, GRID, GRID, C);
    let embed = w.cw(
        &n("patch_embed.proj"),
        (3, C, PATCH_SIDE),
        PATCH_SIDE,
        0,
        true,
    );
    p.conv(pictures, &embed, embedded, 0);
    // The positions (the class token's with it), then each patch added.
    p.table(
        b.x,
        0,
        views * TOKENS * C,
        w.at(&n("positions")),
        TOKENS * C,
        false,
    );
    let patches = (TOKENS - 1) * C;
    p.copy(
        [views, 1, 1, patches],
        (b.att, 0, [patches, 0, 0]),
        (b.x, C, [TOKENS * C, 0, 0]),
        true,
    );
    for l in 0..LAYERS {
        vit::block(p, w, &n(&format!("blocks.{l}")), b, (HEADS, 1e-6), |_| {});
        keep(p, l);
    }
    let x = Img::rows(b.x, b.n, C);
    p.layernorm(x, x, w.at(&n("norm.weight")), w.at(&n("norm.bias")), 1e-6);
}

/// The image encoder's plan (its own network): the quarter (384 × 384 × 3)
/// in, its tokens (the class token first, normed) out.
pub(crate) fn image_plan(w: &dyn At, dp: DepthPro) -> (Plan, super::super::net::Io) {
    let mut p = Plan::new();
    let input = p.buffer(PATCH * PATCH * 3);
    let b = vit::Buffers::new(&mut p, TOKENS, C);
    vit(
        &mut p,
        w,
        &dp.name(IMAGE),
        Img::new(input, 1, PATCH, PATCH, 3),
        &b,
        |_, _| {},
    );
    let io = super::super::net::Io {
        input,
        output: b.x,
        count: TOKENS * C,
    };
    (p, io)
}

/// The patches' tokens (`x`, views of [`TOKENS`]) from view `first` on,
/// `steps × steps` of them overlapping by `pad` tokens a side, merged into
/// the grid `out` (each patch's overlap with the next cut off).
fn merge(p: &mut Plan, x: usize, (first, steps, pad): (usize, usize, usize), out: Img) {
    assert_eq!(out.ld, C);
    let span = |j: usize| {
        let from = if j > 0 { pad } else { 0 };
        let to = if j + 1 < steps { GRID - pad } else { GRID };
        let at = if j == 0 {
            0
        } else {
            GRID - pad + (j - 1) * (GRID - 2 * pad)
        };
        (from, to, at)
    };
    for j in 0..steps {
        let (r0, r1, y) = span(j);
        for i in 0..steps {
            let (c0, c1, xx) = span(i);
            let view = first + j * steps + i;
            p.copy(
                [1, 1, r1 - r0, (c1 - c0) * C],
                (
                    x,
                    (view * TOKENS + 1 + r0 * GRID + c0) * C,
                    [0, 0, GRID * C],
                ),
                (out.buf, out.off + (y * out.w + xx) * C, [0, 0, out.w * C]),
                false,
            );
        }
    }
}

/// The buffers the encoder works in: the ViT's (`vit`), three for the
/// steps of the pyramid's doublings and merges, and the encodings (all
/// five in one buffer, finest first).
pub(crate) struct Work {
    pub(crate) vit: vit::Buffers,
    pub(crate) scratch: [usize; 2],
    pub(crate) encodings: usize,
}

/// The encodings in their buffer, finest first.
pub(crate) fn encodings(buf: usize) -> [Img; 5] {
    let mut at = 0;
    std::array::from_fn(|i| {
        let img = Img {
            off: at,
            ..Img::new(buf, 1, SIDES[i], SIDES[i], DIMS[i])
        };
        at += SIDES[i] * SIDES[i] * DIMS[i];
        img
    })
}

/// The f32s of the five encodings.
pub(crate) fn encodings_len() -> usize {
    (0..5).map(|i| SIDES[i] * SIDES[i] * DIMS[i]).sum()
}

/// The patch encoder and the pyramid on the input ([`Input`]'s layout in
/// buffer `input`) into the encodings, in the buffers of `work`; the
/// merged grids in buffers of their own.
pub(crate) fn plan(p: &mut Plan, w: &dyn At, dp: DepthPro, input: usize, work: &Work) {
    let b = work.vit;
    // The 35 patches side by side in the MLP's buffer (free until the
    // first block).
    let batch = b.up;
    let mut view = 0;
    for (at, side, steps) in [
        (Input::X0, SIDE, 5),
        (Input::X1, SIDE / 2, 3),
        (Input::X2, SIDE / 4, 1),
    ] {
        let stride = if steps > 1 {
            (side - PATCH) / (steps - 1)
        } else {
            0
        };
        for j in 0..steps {
            for i in 0..steps {
                p.copy(
                    [1, 1, PATCH, PATCH * 3],
                    (
                        input,
                        at + (j * stride * side + i * stride) * 3,
                        [0, 0, side * 3],
                    ),
                    (batch, view * PATCH * PATCH * 3, [0, 0, PATCH * 3]),
                    false,
                );
                view += 1;
            }
        }
    }
    assert_eq!(view, VIEWS);
    let latents = [96, 96].map(|s| p.buffer(s * s * C));
    let grids = [96, 48].map(|s| p.buffer(s * s * C));
    let pictures = Img::new(batch, VIEWS, PATCH, PATCH, 3);
    vit(p, w, &dp.name(PATCHES), pictures, &b, |p, l| {
        if let Some(k) = LATENTS.iter().position(|&k| k == l) {
            merge(p, b.x, (0, 5, 3), Img::new(latents[k], 1, 96, 96, C));
        }
    });
    merge(p, b.x, (0, 5, 3), Img::new(grids[0], 1, 96, 96, C));
    merge(p, b.x, (25, 3, 6), Img::new(grids[1], 1, 48, 48, C));
    let quarter = Img {
        off: (34 * TOKENS + 1) * C,
        ..Img::new(b.x, 1, GRID, GRID, C)
    };

    let enc = encodings(work.encodings);
    let fused = p.buffer(48 * 48 * 2 * C);
    let half = |off: usize| Img {
        off,
        ld: 2 * C,
        ..Img::new(fused, 1, 48, 48, C)
    };
    let sources = [
        Img::new(latents[0], 1, 96, 96, C),
        Img::new(latents[1], 1, 96, 96, C),
        Img::new(grids[0], 1, 96, 96, C),
        Img::new(grids[1], 1, 48, 48, C),
        quarter,
    ];
    let targets = [enc[0], enc[1], enc[2], enc[3], half(0)];
    for ((u, x), out) in Upsample::all(dp).iter().zip(sources).zip(targets) {
        u.plan(p, w, x, work.scratch, out);
    }
    let lowres = Img {
        off: Input::TOKENS,
        ..Img::new(input, 1, GRID, GRID, C)
    };
    let up = deconv(w, &dp.name(&format!("{SPN}upsample_lowres")), (C, C), true);
    p.conv(lowres, &up, half(C), 0);
    let fuse = w.cw(
        &dp.name(&format!("{SPN}fuse_lowres")),
        (2 * C, C, 1),
        1,
        0,
        true,
    );
    p.conv(Img::new(fused, 1, 48, 48, 2 * C), &fuse, enc[4], 0);
}
