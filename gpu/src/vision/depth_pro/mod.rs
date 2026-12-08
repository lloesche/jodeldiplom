//! Apple's Depth Pro on the GPU, as SHARP and InfiniSplat both carry it
//! in their checkpoints: its encoder (`encoder.rs`: two ViT-L/16 over a
//! sliding pyramid of the picture at 1536 × 1536) and its decoder and head
//! (`decoder.rs`), to inverse depths at 1536 × 1536. [`DepthPro`] says
//! where a checkpoint keeps its tensors and how many inverse depths its
//! head gives a pixel.
//!
//! The image encoder's ViT is a network of its own on the device (one
//! buffer would not hold both ViTs' weights), run first on the picture's
//! quarter; its tokens go up with the picture into the rest ([`Input`]).

pub(crate) mod decoder;
pub(crate) mod encoder;

use super::ops::{Img, Plan};
use super::{vit, At};
use decoder::Dpt;
use encoder::{C, GRID, TOKENS, VIEWS};

/// The side Depth Pro sees a picture at.
pub const SIDE: usize = 1536;

/// Depth Pro in a checkpoint: its tensors' names' prefix, and the inverse
/// depths its head gives a pixel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthPro {
    prefix: &'static str,
    pub(crate) outputs: usize,
}

impl DepthPro {
    pub(crate) const fn new(prefix: &'static str, outputs: usize) -> DepthPro {
        DepthPro { prefix, outputs }
    }

    /// Its tensor `name`.
    pub(crate) fn name(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }
}

/// Where the parts of Depth Pro's input lie: the picture normalised to
/// -1..1 (1536 × 1536 × 3), its half and its quarter, the image encoder's
/// tokens of the quarter (24 × 24 × 1024); a network's own input may go on
/// after them ([`Input::LEN`]).
pub(crate) struct Input;

impl Input {
    pub(crate) const X0: usize = 0;
    pub(crate) const X1: usize = SIDE * SIDE * 3;
    pub(crate) const X2: usize = Input::X1 + SIDE * SIDE / 4 * 3;
    pub(crate) const TOKENS: usize = Input::X2 + SIDE * SIDE / 16 * 3;
    pub(crate) const LEN: usize = Input::TOKENS + GRID * GRID * C;
}

/// The quarter's f32s (the image encoder's input).
const QUARTER: usize = SIDE * SIDE / 16 * 3;

/// The input for `picture` (1536 × 1536 × 3 in 0..1): normalised, halved
/// and quartered; the image encoder's tokens left at 0, and `more` zeros
/// after them.
pub fn input(picture: &[f32], more: usize) -> Vec<f32> {
    assert_eq!(picture.len(), SIDE * SIDE * 3);
    let mut out = Vec::with_capacity(Input::LEN + more);
    out.extend(picture.iter().map(|v| 2.0 * v - 1.0));
    let half = shrunk(&out[..Input::X1], SIDE, 2);
    let quarter = shrunk(&out[..Input::X1], SIDE, 4);
    out.extend(half);
    out.extend(quarter);
    out.resize(Input::LEN + more, 0.0);
    out
}

/// The quarter of an [`input`] (the image encoder's input).
pub fn quarter(input: &[f32]) -> &[f32] {
    &input[Input::X2..Input::X2 + QUARTER]
}

/// `input` with the image encoder's `tokens` of the quarter (its class
/// token not kept).
pub(crate) fn complete(input: &mut [f32], tokens: &[f32]) {
    input[Input::TOKENS..Input::LEN].copy_from_slice(tokens);
}

/// How far a plan takes Depth Pro ([`plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// The 35 patches' tokens after the patch encoder's last norm.
    Patches,
    /// The five encodings, finest first, in one buffer.
    Encodings,
    /// The decoder's output (768 × 768 × 256).
    Decoder,
    /// The head's inverse depths (1536 × 1536, a pixel's side by side).
    InverseDepth,
}

/// The buffers Depth Pro works in: three as large as the decoder's
/// output (`s`), one for the head's doubled map (`big`: twice that, or a
/// band of it where the head is made in `bands`), the encodings', and the
/// ViT's (in those and an attention buffer of its own); a network after it
/// may use them all but the encodings again.
pub(crate) struct Work {
    pub(crate) s: [usize; 3],
    pub(crate) big: usize,
    pub(crate) encodings: usize,
    bands: usize,
    vit: vit::Buffers,
}

impl Work {
    /// Its buffers, the head made in `bands` of rows (1: whole, `big`
    /// twice the decoder's output; more: `big` a band's, with the rows
    /// around it).
    pub(crate) fn new(p: &mut Plan, bands: usize) -> Work {
        let fine = encoder::SIDES[0] * encoder::SIDES[0] * 256;
        let s = [p.buffer(fine), p.buffer(fine), p.buffer(fine)];
        // The ViT's MLP works in it too.
        let doubled = decoder::head_rows(SIDE, bands) * SIDE * 128;
        let big = p.buffer(doubled.max(VIEWS * TOKENS * 4 * C));
        let att = p.buffer(VIEWS * TOKENS * C);
        let vit = vit::Buffers {
            x: s[2],
            xn: s[0],
            qkv: s[1],
            att,
            up: big,
            n: VIEWS * TOKENS,
            c: C,
            views: VIEWS,
        };
        Work {
            s,
            big,
            encodings: p.buffer(encoder::encodings_len()),
            bands,
            vit,
        }
    }
}

/// Depth Pro `dp` on its input (laid out as [`Input`] says in buffer
/// `input`) through `last`, in `work`; the inverse depths into `out`.
/// Where what `last` makes lies: its buffer and its f32s.
pub(crate) fn plan(
    p: &mut Plan,
    w: &dyn At,
    dp: DepthPro,
    (input, work): (usize, &Work),
    last: Stage,
    out: Img,
) -> (usize, usize) {
    let s = work.s;
    let enc = encoder::Work {
        vit: work.vit,
        scratch: [s[0], s[1]],
        encodings: work.encodings,
    };
    encoder::plan(p, w, dp, input, &enc);
    match last {
        Stage::Patches => return (work.vit.x, VIEWS * TOKENS * C),
        Stage::Encodings => return (work.encodings, encoder::encodings_len()),
        _ => {}
    }
    let encodings = encoder::encodings(work.encodings);
    let depth = Dpt::depth(dp).plan(p, w, &encodings, s);
    if last == Stage::Decoder {
        return (depth.buf, depth.pixels() * depth.c);
    }
    assert_eq!((out.h, out.w, out.c), (SIDE, SIDE, dp.outputs));
    let spare = *s.iter().find(|&&b| b != depth.buf).expect("a spare buffer");
    decoder::head(p, w, dp, depth, (spare, work.big, work.bands), out);
    (out.buf, out.pixels() * out.c)
}

/// `x` (`side × side` of three channels) shrunk by `k` (2 or 4) as
/// PyTorch's bilinear interpolate with that scale and the corners not
/// aligned: each output the mean of the two middle inputs of its `k × k`
/// along each axis.
fn shrunk(x: &[f32], side: usize, k: usize) -> Vec<f32> {
    assert!(k == 2 || k == 4, "shrunk by 2 or 4, not {k}");
    let o = side / k;
    let first = k / 2 - 1;
    let half = 0.5f32;
    let mut out = Vec::with_capacity(o * o * 3);
    for y in 0..o {
        for xx in 0..o {
            for c in 0..3 {
                let at = |dy: usize, dx: usize| {
                    x[((k * y + first + dy) * side + k * xx + first + dx) * 3 + c]
                };
                let top = half * at(0, 0) + half * at(0, 1);
                let bottom = half * at(1, 0) + half * at(1, 1);
                out.push(half * top + half * bottom);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halving_averages_and_quartering_takes_the_middle_two() {
        let side = 8;
        let x: Vec<f32> = (0..side * side * 3).map(|i| (i / 3) as f32).collect();
        let half = shrunk(&x, side, 2);
        // Pixel (0, 0): the mean of 0, 1, 8, 9.
        assert_eq!(half[0], 4.5);
        let quarter = shrunk(&x, side, 4);
        // Pixel (0, 1): rows 1, 2 and columns 5, 6.
        assert_eq!(quarter[3], (13.0 + 14.0 + 21.0 + 22.0) / 4.0);
    }

    #[test]
    fn the_input_is_normalised_and_shrunk() {
        let picture = vec![0.75f32; SIDE * SIDE * 3];
        let x = input(&picture, 1);
        assert_eq!(x.len(), Input::LEN + 1);
        assert_eq!(x[0], 0.5);
        assert_eq!(quarter(&x).len(), QUARTER);
        assert!(quarter(&x).iter().all(|&v| v == 0.5));
        assert_eq!(x[Input::LEN], 0.0);
    }
}
