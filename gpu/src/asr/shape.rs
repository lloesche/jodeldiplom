//! What the pieces of one run make: their seconds through the
//! convolutions, the encoder's steps, the prompt's rows, the positions
//! each one's cache holds, and the room each buffer needs for them.

use std::collections::HashMap;

use jodel_lyrics::asr::{audio_steps, mel, piece_steps, text, Dims, BANDS, PIECE};
use jodel_lyrics::VOCALS_RATE;

use super::ops::blocks;
use super::{parts, Buf, CONV_BATCH, MAX_NEW, MAX_SECONDS, NEW_AT_ONCE, STEPS_A_READ};

/// The pieces of one run of a recogniser of sizes `d`: how many, each
/// `frames` frames long, and what that makes of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) d: Dims,
    pub(super) pieces: usize,
    pub(super) frames: usize,
    /// Each piece's seconds through the convolutions, and their frames.
    pub(super) images: usize,
    pub(super) width: usize,
    /// The encoder's steps a piece.
    pub(super) steps: usize,
    /// The prompt's rows a piece.
    pub(super) rows: usize,
    /// The positions each piece's cache holds: its prompt, room for
    /// [`MAX_NEW`] tokens alone ([`NEW_AT_ONCE`] together), and a read of
    /// steps ([`STEPS_A_READ`]) more.
    pub(super) positions: usize,
}

impl Shape {
    pub(super) fn new(d: &Dims, pieces: usize, frames: usize) -> Shape {
        Shape::with_room(d, pieces, frames, NEW_AT_ONCE)
    }

    /// [`Shape::new`] with room for `together` tokens a piece heard with
    /// others.
    pub(super) fn with_room(d: &Dims, pieces: usize, frames: usize, together: usize) -> Shape {
        let steps = audio_steps(frames);
        let rows = text::prompt(steps).len();
        let new = if pieces == 1 { MAX_NEW } else { together };
        Shape {
            d: *d,
            pieces,
            frames,
            images: frames.div_ceil(PIECE),
            width: frames.min(PIECE),
            steps,
            rows,
            positions: rows + new + STEPS_A_READ,
        }
    }

    /// f32s (u32s for the weights) each buffer needs for these pieces.
    pub(super) fn needs(&self, buf: Buf) -> usize {
        let (b, s, r, d) = (self.pieces, self.steps, self.rows, &self.d);
        let (conv, enc, dim, patch) = (d.conv, d.enc_dim, d.dim, 9 * d.conv);
        let (s1, s2, s3) = (
            self.width.div_ceil(2),
            self.width.div_ceil(2).div_ceil(2),
            piece_steps(self.width),
        );
        match buf {
            Buf::Pieces => b * self.images * mel::MELS * self.width,
            Buf::Conv1 => CONV_BATCH * 64 * s1 * conv,
            Buf::Patches => CONV_BATCH * 32 * s2 * patch,
            Buf::Conv2 => CONV_BATCH * 32 * s2 * conv,
            Buf::Conv3 => CONV_BATCH * BANDS * s3 * conv,
            Buf::Flat => CONV_BATCH * s3 * BANDS * conv,
            Buf::ConvOut => CONV_BATCH * s3 * enc,
            Buf::Hidden | Buf::Normed | Buf::Attn => b * s * enc,
            Buf::Qkv => b * s * 3 * enc,
            Buf::Up => b * s * d.enc_ff,
            Buf::Audio => b * s * dim,
            Buf::X | Buf::Xn => b * r * dim,
            Buf::QkvD => b * r * d.qkv(),
            Buf::AttnD => b * r * d.heads * d.head,
            Buf::Gu => b * r * 2 * d.ff,
            Buf::Act => b * r * d.ff,
            Buf::Cache => b * (self.cache() + parts(d)),
            Buf::Last => b * dim,
            Buf::Logits => b * d.vocab,
            Buf::Best => b * blocks(d) * 2,
            Buf::Tokens => b * self.positions,
            Buf::Weights | Buf::Small | Buf::Stats | Buf::Spare => 0,
        }
    }

    /// A piece's keys and values, in f32s.
    pub(super) fn cache(&self) -> usize {
        self.d.layers * self.positions * self.d.kv()
    }
}

/// The buffers whose sizes follow the pieces heard.
pub(super) const SIZED: [Buf; 24] = [
    Buf::Pieces,
    Buf::Conv1,
    Buf::Patches,
    Buf::Conv2,
    Buf::Conv3,
    Buf::Flat,
    Buf::ConvOut,
    Buf::Hidden,
    Buf::Normed,
    Buf::Qkv,
    Buf::Attn,
    Buf::Up,
    Buf::Audio,
    Buf::X,
    Buf::Xn,
    Buf::QkvD,
    Buf::AttnD,
    Buf::Gu,
    Buf::Act,
    Buf::Cache,
    Buf::Last,
    Buf::Logits,
    Buf::Best,
    Buf::Tokens,
];

/// The frames of a part of [`MAX_SECONDS`], the longest heard.
pub(super) fn longest() -> usize {
    mel::frames_of(MAX_SECONDS * VOCALS_RATE as usize)
}

/// The frames of a glimpse ([`jodel_lyrics::glimpses::GLIMPSE`]), the
/// pieces the buffers hold [`super::MOST_AT_ONCE`] of.
pub(super) fn glimpse() -> usize {
    mel::frames_of((jodel_lyrics::glimpses::GLIMPSE * f64::from(VOCALS_RATE)) as usize)
}

/// The room the buffers have: each sized one's f32s (for a part of
/// [`MAX_SECONDS`] alone and the most glimpses together), and how many
/// glimpses that is.
pub(super) struct Room {
    of: HashMap<Buf, usize>,
    /// The f32s read back at most.
    pub(super) staging: usize,
    /// The most pieces of a glimpse's length heard together.
    pub(super) most: usize,
}

impl Room {
    /// The room for as many glimpses together (at most `most`) of a
    /// recogniser of sizes `d` as keep their keys and values in
    /// `cache_bytes`, reading back at most `read` f32s besides.
    pub(super) fn new(d: &Dims, most: usize, cache_bytes: u64, read: usize) -> Room {
        let most = (1..=most)
            .rev()
            .find(|&b| (Shape::new(d, b, glimpse()).needs(Buf::Cache) * 4) as u64 <= cache_bytes)
            .unwrap_or(1);
        let alone = Shape::new(d, 1, longest());
        let together = Shape::new(d, most, glimpse());
        let of: HashMap<Buf, usize> = SIZED
            .iter()
            .map(|&b| (b, alone.needs(b).max(together.needs(b))))
            .collect();
        let staging = of[&Buf::Tokens].max(d.vocab).max(of[&Buf::Audio]).max(read);
        Room { of, staging, most }
    }

    /// The sized buffers and their f32s.
    pub(super) fn buffers(&self) -> impl Iterator<Item = (Buf, usize)> + '_ {
        self.of.iter().map(|(&b, &n)| (b, n))
    }

    /// Whether `shape`'s pieces fit.
    pub(super) fn fits(&self, shape: &Shape) -> bool {
        SIZED.iter().all(|&buf| shape.needs(buf) <= self.of[&buf])
            && shape.needs(Buf::Tokens) <= self.staging
    }

    /// How many pieces of `frames` frames are heard together: as many as
    /// fit, at most [`Room::most`].
    pub(super) fn at_once(&self, d: &Dims, frames: usize) -> usize {
        (1..=self.most)
            .rev()
            .find(|&b| self.fits(&Shape::new(d, b, frames)))
            .unwrap_or(1)
    }
}
