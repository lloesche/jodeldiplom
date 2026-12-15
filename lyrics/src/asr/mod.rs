//! Qwen3-ASR (Apache 2.0, by Alibaba's Qwen team; the player's is
//! `Qwen/Qwen3-ASR-1.7B`, the 0.6B reads the same way): configuration
//! ([`Dims`]), log-mel frontend ([`mel`]), vocabulary ([`text`]), packed
//! quantised weight format ([`packed`], [`quant`]), and transcript chunking
//! (`parts`), run on the GPU by `jodel_gpu::GpuAsr`.
//!
//! It writes what is sung, in any of 30 languages, as text: not a
//! replacement for fetched lyrics (it gets a quarter to a third of a
//! song's words wrong), but enough to tell whether fetched lyrics fit a
//! recording and where their lines are.

mod dims;
pub mod mel;
pub mod packed;
mod parts;
pub mod quant;
pub mod text;
mod weights;

pub use dims::{Dims, DIMS_WORDS};
pub use parts::{
    loop_start, parts_of, transcribe_parts, Part, Transcript, PART_LEAST, PART_SECONDS,
};
pub use weights::{checkpoint, checkpoint_shapes};

/// Frames of features a piece.
pub const PIECE: usize = 100;
/// Pieces an attention window of the encoder.
pub const WINDOW_PIECES: usize = 8;
/// The encoder's sinusoidal positions (more than a piece needs).
pub const MAX_POSITIONS: usize = 1500;

/// The bands of the encoder's steps, after the convolutions.
pub const BANDS: usize = piece_steps(mel::MELS);

/// The projection of the encoder's flattened steps as the checkpoint has it
/// (`[outputs][channel·16 + band]`), its inputs band-major instead, as the
/// steps are flattened: `[outputs][band·channels + channel]`.
pub(crate) fn band_major(raw: &[f32], conv: usize) -> Vec<f32> {
    let width = conv * BANDS;
    if width == 0 {
        return Vec::new();
    }
    let mut rows = vec![0.0f32; raw.len()];
    for o in 0..raw.len() / width {
        for c in 0..conv {
            for b in 0..BANDS {
                rows[o * width + b * conv + c] = raw[o * width + c * BANDS + b];
            }
        }
    }
    rows
}

/// The encoder's steps for a piece of `frames` frames (three stride-2
/// convolutions with padding 1).
pub const fn piece_steps(frames: usize) -> usize {
    frames.div_ceil(2).div_ceil(2).div_ceil(2)
}

/// The encoder's steps for `frames` frames of features.
pub fn audio_steps(frames: usize) -> usize {
    (frames / PIECE) * piece_steps(PIECE) + piece_steps(frames % PIECE)
}

/// Sinusoidal positions, `[position][dim]`: sines then cosines of
/// timescales from 1 to 10,000.
pub fn sinusoids(length: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let step = 10_000f64.ln() / (half - 1) as f64;
    let mut out = vec![0.0f32; length * dim];
    for t in 0..length {
        for i in 0..half {
            let a = t as f64 * (-step * i as f64).exp();
            out[t * dim + i] = a.sin() as f32;
            out[t * dim + half + i] = a.cos() as f32;
        }
    }
    out
}

/// The index of the largest value.
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_is_thirteen_steps() {
        assert_eq!(piece_steps(100), 13);
        assert_eq!(audio_steps(2000), 260);
        assert_eq!(audio_steps(2050), 260 + 7);
        assert_eq!(audio_steps(1), 1);
    }

    #[test]
    fn the_positions_start_with_sines_of_zero() {
        let p = sinusoids(3, 8);
        assert_eq!(&p[..8], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        assert!((p[8] - 1f32.sin()).abs() < 1e-6);
    }
}
