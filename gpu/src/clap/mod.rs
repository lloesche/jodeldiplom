//! CLAP2-S (LAION, Apache-2.0: `laion/clap2-small-audioxl-s1B`), a
//! contrastive model of sound and text: a clip of audio and a caption that
//! fits it land near each other in one 512-wide space, so a clip's cosine
//! with a caption says how well the caption fits.
//!
//! - [`mel`]: a clip (32 kHz mono, up to 30 s) as the audio tower's
//!   patches, on the processor;
//! - [`GpuClap`] (`audio.rs`): the audio tower on the GPU, on the vision
//!   network's kernels;
//! - `TextTower` (`text.rs`) and its `Tokenizer` (`tokens.rs`), behind the
//!   `dev-tools` feature: the text tower on the processor, for the tables
//!   of captions' embeddings made once (the player runs only the audio
//!   tower).
//!
//! Both towers come from the one checkpoint (`open_clip_model.safetensors`,
//! OpenCLIP's names).

mod audio;
pub mod mel;
#[cfg(feature = "dev-tools")]
mod text;
#[cfg(feature = "dev-tools")]
mod tokens;

pub use audio::{GpuClap, BATCH, MOST_COLUMNS};
pub use mel::{patches, Patches, RATE};
#[cfg(feature = "dev-tools")]
pub use text::TextTower;
#[cfg(feature = "dev-tools")]
pub use tokens::{Tokenizer, CONTEXT};

/// The shared space's width.
pub const DIM: usize = 512;

/// The checkpoint's file as setup names it in the models' folder (the
/// authors' `open_clip_model.safetensors`).
pub const FILE: &str = "clap2-small.safetensors";

/// `v` scaled to length one (zeros stay zeros).
pub fn normalised(mut v: Vec<f32>) -> Vec<f32> {
    let len = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if len > 0.0 {
        for x in &mut v {
            *x = (f64::from(*x) / len) as f32;
        }
    }
    v
}

/// The cosine of `a` and `b`.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| -> f64 {
        x.iter()
            .zip(y)
            .map(|(&p, &q)| f64::from(p) * f64::from(q))
            .sum()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(f64::MIN_POSITIVE)
}
