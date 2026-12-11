//! Packs the recogniser into our own file ([`jodel_lyrics::asr::packed`]):
//! its matrices at the bits `JODEL_ASR_BITS` gives them (as
//! `quant::bits_by` reads it; the player's recipe, `quant::shipped_bits`,
//! if unset), weighted by the calibration statistics in the file
//! `JODEL_ASR_STATS` names (the built-in ones for its sizes if none), the
//! rest as f32, and the vocabulary. The file is then read back as the
//! player reads it ([`PackedModel::open`]: sound, every tensor of the
//! recogniser there).
//!
//! ```text
//! cargo run --release -p jodel-lyrics --example asr_pack -- MODEL_DIR OUT.jdlasr
//! ```

use std::path::Path;
use std::time::Instant;

use jodel_lyrics::asr::packed::PackedModel;
use jodel_lyrics::asr::{checkpoint, quant, text, Dims};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let started = Instant::now();
    let dir = Path::new(&args[0]);
    let spec = std::env::var("JODEL_ASR_BITS").ok();
    let dims = Dims::open(dir).unwrap();
    let stats = match std::env::var_os("JODEL_ASR_STATS") {
        Some(p) => Some(quant::Statistics::from_bytes(&std::fs::read(p).unwrap()).unwrap()),
        None => quant::Statistics::built_in(&dims),
    };
    let bits = |name: &str| match &spec {
        Some(spec) => quant::bits_by(spec)(name),
        None => quant::shipped_bits(name),
    };
    let tensors = checkpoint(dir, &dims).unwrap();
    let vocab = text::Vocab::open(dir).unwrap();
    let packed = PackedModel::from_tensors(
        tensors.as_ref(),
        dims,
        vocab,
        bits,
        stats.as_ref(),
        |_, _| {},
    )
    .unwrap();
    packed.write(Path::new(&args[1])).unwrap();
    if let Err(e) = PackedModel::open(Path::new(&args[1])) {
        panic!("{}: not read back: {e}", args[1]);
    }
    let size = std::fs::metadata(&args[1]).map_or(0, |m| m.len());
    println!(
        "{}: {:.1} MB in {:.2?}",
        args[1],
        size as f64 / 1e6,
        started.elapsed()
    );
}
