//! Turns an author's checkpoint into a weights file `jodel-rhythm` builds
//! in (`jodel_rhythm_tools::convert` says what each conversion keeps):
//!
//! ```text
//! cargo run --release -p jodel-rhythm-tools --bin convert -- MODEL CHECKPOINT OUTPUT [--f16]
//! ```
//!
//! `MODEL` one of `beat-this`, `keynet`, `fcpe`, `mini-bs-roformer`; the
//! values written as singles, or with `--f16` as halves. The built-in
//! files, from the workspace:
//!
//! ```text
//! convert beat-this small0.ckpt rhythm/models/beat_this_small.bin
//! convert keynet keynet.pt rhythm/models/keynet.bin
//! convert mini-bs-roformer model.safetensors rhythm/models/mini_bs_roformer.bin
//! convert fcpe fcpe_c_v001.pt fcpe-f32.bin
//! ```
//!
//! the last one the input of `pitch_pack`, which packs `models/pitch.bin`.
//! Each tensor's name and shape goes to the standard error, then the
//! count.

use std::path::Path;

use jodel_rhythm::nn::weights::encode;
use jodel_rhythm_tools::convert;
use jodel_tensors::{SafeTensors, TorchFile};

const USAGE: &str =
    "usage: convert beat-this|keynet|fcpe|mini-bs-roformer CHECKPOINT OUTPUT [--f16]";

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let half = args.iter().any(|a| a == "--f16");
    args.retain(|a| a != "--f16");
    let [model, input, output] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let input = Path::new(input);
    let torch = || TorchFile::open(input);
    let tensors = match model.as_str() {
        "beat-this" => convert::beat_this(&torch()?),
        "keynet" => convert::keynet(&torch()?),
        "fcpe" => convert::fcpe(&torch()?),
        "mini-bs-roformer" => convert::mini_bs_roformer(&SafeTensors::open(input)?),
        _ => return Err(USAGE.into()),
    }
    .map_err(|e| format!("{}: {e}", input.display()))?;
    let bytes = encode(&tensors, if half { 2 } else { 4 })?;
    durable::write_atomic(Path::new(output), &bytes).map_err(|e| format!("{output}: {e}"))?;
    let mut count = 0;
    for t in &tensors {
        eprintln!("{:60} {:?}", t.name, t.shape);
        count += t.values.len();
    }
    eprintln!("{} tensors, {count} values", tensors.len());
    Ok(())
}
