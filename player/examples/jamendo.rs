//! The evidence of a hand-marked dataset laid out as JamendoLyrics is
//! (`set/dev.txt` and `set/held.txt`, a recording key a line;
//! `repo/mp3/ID.mp3`), captured once from the original recordings with the
//! installed models in `MODELS`, on the GPU: each one's voice separated,
//! what the recogniser heard in it (in its parts and in glimpses), its
//! pitch and the speech model's emissions at full precision, as
//! `CAPTURES/ID.bin` (the `alignment` example's captures). The aligners
//! then time on these without the networks (the `marked` example). No
//! annotation is read.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example jamendo -- DATASET MODELS CAPTURES
//! ```
//!
//! A capture already there is checked and kept, so a run stopped part way
//! goes on where it was. Use a new `CAPTURES` for other models or audio.
#[path = "alignment/record.rs"]
mod record;
use jodeldiplom::work::lyrics::evidence::Capture;
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [dataset, models, out] = args.as_slice() else {
        return Err("jamendo DATASET MODELS SCRATCH".into());
    };
    durable::create_dir_all(out)?;
    for split in ["dev", "held"] {
        for id in fs::read_to_string(dataset.join("set").join(format!("{split}.txt")))?.lines() {
            if id.contains(['/', '\\', ':']) || id.is_empty() {
                return Err("invalid recording key".into());
            }
            let dest = out.join(format!("{id}.bin"));
            if dest.exists() {
                Capture::load(&dest)?;
                continue;
            }
            let mp3 = dataset.join("repo/mp3").join(format!("{id}.mp3"));
            println!("{split} {id}");
            let (voice, _) = jodeldiplom::work::voice::separate_16k(&mp3, false)?;
            record::record_voice(models, voice, &dest)?;
        }
    }
    Ok(())
}
