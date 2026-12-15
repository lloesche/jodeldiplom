//! The mood words' table (`player/src/work/moods/words.txt`), made by our
//! own CLAP2-S text tower:
//!
//! ```text
//! cargo run --release -p jodeldiplom --features dev-tools --example clap_words -- CLAP_DIR [SONG_FOLDER...]
//! ```
//!
//! CLAP_DIR holds the model's checkpoint (`open_clip_model.safetensors`, or
//! setup's `clap2-small.safetensors`) and its `tokenizer.json`, from
//! `laion/clap2-small-audioxl-s1B`. Each word's captions
//! ([`words::TEMPLATES`]) and each axis pole's ([`words::AXES`]) are
//! embedded, averaged and made of length one. With song folders (the
//! player's, only read), each word's prior and each axis's prior and
//! spread are worked out from their windows: the moods kept in a folder,
//! else heard here from its kept stems by the audio tower on the GPU (kept
//! nowhere); a folder with neither is passed over. Without, the priors of
//! the table there now are kept where its words are the same, else 0 (the
//! spreads 1).

use std::path::{Path, PathBuf};

use jodel_gpu::clap::{self, GpuClap, TextTower, Tokenizer};
use jodel_gpu::Precision;
use jodel_tensors::SafeTensors;
use jodeldiplom::work::moods::{self, words};
use words::{Axis, Table, Word};

/// The mean of `vs` (each of length one), made of length one.
fn mean(vs: &[Vec<f32>]) -> Vec<f32> {
    let mut sum = vec![0.0f32; words::DIM];
    for v in vs {
        for (s, x) in sum.iter_mut().zip(v) {
            *s += x;
        }
    }
    clap::normalised(sum)
}

fn checkpoint(dir: &Path) -> Result<SafeTensors, String> {
    let file = ["open_clip_model.safetensors", clap::FILE]
        .iter()
        .map(|f| dir.join(f))
        .find(|f| f.exists())
        .ok_or_else(|| format!("no checkpoint in {}", dir.display()))?;
    SafeTensors::open(&file)
}

/// Each song's window embeddings: kept, or heard from its stems.
fn embeddings(t: &SafeTensors, folders: &[PathBuf]) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let mut model = None;
    let mut out = Vec::new();
    for folder in folders {
        if let Some(kept) = moods::load(folder) {
            out.push(kept.windows.into_iter().map(|w| w.embedding).collect());
            continue;
        }
        if !jodeldiplom::store::stems::is_kept(folder) {
            eprintln!("{}: no moods and no stems, passed over", folder.display());
            continue;
        }
        if model.is_none() {
            model = Some(GpuClap::new(t, Precision::Fast)?);
        }
        let gpu = model.as_ref().expect("made");
        let audio = moods::audio_of(Some(folder), Path::new(""))?;
        let heard = moods::listen(&audio, &mut |clips| gpu.embed(clips), &mut |_, _, _| {})?;
        eprintln!("{}: {} windows", folder.display(), heard.windows.len());
        out.push(heard.windows.into_iter().map(|w| w.embedding).collect());
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("give CLAP_DIR")?);
    let folders: Vec<PathBuf> = args.map(PathBuf::from).collect();
    let t = checkpoint(&dir)?;
    let tokenizer = Tokenizer::open(&dir.join("tokenizer.json"))?;
    let tower = TextTower::new(&t)?;
    let embed = |captions: &[String]| -> Result<Vec<f32>, String> {
        let tokens: Vec<Vec<u32>> = captions.iter().map(|c| tokenizer.tokens(c)).collect();
        Ok(mean(&tower.embed(&tokens)?))
    };
    let mut table = Table {
        words: Vec::new(),
        axes: Vec::new(),
        prior_over: (0, 0),
    };
    for word in words::WORDS {
        let captions: Vec<String> = (words::TEMPLATES.iter())
            .map(|t| words::caption(t, word))
            .collect();
        table.words.push(Word {
            name: word.to_owned(),
            prior: 0.0,
            embedding: embed(&captions)?,
        });
    }
    for (name, high, low) in words::AXES {
        let owned = |c: [&str; 3]| c.map(str::to_owned);
        table.axes.push(Axis {
            name: name.to_owned(),
            high: embed(&owned(high))?,
            low: embed(&owned(low))?,
            prior: 0.0,
            spread: 1.0,
        });
    }
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/work/moods/words.txt");
    let songs = embeddings(&t, &folders)?;
    let windows: Vec<&Vec<f32>> = songs.iter().flatten().collect();
    if !windows.is_empty() {
        let n = windows.len() as f32;
        let raw: Vec<(Vec<f32>, Vec<f32>)> = windows.iter().map(|e| table.raw(e)).collect();
        for (i, w) in table.words.iter_mut().enumerate() {
            w.prior = raw.iter().map(|r| r.0[i]).sum::<f32>() / n;
        }
        for (i, a) in table.axes.iter_mut().enumerate() {
            a.prior = raw.iter().map(|r| r.1[i]).sum::<f32>() / n;
            let var = raw.iter().map(|r| (r.1[i] - a.prior).powi(2)).sum::<f32>() / n;
            // Two deviations: most windows land within -1..1.
            a.spread = (2.0 * var.sqrt()).max(1e-4);
        }
        table.prior_over = (songs.len(), windows.len());
    } else if let Some(old) = std::fs::read_to_string(&file)
        .ok()
        .and_then(|text| Table::from_text(&text).ok())
    {
        for (w, o) in table.words.iter_mut().zip(&old.words) {
            w.prior = o.prior;
        }
        for (a, o) in table.axes.iter_mut().zip(&old.axes) {
            a.prior = o.prior;
            a.spread = o.spread;
        }
        table.prior_over = old.prior_over;
    }
    durable::write_atomic(&file, table.to_text().as_bytes()).map_err(|e| e.to_string())?;
    println!(
        "{}: {} words, {} axes, priors over {} songs ({} windows)",
        file.display(),
        table.words.len(),
        table.axes.len(),
        table.prior_over.0,
        table.prior_over.1
    );
    Ok(())
}
