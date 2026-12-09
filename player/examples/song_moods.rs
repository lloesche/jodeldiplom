//! A song's moods, section by section:
//!
//! ```text
//! cargo run --release -p jodeldiplom --example song_moods -- SONG_FOLDER...
//! ```
//!
//! Each SONG_FOLDER is a song's folder in the player's data folder (only
//! read). Its moods are the ones kept there, else heard here from its kept
//! stems by CLAP2-S on the GPU (kept nowhere; the checkpoint is setup's:
//! `JODEL_CLAP_MODEL`, else the data folder's). Its sections are where the
//! music lifts on its bars, as the backdrop finds them
//! (`gui::backdrop::music::sections`, from its analysis kept there); a song
//! with none is one section. For each section: its span, its energy and
//! brightness (-1..1, 0 where music is on average) and its five best words
//! with their lifts; then the whole song's, and how long the hearing took.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jodel_gpu::clap::GpuClap;
use jodel_gpu::Precision;
use jodel_tensors::SafeTensors;
use jodeldiplom::work::moods::{self, Moods, Summary};

/// The song's title and artist, as its folder's `info.txt` says them.
fn name(folder: &Path) -> String {
    let info = std::fs::read_to_string(folder.join("info.txt")).unwrap_or_default();
    let field = |key: &str| {
        info.lines()
            .find_map(|l| l.strip_prefix(key))
            .map(str::trim)
            .unwrap_or("?")
            .to_owned()
    };
    format!("{} - {}", field("Artist:"), field("Title:"))
}

/// Where the song's sections start (seconds), from its analysis kept.
fn sections(folder: &Path) -> Vec<f64> {
    let recipe = jodeldiplom::core::RhythmRecipe {
        methods: jodeldiplom::config::Config::default().methods_in_force(),
        stems: true,
    };
    let Some((analysis, waveform)) = jodeldiplom::work::rhythm::load(folder, &recipe) else {
        return Vec::new();
    };
    let bars: Vec<f64> = (analysis.downbeats.iter())
        .filter_map(|&i| analysis.beats.get(i).copied())
        .collect();
    jodeldiplom::gui::backdrop::music::sections(&waveform.mix, &bars)
}

fn line(what: &str, s: &Summary) -> String {
    let top: Vec<String> = (s.top(5).iter())
        .map(|(word, lift)| format!("{word} {lift:+.3}"))
        .collect();
    format!(
        "{what:>15}  energy {:+.2}  brightness {:+.2}  {}",
        s.energy,
        s.brightness,
        top.join(", ")
    )
}

fn main() -> Result<(), String> {
    let folders: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    if folders.is_empty() {
        return Err("give SONG_FOLDER...".into());
    }
    let mut model: Option<GpuClap> = None;
    for folder in &folders {
        println!("{}", name(folder));
        let started = Instant::now();
        let heard: Moods = match moods::load(folder) {
            Some(kept) => kept,
            None => {
                if !jodeldiplom::store::stems::is_kept(folder) {
                    println!("  no moods and no stems kept: passed over\n");
                    continue;
                }
                if model.is_none() {
                    let file = checkpoint()?;
                    let t = SafeTensors::open(&file)?;
                    let set_up = Instant::now();
                    model = Some(GpuClap::new(&t, Precision::Fast)?);
                    println!(
                        "  (the audio tower set up in {:.1} s)",
                        set_up.elapsed().as_secs_f64()
                    );
                }
                let gpu = model.as_ref().expect("made");
                let audio = moods::audio_of(Some(folder), Path::new(""))?;
                let read = started.elapsed();
                let mut tower = std::time::Duration::ZERO;
                let heard = moods::listen(
                    &audio,
                    &mut |clips| {
                        let t = Instant::now();
                        let e = gpu.embed(clips);
                        tower += t.elapsed();
                        e
                    },
                    &mut |_, _, _| {},
                )?;
                println!(
                    "  heard {:.0} s of audio in {:.2} s: stems read {:.2} s, {} windows (patches and tower {:.2} s, the tower alone {:.2} s)",
                    audio.len() as f64 / f64::from(jodel_gpu::clap::RATE),
                    started.elapsed().as_secs_f64(),
                    read.as_secs_f64(),
                    heard.windows.len(),
                    (started.elapsed() - read).as_secs_f64(),
                    tower.as_secs_f64()
                );
                heard
            }
        };
        let end = heard
            .windows
            .last()
            .map_or(0.0, |w| f64::from(w.start + w.seconds));
        let mut starts = vec![0.0];
        starts.extend(sections(folder).into_iter().filter(|&s| s > 1.0 && s < end));
        for (i, &from) in starts.iter().enumerate() {
            let to = starts.get(i + 1).copied().unwrap_or(end);
            if let Some(s) = heard.summary(from as f32, to as f32) {
                let span = format!("{}-{}", clock(from), clock(to));
                println!("{}", line(&span, &s));
            }
        }
        if let Some(s) = heard.song() {
            println!("{}\n", line("the song", &s));
        }
    }
    Ok(())
}

/// `seconds` as minutes and seconds.
fn clock(seconds: f64) -> String {
    let s = seconds.round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// The checkpoint: `JODEL_CLAP_MODEL`, else the data folder's (`JODEL_DATA`).
fn checkpoint() -> Result<PathBuf, String> {
    if let Some(file) = std::env::var_os("JODEL_CLAP_MODEL") {
        return Ok(file.into());
    }
    let data = std::env::var_os("JODEL_DATA").ok_or("set JODEL_CLAP_MODEL or JODEL_DATA")?;
    Ok(PathBuf::from(data).join("models").join(moods::MODEL_FILE))
}
