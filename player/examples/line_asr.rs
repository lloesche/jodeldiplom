//! Real transcripts for measuring line breaks: each song's voice heard by
//! the player's own speech recogniser and timed by its aligner, exactly as
//! a song without lyrics is in the player, written to OUT_DIR/ID.json with
//! the song's beats and bars: `{"words": [[text, start, end], ...],
//! "first": [line starts as first cut], "beats": [...], "downbeats": [...]}`.
//!
//! Each line of LIST is a voice folder (`voice.wav`, 16 kHz mono float);
//! the song is the one its `meta.json` names, else the one whose lyrics
//! key the folder is named by (found among the cached analyses). Its beats
//! come from a cached analysis of it, else from analysing it (the file is
//! only read).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example line_asr -- DATA_DIR LIST OUT_DIR
//! ```

use jodel_lyrics::aligner::{Aligner, Current, Recording};
use jodel_lyrics::speech::Acoustic;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "research/wav.rs"]
mod wav;

fn json_text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Every kept analysis, of the songs the index knows: its song's path,
/// what made it (its key line), its text and its song's key.
fn analyses(data: &Path) -> Vec<(String, String, String, String)> {
    use jodeldiplom::store::song;
    let songs = song::Songs::open(data.join(song::SONGS));
    let mut out = Vec::new();
    for (path, key) in songs.known() {
        let Ok(text) = fs::read_to_string(songs.folder_of(key).join(song::BEATS)) else {
            continue;
        };
        let Some(made) = text.lines().find_map(|l| l.strip_prefix("key ")) else {
            continue;
        };
        let made = made.to_owned();
        out.push((path.to_string_lossy().into_owned(), made, text, key.hex()));
    }
    out
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = Path::new(&args[0]);
    let list = fs::read_to_string(&args[1]).unwrap();
    let out = Path::new(&args[2]);
    let models = data.join("models");
    let asr = jodel_lyrics::asr::packed::PackedModel::open(
        &models.join(jodeldiplom::work::lyrics::models::ASR_FILE),
    )
    .and_then(|p| jodel_gpu::GpuAsr::new(&p))
    .expect("the speech recogniser on the GPU");
    let cpu = jodel_lyrics::speech::Wav2Vec2::open(
        &models.join(jodeldiplom::work::lyrics::models::MODEL_FILE),
    )
    .unwrap();
    let speech: Arc<dyn Acoustic + Send + Sync> =
        Arc::new(jodel_gpu::GpuSpeech::new(&cpu).expect("the speech model on the GPU"));
    let cached = analyses(data);
    let recipe = jodeldiplom::core::RhythmRecipe {
        methods: vec![jodel_rhythm::Method::Flux, jodel_rhythm::Method::Network],
        stems: false,
    };
    for line in list.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let dir = Path::new(line.trim_start_matches('\u{feff}'));
        let id = dir.file_name().unwrap().to_string_lossy().into_owned();
        let target = out.join(format!("{id}.json"));
        if target.exists() {
            continue;
        }
        // The song: its meta's path, else the cached analysis whose song
        // the folder's lyrics key names.
        let song: Option<PathBuf> = fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|m| jodel_tensors::json::Json::parse(m.trim_start_matches('\u{feff}')))
            .and_then(|j| j.get("path").and_then(|p| p.as_str()).map(PathBuf::from))
            .or_else(|| {
                cached
                    .iter()
                    .find(|(_, _, _, key)| *key == id)
                    .map(|(s, ..)| PathBuf::from(s))
            });
        let Some(song) = song else {
            println!("{id}: no song found");
            continue;
        };
        let song_text = song.to_string_lossy().into_owned();
        let analysis = cached
            .iter()
            .filter(|(s, ..)| *s == song_text)
            .find_map(|(_, key, text, _)| jodeldiplom::work::rhythm::from_text(key, text))
            .or_else(|| jodeldiplom::work::rhythm::analyze_file(&song, &recipe).ok());
        let voice = wav::read_wav(&dir.join("voice.wav")).expect("the voice");
        let heard = match asr.transcribe(&voice) {
            Ok(h) => h,
            Err(e) => {
                println!("{id}: not heard: {e}");
                continue;
            }
        };
        let text = jodel_lyrics::lines::transcript_lyrics(
            &heard,
            jodeldiplom::work::lyrics::timer::asr_maker(),
        );
        let glimpses = asr.glimpses(&voice).unwrap_or_default();
        let pitch = jodeldiplom::work::lyrics::timer::voice_pitch(&voice);
        let emissions = speech.emissions(&voice);
        let recording = Recording {
            voice: &voice,
            pitch: &pitch,
            transcript: &heard,
            glimpses: &glimpses,
            emissions: emissions.as_ref(),
        };
        let timed = Current
            .align(&recording, &text, None)
            .expect("the current aligner always times");
        let mut words = Vec::new();
        let mut first = Vec::new();
        for l in &timed.lines {
            if l.words.is_empty() {
                continue;
            }
            first.push(words.len().to_string());
            for w in &l.words {
                let (s, e) = (w.start.unwrap_or(0.0), w.end.unwrap_or(0.0));
                words.push(format!("[{},{s:.3},{e:.3}]", json_text(&w.text)));
            }
        }
        let (beats, downbeats) = analysis.map_or((Vec::new(), Vec::new()), |a| {
            (
                a.beats
                    .iter()
                    .map(|b| format!("{b:.3}"))
                    .collect::<Vec<_>>(),
                a.downbeats
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>(),
            )
        });
        let json = format!(
            "{{\"words\":[{}],\"first\":[{}],\"beats\":[{}],\"downbeats\":[{}]}}\n",
            words.join(","),
            first.join(","),
            beats.join(","),
            downbeats.join(",")
        );
        durable::write_atomic(&target, json.as_bytes()).unwrap();
        println!("{id}: {} words, {} beats", words.len(), beats.len());
    }
}
