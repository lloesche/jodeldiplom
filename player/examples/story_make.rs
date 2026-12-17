//! Songs' stories made end to end as the player makes them, into a folder
//! of their own: each song's plan by Gemma in its two steps
//! (`jodeldiplom::work::story::StoryJob::run`, its model log beside its
//! plan), then every scene's picture encoded and drawn
//! (`jodeldiplom::work::story::draw::Drawing`), each model loaded once for
//! all the songs, as a round of the stories' thread does. The lyrics are
//! read from a data folder as the player keeps them, nothing written
//! there.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example story_make -- OUT --models DIR --data PARENT SONG_FILE...
//! ```
//!
//! `DIR` holds `gemma-4-E4B-it-Q4_K_M.gguf`, `flux2-klein-4b-fp8/`,
//! `flux2-klein-4b/`, `felt-flux2-klein-4b.safetensors` and
//! `qwen3-4b-fp8/`; `PARENT` is the data folder's parent (its index must
//! know the songs). Into `OUT` go `songs/`, a folder a song as in the data
//! folder (the plans and their model logs, the pictures and their
//! description), and `OUT/sheet.json`: each song's
//! scenes with their start, first line, prompt and picture, for a contact
//! sheet.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jodel_gpu::image::{Drawer, TextEncoder};
use jodel_gpu::{Gemma, Precision};
use jodeldiplom::core::story::{Plan, Song};
use jodeldiplom::store::cache::{LYRICS_TEXT, LYRICS_TIMED};
use jodeldiplom::store::dirs::Data;
use jodeldiplom::work::scenes::SceneStore;
use jodeldiplom::work::story::draw::Drawing;
use jodeldiplom::work::story::{context, StoryJob, StoryModel};
use serde_json::{json, Value};

fn after(args: &[String], flag: &str) -> PathBuf {
    let at = args.iter().position(|a| a == flag).expect(flag);
    PathBuf::from(&args[at + 1])
}

/// The song of the file `path`, its lyrics as the data folder keeps them
/// (our word times, else the text with its source's times), read only.
fn song_of(path: &Path, data: &Data) -> Song {
    // Its headers read (nothing kept: read only).
    let info = jodeldiplom::store::song::headers(path).expect("the song's file");
    let songs = jodeldiplom::store::song::Songs::open(data.songs());
    let key = songs.lookup(path).expect("a song the index knows");
    let folder = songs.folder_of(key);
    let read = |ext: &str| std::fs::read_to_string(folder.join(format!("lyrics.{ext}"))).ok();
    let source = jodel_lyrics::Source::Unknown;
    let timed = read("timed.lrc").and_then(|t| {
        let body = LYRICS_TIMED.body(t.trim_start_matches('\u{feff}'))?;
        Some(jodel_lyrics::Lyrics::parse(body, source.clone()))
    });
    let text = || {
        read("lrc").and_then(|t| {
            let body = LYRICS_TEXT.body(t.trim_start_matches('\u{feff}'))?;
            Some(jodel_lyrics::Lyrics::parse_text(body, source.clone()))
        })
    };
    let lyrics = (timed.filter(|l| !l.is_empty()).or_else(text)).unwrap_or(jodel_lyrics::Lyrics {
        lines: Vec::new(),
        source: source.clone(),
        timing: Default::default(),
    });
    Song::of(&info, path, &lyrics)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(&args[0]);
    let models = after(&args, "--models");
    let data = Data::chosen(Some(&after(&args, "--data"))).expect("the data folder");
    let flags = ["--models", "--data"];
    let files: Vec<PathBuf> = (args.iter().enumerate().skip(1))
        .filter(|(k, a)| !a.starts_with("--") && !flags.contains(&args[k - 1].as_str()))
        .map(|(_, a)| PathBuf::from(a))
        .collect();
    let store = SceneStore::new(jodeldiplom::store::song::Songs::open(out.join("songs")));

    let language = models.join("gemma-4-E4B-it-Q4_K_M.gguf");
    let model = StoryModel {
        gemma: Gemma::open(&language, Precision::Fast).expect("Gemma"),
    };
    let context = context(&language).expect("a context");
    let mut made: Vec<(PathBuf, Song, Plan)> = Vec::new();
    for file in &files {
        let song = song_of(file, &data);
        let started = Instant::now();
        let folder = store.songs().folder(file).expect("the song read");
        let job = StoryJob::new(file.clone(), song.clone(), folder);
        let planned = job.run(&model, context, &mut |story| {
            if let jodeldiplom::core::prep::Story::Words(words) = story {
                print!("{words}");
            }
        });
        let seconds = started.elapsed().as_secs_f64();
        match planned {
            Ok(plan) => {
                println!(
                    "{}: {} scenes in {seconds:.0} s",
                    song.title,
                    plan.scenes.len()
                );
                made.push((file.clone(), song, plan));
            }
            Err(failure) => println!("{}: no story: {}", song.title, failure.why()),
        }
    }
    drop(model);

    let drawings: Vec<Drawing> = (made.iter())
        .map(|(file, song, plan)| {
            Drawing::new(
                file.clone(),
                (song, plan, &jodeldiplom::store::pieces::views::lines(song)),
                &store.songs().folder(file).expect("the song read"),
            )
            .expect("its pictures' seeds read")
        })
        .collect();
    let started = Instant::now();
    let mut encoder =
        TextEncoder::load(&models.join("qwen3-4b-fp8"), Precision::Fast).expect("the encoder");
    let mut encoded: Vec<_> = (drawings.iter())
        .map(|d| d.encode(&mut encoder).expect("encoded"))
        .collect();
    drop(encoder);
    println!(
        "prompts encoded in {:.0} s",
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let (t, p) = (
        models.join("flux2-klein-4b-fp8"),
        models.join("flux2-klein-4b"),
    );
    let style = models.join("felt-flux2-klein-4b.safetensors");
    let mut drawer = Drawer::load(&t, &p, Some(&style), Precision::Fast).expect("the drawer");
    for (drawing, encoded) in drawings.iter().zip(&mut encoded) {
        drawing
            .draw(encoded, &mut drawer, &|| true, &mut |_| {})
            .expect("drawn");
        drawing.keep().expect("described");
    }
    drop(drawer);
    println!("pictures drawn in {:.0} s", started.elapsed().as_secs_f64());

    let songs: Vec<Value> = (made.iter())
        .map(|(file, song, plan)| {
            let kept = store.scenes_of(file).expect("its scenes");
            let spans = jodeldiplom::core::story::spans(song, plan);
            let scenes: Vec<Value> = (plan.scenes.iter().zip(&spans).zip(&kept.scenes))
                .map(|((s, (start, end)), k)| {
                    json!({"first_line": s.first_line, "line": song.lines[s.first_line].text,
                           "start": start, "end": end, "prompt": s.prompt, "picture": k.picture})
                })
                .collect();
            json!({"title": song.title, "artist": song.artist, "lines": song.lines.len(), "scenes": scenes})
        })
        .collect();
    let sheet = serde_json::to_string_pretty(&json!({ "songs": songs })).expect("JSON");
    durable::write_atomic(&out.join("sheet.json"), sheet.as_bytes()).expect("the sheet");
}
