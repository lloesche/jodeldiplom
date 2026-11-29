//! A song's story planned and drawn as the player makes it, with its
//! cover's people: the language model looks at the cover
//! (`jodeldiplom::work::story::before_plan`: who the artist is, who is on the
//! cover), reads the lyrics and writes the
//! plan (`jodeldiplom::work::story::plan`), then the text encoder and the
//! image model draw every picture of it
//! (`jodeldiplom::work::story::draw::Drawing`), each model loaded in turn
//! and let go before the next.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example story_look -- SONG.json COVER.png SONG_FILE OUT --models DIR --vision MMPROJ
//! cargo run --release -p jodeldiplom --example story_look -- looks --models DIR --vision MMPROJ SONG.json COVER.png...
//! cargo run --release -p jodeldiplom --example story_look -- sheet OUT --models DIR --vision MMPROJ [--data PARENT] [--whole SONG_FILE] SONG_FILE...
//! ```
//!
//! `SONG.json` is the song as the plan is made from it (a
//! `jodeldiplom::core::story::Song`), `COVER.png` its cover, `SONG_FILE`
//! its file (only its name, size and time are read, for the pictures'
//! seeds). `DIR` holds the story's models as setup puts them under
//! `story/` (`gemma-4-E4B-it-Q4_K_M.gguf`, `flux2-klein-4b-fp8/`,
//! `flux2-klein-4b/`, `felt-flux2-klein-4b.safetensors`, `qwen3-4b-fp8/`),
//! `MMPROJ` the vision tower's file.
//! Into `OUT` go the plan (`plan.json`), the model's answer of the cover
//! (`artist-answer.txt`: who the artist is; `cover-answer.txt`: who is on the
//! cover),
//! the answers of the reading and the plan
//! (`answer-0.txt`, ...), what was left out and mended (`mended.txt`), the
//! times (`times.txt`), every picture's prompt (`prompts.txt`), and the
//! pictures (in `scenes/`, as the player keeps them).
//!
//! `looks` only looks at each cover (a song's JSON before each cover's
//! PNG, the models loaded once): the answer, who is on it and what was
//! left out.
//!
//! `sheet` plans each song's file as the player does (its tags and cover
//! from the file, its lyrics as the data folder keeps them: the one in
//! `--data`, the parent the settings' `data_folder` names, else in the
//! system's place), the language model loaded once, then
//! draws one picture of each (its first chorus's scene, else its middle
//! one) and every picture of the `--whole` song, the text encoder and the
//! image model each loaded once. Into `OUT` go a folder of each song (its
//! cover, its plan and answers as above, its pictures in `scenes/`) and
//! `sheet.json`: each song's cover, its picture, its kind and switches, the
//! scene's lines, its focal element, the plan's times, and the whole
//! song's pictures with its cast's looks.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jodel_gpu::image::{Drawer, TextEncoder};
use jodel_gpu::{Gemma, GemmaVision, Precision};
use jodel_tensors::gguf::Gguf;
use jodeldiplom::core::story::{pictures, Plan, Song};
use jodeldiplom::store::dirs::Data;
use jodeldiplom::work::scenes::{SceneStore, Scenes};
use jodeldiplom::work::story::draw::Drawing;
use jodeldiplom::work::story::{before_plan, context, plan, Looked, Planned, StoryModel};

fn put(out: &Path, name: &str, text: &str) {
    durable::write_atomic(&out.join(name), text.as_bytes()).unwrap_or_else(|e| panic!("{e}"));
}

/// The value after `flag` in `args`; none where `flag` is not given. A
/// flag given without a value (last, or before another flag) is an error,
/// never taken as not given.
fn after(args: &[String], flag: &str) -> Option<PathBuf> {
    let at = args.iter().position(|a| a == flag)?;
    match args.get(at + 1) {
        Some(value) if !value.starts_with("--") => Some(PathBuf::from(value)),
        _ => panic!("{flag} wants a value"),
    }
}

/// The language model and its eyes from `models` and `vision`, and the
/// context the card gives them.
fn open(args: &[String]) -> (StoryModel, usize, PathBuf) {
    let models = after(args, "--models").expect("--models DIR");
    let vision = after(args, "--vision").expect("--vision MMPROJ");
    let language = models.join("gemma-4-E4B-it-Q4_K_M.gguf");
    let file = Gguf::open(&vision).unwrap();
    let model = StoryModel {
        gemma: Gemma::open(&language, Precision::Fast).unwrap(),
        eyes: GemmaVision::new(&file).unwrap(),
    };
    let eyes = GemmaVision::footprint(&file).unwrap().total();
    let room = context(&language, eyes).unwrap();
    (model, room, models)
}

/// The times of `looked` and `planned`, a line each turn, and the answers
/// and what was mended put into `out`.
fn record(out: &Path, looked: &Looked, planned: &Planned) -> String {
    let mut times = String::new();
    for (what, w) in &looked.turns {
        times += &format!(
            "  the {what}: {} prompt tokens in {:.2} s (the cover's: the vision tower's time in it), {} written in {:.1} s\n",
            w.prompt_tokens,
            w.prompt_time.as_secs_f64(),
            w.answer_tokens,
            w.answer_time.as_secs_f64()
        );
        put(out, &format!("{what}-answer.txt"), &w.text);
    }
    for (k, t) in planned.tries.iter().enumerate() {
        let w = &t.written;
        times += &format!(
            "  {}{} prompt tokens in {:.1} s, thought {} in {:.1} s, {} written in {:.1} s\n",
            if t.follow_up.is_some() {
                "follow-up: "
            } else {
                ""
            },
            w.prompt_tokens,
            w.prompt_time.as_secs_f64(),
            w.thought_tokens,
            w.thought_time.as_secs_f64(),
            w.answer_tokens,
            w.answer_time.as_secs_f64()
        );
        put(out, &format!("answer-{k}.txt"), &w.text);
    }
    let notes = [&looked.notes[..], &planned.notes[..]].concat();
    put(out, "mended.txt", &notes.join("\n"));
    times
}

/// Every picture's prompt of `plan` put into `out`.
fn prompts(out: &Path, plan: &Plan) {
    let asks = pictures::pictures(plan);
    let prompts: Vec<String> = (asks.portraits.iter().map(|a| ("portrait", a)))
        .chain(asks.scenes.iter().map(|a| ("scene", a)))
        .map(|(kind, a)| format!("{kind} {:?}: {}", a.refs, a.prompt))
        .collect();
    put(out, "prompts.txt", &prompts.join("\n\n"));
}

/// `drawings` drawn, the text encoder and the image model of `models`
/// each loaded once; the times, in words.
fn draw_all(models: &Path, drawings: &[Drawing]) -> String {
    let started = Instant::now();
    let mut encoder = TextEncoder::load(&models.join("qwen3-4b-fp8"), Precision::Fast).unwrap();
    let mut encoded: Vec<_> = (drawings.iter())
        .map(|d| d.encode(&mut encoder).unwrap())
        .collect();
    drop(encoder);
    let prompts: usize = drawings.iter().map(Drawing::to_encode).sum();
    let mut times = format!(
        "{prompts} prompts encoded in {:.1} s\n",
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let (t, p) = (
        models.join("flux2-klein-4b-fp8"),
        models.join("flux2-klein-4b"),
    );
    let style = models.join("felt-flux2-klein-4b.safetensors");
    let mut drawer = Drawer::load(&t, &p, Some(&style), Precision::Fast).unwrap();
    for (drawing, encoded) in drawings.iter().zip(&mut encoded) {
        drawing
            .draw(encoded, &mut drawer, &|| true, &mut |_| {})
            .unwrap();
        drawing.keep().unwrap();
    }
    times += &format!("drawn in {:.1} s\n", started.elapsed().as_secs_f64());
    times
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("looks") => return looks(&args[1..]),
        Some("sheet") => return sheet(&args[1..]),
        _ => {}
    }
    let (song, cover, file, out) = (
        &args[0],
        &args[1],
        PathBuf::from(&args[2]),
        PathBuf::from(&args[3]),
    );
    let song: Song = serde_json::from_str(&std::fs::read_to_string(song).unwrap()).unwrap();
    let cover = image::open(cover).unwrap().to_rgb8();
    let mut times = String::new();

    let started = Instant::now();
    let (model, room, models) = open(&args);
    times += &format!(
        "language model and vision tower loaded in {:.1} s\n",
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let looked =
        before_plan(&model, &song, Some(&cover), room).unwrap_or_else(|f| panic!("{}", f.why()));
    let planned = plan(&model, &song, (&looked, room), &mut |_| {});
    times += &format!(
        "looked and planned in {:.1} s (a context of {room})\n",
        started.elapsed().as_secs_f64()
    );
    times += &record(&out, &looked, &planned);
    drop(model);
    let plan = planned
        .plan
        .unwrap_or_else(|f| panic!("no plan: {}", f.why()));
    put(&out, "plan.json", &plan.to_json());
    prompts(&out, &plan);
    let store = SceneStore::new(out.join("scenes"), out.join("parts"));
    times += &draw_all(&models, &[Drawing::new(file, plan, &store)]);
    put(&out, "times.txt", &times);
    print!("{times}");
}

/// `looks`: each cover's people, the models loaded once.
fn looks(args: &[String]) {
    let (model, room, _) = open(args);
    let files: Vec<&String> = (args.iter())
        .filter(|a| a.ends_with(".json") || a.ends_with(".png"))
        .collect();
    for [song, cover] in files.as_chunks::<2>().0 {
        let song: Song = serde_json::from_str(&std::fs::read_to_string(song).unwrap()).unwrap();
        let picture = image::open(cover).unwrap().to_rgb8();
        let looked = before_plan(&model, &song, Some(&picture), room)
            .unwrap_or_else(|f| panic!("{}", f.why()));
        println!("== {cover}");
        for (_, w) in &looked.turns {
            println!("{}", w.text.trim());
        }
        println!("-- people: {}", looked.people.join(" | "));
        println!("-- notes: {}", looked.notes.join(" | "));
    }
}

/// The song of the file `path` as the player plans it: its tags, its
/// lyrics as the data folder `data` keeps them (our word times, else the
/// text with its source's times); and its cover.
fn song_of(path: &Path, data: &Data) -> (Song, Option<image::RgbImage>) {
    use jodeldiplom::work::lyrics::store::{cache_key, Cache, Kept};
    let info = jodel_playback::source::probe(path).unwrap();
    let cache = Cache::new(data.lyrics());
    let key = cache_key(path).expect("the file's key");
    let lyrics = cache.timed(&key).or(match cache.text(&key) {
        Kept::Current(lyrics) => Some(lyrics),
        _ => None,
    });
    let lyrics = lyrics.unwrap_or_else(|| jodel_lyrics::Lyrics {
        lines: Vec::new(),
        source: jodel_lyrics::Source::Unknown,
        timing: Default::default(),
    });
    let song = Song::of(&info, &lyrics);
    let cover = (info.cover.as_ref()).and_then(|c| jodeldiplom::work::art::decode(&c.data));
    (song, cover)
}

/// The scene a sheet shows of `plan`: its first chorus's (a scene of a
/// section named a chorus, else the first scene a later one shows again),
/// else its middle one drawn.
fn chosen(plan: &Plan) -> usize {
    let drawn: Vec<usize> = (0..plan.scenes.len())
        .filter(|&k| plan.scenes[k].same_as.is_none())
        .collect();
    let chorus =
        (drawn.iter().copied()).find(|&k| plan.scenes[k].section.to_lowercase().contains("chorus"));
    let again = (drawn.iter().copied()).find(|&k| plan.scenes.iter().any(|s| s.same_as == Some(k)));
    chorus.or(again).unwrap_or(drawn[drawn.len() / 2])
}

/// `plan` with its scene `k` alone (its characters only those it shows):
/// the one picture of a sheet.
fn one_scene(plan: &Plan, k: usize) -> Plan {
    let mut one = plan.clone();
    let scene = plan.scenes[k].clone();
    one.characters
        .retain(|c| scene.characters.contains(&c.name));
    one.scenes = vec![scene];
    one
}

/// A song of the sheet as planned: its file, its folder, the song, its
/// plan, how long planning took, and who the model knows its artist as
/// (said with the name: for the sheet only).
struct Sheeted {
    file: PathBuf,
    dir: PathBuf,
    song: Song,
    plan: Plan,
    planning: f64,
    artist: Option<String>,
}

/// `sheet`: each song of its files planned (the language model loaded
/// once), then one picture of each and every picture of the `--whole`
/// song drawn (the text encoder and the image model each loaded once),
/// `sheet.json` written.
fn sheet(args: &[String]) {
    let out = PathBuf::from(&args[0]);
    let whole = after(args, "--whole");
    let data = Data::chosen(after(args, "--data").as_deref()).expect("a data folder");
    let flags = ["--models", "--vision", "--whole", "--data"];
    let files: Vec<PathBuf> = (args[1..].iter().enumerate())
        .filter(|(k, a)| !a.starts_with("--") && !flags.contains(&args[*k].as_str()))
        .map(|(_, a)| PathBuf::from(a))
        .collect();
    let started = Instant::now();
    let (model, room, models) = open(args);
    let mut times = format!(
        "language model and vision tower loaded in {:.1} s (a context of {room})\n",
        started.elapsed().as_secs_f64()
    );
    let mut planned = Vec::new();
    for (n, file) in files.iter().enumerate() {
        let (song, cover) = song_of(file, &data);
        let dir = out.join(format!("{n:02}"));
        if let Some(cover) = &cover {
            let mut png = Vec::new();
            cover
                .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
                .unwrap();
            durable::write_atomic(&dir.join("cover.png"), &png).unwrap();
        }
        put(
            &dir,
            "song.json",
            &serde_json::to_string_pretty(&song).unwrap(),
        );
        let began = Instant::now();
        let looked = before_plan(&model, &song, cover.as_ref(), room)
            .unwrap_or_else(|f| panic!("{}", f.why()));
        let looking = began.elapsed().as_secs_f64();
        let began = Instant::now();
        let made = plan(&model, &song, (&looked, room), &mut |_| {});
        let planning = began.elapsed().as_secs_f64();
        let turns = record(&dir, &looked, &made);
        let line = format!(
            "{} - {}: cover {looking:.1} s, reading and plan {planning:.1} s\n{turns}",
            song.artist, song.title
        );
        print!("{line}");
        times += &line;
        put(&dir, "times.txt", &line);
        let plan = made
            .plan
            .unwrap_or_else(|f| panic!("{}: no plan: {}", song.title, f.why()));
        put(&dir, "plan.json", &plan.to_json());
        prompts(&dir, &plan);
        let artist = looked.artist.as_ref().map(|a| a.said());
        planned.push(Sheeted {
            file: file.clone(),
            dir,
            song,
            plan,
            planning,
            artist,
        });
    }
    drop(model);
    let mut drawings = Vec::new();
    for Sheeted {
        file, dir, plan, ..
    } in &planned
    {
        let store = SceneStore::new(dir.join("scenes"), dir.join("parts"));
        let drawn = match whole.as_deref() == Some(file.as_path()) {
            true => plan.clone(),
            false => one_scene(plan, chosen(plan)),
        };
        drawings.push(Drawing::new(file.clone(), drawn, &store));
    }
    times += &draw_all(&models, &drawings);
    let mut rows = Vec::new();
    for (sheeted, drawing) in planned.iter().zip(&drawings) {
        let Sheeted {
            file,
            dir,
            song,
            plan,
            planning,
            artist,
        } = sheeted;
        let is_whole = whole.as_deref() == Some(file.as_path());
        let k = chosen(plan);
        let store = SceneStore::new(dir.join("scenes"), dir.join("parts"));
        let folder = store.folder(&jodeldiplom::work::scenes::song_key(drawing.path()));
        let kept = Scenes::read(&folder).expect("the scenes drawn");
        let pictures: Vec<PathBuf> = kept.scenes.iter().map(|s| s.picture.clone()).collect();
        let s = &plan.scenes[k];
        let lines: Vec<&str> = (song.lines.get(s.first_line..=s.last_line))
            .unwrap_or_default()
            .iter()
            .map(|l| l.text.as_str())
            .collect();
        let r = &plan.reading;
        rows.push(serde_json::json!({
            "title": song.title,
            "artist": song.artist,
            "known": artist,
            "cover": dir.join("cover.png"),
            "picture": pictures[if is_whole { k } else { 0 }],
            "kind": r.kind(),
            "cast": r.cast.name(),
            "people": r.people,
            "world": r.world.name(),
            "overridden": r.overridden,
            "about": r.about,
            "section": s.section,
            "lines": lines.join(" / "),
            "focal": s.focal,
            "size": s.size,
            "prompt": s.prompt,
            "planning_seconds": planning,
            "whole": is_whole.then(|| serde_json::json!({
                "pictures": pictures,
                "scenes": plan.scenes,
                "characters": plan.characters,
            })),
        }));
    }
    put(
        &out,
        "sheet.json",
        &serde_json::to_string_pretty(&rows).unwrap(),
    );
    put(&out, "times.txt", &times);
    print!("{times}");
}
