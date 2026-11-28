//! A song's story planned and drawn as the player makes it, with its
//! cover's look: the language model looks at the cover
//! (`jodeldiplom::work::story::look_at`) and writes the plan
//! (`jodeldiplom::work::story::plan`), then the text encoder and the image
//! model draw every picture of it (`jodeldiplom::work::story::draw::Drawing`),
//! each model loaded in turn and let go before the next.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example story_look -- SONG.json COVER.png SONG_FILE OUT --models DIR --vision MMPROJ
//! cargo run --release -p jodeldiplom --example story_look -- looks --models DIR --vision MMPROJ SONG.json COVER.png...
//! ```
//!
//! `SONG.json` is the song as the plan is made from it (a
//! `jodeldiplom::core::story::Song`), `COVER.png` its cover, `SONG_FILE`
//! its file (only its name, size and time are read, for the pictures'
//! seeds). `DIR` holds the story's models as setup puts them under
//! `story/` (`gemma-4-E4B-it-Q4_K_M.gguf`, `flux2-klein-4b-fp8/`,
//! `flux2-klein-4b/`, `qwen3-4b-fp8/`), `MMPROJ` the vision tower's file.
//! Into `OUT` go the plan (`plan.json`), the model's answers of the cover
//! (`cover-answer-0.txt`, `-1`), the cover's look as the prompts say it
//! (`cover-look.txt`), what was left out and mended (`mended.txt`), the
//! times (`times.txt`), every picture's prompt (`prompts.txt`), and the
//! pictures (in `scenes/`, as the player keeps them).
//!
//! `looks` only looks at each cover (a song's JSON before each cover's
//! PNG, the models loaded once): the answers, the look and what was left
//! out.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jodel_gpu::image::{Drawer, TextEncoder};
use jodel_gpu::{Gemma, GemmaVision, Precision};
use jodel_tensors::gguf::Gguf;
use jodeldiplom::core::story::{pictures, Song};
use jodeldiplom::work::scenes::SceneStore;
use jodeldiplom::work::story::draw::Drawing;
use jodeldiplom::work::story::{context, look_at, plan, StoryModel};

fn put(out: &Path, name: &str, text: &str) {
    durable::write_atomic(&out.join(name), text.as_bytes()).unwrap_or_else(|e| panic!("{e}"));
}

/// The value after `flag` in `args`.
fn after(args: &[String], flag: &str) -> Option<PathBuf> {
    (args.iter())
        .skip_while(|a| *a != flag)
        .nth(1)
        .map(PathBuf::from)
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("looks") {
        return looks(&args[1..]);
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
    let looked = look_at(&model, &song, &cover, room).unwrap_or_else(|f| panic!("{}", f.why()));
    let planned = plan(&model, &song, (looked.look.as_ref(), room), &mut |_| {});
    times += &format!(
        "looked and planned in {:.1} s (a context of {room})\n",
        started.elapsed().as_secs_f64()
    );
    for (k, w) in looked.turns.iter().enumerate() {
        times += &format!(
            "  the cover, turn {k}: {} prompt tokens in {:.2} s (the vision tower's time in the first), {} written in {:.1} s\n",
            w.prompt_tokens,
            w.prompt_time.as_secs_f64(),
            w.answer_tokens,
            w.answer_time.as_secs_f64()
        );
        put(&out, &format!("cover-answer-{k}.txt"), &w.text);
    }
    for t in &planned.tries {
        let w = &t.written;
        times += &format!(
            "  {}{} prompt tokens in {:.1} s, thought {}, {} written in {:.1} s\n",
            if t.follow_up.is_some() {
                "follow-up: "
            } else {
                ""
            },
            w.prompt_tokens,
            w.prompt_time.as_secs_f64(),
            w.thought_tokens,
            w.answer_tokens,
            w.answer_time.as_secs_f64()
        );
    }
    let notes = [&looked.notes[..], &planned.notes[..]].concat();
    put(&out, "mended.txt", &notes.join("\n"));
    drop(model);
    let plan = planned
        .plan
        .unwrap_or_else(|f| panic!("no plan: {}", f.why()));
    put(&out, "plan.json", &plan.to_json());
    if let Some(look) = &looked.look {
        put(&out, "cover-look.txt", &look.words());
    }
    let asks = pictures::pictures(&plan);
    let prompts: Vec<String> = (asks.portraits.iter().map(|a| ("portrait", a)))
        .chain(asks.scenes.iter().map(|a| ("scene", a)))
        .map(|(kind, a)| format!("{kind} {:?}: {}", a.refs, a.prompt))
        .collect();
    put(&out, "prompts.txt", &prompts.join("\n\n"));

    let store = SceneStore::new(out.join("scenes"), out.join("parts"));
    let drawing = Drawing::new(file, plan, &store);
    let started = Instant::now();
    let mut encoder = TextEncoder::load(&models.join("qwen3-4b-fp8"), Precision::Fast).unwrap();
    let mut encoded = drawing.encode(&mut encoder).unwrap();
    drop(encoder);
    times += &format!(
        "{} prompts encoded in {:.1} s\n",
        drawing.to_encode(),
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let (t, p) = (
        models.join("flux2-klein-4b-fp8"),
        models.join("flux2-klein-4b"),
    );
    let mut drawer = Drawer::load(&t, &p, Precision::Fast).unwrap();
    drawing
        .draw(&mut encoded, &mut drawer, &|| true, &mut |_| {})
        .unwrap();
    drawing.keep().unwrap();
    times += &format!("drawn in {:.1} s\n", started.elapsed().as_secs_f64());
    put(&out, "times.txt", &times);
    print!("{times}");
}

/// `looks`: each cover's look, the models loaded once.
fn looks(args: &[String]) {
    let (model, room, _) = open(args);
    let files: Vec<&String> = (args.iter())
        .filter(|a| a.ends_with(".json") || a.ends_with(".png"))
        .collect();
    for [song, cover] in files.as_chunks::<2>().0 {
        let song: Song = serde_json::from_str(&std::fs::read_to_string(song).unwrap()).unwrap();
        let picture = image::open(cover).unwrap().to_rgb8();
        let looked =
            look_at(&model, &song, &picture, room).unwrap_or_else(|f| panic!("{}", f.why()));
        println!("== {cover}");
        for w in &looked.turns {
            println!("{}", w.text.trim());
        }
        let words = looked.look.as_ref().map_or("none".into(), |l| l.words());
        println!("-- look: {words}");
        println!("-- notes: {}", looked.notes.join(" | "));
    }
}
