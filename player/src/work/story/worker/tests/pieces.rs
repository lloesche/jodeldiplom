//! The story's pieces after its plan (`pictures`, `scene-spans`,
//! `scene-layers`) on stand-in models: a prompt changed draws its picture
//! alone, a new timing sets the spans alone, and what was drawn before
//! manifests is taken over, nothing drawn again.
#![expect(
    clippy::disallowed_methods,
    reason = "tests: a song as an older player left it, files aged"
)]

use std::time::Duration;

use super::*;
use crate::store::pieces::commit::{self, manifest_path};
use crate::store::pieces::registry::{PICTURES, SCENE_LAYERS, SCENE_SPANS, STORY_PLAN};
use crate::store::pieces::PieceId;

const DAY: Duration = Duration::from_secs(24 * 3600);

/// The manifest of `id` in the song's folder `song`, as its text.
fn manifest(song: &Path, id: PieceId) -> String {
    std::fs::read_to_string(manifest_path(song, id)).unwrap()
}

/// The file `path` made `age` old.
fn age(path: &Path, age: Duration) {
    let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    f.set_modified(std::time::SystemTime::now() - age).unwrap();
}

/// One song made by a round: its places, its path, its song's folder.
fn made(tag: &str) -> (TempDir, Places, PathBuf, PathBuf, Settled, Fakes) {
    let (dir, places, paths, settled) = setting(tag, 1);
    let fakes = Fakes::new();
    let (out, _rx) = outbox();
    assert_eq!(round_of(&[wanted(&paths[0])], &fakes, &places, &out), paths);
    fakes.took();
    let song = places.songs.folder(&paths[0]).unwrap();
    (dir, places, paths[0].clone(), song, settled, fakes)
}

/// The plan made again with one scene's prompt written otherwise: that
/// picture alone is drawn again, taken apart and made into every camera
/// model's Gaussians; the others stay as they
/// were, and the old one goes with the commit that leaves it unnamed.
#[test]
fn prompt_change_redraws_only_its_picture() {
    let (_dir, places, path, song, _, fakes) = made("prompt");
    let (out, _rx) = outbox();
    let before = Scenes::read(&song.join(crate::store::song::SCENES)).unwrap();
    commit::remove(&song, STORY_PLAN).unwrap();
    *fakes.board.lock().unwrap() = BOARD.replace("A lighthouse", "A tall lighthouse");
    assert_eq!(round_of(&[wanted(&path)], &fakes, &places, &out), [path]);
    let mut want = ["plan", "encode", &paint(SCENE), "cut"]
        .map(String::from)
        .to_vec();
    want.extend(three_d_log(1, 1));
    assert_eq!(fakes.took(), want, "its 3D made again alone too");
    let after = Scenes::read(&song.join(crate::store::song::SCENES)).unwrap();
    let changed: Vec<usize> = (0..before.scenes.len())
        .filter(|&k| before.scenes[k].picture != after.scenes[k].picture)
        .collect();
    assert_eq!(changed.len(), 1, "{changed:?}");
    let k = changed[0];
    assert!(!before.scenes[k].picture.exists(), "its old picture let go");
    assert!(!before.scenes[k].picture.with_extension("parts").exists());
    assert!(after.scenes.iter().all(|s| s.picture.is_file()));
}

/// What the pictures' seeds are drawn from not read now (`seeds.txt` held):
/// the song is not now, nothing drawn, no picture let go; read again, it
/// is made as it was.
#[test]
fn unreadable_seeds_draw_nothing_and_lose_nothing() {
    let (_dir, places, path, song, _, fakes) = made("seeds");
    let (out, rx) = outbox();
    let scenes = song.join(crate::store::song::SCENES);
    let kept = Scenes::read(&scenes).unwrap();
    let pictures = manifest(&song, PICTURES);
    let seeds = scenes.join(crate::work::scenes::SEEDS);
    std::fs::create_dir_all(&seeds).unwrap();
    round_of(&[wanted(&path)], &fakes, &places, &out);
    assert_eq!(fakes.took(), Vec::<String>::new(), "nothing drawn");
    assert!(of(&told(&rx), &path)
        .iter()
        .any(|n| n.starts_with("not now")));
    assert_eq!(manifest(&song, PICTURES), pictures);
    assert!(kept.scenes.iter().all(|s| s.picture.is_file()));
    std::fs::remove_dir(&seeds).unwrap();
    round_of(&[wanted(&path)], &fakes, &places, &out);
    assert_eq!(fakes.took(), Vec::<String>::new());
    assert_eq!(of(&told(&rx), &path), ["story"]);
    assert_eq!(manifest(&song, PICTURES), pictures);
}

/// The story's manifest damaged (cut in half): the plan it named is taken
/// over as it is, nothing planned nor drawn again; the damaged manifest is
/// set aside.
#[test]
fn a_damaged_story_manifest_plans_nothing_again() {
    let (_dir, places, path, song, _, fakes) = made("story-damaged");
    let (out, rx) = outbox();
    let file = manifest_path(&song, STORY_PLAN);
    let text = manifest(&song, STORY_PLAN);
    let plan = commit::read(&song, STORY_PLAN).unwrap().unwrap().outputs[0].clone();
    durable::write_atomic(&file, &text.as_bytes()[..text.len() / 2]).unwrap();
    round_of(&[wanted(&path)], &fakes, &places, &out);
    assert_eq!(
        fakes.took(),
        Vec::<String>::new(),
        "nothing planned nor drawn"
    );
    assert_eq!(of(&told(&rx), &path), ["story"]);
    let m = commit::read(&song, STORY_PLAN).unwrap().unwrap();
    assert_eq!(m.outputs[0], plan, "the same plan");
    assert!(m.adopted.is_some());
    let mut aside = file.into_os_string();
    aside.push(commit::DAMAGED);
    assert!(Path::new(&aside).is_file());
}

/// Lyrics timed anew: the spans committed anew, the plan, the pictures and
/// their parts byte for byte as they were, no model asked.
#[test]
fn retiming_rewrites_spans_keeps_pictures() {
    let (_dir, places, path, song, settled, fakes) = made("retimed");
    let (out, _rx) = outbox();
    let kept = [STORY_PLAN, PICTURES, SCENE_LAYERS].map(|id| manifest(&song, id));
    let spans = manifest(&song, SCENE_SPANS);
    let mut timed = lyrics(true, "I");
    for word in timed.lines.iter_mut().flat_map(|l| l.words.iter_mut()) {
        word.start = word.start.map(|t| t + 0.5);
        word.end = word.end.map(|t| t + 0.5);
    }
    *settled.lock().unwrap() = Ok(Some(timed));
    let again = StorySong {
        lyrics: 2,
        ..wanted(&path)
    };
    round_of(&[again], &fakes, &places, &out);
    assert_eq!(fakes.took(), Vec::<String>::new(), "no model asked");
    assert_eq!(
        [STORY_PLAN, PICTURES, SCENE_LAYERS].map(|id| manifest(&song, id)),
        kept
    );
    assert_ne!(manifest(&song, SCENE_SPANS), spans, "the spans set anew");
}

/// A song drawn before manifests (its pictures, their description, their
/// parts; an older plan's picture beside them): the first start's sweep
/// lets nothing go; the worker takes each piece over, nothing drawn,
/// described nor taken apart again, and the description kept before goes.
/// Then the picture no plan names is the sweep's (the owner's choice).
#[test]
fn pictures_and_parts_drawn_before_manifests_are_taken_over() {
    let (_dir, places, path, song, _, fakes) = made("before");
    let (out, rx) = outbox();
    let scenes = song.join(crate::store::song::SCENES);
    let kept = Scenes::read(&scenes).unwrap();
    // As an older player left it: no manifest after the plan's, the
    // description under its old name.
    let spans = commit::read(&song, SCENE_SPANS).unwrap().unwrap();
    let described = song.join(&spans.outputs[0].name);
    std::fs::rename(&described, scenes.join(crate::work::scenes::FILE)).unwrap();
    for id in [SCENE_LAYERS, SCENE_SPANS, PICTURES] {
        std::fs::remove_file(manifest_path(&song, id)).unwrap();
    }
    let older = scenes.join("scene-00-0123456789abcdef.png");
    std::fs::copy(&kept.scenes[0].picture, &older).unwrap();
    let all: Vec<PathBuf> = (std::fs::read_dir(&scenes).unwrap().flatten())
        .map(|e| e.path())
        .collect();
    for file in &all {
        age(file, DAY * 2);
    }
    assert_eq!(commit::sweep(&song, &crate::store::pieces::PIECES, DAY), 0);
    assert!(all.iter().all(|f| f.is_file()), "nothing swept first");
    round_of(&[wanted(&path)], &fakes, &places, &out);
    assert_eq!(fakes.took(), Vec::<String>::new(), "nothing made again");
    assert_eq!(of(&told(&rx), &path), ["story"]);
    for id in [PICTURES, SCENE_SPANS, SCENE_LAYERS] {
        assert!(manifest(&song, id).contains("\nadopted "), "{}", id.0);
    }
    assert!(!scenes.join(crate::work::scenes::FILE).exists());
    assert_eq!(Scenes::read(&scenes), Some(kept.clone()));
    let pictures = commit::read(&song, PICTURES).unwrap().unwrap();
    assert_eq!(pictures.outputs.len(), kept.scenes.len());
    // Taken over: marked new, so only the one no plan names is old enough.
    for file in all.iter().filter(|f| f.is_file()) {
        age(file, DAY * 2);
    }
    assert_eq!(commit::sweep(&song, &crate::store::pieces::PIECES, DAY), 1);
    assert!(!older.exists());
    assert!(kept.scenes.iter().all(|s| s.picture.is_file()));
    assert!((kept.scenes.iter()).all(|s| s.picture.with_extension("parts").is_file()));
}

/// A stand-in aligner: its maker as the test sets it, timing nothing (the
/// test keeps the timings it makes).
struct Aligner(Mutex<u32>);

impl crate::work::lyrics::WordTimer for Aligner {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> jodel_lyrics::Maker {
        jodel_lyrics::Maker::new("aligner", *self.0.lock().unwrap())
    }

    fn time(
        &self,
        _: &Path,
        _: &Lyrics,
        _: &jodel_lyrics::prepare::Text,
    ) -> Result<Lyrics, String> {
        Err("timed by the test".into())
    }
}

/// [`song`]'s text as LRCLIB gives it: each line with when it synced it.
fn found_text() -> Lyrics {
    let lrc: String = (song().lines.iter())
        .map(|l| {
            let (m, s) = ((l.start / 60.0).floor(), l.start % 60.0);
            format!("[{m:02}:{s:05.2}]{}\n", l.text)
        })
        .collect();
    Lyrics::parse_text(&lrc, Source::Lrclib)
}

/// `text` timed by the aligner of `version`, each line's words from its
/// synced start, `shift` seconds later.
fn timed_by(text: &Lyrics, version: u32, shift: f64) -> Lyrics {
    let mut timed = text.clone();
    for line in &mut timed.lines {
        let start = line.synced.map_or(0.0, |s| s.start) + shift;
        let n = line.words.len();
        for (k, word) in line.words.iter_mut().enumerate() {
            word.start = Some(start + k as f64 * 0.5);
            word.end = Some(start + k as f64 * 0.5 + 0.4);
        }
        assert!(n > 0);
    }
    timed.timing.origin =
        jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("aligner", version));
    timed
}

/// The aligner's new version, the whole way: the lyrics as the lyrics
/// worker keeps and settles them (`lyrics::settled`), the story on stand-in
/// models. While the words wait to be timed again, the story waits on the
/// timing kept (never the text as found): nothing is made. Timed anew, the
/// word timing and the spans are committed again; the plan, the pictures
/// and their parts stay byte for byte, no model asked.
#[test]
fn aligner_bump_end_to_end() {
    let (_dir, mut places, paths, _) = setting("aligner-bump", 1);
    let path = paths[0].clone();
    let song = places.songs.folder(&path).unwrap();
    let text = found_text();
    crate::work::lyrics::store::store_text(&song, &text).unwrap();
    crate::work::lyrics::store::store_timed(&song, &text, &timed_by(&text, 1, 0.0)).unwrap();
    let aligner = Arc::new(Aligner(Mutex::new(1)));
    let mut options = crate::work::lyrics::Options::new(false);
    options.songs = Some(places.songs.clone());
    options.timer = Some(aligner.clone());
    places.lyrics = Arc::new(move |p| crate::work::lyrics::settled(&options, p));
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let made = round_of(&[wanted(&path)], &fakes, &places, &out);
    assert_eq!(made, std::slice::from_ref(&path));
    assert!(!fakes.took().is_empty());
    told(&rx);
    let drawn = [STORY_PLAN, PICTURES, SCENE_LAYERS];
    let kept = drawn.map(|id| manifest(&song, id));
    let files = |id| {
        let m = commit::read(&song, id).unwrap().unwrap();
        (m.outputs.iter())
            .map(|o| std::fs::read(song.join(&o.name)).unwrap())
            .collect::<Vec<_>>()
    };
    let bytes = drawn.map(files);
    let (spans, timing) = (
        manifest(&song, SCENE_SPANS),
        manifest(&song, crate::store::pieces::registry::WORD_TIMING),
    );
    // The aligner a version on: the timing kept no longer stands, and
    // waits to be made again; the story waits on it.
    *aligner.0.lock().unwrap() = 2;
    let again = |n| StorySong {
        lyrics: n,
        ..wanted(&path)
    };
    round_of(&[again(2)], &fakes, &places, &out);
    assert_eq!(
        fakes.took(),
        Vec::<String>::new(),
        "nothing made while it waits"
    );
    assert_eq!(of(&told(&rx), &path), ["story"]);
    assert_eq!(drawn.map(|id| manifest(&song, id)), kept);
    assert_eq!(manifest(&song, SCENE_SPANS), spans);
    // Timed anew (the words a little later).
    crate::work::lyrics::store::store_timed(&song, &text, &timed_by(&text, 2, 0.5)).unwrap();
    assert_ne!(
        manifest(&song, crate::store::pieces::registry::WORD_TIMING),
        timing
    );
    round_of(&[again(3)], &fakes, &places, &out);
    assert_eq!(fakes.took(), Vec::<String>::new(), "no model asked");
    assert_eq!(of(&told(&rx), &path), ["story"]);
    assert_eq!(
        drawn.map(|id| manifest(&song, id)),
        kept,
        "plan, pictures, parts"
    );
    assert_eq!(drawn.map(files), bytes, "byte for byte");
    assert_ne!(manifest(&song, SCENE_SPANS), spans, "the spans set anew");
}
