//! The data folder's old layout (a folder a kind, each file named by a
//! hash of its song's path, size and time: [`cache::LAYOUT`] 1) taken to
//! a folder a song ([`crate::store::song`], [`cache::LAYOUT`] 2), once,
//! by the data mover ([`crate::store::mover`]: a `songs` line in its
//! journal while it is under way).
//!
//! The old names cannot be turned back into songs, so the songs are found
//! first: every song an old analysis names (its key line holds the file's
//! path, size and time), every song an old file of lyric edits names, and
//! every song in the session and the queues saved. Each one that can be
//! read now is read once for its key (through the index, which keeps it),
//! and the old names of its files are worked out from its path, size and
//! time as they are now. Then:
//!
//! - **Its files move into its folder**, renamed to their names there:
//!   `analyses/<h>.txt`/`.wave` to `beats.txt`/`beats.wave` (the newest
//!   where it had several recipes), `stems/<h>.stems` to `stems.bin`,
//!   `lyrics/<h>.lrc`/`.none`/`.timed.lrc`/`.edited.lrc` to
//!   `lyrics.lrc`/…, `lyric-edits/<h>.txt` to `lyric-edits.txt`,
//!   `loudness/<h>.txt` to `loudness.txt`, `stories/<h>.txt` and its model
//!   logs to `story.txt`/`story.model.txt`/…, `scenes/<h>/` to `scenes/`
//!   (with `seeds.txt` holding `<h>`, so its pictures are not drawn again:
//!   [`crate::work::scenes::SEEDS`]), and each of its pictures' parts
//!   `scene-parts/<picture's hash>.parts` beside the picture.
//! - **What is left is dropped where it can be made again**: the files of
//!   a song gone, changed since they were made (made for other bytes), or
//!   not found; every `shine/` file (its name hashes the words as timed
//!   and the melody too: it is measured again).
//! - **The user's own and the drawn scenes left over are kept**: lyric
//!   edits and scene folders no song was found for move, as they are, to
//!   `unmatched/` in the data folder (nothing reads them there).
//! - **While no song can be read** (the music's disk not there), it waits:
//!   nothing moves, and it is tried again at the next start.
//!
//! It is journaled: the plan (every file's move, or that it goes) is
//! written whole ([`PLAN`]) before the first file moves, then carried out
//! a file at a time; each step can be done again (a file gone is moved
//! already; one already where it goes wins, the old one goes). Interrupted
//! anywhere, the next start goes on with the plan written; once it is
//! carried out the old folders go, then the plan, then the journal's line.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::store::cache;
use crate::store::song;

/// The old layout's folders, in the data folder.
pub const OLD: [&str; 9] = [
    "analyses",
    "stems",
    "lyrics",
    "lyric-edits",
    "loudness",
    "shine",
    "stories",
    "scenes",
    "scene-parts",
];

/// The plan's file, in the data folder.
pub const PLAN: &str = "rekey-plan.txt";

/// Where the user's own left over goes, in the data folder.
pub const UNMATCHED: &str = "unmatched";

/// Whether the data folder `data` is (or still has some) in the old
/// layout, or a plan of taking it over is under way.
pub fn needed(data: &Path) -> bool {
    data.join(PLAN).exists() || OLD.iter().any(|d| data.join(d).exists())
}

/// A step of the plan: a file moved, or dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Moved from the first to the second.
    Move(PathBuf, PathBuf),
    /// Removed.
    Drop(PathBuf),
}

impl Step {
    fn line(&self) -> String {
        match self {
            Step::Move(from, to) => format!("move\t{}\t{}\n", from.display(), to.display()),
            Step::Drop(file) => format!("drop\t{}\n", file.display()),
        }
    }

    fn parse(line: &str) -> Option<Step> {
        let mut parts = line.split('\t');
        match (parts.next()?, parts.next()?, parts.next()) {
            ("move", from, Some(to)) => Some(Step::Move(from.into(), to.into())),
            ("drop", file, None) => Some(Step::Drop(file.into())),
            _ => None,
        }
    }
}

/// How a run of it ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Ended {
    /// Done: the old layout is gone.
    Done,
    /// No song could be read: tried again at the next start.
    Waits,
}

/// Takes the data folder `data` (its settings folder `settings`: the
/// session and the queues) to the new layout, as far as it goes, telling
/// `progress` the steps done and in all. Why it stopped, where a file
/// could not be moved (it goes on at the next start).
pub fn run(
    data: &Path,
    settings: &Path,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Ended, String> {
    let plan_file = data.join(PLAN);
    let steps = match read_plan(&plan_file) {
        Some(steps) => steps,
        None => {
            if !OLD.iter().any(|d| data.join(d).exists()) {
                return Ok(Ended::Done);
            }
            let Some(steps) = plan(data, settings) else {
                return Ok(Ended::Waits);
            };
            let text: String = steps.iter().map(Step::line).collect();
            durable::write_atomic(&plan_file, cache::LAYOUT.wrap(&text).as_bytes())
                .map_err(|e| format!("{}: {e}", plan_file.display()))?;
            steps
        }
    };
    carry_out(&steps, progress)?;
    for old in OLD {
        prune(&data.join(old));
    }
    if let Some(left) = OLD.iter().map(|d| data.join(d)).find(|d| d.exists()) {
        return Err(format!("{} could not be emptied", left.display()));
    }
    match fs::remove_file(&plan_file) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            Err(format!("{}: {e}", plan_file.display()))
        }
        _ => Ok(Ended::Done),
    }
}

/// The plan written in `file`, if there is one (of this layout).
fn read_plan(file: &Path) -> Option<Vec<Step>> {
    let text = fs::read_to_string(file).ok()?;
    let body = cache::LAYOUT.body(&text)?;
    Some(body.lines().filter_map(Step::parse).collect())
}

/// Carries `steps` out, each as many times as it takes (see the module).
fn carry_out(steps: &[Step], progress: &mut dyn FnMut(usize, usize)) -> Result<(), String> {
    let gone =
        |p: &Path| matches!(fs::symlink_metadata(p), Err(e) if e.kind() == io::ErrorKind::NotFound);
    for (done, step) in steps.iter().enumerate() {
        progress(done, steps.len());
        let failed = |e: io::Error, p: &Path| format!("{}: {e}", p.display());
        match step {
            Step::Move(from, to) => {
                if gone(from) {
                    continue;
                }
                if !gone(to) {
                    // Already there: the one there is the newer.
                    fs::remove_file(from).map_err(|e| failed(e, from))?;
                    continue;
                }
                let dir = to.parent().unwrap_or(Path::new("."));
                durable::create_dir_all(dir).map_err(|e| failed(e, dir))?;
                durable::rename_durable(from, to).map_err(|e| failed(e, from))?;
            }
            Step::Drop(file) => match fs::remove_file(file) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(failed(e, file)),
                _ => {}
            },
        }
    }
    progress(steps.len(), steps.len());
    Ok(())
}

/// Removes the empty folders under `dir`, and `dir` if it is left empty.
fn prune(dir: &Path) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            prune(&entry.path());
        }
    }
    let _ = fs::remove_dir(dir);
}

/// What the old layout named a song's file, `what` (none: its lyrics and
/// scenes): its identity `PATH SIZE NANOS` and `what`, hashed.
fn old_name(identity: &str, what: Option<&str>) -> String {
    cache::name(&match what {
        Some(what) => format!("{identity} {what}"),
        None => identity.to_owned(),
    })
}

/// The key lines of the old files in `dir` (`.txt`), each with its file.
fn key_lines(dir: &Path) -> Vec<(String, PathBuf)> {
    (fs::read_dir(dir).into_iter().flatten().flatten())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .filter_map(|p| {
            let text = fs::read_to_string(&p).ok()?;
            let line = text.lines().find_map(|l| l.strip_prefix("key "))?;
            Some((line.to_owned(), p))
        })
        .collect()
}

/// The old analyses in `data`, each by the identity (`PATH SIZE NANOS`)
/// of the file it was made of: the newest where there are several.
fn old_analyses(data: &Path) -> HashMap<String, PathBuf> {
    let mut newest: HashMap<String, (Option<std::time::SystemTime>, PathBuf)> = HashMap::new();
    // Its key: `PATH SIZE NANOS vVERSION METHODS`.
    for (key, file) in key_lines(&data.join("analyses")) {
        let Some(identity) = key.rsplitn(3, ' ').nth(2) else {
            continue;
        };
        let made = fs::metadata(&file).and_then(|m| m.modified()).ok();
        let older = (newest.get(identity)).is_some_and(|(was, _)| *was >= made);
        if !older {
            newest.insert(identity.to_owned(), (made, file));
        }
    }
    newest
        .into_iter()
        .map(|(id, (_, file))| (id, file))
        .collect()
}

/// The songs the old layout in `data` (its `analyses`, by identity) and
/// the settings in `settings` name: each one's path.
fn songs_named(data: &Path, settings: &Path, analyses: &HashMap<String, PathBuf>) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    for identity in analyses.keys() {
        if let Some(path) = identity.rsplitn(3, ' ').nth(2) {
            found.push(path.into());
        }
    }
    // A file of lyric edits': `PATH SIZE`.
    for (key, _) in key_lines(&data.join("lyric-edits")) {
        if let Some((path, _)) = key.rsplit_once(' ') {
            found.push(path.into());
        }
    }
    let mut lists = vec![settings.join("session.m3u8")];
    lists.extend(
        (fs::read_dir(settings.join("queues"))
            .into_iter()
            .flatten()
            .flatten())
        .map(|e| e.path()),
    );
    for list in lists {
        if let Some(session) = crate::store::session::Session::load(&list) {
            found.extend(session.queue);
        }
    }
    let mut seen = HashSet::new();
    found.retain(|p| seen.insert(p.clone()));
    found
}

/// The plan of taking `data` over (see the module); none while no song
/// can be read.
fn plan(data: &Path, settings: &Path) -> Option<Vec<Step>> {
    let songs_dir = data.join(song::SONGS);
    let analyses = old_analyses(data);
    let parts = old_parts(data);
    let named = songs_named(data, settings, &analyses);
    let mut steps = Vec::new();
    let mut planned: HashSet<PathBuf> = HashSet::new();
    let mut read = 0;
    for path in &named {
        let Some((size, nanos)) = song::stamp(path) else {
            continue;
        };
        let Some(key) = song::find(&songs_dir, path) else {
            continue;
        };
        read += 1;
        let identity = format!("{} {size} {nanos}", path.display());
        let folder = key.folder(&songs_dir);
        let mut to = |from: PathBuf, into: PathBuf| {
            if from.is_file() && planned.insert(from.clone()) {
                steps.push(Step::Move(from, into));
            }
        };
        let lyrics = old_name(&identity, None);
        for ext in ["lrc", "none", "timed.lrc", "edited.lrc"] {
            to(
                data.join("lyrics").join(format!("{lyrics}.{ext}")),
                folder.join(format!("{}.{ext}", song::LYRICS)),
            );
        }
        let stems = old_name(
            &identity,
            Some(&format!("stems v{}", jodel_playback::stem_file::FORMAT)),
        );
        to(
            data.join("stems").join(format!("{stems}.stems")),
            folder.join(song::STEMS),
        );
        let loudness = old_name(&identity, Some("loudness"));
        to(
            data.join("loudness").join(format!("{loudness}.txt")),
            folder.join(song::LOUDNESS),
        );
        let story = old_name(&identity, Some("story"));
        for ext in [
            "txt",
            "model.txt",
            "model-previous.txt",
            "model-unfinished.txt",
        ] {
            to(
                data.join("stories").join(format!("{story}.{ext}")),
                folder.join(format!("story.{ext}")),
            );
        }
        let edits = cache::name(&format!("{} {size}", path.display()));
        to(
            data.join("lyric-edits").join(format!("{edits}.txt")),
            folder.join(song::LYRIC_EDITS),
        );
        if let Some(analysis) = analyses.get(&identity) {
            to(analysis.with_extension("wave"), folder.join(song::WAVE));
            to(analysis.clone(), folder.join(song::BEATS));
        }
        let scenes = data.join("scenes").join(&lyrics);
        if scenes.is_dir() {
            plan_scenes(&parts, &scenes, &folder.join(song::SCENES), &mut to);
            // Its pictures were drawn with seeds from its old name: kept,
            // so they are found and not drawn again.
            let seeds = folder.join(song::SCENES).join(crate::work::scenes::SEEDS);
            if let Err(e) = durable::write_atomic(&seeds, format!("{lyrics}\n").as_bytes()) {
                crate::trace::note(format_args!("rekey: {}: {e}", seeds.display()));
            }
        }
    }
    if !named.is_empty() && read == 0 {
        return None;
    }
    // The record of the last analyses, beside the songs.
    let recent = data.join("analyses").join("recent-analyses.txt");
    if recent.is_file() && planned.insert(recent.clone()) {
        steps.push(Step::Move(recent, songs_dir.join("recent-analyses.txt")));
    }
    // What is left: the user's own (and the scenes drawn) kept apart, the
    // rest dropped.
    for old in OLD {
        for file in files_under(&data.join(old)) {
            if planned.contains(&file) {
                continue;
            }
            let kept = old == "lyric-edits" || old == "scenes";
            match file.strip_prefix(data) {
                Ok(rest) if kept => {
                    steps.push(Step::Move(file.clone(), data.join(UNMATCHED).join(rest)))
                }
                _ => steps.push(Step::Drop(file)),
            }
        }
    }
    Some(steps)
}

/// The old scenes' parts in `data` (`scene-parts/`), by the hash of the
/// picture's bytes they were made of.
fn old_parts(data: &Path) -> HashMap<String, PathBuf> {
    (fs::read_dir(data.join("scene-parts"))
        .into_iter()
        .flatten()
        .flatten())
    .filter_map(|e| {
        let path = e.path();
        let stem = path.file_stem()?.to_string_lossy().into_owned();
        Some((stem, path))
    })
    .collect()
}

/// The moves of a song's old scenes folder `from` into `to`: its files as
/// they are, and each picture's `parts` (by its bytes' hash) beside it.
fn plan_scenes(
    parts: &HashMap<String, PathBuf>,
    from: &Path,
    to: &Path,
    plan: &mut dyn FnMut(PathBuf, PathBuf),
) {
    for file in files_under(from) {
        let Ok(rest) = file.strip_prefix(from) else {
            continue;
        };
        let target = to.join(rest);
        if file.extension().is_some_and(|x| x == "png") {
            let hash = fs::read(&file)
                .ok()
                .map(|b| crate::work::scenes::picture_hash(&b));
            if let Some(kept) = hash.and_then(|h| parts.get(&h)) {
                plan(kept.clone(), target.with_extension("parts"));
            }
        }
        plan(file, target);
    }
}

/// Every file under `dir`.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in fs::read_dir(&at).into_iter().flatten().flatten() {
            match entry.file_type() {
                Ok(t) if t.is_dir() => stack.push(entry.path()),
                Ok(_) => out.push(entry.path()),
                Err(_) => {}
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::song::{SongKey, BEATS, LOUDNESS, LYRIC_EDITS, SCENES, STEMS, STORY, WAVE};

    /// Writes `bytes` to `path`, its folders made.
    fn put(path: &Path, bytes: &[u8]) {
        durable::write_atomic(path, bytes).unwrap();
    }

    /// A song's identity as the old layout named its files by.
    fn identity(path: &Path) -> String {
        let (size, nanos) = song::stamp(path).unwrap();
        format!("{} {size} {nanos}", path.display())
    }

    /// The songs of an old data folder in `dir` (`music/a.flac`,
    /// `b.flac`, `c.flac`, and `gone.flac` no longer there), and the data
    /// and settings folders: A analysed, with stems, lyrics, loudness, a
    /// story with its log, scenes and their parts; B with lyric edits only;
    /// C in the session with its stems; and what no song is found for.
    fn old_folder(dir: &Path) -> (PathBuf, PathBuf, [PathBuf; 3]) {
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let songs = ["a", "b", "c"].map(|n| dir.join("music").join(format!("{n}.flac")));
        for (song, bytes) in songs.iter().zip([&b"song a"[..], b"song b", b"song c"]) {
            put(song, bytes);
        }
        let [a, b, c] = &songs;
        let id = identity(a);
        let key = format!("{id} v{} flux", jodel_rhythm::VERSION);
        let analysis = crate::work::rhythm::to_text(&key, &jodel_rhythm::Analysis::default());
        put(&data.join("analyses/0001.txt"), analysis.as_bytes());
        put(&data.join("analyses/0001.wave"), b"wave of a");
        put(&data.join("analyses/recent-analyses.txt"), b"at 1");
        let stems = format!("stems v{}", jodel_playback::stem_file::FORMAT);
        put(
            &data.join(format!("stems/{}.stems", old_name(&id, Some(&stems)))),
            b"stems of a",
        );
        let lyrics = old_name(&id, None);
        put(&data.join(format!("lyrics/{lyrics}.lrc")), b"lyrics of a");
        put(&data.join(format!("lyrics/{lyrics}.timed.lrc")), b"timed a");
        put(
            &data.join(format!("loudness/{}.txt", old_name(&id, Some("loudness")))),
            b"loud a",
        );
        let story = old_name(&id, Some("story"));
        put(&data.join(format!("stories/{story}.txt")), b"story of a");
        put(
            &data.join(format!("stories/{story}.model.txt")),
            b"log of a",
        );
        put(
            &data.join(format!("scenes/{lyrics}/scenes.txt")),
            b"scenes of a",
        );
        put(
            &data.join(format!("scenes/{lyrics}/scene-00.png")),
            b"picture 0",
        );
        let hash = crate::work::scenes::picture_hash(b"picture 0");
        put(&data.join(format!("scene-parts/{hash}.parts")), b"parts 0");
        put(&data.join("shine/0002.txt"), b"shine of a");
        // B: its edits name it.
        let size = song::stamp(b).unwrap().0;
        let edits = format!("key {} {size}\nsource lrclib\n", b.display());
        put(
            &data.join(format!(
                "lyric-edits/{}.txt",
                cache::name(&format!("{} {size}", b.display()))
            )),
            edits.as_bytes(),
        );
        // C: in the session.
        crate::store::session::Session {
            queue: vec![c.clone()],
            ..Default::default()
        }
        .save(&settings.join("session.m3u8"))
        .unwrap();
        let id = identity(c);
        put(
            &data.join(format!("stems/{}.stems", old_name(&id, Some(&stems)))),
            b"stems of c",
        );
        // No song found for these: a cache dropped, the user's own kept.
        put(&data.join("lyrics/ffffffffffffffff.lrc"), b"whose?");
        let gone = format!(
            "key {} 4\nsource lrclib\n",
            dir.join("music/gone.flac").display()
        );
        put(&data.join("lyric-edits/0003.txt"), gone.as_bytes());
        put(
            &data.join("scenes/0004/scene-00.png"),
            b"a picture of no one's",
        );
        (data, settings, songs)
    }

    /// Every file under `dir` (but the index, written as songs are read)
    /// and what it holds, by its path there.
    fn listing(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        (files_under(dir).into_iter())
            .filter(|f| f.file_name().is_some_and(|n| n != song::INDEX))
            .map(|f| {
                (
                    f.strip_prefix(dir).unwrap().to_owned(),
                    fs::read(&f).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn an_old_data_folder_moves_into_song_folders_once() {
        let dir = jodel_testkit::TempDir::new("rekey-once");
        let (data, settings, [a, b, c]) = old_folder(&dir);
        assert!(needed(&data));
        let mut told = Vec::new();
        let ended = run(&data, &settings, &mut |done, all| told.push((done, all)));
        assert_eq!(ended, Ok(Ended::Done));
        assert!(
            told.last().is_some_and(|(d, a)| d == a && *a > 0),
            "{told:?}"
        );
        let songs = data.join(song::SONGS);
        let folder = |path: &Path, bytes: &[u8]| {
            let key = SongKey::of(bytes);
            assert_eq!(song::lookup(&songs, path), Some(key), "in the index");
            key.folder(&songs)
        };
        let (fa, fb, fc) = (
            folder(&a, b"song a"),
            folder(&b, b"song b"),
            folder(&c, b"song c"),
        );
        let holds = |file: PathBuf, bytes: &[u8]| {
            assert_eq!(
                fs::read(&file).ok().as_deref(),
                Some(bytes),
                "{}",
                file.display()
            );
        };
        holds(fa.join(WAVE), b"wave of a");
        assert!(fa.join(BEATS).is_file());
        holds(fa.join(STEMS), b"stems of a");
        holds(fa.join("lyrics.lrc"), b"lyrics of a");
        holds(fa.join("lyrics.timed.lrc"), b"timed a");
        holds(fa.join(LOUDNESS), b"loud a");
        holds(fa.join(STORY), b"story of a");
        holds(fa.join("story.model.txt"), b"log of a");
        holds(fa.join(SCENES).join("scenes.txt"), b"scenes of a");
        holds(fa.join(SCENES).join("scene-00.png"), b"picture 0");
        holds(fa.join(SCENES).join("scene-00.parts"), b"parts 0");
        let seeds = fs::read_to_string(fa.join(SCENES).join(crate::work::scenes::SEEDS)).unwrap();
        assert_eq!(seeds.trim(), old_name(&identity(&a), None));
        assert!(fb.join(LYRIC_EDITS).is_file());
        holds(fc.join(STEMS), b"stems of c");
        holds(songs.join("recent-analyses.txt"), b"at 1");
        // The user's own no song was found for: kept apart; the rest gone.
        assert!(data.join(UNMATCHED).join("lyric-edits/0003.txt").is_file());
        holds(
            data.join(UNMATCHED).join("scenes/0004/scene-00.png"),
            b"a picture of no one's",
        );
        for old in OLD {
            assert!(!data.join(old).exists(), "{old} gone");
        }
        assert!(!data.join(PLAN).exists() && !needed(&data));
        assert_eq!(listing(&data).len(), 17, "{:#?}", listing(&data));
        // Again: nothing to do.
        let before = listing(&data);
        assert_eq!(run(&data, &settings, &mut |_, _| {}), Ok(Ended::Done));
        assert_eq!(listing(&data), before);
    }

    /// Stopped part way through (some files moved, one there already as
    /// a newer copy), it goes on from its plan and ends as a whole run.
    #[test]
    fn an_interrupted_move_goes_on_from_its_plan() {
        let whole = jodel_testkit::TempDir::new("rekey-whole");
        let (data, settings, _) = old_folder(&whole);
        assert_eq!(run(&data, &settings, &mut |_, _| {}), Ok(Ended::Done));
        let dir = jodel_testkit::TempDir::new("rekey-cut");
        let (cut, cut_settings, _) = old_folder(&dir);
        let steps = plan(&cut, &cut_settings).unwrap();
        let text: String = steps.iter().map(Step::line).collect();
        put(&cut.join(PLAN), cache::LAYOUT.wrap(&text).as_bytes());
        carry_out(&steps[..steps.len() / 2], &mut |_, _| {}).unwrap();
        // A file the player wrote since where one goes: it stays.
        let newer = steps[steps.len() / 2..].iter().find_map(|s| match s {
            Step::Move(_, to) if to.ends_with(STEMS) => Some(to.clone()),
            _ => None,
        });
        let newer = newer.expect("C's stems are moved in the second half");
        put(&newer, b"newer stems");
        assert!(needed(&cut));
        assert_eq!(run(&cut, &cut_settings, &mut |_, _| {}), Ok(Ended::Done));
        assert_eq!(fs::read(&newer).unwrap(), b"newer stems");
        // The rest as a run not stopped leaves it (the songs under
        // another folder: compared by their names there).
        let names = |d: &Path| -> Vec<PathBuf> { listing(d).into_iter().map(|(p, _)| p).collect() };
        assert_eq!(names(&cut), names(&data));
    }

    /// While no song it names can be read (its disk not there), nothing
    /// moves: it waits for a later start.
    #[test]
    fn with_no_song_to_read_it_waits() {
        let dir = jodel_testkit::TempDir::new("rekey-waits");
        let (data, settings, songs) = old_folder(&dir);
        for song in &songs {
            fs::remove_file(song).unwrap();
        }
        let before = listing(&data);
        assert_eq!(run(&data, &settings, &mut |_, _| {}), Ok(Ended::Waits));
        assert_eq!(listing(&data), before);
        assert!(needed(&data));
    }

    /// Through the data mover's journal: written down, carried out to the
    /// end by the mover, struck once done.
    #[test]
    fn the_mover_carries_it_out_and_strikes_it() {
        let dir = jodel_testkit::TempDir::new("rekey-mover");
        let (data, settings, [a, ..]) = old_folder(&dir);
        crate::store::mover::begin_rekey(&settings, &data).unwrap();
        crate::store::mover::finish(&settings);
        assert!(crate::store::mover::rekeys(&settings).is_empty());
        let folder = SongKey::of(b"song a").folder(&data.join(song::SONGS));
        assert!(folder.join(STEMS).is_file() && !needed(&data));
        assert_eq!(
            song::lookup(&data.join(song::SONGS), &a),
            Some(SongKey::of(b"song a"))
        );
    }
}
