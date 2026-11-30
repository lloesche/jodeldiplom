//! The data folder's old layout (a folder a kind, each file named by a
//! hash of its song's path, size and time: [`cache::LAYOUT`] 1) taken to
//! a folder a song ([`crate::store::song`], [`cache::LAYOUT`] 2), once, at
//! the player's start before any part of it reads or writes there
//! ([`crate::cli::start_player`]).
//!
//! The old names cannot be turned back into songs, so the songs are found
//! first: every song an old analysis names (its key line holds the file's
//! path, size and time), every song an old file of lyric edits names, and
//! every song in the session and the queues saved. Each one that can be
//! read now is read once for its key (the index keeps it), and the old
//! names of its files are worked out from its path, size and time as they
//! are now. Then:
//!
//! - **Its files move into its folder**, renamed to their names there:
//!   `analyses/<h>.txt`/`.wave` to `beats.txt`/`beats.wave` (the newest
//!   where it had several recipes), `stems/<h>.stems` to `stems.bin`,
//!   `lyrics/<h>.lrc`/`.none`/`.timed.lrc`/`.edited.lrc` to
//!   `lyrics.lrc`/…, `lyric-edits/<h>.txt` to `lyric-edits.txt`,
//!   `loudness/<h>.txt` to `loudness.txt`, `stories/<h>.txt` and its model
//!   logs to `story.txt`/`story.model.txt`/…, `scenes/<h>/` to `scenes/`
//!   (and `seeds.txt` written there holding `<h>`, so its pictures are not
//!   drawn again: [`crate::work::scenes::SEEDS`]), and each of its
//!   pictures' parts `scene-parts/<picture's hash>.parts` beside the
//!   picture.
//! - **Only what was made of a file since changed is dropped**: a song
//!   whose file is there, but not as an old analysis says it was (its
//!   size or time another), has the caches made of it then dropped.
//! - **A song that cannot be reached now is waited for**: one whose folder
//!   is not there (its disk not mounted, say) keeps its files where they
//!   are, and so does everything no song was found for, until a later
//!   start finds it.
//! - **Once every song named is reached, what is left is kept**: every
//!   file no song was found for moves, as it is, to `unmatched/` in the
//!   data folder (nothing reads it there; nothing is deleted).
//!
//! It is journaled: the plan (every file's move or write, or that it goes)
//! is written whole ([`PLAN`]) before the first step, then carried out a
//! step at a time; each step can be done again (a file gone is moved
//! already; one already where it goes wins, the old one goes; a file
//! written is not written over). Interrupted anywhere, the next start
//! goes on with the plan written; once it is carried out the plan goes,
//! and the old folders where they are empty.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::store::cache;
use crate::store::song::{self, Songs};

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

/// Where what no song was found for goes, in the data folder.
pub const UNMATCHED: &str = "unmatched";

/// Whether the data folder `data` is (or still has some) in the old
/// layout, or a plan of taking it over is under way.
pub fn needed(data: &Path) -> bool {
    data.join(PLAN).exists() || OLD.iter().any(|d| data.join(d).exists())
}

/// A step of the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// A file moved from the first to the second.
    Move(PathBuf, PathBuf),
    /// A file removed.
    Drop(PathBuf),
    /// A small file written with this text (not over one there).
    Write(PathBuf, String),
}

impl Step {
    fn line(&self) -> String {
        match self {
            Step::Move(from, to) => format!("move\t{}\t{}\n", from.display(), to.display()),
            Step::Drop(file) => format!("drop\t{}\n", file.display()),
            Step::Write(file, text) => format!("write\t{}\t{}\n", file.display(), text),
        }
    }

    fn parse(line: &str) -> Option<Step> {
        let mut parts = line.split('\t');
        match (parts.next()?, parts.next()?, parts.next()) {
            ("move", from, Some(to)) => Some(Step::Move(from.into(), to.into())),
            ("drop", file, None) => Some(Step::Drop(file.into())),
            ("write", file, Some(text)) => Some(Step::Write(file.into(), text.into())),
            _ => None,
        }
    }
}

/// Takes the data folder `data` (its settings folder `settings`: the
/// session and the queues) to the new layout as far as it goes now, the
/// songs found through `songs` (whose index is written once it is done).
/// What goes amiss is noted in the trace and tried again at the next
/// start.
pub fn run(data: &Path, settings: &Path, songs: &Songs) {
    if !needed(data) {
        return;
    }
    let plan_file = data.join(PLAN);
    let steps = match read_plan(&plan_file) {
        Some(steps) => steps,
        None => {
            let steps = plan(data, settings, songs);
            songs.flush();
            let text: String = steps.iter().map(Step::line).collect();
            if let Err(e) = durable::write_atomic(&plan_file, cache::LAYOUT.wrap(&text).as_bytes())
            {
                crate::trace::note(format_args!("rekey: {}: {e}: later", plan_file.display()));
                return;
            }
            steps
        }
    };
    if let Err(why) = carry_out(&steps) {
        crate::trace::note(format_args!("rekey: {why}: later"));
        return;
    }
    for old in OLD {
        prune(&data.join(old));
    }
    if let Err(e) = fs::remove_file(&plan_file) {
        crate::trace::note(format_args!("rekey: {}: {e}", plan_file.display()));
    }
}

/// The plan written in `file`, if there is one (of this layout).
fn read_plan(file: &Path) -> Option<Vec<Step>> {
    let text = fs::read_to_string(file).ok()?;
    let body = cache::LAYOUT.body(&text)?;
    Some(body.lines().filter_map(Step::parse).collect())
}

/// Carries `steps` out, each as many times as it takes (see the module).
fn carry_out(steps: &[Step]) -> Result<(), String> {
    let gone =
        |p: &Path| matches!(fs::symlink_metadata(p), Err(e) if e.kind() == io::ErrorKind::NotFound);
    let failed = |e: io::Error, p: &Path| format!("{}: {e}", p.display());
    for step in steps {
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
            Step::Write(file, text) if gone(file) => {
                durable::write_atomic(file, format!("{text}\n").as_bytes())
                    .map_err(|e| failed(e, file))?;
            }
            Step::Write(..) => {}
        }
    }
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
    (newest.into_iter())
        .map(|(id, (_, file))| (id, file))
        .collect()
}

/// The path of the song an identity (`PATH SIZE NANOS`) names.
fn path_of(identity: &str) -> Option<&str> {
    identity.rsplitn(3, ' ').nth(2)
}

/// The songs the old layout in `data` (its `analyses`, by identity) and
/// the settings in `settings` name: each one's path.
fn songs_named(data: &Path, settings: &Path, analyses: &HashMap<String, PathBuf>) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = analyses
        .keys()
        .filter_map(|id| path_of(id))
        .map(PathBuf::from)
        .collect();
    // A file of lyric edits': `PATH SIZE`.
    for (key, _) in key_lines(&data.join("lyric-edits")) {
        if let Some((path, _)) = key.rsplit_once(' ') {
            found.push(path.into());
        }
    }
    let queues = fs::read_dir(settings.join("queues"))
        .into_iter()
        .flatten()
        .flatten();
    let lists = std::iter::once(settings.join("session.m3u8")).chain(queues.map(|e| e.path()));
    for list in lists {
        found.extend(crate::store::session::read_playlist(&list, None).unwrap_or_default());
    }
    let mut seen = HashSet::new();
    found.retain(|p| seen.insert(p.clone()));
    found
}

/// The caches the old layout kept of the file `identity` names, each with
/// its name in the song's folder: its lyrics, stems, loudness and story
/// (its analysis and scenes apart).
fn old_caches(data: &Path, identity: &str) -> Vec<(PathBuf, String)> {
    let lyrics = old_name(identity, None);
    let stems = old_name(
        identity,
        Some(&format!("stems v{}", jodel_playback::stem_file::FORMAT)),
    );
    let story = old_name(identity, Some("story"));
    let mut out: Vec<(PathBuf, String)> = ["lrc", "none", "timed.lrc", "edited.lrc"]
        .map(|ext| {
            (
                data.join(format!("lyrics/{lyrics}.{ext}")),
                format!("{}.{ext}", song::LYRICS),
            )
        })
        .into();
    out.push((
        data.join(format!("stems/{stems}.stems")),
        song::STEMS.into(),
    ));
    let loudness = old_name(identity, Some("loudness"));
    out.push((
        data.join(format!("loudness/{loudness}.txt")),
        song::LOUDNESS.into(),
    ));
    for ext in [
        "txt",
        "model.txt",
        "model-previous.txt",
        "model-unfinished.txt",
    ] {
        out.push((
            data.join(format!("stories/{story}.{ext}")),
            format!("story.{ext}"),
        ));
    }
    out
}

/// The plan of taking `data` over as far as it goes now (see the module).
fn plan(data: &Path, settings: &Path, songs: &Songs) -> Vec<Step> {
    let analyses = old_analyses(data);
    let parts = old_parts(data);
    let mut steps = Vec::new();
    let mut planned: HashSet<PathBuf> = HashSet::new();
    let mut waiting = false;
    for path in songs_named(data, settings, &analyses) {
        let Some((size, nanos)) = song::stamp(&path) else {
            // Its folder not there (its disk not mounted): waited for. A
            // song gone from a folder that is there is not.
            waiting |= path.parent().is_some_and(|p| !p.exists());
            continue;
        };
        let Some(key) = songs.find(&path) else {
            continue;
        };
        let identity = format!("{} {size} {nanos}", path.display());
        let folder = songs.folder_of(key);
        let mut to = |from: PathBuf, into: PathBuf| {
            if from.is_file() && planned.insert(from.clone()) {
                steps.push(Step::Move(from, into));
            }
        };
        for (old, name) in old_caches(data, &identity) {
            to(old, folder.join(name));
        }
        let edits = cache::name(&format!("{} {size}", path.display()));
        to(
            data.join(format!("lyric-edits/{edits}.txt")),
            folder.join(song::LYRIC_EDITS),
        );
        if let Some(analysis) = analyses.get(&identity) {
            to(analysis.with_extension("wave"), folder.join(song::WAVE));
            to(analysis.clone(), folder.join(song::BEATS));
        }
        let lyrics = old_name(&identity, None);
        let scenes = data.join("scenes").join(&lyrics);
        if scenes.is_dir() {
            plan_scenes(&parts, &scenes, &folder.join(song::SCENES), &mut to);
            // Its pictures were drawn with seeds from its old name: kept,
            // so they are found and not drawn again.
            let seeds = folder.join(song::SCENES).join(crate::work::scenes::SEEDS);
            steps.push(Step::Write(seeds, lyrics));
        }
        // What was made of the file as it was before (its size or time
        // another): dropped.
        let made_before = (analyses.iter())
            .filter(|(id, _)| path_of(id) == Some(&*path.to_string_lossy()) && **id != identity);
        for (was, analysis) in made_before {
            let stale = old_caches(data, was).into_iter().map(|(old, _)| old);
            let stale = stale.chain([analysis.with_extension("wave"), analysis.clone()]);
            for old in stale.filter(|old| old.is_file()) {
                if planned.insert(old.clone()) {
                    steps.push(Step::Drop(old));
                }
            }
        }
    }
    if waiting {
        // The rest may be a song's not reached now: left where it is.
        return steps;
    }
    // The record of the last analyses, beside the songs.
    let recent = data.join("analyses").join("recent-analyses.txt");
    if recent.is_file() && planned.insert(recent.clone()) {
        steps.push(Step::Move(recent, songs.dir().join("recent-analyses.txt")));
    }
    // What no song was found for: kept apart, as it is.
    for old in OLD {
        for file in files_under(&data.join(old)) {
            if let (false, Ok(rest)) = (planned.contains(&file), file.strip_prefix(data)) {
                steps.push(Step::Move(file.clone(), data.join(UNMATCHED).join(rest)));
            }
        }
    }
    steps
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

    /// An old analysis of the file `identity` names, as `file`.
    fn analysed(data: &Path, identity: &str, file: &str, wave: &[u8]) {
        let key = format!("{identity} v{} flux", jodel_rhythm::VERSION);
        let analysis = crate::work::rhythm::to_text(&key, &jodel_rhythm::Analysis::default());
        put(
            &data.join(format!("analyses/{file}.txt")),
            analysis.as_bytes(),
        );
        put(&data.join(format!("analyses/{file}.wave")), wave);
    }

    /// The songs of an old data folder in `dir` (`music/a.flac`,
    /// `music/b.flac`, `nas/c.flac`), and the data and settings folders:
    /// A analysed, with stems, lyrics, loudness, a story with its log,
    /// scenes and their parts; B with lyric edits, and an analysis and
    /// stems of it as it was before (another size); C in the session with
    /// its stems; and what no song is found for.
    fn old_folder(dir: &Path) -> (PathBuf, PathBuf, [PathBuf; 3]) {
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let songs = ["music/a", "music/b", "nas/c"].map(|n| dir.join(format!("{n}.flac")));
        for (song, bytes) in songs.iter().zip([&b"song a"[..], b"song b", b"song c"]) {
            put(song, bytes);
        }
        let [a, b, c] = &songs;
        let id = identity(a);
        analysed(&data, &id, "0001", b"wave of a");
        put(&data.join("analyses/recent-analyses.txt"), b"at 1");
        let stems = format!("stems v{}", jodel_playback::stem_file::FORMAT);
        let stems_of = |id: &str| data.join(format!("stems/{}.stems", old_name(id, Some(&stems))));
        put(&stems_of(&id), b"stems of a");
        let lyrics = old_name(&id, None);
        put(&data.join(format!("lyrics/{lyrics}.lrc")), b"lyrics of a");
        put(&data.join(format!("lyrics/{lyrics}.timed.lrc")), b"timed a");
        let loudness = old_name(&id, Some("loudness"));
        put(&data.join(format!("loudness/{loudness}.txt")), b"loud a");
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
        // B: its edits name it; made of it as it was before: dropped.
        let size = song::stamp(b).unwrap().0;
        let edits = format!("key {} {size}\nsource lrclib\n", b.display());
        let name = cache::name(&format!("{} {size}", b.display()));
        put(
            &data.join(format!("lyric-edits/{name}.txt")),
            edits.as_bytes(),
        );
        let before = format!("{} 999 1", b.display());
        analysed(&data, &before, "0005", b"wave of b before");
        put(&stems_of(&before), b"stems of b before");
        // C: in the session.
        let list = crate::store::session::playlist_text(&[(c.clone(), None)], &[]);
        put(&settings.join("session.m3u8"), list.as_bytes());
        put(&stems_of(&identity(c)), b"stems of c");
        // No song found for these: kept apart.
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
        let songs = Songs::open(data.join(song::SONGS));
        run(&data, &settings, &songs);
        // The index written, as another run reads it.
        let again = Songs::open(data.join(song::SONGS));
        let folder = |path: &Path, bytes: &[u8]| {
            let key = SongKey::of(bytes);
            assert_eq!(again.lookup(path), Some(key), "in the index");
            again.folder_of(key)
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
        assert!(
            !fb.join(WAVE).exists() && !fb.join(STEMS).exists(),
            "B's as it was: dropped"
        );
        holds(fc.join(STEMS), b"stems of c");
        holds(songs.dir().join("recent-analyses.txt"), b"at 1");
        // What no song was found for: kept apart, as it was.
        let unmatched = data.join(UNMATCHED);
        assert!(unmatched.join("lyric-edits/0003.txt").is_file());
        holds(
            unmatched.join("scenes/0004/scene-00.png"),
            b"a picture of no one's",
        );
        holds(unmatched.join("shine/0002.txt"), b"shine of a");
        holds(unmatched.join("lyrics/ffffffffffffffff.lrc"), b"whose?");
        for old in OLD {
            assert!(!data.join(old).exists(), "{old} gone");
        }
        assert!(!data.join(PLAN).exists() && !needed(&data));
        assert_eq!(listing(&data).len(), 19, "{:#?}", listing(&data));
        // Again: nothing to do.
        let before = listing(&data);
        run(&data, &settings, &again);
        assert_eq!(listing(&data), before);
    }

    /// Stopped part way through (some files moved, one there already as
    /// a newer copy), it goes on from its plan and ends as a whole run.
    #[test]
    fn an_interrupted_move_goes_on_from_its_plan() {
        let whole = jodel_testkit::TempDir::new("rekey-whole");
        let (data, settings, _) = old_folder(&whole);
        run(&data, &settings, &Songs::open(data.join(song::SONGS)));
        let dir = jodel_testkit::TempDir::new("rekey-cut");
        let (cut, cut_settings, _) = old_folder(&dir);
        let songs = Songs::open(cut.join(song::SONGS));
        let steps = plan(&cut, &cut_settings, &songs);
        let text: String = steps.iter().map(Step::line).collect();
        put(&cut.join(PLAN), cache::LAYOUT.wrap(&text).as_bytes());
        carry_out(&steps[..steps.len() / 2]).unwrap();
        // A file the player wrote since where one goes: it stays.
        let newer = steps[steps.len() / 2..].iter().find_map(|s| match s {
            Step::Move(_, to) if to.ends_with(STEMS) => Some(to.clone()),
            _ => None,
        });
        let newer = newer.expect("C's stems are moved in the second half");
        put(&newer, b"newer stems");
        assert!(needed(&cut));
        run(&cut, &cut_settings, &songs);
        assert_eq!(fs::read(&newer).unwrap(), b"newer stems");
        // The rest as a run not stopped leaves it (the songs under
        // another folder: compared by their names there).
        let names = |d: &Path| -> Vec<PathBuf> { listing(d).into_iter().map(|(p, _)| p).collect() };
        assert_eq!(names(&cut), names(&data));
    }

    /// A library only partly reachable (C's disk not there): the songs
    /// reached move, C's files and everything no song was found for stay
    /// where they are; once C is back, a later start moves the rest.
    #[test]
    fn a_song_not_reached_now_is_waited_for() {
        let dir = jodel_testkit::TempDir::new("rekey-partly");
        let (data, settings, [a, _, c]) = old_folder(&dir);
        let (nas, away) = (dir.join("nas"), dir.join("nas away"));
        durable::rename_durable(&nas, &away).unwrap();
        let songs = Songs::open(data.join(song::SONGS));
        run(&data, &settings, &songs);
        assert!(songs.folder(&a).unwrap().join(STEMS).is_file(), "A moved");
        let c_key = SongKey::of(b"song c");
        assert!(!songs.folder_of(c_key).exists(), "C waits");
        assert!(
            data.join("lyrics/ffffffffffffffff.lrc").is_file(),
            "the rest waits"
        );
        assert!(!data.join(UNMATCHED).exists() && needed(&data));
        // The disk back, as it was: the next start takes the rest.
        durable::rename_durable(&away, &nas).unwrap();
        run(&data, &settings, &songs);
        assert_eq!(
            fs::read(songs.folder_of(c_key).join(STEMS)).unwrap(),
            b"stems of c"
        );
        assert_eq!(songs.lookup(&c), Some(c_key));
        assert!(data
            .join(UNMATCHED)
            .join("lyrics/ffffffffffffffff.lrc")
            .is_file());
        assert!(!needed(&data));
    }
}
