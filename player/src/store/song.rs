//! A song's folder in the data folder: everything kept about a song is in
//! one folder (its analysis, stems, lyrics, loudness, shine, story and
//! scenes), named by the song's identity ([`SongKey`]: the 128-bit xxh3 of
//! the whole file's bytes) and split as git splits its objects:
//! `songs/ab/cd/abcd…`. A song moved or renamed, or its disk under another
//! letter, keeps its folder; one whose bytes change (its tags saved again)
//! has another.
//!
//! A small index ([`INDEX`], [`cache::SONG_INDEX`]) knows each song by its
//! path, size and modification time: a song it knows is not read to find
//! its folder. On a miss the file is read once and hashed as its bytes
//! come in. Where the song's pre-processing asks ([`find_for_work`]), the
//! bytes are kept in memory, held for the decoder on that thread
//! ([`jodel_playback::held`]) only while that work runs ([`Held`], let go
//! of when dropped): a song whose folder has nothing yet is decoded from
//! them, not read a second time. Anywhere else ([`find`]) nothing is kept:
//! the bytes are hashed and dropped as they come. No bytes are kept for a
//! queued song, across songs, or by path or key. Every per-song reader and
//! writer finds its file here ([`file`]).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::UNIX_EPOCH;

use xxhash_rust::xxh3::Xxh3;

use crate::store::cache;

/// The songs' folder's name, in the data folder.
pub const SONGS: &str = "songs";
/// The index's file, in the songs' folder.
pub const INDEX: &str = "index.txt";

/// A song's beat analysis ([`cache::ANALYSIS`]).
pub const BEATS: &str = "beats.txt";
/// Its waveforms ([`cache::WAVEFORM`]).
pub const WAVE: &str = "beats.wave";
/// Its stems kept ([`crate::store::stems`]).
pub const STEMS: &str = "stems.bin";
/// Its lyrics: as found `lyrics.lrc`, none found `lyrics.none`, timed by
/// us `lyrics.timed.lrc`, timed as edited `lyrics.edited.lrc`
/// ([`crate::work::lyrics::store`]).
pub const LYRICS: &str = "lyrics";
/// Its lyrics edited by hand: the user's own
/// ([`crate::work::lyrics::edits`]).
pub const LYRIC_EDITS: &str = "lyric-edits.txt";
/// Its loudness ([`crate::work::loudness`]).
pub const LOUDNESS: &str = "loudness.txt";
/// The original singer's phrases ([`crate::work::shine`]).
pub const SHINE: &str = "shine.txt";
/// Its story's plan ([`crate::work::story`]), its model log beside it
/// (`story.model.txt`, and the one before and the one being written).
pub const STORY: &str = "story.txt";
/// Its story's scenes, a folder: the pictures, their description and each
/// picture's parts (`<picture>.parts`) ([`crate::work::scenes`]).
pub const SCENES: &str = "scenes";

/// What every per-song file and folder is named, in its song's folder (the
/// layout [`cache::LAYOUT`] pins).
pub const NAMES: [&str; 15] = [
    BEATS,
    WAVE,
    STEMS,
    "lyrics.lrc",
    "lyrics.none",
    "lyrics.timed.lrc",
    "lyrics.edited.lrc",
    LYRIC_EDITS,
    LOUDNESS,
    SHINE,
    STORY,
    "story.model.txt",
    "story.model-previous.txt",
    "story.model-unfinished.txt",
    SCENES,
];

/// A song's identity: the 128-bit xxh3 of its file's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SongKey(pub u128);

impl SongKey {
    /// The key of a song whose file holds `bytes`.
    pub fn of(bytes: &[u8]) -> SongKey {
        SongKey(xxhash_rust::xxh3::xxh3_128(bytes))
    }

    /// In 32 hex figures.
    pub fn hex(&self) -> String {
        format!("{:032x}", self.0)
    }

    /// Its folder under the songs' folder: `ab/cd/abcd…`.
    pub fn relative(&self) -> PathBuf {
        let hex = self.hex();
        Path::new(&hex[..2]).join(&hex[2..4]).join(&hex)
    }

    /// Its folder in the songs' folder `songs`.
    pub fn folder(&self, songs: &Path) -> PathBuf {
        songs.join(self.relative())
    }
}

/// A file as the index knows it: its size and modification time
/// (nanoseconds since 1970).
type Stamp = (u64, u128);

/// `path`'s size and modification time, if it can be read.
pub fn stamp(path: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = (meta.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    meta.is_file().then_some((meta.len(), modified))
}

/// A song's bytes, read for its work.
type Bytes = Arc<[u8]>;

/// The songs known, by each songs' folder: by path, its stamp and key.
type Known = HashMap<PathBuf, (Stamp, SongKey)>;

/// Every songs' folder's index read so far.
static INDEXES: Mutex<Vec<(PathBuf, Known)>> = Mutex::new(Vec::new());

/// The keys the queue's entries carried when the session and the queues
/// saved were read (`#JODEL:xxh3=…` before each path:
/// [`crate::store::session`]): trusted as they are, the file not looked at.
static CARRIED: Mutex<Option<HashMap<PathBuf, SongKey>>> = Mutex::new(None);

/// The song at `path` carries `key`, as a queue's entry read from a
/// playlist does: from now on it is found by it, nothing looked at.
pub fn carry(path: &Path, key: SongKey) {
    let mut carried = CARRIED.lock().unwrap_or_else(|e| e.into_inner());
    carried
        .get_or_insert_with(HashMap::new)
        .insert(path.to_owned(), key);
}

/// The key the queue's entry for `path` carries, for a playlist written:
/// the one read with it (nothing looked at), else the one an index read
/// this run has for the file as it is now (its size and time looked at);
/// none for a song not hashed yet.
pub fn key_of(path: &Path) -> Option<SongKey> {
    let carried = CARRIED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(key) = carried.as_ref().and_then(|c| c.get(path)) {
        return Some(*key);
    }
    drop(carried);
    let indexed = {
        let all = INDEXES.lock().unwrap_or_else(|e| e.into_inner());
        all.iter().find_map(|(_, known)| known.get(path).copied())
    };
    let (was, key) = indexed?;
    (stamp(path) == Some(was)).then_some(key)
}

/// How often the index knew a song asked for since the start, and how
/// often it did not (the file read for its key).
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// The index of `songs` for `--diag`: its songs, and the hits and misses
/// since the start.
pub fn index_line(songs: &Path) -> String {
    let (entries, _) = read_index(songs);
    format!(
        "songs' index: {} songs; {} found in it, {} read for their key since the start",
        entries.len(),
        HITS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed)
    )
}

/// The songs being read for their key now, so a second asker waits for the
/// first rather than read the file again.
static READING: (Mutex<Vec<PathBuf>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// `f` over the index of `songs` (read from its file the first time).
fn with_index<T>(songs: &Path, f: impl FnOnce(&mut Known) -> T) -> T {
    let mut all = INDEXES.lock().unwrap_or_else(|e| e.into_inner());
    let at = match all.iter().position(|(s, _)| s == songs) {
        Some(at) => at,
        None => {
            let (known, unread) = read_index(songs);
            if let Some(why) = unread {
                crate::trace::note(format_args!(
                    "songs: the index in {} not read ({why}): every song read again for its key",
                    songs.display()
                ));
            }
            all.push((songs.to_owned(), known));
            all.len() - 1
        }
    };
    f(&mut all[at].1)
}

/// The index kept in `songs` (where it is now while the data folder
/// moves), and why it was not read where it was not. It is a cache that
/// can only cost time: a file that cannot be read, of another version, or
/// with a line amiss is as none (every song read again for its key).
fn read_index(songs: &Path) -> (Known, Option<String>) {
    let file = songs.join(INDEX);
    let bytes = match crate::store::mover::read(&file) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return (Known::new(), None),
        Err(e) => return (Known::new(), Some(e.to_string())),
    };
    let parsed = (std::str::from_utf8(&bytes).ok())
        .and_then(|text| cache::SONG_INDEX.body(text))
        .and_then(parse_index);
    match parsed {
        Some(known) => (known, None),
        None => (Known::new(), Some("not an index of this version".into())),
    }
}

/// The index's lines: `KEY SIZE NANOS PATH` (the key in 32 hex figures,
/// the path last, as it is), each ended by a new line; none where a line
/// is amiss (a file cut off ends without one).
pub fn parse_index(body: &str) -> Option<Known> {
    if !body.is_empty() && !body.ends_with('\n') {
        return None;
    }
    let mut known = Known::new();
    for line in body.lines() {
        let mut parts = line.splitn(4, ' ');
        let (key, size, nanos, path) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        if key.len() != 32 || path.is_empty() {
            return None;
        }
        let key = SongKey(u128::from_str_radix(key, 16).ok()?);
        known.insert(
            PathBuf::from(path),
            ((size.parse().ok()?, nanos.parse().ok()?), key),
        );
    }
    Some(known)
}
/// The index as its file holds it, its header in front, the songs in the
/// order of their paths' text.
pub fn index_text(known: &Known) -> String {
    let mut lines: Vec<(&PathBuf, &(Stamp, SongKey))> = known.iter().collect();
    lines.sort_by_key(|(path, _)| path.as_os_str().to_string_lossy());
    let mut body = String::new();
    for (path, ((size, nanos), key)) in lines {
        let _ = writeln!(body, "{} {size} {nanos} {}", key.hex(), path.display());
    }
    cache::SONG_INDEX.wrap(&body)
}

/// Writes the index of `songs` whole, durably (where it goes while the
/// data folder moves).
fn write_index(songs: &Path, known: &Known) -> io::Result<()> {
    let file = crate::store::mover::current(&songs.join(INDEX));
    durable::write_atomic(&file, index_text(known).as_bytes())
}

/// The songs the index of `songs` knows (as they were when read): each
/// one's path and key, in the order of their paths.
pub fn known(songs: &Path) -> Vec<(PathBuf, SongKey)> {
    let mut all: Vec<(PathBuf, SongKey)> = with_index(songs, |k| {
        k.iter().map(|(p, (_, key))| (p.clone(), *key)).collect()
    });
    all.sort();
    all
}

/// The key of the song at `path`: the one its queue's entry carries
/// ([`carry`]: nothing looked at), else the index of `songs`'s, if it
/// knows the file as it is now (its size and modification time); the file
/// is not read.
pub fn lookup(songs: &Path, path: &Path) -> Option<SongKey> {
    // A queue's entry that carries its key: nothing looked at.
    let carried = CARRIED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(key) = carried.as_ref().and_then(|c| c.get(path)) {
        return Some(*key);
    }
    drop(carried);
    let now = stamp(path)?;
    let key = with_index(songs, |known| {
        (known.get(path)).and_then(|&(was, key)| (was == now).then_some(key))
    });
    if key.is_some() {
        HITS.fetch_add(1, Ordering::Relaxed);
    }
    key
}

/// The key of the song at `path`: the index's ([`lookup`]: nothing read),
/// else read from its bytes, hashed as they come in and dropped (no whole
/// copy kept), and put in the index. `None` when it cannot be read.
pub fn find(songs: &Path, path: &Path) -> Option<SongKey> {
    find_in(songs, path, false).map(|(key, _)| key)
}

/// The key of the song at `path` for its pre-processing ([`find`]), and on
/// a miss its bytes, read once into memory and held for its decoding on
/// this thread ([`jodel_playback::held`]) while the [`Held`] given back
/// lives: the work drops it as soon as it no longer needs them (at once
/// where the song's folder has what the work makes). On a hit nothing is
/// read and nothing held.
pub fn find_for_work(songs: &Path, path: &Path) -> Option<(SongKey, Held)> {
    find_in(songs, path, true)
}

/// A song's bytes held for its pre-processing on this thread
/// ([`find_for_work`]); let go of when it is dropped.
#[must_use = "the bytes are let go of when it is dropped"]
pub struct Held(Option<PathBuf>);

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            jodel_playback::held::let_go(&path);
        }
    }
}

/// [`find`], its bytes kept for the work where `work` and it was a miss.
fn find_in(songs: &Path, path: &Path, work: bool) -> Option<(SongKey, Held)> {
    if let Some(key) = lookup(songs, path) {
        return Some((key, Held(None)));
    }
    // One reader a file: another asking meanwhile waits for its key.
    let (reading, done) = &READING;
    let mut list = reading.lock().unwrap_or_else(|e| e.into_inner());
    list =
        (done.wait_while(list, |l| l.iter().any(|p| p == path))).unwrap_or_else(|e| e.into_inner());
    if let Some(key) = lookup(songs, path) {
        return Some((key, Held(None)));
    }
    list.push(path.to_owned());
    drop(list);
    MISSES.fetch_add(1, Ordering::Relaxed);
    let read = read_key(path, work);
    let mut held = Held(None);
    if let Some((was, key, bytes)) = read.as_ref() {
        if let Some(bytes) = bytes {
            jodel_playback::held::hold(path, Arc::clone(bytes));
            held = Held(Some(path.to_owned()));
        }
        with_index(songs, |known| {
            known.insert(path.to_owned(), (*was, *key));
            if let Err(e) = write_index(songs, known) {
                crate::trace::note(format_args!("songs: the index not kept: {e}"));
            }
        });
    }
    let mut list = reading.lock().unwrap_or_else(|e| e.into_inner());
    list.retain(|p| p != path);
    done.notify_all();
    read.map(|(_, key, _)| (key, held))
}
/// The song at `path`'s folder in `songs` ([`find`]).
pub fn folder(songs: &Path, path: &Path) -> Option<PathBuf> {
    find(songs, path).map(|key| key.folder(songs))
}

/// The file `name` in the folder in `songs` of the song at `path`
/// ([`find`]), whether or not it is there.
pub fn file(songs: &Path, path: &Path, name: &str) -> Option<PathBuf> {
    folder(songs, path).map(|dir| dir.join(name))
}

/// `path`'s stamp and key, read once and hashed as its bytes come in; its
/// bytes too where `keep`. The stamp is the file's before it was read, so
/// a file changed while it is read is read again next time.
fn read_key(path: &Path, keep: bool) -> Option<(Stamp, SongKey, Option<Bytes>)> {
    let was = stamp(path)?;
    let mut file = std::fs::File::open(path).ok()?;
    let mut bytes = keep.then(|| Vec::with_capacity(usize::try_from(was.0).unwrap_or(0)));
    let mut hasher = Xxh3::new();
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        let n = match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        hasher.update(&chunk[..n]);
        if let Some(bytes) = &mut bytes {
            bytes.extend_from_slice(&chunk[..n]);
        }
    }
    Some((was, SongKey(hasher.digest128()), bytes.map(Arc::from)))
}
/// The songs' folders under `songs`, as they are now (`ab/cd/abcd…`).
pub fn folders(songs: &Path) -> Vec<PathBuf> {
    let subfolders = |dir: &Path| -> Vec<PathBuf> {
        (std::fs::read_dir(dir).into_iter().flatten().flatten())
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            .map(|e| e.path())
            .collect()
    };
    let mut out = Vec::new();
    for first in subfolders(songs) {
        for second in subfolders(&first) {
            out.extend(subfolders(&second));
        }
    }
    out
}

/// Whether the file `name` in a song's folder (or its scenes') is what the
/// player made and can make again: all but the lyrics edited by hand and
/// the scenes drawn (their parts are).
pub fn is_cache(name: &str, in_scenes: bool) -> bool {
    if in_scenes {
        name.ends_with(".parts")
    } else {
        name != LYRIC_EDITS
    }
}

/// Forgets what the player can make again in each song's folder under
/// `songs` ([`is_cache`]): how many files went.
pub fn forget_caches(songs: &Path) -> usize {
    let mut count = 0;
    let mut forget = |dir: &Path, in_scenes: bool| {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if entry.file_type().is_ok_and(|t| t.is_file())
                && is_cache(&name, in_scenes)
                && std::fs::remove_file(entry.path()).is_ok()
            {
                count += 1;
            }
        }
    };
    for song in folders(songs) {
        forget(&song, false);
        forget(&song.join(SCENES), true);
    }
    count
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: songs changed under their key"
)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_the_files_bytes_and_its_folder_is_split() {
        let key = SongKey(0xabcd_ef01_2345_6789_abcd_ef01_2345_6789);
        assert_eq!(key.hex(), "abcdef0123456789abcdef0123456789");
        assert_eq!(
            key.folder(Path::new("songs")),
            Path::new("songs/ab/cd/abcdef0123456789abcdef0123456789")
        );
        // Pinned: xxh3's 128 bits of the bytes.
        assert_eq!(SongKey::of(b"").hex(), "99aa06d3014798d86001c324468d497f");
        let dir = jodel_testkit::TempDir::new("song-key");
        let song = dir.join("a song.flac");
        std::fs::write(&song, b"a song's bytes").unwrap();
        assert_eq!(find(&dir, &song), Some(SongKey::of(b"a song's bytes")));
    }

    /// A song is read once for its key: then the index knows it, and knows
    /// it again in another run (read from its file); moved, it has the same
    /// key; its bytes changed, another.
    #[test]
    fn the_index_knows_a_song_until_it_changes() {
        let dir = jodel_testkit::TempDir::new("song-index");
        let songs = dir.join("songs");
        let song = dir.join("music/a song.flac");
        durable::write_atomic(&song, b"one").unwrap();
        assert_eq!(lookup(&songs, &song), None, "not read yet");
        let key = find(&songs, &song).unwrap();
        assert_eq!(lookup(&songs, &song), Some(key));
        let text = std::fs::read_to_string(songs.join(INDEX)).unwrap();
        assert!(text.starts_with("jodeldiplom-cache song-index 1 by "));
        assert_eq!(
            parse_index(cache::SONG_INDEX.body(&text).unwrap()).map(|k| k.len()),
            Some(1)
        );
        // Another run: the index read from its file.
        INDEXES.lock().unwrap().retain(|(s, _)| *s != songs);
        assert_eq!(lookup(&songs, &song), Some(key));
        // Moved: read again, the same key; changed: another.
        let moved = dir.join("elsewhere/renamed.flac");
        durable::write_atomic(&moved, b"one").unwrap();
        assert_eq!(find(&songs, &moved), Some(key));
        std::fs::write(&song, b"retagged").unwrap();
        assert_ne!(find(&songs, &song), Some(key));
        assert_eq!(find(&songs, &dir.join("gone.flac")), None);
    }

    /// The index is a cache that can only cost time: gone, garbage or cut
    /// off, it is as none (each song read again for its key, the right
    /// one), then written whole again; a file changed (its time, its
    /// bytes) is read again, never taken for what it was.
    #[test]
    fn the_index_lost_or_damaged_costs_only_reading_again() {
        let dir = jodel_testkit::TempDir::new("song-index-damaged");
        let songs = dir.join("songs");
        let song = dir.join("a.flac");
        std::fs::write(&song, b"one").unwrap();
        let key = find(&songs, &song).unwrap();
        let index = songs.join(INDEX);
        let whole = std::fs::read(&index).unwrap();
        let forget = || INDEXES.lock().unwrap().retain(|(s, _)| *s != songs);
        let damages: [Option<Vec<u8>>; 4] = [
            None,
            Some(vec![0xff, 0x00, 0x13, 0x37]),
            Some(whole[..whole.len() - 7].to_vec()),
            Some(b"jodeldiplom-cache song-index 9 by x\n".to_vec()),
        ];
        for damage in damages {
            match damage {
                None => std::fs::remove_file(&index).unwrap(),
                Some(bytes) => std::fs::write(&index, bytes).unwrap(),
            }
            // Another run.
            forget();
            assert_eq!(
                lookup(&songs, &song),
                None,
                "not taken from a damaged index"
            );
            assert_eq!(find(&songs, &song), Some(key));
            assert_eq!(std::fs::read(&index).unwrap(), whole, "written whole again");
        }
        // Its time changed, its bytes not: read again, the same key.
        let f = std::fs::OpenOptions::new().write(true).open(&song).unwrap();
        f.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(60))
            .unwrap();
        drop(f);
        assert_eq!(lookup(&songs, &song), None);
        assert_eq!(find(&songs, &song), Some(key));
        // Its bytes changed: another key.
        std::fs::write(&song, b"two").unwrap();
        assert_eq!(find(&songs, &song), Some(SongKey::of(b"two")));
    }

    /// A 16-bit WAV tone at `path`, its bytes.
    fn tone(path: &Path, pitch: f32) -> Vec<u8> {
        let tone: Vec<i16> = (0..800)
            .map(|i| ((i as f32 * pitch).sin() * 8_000.0) as i16)
            .collect();
        let bytes = jodel_dsp::wav::pcm16(8_000, 1, &tone);
        durable::write_atomic(path, &bytes).unwrap();
        bytes
    }

    /// The bytes read for a song's work are what its decoder reads (the
    /// file is not read again) while the work holds them, and are let go
    /// of when it is done; read only for its key, or known to the index,
    /// nothing of it is kept.
    #[test]
    fn a_songs_bytes_live_only_while_its_work_runs() {
        let dir = jodel_testkit::TempDir::new("song-held");
        let songs = dir.join("songs");
        let (a, b) = (dir.join("a.wav"), dir.join("b.wav"));
        tone(&a, 0.05);
        let (key, held) = find_for_work(&songs, &a).unwrap();
        // The file gone from the disk: still decoded, from the bytes held.
        std::fs::remove_file(&a).unwrap();
        let info = jodel_playback::source::probe(&a).expect("decoded from memory");
        assert_eq!(info.rate, 8_000);
        drop(held);
        assert!(jodel_playback::source::probe(&a).is_err(), "let go");
        // For its key alone: hashed, nothing kept.
        let bytes = tone(&b, 0.07);
        assert_eq!(find(&songs, &b), Some(SongKey::of(&bytes)));
        std::fs::remove_file(&b).unwrap();
        assert!(jodel_playback::source::probe(&b).is_err(), "nothing kept");
        // Known to the index: nothing read, nothing held.
        let c = dir.join("c.wav");
        tone(&c, 0.09);
        let known = find(&songs, &c).unwrap();
        let (again, held) = find_for_work(&songs, &c).unwrap();
        assert_eq!(again, known);
        std::fs::remove_file(&c).unwrap();
        assert!(jodel_playback::source::probe(&c).is_err(), "nothing held");
        drop(held);
        // The first song's key still what it was.
        assert_eq!(SongKey::of(&tone(&a, 0.05)), key);
    }

    #[test]
    fn only_the_users_own_and_the_scenes_drawn_are_not_caches() {
        let dir = jodel_testkit::TempDir::new("song-forget");
        let folder = SongKey(7).folder(&dir);
        for name in [BEATS, STEMS, LYRIC_EDITS, STORY, "story.model.txt"] {
            durable::write_atomic(&folder.join(name), b"x").unwrap();
        }
        for name in ["scene-01.png", "scenes.txt", "scene-01.parts"] {
            durable::write_atomic(&folder.join(SCENES).join(name), b"x").unwrap();
        }
        assert_eq!(forget_caches(&dir), 5);
        assert!(folder.join(LYRIC_EDITS).is_file());
        assert!(folder.join(SCENES).join("scene-01.png").is_file());
        assert!(folder.join(SCENES).join("scenes.txt").is_file());
        assert_eq!(folders(&dir), vec![folder]);
    }
}
