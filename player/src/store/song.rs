//! A song's folder in the data folder: everything kept about a song is in
//! one folder (its analysis, stems, lyrics, loudness, shine, story and
//! scenes), named by the song's identity ([`SongKey`]: the 128-bit xxh3 of
//! the whole file's bytes) and split as git splits its objects:
//! `songs/ab/cd/abcd…`. A song moved or renamed, or its disk under another
//! letter, keeps its folder; one whose bytes change (its tags saved again)
//! has another.
//!
//! [`Songs`] finds a song's folder: by the key its queue's entry carries,
//! else by a small index ([`INDEX`], [`cache::SONG_INDEX`]: path, size and
//! time to key; a cache that can only cost time), else by reading it once
//! and hashing its bytes as they come in. Only a song's preparation keeps
//! those bytes, and only while its work runs ([`Songs::find_for_work`]: in
//! the [`Input`] the decoder is given, dropped with it); anywhere else they
//! are hashed and dropped as they come.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

use crate::store::cache;
use jodel_playback::Input;
use xxhash_rust::xxh3::Xxh3;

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

/// The songs known: by path, its stamp and key.
type Known = HashMap<PathBuf, (Stamp, SongKey)>;

/// A song read whole for its work is kept in memory up to this size;
/// a larger one is only hashed, and decoded from the disk.
pub const MOST_KEPT: u64 = 512 << 20;

/// How long a change to the index may wait before it is written (the
/// first one is written at once): a run of songs read is one write.
const WRITE_AFTER: Duration = Duration::from_secs(10);

/// The songs' folder of a data folder ([`crate::store::dirs::Data::songs`]),
/// what finds a song's folder: made once at the start and handed to every
/// part that keeps anything about a song.
///
/// A song is found by, in order: the key its queue's entry carries (read
/// with the session or a saved queue: [`Songs::carry`]; trusted as it is,
/// the file not looked at), the index ([`INDEX`]: a song known by its path,
/// size and modification time, the size and time looked at), else its
/// bytes: read once and hashed as they come in.
#[derive(Clone)]
pub struct Songs(Arc<Inner>);

struct Inner {
    dir: PathBuf,
    state: Mutex<State>,
    /// Told when a song read for its key is done ([`State::reading`]).
    read: Condvar,
    /// The index's change last written.
    written: Mutex<u64>,
    /// Tests: called once a song's bytes are read.
    #[cfg(test)]
    after_read: Mutex<Option<fn(&Path)>>,
}

#[derive(Default)]
struct State {
    known: Known,
    carried: HashMap<PathBuf, SongKey>,
    /// The songs being read for their key now: another asking for one
    /// waits for it rather than read it again.
    reading: Vec<PathBuf>,
    /// The index's changes so far, and when it was last written.
    changes: u64,
    written_at: Option<Instant>,
}

impl std::fmt::Debug for Songs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Songs").field(&self.0.dir).finish()
    }
}

impl Songs {
    /// The songs' folder `dir`, its index read (where it is now while the
    /// data folder moves).
    pub fn open(dir: impl Into<PathBuf>) -> Songs {
        let dir = dir.into();
        let (known, unread) = read_index(&dir);
        if let Some(why) = unread {
            crate::trace::note(format_args!(
                "songs: the index in {} not read ({why}): every song read again for its key",
                dir.display()
            ));
        }
        Songs(Arc::new(Inner {
            state: Mutex::new(State {
                known,
                ..State::default()
            }),
            dir,
            read: Condvar::new(),
            written: Mutex::new(0),
            #[cfg(test)]
            after_read: Mutex::new(None),
        }))
    }

    /// The songs' folder.
    pub fn dir(&self) -> &Path {
        &self.0.dir
    }

    /// The folder of the song of `key`.
    pub fn folder_of(&self, key: SongKey) -> PathBuf {
        key.folder(&self.0.dir)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The song at `path` carries `key`, as its queue's entry read from a
    /// playlist does: from now on it is found by it, nothing looked at.
    pub fn carry(&self, path: &Path, key: SongKey) {
        self.state().carried.insert(path.to_owned(), key);
    }

    /// The key of the song at `path` without reading it: the one its
    /// queue's entry carries, else the index's for the file as it is now.
    pub fn lookup(&self, path: &Path) -> Option<SongKey> {
        self.key(path).ok()
    }

    /// The key of the song at `path` without reading it ([`Songs::lookup`]),
    /// else the file's stamp as it is now (none: it cannot be read).
    fn key(&self, path: &Path) -> Result<SongKey, Option<Stamp>> {
        if let Some(key) = self.state().carried.get(path) {
            return Ok(*key);
        }
        let now = stamp(path).ok_or(None)?;
        known_as(&self.state(), path, now).ok_or(Some(now))
    }

    /// The key of the song at `path` ([`Songs::lookup`]), else read from
    /// its bytes, hashed as they come in and dropped (no whole copy kept).
    /// `None` when it cannot be read.
    pub fn find(&self, path: &Path) -> Option<SongKey> {
        self.find_in(path, false).map(|(key, _)| key)
    }

    /// The folder of the song at `path` ([`Songs::find`]).
    pub fn folder(&self, path: &Path) -> Option<PathBuf> {
        self.find(path).map(|key| self.folder_of(key))
    }

    /// The key and folder of the song at `path` for its preparation's work
    /// ([`Songs::find`]), and what to decode it from: on a miss the bytes
    /// read for its key (up to [`MOST_KEPT`]), in memory, which go with the
    /// [`Input`] given back (the work drops it as soon as it no longer needs
    /// them); else the disk.
    pub fn find_for_work(&self, path: &Path) -> Option<(PathBuf, Input)> {
        let (key, input) = self.find_in(path, true)?;
        Some((self.folder_of(key), input))
    }

    /// [`Songs::find`], the bytes kept for the work where `work` and it is
    /// read now.
    fn find_in(&self, path: &Path, work: bool) -> Option<(SongKey, Input)> {
        let now = match self.key(path) {
            Ok(key) => return Some((key, Input::default())),
            Err(now) => now?,
        };
        let state = self.state();
        let mut state = (self
            .0
            .read
            .wait_while(state, |s| s.reading.iter().any(|p| p == path)))
        .unwrap_or_else(|e| e.into_inner());
        if let Some(key) = known_as(&state, path, now) {
            return Some((key, Input::default()));
        }
        state.reading.push(path.to_owned());
        drop(state);
        let read = read_key(path, work && now.0 <= MOST_KEPT);
        #[cfg(test)]
        if let Some(after) = *self.0.after_read.lock().unwrap() {
            after(path);
        }
        let mut state = self.state();
        state.reading.retain(|p| p != path);
        self.0.read.notify_all();
        let (was, key, bytes) = read?;
        state.known.insert(path.to_owned(), (was, key));
        state.changes += 1;
        let due = (state.written_at).is_none_or(|at| at.elapsed() >= WRITE_AFTER);
        drop(state);
        if due {
            self.flush();
        }
        Some((key, bytes.map_or_else(Input::default, Input::memory)))
    }

    /// The songs the index knows (as they were when read): each one's
    /// path and key, in the order of their paths.
    pub fn known(&self) -> Vec<(PathBuf, SongKey)> {
        let mut all: Vec<(PathBuf, SongKey)> = (self.state().known.iter())
            .map(|(p, (_, key))| (p.clone(), *key))
            .collect();
        all.sort();
        all
    }

    /// How many songs the index knows.
    pub fn len(&self) -> usize {
        self.state().known.len()
    }

    /// Whether the index knows no song.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes the index whole, durably, where it changed since it was last
    /// written (where it goes while the data folder moves).
    pub fn flush(&self) {
        let (changes, text) = {
            let mut state = self.state();
            state.written_at = Some(Instant::now());
            (state.changes, index_text(&state.known))
        };
        let mut written = self.0.written.lock().unwrap_or_else(|e| e.into_inner());
        if changes <= *written {
            return;
        }
        let file = crate::store::mover::current(&self.0.dir.join(INDEX));
        match durable::write_atomic(&file, text.as_bytes()) {
            Ok(()) => *written = changes,
            Err(e) => crate::trace::note(format_args!("songs: the index not kept: {e}")),
        }
    }

    /// Tests: `after` called once each song's bytes are read.
    #[cfg(test)]
    pub(crate) fn after_read(&self, after: fn(&Path)) {
        *self.0.after_read.lock().unwrap() = Some(after);
    }
}

impl Drop for Inner {
    /// What changed since the index was last written, written.
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if state.changes > *self.written.get_mut().unwrap_or_else(|e| e.into_inner()) {
            let file = crate::store::mover::current(&self.dir.join(INDEX));
            let _ = durable::write_atomic(&file, index_text(&state.known).as_bytes());
        }
    }
}

/// The key `state`'s index has for `path`, where it knew it as `now`.
fn known_as(state: &State, path: &Path, now: Stamp) -> Option<SongKey> {
    (state.known.get(path)).and_then(|&(was, key)| (was == now).then_some(key))
}

/// The index kept in `songs` (where it is now while the data folder
/// moves), and why it was not read where it was not. It is a cache that
/// can only cost time: a file that cannot be read, of another version, or
/// with a line amiss is as none (every song read again for its key).
fn read_index(songs: &Path) -> (Known, Option<String>) {
    let bytes = match crate::store::mover::read(&songs.join(INDEX)) {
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
/// order of their paths' text; a path with a new line in it is left out
/// (read again for its key each run).
pub fn index_text(known: &Known) -> String {
    let mut lines: Vec<(&PathBuf, &(Stamp, SongKey))> = (known.iter())
        .filter(|(path, _)| !path.as_os_str().to_string_lossy().contains('\n'))
        .collect();
    lines.sort_by_key(|(path, _)| path.as_os_str().to_string_lossy());
    let mut body = String::new();
    for (path, ((size, nanos), key)) in lines {
        let _ = writeln!(body, "{} {size} {nanos} {}", key.hex(), path.display());
    }
    cache::SONG_INDEX.wrap(&body)
}

/// `path`'s stamp and key, read once and hashed as its bytes come in; its
/// bytes too where `keep`, read in place into the one buffer the decoder
/// is given. The stamp is the file's before it was read, so a file changed
/// while it is read is read again next time.
fn read_key(path: &Path, keep: bool) -> Option<(Stamp, SongKey, Option<Vec<u8>>)> {
    const CHUNK: usize = 1 << 20;
    let was = stamp(path)?;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Xxh3::new();
    let mut read = |buf: &mut [u8]| loop {
        match file.read(buf) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            other => return other.ok(),
        }
    };
    if !keep {
        let mut chunk = vec![0u8; CHUNK];
        loop {
            match read(&mut chunk)? {
                0 => return Some((was, SongKey(hasher.digest128()), None)),
                n => hasher.update(&chunk[..n]),
            }
        }
    }
    let mut bytes = vec![0u8; usize::try_from(was.0).ok()?];
    let mut at = 0;
    loop {
        if at == bytes.len() {
            // Grown since it was looked at.
            bytes.resize(at + CHUNK, 0);
        }
        let end = bytes.len().min(at + CHUNK);
        match read(&mut bytes[at..end])? {
            0 => break,
            n => {
                hasher.update(&bytes[at..at + n]);
                at += n;
            }
        }
    }
    bytes.truncate(at);
    Some((was, SongKey(hasher.digest128()), Some(bytes)))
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
    reason = "tests: songs changed under their key, an index damaged"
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
        let songs = Songs::open(dir.join("songs"));
        assert_eq!(songs.find(&song), Some(SongKey::of(b"a song's bytes")));
    }

    /// A song is read once for its key: then the index knows it, and knows
    /// it again in another run (read from its file); moved, it has the same
    /// key; its bytes changed, another.
    #[test]
    fn the_index_knows_a_song_until_it_changes() {
        let dir = jodel_testkit::TempDir::new("song-index");
        let songs = Songs::open(dir.join("songs"));
        let song = dir.join("music/a song.flac");
        durable::write_atomic(&song, b"one").unwrap();
        assert_eq!(songs.lookup(&song), None, "not read yet");
        let key = songs.find(&song).unwrap();
        assert_eq!(songs.lookup(&song), Some(key));
        let text = std::fs::read_to_string(songs.dir().join(INDEX)).unwrap();
        assert!(text.starts_with("jodeldiplom-cache song-index 1 by "));
        let body = cache::SONG_INDEX.body(&text).unwrap();
        assert_eq!(parse_index(body).map(|k| k.len()), Some(1));
        // Another run: the index read from its file.
        let again = Songs::open(dir.join("songs"));
        assert_eq!(again.lookup(&song), Some(key));
        // Moved: read again, the same key; changed: another.
        let moved = dir.join("elsewhere/renamed.flac");
        durable::write_atomic(&moved, b"one").unwrap();
        assert_eq!(again.find(&moved), Some(key));
        std::fs::write(&song, b"retagged").unwrap();
        assert_ne!(again.find(&song), Some(key));
        assert_eq!(again.find(&dir.join("gone.flac")), None);
    }

    /// The index is a cache that can only cost time: gone, garbage or cut
    /// off, it is as none (each song read again for its key, the right
    /// one), then written whole again; a file changed (its time, its
    /// bytes) is read again, never taken for what it was.
    #[test]
    fn the_index_lost_or_damaged_costs_only_reading_again() {
        let dir = jodel_testkit::TempDir::new("song-index-damaged");
        let song = dir.join("a.flac");
        std::fs::write(&song, b"one").unwrap();
        let key = Songs::open(dir.join("songs")).find(&song).unwrap();
        let index = dir.join("songs").join(INDEX);
        let whole = std::fs::read(&index).unwrap();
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
            let songs = Songs::open(dir.join("songs"));
            assert_eq!(songs.lookup(&song), None, "not taken from a damaged index");
            assert_eq!(songs.find(&song), Some(key));
            assert_eq!(std::fs::read(&index).unwrap(), whole, "written whole again");
        }
        let songs = Songs::open(dir.join("songs"));
        // Its time changed, its bytes not: read again, the same key.
        let f = std::fs::OpenOptions::new().write(true).open(&song).unwrap();
        f.set_modified(std::time::SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        drop(f);
        assert_eq!(songs.lookup(&song), None);
        assert_eq!(songs.find(&song), Some(key));
        // Its bytes changed: another key.
        std::fs::write(&song, b"two").unwrap();
        assert_eq!(songs.find(&song), Some(SongKey::of(b"two")));
    }

    /// A path with a new line in it would break the index's lines: it is
    /// left out (its song read again for its key each run).
    #[test]
    fn a_path_with_a_new_line_is_left_out_of_the_index() {
        let mut known = Known::new();
        known.insert(PathBuf::from("/m/a.flac"), ((1, 2), SongKey(1)));
        known.insert(PathBuf::from("/m/b\n.flac"), ((3, 4), SongKey(2)));
        let text = index_text(&known);
        let back = parse_index(cache::SONG_INDEX.body(&text).unwrap()).unwrap();
        assert_eq!(back.len(), 1);
        assert!(back.contains_key(Path::new("/m/a.flac")));
    }

    /// A key a queue's entry carries is trusted as it is: the song is not
    /// looked at (here: not there at all).
    #[test]
    fn a_carried_key_is_trusted_as_it_is() {
        let dir = jodel_testkit::TempDir::new("song-carried");
        let songs = Songs::open(dir.join("songs"));
        let song = dir.join("gone/song.flac");
        assert_eq!(songs.find(&song), None);
        songs.carry(&song, SongKey(42));
        assert_eq!(songs.lookup(&song), Some(SongKey(42)));
        assert_eq!(songs.find(&song), Some(SongKey(42)));
    }

    /// A song read for its work hands its bytes to the decoder with the
    /// input given back (and nowhere else: dropped with it); one known, or
    /// read for its key alone, hands none.
    #[test]
    fn a_songs_bytes_go_only_with_its_work() {
        let dir = jodel_testkit::TempDir::new("song-bytes");
        let songs = Songs::open(dir.join("songs"));
        let (a, b) = (dir.join("a.flac"), dir.join("b.flac"));
        std::fs::write(&a, b"song a").unwrap();
        std::fs::write(&b, b"song b").unwrap();
        let (folder, input) = songs.find_for_work(&a).unwrap();
        assert_eq!(folder, songs.folder_of(SongKey::of(b"song a")));
        assert!(input.in_memory(), "read now: its bytes for the work");
        let (_, input) = songs.find_for_work(&a).unwrap();
        assert!(!input.in_memory(), "known: nothing read");
        assert_eq!(songs.find(&b), Some(SongKey::of(b"song b")));
        let (_, input) = songs.find_for_work(&b).unwrap();
        assert!(!input.in_memory(), "read for its key alone: nothing kept");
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
