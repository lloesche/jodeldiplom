//! A song's folder in the data folder: everything kept about a song is in
//! one folder (its analysis, stems, lyrics, loudness, shine, story and
//! scenes, and the user's own: its lyrics edited and beat grid fixed),
//! named by the song's identity ([`SongKey`]: the 128-bit xxh3 of the
//! whole file's bytes) and split as git splits its objects:
//! `songs/ab/cd/abcd…`. A song moved or renamed, or its disk under another
//! letter, keeps its folder; one whose bytes change (its tags saved again)
//! has another.
//!
//! [`Songs`] finds a song's folder: by the key its queue's entry carries,
//! else by a small index ([`INDEX`], [`cache::SONG_INDEX`]: path to key; a
//! cache that can only cost time), either held only while the file's quick
//! [`fingerprint`] (its size and three samples) is the one known; else by
//! reading it once and hashing its bytes as they come in. Only a song's preparation keeps
//! those bytes, and only while its work runs ([`Songs::find_for_work`]: in
//! the [`Input`] the decoder is given, dropped with it); anywhere else they
//! are hashed and dropped as they come.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::store::cache;
use jodel_playback::Input;
use xxhash_rust::xxh3::Xxh3;

/// The songs' folder's name, in the data folder.
pub const SONGS: &str = "songs";
/// The index's file, in the songs' folder.
pub const INDEX: &str = "index.txt";
/// The disposable queue status hint cache, in the songs' folder.
pub const STATUS_CACHE: &str = "status-cache.bin";
/// The header prefix of the random 128-bit index id line in [`INDEX`].
const INDEX_ID_PREFIX: &str = "index-id ";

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
/// Its other aligners' timings, a folder ([`crate::work::lyrics::versions`]).
pub const ALIGNMENTS: &str = "alignments";
/// Its lyrics edited by hand: the user's own
/// ([`crate::work::lyrics::edits`]).
pub const LYRIC_EDITS: &str = "lyric-edits.txt";
/// Its beat grid fixed by hand: the user's own ([`crate::store::grids`]).
pub const GRID: &str = "grid.txt";
/// What its story's model logs are named after (`story.model.txt`, and the
/// one before and the one being written).
pub const STORY: &str = "story.txt";
/// Its pieces' manifests, a folder ([`crate::store::pieces`]).
pub const PIECES: &str = crate::store::pieces::manifest::DIR;
/// Its story's scenes, a folder: the pictures, their description and each
/// picture's parts (`<picture>.parts`) ([`crate::work::scenes`]).
pub const SCENES: &str = "scenes";
/// Its title, artist, album and year from the file's tags, for a person
/// browsing the folders, and the title, artist and length its story is made
/// from ([`info`]): written once its file's headers are read.
pub const INFO: &str = "info.txt";

/// What every per-song file and folder is named, in its song's folder (the
/// layout [`cache::LAYOUT`] pins).
pub const NAMES: [&str; 23] = [
    INFO,
    "beats.<hash>.txt",
    "beats.<hash>.wave",
    "stems.<hash>.bin",
    "stems.outlines.<hash>.txt",
    "lyrics.<hash>.lrc",
    "lyrics.none",
    "lyrics.timed.<hash>.lrc",
    "lyrics.edited.<hash>.lrc",
    LYRIC_EDITS,
    // Copies of it set aside, the user's own (`crate::work::lyrics::edits`):
    // each save that failed and each Revert's, named by when
    // (`lyric-edits.unsaved.<secs>.txt`, `lyric-edits.reverted.<secs>.txt`),
    // an older player's file before it was first written over
    // (`lyric-edits.v<version>.txt`).
    "lyric-edits.<aside>.txt",
    "alignments/v<version>.lrc",
    "voice-evidence.<hash>.bin",
    "vocal-tracks.<hash>.bin",
    GRID,
    "loudness.<hash>.txt",
    "shine.<hash>.txt",
    "story.<hash>.txt",
    "story.model.txt",
    "story.model-previous.txt",
    "story.model-unfinished.txt",
    SCENES,
    "pieces/<piece>.txt",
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

/// How much of a file each sample of its fingerprint is ([`fingerprint`]).
pub const SAMPLE: u64 = 64 << 10;

/// A file's quick fingerprint, the fast check that a song's key still
/// holds for it: the 64-bit xxh3 of its size (eight bytes, little-endian)
/// and three samples of [`SAMPLE`] bytes (its first, the one at its
/// middle, `(size - SAMPLE) / 2`, and its last); of a file under three
/// samples, of its size and the whole of it. Three small reads, never the
/// whole file. An error where the file cannot be opened or read.
pub fn fingerprint(path: &Path) -> io::Result<u64> {
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let mut quick = Quick::new(file.metadata()?.len());
    let mut buf = Vec::new();
    for (at, len) in quick.samples.clone() {
        let len = usize::try_from(len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "sample too large"))?;
        buf.resize(len, 0);
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut buf)?;
        quick.feed(at, &buf);
    }
    Ok(quick.hasher.digest())
}

/// A [`fingerprint`] being made of a file of a known size, fed its bytes
/// in order (all of them, or only the samples).
struct Quick {
    hasher: Xxh3,
    /// Where each sample starts, and how long it is, in order.
    samples: Vec<(u64, u64)>,
}

impl Quick {
    fn new(size: u64) -> Quick {
        let mut hasher = Xxh3::new();
        hasher.update(&size.to_le_bytes());
        let samples = if size < 3 * SAMPLE {
            vec![(0, size)]
        } else {
            vec![
                (0, SAMPLE),
                ((size - SAMPLE) / 2, SAMPLE),
                (size - SAMPLE, SAMPLE),
            ]
        };
        Quick { hasher, samples }
    }

    /// The file's `bytes` at `at`, what of them is in a sample taken.
    fn feed(&mut self, at: u64, bytes: &[u8]) {
        let end = at + bytes.len() as u64;
        for &(start, len) in &self.samples {
            let (from, to) = (start.max(at), (start + len).min(end));
            if from < to {
                self.hasher
                    .update(&bytes[(from - at) as usize..(to - at) as usize]);
            }
        }
    }
}
/// The songs known: by path, the fingerprint its key was found for, and
/// the key.
pub type Known = HashMap<PathBuf, (u64, SongKey)>;

/// How a song's key known is held to its file ([`Songs::key`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// As memory has it: nothing looked at.
    Known,
    /// Its fingerprint looked at once a run, then trusted.
    Once,
    /// Its fingerprint looked at now.
    Now,
    /// Held to this fingerprint, taken of the file just now.
    Quick(u64),
}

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
/// A song is known by its path, the [`fingerprint`] of its file and its
/// key: from the index ([`INDEX`]), or from a playlist read (its queue's
/// entry carries its key and fingerprint: [`Songs::carry`]). It is found by
/// its key where its file's fingerprint is still the one known, checked
/// once a run (then trusted, nothing looked at); else by its bytes, read
/// once and hashed as they come in.
#[derive(Clone)]
pub struct Songs(Arc<Inner>);

struct Inner {
    dir: PathBuf,
    /// Random 128-bit identity persisted in [`INDEX`] and mirrored by
    /// [`STATUS_CACHE`] so deleting or replacing the index invalidates stale
    /// status hints automatically.
    index_id: u128,
    state: Mutex<State>,
    /// Told when a song read for its key is done ([`State::reading`]).
    read: Condvar,
    /// Held while the index is written: one writer at a time.
    writing: Mutex<()>,
    /// Tests: called once a song's bytes are read.
    #[cfg(test)]
    after_read: Mutex<Option<fn(&Path)>>,
}

#[derive(Default)]
struct State {
    known: Known,
    /// The songs whose fingerprint was checked this run: their key; and
    /// those it failed for (read again for their key, once).
    checked: HashMap<PathBuf, SongKey>,
    failed: std::collections::HashSet<PathBuf>,
    /// The songs being read for their key now: another asking for one
    /// waits for it rather than read it again.
    reading: Vec<PathBuf>,
    /// The index changed since it was last written, and when it was.
    dirty: bool,
    /// Whether `index_id` has been read from or written to `songs/index.txt`.
    id_persisted: bool,
    written_at: Option<Instant>,
}

/// Generates a fresh non-zero random 128-bit index identity without external
/// dependencies (using OS-seeded [`std::collections::hash_map::RandomState`]
/// mixed with a monotonic sequence number, timestamp, and process id).
fn new_index_id() -> u128 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let mut seed = [0u8; 40];
    let a = RandomState::new().build_hasher().finish();
    let b = RandomState::new().build_hasher().finish();
    let c = SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let e = u64::from(std::process::id());
    seed[0..8].copy_from_slice(&a.to_le_bytes());
    seed[8..16].copy_from_slice(&b.to_le_bytes());
    seed[16..24].copy_from_slice(&c.to_le_bytes());
    seed[24..32].copy_from_slice(&d.to_le_bytes());
    seed[32..40].copy_from_slice(&e.to_le_bytes());
    let id = xxhash_rust::xxh3::xxh3_128(&seed);
    if id == 0 {
        1
    } else {
        id
    }
}

impl std::fmt::Debug for Songs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Songs").field(&self.0.dir).finish()
    }
}

impl Songs {
    /// The songs' folder `dir`, its index read (where it is now while the
    /// data folder moves). Existing index files without an `index-id` header
    /// parse cleanly and receive a fresh random 128-bit identity persisted on
    /// the next write.
    pub fn open(dir: impl Into<PathBuf>) -> Songs {
        let dir = dir.into();
        let (known, parsed_id, unread) = read_index(&dir);
        if let Some(why) = unread {
            crate::trace::note(format_args!(
                "songs: the index in {} not read ({why}): every song read again for its key",
                dir.display()
            ));
        }
        let id_persisted = parsed_id.is_some();
        let index_id = parsed_id.unwrap_or_else(new_index_id);
        Songs(Arc::new(Inner {
            index_id,
            state: Mutex::new(State {
                known,
                id_persisted,
                ..State::default()
            }),
            dir,
            read: Condvar::new(),
            writing: Mutex::new(()),
            #[cfg(test)]
            after_read: Mutex::new(None),
        }))
    }

    /// The random 128-bit identity of this songs index, persisted in [`INDEX`]
    /// and matched by [`STATUS_CACHE`].
    pub fn index_id(&self) -> u128 {
        self.0.index_id
    }

    /// Persists [`index_id`](Self::index_id) into [`INDEX`] if it has not yet
    /// been written to disk (for example after opening a legacy index without
    /// an `index-id` header or a fresh library before saving [`STATUS_CACHE`]).
    pub fn persist_index_id(&self) {
        {
            let mut state = self.state();
            if state.id_persisted {
                return;
            }
            state.dirty = true;
        }
        self.flush();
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

    /// The song at `path` carries `key`, found for its file's fingerprint
    /// `quick`, as its queue's entry read from a playlist does (nothing
    /// looked at now): it is found by it while the fingerprint holds. Only
    /// inserts/updates `known` when `path` is absent from `known` or its prior
    /// entry failed fingerprint verification (`failed`), so opening an older
    /// `.m3u8` never clobbers a fresher `songs/index.txt` entry.
    /// One carried without a fingerprint (a playlist of an older player) is
    /// read for its key when first used, as one not known is.
    pub fn carry(&self, path: &Path, key: SongKey, quick: Option<u64>) {
        if let Some(quick) = quick {
            let mut state = self.state();
            if state.checked.contains_key(path) {
                return;
            }
            if !state.known.contains_key(path) || state.failed.contains(path) {
                state.known.insert(path.to_owned(), (quick, key));
                state.failed.remove(path);
            }
        }
    }

    /// The key of the song at `path` without reading it whole, as `check`
    /// says: the one known for it while its file's fingerprint is the one
    /// known (a fingerprint found another marks it failed, read again for
    /// its key when its work wants it; the key known stays). None where it
    /// is not known or its fingerprint failed; an error where its file
    /// cannot be read now (nothing marked: a file held or a drive gone for
    /// a moment is not another file).
    pub fn key(&self, path: &Path, check: Check) -> io::Result<Option<SongKey>> {
        let (quick, key) = {
            let state = self.state();
            let checked = state.checked.get(path).copied();
            match (check, checked) {
                (Check::Known | Check::Once, Some(key)) => return Ok(Some(key)),
                (Check::Known | Check::Once, None) if state.failed.contains(path) => {
                    return Ok(None)
                }
                _ => {}
            }
            let Some(&known) = state.known.get(path) else {
                return Ok(None);
            };
            if check == Check::Known {
                return Ok(Some(known.1));
            }
            known
        };
        let now = match check {
            Check::Quick(now) => now,
            _ => fingerprint(path)?,
        };
        let mut state = self.state();
        if now == quick {
            state.failed.remove(path);
            state.checked.insert(path.to_owned(), key);
            Ok(Some(key))
        } else {
            state.checked.remove(path);
            state.failed.insert(path.to_owned());
            Ok(None)
        }
    }

    /// [`Songs::key`] checked once a run (three small reads; then trusted),
    /// none where it cannot be read now.
    pub fn lookup(&self, path: &Path) -> Option<SongKey> {
        self.key(path, Check::Once).ok().flatten()
    }

    /// The key and fingerprint a queue's entry for `path` carries, as
    /// known (nothing looked at): for the playlists written.
    pub fn entry(&self, path: &Path) -> Option<(SongKey, u64)> {
        self.state()
            .known
            .get(path)
            .map(|&(quick, key)| (key, quick))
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
        let folder = self.folder_of(key);
        if folder.is_dir() {
            info(&folder, path);
        }
        Some((folder, input))
    }

    /// [`Songs::find`], the bytes kept for the work where `work` and it is
    /// read now.
    fn find_in(&self, path: &Path, work: bool) -> Option<(SongKey, Input)> {
        if let Some(key) = self.lookup(path) {
            return Some((key, Input::default()));
        }
        let state = self.state();
        let mut state = (self
            .0
            .read
            .wait_while(state, |s| s.reading.iter().any(|p| p == path)))
        .unwrap_or_else(|e| e.into_inner());
        // Read meanwhile by another asker.
        if let Some(key) = state.checked.get(path) {
            return Some((*key, Input::default()));
        }
        state.reading.push(path.to_owned());
        drop(state);
        let read = read_key(path, work);
        #[cfg(test)]
        if let Some(after) = *self.0.after_read.lock().unwrap() {
            after(path);
        }
        let mut state = self.state();
        state.reading.retain(|p| p != path);
        self.0.read.notify_all();
        let (quick, key, bytes) = read?;
        state.known.insert(path.to_owned(), (quick, key));
        state.checked.insert(path.to_owned(), key);
        state.failed.remove(path);
        state.dirty = true;
        let due = (state.written_at).is_none_or(|at| at.elapsed() >= WRITE_AFTER);
        drop(state);
        if due {
            self.flush();
        }
        Some((key, bytes.map_or_else(Input::default, Input::memory)))
    }

    /// The songs known (as they were when read): each one's path and key,
    /// in the order of their paths.
    pub fn known(&self) -> Vec<(PathBuf, SongKey)> {
        let mut all: Vec<(PathBuf, SongKey)> = (self.state().known.iter())
            .map(|(p, (_, key))| (p.clone(), *key))
            .collect();
        all.sort();
        all
    }

    /// Writes [`INFO`] ([`info`]) in the folder of every song known
    /// whose folder is there without one: those made before it was written,
    /// as a data folder taken over. A song's file not readable now is left
    /// for a later start.
    pub fn write_missing_info(&self) {
        for (path, key) in self.known() {
            let folder = self.folder_of(key);
            if folder.is_dir() && !folder.join(INFO).exists() {
                info(&folder, &path);
            }
        }
    }

    /// How many songs are known.
    pub fn len(&self) -> usize {
        self.state().known.len()
    }

    /// Whether no song is known.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes the index whole, durably, where it changed since it was last
    /// written (where it goes while the data folder moves).
    pub fn flush(&self) {
        let _writing = self.0.writing.lock().unwrap_or_else(|e| e.into_inner());
        let text = {
            let mut state = self.state();
            if !std::mem::take(&mut state.dirty) {
                return;
            }
            state.written_at = Some(Instant::now());
            index_text(&state.known, Some(self.0.index_id))
        };
        let file = crate::store::mover::current(&self.0.dir.join(INDEX));
        if let Err(e) = durable::write_atomic(&file, text.as_bytes()) {
            self.state().dirty = true;
            crate::trace::note(format_args!("songs: the index not kept: {e}"));
        } else {
            self.state().id_persisted = true;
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
        if state.dirty {
            let file = crate::store::mover::current(&self.dir.join(INDEX));
            let _ = durable::write_atomic(
                &file,
                index_text(&state.known, Some(self.index_id)).as_bytes(),
            );
        }
    }
}

/// The index kept in `songs` (where it is now while the data folder
/// moves), its optional 128-bit `index_id`, and why it was not read where it
/// was not. It is a cache that can only cost time: a file that cannot be read,
/// of another version, or with a line amiss is as none (every song read again
/// for its key).
fn read_index(songs: &Path) -> (Known, Option<u128>, Option<String>) {
    let bytes = match crate::store::mover::read(&songs.join(INDEX)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return (Known::new(), None, None),
        Err(e) => return (Known::new(), None, Some(e.to_string())),
    };
    let parsed = (std::str::from_utf8(&bytes).ok())
        .and_then(|text| cache::SONG_INDEX.body(text))
        .and_then(parse_index);
    match parsed {
        Some((id, known)) => (known, id, None),
        None => (
            Known::new(),
            None,
            Some("not an index of this version".into()),
        ),
    }
}

/// The index's lines read: an optional `index-id <32 hex>` line first (the
/// index's identity, which the status cache is matched to), then `KEY
/// QUICK PATH` (the key in 32 hex figures, the fingerprint in 16, the path
/// last, as it is), each ended by a new line; none where a line is amiss (a
/// file cut off ends without one).
pub fn parse_index(body: &str) -> Option<(Option<u128>, Known)> {
    if !body.is_empty() && !body.ends_with('\n') {
        return None;
    }
    let mut lines = body.lines().peekable();
    let mut index_id = None;
    if let Some(hex) = lines.peek().and_then(|l| l.strip_prefix(INDEX_ID_PREFIX)) {
        if hex.len() != 32 {
            return None;
        }
        index_id = Some(u128::from_str_radix(hex, 16).ok()?);
        lines.next();
    }
    let mut known = Known::new();
    for line in lines {
        let mut parts = line.splitn(3, ' ');
        let (key, quick, path) = (parts.next()?, parts.next()?, parts.next()?);
        if key.len() != 32 || quick.len() != 16 || path.is_empty() {
            return None;
        }
        let key = SongKey(u128::from_str_radix(key, 16).ok()?);
        known.insert(
            PathBuf::from(path),
            (u64::from_str_radix(quick, 16).ok()?, key),
        );
    }
    Some((index_id, known))
}

/// The index as its file holds it ([`parse_index`]), its header in front,
/// its identity `index_id` (if any), then the songs in the order of their
/// paths' text; a path with a new line in it is left out (read again for
/// its key each run).
pub fn index_text(known: &Known, index_id: Option<u128>) -> String {
    let mut body = String::new();
    if let Some(id) = index_id {
        let _ = writeln!(body, "{INDEX_ID_PREFIX}{id:032x}");
    }
    let mut lines: Vec<(&PathBuf, &(u64, SongKey))> = (known.iter())
        .filter(|(path, _)| !path.as_os_str().to_string_lossy().contains('\n'))
        .collect();
    lines.sort_by_key(|(path, _)| path.as_os_str().to_string_lossy());
    for (path, (quick, key)) in lines {
        let _ = writeln!(body, "{} {quick:016x} {}", key.hex(), path.display());
    }
    cache::SONG_INDEX.wrap(&body)
}

/// `path`'s fingerprint and key, read once and hashed as its bytes come in
/// (the fingerprint's samples taken as they pass); its bytes too where
/// `keep` (and it is [`MOST_KEPT`] at most), read in place into the one
/// buffer the decoder is given.
fn read_key(path: &Path, keep: bool) -> Option<(u64, SongKey, Option<Vec<u8>>)> {
    const CHUNK: usize = 1 << 20;
    let mut file = std::fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let (mut hasher, mut quick) = (Xxh3::new(), Quick::new(size));
    let mut read = |buf: &mut [u8]| loop {
        match file.read(buf) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            other => return other.ok(),
        }
    };
    let keep = keep && size <= MOST_KEPT;
    let mut bytes = vec![
        0u8;
        if keep {
            usize::try_from(size).ok()?
        } else {
            CHUNK
        }
    ];
    let mut at = 0;
    loop {
        let start = if keep { at } else { 0 };
        if start == bytes.len() {
            // Grown since it was looked at.
            bytes.resize(start + CHUNK, 0);
        }
        let end = bytes.len().min(start + CHUNK);
        match read(&mut bytes[start..end])? {
            0 => break,
            n => {
                let new = &bytes[start..start + n];
                hasher.update(new);
                quick.feed(at as u64, new);
                at += n;
            }
        }
    }
    let key = SongKey(hasher.digest128());
    bytes.truncate(at);
    Some((quick.hasher.digest(), key, keep.then_some(bytes)))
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

/// Whether the file `name` in a song's folder (`dir`: `""` the song's
/// own, [`SCENES`], [`PIECES`]) is what the player made and makes again,
/// as the registry of its pieces says ([`crate::store::pieces::registry`]):
/// an output or the manifest of a derived piece, or a file one was kept in
/// before manifests (and a side file of one: a model's log). Never the
/// user's own (edits, grid), the lyrics found (fetched, not made), the
/// pictures drawn (long to make again), nor a file no piece names.
pub fn is_cache(name: &str, dir: &str) -> bool {
    use crate::store::pieces::registry::PICTURES;
    use crate::store::pieces::{Kind, Outputs, PIECES as ALL};
    let path = match dir {
        "" => name.to_owned(),
        dir => format!("{dir}/{name}"),
    };
    let derived = ALL
        .iter()
        .filter(|p| matches!(p.kind, Kind::Derived(_)) && p.id != PICTURES);
    derived.into_iter().any(|p| {
        let output = match p.outputs {
            Outputs::Files(files) => files.iter().any(|o| o.dir == dir && o.names(name)),
            Outputs::Set { dir: set, ext } => {
                set == dir && name.strip_suffix(ext).is_some_and(|s| s.ends_with('.'))
            }
        };
        let manifest = dir == PIECES && name == format!("{}.txt", p.id.0);
        let side = dir.is_empty() && p.sides.contains(&name);
        output || manifest || side || p.before.contains(&path.as_str())
    })
}

/// What a song's file's headers say that its story is made from
/// (`crate::core::story::Song::of`): its title, artist and length, as its
/// folder's [`INFO`] keeps them ([`info`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SongInfo {
    /// Its title tag, if it has one.
    pub title: Option<String>,
    /// Its artist tag, if it has one.
    pub artist: Option<String>,
    /// Its length in seconds, to the millisecond, where its headers say.
    pub duration_secs: Option<f64>,
}

/// The line of [`INFO`] that says its file's headers were read and kept as
/// they are: their length in milliseconds, or [`NO_LENGTH`]. A name no
/// earlier player wrote (theirs, `Duration-Ms:`, kept the tags trimmed):
/// every older info.txt is read from the headers once more.
const LENGTH: &str = "Length-Ms: ";
/// What [`LENGTH`] says of headers that give no length.
const NO_LENGTH: &str = "none";

/// The [`SongInfo`] of the song at `path` whose folder is `folder`: as its
/// [`INFO`] keeps it where its file's headers were read for it before (its
/// [`LENGTH`] line), else its headers read now (never its audio) and kept
/// there, where its folder is (none is made for it). Each reader of a song's
/// story takes it from here, so the worker and the checker build the same
/// song. None where its file's headers cannot be read now.
pub fn info(folder: &Path, path: &Path) -> Option<SongInfo> {
    let file = folder.join(INFO);
    if let Ok(bytes) = crate::store::mover::read(&file) {
        let text = String::from_utf8_lossy(&bytes);
        if text.lines().any(|l| l.starts_with(LENGTH)) {
            return Some(info_of(&text));
        }
    }
    let text = headers_text(path)?;
    if folder.is_dir() {
        let file = crate::store::mover::current(&file);
        if let Err(e) = durable::write_atomic(&file, text.as_bytes()) {
            crate::trace::note(format_args!("{}: {e}", file.display()));
        }
    }
    Some(info_of(&text))
}

/// The [`SongInfo`] of the song at `path` read from its file's headers now,
/// as [`info`] keeps it (nothing kept); none where they cannot be read.
pub fn headers(path: &Path) -> Option<SongInfo> {
    headers_text(path).map(|text| info_of(&text))
}

/// [`INFO`]'s text of the song at `path`'s headers read now.
fn headers_text(path: &Path) -> Option<String> {
    let probed = jodel_playback::probe_header(path).ok()?;
    let ms = (probed.duration()).map(|d| (d.as_secs_f64() * 1000.0).round() as u64);
    Some(info_text(&probed.tags, ms))
}

/// The [`SongInfo`] [`INFO`]'s `text` keeps.
fn info_of(text: &str) -> SongInfo {
    let mut out = SongInfo::default();
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("Title: ") {
            out.title = Some(unescaped(v));
        } else if let Some(v) = line.strip_prefix("Artist: ") {
            out.artist = Some(unescaped(v));
        } else if let Some(v) = line.strip_prefix(LENGTH) {
            out.duration_secs = v.parse::<u64>().ok().map(|ms| ms as f64 / 1000.0);
        }
    }
    out
}

/// [`INFO`]'s text for `tags` and the file's length `duration_ms`: `Title: …`,
/// `Artist: …`, `Album: …`, `Year: …`, each it has, exactly as its tags have
/// it, empty or spaces alone too ([`escaped`]; the year from a `DATE`,
/// `YEAR`, `TDRC` or `TYER` tag, its first four figures), then [`LENGTH`]
/// (none: [`NO_LENGTH`]).
fn info_text(tags: &jodel_playback::Tags, duration_ms: Option<u64>) -> String {
    let year = ["date", "year", "tdrc", "tyer"]
        .iter()
        .find_map(|k| tags.get(k))
        .map(|d| d.trim().chars().take(4).collect::<String>())
        .filter(|y| y.len() == 4 && y.chars().all(|c| c.is_ascii_digit()));
    let lines = [
        ("Title", tags.title.as_deref()),
        ("Artist", tags.artist.as_deref()),
        ("Album", tags.album.as_deref()),
        ("Year", year.as_deref()),
    ];
    let mut text = String::new();
    for (name, value) in lines {
        if let Some(v) = value {
            let _ = writeln!(text, "{name}: {}", escaped(v));
        }
    }
    match duration_ms {
        Some(ms) => writeln!(text, "{LENGTH}{ms}"),
        None => writeln!(text, "{LENGTH}{NO_LENGTH}"),
    }
    .expect("a string takes text");
    text
}

/// `value` on one line: a backslash, a new line and a return written as
/// `\\`, `\n` and `\r` ([`unescaped`] reads it back as it was).
fn escaped(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

/// What [`escaped`] wrote, as it was.
fn unescaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        out.push(match chars.next() {
            Some('n') => '\n',
            Some('r') => '\r',
            Some(other) => other,
            None => '\\',
        });
    }
    out
}

/// Forgets what the player can make again in each song's folder under
/// `songs` ([`is_cache`]): how many files went.
pub fn forget_caches(songs: &Path) -> usize {
    let mut count = 0;
    let mut forget = |song: &Path, dir: &str| {
        for entry in std::fs::read_dir(song.join(dir))
            .into_iter()
            .flatten()
            .flatten()
        {
            let name = entry.file_name().to_string_lossy().into_owned();
            if entry.file_type().is_ok_and(|t| t.is_file())
                && is_cache(&name, dir)
                && std::fs::remove_file(entry.path()).is_ok()
            {
                count += 1;
            }
        }
    };
    for song in folders(songs) {
        // The manifests first: no reader trusts a piece after.
        forget(&song, PIECES);
        forget(&song, "");
        forget(&song, SCENES);
        forget(&song, ALIGNMENTS);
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
    fn info_holds_the_tags_a_person_knows_a_song_by() {
        let mut tags = jodel_playback::Tags {
            title: Some("Mr Rock & Roll".into()),
            artist: Some("Amy MacDonald".into()),
            album: Some(" This Is the Life ".into()),
            ..Default::default()
        };
        tags.all.push(("DATE".into(), "2007-07-30".into()));
        assert_eq!(
            info_text(&tags, Some(192_345)),
            "Title: Mr Rock & Roll\nArtist: Amy MacDonald\nAlbum:  This Is the Life \nYear: 2007\nLength-Ms: 192345\n"
        );
        // Only what it has; a year that is not one left out.
        let tags = jodel_playback::Tags {
            title: Some("Untitled".into()),
            all: vec![("TYER".into(), "unknown".into())],
            ..Default::default()
        };
        assert_eq!(info_text(&tags, None), "Title: Untitled\nLength-Ms: none\n");
        assert_eq!(
            info_text(&jodel_playback::Tags::default(), None),
            "Length-Ms: none\n"
        );
    }

    /// A song's title and artist come back from info.txt exactly as its
    /// tags have them (spaces around them, a new line, nothing but spaces),
    /// so its story's song is the one the tags made before info.txt was
    /// read for it (74faaa77's `Song::of` of the probe): the same title and
    /// artist digest, its plan standing.
    #[test]
    fn info_keeps_the_tags_as_the_story_was_planned_by() {
        use crate::core::story::Song;
        let path = Path::new("x/01 - Track.flac");
        let lyrics = jodel_lyrics::Lyrics::parse_text("Hello\n", jodel_lyrics::Source::Unknown);
        for (title, artist) in [
            (Some("  Spaced Title "), Some(" X")),
            (Some("Two\nlines \\ back\\n"), None),
            (Some("   "), Some("")),
            (None, Some("Only artist")),
        ] {
            let tags = jodel_playback::Tags {
                title: title.map(Into::into),
                artist: artist.map(Into::into),
                ..Default::default()
            };
            let kept = info_of(&info_text(&tags, Some(180_000)));
            let now = Song::of(&kept, path, &lyrics);
            // As the worker made it from the tags before.
            let before = Song {
                title: tags.title.clone().unwrap_or_else(|| "01 - Track".into()),
                artist: tags.artist.clone().unwrap_or_default(),
                ..now.clone()
            };
            let digest = |s: &Song| crate::store::pieces::views::title_artist(s).digest();
            assert_eq!(digest(&now), digest(&before), "{title:?} {artist:?}");
            assert_eq!(kept.duration_secs, Some(180.0));
        }
        // An info.txt of an earlier player (trimmed, `Duration-Ms:`) is no
        // reading of the headers: they are read again, and kept.
        let dir = jodel_testkit::TempDir::new("song-info-older");
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/formats");
        let file = dir.join("a.mp3");
        std::fs::copy(fixtures.join("lossy.mp3"), &file).unwrap();
        let folder = dir.join("song");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(INFO), "Title: x\nDuration-Ms: 1000\n").unwrap();
        let read = info(&folder, &file).unwrap();
        assert_eq!(read.title.as_deref(), Some("Format Test"));
        let kept = std::fs::read_to_string(folder.join(INFO)).unwrap();
        assert!(
            kept.contains(LENGTH) && !kept.contains("Duration-Ms"),
            "{kept}"
        );
        assert_eq!(info(&folder, &file), Some(read), "kept, read as it is");
    }

    /// A folder made before its info.txt was written gets one; a song
    /// whose folder is not there gets no folder made for it.
    #[test]
    fn a_folder_without_info_gets_one_and_no_folder_is_made() {
        let dir = jodel_testkit::TempDir::new("song-info");
        let songs = Songs::open(dir.join("songs"));
        // The formats' fixtures, tagged ("Format Test" by "Fixture Band").
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/formats");
        let (a, b) = (dir.join("a.mp3"), dir.join("b.flac"));
        std::fs::copy(fixtures.join("lossy.mp3"), &a).unwrap();
        std::fs::copy(fixtures.join("lossless.flac"), &b).unwrap();
        let (ka, kb) = (songs.find(&a).unwrap(), songs.find(&b).unwrap());
        std::fs::create_dir_all(songs.folder_of(ka)).unwrap();
        songs.write_missing_info();
        let info = std::fs::read_to_string(songs.folder_of(ka).join(INFO)).unwrap();
        assert!(
            info.starts_with("Title: Format Test\nArtist: Fixture Band\nAlbum: Formats\n"),
            "{info}"
        );
        assert!(!songs.folder_of(kb).exists(), "no folder made for b");
    }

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

    /// A file of `len` bytes, each its place's.
    fn bytes(len: u64) -> Vec<u8> {
        (0..len).map(|i| (i * 7 % 251) as u8).collect()
    }

    /// The fingerprint is the file's size and its whole (under three
    /// samples) or three samples: stable at every edge, every read inside
    /// the file; another size, or a byte changed in a sample, another.
    #[test]
    fn the_fingerprint_is_the_size_and_three_samples() {
        let dir = jodel_testkit::TempDir::new("song-fingerprint");
        let file = dir.join("song.flac");
        let edges = [
            0,
            1,
            SAMPLE,
            2 * SAMPLE,
            3 * SAMPLE - 1,
            3 * SAMPLE,
            3 * SAMPLE + 1,
        ];
        let mut seen = Vec::new();
        for len in edges {
            std::fs::write(&file, bytes(len)).unwrap();
            let quick = fingerprint(&file).unwrap_or_else(|_| panic!("{len} bytes read"));
            assert_eq!(fingerprint(&file).ok(), Some(quick), "{len} bytes: stable");
            // As a read for the key takes it, the bytes streaming past.
            for keep in [false, true] {
                assert_eq!(
                    read_key(&file, keep).map(|r| r.0),
                    Some(quick),
                    "{len}, {keep}"
                );
            }
            assert!(!seen.contains(&quick), "{len} bytes: its own");
            seen.push(quick);
        }
        // A large file: each sample, and only the samples, count.
        let len = 10 * SAMPLE;
        let whole = bytes(len);
        std::fs::write(&file, &whole).unwrap();
        let quick = fingerprint(&file).unwrap();
        let middle = (len - SAMPLE) / 2;
        for (at, counts) in [
            (0, true),
            (middle + 5, true),
            (len - 1, true),
            (2 * SAMPLE, false),
        ] {
            let mut changed = whole.clone();
            changed[at as usize] ^= 0xff;
            std::fs::write(&file, &changed).unwrap();
            assert_eq!(
                fingerprint(&file).ok() != Some(quick),
                counts,
                "a byte at {at}"
            );
        }
        // Another size, the samples the same: another.
        let mut longer = whole.clone();
        longer.splice(SAMPLE as usize..SAMPLE as usize, [0u8; 2]);
        longer.truncate(len as usize + 2);
        std::fs::write(&file, &longer).unwrap();
        assert_ne!(fingerprint(&file).ok(), Some(quick));
        assert!(fingerprint(&dir.join("gone.flac")).is_err());
    }

    /// A song is read once for its key: then the index knows it, and knows
    /// it again in another run (read from its file); moved, it has the same
    /// key; its bytes changed (seen in another run), another.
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
        assert!(text.starts_with("jodeldiplom-cache song-index 2 by "));
        let body = cache::SONG_INDEX.body(&text).unwrap();
        assert_eq!(parse_index(body).map(|(_, k)| k.len()), Some(1));
        // Another run: the index read from its file.
        let again = Songs::open(dir.join("songs"));
        assert_eq!(again.lookup(&song), Some(key));
        // Moved: read again, the same key.
        let moved = dir.join("elsewhere/renamed.flac");
        durable::write_atomic(&moved, b"one").unwrap();
        assert_eq!(again.find(&moved), Some(key));
        // Retagged: in a run that has not checked it yet, another key.
        std::fs::write(&song, b"retagged").unwrap();
        assert_ne!(Songs::open(dir.join("songs")).find(&song), Some(key));
        assert_eq!(again.find(&dir.join("gone.flac")), None);
    }

    /// A library copied to another disk, its files' times all new: the
    /// index still knows every song (by its fingerprint), none read again.
    #[test]
    fn a_library_copied_with_new_times_is_still_known() {
        let dir = jodel_testkit::TempDir::new("song-copied");
        let song = dir.join("a.flac");
        std::fs::write(&song, bytes(4 * SAMPLE)).unwrap();
        let key = Songs::open(dir.join("songs")).find(&song).unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(&song).unwrap();
        f.set_modified(std::time::SystemTime::now() - Duration::from_secs(3600))
            .unwrap();
        drop(f);
        let songs = Songs::open(dir.join("songs"));
        songs.after_read(|_| panic!("read again"));
        assert_eq!(songs.find(&song), Some(key));
    }

    /// The index is a cache that can only cost time: gone, garbage, cut
    /// off or of another version, it is as none (each song read again for
    /// its key, the right one), then written whole again.
    #[test]
    fn the_index_lost_or_damaged_costs_only_reading_again() {
        let dir = jodel_testkit::TempDir::new("song-index-damaged");
        let song = dir.join("a.flac");
        std::fs::write(&song, b"one").unwrap();
        let key = Songs::open(dir.join("songs")).find(&song).unwrap();
        let index = dir.join("songs").join(INDEX);
        let whole = std::fs::read(&index).unwrap();
        let damages: [Option<Vec<u8>>; 5] = [
            None,
            Some(vec![0xff, 0x00, 0x13, 0x37]),
            Some(whole[..whole.len() - 7].to_vec()),
            Some(b"jodeldiplom-cache song-index 9 by x\n".to_vec()),
            Some(b"jodeldiplom-cache song-index 1 by x\n".to_vec()),
        ];
        for damage in damages {
            match damage {
                None => std::fs::remove_file(&index).unwrap(),
                Some(bytes) => std::fs::write(&index, bytes).unwrap(),
            }
            // Another run: a damaged or missing index gets a fresh index_id.
            let songs = Songs::open(dir.join("songs"));
            assert_eq!(songs.lookup(&song), None, "not taken from a damaged index");
            assert_eq!(songs.find(&song), Some(key));
            let rewritten = std::fs::read_to_string(&index).unwrap();
            let body = cache::SONG_INDEX.body(&rewritten).unwrap();
            let (id, known) = parse_index(body).unwrap();
            assert_eq!(id, Some(songs.index_id()));
            assert_eq!(known.get(&song).map(|&(_, k)| k), Some(key));
        }
        // Its bytes changed: another key.
        std::fs::write(&song, b"two").unwrap();
        assert_eq!(
            Songs::open(dir.join("songs")).find(&song),
            Some(SongKey::of(b"two"))
        );
    }

    /// A path with a new line in it would break the index's lines: it is
    /// left out (its song read again for its key each run).
    #[test]
    fn a_path_with_a_new_line_is_left_out_of_the_index() {
        let mut known = Known::new();
        known.insert(PathBuf::from("/m/a.flac"), (1, SongKey(1)));
        known.insert(PathBuf::from("/m/b\n.flac"), (2, SongKey(2)));
        let text = index_text(&known, None);
        let back = parse_index(cache::SONG_INDEX.body(&text).unwrap())
            .unwrap()
            .1;
        assert_eq!(back.len(), 1);
        assert!(back.contains_key(Path::new("/m/a.flac")));
    }

    /// A key a queue's entry carries holds while its file's fingerprint
    /// does: nothing read for it. Its file replaced (another size, or the
    /// same size with other bytes in a sample): read again, another key,
    /// which the entry carries from then on. One carried without a
    /// fingerprint is read for its key.
    #[test]
    fn a_carried_key_holds_while_its_fingerprint_does() {
        let dir = jodel_testkit::TempDir::new("song-carried");
        let song = dir.join("song.flac");
        let old = bytes(5 * SAMPLE);
        std::fs::write(&song, &old).unwrap();
        let (key, quick) = (SongKey(42), fingerprint(&song).unwrap());
        let carried = || {
            let songs = Songs::open(dir.join("songs"));
            songs.carry(&song, key, Some(quick));
            songs
        };
        let songs = carried();
        songs.after_read(|_| panic!("read"));
        assert_eq!(songs.find(&song), Some(key), "trusted: nothing read");
        // A check failed is remembered for the run: read again once.
        let failing = carried();
        std::fs::write(&song, bytes(5 * SAMPLE + 1)).unwrap();
        assert_eq!(failing.lookup(&song), None);
        std::fs::remove_file(&song).unwrap();
        assert_eq!(failing.lookup(&song), None, "not looked at again");
        std::fs::write(&song, &old).unwrap();
        assert_eq!(failing.lookup(&song), None, "until read again");
        let mut same_size = old.clone();
        same_size[0] ^= 1;
        for replaced in [bytes(6 * SAMPLE), same_size] {
            std::fs::write(&song, &replaced).unwrap();
            let songs = carried();
            assert_eq!(songs.lookup(&song), None);
            assert_eq!(songs.find(&song), Some(SongKey::of(&replaced)));
            let entry = (SongKey::of(&replaced), fingerprint(&song).unwrap());
            assert_eq!(songs.entry(&song), Some(entry), "carried from now on");
        }
        let songs = Songs::open(dir.join("songs-old"));
        songs.carry(&song, key, None);
        assert_eq!(songs.lookup(&song), None);
        assert_ne!(songs.find(&song), Some(key), "read for its key");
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

    /// `--clean-cache` forgets what the registry says is made again: each
    /// derived piece's outputs and manifest, and the files they were kept
    /// in before manifests; the user's own, the lyrics found, the pictures
    /// drawn (with their manifest) and what no piece names stay.
    #[test]
    fn clean_cache_forgets_derived_outputs_only() {
        let dir = jodel_testkit::TempDir::new("song-forget");
        let folder = SongKey(7).folder(&dir);
        let derived = [
            BEATS,
            STEMS,
            STORY,
            "story.model.txt",
            "beats.0123456789abcdef.wave",
            "stems.0000000000000000.bin",
            "lyrics.timed.0123456789abcdef.lrc",
            "voice-evidence.0123456789abcdef.bin",
            crate::work::lyrics::evidence::BEFORE,
            "vocal-tracks.0123456789abcdef.bin",
            "alignments/v27.lrc",
            "pieces/alignment-takes.txt",
            "alignment-evidence-v1.bin",
            "loudness.txt",
            "pieces/analysis.txt",
            "pieces/story-plan.txt",
            "scenes/scenes.txt",
            "scenes/scenes.0123456789abcdef.txt",
            "scenes/scene-01.parts",
            // SHARP's and InfiniSplat's: their files and manifests together.
            "scenes/scene-01.sharp",
            "pieces/scene-sharp.txt",
            "scenes/scene-01.infinisplat",
            "pieces/scene-infinisplat.txt",
            "preview.0123456789abcdef.png",
            "pieces/scene-preview.txt",
        ];
        let kept = [
            LYRIC_EDITS,
            "lyric-edits.unsaved.1765600000.txt",
            "lyric-edits.reverted.1765600000.txt",
            "lyric-edits.v3.txt",
            GRID,
            INFO,
            "lyrics.lrc",
            "lyrics.0123456789abcdef.lrc",
            "lyrics.none",
            "pieces/lyrics-text.txt",
            "pieces/pictures.txt",
            "scenes/scene-01.png",
            "scenes/seeds.txt",
        ];
        for name in derived.iter().chain(&kept) {
            durable::write_atomic(&folder.join(name), b"x").unwrap();
        }
        assert_eq!(forget_caches(&dir), derived.len());
        for name in kept {
            assert!(folder.join(name).is_file(), "{name}");
        }
        assert_eq!(folders(&dir), vec![folder]);
    }

    /// `index_id` persists across runs, parses legacy `index.txt` files without
    /// an `index-id` header cleanly (generating a fresh random id persisted on
    /// next write), and changes when the index is deleted.
    #[test]
    fn index_id_round_trips_and_upgrades_legacy_index() {
        let dir = jodel_testkit::TempDir::new("song-index-id");
        let songs_dir = dir.join("songs");
        let a = dir.join("a.flac");
        let b = dir.join("b.flac");
        std::fs::write(&a, b"alpha").unwrap();
        std::fs::write(&b, b"beta").unwrap();

        // Legacy index without an `index-id` line parses cleanly.
        let mut legacy_known = Known::new();
        legacy_known.insert(a.clone(), (fingerprint(&a).unwrap(), SongKey::of(b"alpha")));
        durable::create_dir_all(&songs_dir).unwrap();
        durable::write_atomic(
            &songs_dir.join(INDEX),
            index_text(&legacy_known, None).as_bytes(),
        )
        .unwrap();

        let songs = Songs::open(&songs_dir);
        let id = songs.index_id();
        assert_ne!(id, 0);
        assert_eq!(
            songs.key(&a, Check::Known).unwrap(),
            Some(SongKey::of(b"alpha"))
        );
        // Persisted on next write.
        assert_eq!(songs.find(&b), Some(SongKey::of(b"beta")));
        songs.flush();

        let reopened = Songs::open(&songs_dir);
        assert_eq!(reopened.index_id(), id);
        assert_eq!(
            reopened.key(&a, Check::Known).unwrap(),
            Some(SongKey::of(b"alpha"))
        );
        assert_eq!(
            reopened.key(&b, Check::Known).unwrap(),
            Some(SongKey::of(b"beta"))
        );

        // Deleting index.txt produces a new distinct index_id.
        std::fs::remove_file(songs_dir.join(INDEX)).unwrap();
        let fresh = Songs::open(&songs_dir);
        assert_ne!(fresh.index_id(), id);
    }

    /// `Songs::carry` updates stale unchecked entries (clearing `failed` when
    /// `quick` changes), while never overwriting an entry already verified in
    /// `checked`.
    #[test]
    fn carry_updates_unchecked_entries_and_respects_checked() {
        let dir = jodel_testkit::TempDir::new("song-carry-update");
        let songs_dir = dir.join("songs");
        let track = dir.join("t.flac");
        std::fs::write(&track, b"v1-bytes").unwrap();
        let k1 = SongKey::of(b"v1-bytes");
        let q1 = fingerprint(&track).unwrap();

        // Seed index with v1.
        let songs = Songs::open(&songs_dir);
        assert_eq!(songs.find(&track), Some(k1));
        songs.flush();

        // File is updated on disk to v2; a new run opens stale v1 index.
        std::fs::write(&track, b"v2-bytes-longer").unwrap();
        let k2 = SongKey::of(b"v2-bytes-longer");
        let q2 = fingerprint(&track).unwrap();
        assert_ne!(q1, q2);

        let songs = Songs::open(&songs_dir);
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k1));
        // Stale lookup fails and marks `failed`.
        assert_eq!(songs.lookup(&track), None);
        assert_eq!(songs.key(&track, Check::Known).unwrap(), None);
        // Newer carried `#JODEL` entry replaces stale known and clears `failed`.
        songs.carry(&track, k2, Some(q2));
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k2));
        assert_eq!(songs.lookup(&track), Some(k2));

        // Now `track` is in `checked`: a stale carry must NOT overwrite it.
        songs.carry(&track, k1, Some(q1));
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k2));
        assert_eq!(songs.entry(&track), Some((k2, q2)));
    }

    /// A key checked `Now` or by a `Quick` fingerprint bypasses `checked`, detect
    /// mid-session file changes, and never delete the old key from `known`.
    #[test]
    fn a_key_checked_now_detects_changes_without_deleting_known() {
        let dir = jodel_testkit::TempDir::new("song-fp-fresh");
        let songs = Songs::open(dir.join("songs"));
        let track = dir.join("t.flac");
        std::fs::write(&track, b"original").unwrap();
        let k1 = songs.find(&track).unwrap();
        let q1 = fingerprint(&track).unwrap();
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k1));
        assert_eq!(songs.key(&track, Check::Now).unwrap(), Some(k1));

        // Mutate file mid-session while `track` is in `checked`.
        std::fs::write(&track, b"modified-audio").unwrap();
        let q2 = fingerprint(&track).unwrap();
        assert_ne!(q1, q2);
        // Cached `lookup` still trusts `checked`, whereas one checked now catches it.
        assert_eq!(songs.lookup(&track), Some(k1));
        assert_eq!(songs.key(&track, Check::Now).unwrap(), None);
        assert_eq!(songs.key(&track, Check::Known).unwrap(), None);
        // Old entry in `known` is NOT deleted.
        assert_eq!(songs.entry(&track), Some((k1, q1)));

        // A `Quick` fingerprint matches when given `q1` and rejects `q2`.
        assert_eq!(songs.key(&track, Check::Quick(q1)).unwrap(), Some(k1));
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k1));
        assert_eq!(songs.key(&track, Check::Quick(q2)).unwrap(), None);
        assert_eq!(songs.key(&track, Check::Known).unwrap(), None);
        assert_eq!(songs.entry(&track), Some((k1, q1)));
    }

    /// A key checked `Now` returns `Err` (never inserting into `failed`) on I/O
    /// errors such as a missing file, one checked `Once` re-checks unchecked
    /// entries and skips already-checked ones, and `carry` never clobbers a
    /// fresher non-failed `known` entry from `songs/index.txt`.
    #[test]
    fn fingerprint_io_error_ensure_and_carry_preserve_fresher_known() {
        let dir = jodel_testkit::TempDir::new("song-fp-io-carry");
        let songs_dir = dir.join("songs");
        let track = dir.join("t.flac");
        std::fs::write(&track, b"fresh-audio-v2").unwrap();
        let k_fresh = SongKey::of(b"fresh-audio-v2");
        let q_fresh = fingerprint(&track).unwrap();

        let songs = Songs::open(&songs_dir);
        assert_eq!(songs.find(&track), Some(k_fresh));
        songs.flush();

        // Reopen fresh session: `track` is in `known` (not `checked`, not `failed`).
        let songs = Songs::open(&songs_dir);
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k_fresh));

        // Opening an older playlist must NOT overwrite the fresher `songs/index.txt` entry!
        let k_stale = SongKey::of(b"stale-audio-v1");
        songs.carry(&track, k_stale, Some(q_fresh ^ 0xFF));
        assert_eq!(songs.key(&track, Check::Known).unwrap(), Some(k_fresh));
        assert_eq!(songs.entry(&track), Some((k_fresh, q_fresh)));

        // `Once` checks disk once (marking `checked`), then trusts `checked`.
        assert_eq!(songs.key(&track, Check::Once).unwrap(), Some(k_fresh));
        std::fs::remove_file(&track).unwrap();
        assert_eq!(
            songs.key(&track, Check::Once).unwrap(),
            Some(k_fresh),
            "already-checked entry skips re-read"
        );

        // `Now` always reads disk: missing file returns `Err` and
        // does NOT insert into `failed` (the key known remains).
        let err = songs.key(&track, Check::Now).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(
            songs.key(&track, Check::Known).unwrap(),
            Some(k_fresh),
            "transient I/O error must not poison the key known"
        );
    }
}
