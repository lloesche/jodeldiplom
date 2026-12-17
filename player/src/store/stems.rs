//! The tracks' stems kept on disk ([`jodel_playback::stem_file`]), so a
//! track is separated once: when it is got ready (its analysis writes
//! them), not each time it plays on stems.
//!
//! They are kept in each song's folder ([`crate::store::song::STEMS`]).
//! All of them are kept under [`BUDGET`]: after a file is written, the
//! least recently used go first (a file read for playing counts as used).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::SystemTime;

use jodel_playback::stem_file::{StemFile, StemStore};

use crate::store::pieces::commit::{self, Found};
use crate::store::pieces::registry::{self, STEMS, STEMS_FILE};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{check, Hash, State};
use crate::store::song::Songs;
use crate::work::status::Broken;

/// How much the stems may take on disk, at most (a four-minute song takes
/// about 60 to 120 MB).
pub const BUDGET: u64 = 30 * 1024 * 1024 * 1024;

/// What the stems of the song in `song` are written under until they are
/// whole and named by their hash: a name of the stems' piece's shape (one a
/// crash leaves is swept as a leftover, or taken over where whole:
/// [`adopt`]), new for each separation, so that no leftover of an earlier
/// one is ever written into while the sweep lets it go.
pub fn writing(song: &Path) -> PathBuf {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let seed = format!(
        "{} {} {n} {}",
        now.as_nanos(),
        std::process::id(),
        song.display()
    );
    song.join(STEMS_FILE.name(Hash::of(seed.as_bytes())))
}

/// How long a stems file no manifest names must lie untouched before it is
/// taken over ([`adopt`]): a separation commits its own within a moment.
pub const ORPHAN_SETTLE: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// The stems file in the song's folder `song` (whether or not it is
/// there): as their manifest names it (the manifest read, the file not:
/// it is checked whole as it is opened); where there is none, the file
/// they were kept in before manifests ([`crate::store::song::STEMS`]).
pub fn file_in(song: &Path) -> PathBuf {
    match commit::found(song, STEMS) {
        Found::Parsed(m) => m.outputs.first().map_or_else(
            || song.join(crate::store::song::STEMS),
            |o| song.join(&o.name),
        ),
        _ => song.join(crate::store::song::STEMS),
    }
}

/// Whether the stems are kept in the song's folder `song` (whole: opened,
/// its head, end and index read). Only read: stems not whole are not kept,
/// and the next separation's commit replaces them.
pub fn is_kept(song: &Path) -> bool {
    let at = crate::store::mover::locate(&file_in(song));
    at.is_file() && StemFile::open(&at).is_ok()
}

/// The stems kept in the song's folder `song` where they stand (made from
/// this song by this separator, in this format: never separated again
/// then), opened; none where they do not (or none are committed: those
/// kept before manifests are taken over first, [`adopt`]); an error where
/// their manifest cannot be read now or is a newer player's (nothing is
/// separated again for that).
pub fn standing(song: &Path) -> io::Result<Option<StemFile>> {
    let m = match commit::found(song, STEMS) {
        Found::Parsed(m) => m,
        Found::NotFound | Found::Damaged => return Ok(None),
        Found::Newer => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the stems' manifest is a newer player's: left as it is",
            ))
        }
        Found::Failed(e) => return Err(e),
    };
    if !judged_current(song, &m)? {
        return Ok(None);
    }
    let Some(o) = m.outputs.first() else {
        return Ok(None);
    };
    match StemFile::open(&crate::store::mover::locate(&song.join(&o.name))) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
            ) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Whether the stems' manifest `m` in the song's folder `song` is this
/// player's for the song as it is now (made of it by this separator).
fn judged_current(song: &Path, m: &crate::store::pieces::Manifest) -> io::Result<bool> {
    let digests = check::digests(registry::piece(STEMS), &SongWorld::of(song))?;
    Ok(check::judge(registry::piece(STEMS), Some(m), &digests) == State::Current)
}

/// Whether the song's folder `song` has its stems committed as this player
/// makes them now (their file, then, is to open as such).
fn current(song: &Path) -> bool {
    match commit::found(song, STEMS) {
        Found::Parsed(m) => judged_current(song, &m).unwrap_or(false),
        _ => false,
    }
}

/// Commits the stems written whole at `written` (in the song's folder
/// `song`) as the song's stems: named by their hash, then their manifest
/// (taken over as `adopted` says, if they were); the file kept before
/// manifests goes once they are.
fn commit_written(song: &Path, written: &Path, adopted: Option<&str>) -> io::Result<()> {
    // Its inputs first: nothing renamed where it is not to be committed.
    let digests = check::digests(registry::piece(STEMS), &SongWorld::of(song))?;
    if let Some(what) = check::wanting(registry::piece(STEMS), &digests) {
        return Err(io::Error::other(format!("its {what} is not to be had now")));
    }
    let (_, hash) = Hash::of_file(written)?;
    let name = STEMS_FILE.name(hash);
    let to = crate::store::mover::current(&song.join(&name));
    if written != to {
        // New before it takes the piece's shape: a crash before its
        // manifest leaves no old leftover for the sweep, but a whole file
        // taken over again ([`adopt`]).
        commit::mark_new(written)?;
        durable::rename_durable(written, &to)?;
    }
    let mut staging = commit::begin(song, registry::piece(STEMS), &digests);
    staging.take_hashed(&name, hash)?;
    if let Some(how) = adopted {
        staging.adopted(how);
    }
    staging.commit()?;
    Ok(())
}

/// Takes over whole stems the song's folder `song` holds where they have no
/// manifest: a file of the piece's shape no manifest names (a separation or
/// a damaged manifest), the newest; named by their hash and committed (one
/// rename, one read for the hash), never separated again. Left alone where
/// their manifest is there (read or not).
pub fn adopt(song: &Path) -> io::Result<()> {
    if !commit::absent(song, STEMS)? {
        return Ok(());
    }
    let whole = |at: &Path| at.is_file() && StemFile::open(at).is_ok();
    let folder = crate::store::mover::locate(song);
    // Settled a while: never one a separation just finishing is renaming
    // to its hash's name and committing.
    let now = SystemTime::now();
    let settled = |t: &SystemTime| now.duration_since(*t).unwrap_or_default() >= ORPHAN_SETTLE;
    let mut orphans: Vec<(SystemTime, PathBuf)> =
        (fs::read_dir(&folder).into_iter().flatten().flatten())
            .filter(|e| STEMS_FILE.names(&e.file_name().to_string_lossy()))
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
            .filter(|(t, at)| settled(t) && whole(at))
            .collect();
    orphans.sort();
    match orphans.pop() {
        Some((_, at)) => commit_written(song, &at, Some("stems no manifest named, whole")),
        None => Ok(()),
    }
}

/// The tracks whose stems are being written into their files now
/// ([`Keeping`]).
static SEPARATING: (Mutex<Vec<PathBuf>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// The stems of a track written into their file as they are separated
/// (by its analysis). While it lives, what wants them waits for the file
/// ([`open_waiting`]) rather than separate them again beside it, which
/// would halve the speed of both on the one background separator; a write
/// that fails ends it (dropped), so no one waits for a file that will not
/// come.
pub struct Keeping {
    writer: jodel_playback::StemWriter,
    to: PathBuf,
    _separating: Separating,
}

impl Keeping {
    /// The stems of `path` (at `rate`, separated by `separator`) to be
    /// written into the file `to` (in the song's folder: [`writing`]) and
    /// committed as the song's once whole; `None` when it cannot be made
    /// (they are separated live then).
    pub fn create(to: &Path, path: &Path, rate: u32, separator: &str) -> Option<Keeping> {
        let writer = jodel_playback::StemWriter::create(to, rate, separator).ok()?;
        Some(Keeping {
            writer,
            to: to.to_path_buf(),
            _separating: Separating::new(path),
        })
    }

    /// The next frames ([`jodel_playback::StemWriter::push`]).
    pub fn push(
        &mut self,
        stems: jodel_playback::stems::PerStem<[&[f32]; 2]>,
    ) -> std::io::Result<()> {
        self.writer.push(stems)
    }

    /// The song's folder the stems are kept in.
    pub fn song(&self) -> Option<PathBuf> {
        self.to.parent().map(Path::to_path_buf)
    }

    /// The file made whole and committed as the song's stems (named by
    /// their hash: [`commit_written`]), then those waiting for it told.
    pub fn finish(self) -> std::io::Result<()> {
        self.writer.finish()?;
        let song = self
            .to
            .parent()
            .ok_or_else(|| io::Error::other("no song's folder"))?;
        commit_written(song, &self.to, None)
    }
}

/// A track marked as having its stems written now ([`Keeping`]).
struct Separating(PathBuf);

impl Separating {
    fn new(path: &Path) -> Separating {
        let (list, _) = &SEPARATING;
        list.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(path.to_owned());
        Separating(path.to_owned())
    }
}

impl Drop for Separating {
    fn drop(&mut self) {
        let (list, changed) = &SEPARATING;
        let mut list = list.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = list.iter().position(|p| *p == self.0) {
            list.swap_remove(at);
        }
        changed.notify_all();
    }
}

/// Waits while the stems of `path` are being written into their file
/// ([`Keeping`]).
fn wait_kept(path: &Path) {
    let (list, changed) = &SEPARATING;
    let list = list.lock().unwrap_or_else(|e| e.into_inner());
    let _done = changed
        .wait_while(list, |list| list.iter().any(|p| p == path))
        .unwrap_or_else(|e| e.into_inner());
}

/// The stems kept in `file` read through from its start, `chunk` frames at
/// a time, each chunk given to `take` with its first frame (each stem's
/// left and right); an error where they cannot be read, end early, or
/// `take` stops (its error).
pub fn read_through(
    file: &mut StemFile,
    chunk: usize,
    mut take: impl FnMut(u64, &jodel_playback::stems::PerStem<[&[f32]; 2]>) -> Result<(), String>,
) -> Result<(), String> {
    let mut at = 0u64;
    while at < file.frames() {
        let stems = file
            .read(at, chunk)
            .map_err(|e| format!("the stems kept: {e}"))?;
        let n = stems.0[0][0].len();
        if n == 0 {
            return Err("the stems kept end early".into());
        }
        let view = jodel_playback::stems::PerStem(std::array::from_fn(|s| {
            [stems.0[s][0].as_slice(), stems.0[s][1].as_slice()]
        }));
        take(at, &view)?;
        at += n as u64;
    }
    Ok(())
}

/// The stems of the song at `path` kept in its folder `song`, opened
/// ([`open`]); when none are, but they are being written into their file
/// now ([`Keeping`]), once they are.
pub fn open_waiting(song: &Path, path: &Path) -> Option<StemFile> {
    open(song).or_else(|| {
        wait_kept(path);
        open(song)
    })
}

/// The stems kept in the song's folder `song`, opened (and marked as
/// used).
pub fn open(song: &Path) -> Option<StemFile> {
    // Where it is now: while the data folder moves, not yet moved is where
    // it was.
    let file = crate::store::mover::locate(&file_in(song));
    let opened = StemFile::open(&file).ok()?;
    let _ = commit::mark_new(&file);
    Some(opened)
}

/// Deletes the least recently used stems files in the songs' folders in
/// `songs` until they take `budget` bytes at most. Returns the [`SongKey`]s
/// whose stems were evicted so the app can invalidate in-memory readiness.
pub fn prune(songs: &Path, budget: u64) -> Vec<crate::store::song::SongKey> {
    let songs = &crate::store::mover::current(songs);
    let mut files: Vec<(SystemTime, u64, PathBuf)> = crate::store::song::folders(songs)
        .into_iter()
        .filter_map(|song| {
            let meta = fs::metadata(file_in(&song)).ok()?;
            Some((meta.modified().ok()?, meta.len(), song))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort_by_key(|f| f.0);
    let mut evicted = Vec::new();
    for (_, len, song) in files {
        if total <= budget {
            break;
        }
        // Committed: their manifest first, then their file; kept before
        // manifests: the file.
        let gone = match commit::found(&song, STEMS) {
            Found::Parsed(_) => commit::remove(&song, STEMS).is_ok(),
            Found::NotFound => fs::remove_file(file_in(&song)).is_ok(),
            Found::Newer | Found::Damaged | Found::Failed(_) => false,
        };
        if gone {
            total -= len;
            if let Some(key) = song
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|hex| u128::from_str_radix(hex, 16).ok())
                .map(crate::store::song::SongKey)
            {
                evicted.push(key);
            }
        }
    }
    evicted
}

/// The engine's way to the kept stems: a song's found by its key as its
/// queue's entry or the index has it, never by reading the song. Stems
/// whose file is kept but does not open as one (its head, end or index
/// broken) are removed and told ([`crate::work::status::corrupt`]); one
/// that cannot be opened now (held by another, say) is left as it is.
pub struct Store {
    songs: Songs,
    outbox: crate::work::outbox::Outbox,
}

impl Store {
    /// The store over `songs`, for the engine, telling `outbox` of stems
    /// found broken.
    pub fn shared(songs: Songs, outbox: crate::work::outbox::Outbox) -> Arc<dyn StemStore> {
        Arc::new(Store { songs, outbox })
    }
}

impl StemStore for Store {
    fn open(&self, path: &Path) -> Option<StemFile> {
        let folder = self.songs.folder_of(self.songs.lookup(path)?);
        let file = crate::store::mover::locate(&file_in(&folder));
        match StemFile::open(&file) {
            Ok(opened) => {
                let _ = commit::mark_new(&file);
                Some(opened)
            }
            Err(e) => {
                let broken = matches!(
                    e.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                );
                if broken && current(&folder) {
                    crate::work::status::corrupt(&folder, path, Broken::Piece(STEMS), &self.outbox);
                }
                None
            }
        }
    }
}
#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: stem files and tracks in a temporary folder, their times set"
)]
mod tests {
    use super::*;

    #[test]
    fn the_least_recently_used_go_first() {
        let dir = jodel_testkit::TempDir::new("stems-prune");
        let now = SystemTime::now();
        let mut songs = Vec::new();
        for i in 0..3u64 {
            let path = file_in(&crate::store::song::SongKey(u128::from(i)).folder(&dir));
            durable::write_atomic(&path, &[0u8; 1000]).unwrap();
            let f = fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.set_modified(now - std::time::Duration::from_secs(100 * (3 - i)))
                .unwrap();
            songs.push(path);
        }
        let other = crate::store::song::SongKey(0)
            .folder(&dir)
            .join("beats.txt");
        durable::write_atomic(&other, &[0u8; 5000]).unwrap();
        prune(&dir, 2000);
        assert!(!songs[0].exists(), "the oldest went");
        assert!(songs[1].exists() && songs[2].exists() && other.exists());
    }

    /// A stems file there but not whole (cut off, or garbage) is not taken
    /// as kept, and only read: the next separation replaces it.
    #[test]
    fn stems_not_whole_are_not_kept_and_are_replaced() {
        let dir = jodel_testkit::TempDir::new("stems-garbage");
        let track = dir.join("song.flac");
        fs::write(&track, b"a track").unwrap();
        let song = Songs::open(dir.join("songs")).folder(&track).unwrap();
        let file = file_in(&song);
        assert!(!is_kept(&song));
        let garbage: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 256) as u8).collect();
        durable::write_atomic(&file, &garbage).unwrap();
        assert!(!is_kept(&song));
        assert!(file.exists(), "only read: left");
        // A whole one is kept; cut off, it is not (and left: the next
        // separation's commit replaces it).
        let separated = |level: f32| {
            let mut keeping =
                Keeping::create(&writing(&song), &track, 44_100, "a test").expect("made");
            let frames = vec![level; 10_000];
            let stem = [&frames[..], &frames[..]];
            keeping
                .push(jodel_playback::stems::PerStem([stem; 4]))
                .unwrap();
            keeping.finish().unwrap();
        };
        separated(0.25);
        assert!(is_kept(&song));
        let file = file_in(&song);
        assert_ne!(file, song.join(crate::store::song::STEMS));
        let whole = fs::read(&file).unwrap();
        fs::write(&file, &whole[..whole.len() / 2]).unwrap();
        assert!(!is_kept(&song));
        assert!(file.exists(), "only read: left");
        separated(0.5);
        assert!(is_kept(&song));
        assert!(!file.exists(), "replaced by the next separation's commit");
    }
    /// What wants a track's stems waits while its analysis separates them
    /// into their file, and for nothing else.
    #[test]
    fn stems_being_separated_are_waited_for() {
        use std::time::Duration;
        // A guard: what must return does within it, however busy the
        // machine.
        const GUARD: Duration = Duration::from_secs(10);
        let (song, other) = (Path::new("waited.flac"), Path::new("other.flac"));
        let waiter = |path: &'static Path| {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                wait_kept(path);
                let _ = tx.send(());
            });
            rx
        };
        let separating = Separating::new(song);
        // Another track's: not waited for, the song still separated.
        assert!(waiter(other).recv_timeout(GUARD).is_ok(), "not waited");
        // The song's: waited for while it is separated (a while, here),
        // and no longer once it is done.
        let waited = waiter(song);
        assert!(waited.recv_timeout(Duration::from_millis(100)).is_err());
        drop(separating);
        assert!(waited.recv_timeout(GUARD).is_ok(), "done");
    }

    /// A write that fails (its writer dropped, not finished) wakes what
    /// waits for the file, which finds none (and separates the voice
    /// itself).
    #[test]
    fn a_write_that_fails_wakes_what_waits_with_nothing_kept() {
        use std::time::Duration;
        const GUARD: Duration = Duration::from_secs(10);
        let dir = jodel_testkit::TempDir::new("stems-dropped");
        let track = dir.join("dropped.flac");
        fs::write(&track, b"a track").unwrap();
        let song = Songs::open(dir.join("songs")).folder(&track).unwrap();
        let to = file_in(&song);
        let keeping = Keeping::create(&to, &track, 44_100, "a test").expect("made");
        let (tx, rx) = std::sync::mpsc::channel();
        let (waiting_dir, waiting_track) = (song.clone(), track.clone());
        std::thread::spawn(move || {
            let _ = tx.send(open_waiting(&waiting_dir, &waiting_track).is_some());
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(100)).is_err(),
            "waits"
        );
        drop(keeping);
        assert_eq!(rx.recv_timeout(GUARD), Ok(false), "woken, nothing kept");
    }

    /// Opening kept stems updates their modified time (for LRU pruning)
    /// without requesting write-data access while the `StemFile` handle is open.
    #[test]
    fn opening_stems_updates_mtime_while_file_is_open() {
        let dir = jodel_testkit::TempDir::new("stems-touch");
        let track = dir.join("song.flac");
        fs::write(&track, b"a track").unwrap();
        let song = Songs::open(dir.join("songs")).folder(&track).unwrap();
        let mut keeping = Keeping::create(&writing(&song), &track, 44_100, "a test").expect("made");
        let frames = vec![0.25f32; 4096];
        let stem = [&frames[..], &frames[..]];
        keeping
            .push(jodel_playback::stems::PerStem([stem; 4]))
            .unwrap();
        keeping.finish().unwrap();

        let file = file_in(&song);
        let past = SystemTime::now() - std::time::Duration::from_secs(3600);
        fs::OpenOptions::new()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(past)
            .unwrap();
        let before = fs::metadata(&file).unwrap().modified().unwrap();

        let opened = open(&song).expect("stems opened");
        let after = fs::metadata(&file).unwrap().modified().unwrap();
        assert!(
            after > before,
            "stems::open should refresh mtime: before={before:?}, after={after:?}"
        );
        drop(opened);
    }

    /// The engine's store removes stems kept that do not open as stems
    /// (broken), and tells of it; stems that cannot be opened now (here a
    /// folder where their file goes) are left as they are, nothing told.
    #[test]
    fn only_broken_stems_are_removed_by_the_engine_s_store() {
        let dir = jodel_testkit::TempDir::new("stems-store-broken");
        let track = dir.join("song.flac");
        fs::write(&track, b"a track").unwrap();
        let songs = Songs::open(dir.join("songs"));
        let song = songs.folder(&track).unwrap();
        let separated = || {
            let mut keeping =
                Keeping::create(&writing(&song), &track, 44_100, "a test").expect("made");
            let frames = vec![0.25f32; 4096];
            let stem = [&frames[..], &frames[..]];
            keeping
                .push(jodel_playback::stems::PerStem([stem; 4]))
                .unwrap();
            keeping.finish().unwrap();
        };
        let (tx, told) = std::sync::mpsc::channel();
        let store = Store::shared(songs, crate::work::outbox::Outbox::new(tx, Arc::new(|| {})));
        separated();
        assert!(store.open(&track).is_some());
        let file = file_in(&song);
        let whole = fs::read(&file).unwrap();
        fs::remove_file(&file).unwrap();
        fs::create_dir(&file).unwrap();
        assert!(store.open(&track).is_none());
        assert!(commit::found(&song, STEMS).is_parsed(), "nothing removed");
        assert!(told.try_recv().is_err(), "nothing told");
        fs::remove_dir(&file).unwrap();
        let mut garbage = whole.clone();
        garbage[..8].copy_from_slice(b"garbage!");
        fs::write(&file, &garbage).unwrap();
        assert!(store.open(&track).is_none());
        assert!(!commit::found(&song, STEMS).is_parsed(), "removed");
        assert!(!file.exists(), "its file too");
        match told.try_recv() {
            Ok(crate::core::Action::PieceCorrupt(path, Some(STEMS))) => assert_eq!(path, track),
            other => panic!("told {other:?}"),
        }
    }
}
