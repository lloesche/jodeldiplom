//! The tracks' stems kept on disk ([`jodel_playback::stem_file`]), so a
//! track is separated once: when it is got ready (its analysis writes
//! them), not each time it plays on stems.
//!
//! They are kept in each song's folder ([`crate::store::song::STEMS`]).
//! All of them are kept under [`BUDGET`]: after a file is written, the
//! least recently used go first (a file read for playing counts as used).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::SystemTime;

use jodel_playback::stem_file::{StemFile, StemStore};

use crate::store::song::Songs;

/// How much the stems may take on disk, at most (a four-minute song takes
/// about 60 to 120 MB).
pub const BUDGET: u64 = 30 * 1024 * 1024 * 1024;

/// The stems file in the song's folder `song` (whether or not it is
/// there).
pub fn file_in(song: &Path) -> PathBuf {
    song.join(crate::store::song::STEMS)
}
/// Whether the stems are kept in the song's folder `song` (whole: opened,
/// its head, end and index read). A file under their name that is not a
/// whole stems file (damaged: they are written under another name until
/// they are) is removed, so that they are made again; one that cannot be
/// opened now (held by another, say) is left, and not taken as kept.
pub fn is_kept(song: &Path) -> bool {
    let file = file_in(song);
    let at = crate::store::mover::locate(&file);
    if !at.is_file() {
        return false;
    }
    match StemFile::open(&at) {
        Ok(_) => true,
        Err(e) => {
            use std::io::ErrorKind::{InvalidData, UnexpectedEof};
            if matches!(e.kind(), InvalidData | UnexpectedEof) {
                crate::trace::note(format_args!(
                    "stems: {} is not whole ({e}): removed, made again",
                    at.display()
                ));
                let _ = crate::store::mover::remove(&file);
            }
            false
        }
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
    _separating: Separating,
}

impl Keeping {
    /// The stems of `path` (at `rate`, separated by `separator`) to be
    /// written into the file `to`; `None` when it cannot be made (they are
    /// separated live then).
    pub fn create(to: &Path, path: &Path, rate: u32, separator: &str) -> Option<Keeping> {
        let writer = jodel_playback::StemWriter::create(to, rate, separator).ok()?;
        Some(Keeping {
            writer,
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

    /// The file made whole: kept, and those waiting for it told.
    pub fn finish(self) -> std::io::Result<()> {
        self.writer.finish()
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
#[expect(
    clippy::disallowed_methods,
    reason = "marks the kept stems as used: their modified time only, no bytes written"
)]
pub fn open(song: &Path) -> Option<StemFile> {
    // Where it is now: while the data folder moves, not yet moved is where
    // it was.
    let file = crate::store::mover::locate(&file_in(song));
    let opened = StemFile::open(&file).ok()?;
    if let Ok(f) = fs::OpenOptions::new().write(true).open(&file) {
        let _ = f.set_modified(SystemTime::now());
    }
    Some(opened)
}

/// Deletes the least recently used stems files in the songs' folders in
/// `songs` until they take `budget` bytes at most.
pub fn prune(songs: &Path, budget: u64) {
    let songs = &crate::store::mover::current(songs);
    let mut files: Vec<(SystemTime, u64, PathBuf)> = crate::store::song::folders(songs)
        .into_iter()
        .map(|song| file_in(&song))
        .filter_map(|file| {
            let meta = fs::metadata(&file).ok()?;
            Some((meta.modified().ok()?, meta.len(), file))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort_by_key(|f| f.0);
    for (_, len, path) in files {
        if total <= budget {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total -= len;
        }
    }
}

/// The engine's way to the kept stems: a song's found by its key as its
/// queue's entry or the index has it, never by reading the song.
pub struct Store {
    songs: Songs,
}

impl Store {
    /// The store over `songs`, for the engine.
    pub fn shared(songs: Songs) -> Arc<dyn StemStore> {
        Arc::new(Store { songs })
    }
}

impl StemStore for Store {
    fn open(&self, path: &Path) -> Option<StemFile> {
        open(&self.songs.folder_of(self.songs.lookup(path)?))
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
    /// as kept: it is removed, so that the stems are made again.
    #[test]
    fn stems_not_whole_are_not_kept_and_go() {
        let dir = jodel_testkit::TempDir::new("stems-garbage");
        let track = dir.join("song.flac");
        fs::write(&track, b"a track").unwrap();
        let song = Songs::open(dir.join("songs")).folder(&track).unwrap();
        let file = file_in(&song);
        assert!(!is_kept(&song));
        let garbage: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 256) as u8).collect();
        durable::write_atomic(&file, &garbage).unwrap();
        assert!(!is_kept(&song));
        assert!(!file.exists(), "garbage removed");
        // A whole one is kept; cut off, it is not, and goes.
        let mut keeping = Keeping::create(&file, &track, 44_100, "a test").expect("made");
        let frames = vec![0.25f32; 10_000];
        let stem = [&frames[..], &frames[..]];
        keeping
            .push(jodel_playback::stems::PerStem([stem; 4]))
            .unwrap();
        keeping.finish().unwrap();
        assert!(is_kept(&song));
        let whole = fs::read(&file).unwrap();
        fs::write(&file, &whole[..whole.len() / 2]).unwrap();
        assert!(!is_kept(&song));
        assert!(!file.exists(), "cut off removed");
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
}
