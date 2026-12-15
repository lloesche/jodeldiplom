//! What the workspace's tests share, a dev-dependency only: one real-time
//! test of a binary at a time ([`real_time`], [`heavy`]), the repository's
//! PCM fixtures ([`fixture`]), a temporary folder removed when it goes
//! ([`TempDir`]), an allocator that counts its calls ([`Counting`]), what a
//! test needs of this machine (a GPU, the player's models and songs) and
//! whether its lack fails or skips ([`needs`]), and with the `gpu` feature
//! the shader checks' compute runner (`gpu`).

#[cfg(feature = "gpu")]
pub mod gpu;
pub mod needs;

use std::alloc::{GlobalAlloc, Layout, System};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread::ThreadId;

/// Held by a test that plays on a device in real time (a simulated clock
/// that plays a period every period of wall-clock time) for as long as it
/// runs: one such test of a binary at a time, and none beside one that
/// holds [`heavy`]. Side by side on a small, loaded machine (a debug
/// build, every test of a binary at once), their threads would starve each
/// other of the periods they must keep.
pub fn real_time() -> RwLockWriteGuard<'static, ()> {
    REAL_TIME.write().unwrap_or_else(|e| e.into_inner())
}

/// Held by a test that keeps the processor busy (separating stems, say) in
/// a binary with [`real_time`] tests: any number of them at once, but none
/// while one of those runs.
pub fn heavy() -> RwLockReadGuard<'static, ()> {
    REAL_TIME.read().unwrap_or_else(|e| e.into_inner())
}

static REAL_TIME: RwLock<()> = RwLock::new(());

/// One test's turn at the GPU within this process: re-entrant on the thread
/// that holds it, mutually exclusive across threads, and dropped on the
/// thread that took it. Keeps concurrent tests in the same binary from
/// opening or tearing down GPU devices at the same time (which can lock up
/// or OOM a graphics driver).
pub struct GpuTurn {
    _here: PhantomData<*const ()>,
}

static GPU_HELD: Mutex<Option<(ThreadId, usize)>> = Mutex::new(None);
static GPU_FREE: Condvar = Condvar::new();

/// Waits for the GPU to be this thread's, or takes another nested turn when
/// this thread already holds it.
pub fn gpu_turn() -> GpuTurn {
    let me = std::thread::current().id();
    let mut held = GPU_HELD.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match held.as_mut() {
            None => *held = Some((me, 1)),
            Some((thread, n)) if *thread == me => *n += 1,
            Some(_) => {
                held = GPU_FREE.wait(held).unwrap_or_else(|e| e.into_inner());
                continue;
            }
        }
        return GpuTurn { _here: PhantomData };
    }
}

impl Drop for GpuTurn {
    fn drop(&mut self) {
        let mut held = GPU_HELD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, n)) = held.as_mut() {
            *n -= 1;
            if *n == 0 {
                *held = None;
                GPU_FREE.notify_one();
            }
        }
    }
}

/// A file of the repository's PCM fixtures (`tests/fixtures/pcm`).
pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/pcm")
        .join(name)
}

/// A new empty folder under the system's temporary folder, removed (with
/// what is in it) when dropped: left behind, the tests' audio files filled
/// a small temporary file system run after run.
#[derive(Debug)]
pub struct TempDir(PathBuf);

impl TempDir {
    /// A folder named after `tag`, this process and a count: tests running
    /// at once never share one. The first in a process clears what earlier
    /// runs left behind ([`sweep`]).
    pub fn new(tag: &str) -> TempDir {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        static SWEPT: std::sync::Once = std::sync::Once::new();
        SWEPT.call_once(|| sweep(&std::env::temp_dir(), std::time::SystemTime::now()));
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("jodel-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        TempDir(dir)
    }

    /// Where it is.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

/// How long a test's folder may stand before a later run takes it for one
/// left behind: no test runs this long.
const LEFT: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// Removes from `temp` the tests' folders ([`TempDir`]) older than
/// [`LEFT`] at `now`: those of runs killed or crashed before their folders
/// could go (thousands of them filled the temporary folder, 2026-11-29).
fn sweep(temp: &Path, now: std::time::SystemTime) {
    let Ok(entries) = std::fs::read_dir(temp) else {
        return;
    };
    for entry in entries.flatten() {
        let ours = entry.file_name().to_string_lossy().starts_with("jodel-");
        let old = (entry.metadata().and_then(|m| m.modified()).ok())
            .and_then(|at| now.duration_since(at).ok())
            .is_some_and(|age| age > LEFT);
        if ours && old && entry.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    /// Removes the folder, trying again with a growing pause for about five
    /// seconds: on Windows a file a worker thread has only just let go of,
    /// or one a virus scanner or indexer holds, still refuses for a while.
    /// A folder that stays is named loudly on stderr and left: a passing
    /// test is never failed by the machine's housekeeping.
    fn drop(&mut self) {
        let start = std::time::Instant::now();
        let mut pause = std::time::Duration::from_millis(10);
        loop {
            match std::fs::remove_dir_all(&self.0) {
                Ok(()) => return,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
                Err(e) if start.elapsed() > std::time::Duration::from_secs(5) => {
                    eprintln!(
                        "WARNING: a temporary folder would not go and is left behind: {}: {e}",
                        self.0.display()
                    );
                    return;
                }
                Err(_) => {}
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(std::time::Duration::from_millis(500));
        }
    }
}

/// A new empty folder that lasts until the calling test's thread ends, for
/// a helper that builds something (a player) that cannot carry a
/// [`TempDir`] back to its test.
pub fn thread_dir(tag: &str) -> PathBuf {
    thread_local! {
        static KEPT: std::cell::RefCell<Vec<TempDir>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let dir = TempDir::new(tag);
    let path = dir.path().to_path_buf();
    KEPT.with(|k| k.borrow_mut().push(dir));
    path
}

/// A call an allocator takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// Memory asked for: `alloc`, `alloc_zeroed` or `realloc`.
    Alloc,
    /// Memory given back: `dealloc`.
    Free,
}

/// The system's allocator, telling its function of every call before it
/// passes the call on as it came. A test binary that counts what a thread
/// allocates makes it its own:
///
/// ```ignore
/// #[global_allocator]
/// static ALLOCATOR: jodel_testkit::Counting = jodel_testkit::Counting(count);
/// ```
///
/// The function runs inside the allocator: it must not allocate itself.
pub struct Counting(pub fn(Call));

// SAFETY: every call goes to the system allocator as it came, with the
// same layout and pointer; the function only counts on the way.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        (self.0)(Call::Alloc);
        // SAFETY: the caller's contract is passed on as it is.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        (self.0)(Call::Free);
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        (self.0)(Call::Alloc);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        (self.0)(Call::Alloc);
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_temporary_folder_goes_when_dropped() {
        let (a, b) = (TempDir::new("kit"), TempDir::new("kit"));
        assert_ne!(a.path(), b.path());
        std::fs::create_dir_all(a.join("inner")).unwrap();
        let kept = a.to_path_buf();
        drop(a);
        assert!(!kept.exists());
        assert!(b.is_dir());
    }

    /// A sweep takes the tests' folders older than [`LEFT`], never a
    /// younger one or anything not a test's.
    #[test]
    fn a_folder_left_behind_goes_with_a_later_run() {
        let temp = TempDir::new("kit-sweep");
        let (left, other) = (temp.join("jodel-left-1-0"), temp.join("someone-else"));
        std::fs::create_dir_all(left.join("inner")).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        sweep(&temp, std::time::SystemTime::now());
        assert!(left.is_dir(), "young: kept");
        sweep(&temp, std::time::SystemTime::now() + LEFT * 2);
        assert!(!left.exists(), "old: gone");
        assert!(other.is_dir(), "not a test's: kept");
    }

    #[test]
    fn the_fixtures_are_there() {
        assert!(fixture("ramp-44100-16bit.flac").is_file());
    }

    #[test]
    fn gpu_turn_is_reentrant_and_excludes_other_threads() {
        let outer = gpu_turn();
        let inner = gpu_turn();
        let (tx, rx) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            let _t = gpu_turn();
            tx.send(()).unwrap();
        });
        assert!(rx
            .recv_timeout(std::time::Duration::from_millis(25))
            .is_err());
        drop(inner);
        assert!(rx
            .recv_timeout(std::time::Duration::from_millis(25))
            .is_err());
        drop(outer);
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("released");
        other.join().unwrap();
    }
}
