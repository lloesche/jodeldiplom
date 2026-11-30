//! A file's bytes read once already (by the player, to hash it), held so
//! that opening the file on the same thread reads them rather than the
//! disk again ([`hold`]). One file is held a thread at a time: holding
//! another lets the first go. Every open of the file in this crate goes
//! through [`Input::open`].

use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use symphonia::core::io::MediaSource;

thread_local! {
    /// The file this thread holds, and its bytes.
    static HELD: RefCell<Option<(PathBuf, Arc<[u8]>)>> = const { RefCell::new(None) };
}

/// From now on, until [`let_go`] or another file is held, opening `path`
/// on this thread reads `bytes` (the file's whole bytes) and not the disk.
pub fn hold(path: &Path, bytes: Arc<[u8]>) {
    HELD.with_borrow_mut(|held| *held = Some((path.to_owned(), bytes)));
}

/// `path`'s bytes are no longer held on this thread (no matter if they
/// were not).
pub fn let_go(path: &Path) {
    HELD.with_borrow_mut(|held| {
        if held.as_ref().is_some_and(|(p, _)| p == path) {
            *held = None;
        }
    });
}

/// The bytes this thread holds for `path`, if it does.
fn held(path: &Path) -> Option<Arc<[u8]>> {
    HELD.with_borrow(|held| {
        (held.as_ref())
            .filter(|(p, _)| p == path)
            .map(|(_, b)| Arc::clone(b))
    })
}

/// A file opened to be read: its bytes held, or the file on disk.
pub(crate) enum Input {
    File(File),
    Held(Cursor<Arc<[u8]>>),
}

impl Input {
    /// `path` opened: the bytes held for it, else the file.
    pub(crate) fn open(path: &Path) -> io::Result<Input> {
        match held(path) {
            Some(bytes) => Ok(Input::Held(Cursor::new(bytes))),
            None => File::open(path).map(Input::File),
        }
    }

    /// Its length in bytes.
    pub(crate) fn len(&self) -> io::Result<u64> {
        match self {
            Input::File(f) => Ok(f.metadata()?.len()),
            Input::Held(c) => Ok(c.get_ref().len() as u64),
        }
    }
}

impl Read for Input {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Input::File(f) => f.read(buf),
            Input::Held(c) => c.read(buf),
        }
    }
}

impl Seek for Input {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        match self {
            Input::File(f) => f.seek(to),
            Input::Held(c) => c.seek(to),
        }
    }
}

impl MediaSource for Input {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        self.len().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_file_is_read_from_its_bytes_until_let_go() {
        let path = Path::new("not on any disk.flac");
        assert!(Input::open(path).is_err());
        hold(path, Arc::from(&b"held bytes"[..]));
        let mut input = Input::open(path).unwrap();
        assert_eq!(input.len().unwrap(), 10);
        let mut text = String::new();
        input.read_to_string(&mut text).unwrap();
        assert_eq!(text, "held bytes");
        // Another file let go: still held.
        let_go(Path::new("another.flac"));
        assert!(Input::open(path).is_ok());
        // Another thread holds nothing.
        std::thread::spawn(|| assert!(Input::open(Path::new("not on any disk.flac")).is_err()))
            .join()
            .unwrap();
        let_go(path);
        assert!(Input::open(path).is_err());
    }
}
