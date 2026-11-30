//! Where a file's bytes are read from ([`Input`]): the disk, or the whole
//! file read into memory already by the one who opens it (the player reads
//! a song once, to hash it, and decodes it from those same bytes:
//! [`crate::Source::open_input`]). Every read of a file in this crate goes
//! through it, re-opens too.

use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use symphonia::core::io::MediaSource;

/// Where a file is read from: the disk (the default), or its whole bytes
/// in memory. A clone shares the bytes.
#[derive(Clone, Debug, Default)]
pub struct Input(Option<Arc<Vec<u8>>>);

impl Input {
    /// The file's whole `bytes`, read already.
    pub fn memory(bytes: Vec<u8>) -> Input {
        Input(Some(Arc::new(bytes)))
    }

    /// Whether its bytes are in memory.
    pub fn in_memory(&self) -> bool {
        self.0.is_some()
    }

    /// The file `path` opened to be read from the start.
    pub(crate) fn open(&self, path: &Path) -> io::Result<Reader> {
        match &self.0 {
            Some(bytes) => Ok(Reader::Memory(Cursor::new(Shared(Arc::clone(bytes))))),
            None => File::open(path).map(Reader::File),
        }
    }
}

/// Bytes shared, as a cursor reads them.
pub(crate) struct Shared(Arc<Vec<u8>>);

impl AsRef<[u8]> for Shared {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// A file opened from an [`Input`].
pub(crate) enum Reader {
    File(File),
    Memory(Cursor<Shared>),
}

impl Reader {
    /// Its length in bytes.
    pub(crate) fn len(&self) -> io::Result<u64> {
        match self {
            Reader::File(f) => Ok(f.metadata()?.len()),
            Reader::Memory(c) => Ok(c.get_ref().0.len() as u64),
        }
    }
}

impl Read for Reader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Reader::File(f) => f.read(buf),
            Reader::Memory(c) => c.read(buf),
        }
    }
}

impl Seek for Reader {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        match self {
            Reader::File(f) => f.seek(to),
            Reader::Memory(c) => c.seek(to),
        }
    }
}

impl MediaSource for Reader {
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
    fn bytes_in_memory_are_read_in_place_of_the_disk() {
        let path = Path::new("not on any disk.flac");
        assert!(Input::default().open(path).is_err());
        let input = Input::memory(b"held bytes".to_vec());
        // Each open (and each clone's) reads from the start.
        for input in [input.clone(), input] {
            let mut reader = input.open(path).unwrap();
            assert_eq!(reader.len().unwrap(), 10);
            let mut text = String::new();
            reader.read_to_string(&mut text).unwrap();
            assert_eq!(text, "held bytes");
        }
    }
}
