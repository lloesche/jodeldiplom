//! A change of several of a library's files at once, whole or not at all
//! ([`run`]): written down first in a journal in the user's folder
//! ([`FILE`], whole or not at all itself: [`durable`]), each file's new
//! bytes (none: it goes) and its old ones, then made file by file, the
//! journal gone once all of it is. A failure on the way puts back what was
//! made (the old bytes) and the journal goes; a crash, or a failure that
//! cannot be put back, leaves the journal, and the library opened next
//! makes the change whole from it ([`finish`]). A layered instrument saved
//! with the patches it names is one ([`super::Library::save_all`]): its
//! layers never name a patch that is not there, and an instrument made
//! layered never has its patch's file beside its layers' file.
//!
//! The journal is the line `jodeldiplom-journal 1`, then a line a file:
//! its name, the new bytes' length and the old ones' (`-`: none), split by
//! tabs; then each file's new bytes and old bytes, in that order. Its name
//! has an extension no item's file has, so the library never lists it.

use std::io;
use std::path::Path;

use crate::store::mover;

/// The journal's file in a library's user's folder.
pub const FILE: &str = "change.journal";

/// Its first line.
const HEADER: &str = "jodeldiplom-journal 1";

/// One file of a change: its name in the folder, its bytes after the
/// change and before it (none: there is no such file).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    /// The file's name.
    pub file: String,
    /// Its bytes after the change.
    pub new: Option<Vec<u8>>,
    /// Its bytes before it.
    pub old: Option<Vec<u8>>,
}

/// The journal of `steps`.
fn encode(steps: &[Step]) -> Vec<u8> {
    let len = |b: &Option<Vec<u8>>| b.as_ref().map_or("-".to_owned(), |b| b.len().to_string());
    let mut out = format!("{HEADER}\n{}\n", steps.len()).into_bytes();
    for s in steps {
        out.extend(format!("{}\t{}\t{}\n", s.file, len(&s.new), len(&s.old)).bytes());
    }
    for s in steps {
        out.extend(s.new.iter().flatten());
        out.extend(s.old.iter().flatten());
    }
    out
}

/// The steps in a journal's `bytes`, if they read whole.
fn decode(bytes: &[u8]) -> Option<Vec<Step>> {
    let mut rest = bytes;
    let mut line = || {
        let at = rest.iter().position(|b| *b == b'\n')?;
        let l = std::str::from_utf8(&rest[..at]).ok()?.to_owned();
        rest = &rest[at + 1..];
        Some(l)
    };
    if line()? != HEADER {
        return None;
    }
    let n: usize = line()?.parse().ok()?;
    let mut heads = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let l = line()?;
        let mut parts = l.split('\t');
        let file = parts.next()?.to_owned();
        let len = |p: Option<&str>| -> Option<Option<usize>> {
            match p? {
                "-" => Some(None),
                n => n.parse().ok().map(Some),
            }
        };
        let (new, old) = (len(parts.next())?, len(parts.next())?);
        heads.push((file, new, old));
    }
    let mut take = |n: Option<usize>| -> Option<Option<Vec<u8>>> {
        let Some(n) = n else {
            return Some(None);
        };
        let taken = rest.get(..n)?.to_vec();
        rest = &rest[n..];
        Some(Some(taken))
    };
    let mut steps = Vec::with_capacity(heads.len());
    for (file, new, old) in heads {
        let new = take(new)?;
        let old = take(old)?;
        steps.push(Step { file, new, old });
    }
    rest.is_empty().then_some(steps)
}

/// The file `file` in `dir` made `bytes` (none: gone), wherever the data
/// folder is now.
fn put(dir: &Path, file: &str, bytes: Option<&[u8]>) -> io::Result<()> {
    let path = dir.join(file);
    match bytes {
        Some(b) => durable::write_atomic(&mover::current(&path), b),
        None => mover::remove(&path),
    }
}

/// `steps` made in the folder `dir`, all of them or none: the journal
/// written first, the files made, the journal gone. A failure puts back
/// the files made before it as they were and is said; one
/// that cannot be put back leaves the journal for [`finish`].
pub(super) fn run(dir: &Path, steps: &[Step]) -> io::Result<()> {
    let journal = mover::current(&dir.join(FILE));
    durable::write_atomic(&journal, &encode(steps))?;
    let mut made = 0;
    let done = steps.iter().try_for_each(|s| {
        put(dir, &s.file, s.new.as_deref())?;
        made += 1;
        Ok(())
    });
    let Err(failed) = done else {
        return mover::remove(&journal);
    };
    // The one that failed is as it was: each file is written whole or not
    // at all.
    let back = (steps[..made].iter().rev()).try_for_each(|s| put(dir, &s.file, s.old.as_deref()));
    if back.is_ok() {
        mover::remove(&journal)?;
    }
    Err(failed)
}

/// A change the journal in the folder `dir` holds (a crash cut it short)
/// made whole, the journal gone; whether there was one. A journal that
/// does not read (never whole: it is written whole or not at all) goes.
pub(super) fn finish(dir: &Path) -> io::Result<bool> {
    let journal = dir.join(FILE);
    let Ok(bytes) = mover::read(&journal) else {
        return Ok(false);
    };
    match decode(&bytes) {
        Some(steps) => {
            for s in &steps {
                put(dir, &s.file, s.new.as_deref())?;
            }
        }
        None => crate::trace::note(format_args!(
            "library: a journal in {} does not read: dropped",
            dir.display()
        )),
    }
    mover::remove(&journal)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(file: &str, new: Option<&str>, old: Option<&str>) -> Step {
        Step {
            file: file.to_owned(),
            new: new.map(|s| s.as_bytes().to_vec()),
            old: old.map(|s| s.as_bytes().to_vec()),
        }
    }

    /// A journal reads back as written, every step's bytes (a line break,
    /// a tab, none) as they were; one cut short reads as none.
    #[test]
    fn a_journal_reads_back_whole_or_not_at_all() {
        let steps = vec![
            step("Horns 1.txt", Some("engine saw\nlevel = 1\n"), None),
            step("Horns.txt", None, Some("engine pd\n\tx\n")),
            step("Horns.layers", Some("Horns 1\n"), Some("")),
        ];
        let bytes = encode(&steps);
        assert_eq!(decode(&bytes), Some(steps));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        let mut longer = bytes.clone();
        longer.push(b'x');
        assert_eq!(decode(&longer), None);
    }

    /// A change cut short by a crash (its journal left) is made whole by
    /// the next look, the journal gone; with none there, nothing is done.
    #[test]
    fn a_change_cut_short_is_finished() {
        let dir = jodel_testkit::TempDir::new("journal-finish");
        let dir = dir.join("instruments");
        durable::create_dir_all(&dir).unwrap();
        durable::write_atomic(&dir.join("Foo.txt"), b"engine saw\n").unwrap();
        let steps = vec![
            step("Foo 1.txt", Some("engine saw\n"), None),
            step("Foo.layers", Some("Foo 1\n"), None),
            step("Foo.txt", None, Some("engine saw\n")),
        ];
        durable::write_atomic(&dir.join(FILE), &encode(&steps)).unwrap();
        // The first file made before the crash.
        durable::write_atomic(&dir.join("Foo 1.txt"), b"engine saw\n").unwrap();
        assert!(finish(&dir).unwrap());
        assert!(!dir.join(FILE).exists());
        assert!(!dir.join("Foo.txt").exists());
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        assert_eq!(read("Foo.layers"), "Foo 1\n");
        assert_eq!(read("Foo 1.txt"), "engine saw\n");
        assert!(!finish(&dir).unwrap());
    }

    /// A change that fails on the way puts back what it made, the journal
    /// gone with it.
    #[test]
    fn a_change_that_fails_puts_back_what_it_made() {
        let dir = jodel_testkit::TempDir::new("journal-fail");
        let dir = dir.join("instruments");
        durable::create_dir_all(&dir).unwrap();
        durable::write_atomic(&dir.join("Foo.txt"), b"engine saw\n").unwrap();
        // A folder where the second file is to be written: it fails.
        durable::create_dir_all(&dir.join("Bad.txt")).unwrap();
        durable::write_atomic(&dir.join("Bad.txt").join("x"), b"x").unwrap();
        let steps = vec![
            step("Foo.txt", Some("engine pd\n"), Some("engine saw\n")),
            step("Bad.txt", Some("engine pd\n"), None),
        ];
        assert!(run(&dir, &steps).is_err());
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        assert_eq!(read("Foo.txt"), "engine saw\n");
        assert!(!dir.join(FILE).exists());
    }
}
