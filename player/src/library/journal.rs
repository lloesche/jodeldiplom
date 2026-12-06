//! A change of a library's files, whole or not at all ([`run`]): written
//! down first in a journal in the user's folder ([`FILE`], whole or not at
//! all itself: [`durable`]), each file's new bytes (none: it goes) and its
//! old ones, then made file by file, every write before every removal (so
//! each moment between holds all that was there or is to be), the folder
//! made durable, the journal removed durably. Every change of the user's
//! folder by [`super::Library`] goes through here. Each is of one file
//! today; the journal is held for the planned sync of copied layers with
//! the instruments they came from, which writes several instruments in one
//! change (dropped, the journal goes with it).
//!
//! - A failure on the way puts back what was made (the old bytes) and the
//!   journal goes. A put-back that fails too leaves a journal of the
//!   put-back (each step's bytes swapped), so what is finished later is
//!   what the user was told: not kept.
//! - A crash leaves the journal: the next start makes the change whole
//!   from it ([`finish`], through [`super::recover`], before anything reads
//!   the libraries). A change never starts over a journal not finished: it
//!   is finished first, or the change refused.
//! - A journal that does not read (a later player's, or damaged: never
//!   torn, it is written whole) is set aside as [`SET_ASIDE`], the files
//!   left as they are, and said.
//!
//! The journal is the line `jodeldiplom-journal 1`, the number of files,
//! then a line a file: its name, the new bytes' length and the old ones'
//! (`-`: none), split by tabs; then each file's new bytes and old bytes, in
//! that order. Its name has an extension no item's file has, so the library
//! never lists it.

use std::io;
use std::path::Path;

use crate::store::mover;

/// The journal's file in a library's user's folder.
pub const FILE: &str = "change.journal";

/// Where a journal that does not read is set aside.
pub const SET_ASIDE: &str = "change.journal.unread";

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

impl Step {
    /// The file `file` in `dir` made `new` (none: gone), its bytes now
    /// read for the put-back; none if it is so already. A file there that
    /// cannot be read is an error, never taken for none: its removal would
    /// be passed over, and a put-back would remove it.
    pub fn of(dir: &Path, file: String, new: Option<Vec<u8>>) -> io::Result<Option<Step>> {
        let old = match mover::read(&dir.join(&file)) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        Ok((new != old).then_some(Step { file, new, old }))
    }

    /// The step undone: its bytes swapped.
    fn undone(&self) -> Step {
        Step {
            file: self.file.clone(),
            new: self.old.clone(),
            old: self.new.clone(),
        }
    }
}

/// What [`finish`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finished {
    /// No journal.
    Nothing,
    /// A change made whole.
    Done,
    /// A journal that does not read, set aside.
    SetAside,
}

/// Whether `file` may be a file of a library's folder: a name an item may
/// have, an extension of letters and digits; nothing that leads elsewhere.
fn sound(file: &str) -> bool {
    file.rsplit_once('.').is_some_and(|(stem, ext)| {
        super::check_name(stem).is_ok()
            && !ext.is_empty()
            && ext.chars().all(|c| c.is_ascii_alphanumeric())
    })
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

/// The steps in a journal's `bytes`, if they read whole, every file's name
/// one of a library's folder ([`sound`]).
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
        let file = parts.next().filter(|f| sound(f))?.to_owned();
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

/// The file `file` in `dir` made `bytes` (none: gone), durably, wherever
/// the data folder is now.
fn put(dir: &Path, file: &str, bytes: Option<&[u8]>) -> io::Result<()> {
    let path = dir.join(file);
    match bytes {
        Some(b) => durable::write_atomic(&mover::current(&path), b),
        None => mover::remove_durable(&path),
    }
}

/// `steps` in the order they are made: every write before every removal.
fn ordered(mut steps: Vec<Step>) -> Vec<Step> {
    steps.sort_by_key(|s| s.new.is_none());
    steps
}

/// How a step's file is made: [`put`] (the tests fail some).
type Put<'a> = &'a mut dyn FnMut(&Path, &str, Option<&[u8]>) -> io::Result<()>;

/// The steps made by `put`, the folder made durable, the journal `journal`
/// gone durably.
fn make(dir: &Path, journal: &Path, steps: &[Step], put: Put<'_>) -> io::Result<()> {
    for s in steps {
        put(dir, &s.file, s.new.as_deref())?;
    }
    durable::sync_dir(&mover::current(dir))?;
    mover::remove_durable(journal)
}

/// Every file of a change written: the folder made durable and the journal
/// `journal` removed durably. A failure here is noted, not said: the change
/// is made, so telling the user it was not kept would be wrong, and a
/// journal left behind only makes the same change again at the next start
/// (every step's new bytes are what the files hold already).
fn settle(dir: &Path, journal: &Path) {
    let done =
        durable::sync_dir(&mover::current(dir)).and_then(|()| mover::remove_durable(journal));
    if let Err(e) = done {
        crate::trace::note(format_args!(
            "library: a change in {} was made, its journal not cleared: {e}",
            dir.display()
        ));
    }
}

/// `steps` made in the folder `dir`, all of them or none: a journal not
/// finished there finished first ([`finish`]: one that cannot be refuses
/// the change), the journal written, the files made (every write first),
/// the journal gone. A failure puts back the files made before it as they
/// were and is said; a put-back that fails too leaves the journal of the
/// put-back for [`finish`].
pub(super) fn run(dir: &Path, steps: Vec<Step>) -> io::Result<()> {
    run_by(dir, steps, &mut put)
}

/// [`run`], each file made by `put`.
fn run_by(dir: &Path, steps: Vec<Step>, put: Put<'_>) -> io::Result<()> {
    if finish(dir)? == Finished::SetAside {
        crate::trace::note(format_args!(
            "library: a journal in {} did not read: set aside as {SET_ASIDE}",
            dir.display()
        ));
    }
    let steps = ordered(steps);
    if steps.is_empty() {
        return Ok(());
    }
    let journal = mover::current(&dir.join(FILE));
    durable::write_atomic(&journal, &encode(&steps))?;
    let mut made = 0;
    let done = steps.iter().try_for_each(|s| {
        put(dir, &s.file, s.new.as_deref())?;
        made += 1;
        Ok(())
    });
    let failed = match done {
        Ok(()) => {
            settle(dir, &journal);
            return Ok(());
        }
        Err(failed) => failed,
    };
    // The one that failed is as it was: each file is written whole or not
    // at all.
    let undone = ordered(steps[..made].iter().rev().map(Step::undone).collect());
    if make(dir, &journal, &undone, put).is_err() {
        // What is finished later is the put-back the user is told of.
        let all = ordered(steps.iter().map(Step::undone).collect());
        if let Err(e) = durable::write_atomic(&journal, &encode(&all)) {
            crate::trace::note(format_args!(
                "library: the put-back's journal in {} was not written: {e}",
                dir.display()
            ));
        }
    }
    Err(failed)
}

/// A change the journal in the folder `dir` holds (a crash cut it short)
/// made whole, the journal gone; one that does not read set aside as
/// [`SET_ASIDE`], the files left as they are. What it found.
pub(super) fn finish(dir: &Path) -> io::Result<Finished> {
    let journal = dir.join(FILE);
    let bytes = match mover::read(&journal) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Finished::Nothing),
        Err(e) => return Err(e),
    };
    let Some(steps) = decode(&bytes) else {
        let at = mover::locate(&journal);
        durable::rename_durable(&at, &at.with_file_name(SET_ASIDE))?;
        return Ok(Finished::SetAside);
    };
    make(dir, &mover::current(&journal), &steps, &mut put)?;
    Ok(Finished::Done)
}

#[cfg(test)]
mod tests;
