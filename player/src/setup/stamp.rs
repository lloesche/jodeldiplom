//! Whether a file is the one expected: at its length, then stamped as it
//! is (a line in [`STAMP`] in the store), else hashed (a download) or read
//! through (a file made here, [`super::Work::sound`]) and stamped where it
//! passes. Every path here is read through [`crate::store::mover::locate`]
//! (while the data folder moves, a file not yet moved is where it was):
//! the callers pass paths as setup puts them, and never locate before
//! calling these. The stamps themselves are read wherever they are and
//! written where the data folder goes ([`crate::store::mover::read`],
//! [`crate::store::mover::current`]), one change at a time: a model the
//! move takes elsewhere has its stamp carried over with it ([`Carry`]).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::UNIX_EPOCH;

use super::status::{failure, Failure, Status};
use super::{Check, Work};
use crate::work::download::Sha256;
use crate::work::Teller;

/// The stamp's file in the store: a line a file checked, `mark length
/// written-at path` (the mark its SHA-256, or for a file made here its
/// format, [`Check::mark`]; written-at in ns since 1970).
pub(super) const STAMP: &str = "checked.txt";

/// What to do when the disk let a step down.
const DISK: &str = "Check that the disk can be read, then try again.";

/// What to do when the store could not be written to.
pub(super) const STORE: &str = "Check that the data folder can be written to, then try again.";

/// Held while the stamps are read to be written again: setup, its repairs
/// and the mover each change them from what is there.
static CHANGING: Mutex<()> = Mutex::new(());

fn changing() -> MutexGuard<'static, ()> {
    CHANGING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where `path` is now.
fn located(path: &Path) -> PathBuf {
    crate::store::mover::locate(path)
}

/// When `meta`'s file was last written, in ns since 1970.
fn written(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos())
}

fn stamp_lines(store: &Path) -> Vec<String> {
    crate::store::mover::read(&store.join(STAMP))
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .map(|t| t.lines().map(str::to_owned).collect())
        .unwrap_or_default()
}

fn stamp_line(sha256: &str, path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    Some(format!(
        "{sha256} {} {} {}",
        meta.len(),
        written(&meta),
        path.display()
    ))
}

/// Records the file at `path` as checked against `sha256`: its earlier
/// lines gone, and those of files no longer there.
pub(super) fn stamp(store: &Path, sha256: &str, path: &Path) -> Result<(), Failure> {
    let path = located(path);
    let _changing = changing();
    let Some(line) = stamp_line(sha256, &path) else {
        return Err(failure(format!("{}: gone", path.display()), DISK));
    };
    put(store, &path, line)
}

/// Keeps `line` as the stamp of the file at `path`: its earlier lines
/// gone, and those of files no longer there. Called while [`changing`].
fn put(store: &Path, path: &Path, line: String) -> Result<(), Failure> {
    let tail = format!(" {}", path.display());
    let mut lines: Vec<String> = stamp_lines(store)
        .into_iter()
        .filter(|l| !l.ends_with(&tail))
        .filter(|l| {
            l.splitn(4, ' ')
                .nth(3)
                .is_some_and(|file| Path::new(file).is_file())
        })
        .collect();
    lines.push(line);
    write_stamps(store, &lines)
}

/// Keeps `lines` as the store's stamps, where the data folder goes (a
/// stamp file made read-only made writable again: it is the player's own).
fn write_stamps(store: &Path, lines: &[String]) -> Result<(), Failure> {
    let file = crate::store::mover::current(&store.join(STAMP));
    durable::make_replaceable(&file);
    let text = lines.iter().map(|l| format!("{l}\n")).collect::<String>();
    durable::write_atomic(&file, text.as_bytes())
        .map_err(|e| failure(format!("{}: {e}", file.display()), STORE))
}

/// Forgets the stamps of the files at `paths`: each is hashed again the
/// next time it is looked at.
pub(super) fn forget(store: &Path, paths: &[PathBuf]) -> Result<(), Failure> {
    let tails: Vec<String> = (paths.iter())
        .map(|p| format!(" {}", located(p).display()))
        .collect();
    let _changing = changing();
    let lines = stamp_lines(store);
    let kept: Vec<String> = (lines.iter())
        .filter(|l| !tails.iter().any(|t| l.ends_with(t.as_str())))
        .cloned()
        .collect();
    if kept.len() == lines.len() {
        return Ok(());
    }
    write_stamps(store, &kept)
}

/// Whether a file is at `path` at `check`'s length (one made here: not
/// empty, its length not pinned).
pub(super) fn present(path: &Path, check: &Check) -> bool {
    fs::metadata(located(path)).is_ok_and(|m| {
        m.is_file()
            && match check {
                Check::Sum(sum) => m.len() == sum.bytes,
                Check::Sound { .. } => m.len() > 0,
            }
    })
}

/// Whether the file at `path` is known to pass `check` without reading
/// it: [`present`], and stamped as it is.
pub(super) fn known(store: &Path, path: &Path, check: &Check) -> bool {
    present(path, check)
        && stamp_line(check.mark(), &located(path))
            .is_some_and(|line| stamp_lines(store).contains(&line))
}

/// The stamp of a model the data folder's move takes elsewhere
/// ([`crate::store::mover`]), carried over with it: the SHA-256 stamped
/// where it was, with its length and when it was written where it lands.
/// Noted before the file lands and kept once it has, it spares the next
/// start hashing what only moved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Carry {
    store: PathBuf,
    sha256: String,
    bytes: u64,
    written: u128,
    to: PathBuf,
}

impl Carry {
    /// The stamp in `store` of the file at `from` as `was` says it is, to
    /// carry over to `to`, where it lands as `will` says: `None` when no
    /// stamp holds it as it is, or it lands at another length (a copy cut
    /// short).
    pub(crate) fn of(
        store: &Path,
        from: &Path,
        was: &fs::Metadata,
        to: &Path,
        will: &fs::Metadata,
    ) -> Option<Carry> {
        if will.len() != was.len() {
            return None;
        }
        let tail = format!(" {} {} {}", was.len(), written(was), from.display());
        let sha256 = stamp_lines(store).into_iter().find_map(|l| {
            let sha256 = l.strip_suffix(&tail)?;
            (!sha256.contains(' ')).then(|| sha256.to_owned())
        })?;
        Some(Carry {
            store: store.to_owned(),
            sha256,
            bytes: will.len(),
            written: written(will),
            to: to.to_owned(),
        })
    }

    /// The store whose stamps it goes into.
    pub(crate) fn store(&self) -> &Path {
        &self.store
    }

    /// Where its file lands.
    pub(crate) fn to(&self) -> &Path {
        &self.to
    }

    /// Its stamp's line.
    pub(crate) fn line(&self) -> String {
        format!(
            "{} {} {} {}",
            self.sha256,
            self.bytes,
            self.written,
            self.to.display()
        )
    }

    /// One read back from its stamp's [`Carry::line`], for `store`.
    pub(crate) fn parse(store: &Path, line: &str) -> Option<Carry> {
        let mut fields = line.splitn(4, ' ');
        Some(Carry {
            store: store.to_owned(),
            sha256: fields.next()?.to_owned(),
            bytes: fields.next()?.parse().ok()?,
            written: fields.next()?.parse().ok()?,
            to: PathBuf::from(fields.next()?),
        })
    }

    /// Keeps the stamp where the file landed, if it is there as it landed
    /// (its length, when it was written): whether the stamps hold it now.
    /// A file not there whole is never stamped.
    pub(crate) fn land(&self) -> bool {
        let line = self.line();
        let _changing = changing();
        if stamp_line(&self.sha256, &self.to).as_ref() != Some(&line) {
            return false;
        }
        stamp_lines(&self.store).contains(&line) || put(&self.store, &self.to, line).is_ok()
    }
}

/// Whether the file at `path` passes `check`: [`known`], else hashed (its
/// step's bytes before it `before`) or found sound by `work`, and stamped
/// where it passes. A download that cannot be read stops setup: the disk is
/// at fault, and downloading again would not mend it. A file made here
/// that does not read back sound is not it (it is made again).
pub(super) fn verified(
    store: &Path,
    path: &Path,
    check: &Check,
    work: &dyn Work,
    before: u64,
    teller: &mut Teller<'_, Status>,
) -> Result<bool, Failure> {
    if known(store, path, check) {
        return Ok(true);
    }
    if !present(path, check) {
        return Ok(false);
    }
    match check {
        Check::Sum(sum) => {
            if hashes_to(path, &sum.sha256, before, teller)?.is_some() {
                return Ok(false);
            }
        }
        Check::Sound { .. } => {
            if let Err(e) = work.sound(&located(path)) {
                crate::trace::note(format_args!("setup: {} is not sound: {e}", path.display()));
                return Ok(false);
            }
        }
    }
    stamp(store, check.mark(), path)?;
    Ok(true)
}

/// Hashes the file at `path` (its step's bytes before it `before`): `None`
/// where it is `sha256`, else its SHA-256.
fn hashes_to(
    path: &Path,
    sha256: &str,
    before: u64,
    teller: &mut Teller<'_, Status>,
) -> Result<Option<String>, Failure> {
    let path = located(path);
    let digest = hash_file(&path, &mut |done| {
        teller.set(false, |s| s.done = before + done)
    })
    .map_err(|e| failure(e, DISK))?;
    Ok((digest != sha256).then_some(digest))
}

/// Hashes `path`, telling `progress` the bytes so far.
fn hash_file(path: &Path, progress: &mut dyn FnMut(u64)) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        done += n as u64;
        progress(done);
    }
    Ok(hash.hex())
}
