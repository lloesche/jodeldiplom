//! Moving folders without losing anything to an interruption: the data
//! folder when the settings choose another.
//!
//! A move is written down before it begins: a journal in the settings
//! folder ([`JOURNAL`]), a line `from<TAB>to` for each folder to move. Then
//! each file goes over on its own:
//!
//! 1. A file already where it goes is the newer (the player writes only
//!    there once a move has begun): the old copy is dropped.
//! 2. Else it is renamed, where both places are on one disk (at once).
//! 3. Else it is copied through [`durable::AtomicFile`] beside where it
//!    goes (made durable, checked whole: its length the one it had when
//!    opened, then renamed to its name), and only then removed where it was.
//!
//! A model setup has checked (stamped in its store, the data folder's
//! `models`: [`crate::setup::Carry`]) keeps its stamp: just before it lands
//! where it goes (renamed, or its whole copy renamed to its name) its stamp
//! there is noted in the journal (a line `stamp<TAB>store<TAB>stamp`: its
//! SHA-256, its length and when it was written there, its new path), and
//! once it has landed the stamp is kept in the store. A noted stamp is
//! kept only if its file is there as noted, so none is ever kept for a
//! file not whole where it goes; the journal's noted stamps are kept (where
//! they landed) and struck when a start goes on with the move, and when a
//! round of it ends.
//!
//! Interrupted at any point (the player quit, the system rebooted), the
//! next start finds the journal and goes on: nothing is lost (a file is
//! removed only once its copy is whole) and nothing is done twice. A full
//! disk stops the move, said with what is left, until [`Mover::retry`]. A
//! file in use (Windows will not remove a file a reader holds open) is left
//! for a later pass. When a folder is empty it goes, and its line is struck
//! from the journal.
//!
//! While a move is under way the player writes where things go
//! ([`current`]) and reads from there, or from where a file still is if it
//! has not come over yet ([`locate`]): nothing is made again. That a file
//! written where it goes is the newer (step 1) holds because of two rules:
//!
//! - A file kept for something (an analysis, a song's lyrics, a cover) is
//!   written from what made it, never from the old copy: the new one is
//!   the old one made again, or better.
//! - A file the player adds to (the best scores, the record of the last
//!   analyses) is written only from what was read through the mover
//!   ([`read`], [`locate`]): the new one holds everything the old one did.
//!
//! A file removed goes from both places ([`remove`]): left where it was, it
//! would come over again.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::core::DataMove;
use crate::setup::Carry;
use crate::store::dirs::Data;
use crate::work::outbox::Notify;
use crate::work::Job;

/// The journal's file, in the settings folder.
pub const JOURNAL: &str = "moving.txt";

/// The first field of a journal's line noting a stamp.
const STAMPED: &str = "stamp";

/// Held while the journal is read to be written again: the mover's thread
/// and the settings page each change it.
static CHANGING: Mutex<()> = Mutex::new(());

/// The moves known this run (under way, or done): what [`current`] and
/// [`locate`] go by.
static MOVES: RwLock<Vec<(PathBuf, PathBuf)>> = RwLock::new(Vec::new());

fn moves() -> Vec<(PathBuf, PathBuf)> {
    MOVES.read().unwrap_or_else(|e| e.into_inner()).clone()
}

fn register(from: &Path, to: &Path) {
    let mut moves = MOVES.write().unwrap_or_else(|e| e.into_inner());
    moves.retain(|(f, t)| !(f == from && t == to));
    moves.push((from.to_path_buf(), to.to_path_buf()));
}

/// Follows `moves` chronologically from `path` (`A -> B -> C`), skipping
/// self-nested prefixes when `cur` is already inside the destination.
fn resolve_current(path: &Path, moves: &[(PathBuf, PathBuf)]) -> PathBuf {
    let mut cur = path.to_path_buf();
    for (from, to) in moves {
        if to.starts_with(from) && cur.starts_with(to) {
            continue;
        }
        if let Ok(rest) = cur.strip_prefix(from) {
            cur = to.join(rest);
        }
    }
    cur
}

/// Walks `moves` in reverse chronological order from `resolve_current(path, moves)`,
/// collecting unseen predecessors from the active frontier (newest first).
fn resolve_old_places(path: &Path, moves: &[(PathBuf, PathBuf)]) -> Vec<PathBuf> {
    let now = resolve_current(path, moves);
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    seen.insert(now.clone());
    let mut frontier = vec![now];
    for (from, to) in moves.iter().rev() {
        let mut added = Vec::new();
        for cur in &frontier {
            if let Ok(rest) = cur.strip_prefix(to) {
                let prev = from.join(rest);
                if seen.insert(prev.clone()) {
                    out.push(prev.clone());
                    added.push(prev);
                }
            }
        }
        frontier.extend(added);
    }
    out
}

/// Where `path` is to be written: under the folder it was moved to, if it
/// is under one being (or that was) moved (following move chains).
pub fn current(path: &Path) -> PathBuf {
    resolve_current(path, &moves())
}

/// Where `path` is to be read: where it goes ([`current`]) when it is
/// there, else where it was, if it has not come over yet.
pub fn locate(path: &Path) -> PathBuf {
    let now = current(path);
    if now.exists() {
        return now;
    }
    old_places(path)
        .into_iter()
        .find(|old| old.exists())
        .unwrap_or(now)
}

/// Where `path` was before the moves: each place a copy not yet moved may
/// still be (following move chains backwards, newest first).
fn old_places(path: &Path) -> Vec<PathBuf> {
    resolve_old_places(path, &moves())
}

/// The bytes of the file `path` names, wherever it is now: where it goes,
/// else where it was. One moved between the two looks is found where it
/// went (a file is in one place or the other at every moment: the old copy
/// goes only once the new one is whole), so a file there is never taken for
/// none, as [`locate`] then a read could.
pub fn read(path: &Path) -> io::Result<Vec<u8>> {
    let now = current(path);
    let found =
        |r: &io::Result<Vec<u8>>| !matches!(r, Err(e) if e.kind() == io::ErrorKind::NotFound);
    let first = fs::read(&now);
    if found(&first) {
        return first;
    }
    for old in old_places(path) {
        let there = fs::read(old);
        if found(&there) {
            return there;
        }
    }
    fs::read(&now)
}

/// Removes the file `path` names where it goes and where it was: a copy
/// left in the old place would come over later as if it were kept. Not
/// there at all is no error.
pub fn remove(path: &Path) -> io::Result<()> {
    let mut result = Ok(());
    for file in std::iter::once(current(path)).chain(old_places(path)) {
        match fs::remove_file(&file) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => result = Err(e),
            _ => {}
        }
    }
    result
}

/// [`remove`], each removal made durable ([`durable::remove_durable`]):
/// gone for good once it returns.
pub fn remove_durable(path: &Path) -> io::Result<()> {
    let mut result = Ok(());
    for file in std::iter::once(current(path)).chain(old_places(path)) {
        if let Err(e) = durable::remove_durable(&file) {
            result = Err(e);
        }
    }
    result
}

/// The names of what is in the folder `dir` names, wherever it is now:
/// where it goes and where it was (each name once, in order).
pub fn names(dir: &Path) -> Vec<String> {
    let places = std::iter::once(current(dir)).chain(old_places(dir));
    let mut names: Vec<String> = places
        .flat_map(|d| fs::read_dir(d).into_iter().flatten().flatten())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// A line of the journal.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Entry {
    /// A folder to move, and where.
    Move(PathBuf, PathBuf),
    /// The stamp of a model about to land where it goes.
    Stamp(Carry),
}

impl Entry {
    fn parse(line: &str) -> Option<Entry> {
        let (first, rest) = line.split_once('\t')?;
        if first == STAMPED {
            let (store, stamp) = rest.split_once('\t')?;
            return Carry::parse(Path::new(store), stamp).map(Entry::Stamp);
        }
        Some(Entry::Move(PathBuf::from(first), PathBuf::from(rest)))
    }

    fn line(&self) -> String {
        match self {
            Entry::Move(from, to) => format!("{}\t{}\n", from.display(), to.display()),
            Entry::Stamp(carry) => {
                format!("{STAMPED}\t{}\t{}\n", carry.store().display(), carry.line())
            }
        }
    }
}

fn entries(settings: &Path) -> Vec<Entry> {
    fs::read_to_string(settings.join(JOURNAL))
        .unwrap_or_default()
        .lines()
        .filter_map(Entry::parse)
        .collect()
}

fn moves_in(entries: &[Entry]) -> Vec<(PathBuf, PathBuf)> {
    (entries.iter())
        .filter_map(|e| match e {
            Entry::Move(from, to) => Some((from.clone(), to.clone())),
            Entry::Stamp(_) => None,
        })
        .collect()
}

/// The moves the journal in `settings` holds.
pub fn journal(settings: &Path) -> Vec<(PathBuf, PathBuf)> {
    moves_in(&entries(settings))
}

/// Changes the journal in `settings` as `change` does, one change at a
/// time (written only if it changed): what it holds then.
fn change_journal(settings: &Path, change: impl FnOnce(&mut Vec<Entry>)) -> io::Result<Vec<Entry>> {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let was = entries(settings);
    let mut now = was.clone();
    change(&mut now);
    if now != was {
        write_journal(settings, &now)?;
    }
    Ok(now)
}

fn write_journal(settings: &Path, entries: &[Entry]) -> io::Result<()> {
    let file = settings.join(JOURNAL);
    if entries.is_empty() {
        return match fs::remove_file(&file) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    let text: String = entries.iter().map(Entry::line).collect();
    // Whole or not at all, and on the disk before anything moves: a reboot
    // mid-write leaves the journal as it was before.
    durable::write_atomic(&file, text.as_bytes())
}

/// Deletes any disposable status hint cache in `from` so the old folder
/// empties cleanly without risking a same-disk rename clobber over newer
/// writes in `to`.
fn remove_old_status_cache(from: &Path, to: &Path) {
    if from != to {
        let status = Data(from.to_path_buf())
            .songs()
            .join(crate::store::song::STATUS_CACHE);
        let _ = fs::remove_file(&status);
    }
}

/// Writes `moves` into the journal (those whose folder is there, not
/// already in it), and registers them for [`current`] and [`locate`]:
/// from now on, what is written goes where it goes.
pub fn begin(settings: &Path, moves: &[(PathBuf, PathBuf)]) -> io::Result<()> {
    let entries = change_journal(settings, |entries| {
        for (from, to) in moves {
            let known = (entries.iter()).any(|e| matches!(e, Entry::Move(f, _) if f == from));
            if from != to && !gone(from) && !known {
                entries.push(Entry::Move(from.clone(), to.clone()));
            }
        }
    })?;
    let all = moves_in(&entries);
    // Every move redirects what is written from now on, a folder not there
    // yet (nothing kept in it so far) too.
    for (from, to) in all.iter().chain(moves) {
        if from != to {
            register(from, to);
        }
    }
    for (from, to) in all.iter().chain(moves) {
        remove_old_status_cache(from, to);
    }
    Ok(())
}

/// Registers the moves the journal in `settings` holds (unfinished, from
/// an earlier run) for [`current`] and [`locate`], leaving the journal as
/// it is.
pub fn resume(settings: &Path) {
    let all = journal(settings);
    for (from, to) in &all {
        if from != to {
            register(from, to);
        }
    }
    for (from, to) in &all {
        remove_old_status_cache(from, to);
    }
}

/// Where a move stands, for the settings page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    /// Bytes moved, and in all.
    pub done: u64,
    /// See [`Status::done`].
    pub total: u64,
    /// Files still to move.
    pub files_left: u64,
    /// Files in use, left for a later pass.
    pub waiting: u64,
    /// Why it stopped: it waits for [`Mover::retry`].
    pub failure: Option<String>,
    /// Every move in the journal is done.
    pub finished: bool,
}

impl Status {
    /// The share moved (0 to 1).
    pub fn share(&self) -> f64 {
        if self.total == 0 {
            if self.finished {
                1.0
            } else {
                0.0
            }
        } else {
            (self.done as f64 / self.total as f64).clamp(0.0, 1.0)
        }
    }
}

/// The journal's moves under way, on a thread of their own.
pub struct Mover {
    job: Arc<Job<Status>>,
}

impl Mover {
    /// Starts the moves in `settings`'s journal; `None` when there are none.
    pub fn start(settings: PathBuf, notify: Notify) -> Option<Mover> {
        let moves = journal(&settings);
        if moves.is_empty() {
            return None;
        }
        for (from, to) in &moves {
            register(from, to);
        }
        let job = Job::new(Status::default(), notify);
        let worker = Arc::clone(&job);
        std::thread::Builder::new()
            .name("mover".into())
            .spawn(move || run(&settings, &worker))
            .expect("a thread for the mover");
        Some(Mover { job })
    }

    /// Where it stands.
    pub fn status(&self) -> Status {
        self.job.status()
    }

    /// After a failure (a full disk): goes on.
    pub fn retry(&self) {
        self.job.retry();
    }
}

/// A move of the data folder as the settings page shows it
/// ([`DataMove`]): the move under way, where it goes, and where it stood
/// when last shown.
pub struct MoveView {
    mover: Option<Arc<Mover>>,
    to: Option<PathBuf>,
    seen: Option<Status>,
}

impl MoveView {
    /// Showing `mover` (one found under way at the start), going to `to`.
    pub fn new(mover: Option<Arc<Mover>>, to: Option<PathBuf>) -> MoveView {
        MoveView {
            mover,
            to,
            seen: None,
        }
    }

    /// Whether a move is still under way.
    pub fn busy(&self) -> bool {
        self.mover.as_ref().is_some_and(|m| !m.status().finished)
    }

    /// Moves the folder `from` to `to`: written down in the journal in
    /// `settings` first (from now on what is written goes there), then the
    /// files moved in the background, telling `notify`; shown in `shown`.
    /// Why it could not be written down.
    pub fn begin(
        &mut self,
        settings: &Path,
        (from, to): (PathBuf, PathBuf),
        notify: Notify,
        shown: &mut Option<DataMove>,
    ) -> Result<(), String> {
        begin(settings, &[(from, to.clone())])
            .map_err(|e| format!("Could not note the move in {}: {e}", settings.display()))?;
        self.to = Some(to.clone());
        self.seen = None;
        self.mover = Mover::start(settings.to_owned(), notify).map(Arc::new);
        *shown = Some(DataMove {
            to,
            // Nothing there to move: it is where it goes already.
            share: if self.mover.is_none() { 1.0 } else { 0.0 },
            finished: self.mover.is_none(),
            ..Default::default()
        });
        Ok(())
    }

    /// Where the move stands, into `shown` when that changed: whether it
    /// did.
    pub fn pump(&mut self, shown: &mut Option<DataMove>) -> bool {
        let Some(mover) = &self.mover else {
            return false;
        };
        let status = mover.status();
        if self.seen.as_ref() == Some(&status) {
            return false;
        }
        *shown = Some(DataMove {
            to: self.to.clone().unwrap_or_default(),
            share: status.share(),
            done: status.done,
            total: status.total,
            failure: status.failure.clone(),
            finished: status.finished,
        });
        self.seen = Some(status);
        true
    }

    /// After a failure (a full disk): goes on.
    pub fn retry(&self) {
        if let Some(mover) = &self.mover {
            mover.retry();
        }
    }
}

/// A file to move: where it is, where it goes, its length, and the store
/// that may hold its stamp (setup's, when it is in it).
struct Item {
    from: PathBuf,
    to: PathBuf,
    bytes: u64,
    store: Option<PathBuf>,
}

/// Every file under `from`, with where it goes under `to`.
fn items(from: &Path, to: &Path) -> Vec<Item> {
    // Setup's store in the data folder ([`crate::setup::Places::player`]).
    let store = Data(from.to_path_buf()).models();
    let mut out = Vec::new();
    let mut stack = vec![from.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
            } else if let Ok(rest) = path.strip_prefix(from) {
                out.push(Item {
                    to: to.join(rest),
                    store: path.starts_with(&store).then(|| store.clone()),
                    from: path,
                    bytes: meta.len(),
                });
            }
        }
    }
    out
}

/// Removes the empty folders under `dir`, and `dir` if it is left empty.
fn prune(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                prune(&path);
            }
        }
    }
    let _ = fs::remove_dir(dir);
}

/// Whether path is surely gone: the system says it is not found. Any
/// other answer (in use, being scanned, no access) says nothing, and a
/// file or folder is never taken for moved, or struck from the journal, on
/// it: `Path::exists` would say no then.
fn gone(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Err(e) if e.kind() == io::ErrorKind::NotFound)
}

/// Tests: the moves in the journal in `settings` made to the end.
#[cfg(test)]
pub(crate) fn finish(settings: &Path) {
    let told = crate::work::told::Told::new();
    let mover = Mover::start(settings.to_owned(), told.notify()).expect("a move written down");
    let s = told.until("the move settles", || {
        let s = mover.status();
        (s.finished || s.failure.is_some()).then_some(s)
    });
    assert!(s.finished && s.failure.is_none(), "{s:?}");
}

/// Tests: folders taken for another disk's (a file moving into one is
/// copied, where renaming would do), and whether a copy into one comes up
/// a byte short (as a read the disk let down).
#[cfg(test)]
static OTHER_DISKS: Mutex<Vec<(PathBuf, bool)>> = Mutex::new(Vec::new());

/// Tests: `dir` taken for another disk's, a copy into it `short` or whole.
#[cfg(test)]
pub(crate) fn another_disk(dir: &Path, short: bool) {
    let mut disks = OTHER_DISKS.lock().unwrap_or_else(|e| e.into_inner());
    disks.retain(|(d, _)| d != dir);
    disks.push((dir.to_path_buf(), short));
}

/// How a file moving to `to` goes over: `None` renamed where it can be,
/// else copied, a byte short if `true` (tests only).
fn copied_as(to: &Path) -> Option<bool> {
    #[cfg(test)]
    return (OTHER_DISKS.lock().unwrap_or_else(|e| e.into_inner()).iter())
        .find(|(dir, _)| to.starts_with(dir))
        .map(|(_, short)| *short);
    #[cfg(not(test))]
    {
        let _ = to;
        None
    }
}

/// Tests: the stamp of the model at `from` noted in the journal in
/// `settings`, as the mover notes it just before renaming it where it
/// goes ([`note`]): whether it had one to note.
#[cfg(test)]
pub(crate) fn noted(settings: &Path, from: &Path) -> bool {
    let Some(item) = (journal(settings).iter())
        .flat_map(|(f, t)| items(f, t))
        .find(|i| i.from == from)
    else {
        return false;
    };
    let was = fs::metadata(from).unwrap();
    note(settings, &item, &was, &was).is_some()
}

/// Notes in the journal in `settings` the stamp of `item` (where it is,
/// as `was` says), to carry over once it has landed where it goes as
/// `will` says: what to carry, when its store holds a stamp of it as it is
/// and the journal could be written.
fn note(settings: &Path, item: &Item, was: &fs::Metadata, will: &fs::Metadata) -> Option<Carry> {
    let carry = Carry::of(item.store.as_deref()?, &item.from, was, &item.to, will)?;
    change_journal(settings, |entries| {
        entries.retain(|e| !matches!(e, Entry::Stamp(c) if c.to() == carry.to()));
        entries.push(Entry::Stamp(carry.clone()));
    })
    .ok()?;
    Some(carry)
}

/// The stamps noted in the journal in `settings` kept where their files
/// landed (one whose file has not landed is not: it is moved, and its
/// stamp noted, again), and struck, with the moves whose folder is gone:
/// the moves left.
fn settle(settings: &Path) -> Vec<(PathBuf, PathBuf)> {
    let settled = change_journal(settings, |entries| {
        entries.retain(|e| match e {
            Entry::Move(from, _) => !gone(from),
            Entry::Stamp(carry) => {
                carry.land();
                false
            }
        });
    });
    // Not written: the moves as they are (a stamp noted is landed again
    // next time, and changes nothing a second time).
    settled.map_or_else(|_| journal(settings), |entries| moves_in(&entries))
}

/// What moving one file came to.
enum Moved {
    Done,
    /// In use, or gone missing for now: a later pass.
    Later,
    /// The disk is full (or another error that needs the user).
    Stop(String),
}

fn full(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    ) || e.raw_os_error() == Some(if cfg!(windows) { 112 } else { 28 })
}

/// Chunk size for cross-disk streaming copies.
const COPY_CHUNK: usize = 64 * 1024;

/// Moves one file (see the module's steps), its stamp noted in the
/// journal in `settings` and carried over with it, telling `progress` the
/// bytes copied so far.
fn move_one(item: &Item, settings: &Path, progress: &mut dyn FnMut(u64)) -> Moved {
    if gone(&item.from) {
        return Moved::Done;
    }
    let from_dir = item.from.parent().unwrap_or(Path::new("."));
    let to_dir = item.to.parent().unwrap_or(Path::new("."));
    let there = match fs::symlink_metadata(&item.to) {
        Ok(_) => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        // Cannot be told now (in use, scanned): later.
        Err(_) => return Moved::Later,
    };
    if there {
        return match durable::remove_durable(&item.from) {
            Ok(()) => Moved::Done,
            Err(_) => Moved::Later,
        };
    }
    if let Err(e) = durable::create_dir_all(to_dir) {
        return Moved::Stop(format!("{}: {e}", to_dir.display()));
    }
    // One disk: renamed (atomic, the file as it was), both folders made
    // durable.
    if copied_as(&item.to).is_none() {
        let was = fs::metadata(&item.from).ok();
        let carry = was.and_then(|was| note(settings, item, &was, &was));
        if durable::rename_durable(&item.from, &item.to).is_ok() {
            if let Some(carry) = carry {
                carry.land();
            }
            progress(item.bytes);
            return Moved::Done;
        }
    }
    let copied = (|| -> io::Result<Option<Carry>> {
        let mut src = fs::File::open(&item.from)?;
        let was = src.metadata()?;
        let mut dst = durable::AtomicFile::create(&item.to)?;
        let mut buf = vec![0u8; COPY_CHUNK];
        let mut done = 0u64;
        let short = copied_as(&item.to) == Some(true);
        let limit = was.len().saturating_sub(1);
        loop {
            let n = match src.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            let take = if short {
                n.min(limit.saturating_sub(done) as usize)
            } else {
                n
            };
            if take > 0 {
                dst.write_all(&buf[..take])?;
                done += take as u64;
                progress(done);
            }
            if short && take < n {
                break;
            }
        }
        drop(src);
        let mut carry = None;
        // The copy's bytes on the disk, verified whole, then its stamp
        // noted, then its name: only once all of that holds may the old
        // copy go.
        dst.commit_with(|will| {
            if !gone(&item.to) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "a newer copy landed meanwhile",
                ));
            }
            if done != was.len() || will.len() != was.len() {
                return Err(io::Error::other("the copy came up short"));
            }
            carry = note(settings, item, &was, will);
            Ok(())
        })?;
        Ok(carry)
    })();
    match copied {
        Ok(carry) => {
            // The copy is whole; the old one goes when it is no longer held
            // (its stamp with it, the new one kept).
            let removed = fs::remove_file(&item.from);
            if let Some(carry) = carry {
                carry.land();
            }
            match removed {
                Ok(()) => {
                    let _ = durable::sync_dir(from_dir);
                    Moved::Done
                }
                Err(_) => Moved::Later,
            }
        }
        Err(e) => {
            if full(&e) {
                Moved::Stop(format!(
                    "The disk {} is on is full.",
                    item.to.parent().unwrap_or(&item.to).display()
                ))
            } else if gone(&item.from) {
                // It went meanwhile (another writer's newer copy won).
                Moved::Done
            } else {
                Moved::Later
            }
        }
    }
}

/// The moves of the journal in `settings` carried out, told through `job`,
/// waiting out a full disk (for [`Mover::retry`]) and files held open.
fn run(settings: &Path, job: &Job<Status>) {
    // Tells the settings page, at most every 100 ms between files' ends.
    let mut teller = job.teller(Duration::from_millis(100));
    loop {
        // What a run stopped mid-way noted first: stamps landed kept.
        let moves = settle(settings);
        if moves.is_empty() {
            teller.set(true, |s| s.finished = true);
            return;
        }
        let mut all: Vec<Item> = moves.iter().flat_map(|(f, t)| items(f, t)).collect();
        let total: u64 = all.iter().map(|i| i.bytes).sum();
        teller.set(true, |s| {
            // Over several starts the share counts what is left.
            *s = Status {
                total,
                files_left: all.len() as u64,
                ..Status::default()
            }
        });
        let mut done_bytes = 0u64;
        let mut stopped = None;
        let mut passes = 0;
        while !all.is_empty() && stopped.is_none() {
            let mut later = Vec::new();
            for item in all {
                let before = done_bytes;
                let moved = move_one(&item, settings, &mut |bytes| {
                    teller.set(false, |s| s.done = before + bytes);
                });
                match moved {
                    Moved::Done => {
                        done_bytes = before + item.bytes;
                        teller.set(false, |s| {
                            s.done = done_bytes;
                            s.files_left -= 1;
                        });
                    }
                    Moved::Later => later.push(item),
                    Moved::Stop(why) => {
                        stopped = Some(why);
                        break;
                    }
                }
            }
            all = later;
            if !all.is_empty() && stopped.is_none() {
                passes += 1;
                let waiting = all.len() as u64;
                teller.set(true, |s| s.waiting = waiting);
                // Files held open: a while, then again.
                std::thread::sleep(Duration::from_secs(if passes < 5 { 1 } else { 5 }));
            }
        }
        if let Some(why) = stopped {
            let left = all
                .iter()
                .map(|i| i.bytes)
                .sum::<u64>()
                .saturating_sub(done_bytes);
            let failure = format!(
                "{why} {} MB are still to move. Free some space there, then try again.",
                left.div_ceil(1_000_000)
            );
            teller.set(true, |s| s.failure = Some(failure));
            job.wait_for_retry();
            continue;
        }
        // Every file over: the folders go, the journal is done with (its
        // stamps kept where they landed).
        for (from, _) in &moves {
            prune(from);
        }
        if !settle(settings).is_empty() && done_bytes == 0 {
            // A round that moved nothing, with folders still to go (what is
            // in them cannot be listed now): a while before the next.
            std::thread::sleep(Duration::from_secs(5));
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: the folders to move, and a journal and part-moved files as a crash left them"
)]
mod tests {
    use super::*;
    use crate::work::told::Told;

    fn temp(name: &str) -> jodel_testkit::TempDir {
        jodel_testkit::TempDir::new(&format!("mover-{name}"))
    }

    /// The move started on the journal in `settings`, and what it tells.
    fn start(settings: &Path) -> (Mover, Arc<Told>) {
        let told = Told::new();
        let mover = Mover::start(settings.to_owned(), told.notify()).unwrap();
        (mover, told)
    }

    /// Where the move ends: finished or failed.
    fn settle(mover: &Mover, told: &Told) -> Status {
        told.until("the move settles", || {
            let s = mover.status();
            (s.finished || s.failure.is_some()).then_some(s)
        })
    }

    #[test]
    fn a_folder_moves_whole_and_the_journal_is_done_with() {
        let dir = temp("whole");
        let settings = dir.join("settings");
        let (from, to) = (dir.join("old"), dir.join("new/data"));
        fs::create_dir_all(from.join("stems")).unwrap();
        fs::write(from.join("stems/a.stems"), vec![1u8; 3000]).unwrap();
        fs::write(from.join("b.txt"), b"bee").unwrap();
        begin(&settings, &[(from.clone(), to.clone())]).unwrap();
        assert_eq!(journal(&settings).len(), 1);
        // Written from now on: into the new place.
        assert_eq!(current(&from.join("c.txt")), to.join("c.txt"));
        // Read before it moved: from the old place.
        assert_eq!(locate(&from.join("b.txt")), from.join("b.txt"));
        let (mover, told) = start(&settings);
        let s = settle(&mover, &told);
        assert!(s.finished && s.failure.is_none(), "{s:?}");
        assert_eq!(fs::read(to.join("stems/a.stems")).unwrap().len(), 3000);
        assert_eq!(fs::read(to.join("b.txt")).unwrap(), b"bee");
        assert!(!from.exists(), "the old folder is gone");
        assert!(journal(&settings).is_empty());
        assert!(!settings.join(JOURNAL).exists());
        assert_eq!(locate(&from.join("b.txt")), to.join("b.txt"));
    }

    #[test]
    fn resuming_registers_the_journal_and_leaves_it_as_it_is() {
        let dir = temp("registered");
        let settings = dir.join("settings");
        let (from, to) = (dir.join("old"), dir.join("new"));
        fs::create_dir_all(&settings).unwrap();
        // Nothing written down: nothing to register, no journal made.
        resume(&settings);
        assert!(!settings.join(JOURNAL).exists());
        // An earlier run's journal: registered as it is.
        let text = format!("{}\t{}\n", from.display(), to.display());
        fs::write(settings.join(JOURNAL), &text).unwrap();
        resume(&settings);
        assert_eq!(current(&from.join("a.txt")), to.join("a.txt"));
        assert_eq!(fs::read_to_string(settings.join(JOURNAL)).unwrap(), text);
    }

    #[test]
    fn an_interrupted_move_goes_on_and_the_newer_copy_wins() {
        let dir = temp("resume");
        let settings = dir.join("settings");
        let (from, to) = (dir.join("old"), dir.join("new"));
        fs::create_dir_all(&from).unwrap();
        fs::create_dir_all(&to).unwrap();
        for name in ["one", "two", "three"] {
            fs::write(from.join(name), name.repeat(100)).unwrap();
        }
        begin(&settings, &[(from.clone(), to.clone())]).unwrap();
        // As if it stopped mid-way: "one" moved; "two" copied but not yet
        // removed where it was; a half copy of "three" left behind; and the
        // player wrote a newer "two" since.
        fs::rename(from.join("one"), to.join("one")).unwrap();
        fs::write(to.join("two"), b"newer").unwrap();
        fs::write(durable::temporary(&to.join("three")), b"thr").unwrap();
        let (mover, told) = start(&settings);
        let s = settle(&mover, &told);
        assert!(s.finished, "{s:?}");
        assert_eq!(
            fs::read(to.join("two")).unwrap(),
            b"newer",
            "the newer stays"
        );
        assert_eq!(
            fs::read(to.join("three")).unwrap(),
            "three".repeat(100).as_bytes()
        );
        assert_eq!(
            fs::read(to.join("one")).unwrap(),
            "one".repeat(100).as_bytes()
        );
        assert!(!from.exists());
        assert!(journal(&settings).is_empty());
    }

    /// Between two disks a file is copied: whole, its bytes as they were,
    /// the old one removed only after; no durable temporary left.
    #[test]
    fn between_disks_a_file_is_copied_whole_then_removed() {
        let dir = temp("copy");
        let (from, to) = (dir.join("old"), dir.join("new"));
        fs::create_dir_all(from.join("deep/er")).unwrap();
        let big: Vec<u8> = (0..3_000_000u32).map(|i| (i * 7 % 251) as u8).collect();
        fs::write(from.join("deep/er/big.stems"), &big).unwrap();
        fs::write(from.join("small.txt"), b"s").unwrap();
        another_disk(&to, false);
        let mut seen = Vec::new();
        let items = items(&from, &to);
        for item in &items {
            let moved = move_one(item, &dir.join("settings"), &mut |b| seen.push(b));
            assert!(matches!(moved, Moved::Done));
        }
        assert_eq!(fs::read(to.join("deep/er/big.stems")).unwrap(), big);
        assert_eq!(fs::read(to.join("small.txt")).unwrap(), b"s");
        assert!(!from.join("deep/er/big.stems").exists());
        assert!(seen.contains(&3_000_000), "the bytes copied told");
        for folder in [&to, &to.join("deep/er")] {
            let leftovers: Vec<_> = fs::read_dir(folder)
                .unwrap()
                .flatten()
                .filter(|e| durable::is_temporary(&e.file_name().to_string_lossy()))
                .collect();
            assert!(leftovers.is_empty(), "no temporary left: {leftovers:?}");
        }
    }

    /// Only "not found" is gone: a file or folder that cannot be looked at
    /// is never taken for moved.
    #[test]
    fn only_not_found_is_gone() {
        let dir = temp("gone");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("here"), b"x").unwrap();
        assert!(!gone(&dir.join("here")));
        assert!(!gone(&dir));
        assert!(gone(&dir.join("not here")));
        // Under a file (no folder there): not found either way.
        assert!(gone(&dir.join("not here").join("deeper")));
    }

    /// A file another program holds (as a virus scanner does, for a moment)
    /// is left for a later pass: the move is not done, and the journal stays,
    /// until it has moved too.
    #[cfg(windows)]
    #[test]
    fn a_file_held_open_waits_and_the_journal_stays_until_it_moves() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = temp("held");
        let settings = dir.join("settings");
        let (from, to) = (dir.join("old"), dir.join("new"));
        fs::create_dir_all(&from).unwrap();
        for name in ["a", "b", "held"] {
            fs::write(from.join(name), name).unwrap();
        }
        // Nobody else may open it, read or rename it while this is held.
        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(from.join("held"))
            .unwrap();
        begin(&settings, &[(from.clone(), to.clone())]).unwrap();
        let (mover, told) = start(&settings);
        // Its first pass over: the held one waits.
        let s = told.until("the first pass", || {
            let s = mover.status();
            (s.waiting > 0 || s.finished || s.failure.is_some()).then_some(s)
        });
        assert!(!s.finished, "not done while a file is held: {s:?}");
        assert_eq!(s.waiting, 1, "{s:?}");
        assert!(to.join("a").exists() && to.join("b").exists());
        assert!(from.join("held").exists());
        assert_eq!(journal(&settings).len(), 1, "the journal stays");
        drop(held);
        let s = settle(&mover, &told);
        assert!(s.finished, "{s:?}");
        assert_eq!(fs::read(to.join("held")).unwrap(), b"held");
        assert!(gone(&from));
        assert!(journal(&settings).is_empty());
    }

    /// While a move is under way a file is read in either place, and one
    /// removed goes from both: it does not come over afterwards.
    #[test]
    fn a_file_is_read_in_either_place_and_removed_from_both() {
        let dir = temp("either");
        let settings = dir.join("settings");
        let (from, to) = (dir.join("old"), dir.join("new"));
        fs::create_dir_all(&from).unwrap();
        fs::create_dir_all(&to).unwrap();
        fs::write(from.join("old.txt"), b"not moved yet").unwrap();
        fs::write(from.join("gone.txt"), b"stale").unwrap();
        fs::write(to.join("gone.txt"), b"newer").unwrap();
        begin(&settings, &[(from.clone(), to.clone())]).unwrap();
        // By the new place's name and by the old one's.
        assert_eq!(read(&to.join("old.txt")).unwrap(), b"not moved yet");
        assert_eq!(read(&from.join("old.txt")).unwrap(), b"not moved yet");
        assert_eq!(read(&to.join("gone.txt")).unwrap(), b"newer");
        assert_eq!(
            read(&to.join("none.txt")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        remove(&to.join("gone.txt")).unwrap();
        remove(&to.join("none.txt")).unwrap();
        finish(&settings);
        assert_eq!(fs::read(to.join("old.txt")).unwrap(), b"not moved yet");
        assert!(!to.join("gone.txt").exists(), "the stale copy stayed away");
    }

    #[test]
    fn nothing_in_the_journal_starts_nothing() {
        let dir = temp("none");
        assert!(Mover::start(dir.join("settings"), Arc::new(|| {})).is_none());
        // A folder that is not there is not written down.
        begin(
            &dir.join("settings"),
            &[(dir.join("absent"), dir.join("to"))],
        )
        .unwrap();
        assert!(journal(&dir.join("settings")).is_empty());
    }

    /// Chained moves (`A -> B -> C`) resolve all the way to `C` for writes
    /// (`current`) and search backwards (`B`, then `A`) for reads, removals,
    /// and directory listings.
    #[test]
    fn chained_moves_follow_all_hops() {
        let dir = temp("chain");
        let settings = dir.join("settings");
        let (a, b, c) = (dir.join("a"), dir.join("b"), dir.join("c"));
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        fs::create_dir_all(&c).unwrap();
        fs::write(a.join("only_a.txt"), b"from-a").unwrap();
        fs::write(a.join("a_and_b.txt"), b"stale-a").unwrap();
        fs::write(b.join("a_and_b.txt"), b"newer-b").unwrap();
        fs::write(c.join("in_c.txt"), b"in-c").unwrap();

        begin(&settings, &[(a.clone(), b.clone())]).unwrap();
        begin(&settings, &[(b.clone(), c.clone())]).unwrap();

        assert_eq!(current(&a.join("x.txt")), c.join("x.txt"));
        assert_eq!(current(&b.join("x.txt")), c.join("x.txt"));
        assert_eq!(current(&c.join("x.txt")), c.join("x.txt"));

        assert_eq!(locate(&a.join("only_a.txt")), a.join("only_a.txt"));
        assert_eq!(locate(&c.join("only_a.txt")), a.join("only_a.txt"));
        assert_eq!(read(&c.join("only_a.txt")).unwrap(), b"from-a");
        assert_eq!(read(&a.join("only_a.txt")).unwrap(), b"from-a");
        // Newer intermediate copy in B beats older copy in A.
        assert_eq!(locate(&a.join("a_and_b.txt")), b.join("a_and_b.txt"));
        assert_eq!(read(&c.join("a_and_b.txt")).unwrap(), b"newer-b");
        assert_eq!(read(&a.join("in_c.txt")).unwrap(), b"in-c");

        assert_eq!(
            names(&c),
            vec![
                "a_and_b.txt".to_string(),
                "in_c.txt".to_string(),
                "only_a.txt".to_string(),
            ]
        );

        // Removing through any hop removes copies in A, B, and C.
        remove(&c.join("a_and_b.txt")).unwrap();
        assert!(!a.join("a_and_b.txt").exists());
        assert!(!b.join("a_and_b.txt").exists());
        assert!(!c.join("a_and_b.txt").exists());

        // Chronological order: if `B -> C` happened BEFORE `A -> B`, then
        // `A/f` moved into `B/f` (now live there), while `B/f` moved to `C/f`.
        let chronological = vec![(b.clone(), c.clone()), (a.clone(), b.clone())];
        assert_eq!(resolve_current(&a.join("f"), &chronological), b.join("f"));
        assert_eq!(resolve_current(&b.join("f"), &chronological), c.join("f"));
        assert_eq!(
            resolve_old_places(&a.join("f"), &chronological),
            vec![a.join("f")]
        );
        assert_eq!(
            resolve_old_places(&c.join("f"), &chronological),
            vec![b.join("f")]
        );
    }

    /// Cyclic or prefix-nested move histories always terminate cleanly and
    /// resolve chronologically to the live destination in both
    /// `resolve_current` and `resolve_old_places`.
    #[test]
    fn move_resolution_guards_against_cycles_and_self_prefixes() {
        let a = PathBuf::from("/root/a");
        let b = PathBuf::from("/root/b");
        let c = PathBuf::from("/root/c");

        // Round-trip: A -> B -> A; BOTH A/x and B/x resolve to live destination A/x.
        let two_cycle = vec![(a.clone(), b.clone()), (b.clone(), a.clone())];
        assert_eq!(resolve_current(&a.join("x"), &two_cycle), a.join("x"));
        assert_eq!(resolve_current(&b.join("x"), &two_cycle), a.join("x"));
        assert_eq!(
            resolve_old_places(&a.join("x"), &two_cycle),
            vec![b.join("x")]
        );
        assert_eq!(
            resolve_old_places(&b.join("x"), &two_cycle),
            vec![b.join("x")]
        );

        // 3-cycle: A -> B -> C -> A; live destination is A/x, predecessors C/x then B/x.
        let three_cycle = vec![
            (a.clone(), b.clone()),
            (b.clone(), c.clone()),
            (c.clone(), a.clone()),
        ];
        assert_eq!(resolve_current(&a.join("x"), &three_cycle), a.join("x"));
        assert_eq!(resolve_current(&b.join("x"), &three_cycle), a.join("x"));
        assert_eq!(resolve_current(&c.join("x"), &three_cycle), a.join("x"));
        let olds = resolve_old_places(&a.join("x"), &three_cycle);
        assert_eq!(olds, vec![c.join("x"), b.join("x")]);

        // Self-nested prefix: A -> A/sub (would grow forever without per-edge guard,
        // and paths already under A/sub must stay under A/sub).
        let sub = a.join("sub");
        let nested_fwd = vec![(a.clone(), sub.clone())];
        assert_eq!(resolve_current(&a.join("x"), &nested_fwd), sub.join("x"));
        assert_eq!(resolve_current(&sub.join("x"), &nested_fwd), sub.join("x"));
        assert_eq!(
            resolve_old_places(&sub.join("x"), &nested_fwd),
            vec![a.join("x")]
        );

        let nested_rev = vec![(sub.clone(), a.clone())];
        assert_eq!(resolve_current(&sub.join("x"), &nested_rev), a.join("x"));
        assert_eq!(
            resolve_old_places(&a.join("x"), &nested_rev),
            vec![sub.join("x")]
        );
    }

    /// Re-registering an earlier move (`A -> B`, `B -> A`, `A -> B`) in one
    /// session promotes `(A, B)` to the end so `current()` resolves to `B`.
    #[test]
    fn re_registering_a_move_updates_its_chronological_position() {
        let dir = jodel_testkit::TempDir::new("mover-re-register");
        let a = dir.join("a");
        let b = dir.join("b");
        register(&a, &b);
        assert_eq!(current(&a.join("f")), b.join("f"));
        register(&b, &a);
        assert_eq!(current(&a.join("f")), a.join("f"));
        assert_eq!(current(&b.join("f")), a.join("f"));
        register(&a, &b);
        assert_eq!(current(&a.join("f")), b.join("f"));
        assert_eq!(current(&b.join("f")), b.join("f"));
    }

    /// `mover::begin` removes `old/songs/status-cache.bin` before enumeration
    /// so the old folder still empties cleanly and never clobbers a newer cache
    /// written into the destination.
    #[test]
    fn begin_deletes_old_status_cache_and_empties_source_folder() {
        let dir = temp("status-cache");
        let settings = dir.join("settings");
        let (from, to) = (dir.join("old"), dir.join("new"));
        let old_songs = Data(from.clone()).songs();
        let new_songs = Data(to.clone()).songs();
        fs::create_dir_all(&old_songs).unwrap();
        fs::write(
            old_songs.join(crate::store::song::STATUS_CACHE),
            b"old-hint",
        )
        .unwrap();
        fs::write(old_songs.join(crate::store::song::INDEX), b"idx").unwrap();

        begin(&settings, &[(from.clone(), to.clone())]).unwrap();
        assert!(
            !old_songs.join(crate::store::song::STATUS_CACHE).exists(),
            "old status-cache.bin deleted before enumeration"
        );

        // Simulate App writing a fresh status cache into `current`.
        let dest_cache = current(&old_songs.join(crate::store::song::STATUS_CACHE));
        assert_eq!(dest_cache, new_songs.join(crate::store::song::STATUS_CACHE));
        durable::create_dir_all(&new_songs).unwrap();
        durable::write_atomic(&dest_cache, b"fresh-hint").unwrap();

        finish(&settings);
        assert!(!from.exists(), "old folder emptied and pruned");
        assert_eq!(fs::read(&dest_cache).unwrap(), b"fresh-hint");
        assert_eq!(
            fs::read(new_songs.join(crate::store::song::INDEX)).unwrap(),
            b"idx"
        );
    }
}
