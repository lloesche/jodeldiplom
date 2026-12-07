//! A piece written whole or not at all, and read only whole.
//!
//! The protocol ([`Staging`]):
//!
//! 1. [`begin`]: the inputs' views the piece is made from are taken down
//!    as they were read. A crash: nothing written.
//! 2. [`Staging::write`]: each output through `durable` under a name of
//!    its own, `<stem>.<hash>.<ext>` (the first 16 hex figures of its
//!    bytes' XXH3-128), never over a committed one. A crash: new files no
//!    manifest names; readers see the piece as it was.
//! 3. [`Staging::publish`]: the manifest written last, atomically (temp,
//!    fsync, rename, the folder's fsync): the commit. A crash before the
//!    rename: the piece as it was; after it: the new one, its outputs
//!    durable already.
//! 4. [`tidy`]: the outputs the old manifest named and the new one does
//!    not removed. A crash: leftovers.
//!
//! Leftovers (outputs no manifest names, a day old) go with [`sweep`]. A
//! reader ([`read`]) trusts a piece only through its manifest, each of its
//! outputs' length and hash checked (once a run while the file's length
//! and time stay).

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use super::manifest::{self, Manifest, OutputStamp, DIR};
use super::view::{Digest, Hash};
use super::{Output, Outputs, Piece, PieceId};
use crate::store::mover;

/// The manifest of the piece `id` in the song's folder `song`.
pub fn manifest_path(song: &Path, id: PieceId) -> PathBuf {
    song.join(DIR).join(format!("{}.txt", id.0))
}

/// A piece's manifest as found on disk, its outputs not checked.
#[derive(Debug)]
pub enum Found {
    /// There is none.
    NotFound,
    /// It is there, and this player reads it.
    Parsed(Manifest),
    /// It is there, of a newer version: hands off (a newer player's).
    Newer,
    /// It is there but not whole (cut off, changed, not text): taken as
    /// none, and moved aside (`<piece>.txt.damaged`) by the next commit.
    Damaged,
    /// It could not be read now (held by another, say).
    Failed(io::Error),
}

impl Found {
    /// Whether it is there and read.
    pub fn is_parsed(&self) -> bool {
        matches!(self, Found::Parsed(_))
    }
}

/// The manifest of `id` in `song` as found on disk.
pub fn found(song: &Path, id: PieceId) -> Found {
    match mover::read(&manifest_path(song, id)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Found::NotFound,
        Err(e) => Found::Failed(e),
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            match Manifest::from_text(&text).filter(|m| m.piece == id.0) {
                Some(m) => Found::Parsed(m),
                None if manifest::is_newer(&text) => Found::Newer,
                None => Found::Damaged,
            }
        }
    }
}

/// What a manifest this player does not read is, as an error: left as it
/// is, nothing made again over it.
fn not_ours() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "a newer player's manifest: left as it is",
    )
}

/// Whether the piece `id` of the song's folder `song` has no manifest to
/// keep to (none there, or a damaged one): what may be taken over or made
/// anew. A newer player's manifest keeps its piece as it is; one not read
/// now is an error.
pub fn absent(song: &Path, id: PieceId) -> io::Result<bool> {
    match found(song, id) {
        Found::NotFound | Found::Damaged => Ok(true),
        Found::Parsed(_) | Found::Newer => Ok(false),
        Found::Failed(e) => Err(e),
    }
}

/// The committed piece `id` of the song's folder `song`: its manifest,
/// where every output it names is there whole (its length and hash). None
/// where there is none, or an output is not whole; an error where a file
/// could not be read now, or the manifest is not one this player reads
/// (nothing is to be made again for either).
pub fn read(song: &Path, id: PieceId) -> io::Result<Option<Manifest>> {
    let m = match found(song, id) {
        Found::Parsed(m) => m,
        Found::NotFound | Found::Damaged => return Ok(None),
        Found::Newer => return Err(not_ours()),
        Found::Failed(e) => return Err(e),
    };
    for o in &m.outputs {
        if !verified(&song.join(&o.name), o.hash, o.bytes)? {
            return Ok(None);
        }
    }
    Ok(Some(m))
}

/// A file's hash as checked, with its length and time then.
type Checked = HashMap<PathBuf, (u64, SystemTime, Hash)>;

/// The hashes checked this run, by file.
static CHECKED: Mutex<Option<Checked>> = Mutex::new(None);

/// Whether the file `path` names (wherever it is now) is `bytes` long and
/// hashes to `hash`: not where it is not there; an error where it could not
/// be read now.
fn verified(path: &Path, hash: Hash, bytes: u64) -> io::Result<bool> {
    Ok(hashed(path, Some(bytes))?.is_some_and(|(_, h)| h == hash))
}

/// The length and hash of the file `path` names (wherever it is now),
/// taken once a run while its length and time stay; none where it is not
/// there (or, `bytes` given, not that long: not read); an error where it
/// could not be read now.
fn hashed(path: &Path, bytes: Option<u64>) -> io::Result<Option<(u64, Hash)>> {
    let at = mover::locate(path);
    let meta = match std::fs::metadata(&at) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        meta => meta?,
    };
    let len = meta.len();
    if bytes.is_some_and(|b| b != len) {
        return Ok(None);
    }
    let time = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    {
        let checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(was, when, h)) = checked.as_ref().and_then(|c| c.get(&at)) {
            if (was, when) == (len, time) {
                return Ok(Some((len, h)));
            }
        }
    }
    let h = Hash::of(&std::fs::read(&at)?);
    remember(at, len, time, h);
    Ok(Some((len, h)))
}

/// Notes the hash `h` of the file at `at`, `len` long, of `time`.
fn remember(at: PathBuf, len: u64, time: SystemTime, h: Hash) {
    let mut checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
    checked
        .get_or_insert_with(HashMap::new)
        .insert(at, (len, time, h));
}

/// Marks the file `path` names (wherever it is now) as written now: an
/// output already there whole, taken again, is no leftover for the sweep.
#[expect(
    clippy::disallowed_methods,
    reason = "an output taken again marked new: its modified time only, no bytes written"
)]
fn touch(path: &Path) -> io::Result<()> {
    let at = mover::locate(path);
    let file = std::fs::OpenOptions::new().write(true).open(&at)?;
    let now = SystemTime::now();
    file.set_modified(now)?;
    // Its hash stays: noted with its new time, so it is not read again.
    let hash = {
        let checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
        checked
            .as_ref()
            .and_then(|c| c.get(&at))
            .map(|&(len, _, h)| (len, h))
    };
    if let (Some((len, h)), Ok(time)) = (hash, file.metadata().and_then(|m| m.modified())) {
        remember(at, len, time, h);
    }
    Ok(())
}

/// Marks the file at `path` (wherever it is now) as written now: a file
/// about to take a piece's name (a stems file kept before manifests,
/// renamed to its hash's) is never an old leftover of the sweep's.
pub fn mark_new(path: &Path) -> io::Result<()> {
    touch(path)
}

/// A piece being written: its song's folder, the piece, the inputs' views
/// it is made from, its outputs so far.
#[derive(Debug)]
pub struct Staging {
    song: PathBuf,
    piece: Piece,
    digests: Vec<Option<Digest>>,
    outputs: Vec<OutputStamp>,
    adopted: Option<String>,
}

/// `piece` of the song's folder `song` to be made from its inputs' views
/// `digests` (each input's, in its order, as [`super::check::digests`]
/// gives them; none: absent).
pub fn begin(song: &Path, piece: &Piece, digests: &[Option<Digest>]) -> Staging {
    assert_eq!(
        digests.len(),
        piece.inputs.len(),
        "{}: a fingerprint for each input",
        piece.id.0
    );
    Staging {
        song: song.to_path_buf(),
        piece: *piece,
        digests: digests.to_vec(),
        outputs: Vec::new(),
        adopted: None,
    }
}

impl Staging {
    /// Writes `bytes` as the output `output` (named by their hash), where
    /// it goes now while the data folder moves; its path. One there whole
    /// already is taken again, marked new.
    pub fn write(&mut self, output: &Output, bytes: &[u8]) -> io::Result<PathBuf> {
        let hash = Hash::of(bytes);
        let name = output.name(hash);
        let path = self.song.join(&name);
        if verified(&path, hash, bytes.len() as u64)? {
            touch(&path)?;
        } else {
            let to = mover::current(&path);
            if let Some(dir) = to.parent() {
                durable::create_dir_all(dir)?;
            }
            durable::write_atomic(&to, bytes)?;
        }
        self.outputs.retain(|o| o.name != name);
        self.outputs.push(OutputStamp {
            name,
            hash,
            bytes: bytes.len() as u64,
        });
        Ok(path)
    }

    /// Takes the file `name` (relative to the song's folder, wherever it is
    /// now while the data folder moves) as an output as it is: a member of
    /// a set its build wrote itself (a picture drawn), or a file kept
    /// before manifests; marked new. False where it is not there.
    pub fn take(&mut self, name: &str) -> io::Result<bool> {
        self.take_with(name, None)
    }

    /// [`Staging::take`], the hash read where it is not given.
    fn take_with(&mut self, name: &str, hash: Option<Hash>) -> io::Result<bool> {
        let path = self.song.join(name);
        let at = mover::locate(&path);
        let (bytes, hash) = match hash {
            Some(hash) => match std::fs::metadata(&at) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
                meta => {
                    let meta = meta?;
                    remember(at, meta.len(), meta.modified()?, hash);
                    (meta.len(), hash)
                }
            },
            None => match hashed(&path, None)? {
                Some(read) => read,
                None => return Ok(false),
            },
        };
        touch(&path)?;
        self.outputs.retain(|o| o.name != name);
        self.outputs.push(OutputStamp {
            name: name.to_owned(),
            hash,
            bytes,
        });
        Ok(true)
    }

    /// Takes the file `name` (relative to the song's folder) as an output,
    /// its hash `hash` taken by the caller as it wrote it ([`Hash::of_file`]:
    /// a stems file is not read again); marked new. False where it is not
    /// there.
    pub fn take_hashed(&mut self, name: &str, hash: Hash) -> io::Result<bool> {
        self.take_with(name, Some(hash))
    }

    /// Whether it holds no output yet.
    pub fn is_empty(&self) -> bool {
        self.outputs.is_empty()
    }

    /// Marks the piece as taken over from the files kept before manifests,
    /// as `how` says.
    pub fn adopted(&mut self, how: &str) {
        self.adopted = Some(how.to_owned());
    }

    /// Writes the manifest (step 3, the commit): the new one, and the one
    /// before it where there was one. Never over a manifest this player
    /// does not read, nor one not read now (an error: left as it is).
    pub fn publish(self) -> io::Result<(Manifest, Option<Manifest>)> {
        let old = match found(&self.song, self.piece.id) {
            Found::Parsed(m) => Some(m),
            Found::NotFound => None,
            Found::Damaged => {
                set_aside(&self.song, self.piece.id)?;
                None
            }
            Found::Newer => return Err(not_ours()),
            Found::Failed(e) => return Err(e),
        };
        let new = Manifest::of(&self.piece, &self.digests, self.outputs, self.adopted);
        let file = mover::current(&manifest_path(&self.song, self.piece.id));
        if let Some(dir) = file.parent() {
            durable::create_dir_all(dir)?;
        }
        durable::write_atomic(&file, new.to_text().as_bytes())?;
        Ok((new, old))
    }

    /// Commits it ([`Staging::publish`], then [`tidy`]): the manifest
    /// committed.
    pub fn commit(self) -> io::Result<Manifest> {
        let song = self.song.clone();
        let (new, old) = self.publish()?;
        if let Some(old) = &old {
            tidy(&song, old, &new);
        }
        Ok(new)
    }
}

/// The suffix a damaged manifest is kept under, set aside.
pub const DAMAGED: &str = ".damaged";

/// Moves the damaged manifest of `id` in `song` aside (`<piece>.txt` and
/// [`DAMAGED`]), said in the trace: what it named is taken over or made
/// anew, never read through it.
fn set_aside(song: &Path, id: PieceId) -> io::Result<()> {
    let from = mover::current(&manifest_path(song, id));
    let mut to = from.clone().into_os_string();
    to.push(DAMAGED);
    durable::rename_durable(&from, Path::new(&to))?;
    crate::trace::note(format_args!(
        "pieces: {}: {}'s manifest is damaged: set aside",
        song.display(),
        id.0
    ));
    Ok(())
}

/// Removes, from the song's folder `song`, the outputs `old` named and
/// `new` does not (step 4).
pub fn tidy(song: &Path, old: &Manifest, new: &Manifest) {
    for gone in (old.outputs.iter()).filter(|o| new.outputs.iter().all(|n| n.name != o.name)) {
        let _ = mover::remove(&song.join(&gone.name));
    }
}

/// Forgets the piece `id` of the song's folder `song`: its manifest first
/// (gone for good: no reader trusts it after), then its outputs.
pub fn remove(song: &Path, id: PieceId) -> io::Result<()> {
    let old = match found(song, id) {
        Found::Parsed(m) => Some(m),
        Found::Failed(e) => return Err(e),
        // A newer player's: left as it is, with all it names.
        Found::Newer => return Ok(()),
        Found::NotFound | Found::Damaged => None,
    };
    mover::remove_durable(&manifest_path(song, id))?;
    for o in old.iter().flat_map(|m| &m.outputs) {
        let _ = mover::remove(&song.join(&o.name));
    }
    Ok(())
}

/// Whether a file's name in a folder is one of a piece's outputs.
type Names = Box<dyn Fn(&str) -> bool>;

/// Whether the manifest of `id` in `song`, as found now, lets the file
/// `name` (relative to the song's folder) go: there is none (and its names
/// are a fixed output's, hash-shaped: not a `set`'s, whose files may be
/// another's, kept before manifests), or it does not name it. A manifest
/// not read (newer, not whole, held) lets nothing go.
fn unnamed(song: &Path, id: PieceId, name: &str, set: bool) -> bool {
    match found(song, id) {
        Found::NotFound => !set,
        Found::Parsed(m) => m.outputs.iter().all(|o| o.name != name),
        Found::Newer | Found::Damaged | Found::Failed(_) => false,
    }
}

/// Removes from the song's folder `song` every output of a committed piece
/// of `pieces` that no manifest names and that is older than `older_than`
/// (a crash's leftovers: none is ever read), its manifest read again just
/// before each; a piece whose manifest is not read leaves all its files
/// alone, and so does a set with no manifest. How many went.
pub fn sweep(song: &Path, pieces: &[Piece], older_than: Duration) -> usize {
    let mut count = 0;
    let now = SystemTime::now();
    for piece in pieces.iter().filter(|p| p.committed) {
        match found(song, piece.id) {
            Found::Newer | Found::Damaged => {
                crate::trace::note(format_args!(
                    "pieces: {}: {}'s manifest is a newer player's or damaged: its files left",
                    song.display(),
                    piece.id.0
                ));
                continue;
            }
            Found::Failed(e) => {
                crate::trace::note(format_args!(
                    "pieces: {}: {}'s manifest not read ({e}): its files left",
                    song.display(),
                    piece.id.0
                ));
                continue;
            }
            // A set's files are no leftovers until its manifest says
            // which are its own (pictures drawn before manifests stay).
            Found::NotFound if matches!(piece.outputs, Outputs::Set { .. }) => continue,
            Found::NotFound | Found::Parsed(_) => {}
        }
        // Each folder its outputs are in, and whether a name there is one.
        let places: Vec<(&str, Names)> = match piece.outputs {
            Outputs::Files(files) => (files.iter())
                .map(|o| {
                    let o = *o;
                    let names: Names = Box::new(move |n| o.names(n));
                    (o.dir, names)
                })
                .collect(),
            Outputs::Set { dir, ext } => {
                let suffix = format!(".{ext}");
                // A name of a set of a longer ending in the same folder
                // (`.sharp.splats` beside `.splats`) is that set's alone.
                let longer: Vec<String> = (super::registry::PIECES.iter())
                    .filter_map(|p| match p.outputs {
                        Outputs::Set { dir: d, ext: e } if d == dir && e.ends_with(&suffix) => {
                            Some(format!(".{e}"))
                        }
                        _ => None,
                    })
                    .collect();
                let ours = move |n: &str| {
                    n.ends_with(&suffix) && !longer.iter().any(|l| n.ends_with(l.as_str()))
                };
                vec![(dir, Box::new(ours) as Names)]
            }
        };
        let set = matches!(piece.outputs, Outputs::Set { .. });
        for (dir, ours) in places {
            let entries = std::fs::read_dir(song.join(dir))
                .into_iter()
                .flatten()
                .flatten();
            for entry in entries {
                let file = entry.file_name().to_string_lossy().into_owned();
                let name = match dir {
                    "" => file.clone(),
                    dir => format!("{dir}/{file}"),
                };
                let old = (entry.metadata().and_then(|m| m.modified()))
                    .is_ok_and(|t| now.duration_since(t).unwrap_or_default() >= older_than);
                if ours(&file)
                    && old
                    && entry.file_type().is_ok_and(|t| t.is_file())
                    && unnamed(song, piece.id, &name, set)
                    && std::fs::remove_file(entry.path()).is_ok()
                {
                    count += 1;
                }
            }
        }
    }
    count
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: a damaged output and manifests of other kinds written in place, files aged"
)]
mod tests {
    use super::super::registry::{PIECES, STORY_PLAN};
    use super::*;

    const DAY: Duration = Duration::from_secs(24 * 3600);

    fn story() -> Piece {
        *super::super::find(&PIECES, STORY_PLAN).unwrap()
    }

    fn output() -> Output {
        Output::file("story", "txt")
    }

    fn digests(n: u8) -> Vec<Option<Digest>> {
        (story().inputs.iter())
            .map(|_| Some(Digest::Xxh3(Hash::of(&[n]))))
            .collect()
    }

    fn commit(song: &Path, bytes: &[u8]) -> Manifest {
        let mut s = begin(song, &story(), &digests(bytes[0]));
        s.write(&output(), bytes).unwrap();
        s.commit().unwrap()
    }

    /// The file `path` made `age` old.
    fn age(path: &Path, age: Duration) {
        let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(SystemTime::now() - age).unwrap();
    }

    fn read_now(song: &Path) -> Option<Manifest> {
        read(song, STORY_PLAN).unwrap()
    }

    /// A crash at each step leaves the piece as it was or as it is now,
    /// never a mix: before the manifest, the old piece read; after it,
    /// the new; the old output left over until swept.
    #[test]
    fn commit_crash_at_each_step_leaves_old_or_new() {
        let dir = jodel_testkit::TempDir::new("pieces-commit");
        let song = dir.to_path_buf();
        let old = commit(&song, b"old plan");
        assert_eq!(read_now(&song), Some(old.clone()));
        // Step 1 done, nothing written.
        drop(begin(&song, &story(), &digests(1)));
        assert_eq!(read_now(&song), Some(old.clone()));
        // Step 2: the output written, no manifest.
        let mut s = begin(&song, &story(), &digests(2));
        s.write(&output(), b"new plan").unwrap();
        drop(s);
        assert_eq!(read_now(&song), Some(old.clone()));
        // Step 3: the manifest, not tidied.
        let mut s = begin(&song, &story(), &digests(2));
        s.write(&output(), b"new plan").unwrap();
        let (new, before) = s.publish().unwrap();
        assert_eq!(before, Some(old.clone()));
        assert_eq!(read_now(&song), Some(new.clone()));
        let old_file = song.join(&old.outputs[0].name);
        assert!(old_file.is_file(), "a leftover");
        // The sweep takes the leftover only once it is old enough.
        assert_eq!(sweep(&song, &PIECES, Duration::from_secs(3600)), 0);
        assert_eq!(sweep(&song, &PIECES, Duration::ZERO), 1);
        assert!(!old_file.exists());
        assert_eq!(read_now(&song), Some(new));
    }

    /// An output whose bytes are not what the manifest says (damaged,
    /// changed by hand) leaves the piece not there.
    #[test]
    fn output_hash_mismatch_makes_the_piece_missing() {
        let dir = jodel_testkit::TempDir::new("pieces-damaged");
        let song = dir.to_path_buf();
        let m = commit(&song, b"a plan");
        let file = song.join(&m.outputs[0].name);
        std::fs::write(&file, b"a plon").unwrap();
        // Another time, so the hash is taken again.
        age(&file, Duration::from_secs(5));
        assert_eq!(read_now(&song), None);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(read_now(&song), None);
    }

    /// The sweep takes only outputs no manifest names: not the committed
    /// one, not a side file, not another file of the song's.
    #[test]
    fn sweep_removes_only_unnamed_leftovers() {
        let dir = jodel_testkit::TempDir::new("pieces-sweep");
        let song = dir.to_path_buf();
        let m = commit(&song, b"a plan");
        for name in [
            "story.0123456789abcdef.txt",
            "story.model.txt",
            "story.txt",
            "lyrics.lrc",
            "story.0123.txt",
        ] {
            durable::write_atomic(&song.join(name), b"x").unwrap();
        }
        assert_eq!(sweep(&song, &PIECES, Duration::ZERO), 1);
        assert!(!song.join("story.0123456789abcdef.txt").exists());
        for kept in [
            m.outputs[0].name.as_str(),
            "story.model.txt",
            "story.txt",
            "lyrics.lrc",
            "story.0123.txt",
        ] {
            assert!(song.join(kept).is_file(), "{kept}");
        }
        // Forgotten: the manifest, then the outputs.
        remove(&song, STORY_PLAN).unwrap();
        assert_eq!(read_now(&song), None);
        assert!(!song.join(&m.outputs[0].name).exists());
    }

    /// A manifest this player does not read (a newer version's, or one not
    /// whole) leaves every file of its piece to the sweep alone, a day old
    /// or not; so does one that cannot be read now.
    #[test]
    fn sweep_leaves_a_piece_whose_manifest_it_does_not_read() {
        let dir = jodel_testkit::TempDir::new("pieces-sweep-newer");
        let song = dir.to_path_buf();
        let m = commit(&song, b"a plan");
        let kept = song.join(&m.outputs[0].name);
        age(&kept, DAY * 2);
        let manifest = manifest_path(&song, STORY_PLAN);
        let text = std::fs::read_to_string(&manifest).unwrap();
        let newer = text.replace("jodeldiplom-piece 1", "jodeldiplom-piece 2");
        std::fs::write(&manifest, newer).unwrap();
        assert!(matches!(found(&song, STORY_PLAN), Found::Newer));
        assert!(
            read(&song, STORY_PLAN).is_err(),
            "not one this player reads"
        );
        let mut over = begin(&song, &story(), &digests(3));
        over.write(&output(), b"another plan").unwrap();
        assert!(over.commit().is_err(), "never written over");
        assert!(std::fs::read_to_string(&manifest)
            .unwrap()
            .starts_with("jodeldiplom-piece 2"));
        assert_eq!(sweep(&song, &PIECES, DAY), 0);
        assert!(kept.is_file());
        std::fs::write(&manifest, [0xff, 0xfe, 0x00]).unwrap();
        assert_eq!(sweep(&song, &PIECES, DAY), 0);
        assert!(kept.is_file());
        // A manifest that is a folder: not read now (an error, not none).
        std::fs::remove_file(&manifest).unwrap();
        std::fs::create_dir_all(&manifest).unwrap();
        assert!(matches!(found(&song, STORY_PLAN), Found::Failed(_)));
        assert!(read(&song, STORY_PLAN).is_err(), "not read now");
        assert_eq!(sweep(&song, &PIECES, DAY), 0);
        assert!(kept.is_file());
    }

    /// The first start after an upgrade: every file a song's pieces were
    /// kept in before manifests (a day old and more, no manifest at all) is
    /// left by the sweep; none is a leftover.
    #[test]
    fn pre_manifest_files_survive_the_first_sweep() {
        let dir = jodel_testkit::TempDir::new("pieces-sweep-first");
        let song = dir.to_path_buf();
        let files = [
            "stems.bin",
            "beats.txt",
            "beats.wave",
            "stems.outlines.txt",
            "lyrics.lrc",
            "lyrics.none",
            "lyrics.timed.lrc",
            "lyrics.edited.lrc",
            "story.txt",
            "story.model.txt",
            "shine.txt",
            "loudness.txt",
            "scenes/scenes.txt",
            "scenes/seeds.txt",
            "scenes/scene-00-0123456789abcdef.png",
            "scenes/scene-00-0123456789abcdef.parts",
        ];
        for name in files {
            let path = song.join(name);
            durable::create_dir_all(path.parent().unwrap()).unwrap();
            durable::write_atomic(&path, b"kept before manifests").unwrap();
            age(&path, DAY * 30);
        }
        assert_eq!(sweep(&song, &PIECES, DAY), 0);
        for name in files {
            assert!(song.join(name).is_file(), "{name}");
        }
    }

    /// An output a commit takes again (there whole already, a day old) is
    /// marked new, so the sweep does not take it from under the commit.
    #[test]
    fn an_output_taken_again_is_no_leftover() {
        let dir = jodel_testkit::TempDir::new("pieces-reuse");
        let song = dir.to_path_buf();
        commit(&song, b"first");
        let mut s = begin(&song, &story(), &digests(2));
        let path = s.write(&output(), b"second").unwrap();
        drop(s);
        age(&path, DAY * 2);
        let mut s = begin(&song, &story(), &digests(2));
        s.write(&output(), b"second").unwrap();
        assert_eq!(sweep(&song, &PIECES, DAY), 0, "taken again: new");
        s.commit().unwrap();
        let name = output().name(Hash::of(b"second"));
        assert_eq!(read_now(&song).unwrap().outputs[0].name, name);
        assert!(path.is_file());
    }

    /// Outputs in a folder of the song's, and a set's (once its manifest is
    /// read), are swept there.
    #[test]
    fn sweep_looks_in_the_outputs_folders() {
        let dir = jodel_testkit::TempDir::new("pieces-sweep-dirs");
        let song = dir.to_path_buf();
        let spans = Output {
            dir: "scenes",
            stem: "scenes",
            ext: "txt",
        };
        let mut pieces = vec![story()];
        pieces[0].outputs = Outputs::Files(&[Output {
            dir: "scenes",
            stem: "scenes",
            ext: "txt",
        }]);
        let mut set = story();
        set.id = PieceId("pictures");
        set.outputs = Outputs::Set {
            dir: "scenes",
            ext: "png",
        };
        pieces.push(set);
        let mut s = begin(&song, &pieces[0], &digests(1));
        let kept = s.write(&spans, b"spans").unwrap();
        s.commit().unwrap();
        let scenes = song.join("scenes");
        for name in ["scenes.0123456789abcdef.txt", "scene-00-x.png", "seeds.txt"] {
            durable::write_atomic(&scenes.join(name), b"x").unwrap();
        }
        // No manifest for the set: its folder's pictures are not its
        // leftovers (drawn before manifests); the fixed output's are.
        assert_eq!(sweep(&song, &pieces, Duration::ZERO), 1);
        assert!(kept.is_file() && scenes.join("seeds.txt").is_file());
        assert!(scenes.join("scene-00-x.png").is_file());
        assert!(!scenes.join("scenes.0123456789abcdef.txt").exists());
        // The set's manifest read: what it does not name goes.
        let named = OutputStamp {
            name: "scenes/scene-01-y.png".into(),
            hash: Hash::of(b"y"),
            bytes: 1,
        };
        durable::write_atomic(&scenes.join("scene-01-y.png"), b"y").unwrap();
        let m = Manifest::of(&pieces[1], &digests(1), vec![named], None);
        let file = manifest_path(&song, pieces[1].id);
        durable::write_atomic(&file, m.to_text().as_bytes()).unwrap();
        assert_eq!(sweep(&song, &pieces, Duration::ZERO), 1);
        assert!(!scenes.join("scene-00-x.png").exists());
        assert!(scenes.join("scene-01-y.png").is_file());
        // With no manifest at all, a fixed output's hash-shaped name is a
        // leftover; other names are not.
        let bare = jodel_testkit::TempDir::new("pieces-sweep-bare");
        for name in ["story.0123456789abcdef.txt", "story.txt"] {
            durable::write_atomic(&bare.join(name), b"x").unwrap();
        }
        assert_eq!(sweep(&bare, &PIECES, Duration::ZERO), 1);
        assert!(bare.join("story.txt").is_file());
    }

    /// Flash3D's Gaussians' set (`.splats`) never sweeps SHARP's
    /// (`.sharp.splats`, research mode's): a name is the set's of the
    /// longest ending it has. Research mode off, its piece is not among
    /// those swept (its manifest never looked for).
    #[test]
    fn a_set_of_a_longer_ending_keeps_its_own_files() {
        use super::super::registry::{in_use_with, piece, SCENE_SHARP, SCENE_SPLATS};
        let dir = jodel_testkit::TempDir::new("pieces-sweep-sharp");
        let song = dir.to_path_buf();
        let scenes = song.join("scenes");
        let names = [
            "00.splats",
            "00.sharp.splats",
            "01.splats",
            "01.sharp.splats",
        ];
        for name in names {
            durable::write_atomic(&scenes.join(name), b"x").unwrap();
        }
        // Each set's manifest names its first picture's file alone.
        for (id, name) in [
            (SCENE_SPLATS, "00.splats"),
            (SCENE_SHARP, "00.sharp.splats"),
        ] {
            let set = piece(id);
            let named = OutputStamp {
                name: format!("scenes/{name}"),
                hash: Hash::of(b"x"),
                bytes: 1,
            };
            let digests: Vec<_> = (set.inputs.iter())
                .map(|_| Some(Digest::Xxh3(Hash::of(&[1]))))
                .collect();
            let m = Manifest::of(set, &digests, vec![named], None);
            durable::write_atomic(&manifest_path(&song, id), m.to_text().as_bytes()).unwrap();
        }
        // Off: Flash3D's leftover alone goes, SHARP's are left.
        let off = in_use_with(false);
        assert!(off.iter().all(|p| p.id != SCENE_SHARP));
        assert_eq!(in_use_with(true).len(), PIECES.len());
        assert_eq!(sweep(&song, &off, Duration::ZERO), 1);
        assert!(!scenes.join("01.splats").exists());
        for kept in ["00.splats", "00.sharp.splats", "01.sharp.splats"] {
            assert!(scenes.join(kept).is_file(), "{kept}");
        }
        // On: SHARP's own leftover goes, by its own manifest.
        assert_eq!(sweep(&song, &PIECES, Duration::ZERO), 1);
        assert!(!scenes.join("01.sharp.splats").exists());
        assert!(scenes.join("00.splats").is_file() && scenes.join("00.sharp.splats").is_file());
    }
}
