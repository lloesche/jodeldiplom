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

use super::manifest::{InputStamp, Manifest, OutputStamp, DIR};
use super::view::{Digest, Hash};
use super::{Outputs, Piece, PieceId};
use crate::store::mover;

/// The manifest of the piece `id` in the song's folder `song`.
pub fn manifest_path(song: &Path, id: PieceId) -> PathBuf {
    song.join(DIR).join(format!("{}.txt", id.0))
}

/// The manifest of `id` in `song` as it is on disk, its outputs not
/// checked.
fn read_raw(song: &Path, id: PieceId) -> Option<Manifest> {
    let text = String::from_utf8(mover::read(&manifest_path(song, id)).ok()?).ok()?;
    Manifest::from_text(&text).filter(|m| m.piece == id.0)
}

/// The committed piece `id` of the song's folder `song`: its manifest,
/// where every output it names is there whole (its length and hash).
pub fn read(song: &Path, id: PieceId) -> Option<Manifest> {
    let m = read_raw(song, id)?;
    (m.outputs.iter())
        .all(|o| verified(&song.join(&o.name), o.hash, o.bytes))
        .then_some(m)
}

/// A file's hash as checked, with its length and time then.
type Checked = HashMap<PathBuf, (u64, SystemTime, Hash)>;

/// The hashes checked this run, by file.
static CHECKED: Mutex<Option<Checked>> = Mutex::new(None);

/// Whether the file `path` names (wherever it is now) is `bytes` long and
/// hashes to `hash`.
fn verified(path: &Path, hash: Hash, bytes: u64) -> bool {
    let at = mover::locate(path);
    let Ok(meta) = std::fs::metadata(&at) else {
        return false;
    };
    if meta.len() != bytes {
        return false;
    }
    let time = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    let mut checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
    let checked = checked.get_or_insert_with(HashMap::new);
    if let Some(&(len, when, h)) = checked.get(&at) {
        if (len, when) == (bytes, time) {
            return h == hash;
        }
    }
    let Ok(read) = std::fs::read(&at) else {
        return false;
    };
    let h = Hash::of(&read);
    checked.insert(at, (bytes, time, h));
    h == hash
}

/// A piece being written: its song's folder, the piece, the inputs it is
/// made from, its outputs so far.
#[derive(Debug)]
pub struct Staging {
    song: PathBuf,
    piece: Piece,
    inputs: Vec<InputStamp>,
    outputs: Vec<OutputStamp>,
    adopted: Option<String>,
}

/// `piece` of the song's folder `song` to be made from its inputs' views
/// `digests` (each input's, in its order; none: absent).
pub fn begin(song: &Path, piece: &Piece, digests: &[Option<Digest>]) -> Staging {
    let inputs = (piece.inputs.iter().zip(digests))
        .filter_map(|(input, digest)| {
            Some(InputStamp {
                from: input.from.label(),
                view: input.view.label(),
                digest: digest.clone()?,
            })
        })
        .collect();
    Staging {
        song: song.to_path_buf(),
        piece: *piece,
        inputs,
        outputs: Vec::new(),
        adopted: None,
    }
}

impl Staging {
    /// Writes an output, `bytes`, as `<stem>.<hash>.<ext>` in the song's
    /// folder (where it goes now, while the data folder moves); its path.
    pub fn write(&mut self, stem: &str, ext: &str, bytes: &[u8]) -> io::Result<PathBuf> {
        let hash = Hash::of(bytes);
        let name = format!("{stem}.{}.{ext}", hash.short());
        let path = self.song.join(&name);
        if !verified(&path, hash, bytes.len() as u64) {
            durable::write_atomic(&mover::current(&path), bytes)?;
        }
        self.outputs.retain(|o| o.name != name);
        self.outputs.push(OutputStamp {
            name,
            hash,
            bytes: bytes.len() as u64,
        });
        Ok(path)
    }

    /// Marks the piece as taken over from the files kept before manifests,
    /// as `how` says.
    pub fn adopted(&mut self, how: &str) {
        self.adopted = Some(how.to_owned());
    }

    /// The manifest it commits.
    fn manifest(&self) -> Manifest {
        let p = &self.piece;
        Manifest {
            piece: p.id.0.to_owned(),
            format: (p.format.name.to_owned(), p.format.version),
            maker: (
                p.maker.name.to_owned(),
                p.maker.version,
                p.maker.params_hash(),
            ),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            sides: p.sides.iter().map(|s| (*s).to_owned()).collect(),
            adopted: self.adopted.clone(),
        }
    }

    /// Writes the manifest (step 3, the commit): the new one, and the one
    /// before it if there was one.
    pub fn publish(self) -> io::Result<(Manifest, Option<Manifest>)> {
        let old = read_raw(&self.song, self.piece.id);
        let new = self.manifest();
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
    let old = read_raw(song, id);
    mover::remove_durable(&manifest_path(song, id))?;
    for o in old.iter().flat_map(|m| &m.outputs) {
        let _ = mover::remove(&song.join(&o.name));
    }
    Ok(())
}

/// Whether `name` is one of a fixed output's names: `<stem>.<16 hex>.<ext>`.
fn output_name(name: &str, stem: &str, ext: &str) -> bool {
    (name.strip_prefix(stem).and_then(|r| r.strip_prefix('.')))
        .and_then(|r| r.strip_suffix(ext).and_then(|r| r.strip_suffix('.')))
        .is_some_and(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Removes from the song's folder `song` every output of a committed piece
/// of `pieces` that no manifest names and that is older than `older_than`
/// (a crash's leftovers: none is ever read); how many went.
pub fn sweep(song: &Path, pieces: &[Piece], older_than: Duration) -> usize {
    let mut count = 0;
    let now = SystemTime::now();
    for piece in pieces.iter().filter(|p| p.committed) {
        let Outputs::Files(files) = piece.outputs else {
            continue;
        };
        let named: Vec<String> = (read_raw(song, piece.id).into_iter())
            .flat_map(|m| m.outputs)
            .map(|o| o.name)
            .collect();
        let entries = std::fs::read_dir(song).into_iter().flatten().flatten();
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let ours = files
                .iter()
                .any(|(stem, ext)| output_name(&name, stem, ext));
            let old = (entry.metadata().and_then(|m| m.modified()))
                .is_ok_and(|t| now.duration_since(t).unwrap_or_default() >= older_than);
            if ours && old && !named.contains(&name) && std::fs::remove_file(entry.path()).is_ok() {
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: a damaged output written in place"
)]
mod tests {
    use super::super::registry::{PIECES, STORY_PLAN};
    use super::*;

    fn story() -> Piece {
        *super::super::find(&PIECES, STORY_PLAN).unwrap()
    }

    fn digests(n: u8) -> Vec<Option<Digest>> {
        (story().inputs.iter())
            .map(|_| Some(Digest::Xxh3(Hash::of(&[n]))))
            .collect()
    }

    fn commit(song: &Path, bytes: &[u8]) -> Manifest {
        let mut s = begin(song, &story(), &digests(bytes[0]));
        s.write("story", "txt", bytes).unwrap();
        s.commit().unwrap()
    }

    /// A crash at each step leaves the piece as it was or as it is now,
    /// never a mix: before the manifest, the old piece read; after it,
    /// the new; the old output left over until swept.
    #[test]
    fn commit_crash_at_each_step_leaves_old_or_new() {
        let dir = jodel_testkit::TempDir::new("pieces-commit");
        let song = dir.to_path_buf();
        let old = commit(&song, b"old plan");
        assert_eq!(read(&song, STORY_PLAN), Some(old.clone()));
        // Step 1 done, nothing written.
        drop(begin(&song, &story(), &digests(1)));
        assert_eq!(read(&song, STORY_PLAN), Some(old.clone()));
        // Step 2: the output written, no manifest.
        let mut s = begin(&song, &story(), &digests(2));
        s.write("story", "txt", b"new plan").unwrap();
        drop(s);
        assert_eq!(read(&song, STORY_PLAN), Some(old.clone()));
        // Step 3: the manifest, not tidied.
        let mut s = begin(&song, &story(), &digests(2));
        s.write("story", "txt", b"new plan").unwrap();
        let (new, before) = s.publish().unwrap();
        assert_eq!(before, Some(old.clone()));
        assert_eq!(read(&song, STORY_PLAN), Some(new.clone()));
        let old_file = song.join(&old.outputs[0].name);
        assert!(old_file.is_file(), "a leftover");
        // The sweep takes the leftover only once it is old enough.
        assert_eq!(sweep(&song, &PIECES, Duration::from_secs(3600)), 0);
        assert_eq!(sweep(&song, &PIECES, Duration::ZERO), 1);
        assert!(!old_file.exists());
        assert_eq!(read(&song, STORY_PLAN), Some(new));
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
        let f = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
        f.set_modified(SystemTime::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(read(&song, STORY_PLAN), None);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(read(&song, STORY_PLAN), None);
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
        assert_eq!(read(&song, STORY_PLAN), None);
        assert!(!song.join(&m.outputs[0].name).exists());
    }
}
