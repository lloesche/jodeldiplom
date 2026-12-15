//! A piece kept in one file of those it declares ([`super::Outputs::Files`]),
//! read and written by its own code through here: read through its
//! manifest; where it has none yet, from the file it was kept in before
//! manifests (its old name), read only, until its worker takes it over or
//! makes it again; written by a commit, the old file let go once it is.
//!
//! Reading never writes. A manifest this player does not read, or one not
//! read now, is an error: nothing is made again for it.

use std::io;
use std::path::Path;

use super::commit;
use super::manifest::Manifest;
use super::view::Digest;
use super::{check, Output, Piece, PieceId};
use crate::store::mover;

/// A piece's file as read: its bytes, and its manifest (none: kept before
/// manifests, under its old name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    /// The file's bytes.
    pub bytes: Vec<u8>,
    /// The piece's manifest; none for a file kept before manifests.
    pub manifest: Option<Manifest>,
}

/// Whether the manifest's output `name` (relative to the song's folder) is
/// one of `output`'s names.
fn names(output: &Output, name: &str) -> bool {
    let file = match output.dir {
        "" => Some(name),
        dir => name.strip_prefix(dir).and_then(|n| n.strip_prefix('/')),
    };
    file.is_some_and(|f| !f.contains('/') && output.names(f))
}

/// The file `output` of the piece `id` of the song's folder `song`: as its
/// manifest names it (whole: its length and hash checked); where it has no
/// manifest (or a damaged one), what [`before`] finds (for a damaged
/// manifest, the newest file of `output`'s shape; else `legacy` if named).
/// None where there is neither, the manifest names another of its outputs,
/// or its file is not whole; an error where a file cannot be read now or
/// the manifest is a newer player's.
pub fn read(
    song: &Path,
    id: PieceId,
    output: &Output,
    legacy: Option<&str>,
) -> io::Result<Option<Kept>> {
    if commit::absent(song, id)? {
        return Ok(before(song, id, output, legacy)?.map(|bytes| Kept {
            bytes,
            manifest: None,
        }));
    }
    let Some(m) = commit::read(song, id)? else {
        return Ok(None);
    };
    let Some(stamp) = m.outputs.iter().find(|o| names(output, &o.name)) else {
        return Ok(None);
    };
    Ok(file(song, &stamp.name)?.map(|bytes| Kept {
        bytes,
        manifest: Some(m),
    }))
}

/// What the piece `id` of the song's folder `song`, with no manifest to
/// keep to, is read from: where its manifest is damaged, the newest file of
/// `output`'s shape (what that manifest named, most likely: never made
/// again, fetched again nor timed again for a damaged manifest); else the
/// file `legacy` if named. Its bytes; none where there is none.
pub fn before(
    song: &Path,
    id: PieceId,
    output: &Output,
    legacy: Option<&str>,
) -> io::Result<Option<Vec<u8>>> {
    if matches!(commit::found(song, id), commit::Found::Damaged) {
        if let Some(name) = newest(song, output)? {
            return file(song, &name);
        }
    }
    match legacy {
        Some(name) => file(song, name),
        None => Ok(None),
    }
}

/// The newest file of `output`'s shape in the song's folder `song`, as a
/// manifest names it; none where there is none.
pub fn newest(song: &Path, output: &Output) -> io::Result<Option<String>> {
    let dir = mover::locate(&song.join(output.dir));
    let entries = match std::fs::read_dir(&dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        entries => entries?,
    };
    let mut found: Option<(std::time::SystemTime, String)> = None;
    for entry in entries.flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        if !output.names(&file) {
            continue;
        }
        let time = entry.metadata()?.modified()?;
        if found.as_ref().is_none_or(|(t, _)| time > *t) {
            let name = match output.dir {
                "" => file,
                dir => format!("{dir}/{file}"),
            };
            found = Some((time, name));
        }
    }
    Ok(found.map(|(_, name)| name))
}

/// The bytes of the file `name` of the song's folder `song` (wherever it is
/// now while the data folder moves): none where it is not there.
pub fn file(song: &Path, name: &str) -> io::Result<Option<Vec<u8>>> {
    match mover::read(&song.join(name)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        bytes => bytes.map(Some),
    }
}

/// [`read`], where it stands: by its manifest (made in this format, by
/// this maker, from its inputs as `world` has them now); one kept before
/// manifests is given as it is, its own stamps the caller's to judge.
pub fn standing(
    song: &Path,
    piece: &Piece,
    output: &Output,
    legacy: Option<&str>,
    world: &dyn check::World,
) -> io::Result<Option<Kept>> {
    let Some(kept) = read(song, piece.id, output, legacy)? else {
        return Ok(None);
    };
    if let Some(m) = &kept.manifest {
        if check::judge(piece, Some(m), &check::digests(piece, world)?) != check::State::Current {
            return Ok(None);
        }
    }
    Ok(Some(kept))
}

/// Takes over the file `legacy` the song's folder `song` kept `piece` in
/// before manifests, as it is, where the piece has no manifest yet and
/// `accept` takes its bytes (it stands by the rule it was kept by): committed
/// as the file `output`, its inputs as `world` has them, `how` said. Whether
/// it was.
pub fn adopt(
    song: &Path,
    piece: &Piece,
    (output, legacy): (&Output, &str),
    world: &dyn check::World,
    accept: impl Fn(&[u8]) -> bool,
    how: &str,
) -> io::Result<bool> {
    let made = |b: &[u8]| accept(b).then(|| b.to_vec());
    adopt_as(song, piece, (output, legacy), world, made, how)
}

/// [`adopt`], the file kept before manifests taken in another format:
/// committed as `made` makes it of its bytes, where it makes any (the file
/// stands by the rule it was kept by).
pub fn adopt_as(
    song: &Path,
    piece: &Piece,
    (output, legacy): (&Output, &str),
    world: &dyn check::World,
    made: impl Fn(&[u8]) -> Option<Vec<u8>>,
    how: &str,
) -> io::Result<bool> {
    if !commit::absent(song, piece.id)? {
        return Ok(false);
    }
    let Some(bytes) = before(song, piece.id, output, Some(legacy))?.and_then(|b| made(&b)) else {
        return Ok(false);
    };
    let digests = check::digests(piece, world)?;
    write(
        song,
        piece,
        output,
        &digests,
        &bytes,
        (Some(legacy), Some(how)),
    )?;
    Ok(true)
}

/// Commits `bytes` as the file `output` of `piece` of the song's folder
/// `song`, made from its inputs' views `digests` (taken over as `adopted`
/// says, if it was); the file `legacy` kept before manifests, if named,
/// goes once it is. An error, nothing committed, where an input it needs is
/// not to be had (`digests`), or the manifest there is not one this player
/// reads.
pub fn write(
    song: &Path,
    piece: &Piece,
    output: &Output,
    digests: &[Option<Digest>],
    bytes: &[u8],
    (legacy, adopted): (Option<&str>, Option<&str>),
) -> io::Result<()> {
    if let Some(what) = check::wanting(piece, digests) {
        return Err(io::Error::other(format!(
            "{} not committed: its {what} is not to be had now",
            piece.id.0
        )));
    }
    let mut staging = commit::begin(song, piece, digests);
    staging.write(output, bytes)?;
    if let Some(how) = adopted {
        staging.adopted(how);
    }
    staging.commit()?;
    if let Some(legacy) = legacy {
        let _ = mover::remove(&song.join(legacy));
    }
    Ok(())
}
