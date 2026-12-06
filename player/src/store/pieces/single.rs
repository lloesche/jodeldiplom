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

use super::commit::{self, Found};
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
/// manifest, the file `legacy` kept before manifests. None where there is
/// neither, the manifest names another of its outputs, or its file is not
/// whole; an error where a file cannot be read now or the manifest is not
/// one this player reads.
pub fn read(song: &Path, id: PieceId, output: &Output, legacy: &str) -> io::Result<Option<Kept>> {
    match commit::found(song, id) {
        Found::NotFound => {
            return Ok(file(song, legacy)?.map(|bytes| Kept {
                bytes,
                manifest: None,
            }))
        }
        Found::Failed(e) => return Err(e),
        Found::Unknown | Found::Parsed(_) => {}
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

/// The bytes of the file `name` of the song's folder `song` (wherever it is
/// now while the data folder moves): none where it is not there.
fn file(song: &Path, name: &str) -> io::Result<Option<Vec<u8>>> {
    match mover::read(&song.join(name)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        bytes => bytes.map(Some),
    }
}

/// Commits `bytes` as the file `output` of `piece` of the song's folder
/// `song`, made from its inputs' views `digests` (taken over as `adopted`
/// says, if it was); the file `legacy` kept before manifests goes once it
/// is. An error, nothing committed, where an input it needs is not to be
/// had (`digests`), or the manifest there is not one this player reads.
pub fn write(
    song: &Path,
    piece: &Piece,
    output: &Output,
    digests: &[Option<Digest>],
    bytes: &[u8],
    (legacy, adopted): (&str, Option<&str>),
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
    let _ = mover::remove(&song.join(legacy));
    Ok(())
}
