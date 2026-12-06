//! A song's pictures' parts as a piece of the song
//! ([`crate::store::pieces`], `scene-layers`): a set, each member the parts
//! kept beside a picture (`<picture>.parts`), named in the piece's manifest.
//!
//! Which parts stand is each file's own to say (made by [`super::VERSION`]
//! from the picture of the hash it holds: [`super::parts_kept`]); the
//! manifest says which files are the piece's, so that the sweep leaves
//! them and lets the others go. A picture drawn again is taken apart again
//! alone: the set is committed anew after each picture taken apart.

use std::io;
use std::path::{Path, PathBuf};

use super::{parts_file, parts_kept, picture_hash, Scenes};
use crate::store::mover;
use crate::store::pieces::registry::SCENE_LAYERS;
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{self, check, commit, Piece};

/// The pictures' parts' piece.
pub fn piece() -> &'static Piece {
    pieces::find(&pieces::PIECES, SCENE_LAYERS).expect("the scenes' parts are a piece")
}

/// The folder of the song whose scenes are `scenes`: their pictures' folder's.
pub fn song_folder(scenes: &Scenes) -> Option<PathBuf> {
    let picture = &scenes.scenes.first()?.picture;
    Some(picture.parent()?.parent()?.to_path_buf())
}

/// A file of the song's folder `folder` as a manifest names it: relative to
/// the folder, `/` between the names.
fn relative(folder: &Path, file: &Path) -> Option<String> {
    let rel = file.strip_prefix(folder).ok()?;
    let parts: Vec<String> = (rel.components())
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    Some(parts.join("/"))
}

/// Commits, as the parts of the song in `folder`, those kept beside each of
/// `pictures` that stand for the picture as it is (taken over as `adopted`
/// says, where they were kept before manifests: then nothing is committed
/// where none stands). False where it waits: an input (the pictures'
/// manifest) not to be had now, nothing committed; an error where a file
/// cannot be read now.
pub fn commit(folder: &Path, pictures: &[PathBuf], adopted: Option<&str>) -> io::Result<bool> {
    let piece = piece();
    let digests = check::digests(piece, &SongWorld::of(folder));
    if check::wanting(piece, &digests).is_some() {
        return Ok(false);
    }
    let mut staging = commit::begin(folder, piece, &digests);
    for picture in pictures {
        let bytes = match mover::read(picture) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            bytes => bytes?,
        };
        if parts_kept(picture, &picture_hash(&bytes)).is_none() {
            continue;
        }
        if let Some(name) = relative(folder, &parts_file(picture)) {
            staging.take(&name)?;
        }
    }
    if let Some(how) = adopted {
        if staging.is_empty() {
            return Ok(true);
        }
        staging.adopted(how);
    }
    staging.commit().map(|_| true)
}

/// Takes over the parts kept before manifests beside `pictures` of the song
/// in `folder` that stand, where the piece has no manifest yet: nothing is
/// taken apart again. Left alone where its manifest is there (read or not).
pub fn adopt(folder: &Path, pictures: &[PathBuf]) -> io::Result<()> {
    match commit::found(folder, SCENE_LAYERS) {
        commit::Found::NotFound => {
            commit(folder, pictures, Some("scene parts kept before manifests")).map(|_| ())
        }
        commit::Found::Failed(e) => Err(e),
        commit::Found::Parsed(_) | commit::Found::Unknown => Ok(()),
    }
}
