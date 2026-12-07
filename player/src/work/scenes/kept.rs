//! A song's pictures' parts as a piece of the song
//! ([`crate::store::pieces`], `scene-layers`): a set, each member the parts
//! kept beside a picture (`<picture>.parts`), named in the piece's manifest.
//!
//! Which parts stand is each file's own to say (made by a version [`super::READS`] reads,
//! from the picture of the hash it holds: [`super::parts_kept`]); the
//! manifest says which files are the piece's, so that the sweep leaves
//! them and lets the others go. A picture drawn again is taken apart again
//! alone: the set is committed anew after each picture taken apart.

use std::io;
use std::path::{Path, PathBuf};

use super::splats::Maker;
use super::{parts_file, parts_read, picture_hash, Scenes};
use crate::store::mover;
use crate::store::pieces::registry::SCENE_LAYERS;
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::PieceId;
use crate::store::pieces::{check, commit};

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
    Kept::Parts.commit(folder, pictures, adopted)
}

/// Commits, as `maker`'s Gaussians of the song in `folder` (its piece:
/// [`Maker::piece`]), those kept beside each of `pictures` that stand for
/// the picture as it is ([`Maker::made`]: their file's head); as
/// [`commit`] does the parts.
pub fn commit_gaussians(maker: Maker, folder: &Path, pictures: &[PathBuf]) -> io::Result<bool> {
    Kept::Gaussians(maker).commit(folder, pictures, None)
}

/// A set of files kept beside a song's pictures, committed as one piece:
/// their parts, or a maker's Gaussians.
#[derive(Clone, Copy)]
enum Kept {
    Parts,
    Gaussians(Maker),
}

impl Kept {
    /// The piece they are.
    fn piece(self) -> PieceId {
        match self {
            Kept::Parts => SCENE_LAYERS,
            Kept::Gaussians(maker) => maker.piece(),
        }
    }

    /// The file kept beside `picture`.
    fn file(self, picture: &Path) -> PathBuf {
        match self {
            Kept::Parts => parts_file(picture),
            Kept::Gaussians(maker) => maker.file(picture),
        }
    }

    /// Whether the file kept beside `picture` stands for its bytes' `hash`.
    fn stands(self, picture: &Path, hash: &str) -> io::Result<bool> {
        match self {
            Kept::Parts => Ok(parts_read(picture, hash)?.is_some()),
            Kept::Gaussians(maker) => maker.made(picture, hash),
        }
    }

    fn commit(
        self,
        folder: &Path,
        pictures: &[PathBuf],
        adopted: Option<&str>,
    ) -> io::Result<bool> {
        let piece = crate::store::pieces::registry::piece(self.piece());
        let digests = check::digests(piece, &SongWorld::of(folder))?;
        if check::wanting(piece, &digests).is_some() {
            return Ok(false);
        }
        let mut staging = commit::begin(folder, piece, &digests);
        for picture in pictures {
            let bytes = match mover::read(picture) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                bytes => bytes?,
            };
            // Files not read now: not committed now (never left out to be
            // swept and taken apart again).
            if !self.stands(picture, &picture_hash(&bytes))? {
                continue;
            }
            if let Some(name) = relative(folder, &self.file(picture)) {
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
}

/// Takes over the parts kept before manifests beside `pictures` of the song
/// in `folder` that stand, where the piece has no manifest yet: nothing is
/// taken apart again. Left alone where its manifest is there (read or not).
pub fn adopt(folder: &Path, pictures: &[PathBuf]) -> io::Result<()> {
    if commit::absent(folder, SCENE_LAYERS)? {
        commit(folder, pictures, Some("scene parts kept before manifests"))?;
    }
    Ok(())
}
