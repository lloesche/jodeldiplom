//! A drawing's pieces of the song ([`crate::store::pieces`]): its pictures
//! (`pictures`, a set: each picture named by what draws it, committed as it
//! lands) and its scenes' spans (`scene-spans`: the description, under a
//! name of its hash, committed last).
//!
//! Which of the plan's pictures are drawn is each file's to say (its name
//! is what made it); the pictures' manifest says which files are the
//! piece's, so that the sweep leaves them, and lets go those no plan names
//! (drawn for a plan made again: the owner's choice, deleted). Nothing is
//! ever deleted here.
//!
//! Taken over, where they have no manifest yet ([`Drawing::adopt`], the
//! story's worker alone): the pictures the plan names that are there, the
//! description kept before manifests where it is as this plan describes
//! it, and the parts that stand beside the pictures. Nothing is drawn,
//! described nor taken apart again for that.

use std::io;

use super::Drawing;
use crate::store::mover;
use crate::store::pieces::commit::{self, Found};
use crate::store::pieces::registry::{PICTURES, SCENE_SPANS};
use crate::store::pieces::views::SongWorld;
use crate::store::pieces::{self, check, Digest, Outputs, Piece, PieceId, State};
use crate::work::scenes::{self, Scenes};

/// The piece `id`.
fn piece(id: PieceId) -> &'static Piece {
    pieces::find(&pieces::PIECES, id).expect("a piece of the story")
}

impl Drawing {
    /// The song as the views read it, with the plan.
    fn world(&self) -> SongWorld<'_> {
        SongWorld::of(&self.song_folder)
            .song(&self.song)
            .plan(&self.plan)
            .seed_key(&self.seed_key)
    }

    /// The fingerprints of `piece`'s inputs now; an error where one it
    /// needs is not to be had now (never committed then).
    fn digests(&self, piece: &Piece) -> io::Result<Vec<Option<Digest>>> {
        let digests = check::digests(piece, &self.world());
        match check::wanting(piece, &digests) {
            Some(what) => Err(io::Error::other(format!(
                "its {} waits: its {what} is not to be had now",
                piece.id.0
            ))),
            None => Ok(digests),
        }
    }

    /// Its pictures' names as a manifest names them (in the song's folder),
    /// in order.
    fn picture_names(&self) -> Vec<String> {
        (self.pictures.iter())
            .map(|p| {
                let file = p.file.file_name().unwrap_or_default().to_string_lossy();
                format!("{}/{file}", crate::store::song::SCENES)
            })
            .collect()
    }

    /// Commits its pictures there now (taken over as `adopted` says, where
    /// they were drawn before manifests: nothing committed where none is
    /// there).
    pub(super) fn commit_pictures(&self, adopted: Option<&str>) -> io::Result<()> {
        let piece = piece(PICTURES);
        let mut staging = commit::begin(&self.song_folder, piece, &self.digests(piece)?);
        for name in self.picture_names() {
            staging.take(&name)?;
        }
        if let Some(how) = adopted {
            if staging.is_empty() {
                return Ok(());
            }
            staging.adopted(how);
        }
        staging.commit().map(|_| ())
    }

    /// Commits its scenes' spans: `bytes` where given (a description kept
    /// before manifests, taken over as `adopted` says), else as it describes
    /// them now. The description kept before manifests goes once it is.
    fn commit_spans(&self, bytes: Option<Vec<u8>>, adopted: Option<&str>) -> io::Result<()> {
        let piece = piece(SCENE_SPANS);
        let Outputs::Files([output]) = piece.outputs else {
            unreachable!("the spans are one file");
        };
        let mut staging = commit::begin(&self.song_folder, piece, &self.digests(piece)?);
        let bytes = bytes.unwrap_or_else(|| self.described().to_text(&self.folder).into_bytes());
        staging.write(output, &bytes)?;
        if let Some(how) = adopted {
            staging.adopted(how);
        }
        staging.commit()?;
        let _ = mover::remove(&self.folder.join(scenes::FILE));
        Ok(())
    }

    /// Whether the piece `id` stands as this drawing has it (the pictures:
    /// every one of the plan's named, in order).
    fn stands(&self, id: PieceId) -> bool {
        let piece = piece(id);
        let Ok(Some(m)) = commit::read(&self.song_folder, id) else {
            return false;
        };
        let current = check::judge(piece, Some(&m), &check::digests(piece, &self.world()));
        let whole = id != PICTURES
            || (m.outputs.iter().map(|o| o.name.as_str()))
                .eq(self.picture_names().iter().map(String::as_str));
        current == State::Current && whole
    }

    /// Whether it is drawn: every picture in its folder and committed, and
    /// its spans committed as this plan and the song's timing have them.
    pub fn drawn(&self) -> bool {
        self.to_encode() == 0 && self.stands(PICTURES) && self.stands(SCENE_SPANS)
    }

    /// The drawing step's last write (every picture in its folder before):
    /// its pictures committed where they are not, then its scenes' spans.
    /// Nothing is deleted.
    pub fn keep(&self) -> Result<(), String> {
        let kept = (|| {
            if !self.stands(PICTURES) {
                self.commit_pictures(None)?;
            }
            self.commit_spans(None, None)
        })();
        kept.map_err(|e| format!("{}: its scenes not committed: {e}", self.folder.display()))
    }

    /// Takes over what was drawn, described and taken apart for its plan
    /// before manifests, piece by piece where one has no manifest yet; a
    /// piece whose manifest is there, read or not, is left as it is. An
    /// error where a file cannot be read now.
    pub fn adopt(&self) -> Result<(), String> {
        let adopted = (|| {
            match commit::found(&self.song_folder, PICTURES) {
                Found::NotFound => self.commit_pictures(Some("pictures drawn before manifests"))?,
                Found::Failed(e) => return Err(e),
                Found::Parsed(_) | Found::Unknown => {}
            }
            match commit::found(&self.song_folder, SCENE_SPANS) {
                Found::NotFound if self.to_encode() == 0 => {
                    if let Some((bytes, kept)) = Scenes::legacy(&self.folder)? {
                        if kept.made == self.made() {
                            let how = format!("{} as this plan describes it", scenes::FILE);
                            self.commit_spans(Some(bytes), Some(&how))?;
                        }
                    }
                }
                Found::Failed(e) => return Err(e),
                Found::NotFound | Found::Parsed(_) | Found::Unknown => {}
            }
            let pictures: Vec<_> = self.pictures.iter().map(|p| p.file.clone()).collect();
            scenes::kept::adopt(&self.song_folder, &pictures)
        })();
        adopted.map_err(|e| format!("{}: not taken over now: {e}", self.folder.display()))
    }
}
