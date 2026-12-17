//! The one way a reader removes what it found broken ([`corrupt`]).

use std::path::Path;

use crate::core::Action;
use crate::store::mover;
use crate::store::pieces::{commit, PieceId};
use crate::work::outbox::Outbox;

/// What a reader found broken: its structure, never a read that failed now
/// (a file held, a read denied: nothing is removed for that).
#[derive(Clone, Copy, Debug)]
pub enum Broken<'a> {
    /// A piece whose bytes do not parse: the piece removed.
    Piece(PieceId),
    /// One file of the set `PieceId` (a scene's parts, a scene's
    /// Gaussians): that file removed, and the set's manifest (so the set no
    /// longer stands); its other files stay, taken again as the set is made
    /// whole (only the file broken made anew).
    Member(PieceId, &'a Path),
    /// The song's look strengths (a file of its own, no piece), whose
    /// header is not one this player reads (a newer player's is left).
    Looks,
}

/// `broken` of the song's folder `folder` removed, on the reader's own
/// thread, and the app told ([`Action::PieceCorrupt`]) so the song's `path`
/// is checked and made again. Core takes that once a run a song and part
/// (`crate::core::work::piece_corrupt`); a reader finding it broken again
/// after that still removes it, made again the next run.
pub fn corrupt(folder: &Path, path: &Path, broken: Broken<'_>, outbox: &Outbox) {
    let (piece, removed) = match broken {
        Broken::Piece(id) => (Some(id), commit::remove(folder, id)),
        Broken::Member(id, member) => {
            let _ = mover::remove(member);
            (
                Some(id),
                mover::remove_durable(&commit::manifest_path(folder, id)),
            )
        }
        Broken::Looks => (
            None,
            mover::remove(&folder.join(crate::work::look_strengths::FILE)),
        ),
    };
    let what = piece.map_or("look-strengths", |id| id.0);
    crate::trace::note(format_args!(
        "pieces: {}: {what} is broken ({broken:?}): removed, to be made again",
        folder.display()
    ));
    if let Err(e) = removed {
        crate::trace::note(format_args!("pieces: {what}: not removed: {e}"));
    }
    outbox.send(Action::PieceCorrupt(path.to_owned(), piece));
}
