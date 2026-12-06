//! What each view's fingerprint is made from ([`super::View::of`]), and the
//! song as the views read it ([`SongWorld`], the checker's [`World`] in the
//! player).
//!
//! A view whose source is a piece not kept through manifests yet is
//! declared with [`unbuilt`] (none: not to be had), and given its own
//! producer in the stage that moves its piece.

use std::io;
use std::path::Path;

use super::check::World;
use super::manifest::Manifest;
use super::view::Digest;
use super::{commit, Input, Piece, PieceId, Source, View, ViewBytes};
use crate::core::story::Song;

/// A song as its views are read: its folder, and the song as the story
/// knows it (title, artist, length, sung lines) where it is read.
#[derive(Clone, Copy, Debug)]
pub struct SongWorld<'a> {
    /// The song's folder.
    pub folder: &'a Path,
    /// The song, where it is read.
    pub song: Option<&'a Song>,
}

impl World for SongWorld<'_> {
    fn manifest(&self, piece: PieceId) -> io::Result<Option<Manifest>> {
        commit::read(self.folder, piece)
    }

    fn digest(&self, _: &Piece, input: &Input) -> Option<Digest> {
        (input.view.of)(self, input.from)
    }
}

/// A view not to be had yet: its piece is not kept through manifests.
pub fn unbuilt(_: &SongWorld, _: Source) -> Option<Digest> {
    None
}

/// The pinned SHA-256 of the model `name`, where it is known.
fn pin(name: &str) -> Option<&'static str> {
    Some(match name {
        "gemma" => crate::work::story_models::LANGUAGE_SHA256,
        "style" => crate::work::story_models::STYLE_SHA256,
        "depth" => crate::work::scenes::DEPTH_SHA256,
        "matte" => crate::work::scenes::MATTE_SHA256,
        _ => return None,
    })
}

/// A model's view: its pinned SHA-256.
pub const WEIGHTS: View = View {
    name: "weights",
    version: 1,
    of: |_, from| match from {
        Source::Model(name) => Digest::sha256(pin(name)?),
        _ => None,
    },
};

/// The song's key: the hash of its file's bytes (its folder's name).
pub const AUDIO_KEY: View = View {
    name: "audio-key",
    version: 1,
    of: |w, _| {
        let key = w.folder.file_name()?.to_string_lossy().into_owned();
        Some(ViewBytes::new(&AUDIO_KEY).text("key", &key).digest())
    },
};

/// The song's title and artist (from its tags, else its file's name).
pub const TITLE_ARTIST: View = View {
    name: "title-artist",
    version: 1,
    of: |w, _| Some(title_artist(w.song?).digest()),
};

/// The song's length, milliseconds.
pub const LENGTH: View = View {
    name: "length",
    version: 1,
    of: |w, _| {
        let song = w.song?;
        Some(
            ViewBytes::new(&LENGTH)
                .millis("length", song.duration)
                .digest(),
        )
    },
};

/// The sung lines' text and their order: neither breaks nor backing lines,
/// no times ([`sung_lines`]).
pub const SUNG_LINES: View = View {
    name: "sung-lines",
    version: 1,
    of: |w, _| Some(sung_lines(w.song?).digest()),
};

/// A stems file's bytes, by its manifest's output hash.
pub const STEMS_BYTES: View = View {
    name: "stems-bytes",
    version: 1,
    of: unbuilt,
};

/// The song's sung lines' text, in order.
pub fn lines(song: &Song) -> Vec<String> {
    song.lines.iter().map(|l| l.text.clone()).collect()
}

/// The bytes of the song's title and artist.
pub fn title_artist(song: &Song) -> ViewBytes {
    ViewBytes::new(&TITLE_ARTIST)
        .text("title", &song.title)
        .text("artist", &song.artist)
}

/// The bytes of the song's sung lines: their text and order, no times.
pub fn sung_lines(song: &Song) -> ViewBytes {
    ViewBytes::new(&SUNG_LINES).texts("lines", &lines(song))
}
