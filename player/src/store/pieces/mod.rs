//! A song's pieces: everything derived of a song, what each is made from,
//! and when it is made again. One system for every piece.
//!
//! - **The registry** ([`registry::PIECES`]): each piece declares its saved
//!   format (with its schema's version), its maker's version and fixed
//!   parameters, and its inputs, each with the *view* it reads of it: the
//!   slice of the input it depends on, as canonical bytes ([`view`]). A
//!   story's plan reads the lyrics' sung lines' text, never their times;
//!   so a new timing never asks for a new plan.
//! - **Manifests** ([`manifest`]): a piece of a song made is described in
//!   `<song>/pieces/<piece>.txt`: the format and maker it was made by, each
//!   input view's fingerprint, and each output's hash. Plain text, versioned.
//! - **The checker** ([`check`]): walks the pieces upstream first and says
//!   of each whether it stands, is to be made again (and why), or waits for
//!   an input that does not stand yet. A piece made again to the same view
//!   of its outputs makes nothing after it again.
//! - **Commits** ([`commit`]): a piece's outputs are written under new names
//!   (their hash in the name), then its manifest last, atomically: the
//!   commit. A reader trusts a piece only through its manifest, its outputs'
//!   hashes checked. Nothing a crash leaves is ever read; it is swept.
//!
//! The table for people (`docs/song-pieces.md`) is [`table`]'s output,
//! checked by a test.
//!
//! The owner's decisions (2026-12-06):
//!
//! - **No recovery from the model logs.** A story that does not stand by
//!   today's rule is planned again.
//! - **Pictures no plan names are deleted**, not moved aside.
//! - **Lyrics swapped** (another LRCLIB text, a new timing): the story and
//!   its pictures stay while the lyrics are roughly the same song's
//!   (`core::story::same::same_song`: word-pair likeness at least
//!   `SAME_SONG`), its scenes carried onto the new lines; another song's
//!   lyrics purge the story, its pictures and everything after them.

pub mod check;
pub mod commit;
pub mod manifest;
pub mod registry;
pub mod single;
pub mod view;
pub mod views;

#[cfg(test)]
mod tests;

pub use check::{State, Why};
pub use manifest::Manifest;
pub use registry::PIECES;
pub use view::{Digest, Hash, ViewBytes};

/// A piece's name: lower case, words joined by `-`; its manifest's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PieceId(pub &'static str);

/// A saved format: its schema's name and version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// Its name.
    pub name: &'static str,
    /// Its version.
    pub version: u32,
}

impl Format {
    /// The format of the files of `schema`.
    pub const fn of(schema: crate::store::cache::Schema) -> Format {
        Format {
            name: schema.name,
            version: schema.version,
        }
    }
}

/// What makes a piece: its name and version, and its fixed parameters'
/// canonical bytes (prompts, tries, sizes), hashed into the manifest.
#[derive(Clone, Copy, Debug)]
pub struct Maker {
    /// Its name.
    pub name: &'static str,
    /// Its version: a new one makes every piece of it again.
    pub version: u32,
    /// Its fixed parameters' bytes.
    pub params: fn() -> Vec<u8>,
}

impl Maker {
    /// The hash of its parameters.
    pub fn params_hash(&self) -> Hash {
        Hash::of(&(self.params)())
    }
}

/// No fixed parameters.
pub fn no_params() -> Vec<u8> {
    Vec::new()
}

/// Where an input comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Another piece's committed outputs.
    Piece(PieceId),
    /// The song's file: its key (the hash of its bytes), its tags, its
    /// length.
    Song,
    /// A file of the user's own in the song's folder (no manifest).
    UserFile(&'static str),
    /// A setting.
    Setting(&'static str),
    /// A model downloaded, by its pinned SHA-256.
    Model(&'static str),
}

impl Source {
    /// How a manifest names it: the piece's name, `song`, `file:<name>`,
    /// `setting:<name>`, `model:<name>`.
    pub fn label(&self) -> String {
        match self {
            Source::Piece(id) => id.0.to_owned(),
            Source::Song => "song".to_owned(),
            Source::UserFile(f) => format!("file:{f}"),
            Source::Setting(s) => format!("setting:{s}"),
            Source::Model(m) => format!("model:{m}"),
        }
    }
}

/// A view: the slice of an input a piece reads, by name and the version of
/// its bytes ([`ViewBytes`]), and what makes its fingerprint of a song
/// ([`views`]: none where it is not to be had now, or not made yet).
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// Its name.
    pub name: &'static str,
    /// The version of its bytes.
    pub version: u32,
    /// Its fingerprint of the input from a source, for a song.
    pub of: fn(&views::SongWorld, Source) -> std::io::Result<Option<Digest>>,
}

impl PartialEq for View {
    /// The same view: the same name and version (what it is made by
    /// follows from them).
    fn eq(&self, other: &View) -> bool {
        (self.name, self.version) == (other.name, other.version)
    }
}

impl Eq for View {}

impl View {
    /// `name/version`, as a manifest names it.
    pub fn label(&self) -> String {
        format!("{}/{}", self.name, self.version)
    }
}

/// An input of a piece: where from, and the view read of it.
#[derive(Clone, Copy, Debug)]
pub struct Input {
    /// Where from.
    pub from: Source,
    /// The view read.
    pub view: View,
    /// Whether the piece is made without it (the stems, where a recipe
    /// asks for none).
    pub optional: bool,
}

/// A fixed output of a piece: named `<stem>.<hash>.<ext>` in a folder of
/// the song's (`""`: the song's folder itself).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Output {
    /// Its folder in the song's.
    pub dir: &'static str,
    /// Its name's stem.
    pub stem: &'static str,
    /// Its extension.
    pub ext: &'static str,
}

impl Output {
    /// An output in the song's folder.
    pub const fn file(stem: &'static str, ext: &'static str) -> Output {
        Output { dir: "", stem, ext }
    }

    /// Its name for bytes of `hash`, relative to the song's folder.
    pub fn name(&self, hash: Hash) -> String {
        let file = format!("{}.{}.{}", self.stem, hash.short(), self.ext);
        match self.dir {
            "" => file,
            dir => format!("{dir}/{file}"),
        }
    }

    /// Whether `file` (a name in its folder) is one of its names.
    pub fn names(&self, file: &str) -> bool {
        (file
            .strip_prefix(self.stem)
            .and_then(|r| r.strip_prefix('.')))
        .and_then(|r| r.strip_suffix(self.ext).and_then(|r| r.strip_suffix('.')))
        .is_some_and(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    }
}

/// What a piece's outputs are.
#[derive(Clone, Copy, Debug)]
pub enum Outputs {
    /// Fixed outputs, each named by its hash ([`Output`]).
    Files(&'static [Output]),
    /// A set the build decides, each named in the manifest, in a folder of
    /// the song's. Each member is made again by its own name and stamps (a
    /// picture's name says what drew it, a part's file what took it apart);
    /// the set's inputs changing re-commits it, and makes again only the
    /// members whose names or stamps then differ.
    Set {
        /// The folder.
        dir: &'static str,
        /// Their extension.
        ext: &'static str,
    },
}

/// What a piece costs to make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cost {
    /// A moment.
    Cheap,
    /// Seconds on the processor.
    Cpu,
    /// A model's turn on the GPU.
    Gpu,
}

/// How a piece comes to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Made from its inputs.
    Derived(Cost),
    /// Fetched from outside (the lyrics found): never made by the checker,
    /// only verified.
    Fetched,
}

/// A part of a song's preparation, checked on its own: each worker's (look
/// strengths are measured apart from the queue's jobs, and are no piece).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    /// Beat analysis, waveforms, stems, their loudness and outlines.
    Rhythm,
    /// Lyrics text, word timing, and edits by hand.
    Lyrics,
    /// Story plan, pictures, scene parts, 3D splats and their limits.
    Story,
    /// Precomputed theme look strengths (`look-strengths.txt`).
    Looks,
}

/// A piece of a song: made from its inputs, or fetched.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    /// Its name.
    pub id: PieceId,
    /// The part of a song's preparation it is of: whose worker makes it,
    /// and whose check it is checked by.
    pub domain: Domain,
    /// Its outputs' format.
    pub format: Format,
    /// Its maker.
    pub maker: Maker,
    /// Its inputs.
    pub inputs: &'static [Input],
    /// Its outputs.
    pub outputs: Outputs,
    /// How it comes to be.
    pub kind: Kind,
    /// Files beside it that belong to it but are not checked (a model's
    /// log), in the song's folder.
    pub sides: &'static [&'static str],
    /// The files it was kept in before manifests (relative to the song's
    /// folder): read only until its worker takes them over or makes it
    /// again, never swept.
    pub before: &'static [&'static str],
    /// Whether it is kept through manifests yet (else its own files and
    /// stamps still decide, until its stage moves it here).
    pub committed: bool,
    /// What it is, for the table.
    pub about: &'static str,
}

/// The piece named `id` in `pieces`.
pub fn find(pieces: &[Piece], id: PieceId) -> Option<&Piece> {
    pieces.iter().find(|p| p.id == id)
}

/// The Markdown table of the pieces, upstream first: what
/// `docs/song-pieces.md` holds.
pub fn table() -> String {
    let mut out = String::from(
        "# A song's pieces\n\n\
         Generated from `player/src/store/pieces/registry.rs` (`pieces::table`);\n\
         a test fails when this file is not its output. Every piece of a song\n\
         is made again only when its format, its maker or the view it reads of\n\
         an input changed. A set's members (the pictures, their parts) are each\n\
         made again by their own names and stamps: the set's inputs changing\n\
         re-commits it, and makes again only the members whose names or stamps\n\
         differ then. See `player/src/store/pieces/mod.rs`.\n\n\
         | Piece | Kind | Format | Maker | Inputs (view) | Outputs | Kept before manifests |\n\
         |---|---|---|---|---|---|---|\n",
    );
    for p in PIECES.iter() {
        let kind = match p.kind {
            Kind::Derived(Cost::Cheap) => "derived, cheap",
            Kind::Derived(Cost::Cpu) => "derived, processor",
            Kind::Derived(Cost::Gpu) => "derived, GPU",
            Kind::Fetched => "fetched",
        };
        let inputs: Vec<String> = (p.inputs.iter())
            .map(|i| {
                let optional = if i.optional { ", optional" } else { "" };
                format!("`{}` ({}{optional})", i.from.label(), i.view.label())
            })
            .collect();
        let outputs = match p.outputs {
            Outputs::Files(files) => (files.iter())
                .map(|o| match o.dir {
                    "" => format!("`{}.<hash>.{}`", o.stem, o.ext),
                    dir => format!("`{dir}/{}.<hash>.{}`", o.stem, o.ext),
                })
                .collect::<Vec<_>>()
                .join(", "),
            Outputs::Set { dir, ext } => format!("`{dir}/*.{ext}`"),
        };
        let before = match p.before {
            [] => "none".to_owned(),
            files => (files.iter())
                .map(|f| format!("`{f}`"))
                .collect::<Vec<_>>()
                .join(", "),
        };
        out += &format!(
            "| `{}`: {} | {kind} | {} {} | {} {} | {} | {outputs} | {before} |\n",
            p.id.0,
            p.about,
            p.format.name,
            p.format.version,
            p.maker.name,
            p.maker.version,
            inputs.join("; "),
        );
    }
    out
}
