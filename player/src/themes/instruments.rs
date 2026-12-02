//! A theme's instruments: the game's sounds, a patch of our own synth
//! ([`jodel_synth`]) each, one file an atom of the conductor's
//! ([`Atom`]): `instruments/<atom>.txt` ([`path`]), in [`cache::PATCH`]'s
//! schema:
//!
//! ```text
//! jodeldiplom-cache patch 2 by jodeldiplom 0.1.0
//! engine analog
//! envelope attack = 0
//! envelope decay = 0.09
//! osc wave = sine
//! osc 2 sync = off
//! ```
//!
//! The patch as text ([`Patch::to_text`]: `engine` its engine, then each
//! parameter of the patch that applies, its own then its engine's, in
//! their tables' order, as `KEY = VALUE`). The built-in themes' files
//! have no header (lines starting `#` say what the sound is); version 1,
//! the patches kept before there were themes' folders, had a line naming
//! the theme and one naming the atom after the header (read past: where a
//! file is says whose it is).
//!
//! An instrument is read through its theme's layers
//! ([`super::Themes::layers`]) from the bottom up, each file over the one
//! under it ([`Patch::from_text`]: a parameter it leaves out, or one this
//! player does not know, is the one's under it; the bottom one over its
//! engine's defaults), so a file that does not read is as if it were not
//! there ([`resolve`]). What a user's file stands over is what "As built"
//! goes back to ([`beneath`]).
//!
//! The Synth tab keeps an instrument as the user's file of its theme and
//! forgets it by removing that ([`InstrumentStore`]), whole or not at all
//! ([`durable`]), where the data folder is now, on a thread of their own,
//! one at a time and in order.

use std::io;
use std::path::PathBuf;
use std::sync::LazyLock;

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{Layer, Source, Themes, INSTRUMENTS};
use crate::core::patch_book::PatchBook;
use crate::sfx::conductor::{self, Atom};
use crate::store::cache;
use crate::store::writer::Writer;
use crate::theme::Theme;
use crate::work::outbox::Outbox;

/// The path of `atom`'s instrument in a theme.
pub fn path(atom: Atom) -> String {
    format!("{INSTRUMENTS}/{}.txt", atom.name())
}

/// `patch` as a user's file has it, in [`cache::PATCH`]'s version.
pub fn to_text(patch: &Patch) -> String {
    cache::PATCH.wrap(&patch.to_text())
}

/// The patch in a file's `text`, read over `under` (none: over its
/// engine's defaults); in any version of [`cache::PATCH`] up to this
/// player's (the user's work is kept), or none.
pub fn from_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    let said = |l: &&str| {
        let l = l.trim_start();
        // Its theme and atom (version 1's), what it is (the built-in's).
        !(l.is_empty() || l.starts_with('#') || l.starts_with("theme ") || l.starts_with("atom "))
    };
    let body: String = body
        .lines()
        .filter(said)
        .map(|l| format!("{l}\n"))
        .collect();
    let under = match under {
        Some(p) => p,
        None => {
            let engine = body.lines().next()?.strip_prefix("engine ")?;
            Patch::new(AnyParams::of_engine(engine)?)
        }
    };
    Patch::from_text(under, &body)
}

/// The patch `layers` (the first standing first) make: each read over
/// the one under it, from the bottom up; one that does not read is let
/// be.
fn fold<'a>(layers: impl DoubleEndedIterator<Item = &'a Layer>) -> Option<Patch> {
    layers.rev().fold(None, |under, layer| {
        (std::str::from_utf8(&layer.bytes).ok())
            .and_then(|text| from_text(text, under))
            .or(under)
    })
}

/// `theme`'s instrument for `atom` as it stands, if it has one.
pub fn resolve(themes: &Themes, theme: &str, atom: Atom) -> Option<Patch> {
    fold(themes.layers(theme, &path(atom)).iter())
}

/// Whether `layer` is the user's file of `theme` itself.
fn own_user(layer: &Layer, theme: &str) -> bool {
    layer.theme == theme && layer.source == Source::User
}

/// `theme`'s instrument for `atom` without the user's file of that theme
/// (its bases' are in): what "As built" goes back to.
pub fn beneath(themes: &Themes, theme: &str, atom: Atom) -> Option<Patch> {
    let layers = themes.layers(theme, &path(atom));
    fold(layers.iter().filter(|l| !own_user(l, theme)))
}

/// The built-in themes' instruments, every theme's atoms in the synth's
/// bank's order ([`conductor::id`]).
static BUILT_IN: LazyLock<Vec<Patch>> = LazyLock::new(|| {
    let themes = Themes::built_in();
    (conductor::every())
        .map(|(theme, atom)| {
            resolve(&themes, theme.name, atom).unwrap_or_else(|| {
                panic!("the built-in theme {} has no {}", theme.name, path(atom))
            })
        })
        .collect()
});

/// `theme`'s built-in instrument for `atom` (Plain's: Classic's).
pub fn built_in(theme: &Theme, atom: Atom) -> Patch {
    BUILT_IN[conductor::id(theme.place(), atom).index()]
}

/// Whether the built-in `theme` has an instrument of its own for `atom`
/// (else its base's is its).
pub fn built_in_own(theme: &Theme, atom: Atom) -> bool {
    let layers = Themes::built_in().layers(theme.name, &path(atom));
    layers.first().is_some_and(|l| l.theme == theme.name)
}

/// Every built-in instrument, in the synth's bank's order.
pub fn all_built_in() -> &'static [Patch] {
    &BUILT_IN
}

/// The game's themes' instruments as `themes` have them: each one's
/// under the user's file ([`beneath`]), and the user's file read over
/// it where there is one that reads: kept.
pub fn load(themes: &Themes) -> PatchBook {
    let mut under = Vec::new();
    let mut kept = Vec::new();
    for (theme, atom) in conductor::every() {
        let layers = themes.layers(theme.name, &path(atom));
        let below = (fold(layers.iter().filter(|l| !own_user(l, theme.name))))
            .unwrap_or_else(|| built_in(theme, atom));
        under.push(below);
        let own = (layers.iter().find(|l| own_user(l, theme.name)))
            .and_then(|l| std::str::from_utf8(&l.bytes).ok())
            .and_then(|text| from_text(text, Some(below)));
        if let Some(patch) = own {
            kept.push((theme, atom, patch));
        }
    }
    PatchBook::of(under, kept)
}

/// Keeps `patch` as the user's file of `theme`'s instrument for `atom` in
/// `themes`, whole or not at all; `None` removes the user's file (the one
/// under it stands again).
pub fn save(themes: &Themes, theme: &str, atom: Atom, patch: Option<&Patch>) -> io::Result<()> {
    let Some(file) = themes.user_file(theme, &path(atom)) else {
        return Err(io::Error::other(format!("no folder for the theme {theme}")));
    };
    match patch {
        Some(p) => {
            durable::write_atomic(&crate::store::mover::current(&file), to_text(p).as_bytes())
        }
        None => crate::store::mover::remove(&file),
    }
}

/// Keeps and forgets instruments in the user's themes' folder, on a
/// thread of its own: in the order asked, one at a time ([`Writer`]). A
/// failure is said with [`crate::core::Action::Failed`].
pub struct InstrumentStore {
    writer: Writer<Job>,
}

/// A store's job: an instrument kept (or forgotten: none).
type Job = (&'static Theme, Atom, Option<Box<Patch>>);

impl InstrumentStore {
    /// A store in the user's themes' folder `dir`, saying failures to
    /// `outbox`.
    pub fn new(dir: PathBuf, outbox: Outbox) -> InstrumentStore {
        let themes = Themes::over(dir);
        let writer = Writer::new(outbox, move |(theme, atom, patch): Job| {
            save(&themes, theme.name, atom, patch.as_deref()).map_err(|e| {
                let what = if patch.is_some() { "kept" } else { "forgotten" };
                format!("The instrument {} was not {what}: {e}", atom.name())
            })
        });
        InstrumentStore { writer }
    }

    /// Keeps `patch` as `theme`'s instrument for `atom` (`None`: forgets
    /// the user's).
    pub fn keep(&self, theme: &'static Theme, atom: Atom, patch: Option<Patch>) {
        self.writer.send((theme, atom, patch.map(Box::new)));
    }
}

#[cfg(test)]
mod tests;
