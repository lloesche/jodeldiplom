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
//! have no header (lines starting `#` say what the sound is), and each is
//! a whole patch. Version 1, the patches kept before there were themes'
//! folders, had a line naming the theme and one naming the atom after the
//! header (read past: where a file is says whose it is).
//!
//! A file is read over the instrument beneath it in its theme's layers
//! ([`super::Themes::layers`]), from the bottom up ([`Patch::from_text`]:
//! a parameter it leaves out, or one this player does not know, is the
//! one's beneath it; the bottom one is read over its engine's defaults),
//! so a file that does not read is as if it were not there. What the
//! user's file of a theme stands over is what "As built" goes back to
//! ([`split`]).
//!
//! The Synth tab keeps an instrument as the user's file of its theme and
//! forgets it by removing that ([`InstrumentStore`]), whole or not at all
//! ([`durable`]), where the data folder is now, on a thread of their own,
//! one at a time and in order.

use std::io;
use std::path::{Path, PathBuf};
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

/// The layers of the layered instrument `name` in `theme`'s layers: its
/// file `instruments/<name>.layers`, a patch's name a line, `#` a remark
/// (`Brass`: its saw and its phase distortion, every note struck on both).
/// The first of its layers that names patches there are, and at least one,
/// is taken; one that does not is noted in the trace and the one beneath
/// it read (a broken file of the user's silences nothing). None if no
/// layer has one that does.
pub fn layered(themes: &Themes, theme: &str, name: &str) -> Option<Vec<Atom>> {
    let path = format!("{INSTRUMENTS}/{name}.layers");
    themes.layers(theme, &path).into_iter().find_map(|layer| {
        let text = String::from_utf8_lossy(&layer.bytes);
        let atoms: Option<Vec<Atom>> = (text.lines().map(str::trim))
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(Atom::named)
            .collect();
        let atoms = atoms.filter(|a| !a.is_empty());
        if atoms.is_none() {
            crate::trace::note(format_args!(
                "themes: {}/{path} names no patch, or one there is none of; the one beneath it is taken",
                layer.theme
            ));
        }
        atoms
    })
}

/// The instruments a track can be played on in the theme at `place`
/// ([`Theme::place`]), as the sequencer offers them: its layered ones
/// first (`Brass`: one instrument, its layers' patches each edited on
/// its own), then every atom's.
pub fn choices(place: usize) -> &'static [crate::moment::Instrument] {
    static CHOICES: LazyLock<Vec<Vec<crate::moment::Instrument>>> = LazyLock::new(|| {
        let themes = Themes::built_in();
        (crate::theme::THEMES.iter())
            .map(|t| {
                let layered = (themes.files(t.name, INSTRUMENTS).into_iter())
                    .filter_map(|f| f.strip_suffix(".layers").map(str::to_owned))
                    .filter_map(|name| {
                        let atoms = layered(&themes, t.name, &name)?;
                        Some(crate::moment::Instrument { name, atoms })
                    });
                let atoms = Atom::ALL.map(|a| crate::moment::Instrument::named(a.name()));
                layered.chain(atoms).collect()
            })
            .collect()
    });
    &CHOICES[place.min(CHOICES.len() - 1)]
}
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
    // A built-in file has no header, so it is read by version 1's rules
    // (its theme and atom lines read past: it has none). That is harmless
    // while the patch's body is the same in every version; the day
    // `PATCH`'s body changes, a built-in layer must be read as the current
    // version (the layer's `Source` passed in here).
    let said = |l: &&str| {
        let l = l.trim_start();
        // Version 1's theme and atom: whose it was.
        let whose = version == 1 && (l.starts_with("theme ") || l.starts_with("atom "));
        // What it is (the built-in's).
        !(l.is_empty() || l.starts_with('#') || whose)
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

/// The patch a layer's file holds, read over `under`, if it reads.
fn read(layer: &Layer, under: Option<Patch>) -> Option<Patch> {
    from_text(std::str::from_utf8(&layer.bytes).ok()?, under)
}

/// The patch `layers` (the first standing first) make: each read over
/// the one beneath it, from the bottom up; one that does not read is let
/// be.
fn fold<'a>(layers: impl DoubleEndedIterator<Item = &'a Layer>) -> Option<Patch> {
    (layers.rev()).fold(None, |under, layer| read(layer, under).or(under))
}

/// Whether `layer` is the user's file of `theme` itself.
fn own_user(layer: &Layer, theme: &str) -> bool {
    layer.theme == theme && layer.source == Source::User
}

/// `theme`'s instrument for `atom` in `themes`, split at the user's file
/// of that theme: what its layers make beneath it (its bases' user files
/// in; what "As built" goes back to), and the user's file read over that
/// (none: there is none, or it does not read).
fn split(themes: &Themes, theme: &str, atom: Atom) -> (Option<Patch>, Option<Patch>) {
    let layers = themes.layers(theme, &path(atom));
    let under = fold(layers.iter().filter(|l| !own_user(l, theme)));
    let own = (layers.iter().find(|l| own_user(l, theme))).and_then(|l| read(l, under));
    (under, own)
}

/// The built-in themes' instruments, every theme's atoms in the synth's
/// bank's order ([`conductor::id`]).
static BUILT_IN: LazyLock<Vec<Patch>> = LazyLock::new(|| {
    let themes = Themes::built_in();
    (conductor::every())
        .map(|(theme, atom)| {
            split(&themes, theme.name, atom).0.unwrap_or_else(|| {
                panic!("the built-in theme {} has no {}", theme.name, path(atom))
            })
        })
        .collect()
});

/// `theme`'s built-in instrument for `atom` (Plain's: Classic's, which
/// has none of its own).
pub fn built_in(theme: &Theme, atom: Atom) -> Patch {
    BUILT_IN[conductor::id(theme.place(), atom).index()]
}

/// Every built-in instrument, in the synth's bank's order.
pub fn all_built_in() -> &'static [Patch] {
    &BUILT_IN
}

/// For the tests: whether the built-in `theme` has an instrument of its
/// own for `atom` (one it does not change is its base's).
pub fn built_in_own(theme: &Theme, atom: Atom) -> bool {
    let layers = Themes::built_in().layers(theme.name, &path(atom));
    layers.first().is_some_and(|l| l.theme == theme.name)
}

/// The game's themes' instruments as `themes` have them: each one's
/// beneath the user's file ([`split`]), and the user's file read over it
/// where there is one that reads: kept.
pub fn load(themes: &Themes) -> PatchBook {
    let mut under = Vec::new();
    let mut kept = Vec::new();
    for (theme, atom) in conductor::every() {
        let (beneath, own) = split(themes, theme.name, atom);
        under.push(beneath.unwrap_or_else(|| built_in(theme, atom)));
        if let Some(patch) = own {
            kept.push((theme, atom, patch));
        }
    }
    PatchBook::of(under, kept)
}

/// Keeps `patch` as the user's file of `theme`'s instrument for `atom` in
/// the user's themes' folder `user`, whole or not at all; `None` removes the user's file (the one
/// beneath it stands again).
pub fn save(user: &Path, theme: &str, atom: Atom, patch: Option<&Patch>) -> io::Result<()> {
    let Some(file) = super::user_file(user, theme, &path(atom)) else {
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
        let writer = Writer::new(outbox, move |(theme, atom, patch): Job| {
            save(&dir, theme.name, atom, patch.as_deref()).map_err(|e| {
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
