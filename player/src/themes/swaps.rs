//! The instruments a theme plays in others' places: its `swaps.toml`
//! ([`FILE`], read through its layers: [`super::table`]), an instrument a
//! line:
//!
//! ```toml
//! Chime = "Winter Chime"
//! ```
//!
//! So a theme's jingles keep their notes and only their timbre changes:
//! every note a jingle (or the code: the diploma's sheet, the announcer)
//! plays on `Chime` plays on `Winter Chime` in Winter. An instrument no
//! theme swaps is played itself. The first line whose instrument there is
//! is taken ([`resolve`]); one naming an instrument there is none of is
//! passed over (and noted). A layered instrument strikes each of its layers
//! as the theme plays it (each swapped in its turn), so a theme's own
//! variant of a layer is heard in every layered instrument made of it
//! ([`struck`]).
//!
//! The built-in themes swap in their own variants (`Winter Chime`); Plain
//! and Classic swap none. The user's file of a theme holds the user's swaps
//! alone ([`set`]).

use std::io;
use std::path::Path;
use std::sync::LazyLock;

use jodel_synth::Patch;

use super::table::{self, Maps, Resolved};
use super::Themes;
use crate::instruments::{Instruments, Kind, Shelf};
use crate::sfx::conductor::Atom;
use crate::theme::{Theme, THEMES};

/// A theme's file of swaps.
pub const FILE: &str = "swaps.toml";

/// `theme`'s swaps in `themes`.
pub fn maps(themes: &Themes, theme: &str) -> Maps {
    Maps::of(themes, theme, FILE)
}

/// The instrument `instrument` is swapped for in `maps`' theme (itself
/// where no line swaps it for one there is in `shelf`).
pub fn resolve(maps: &Maps, shelf: &Shelf, instrument: &str) -> Resolved {
    maps.resolve(instrument, |to| shelf.entry(to).is_some())
}

/// The patches the instrument `instrument` strikes in `maps`' theme, by
/// their names: what it is swapped for, a patch; or a layered one's
/// layers, each swapped for what the theme plays it on (a layer that comes
/// to no patch is passed over, and noted). None for an instrument there is
/// none of.
pub fn struck(maps: &Maps, shelf: &Shelf, instrument: &str) -> Vec<String> {
    let swapped = resolve(maps, shelf, instrument);
    if !swapped.found {
        return Vec::new();
    }
    let patch = |name: &str| shelf.entry(name).is_some_and(|e| e.kind == Kind::Patch);
    if patch(&swapped.value) {
        return vec![swapped.value];
    }
    let layers = shelf.names(&swapped.value).unwrap_or_default();
    (layers.iter())
        .filter_map(|layer| {
            let to = resolve(maps, shelf, layer).value;
            if !patch(&to) {
                crate::trace::note(format_args!(
                    "themes: {}'s {instrument} has a layer {layer} that is no patch there: passed over",
                    maps.theme()
                ));
                return None;
            }
            Some(to)
        })
        .collect()
}

/// Swaps `instrument` for `to` in the user's file of `theme` in the user's
/// themes' folder `user`; `None` takes the user's swap away (the one
/// beneath stands: the built-in theme's, a base's, or none).
pub fn set(user: &Path, theme: &str, instrument: &str, to: Option<&str>) -> io::Result<()> {
    table::set(user, theme, FILE, instrument, to)
}

/// Every swap for the instrument `from` in the user's themes in `user`
/// made one for `to` (the instrument renamed); the themes whose file did
/// not read or could not be written, if any.
pub fn rename(user: &Path, from: &str, to: &str) -> Result<(), Vec<String>> {
    table::rename_value(user, FILE, from, to)
}

/// Each game theme's (by its place) patch for each atom as built: the
/// first patch the atom strikes there ([`struck`]).
static BUILT_IN: LazyLock<Vec<Vec<Patch>>> = LazyLock::new(|| {
    let (themes, instruments) = (Themes::built_in(), Instruments::built_in());
    let shelf = Shelf::of(&instruments);
    (THEMES.iter())
        .map(|theme| {
            let maps = maps(&themes, theme.name);
            (Atom::ALL.iter())
                .map(|atom| {
                    let name = (struck(&maps, &shelf, atom.name()).into_iter().next())
                        .unwrap_or_else(|| atom.name().to_owned());
                    instruments
                        .patch(&name)
                        .unwrap_or_else(|| panic!("the player has a built-in patch {name}"))
                })
                .collect()
        })
        .collect()
});

/// `theme`'s built-in patch for `atom`: the instrument it plays it on,
/// swaps and all.
pub fn built_in(theme: &Theme, atom: Atom) -> Patch {
    BUILT_IN[theme.place()][atom as usize]
}

/// The built-in `theme`'s patch for the instrument `name`: the first patch
/// it strikes there, as built.
#[cfg(test)]
pub(crate) fn built_in_patch(theme: &Theme, name: &str) -> Option<Patch> {
    let instruments = Instruments::built_in();
    let m = maps(&Themes::built_in(), theme.name);
    let first = struck(&m, &Shelf::of(&instruments), name)
        .into_iter()
        .next()?;
    instruments.patch(&first)
}

/// Whether the built-in `theme` swaps `instrument` in its own file (one it
/// does not is its base's, or itself).
#[cfg(test)]
pub(crate) fn built_in_own(theme: &Theme, instrument: &str) -> bool {
    let m = maps(&Themes::built_in(), theme.name);
    m.mappings(instrument)[0].from == table::Mapped::Own(super::Source::BuiltIn)
}

#[cfg(test)]
mod tests;
