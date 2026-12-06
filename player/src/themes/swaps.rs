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
//! passed over (and noted). A swap swaps a whole instrument, every layer of
//! it: an instrument's layers are its own, never swapped one by one.
//!
//! The built-in themes swap in their own variants (`Winter Chime`); Plain
//! and Classic swap none. The user's file of a theme holds the user's swaps
//! alone ([`set`]).

use std::io;
use std::path::Path;

use jodel_synth::Patch;

use super::table::{self, Maps, Resolved};
use super::Themes;
use crate::instruments::{Instruments, Shelf};
use crate::theme::Theme;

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

/// Swaps `instrument` for `to` in the user's file of `theme` in the user's
/// themes' folder `user`; `None` takes the user's swap away (the one
/// beneath stands: the built-in theme's, a base's, or none).
pub fn set(user: &Path, theme: &str, instrument: &str, to: Option<&str>) -> io::Result<()> {
    table::set(user, theme, FILE, instrument, to)
}

/// Every swap of or for the instrument `from` in the user's themes in
/// `user` made one of or for `to` (the instrument renamed: its line's key
/// and its value both follow it); the themes whose file did
/// not read or could not be written, if any.
pub fn rename(user: &Path, from: &str, to: &str) -> Result<(), Vec<String>> {
    table::rename(user, FILE, (from, to), table::Names::KeysAndValues)
}

/// The built-in `theme`'s patch for the instrument `name`: the first
/// layer's (a plain one's: its patch) of what it is swapped for there, as
/// built (the libraries read anew: for tests and tools; the game's slots
/// are told the book's patches).
pub fn built_in_theme_patch(theme: &Theme, name: &str) -> Option<Patch> {
    let instruments = Instruments::built_in();
    let m = maps(&Themes::built_in(), theme.name);
    let to = resolve(&m, &Shelf::of(&instruments), name);
    instruments.get(&to.value)?.patches().next()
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
