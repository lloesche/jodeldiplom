//! The game's roles and the sounds a theme plays them on. A role is a
//! name the game plays a sound by: each of the conductor's atoms
//! ([`Atom`]: `Chime`, `SlamClap`), and the layered ones the moments name
//! (`Brass`). A theme maps a role to a sound of the library
//! ([`crate::sounds`]) in its `sounds.toml` ([`FILE`]), a role a line:
//!
//! ```toml
//! Chime = "Winter Chime"
//! ```
//!
//! The file is read in all of the theme's layers ([`Maps`]), role by role:
//! the user's mapping stands over the built-in theme's, which stands over
//! its base's, up its chain, and a role no theme maps plays the sound
//! named like it. The first mapping whose sound plays the role is taken
//! ([`resolve`]); one naming a sound there is none of, or one of the wrong
//! kind, is passed over (and noted): an atom plays a patch, a layered role
//! a layered sound whose layers are atoms' names, each played as the
//! theme's role of that name (the game's bank holds a patch a theme's
//! atom: [`conductor::bank`]).
//!
//! The built-in themes map their own variants (`Winter Chime`); Plain and
//! Classic map none. The user's file of a theme holds the user's mappings
//! alone ([`set_sound`]). The game plays every theme's atoms on their
//! sounds ([`RoleBank`], made by [`load`]), each as the sounds' book has
//! it ([`crate::core::sound_book`]).

use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use jodel_synth::Patch;

use super::catalog::Catalog;
use super::{built_in_file, user_file, Source, Themes, MANIFEST};
use crate::core::sound_book::SoundBook;
use crate::sfx::conductor::{self, Atom};
use crate::sounds::{Kind, Sound, Sounds};
use crate::store::names;
use crate::theme::Theme;

/// A theme's file mapping roles to sounds.
pub const FILE: &str = "sounds.toml";

/// A role's sound as one theme's file maps it ([`Maps::mappings`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// The sound's name.
    pub sound: String,
    /// Where the mapping is.
    pub from: Mapped,
}

/// Where a role's mapping is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mapped {
    /// In the theme's own file: the user's or the built-in one.
    Own(Source),
    /// In a base's (`theme`), up the theme's chain.
    Base {
        /// The base.
        theme: String,
        /// Its user's or its built-in file.
        source: Source,
    },
    /// No theme maps it: the sound named like the role.
    Default,
}

/// A role in a theme, and the sound it plays ([`resolve`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleSound {
    /// The role.
    pub role: String,
    /// The sound it plays.
    pub sound: String,
    /// Where the mapping to it is.
    pub from: Mapped,
    /// Whether the sound plays the role (none of its mappings' does: the
    /// first is said, and the role is silent in the game; an atom always
    /// has one, its built-in sound).
    pub found: bool,
    /// The mappings that stood over it and were passed over: their sounds
    /// are not there, or do not play the role.
    pub passed: Vec<Mapping>,
}

impl RoleSound {
    /// The atom it is, if it is an atom's role (else a layered one).
    pub fn atom(&self) -> Option<Atom> {
        Atom::named(&self.role)
    }

    /// Whether the user's file of its theme maps it (the mapping standing,
    /// or one passed over): what a set-back takes away.
    pub fn user_mapped(&self) -> bool {
        let mine = Mapped::Own(Source::User);
        self.from == mine || self.passed.iter().any(|m| m.from == mine)
    }
}

/// The role mappings in `bytes` (a theme's file): each role and its
/// sound's name, in the file's order; one that is not a name, and a file
/// that does not read, noted in the trace and passed over.
fn parse(theme: &str, bytes: &[u8]) -> Vec<(String, String)> {
    let table = std::str::from_utf8(bytes)
        .map_err(|e| e.to_string())
        .and_then(|t| toml::from_str::<toml::Table>(t).map_err(|e| e.to_string()));
    let table = table.unwrap_or_else(|e| {
        crate::trace::note(format_args!("themes: {theme}/{FILE} does not read: {e}"));
        toml::Table::new()
    });
    (table.into_iter())
        .filter_map(|(role, sound)| match sound.as_str() {
            Some(s) if names::check(&role).is_ok() && names::check(s).is_ok() => {
                Some((role, s.to_owned()))
            }
            _ => {
                crate::trace::note(format_args!(
                    "themes: {theme}/{FILE}: {role} is not mapped to a sound's name: passed over"
                ));
                None
            }
        })
        .collect()
}

/// One file's mappings: each role and its sound's name, in the file's
/// order.
type RoleMap = Vec<(String, String)>;

/// A theme's mappings as its layers have them: each layer's file (the
/// one that stands first first) read once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maps {
    /// The theme.
    theme: String,
    /// Each file: its theme, where it is, its mappings.
    files: Vec<(String, Source, RoleMap)>,
}

impl Maps {
    /// `theme`'s mappings in `themes`.
    pub fn of(themes: &Themes, theme: &str) -> Maps {
        let files = (themes.layers(theme, FILE).into_iter())
            .map(|l| {
                let map = parse(&l.theme, &l.bytes);
                (l.theme, l.source, map)
            })
            .collect();
        Maps {
            theme: theme.to_owned(),
            files,
        }
    }

    /// Every mapping of `role`, the one that stands first first; last the
    /// sound named like the role ([`Mapped::Default`]).
    pub fn mappings(&self, role: &str) -> Vec<Mapping> {
        let mut found: Vec<Mapping> = (self.files.iter())
            .filter_map(|(theme, source, map)| {
                let (_, sound) = map.iter().find(|(r, _)| r == role)?;
                let from = if *theme == self.theme {
                    Mapped::Own(*source)
                } else {
                    Mapped::Base {
                        theme: theme.clone(),
                        source: *source,
                    }
                };
                Some(Mapping {
                    sound: sound.clone(),
                    from,
                })
            })
            .collect();
        found.push(Mapping {
            sound: role.to_owned(),
            from: Mapped::Default,
        });
        found
    }

    /// Every role mapped, each once, in order.
    pub fn roles(&self) -> BTreeSet<String> {
        (self.files.iter())
            .flat_map(|(_, _, map)| map.iter().map(|(r, _)| r.clone()))
            .collect()
    }
}

/// What a sound plays a role with, as read once: an atom's patch, or a
/// layered role's atoms.
#[expect(
    clippy::large_enum_variant,
    reason = "made and taken apart at once, one at a time"
)]
enum Played {
    Patch(Patch),
    Atoms(Vec<Atom>),
}

/// The atoms `sound`'s layers are, as the game plays them, if every
/// layer is an atom's name.
fn layer_atoms(name: &str, layers: &[String]) -> Option<Vec<Atom>> {
    let atoms: Option<Vec<Atom>> = layers.iter().map(|n| Atom::named(n)).collect();
    if atoms.is_none() {
        crate::trace::note(format_args!(
            "themes: the layered sound {name} has a layer the game has no role of: it is not played"
        ));
    }
    atoms
}

/// What the sound `sound` plays `role` with in the game, read once (an
/// atom's, a patch; a layered role's, a layered sound of atoms), if it
/// plays it.
fn playable(sounds: &Sounds, role: &str, sound: &str) -> Option<Played> {
    match (Atom::named(role), sounds.sound(sound)?) {
        (Some(_), Sound::Patch(p)) => Some(Played::Patch(p)),
        (None, Sound::Layers(layers)) => layer_atoms(sound, &layers).map(Played::Atoms),
        _ => None,
    }
}

/// The sound `role` plays in `maps`' theme: the first of its mappings
/// whose sound plays it (and what it plays it with); none's does, the
/// first.
fn resolve_in(sounds: &Sounds, maps: &Maps, role: &str) -> (RoleSound, Option<Played>) {
    let mappings = maps.mappings(role);
    let found = (mappings.iter().enumerate())
        .find_map(|(k, m)| Some((k, playable(sounds, role, &m.sound)?)));
    let k = found.as_ref().map_or(0, |(k, _)| *k);
    for passed in &mappings[..k] {
        crate::trace::note(format_args!(
            "themes: {} maps {role} to {}, which does not play it: passed over",
            maps.theme, passed.sound
        ));
    }
    let taken = mappings[k].clone();
    let role = RoleSound {
        role: role.to_owned(),
        sound: taken.sound,
        from: taken.from,
        found: found.is_some(),
        passed: mappings[..k].to_vec(),
    };
    (role, found.map(|(_, played)| played))
}

/// The sound `role` plays in `theme` of `themes`, from `sounds` ([`Maps`],
/// [`resolve_in`]).
pub fn resolve(themes: &Themes, sounds: &Sounds, theme: &str, role: &str) -> RoleSound {
    resolve_in(sounds, &Maps::of(themes, theme), role).0
}

/// The layered roles: the built-in layered sounds' names (`Brass`), and
/// what `maps` maps that is no atom's.
fn layered_roles(maps: &Maps) -> BTreeSet<String> {
    let built = (Sounds::built_in().list().into_iter())
        .filter(|e| e.kind == Kind::Layered)
        .map(|e| e.name);
    let mapped = (maps.roles().into_iter()).filter(|r| Atom::named(r).is_none());
    built.chain(mapped).collect()
}

/// Every role in `maps`' theme: the atoms' in their order, then the
/// layered ones in their names'.
pub fn roles(maps: &Maps) -> Vec<String> {
    let atoms = Atom::ALL.into_iter().map(|a| a.name().to_owned());
    atoms.chain(layered_roles(maps)).collect()
}

/// Every role in `theme` with the sound it plays from `sounds` ([`roles`],
/// [`resolve`]), and the layered ones a sound plays with the atoms each
/// strikes, in one pass over the theme's files: what the Themes tab lists
/// and the game's bank is made of ([`RoleBank::from_catalog`]).
pub fn resolve_theme(
    themes: &Themes,
    sounds: &Sounds,
    theme: &str,
) -> (Vec<RoleSound>, LayeredRoles) {
    let maps = Maps::of(themes, theme);
    let mut layered = LayeredRoles::new();
    let roles = (roles(&maps).into_iter())
        .map(|role| {
            let (sound, played) = resolve_in(sounds, &maps, &role);
            if let Some(Played::Atoms(atoms)) = played {
                layered.push((role, atoms));
            }
            sound
        })
        .collect();
    (roles, layered)
}

/// Every role in `theme` with the sound it plays ([`resolve_theme`]).
pub fn role_sounds(themes: &Themes, sounds: &Sounds, theme: &str) -> Vec<RoleSound> {
    resolve_theme(themes, sounds, theme).0
}

/// The atoms the layered role `name` strikes in `theme` from `sounds`
/// (`Brass`: its saw and its phase distortion), if it has a sound that
/// plays it.
pub fn layered(themes: &Themes, sounds: &Sounds, theme: &str, name: &str) -> Option<Vec<Atom>> {
    match resolve_in(sounds, &Maps::of(themes, theme), name).1? {
        Played::Atoms(atoms) => Some(atoms),
        Played::Patch(_) => None,
    }
}

/// The built-in sound named like `atom`, as built: there is one for every
/// atom, in the player itself (its tests read every one).
fn built_in_sound(atom: Atom) -> Patch {
    let sound = Sounds::built_in().as_built(atom.name());
    match sound {
        Some(Sound::Patch(p)) => p,
        _ => unreachable!("the player has a built-in sound {}", atom.name()),
    }
}

/// The sound `atom` plays in `maps`' theme and its patch as read for it;
/// the built-in sound named like the atom where none plays it (a file
/// gone between the listing and the read).
fn atom_patch(sounds: &Sounds, maps: &Maps, atom: Atom) -> (String, Patch) {
    match resolve_in(sounds, maps, atom.name()) {
        (role, Some(Played::Patch(p))) => (role.sound, p),
        _ => (atom.name().to_owned(), built_in_sound(atom)),
    }
}

/// The sound `atom` plays in `theme` and its patch as `sounds` has it.
pub fn patch(themes: &Themes, sounds: &Sounds, theme: &str, atom: Atom) -> (String, Patch) {
    atom_patch(sounds, &Maps::of(themes, theme), atom)
}

/// A theme's layered roles, each with the atoms it strikes there.
pub type LayeredRoles = Vec<(String, Vec<Atom>)>;

/// The sound each of the game's themes' atoms is played on, in the
/// synth's bank's order ([`conductor::id`]): what the game reads its
/// patches through (from the sounds' book: [`RoleBank::patch`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleBank {
    sounds: Arc<[String]>,
    /// Each game theme's (by its place) layered roles and the atoms each
    /// strikes there.
    layered: Arc<[LayeredRoles]>,
}

impl Default for RoleBank {
    /// The built-in themes' roles.
    fn default() -> RoleBank {
        BUILT_IN.0.clone()
    }
}

impl RoleBank {
    /// The sound `theme`'s `atom` is played on.
    pub fn sound(&self, theme: &Theme, atom: Atom) -> &str {
        &self.sounds[conductor::id(theme.place(), atom).index()]
    }

    /// The atoms the layered role `name` strikes in `theme` (what a
    /// moment's instrument of that name plays: [`layered`]), if a sound
    /// plays it there.
    pub fn layered(&self, theme: &Theme, name: &str) -> Option<&[Atom]> {
        let roles = self.layered.get(theme.place())?;
        let (_, atoms) = roles.iter().find(|(role, _)| role == name)?;
        Some(atoms)
    }

    /// `theme`'s layered roles a sound plays there, each with the atoms
    /// it strikes, by their names' order.
    pub fn layered_roles(&self, theme: &Theme) -> &[(String, Vec<Atom>)] {
        self.layered.get(theme.place()).map_or(&[], Vec::as_slice)
    }

    /// `theme`'s `atom`'s patch as `book` has its sound (edited, kept or
    /// as built); the built-in theme's own where the book has no such
    /// sound (one gone since the bank was made).
    pub fn patch(&self, book: &SoundBook, theme: &Theme, atom: Atom) -> Patch {
        book.patch(self.sound(theme, atom))
            .unwrap_or_else(|| built_in(theme, atom))
    }
}

impl RoleBank {
    /// The game's themes' roles as `catalog` resolved them (one pass, one
    /// source): the sound each atom is played on (the one named like it
    /// where none plays it), and the atoms each layered role strikes.
    pub fn from_catalog(catalog: &Catalog) -> RoleBank {
        let names = (conductor::every())
            .map(|(theme, atom)| {
                (catalog.theme(theme.name))
                    .and_then(|t| t.roles.iter().find(|r| r.atom() == Some(atom)))
                    .filter(|r| r.found)
                    .map_or_else(|| atom.name().to_owned(), |r| r.sound.clone())
            })
            .collect();
        let layered = (crate::theme::THEMES.iter())
            .map(|t| {
                catalog
                    .theme(t.name)
                    .map_or_else(Vec::new, |e| e.layered.clone())
            })
            .collect();
        RoleBank {
            sounds: names,
            layered,
        }
    }
}

/// The game's themes' roles as `themes` map them to `sounds`: the sound
/// each atom is played on, and the atoms each layered role strikes
/// ([`RoleBank::from_catalog`] of the themes' [`Catalog`]), for the tests.
#[cfg(test)]
pub fn load(themes: &Themes, sounds: &Sounds) -> RoleBank {
    RoleBank::from_catalog(&Catalog::read(themes, sounds))
}

/// The built-in themes' roles, and every atom's patch in them, in the
/// synth's bank's order.
static BUILT_IN: LazyLock<(RoleBank, Vec<Patch>)> = LazyLock::new(|| {
    let (themes, sounds) = (Themes::built_in(), Sounds::built_in());
    let bank = RoleBank::from_catalog(&Catalog::default());
    let patches = (conductor::every())
        .map(|(theme, atom)| patch(&themes, &sounds, theme.name, atom).1)
        .collect();
    (bank, patches)
});

/// `theme`'s built-in patch for `atom` (Plain's: Classic's, which maps
/// no role).
pub fn built_in(theme: &Theme, atom: Atom) -> Patch {
    BUILT_IN.1[conductor::id(theme.place(), atom).index()]
}

/// Whether the built-in `theme` maps `atom` to a sound of its own (one it
/// does not map is its base's).
pub fn built_in_own(theme: &Theme, atom: Atom) -> bool {
    let maps = Maps::of(&Themes::built_in(), theme.name);
    maps.mappings(atom.name())[0].from == Mapped::Own(Source::BuiltIn)
}

/// The instruments a track can be played on in `theme` as `bank` has its
/// roles (the user's mappings with the built-in ones), as the sequencer
/// offers them: its layered ones first, by name (`Brass`: one
/// instrument, its layers' patches each its own sound), then every
/// atom's. A layered role the user maps is among them as the game plays
/// it, so the instrument stepper steps from where a track is.
pub fn choices(bank: &RoleBank, theme: &Theme) -> Vec<crate::moment::Instrument> {
    let layered =
        (bank.layered_roles(theme).iter()).map(|(name, atoms)| crate::moment::Instrument {
            name: name.clone(),
            atoms: atoms.clone(),
        });
    let atoms = Atom::ALL.map(|a| crate::moment::Instrument::named(a.name()));
    layered.chain(atoms).collect()
}

/// The user's mappings of `theme` in the user's themes' folder `user`, as
/// a table (none there: an empty one); refused if the file does not read
/// (it is left as it is).
pub(super) fn user_table(user: &Path, theme: &str) -> io::Result<toml::Table> {
    let file = user_file(user, theme, FILE)
        .ok_or_else(|| io::Error::other(format!("{theme:?} cannot be a theme's name")))?;
    match crate::store::mover::read(&file) {
        Ok(bytes) => {
            let text = std::str::from_utf8(&bytes).map_err(io::Error::other)?;
            toml::from_str(text).map_err(|e| {
                io::Error::other(format!("{theme}/{FILE} does not read ({e}): left as it is"))
            })
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(toml::Table::new()),
        Err(e) => Err(e),
    }
}

/// The text of a theme's file holding the mappings `table`.
pub(super) fn table_text(table: &toml::Table) -> io::Result<String> {
    toml::to_string(table).map_err(io::Error::other)
}

/// Writes `table` as the user's mappings of `theme`, whole or not at
/// all; an empty one removes the user's file.
fn write_table(user: &Path, theme: &str, table: &toml::Table) -> io::Result<()> {
    let file = user_file(user, theme, FILE)
        .ok_or_else(|| io::Error::other(format!("{theme:?} cannot be a theme's name")))?;
    if table.is_empty() {
        return crate::store::mover::remove(&file);
    }
    let at = crate::store::mover::current(&file);
    durable::write_atomic(&at, table_text(table)?.as_bytes())
}

/// Maps `role` to the sound `sound` in the user's file of `theme` in the
/// user's themes' folder `user`; `None` takes the user's mapping away
/// (the one beneath stands: the built-in theme's, a base's, or the sound
/// named like the role). A sound there is none of may be named: it is
/// passed over until there is one ([`resolve`]).
pub fn set_sound(user: &Path, theme: &str, role: &str, sound: Option<&str>) -> io::Result<()> {
    let name = |n: &str, what: &str| {
        names::check(n).map_err(|why| io::Error::other(format!("{n:?} cannot be {what}: {why}")))
    };
    name(role, "a role")?;
    if let Some(s) = sound {
        name(s, "a sound's name")?;
    }
    let mine =
        user_file(user, theme, MANIFEST).is_some_and(|f| crate::store::mover::read(&f).is_ok());
    if !mine && built_in_file(theme, MANIFEST).is_none() {
        return Err(io::Error::other(format!("there is no theme {theme}")));
    }
    let mut table = user_table(user, theme)?;
    match sound {
        Some(s) => {
            table.insert(role.to_owned(), toml::Value::String(s.to_owned()));
        }
        None => {
            table.remove(role);
        }
    }
    write_table(user, theme, &table)
}

/// Every mapping to the sound `from` in the user's themes in `user` made
/// one to `to` (the sound renamed), each theme's file whole or not at
/// all. A theme whose file does not read or cannot be written is noted and
/// let be; they are given at the end (each theme's name).
pub fn rename_sound(user: &Path, from: &str, to: &str) -> Result<(), Vec<String>> {
    let mut failed = Vec::new();
    for theme in crate::store::mover::names(user) {
        let Some(file) = user_file(user, &theme, FILE) else {
            continue;
        };
        if crate::store::mover::read(&file).is_err() {
            continue;
        }
        let done = user_table(user, &theme).and_then(|mut table| {
            let mut changed = false;
            for (_, sound) in table.iter_mut() {
                if sound.as_str() == Some(from) {
                    *sound = toml::Value::String(to.to_owned());
                    changed = true;
                }
            }
            if changed {
                write_table(user, &theme, &table)?;
            }
            Ok(())
        });
        if let Err(e) = done {
            crate::trace::note(format_args!("themes: {theme}/{FILE}: {e}"));
            failed.push(theme);
        }
    }
    match failed.is_empty() {
        true => Ok(()),
        false => Err(failed),
    }
}

#[cfg(test)]
mod tests;
