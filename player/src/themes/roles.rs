//! The game's roles and the sounds a theme plays them on. A role is a
//! name the game plays a sound by: each of the conductor's atoms
//! ([`Atom`]: `Chime`, `SlamClap`), and the layered ones the moments name
//! (`Brass`). A theme maps a role to a sound of the library
//! ([`crate::sounds`]) in its `theme.toml`:
//!
//! ```toml
//! [sounds]
//! Chime = "Winter Chime"
//! ```
//!
//! A role it does not map is its base's, up its chain, and one no theme
//! maps plays the sound named like it ([`Themes::mappings`]). The first
//! mapping whose sound plays the role is taken ([`resolve`]); one naming
//! a sound there is none of, or one of the wrong kind, is passed over (and
//! noted): an atom plays a patch, a layered role a layered sound whose
//! layers are atoms' names, each played as the theme's role of that name
//! (the game's bank holds a patch a theme's atom: [`conductor::bank`]).
//!
//! The built-in themes map their own variants (`Winter Chime`); Plain and
//! Classic map none. A user's `theme.toml` adds its mappings over the
//! built-in one's ([`set_sound`]), and the game plays every theme's atoms
//! as their sounds stand ([`load`]: the user's edits of them kept over
//! them).

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::Path;
use std::sync::LazyLock;

use jodel_synth::Patch;

use super::{built_in_file, plain_name, user_file, Mapped, Mapping, Themes, MANIFEST, SOUNDS};
use crate::core::patch_book::{PatchBook, Under};
use crate::sfx::conductor::{self, Atom};
use crate::sounds::{Kind, Sound, Sounds};
use crate::theme::Theme;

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
    /// first is said, and the role is silent in the game).
    pub found: bool,
    /// The mappings that stood over it and were passed over: their sounds
    /// are not there, or do not play the role.
    pub passed: Vec<Mapping>,
}

/// The atoms the layered sound `name`'s layers are, as the game plays
/// them, if it is one and every layer is an atom's name.
fn layer_atoms(sounds: &Sounds, name: &str) -> Option<Vec<Atom>> {
    let Some(Sound::Layers(names)) = sounds.sound(name) else {
        return None;
    };
    let atoms: Option<Vec<Atom>> = names.iter().map(|n| Atom::named(n)).collect();
    if atoms.is_none() {
        crate::trace::note(format_args!(
            "themes: the layered sound {name} has a layer the game has no role of: it is not played"
        ));
    }
    atoms
}

/// Whether the sound `sound` plays `role` in the game: an atom's, a
/// patch; a layered role's, a layered sound of atoms ([`layer_atoms`]).
fn plays(sounds: &Sounds, role: &str, sound: &str) -> bool {
    match Atom::named(role) {
        Some(_) => sounds.patch(sound).is_some(),
        None => layer_atoms(sounds, sound).is_some(),
    }
}

/// The sound `role` plays in `theme`: the first of its mappings whose
/// sound plays it ([`Themes::mappings`]); none's does, the first.
pub fn resolve(themes: &Themes, theme: &str, role: &str) -> RoleSound {
    let mappings = themes.mappings(theme, role);
    let sounds = themes.sounds();
    let at = mappings.iter().position(|m| plays(sounds, role, &m.sound));
    let k = at.unwrap_or(0);
    for passed in &mappings[..k] {
        crate::trace::note(format_args!(
            "themes: {theme} maps {role} to {}, which does not play it: passed over",
            passed.sound
        ));
    }
    let taken = mappings[k].clone();
    RoleSound {
        role: role.to_owned(),
        sound: taken.sound,
        from: taken.from,
        found: at.is_some(),
        passed: mappings[..k].to_vec(),
    }
}

/// The layered roles: the built-in layered sounds' names (`Brass`), and
/// what `theme`'s layers map that is no atom's.
fn layered_roles(themes: &Themes, theme: &str) -> BTreeSet<String> {
    let built = (Sounds::built_in().list().into_iter())
        .filter(|e| e.kind == Kind::Layered)
        .map(|e| e.name);
    let mapped = (themes.mapped_roles(theme).into_iter()).filter(|r| Atom::named(r).is_none());
    built.chain(mapped).collect()
}

/// Every role in `theme`: the atoms' in their order, then the layered
/// ones in their names'.
pub fn roles(themes: &Themes, theme: &str) -> Vec<String> {
    let atoms = Atom::ALL.into_iter().map(|a| a.name().to_owned());
    atoms.chain(layered_roles(themes, theme)).collect()
}

/// Every role in `theme` with the sound it plays ([`roles`],
/// [`resolve`]): what the Themes tab lists.
pub fn role_sounds(themes: &Themes, theme: &str) -> Vec<RoleSound> {
    (roles(themes, theme).iter())
        .map(|role| resolve(themes, theme, role))
        .collect()
}

/// The atoms the layered role `name` strikes in `theme` (`Brass`: its
/// saw and its phase distortion), if it has a sound that plays it.
pub fn layered(themes: &Themes, theme: &str, name: &str) -> Option<Vec<Atom>> {
    let role = resolve(themes, theme, name);
    role.found
        .then(|| layer_atoms(themes.sounds(), &role.sound))
        .flatten()
}

/// The sound `atom` plays in `theme` and its patch as it stands. An atom
/// has a built-in sound named like it, so there is always one: where no
/// mapping's sound plays it, that one as built.
pub fn patch(themes: &Themes, theme: &str, atom: Atom) -> (String, Patch) {
    let role = resolve(themes, theme, atom.name());
    let found = role.found.then(|| themes.sounds().patch(&role.sound));
    match found.flatten() {
        Some(p) => (role.sound, p),
        None => (atom.name().to_owned(), as_built(atom)),
    }
}

/// The built-in sound named like `atom`, as built.
fn as_built(atom: Atom) -> Patch {
    match Sounds::built_in().as_built(atom.name()) {
        Some(Sound::Patch(p)) => p,
        _ => panic!("there is no built-in sound {}", atom.name()),
    }
}

/// The game's themes' atoms as `themes` have them ([`conductor::every`]):
/// each one's sound ([`patch`]) beneath the user's edit of it (as built,
/// the user's own sound as it is), and the user's edit read over it where
/// there is one that reads: kept.
pub fn load(themes: &Themes) -> PatchBook {
    let sounds = themes.sounds();
    let mut slots = Vec::new();
    let mut unders: Vec<Under> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut kept = Vec::new();
    for (theme, atom) in conductor::every() {
        let (name, now) = patch(themes, theme.name, atom);
        let k = *at.entry(name.clone()).or_insert_with(|| {
            let (built, mine) = sounds.split(&name);
            let built = built.as_ref().and_then(Sound::patch).copied();
            let mine = mine.as_ref().and_then(Sound::patch).copied();
            if let (Some(_), Some(p)) = (built, mine) {
                kept.push((name.clone(), p));
            }
            unders.push(Under {
                name: name.clone(),
                patch: built.unwrap_or(now),
                own: built.is_none(),
            });
            unders.len() - 1
        });
        slots.push(k);
    }
    PatchBook::of(slots, unders, kept)
}

/// The built-in themes' atoms, as built, in the synth's bank's order.
static BUILT_IN: LazyLock<PatchBook> = LazyLock::new(|| load(&Themes::built_in()));

/// The built-in themes' atoms as built: a book with nothing edited or
/// kept.
pub fn built_in_book() -> PatchBook {
    BUILT_IN.clone()
}

/// `theme`'s built-in patch for `atom` (Plain's: Classic's, which maps
/// no role).
pub fn built_in(theme: &Theme, atom: Atom) -> Patch {
    BUILT_IN.under(theme, atom)
}

/// Whether the built-in `theme` maps `atom` to a sound of its own (one it
/// does not map is its base's).
pub fn built_in_own(theme: &Theme, atom: Atom) -> bool {
    let first = Themes::built_in().mappings(theme.name, atom.name());
    first[0].from == Mapped::Own(super::Source::BuiltIn)
}

/// The instruments a track can be played on in the built-in theme at
/// `place` ([`Theme::place`]), as the sequencer offers them: its layered
/// ones first (`Brass`: one instrument, its layers' patches each edited
/// on its own), then every atom's.
pub fn choices(place: usize) -> &'static [crate::moment::Instrument] {
    static CHOICES: LazyLock<Vec<Vec<crate::moment::Instrument>>> = LazyLock::new(|| {
        let themes = Themes::built_in();
        (crate::theme::THEMES.iter())
            .map(|t| {
                let layered = (layered_roles(&themes, t.name).into_iter()).filter_map(|name| {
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

/// The user's `theme.toml` of `theme` in the user's themes' folder `user`
/// as a table: theirs if there is one (refused if it does not read: it is
/// left as it is), else the built-in one's without its `[sounds]` (a
/// user's table holds the user's mappings alone); and the built-in one
/// that way, to compare.
pub(super) fn manifest_table(
    user: &Path,
    theme: &str,
) -> io::Result<(toml::Table, Option<toml::Table>)> {
    let parse = |bytes: &[u8]| -> io::Result<toml::Table> {
        let text = std::str::from_utf8(bytes).map_err(io::Error::other)?;
        toml::from_str(text).map_err(|e| {
            io::Error::other(format!(
                "{theme}/{MANIFEST} does not read ({e}): left as it is"
            ))
        })
    };
    let built = match built_in_file(theme, MANIFEST) {
        Some(bytes) => {
            let mut table = parse(bytes)?;
            table.remove(SOUNDS);
            Some(table)
        }
        None => None,
    };
    let file = user_file(user, theme, MANIFEST)
        .ok_or_else(|| io::Error::other(format!("{theme:?} cannot be a theme's name")))?;
    let mine = match crate::store::mover::read(&file) {
        Ok(bytes) => parse(&bytes)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => built
            .clone()
            .ok_or_else(|| io::Error::other(format!("there is no theme {theme}")))?,
        Err(e) => return Err(e),
    };
    Ok((mine, built))
}

/// Writes `table` as the user's `theme.toml` of `theme`, or removes the
/// user's file where it says nothing the built-in one (`built`) does not.
fn write_manifest(
    user: &Path,
    theme: &str,
    table: &toml::Table,
    built: Option<&toml::Table>,
) -> io::Result<()> {
    let file = user_file(user, theme, MANIFEST)
        .ok_or_else(|| io::Error::other(format!("{theme:?} cannot be a theme's name")))?;
    if built == Some(table) {
        return crate::store::mover::remove(&file);
    }
    let text = toml::to_string(table).map_err(io::Error::other)?;
    durable::write_atomic(&crate::store::mover::current(&file), text.as_bytes())
}

/// The `[sounds]` table of `table`, made if it has none.
fn sounds_table(table: &mut toml::Table) -> io::Result<&mut toml::Table> {
    let entry = (table.entry(SOUNDS)).or_insert_with(|| toml::Value::Table(toml::Table::new()));
    entry
        .as_table_mut()
        .ok_or_else(|| io::Error::other(format!("[{SOUNDS}] is not a table: left as it is")))
}

/// Maps `role` to the sound `sound` in the user's `theme.toml` of `theme`
/// in the user's themes' folder `user` (made from the built-in one's name
/// and base where there is none), whole or not at all; `None` takes the
/// user's mapping away (the one beneath stands: the built-in theme's, a
/// base's, or the sound named like the role). A sound there is none of may
/// be named: it is passed over until there is one ([`resolve`]). A user's
/// file left saying nothing of its own goes.
pub fn set_sound(user: &Path, theme: &str, role: &str, sound: Option<&str>) -> io::Result<()> {
    if !plain_name(role) {
        return Err(io::Error::other(format!("{role:?} cannot be a role")));
    }
    if let Some(name) = sound {
        crate::sounds::check_name(name)
            .map_err(|why| io::Error::other(format!("{name:?} cannot be a sound's name: {why}")))?;
    }
    let (mut table, built) = manifest_table(user, theme)?;
    let map = sounds_table(&mut table)?;
    match sound {
        Some(name) => {
            map.insert(role.to_owned(), toml::Value::String(name.to_owned()));
        }
        None => {
            map.remove(role);
        }
    }
    if map.is_empty() {
        table.remove(SOUNDS);
    }
    write_manifest(user, theme, &table, built.as_ref())
}

/// Every mapping to the sound `from` in the user's themes in `user` made
/// one to `to` (the sound renamed), each theme's file whole or not at
/// all.
pub fn rename_sound(user: &Path, from: &str, to: &str) -> io::Result<()> {
    for theme in crate::store::mover::names(user) {
        let Some(file) = user_file(user, &theme, MANIFEST) else {
            continue;
        };
        if crate::store::mover::read(&file).is_err() {
            continue;
        }
        let (mut table, built) = manifest_table(user, &theme)?;
        let Some(map) = table.get_mut(SOUNDS).and_then(toml::Value::as_table_mut) else {
            continue;
        };
        let mut changed = false;
        for (_, sound) in map.iter_mut() {
            if sound.as_str() == Some(from) {
                *sound = toml::Value::String(to.to_owned());
                changed = true;
            }
        }
        if changed {
            write_manifest(user, &theme, &table, built.as_ref())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
