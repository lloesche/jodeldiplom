//! The sound library: the synth's sounds, each by its name, knowing
//! nothing of themes or the game (the themes say which sound plays each of
//! the game's roles: [`crate::themes::roles`]). A sound is one of two
//! kinds ([`Kind`]):
//!
//! - **A patch** of our own synth ([`jodel_synth`]): `<name>.txt`, in
//!   [`cache::PATCH`]'s schema ([`to_text`]: `engine` its engine, then
//!   each parameter of the patch that applies, `KEY = VALUE`; lines
//!   starting `#` say what it is).
//! - **Layered**: `<name>.layers`, a sound's name a line (`#` a remark),
//!   every note struck on each (`Brass`: its saw and its phase
//!   distortion).
//!
//! The sounds come in two layers, read one file at a time:
//!
//! - **The built-in sounds**, compiled into the player (`player/sounds/`,
//!   embedded by the build script): one named like each of the game's
//!   atoms ([`crate::sfx::conductor::Atom`]: `Chime`, `SlamClap`), `Brass`,
//!   and each built-in theme's own variants, named after the theme
//!   (`Winter Chime`, `Halloween Pop`). Each patch is whole: read over its
//!   engine's defaults.
//! - **The user's sounds**, in the data folder (`sounds/`,
//!   [`crate::store::dirs::Data::sounds`]). One named like a built-in
//!   sound is the user's edit of it ([`Origin::Edited`]): a patch is read
//!   over the built-in one (a parameter it leaves out is the built-in
//!   one's), a layered one stands in its place; removed, the sound is as
//!   built again. One with a name of its own is a sound of the user's
//!   ([`Origin::Own`]), a patch read over its engine's defaults. A file
//!   that does not read is as if it were not there (an edit's built-in
//!   sound stands), and so is one of the other kind than the built-in
//!   sound of its name.
//!
//! [`Sounds`] is the one way the library is read: the sounds there are
//! ([`Sounds::list`]), each as it stands ([`Sounds::sound`]) and as built
//! ([`Sounds::as_built`]). They are written whole or not at all
//! ([`durable`]), where the data folder is now ([`crate::store::mover`]):
//! kept ([`save`]), kept under a new name ([`save_as`]), set back as built
//! ([`revert`]), and the user's own deleted ([`delete`]) and renamed
//! ([`rename`]); the app does it on a thread of its own, in the order
//! asked ([`crate::store::library::LibraryStore`]).

use std::borrow::Cow;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use crate::store::cache;

/// The built-in sounds' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/sounds.rs"));
}

/// The longest name a sound may have, in characters.
pub const NAME_MAX: usize = 64;

/// A sound's kind: what its file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A patch of the synth: `<name>.txt`.
    Patch,
    /// Other sounds struck together: `<name>.layers`.
    Layered,
}

impl Kind {
    /// Both kinds, the one a name's files are looked for first first.
    pub const ALL: [Kind; 2] = [Kind::Patch, Kind::Layered];

    /// The extension of its files.
    pub fn extension(self) -> &'static str {
        match self {
            Kind::Patch => "txt",
            Kind::Layered => "layers",
        }
    }

    /// The kind whose files have `extension`.
    fn of_extension(extension: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.extension() == extension)
    }
}

/// Where a sound comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Built in, not edited.
    BuiltIn,
    /// Built in, with the user's file over it.
    Edited,
    /// The user's own: no built-in sound of its name.
    Own,
}

/// A sound in the library's list ([`Sounds::list`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Its name.
    pub name: String,
    /// Its kind.
    pub kind: Kind,
    /// Where it comes from.
    pub origin: Origin,
}

/// A sound: a patch, or the names of the sounds it strikes together.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "a patch is plain data, copied as the synth's bank holds it; few sounds are held at a time"
)]
pub enum Sound {
    /// A patch of the synth.
    Patch(Patch),
    /// The sounds it is layered of, by their names, in order.
    Layers(Vec<String>),
}

impl Sound {
    /// Its kind.
    pub fn kind(&self) -> Kind {
        match self {
            Sound::Patch(_) => Kind::Patch,
            Sound::Layers(_) => Kind::Layered,
        }
    }

    /// Its patch, if it is one.
    pub fn patch(&self) -> Option<&Patch> {
        match self {
            Sound::Patch(p) => Some(p),
            Sound::Layers(_) => None,
        }
    }

    /// It as its file has it.
    pub fn to_text(&self) -> String {
        match self {
            Sound::Patch(p) => to_text(p),
            Sound::Layers(names) => names.iter().map(|n| format!("{n}\n")).collect(),
        }
    }
}

/// Why the library refused a change.
#[derive(Debug)]
pub enum SoundError {
    /// The name cannot be a sound's: why.
    Name(String, &'static str),
    /// A sound of that name is there already (its name as it is there:
    /// names differing only in case are the same on some file systems).
    Taken(String),
    /// There is no sound of that name.
    Missing(String),
    /// It is a built-in sound: it can be edited and set back as built, not
    /// deleted or renamed.
    BuiltIn(String),
    /// An edit of a built-in sound is of the other kind than it.
    Kind(String),
    /// The file system's.
    Io(io::Error),
}

impl fmt::Display for SoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SoundError::Name(name, why) => write!(f, "{name:?} cannot be a sound's name: {why}"),
            SoundError::Taken(name) => write!(f, "there is a sound named {name} already"),
            SoundError::Missing(name) => write!(f, "there is no sound named {name}"),
            SoundError::BuiltIn(name) => write!(f, "{name} is built in"),
            SoundError::Kind(name) => write!(f, "{name} is built in as another kind of sound"),
            SoundError::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SoundError {}

impl From<io::Error> for SoundError {
    fn from(e: io::Error) -> SoundError {
        SoundError::Io(e)
    }
}

/// Whether `name` may be a sound's: not empty, no longer than
/// [`NAME_MAX`], no space at either end, not hidden or a remark (`.` or
/// `#` first), no `.` last, no folder and no character a file system
/// refuses in it, not a name Windows keeps for its devices; else why not.
pub fn check_name(name: &str) -> Result<(), &'static str> {
    if name.is_empty() {
        return Err("it is empty");
    }
    if name.chars().count() > NAME_MAX {
        return Err("it is too long");
    }
    if name.trim() != name {
        return Err("it starts or ends with a space");
    }
    if name.starts_with(['.', '#']) || name.ends_with('.') {
        return Err("it starts with . or #, or ends with .");
    }
    if !crate::themes::plain_name(name) {
        return Err("a file's name cannot hold it");
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.ends_with(|c: char| c.is_ascii_digit()));
    if device {
        return Err("Windows keeps it for a device");
    }
    Ok(())
}

/// `name` checked ([`check_name`]), as the library refuses it.
fn checked(name: &str) -> Result<(), SoundError> {
    check_name(name).map_err(|why| SoundError::Name(name.to_owned(), why))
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
    // `PATCH`'s body changes, a built-in file must be read as the current
    // version.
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

/// The names in a layered sound's file's `text`: a line each, `#` a
/// remark; none if it names none.
pub fn layers_from_text(text: &str) -> Option<Vec<String>> {
    let names: Vec<String> = (text.lines().map(str::trim))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect();
    (!names.is_empty()).then_some(names)
}

/// The sound in a file of `kind` holding `bytes`, read over `under` (a
/// patch's: [`from_text`]), if it reads.
fn read(kind: Kind, bytes: &[u8], under: Option<Patch>) -> Option<Sound> {
    let text = std::str::from_utf8(bytes).ok()?;
    match kind {
        Kind::Patch => from_text(text, under).map(Sound::Patch),
        Kind::Layered => layers_from_text(text).map(Sound::Layers),
    }
}

/// The built-in sound `name`'s file: its kind and bytes.
fn built_in_file(name: &str) -> Option<(Kind, &'static [u8])> {
    Kind::ALL.into_iter().find_map(|kind| {
        let file = format!("{name}.{}", kind.extension());
        (built_in::FILES.iter())
            .find(|(path, _)| *path == file)
            .map(|(_, bytes)| (kind, *bytes))
    })
}

/// The built-in sounds' names and kinds, in their files' order.
fn built_in_names() -> impl Iterator<Item = (&'static str, Kind)> {
    (built_in::FILES.iter()).filter_map(|(path, _)| {
        let (name, extension) = path.rsplit_once('.')?;
        Some((name, Kind::of_extension(extension)?))
    })
}

/// The sound library: the built-in sounds, and the user's over them
/// ([`Sounds::over`]). Cheap to make: the user's files are read when
/// asked for, wherever the data folder is now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sounds {
    /// The user's sounds' folder, if there is one.
    user: Option<PathBuf>,
}

impl Sounds {
    /// The built-in sounds alone: as built.
    pub fn built_in() -> Sounds {
        Sounds { user: None }
    }

    /// The user's sounds in the folder `user` over the built-in ones.
    pub fn over(user: impl Into<PathBuf>) -> Sounds {
        Sounds {
            user: Some(user.into()),
        }
    }

    /// The user's sounds' folder, if there is one.
    pub fn folder(&self) -> Option<&Path> {
        self.user.as_deref()
    }

    /// Where the user's file of kind `kind` for the sound `name` is (there
    /// or not), if the name can be a sound's.
    fn user_file(&self, name: &str, kind: Kind) -> Option<PathBuf> {
        let dir = self.user.as_deref()?;
        check_name(name).ok()?;
        Some(dir.join(format!("{name}.{}", kind.extension())))
    }

    /// The user's file for the sound `name`: its kind and bytes (a patch's
    /// first, where there are both). Only a file named exactly so: on a
    /// file system that does not tell case apart, another sound's file
    /// would open under it.
    fn user_bytes(&self, name: &str) -> Option<(Kind, Cow<'static, [u8]>)> {
        let listed = crate::store::mover::names(self.user.as_deref()?);
        Kind::ALL.into_iter().find_map(|kind| {
            let file = self.user_file(name, kind)?;
            let listed_so = listed
                .iter()
                .any(|n| file.file_name().is_some_and(|f| f == n.as_str()));
            if !listed_so {
                return None;
            }
            let bytes = crate::store::mover::read(&file).ok()?;
            Some((kind, Cow::Owned(bytes)))
        })
    }

    /// The user's sounds' names and kinds, each once (a patch's where
    /// there are both), in the folder's order.
    fn user_names(&self) -> Vec<(String, Kind)> {
        let Some(dir) = self.user.as_deref() else {
            return Vec::new();
        };
        let mut found: Vec<(String, Kind)> = Vec::new();
        for file in crate::store::mover::names(dir) {
            if durable::is_temporary(&file) {
                continue;
            }
            let Some((name, extension)) = file.rsplit_once('.') else {
                continue;
            };
            let Some(kind) = Kind::of_extension(extension) else {
                continue;
            };
            if check_name(name).is_err() {
                continue;
            }
            match found.iter_mut().find(|(n, _)| n == name) {
                Some(at) if kind == Kind::Patch => at.1 = kind,
                Some(_) => {}
                None => found.push((name.to_owned(), kind)),
            }
        }
        found
    }

    /// Every sound there is: the built-in ones (edited or not) in their
    /// names' order, then the user's own in theirs (case aside).
    pub fn list(&self) -> Vec<Entry> {
        let user = self.user_names();
        let mut list: Vec<Entry> = built_in_names()
            .map(|(name, kind)| {
                let edited = user.iter().any(|(n, k)| n == name && *k == kind);
                Entry {
                    name: name.to_owned(),
                    kind,
                    origin: if edited {
                        Origin::Edited
                    } else {
                        Origin::BuiltIn
                    },
                }
            })
            .collect();
        let mut own: Vec<Entry> = (user.into_iter())
            .filter(|(name, _)| built_in_file(name).is_none())
            .map(|(name, kind)| Entry {
                name,
                kind,
                origin: Origin::Own,
            })
            .collect();
        own.sort_by_cached_key(|e| (e.name.to_lowercase(), e.name.clone()));
        list.extend(own);
        list
    }

    /// The sound `name` in the list, if there is one.
    pub fn entry(&self, name: &str) -> Option<Entry> {
        let built = built_in_file(name).map(|(kind, _)| kind);
        let user = self.user_bytes(name).map(|(kind, _)| kind);
        match (built, user) {
            (Some(kind), Some(u)) if u == kind => Some((kind, Origin::Edited)),
            (Some(kind), _) => Some((kind, Origin::BuiltIn)),
            (None, Some(kind)) => Some((kind, Origin::Own)),
            (None, None) => None,
        }
        .map(|(kind, origin)| Entry {
            name: name.to_owned(),
            kind,
            origin,
        })
    }

    /// The name of the sound there is whose name is `name` but for case,
    /// if there is one (a new sound cannot have it).
    pub fn clash(&self, name: &str) -> Option<String> {
        let lower = name.to_lowercase();
        let built = built_in_names().map(|(n, _)| n.to_owned());
        let user = self.user_names().into_iter().map(|(n, _)| n);
        built.chain(user).find(|n| n.to_lowercase() == lower)
    }

    /// The sound `name` as built, if it is a built-in one.
    pub fn as_built(&self, name: &str) -> Option<Sound> {
        let (kind, bytes) = built_in_file(name)?;
        let sound = read(kind, bytes, None);
        if sound.is_none() {
            crate::trace::note(format_args!("sounds: the built-in {name} does not read"));
        }
        sound
    }

    /// The sound `name` split at the user's file: as built (none: it is
    /// the user's own), and the user's file read over that (none: there is
    /// none, or it does not read, or it is of the other kind than the
    /// built-in one).
    pub fn split(&self, name: &str) -> (Option<Sound>, Option<Sound>) {
        let built = self.as_built(name);
        let Some((kind, bytes)) = self.user_bytes(name) else {
            return (built, None);
        };
        if built.as_ref().is_some_and(|b| b.kind() != kind) {
            crate::trace::note(format_args!(
                "sounds: the user's {name} is of another kind than the built-in one: passed over"
            ));
            return (built, None);
        }
        let under = built.as_ref().and_then(Sound::patch).copied();
        let mine = read(kind, &bytes, under);
        if mine.is_none() {
            crate::trace::note(format_args!(
                "sounds: the user's {name} does not read: passed over"
            ));
        }
        (built, mine)
    }

    /// The sound `name` as it stands: the user's file over the built-in
    /// one, or either alone; none if neither reads.
    pub fn sound(&self, name: &str) -> Option<Sound> {
        let (built, mine) = self.split(name);
        mine.or(built)
    }

    /// The sound `name`'s patch as it stands, if it is a patch.
    pub fn patch(&self, name: &str) -> Option<Patch> {
        match self.sound(name)? {
            Sound::Patch(p) => Some(p),
            Sound::Layers(_) => None,
        }
    }

    /// The patches the sound `name` strikes, each by its sound's name, as
    /// they stand: a patch's itself, a layered sound's each layer's (a
    /// layer that is no patch there is passed over, and noted); none if
    /// it strikes none.
    pub fn patches(&self, name: &str) -> Option<Vec<(String, Patch)>> {
        let found: Vec<(String, Patch)> = match self.sound(name)? {
            Sound::Patch(p) => vec![(name.to_owned(), p)],
            Sound::Layers(names) => (names.into_iter())
                .filter_map(|layer| {
                    let patch = self.patch(&layer);
                    if patch.is_none() {
                        crate::trace::note(format_args!(
                            "sounds: {name}'s layer {layer} is no patch: passed over"
                        ));
                    }
                    Some((layer, patch?))
                })
                .collect(),
        };
        (!found.is_empty()).then_some(found)
    }
}

/// The library's user folder, or the failure of a change without one.
fn folder(sounds: &Sounds) -> Result<&Path, SoundError> {
    sounds
        .folder()
        .ok_or_else(|| SoundError::Io(io::Error::other("there is no folder for the user's sounds")))
}

/// Writes `sound` as the user's file of `name` (whole or not at all,
/// where the data folder is now), and removes the user's file of the other
/// kind if there is one.
fn write(sounds: &Sounds, name: &str, sound: &Sound) -> Result<(), SoundError> {
    let kind = sound.kind();
    let Some(file) = sounds.user_file(name, kind) else {
        return Err(SoundError::Name(
            name.to_owned(),
            "a file's name cannot hold it",
        ));
    };
    durable::write_atomic(
        &crate::store::mover::current(&file),
        sound.to_text().as_bytes(),
    )?;
    for other in Kind::ALL.into_iter().filter(|k| *k != kind) {
        if let Some(file) = sounds.user_file(name, other) {
            crate::store::mover::remove(&file)?;
        }
    }
    Ok(())
}

/// Keeps `sound` as the sound `name` in the user's folder of `sounds`: an
/// edit of the built-in sound of that name (of its kind), or the user's
/// own sound (new, or kept again).
pub fn save(sounds: &Sounds, name: &str, sound: &Sound) -> Result<(), SoundError> {
    folder(sounds)?;
    checked(name)?;
    if built_in_file(name).is_some_and(|(kind, _)| kind != sound.kind()) {
        return Err(SoundError::Kind(name.to_owned()));
    }
    if sounds.entry(name).is_none() {
        if let Some(there) = sounds.clash(name) {
            return Err(SoundError::Taken(there));
        }
    }
    write(sounds, name, sound)
}

/// Keeps `sound` as a new sound of the user's named `name`: refused if a
/// sound has that name (case aside) already.
pub fn save_as(sounds: &Sounds, name: &str, sound: &Sound) -> Result<(), SoundError> {
    folder(sounds)?;
    checked(name)?;
    if let Some(there) = sounds.clash(name) {
        return Err(SoundError::Taken(there));
    }
    write(sounds, name, sound)
}

/// The built-in sound `name` as built again: the user's file of it gone
/// (none there is no failure). The user's own sound is not set back
/// (it has nothing beneath it: [`delete`] it).
pub fn revert(sounds: &Sounds, name: &str) -> Result<(), SoundError> {
    folder(sounds)?;
    match sounds.entry(name).map(|e| e.origin) {
        Some(Origin::Own) => Err(SoundError::Missing(format!("{name} as built"))),
        _ => remove_user_files(sounds, name),
    }
}

/// Removes the user's files of `name`, of both kinds.
fn remove_user_files(sounds: &Sounds, name: &str) -> Result<(), SoundError> {
    for kind in Kind::ALL {
        if let Some(file) = sounds.user_file(name, kind) {
            crate::store::mover::remove(&file)?;
        }
    }
    Ok(())
}

/// Deletes the user's own sound `name` (a built-in one can only be set
/// back as built).
pub fn delete(sounds: &Sounds, name: &str) -> Result<(), SoundError> {
    folder(sounds)?;
    match sounds.entry(name).map(|e| e.origin) {
        None => Err(SoundError::Missing(name.to_owned())),
        Some(Origin::BuiltIn | Origin::Edited) => Err(SoundError::BuiltIn(name.to_owned())),
        Some(Origin::Own) => remove_user_files(sounds, name),
    }
}

/// Renames the user's own sound `from` to `to` (a name no sound has, case
/// aside, but `from` itself), its file written under the new name before
/// the old one goes (a crash between leaves both: nothing is lost).
pub fn rename(sounds: &Sounds, from: &str, to: &str) -> Result<(), SoundError> {
    folder(sounds)?;
    checked(to)?;
    match sounds.entry(from).map(|e| e.origin) {
        None => return Err(SoundError::Missing(from.to_owned())),
        Some(Origin::BuiltIn | Origin::Edited) => return Err(SoundError::BuiltIn(from.to_owned())),
        Some(Origin::Own) => {}
    }
    if from == to {
        return Ok(());
    }
    if let Some(there) = sounds.clash(to).filter(|n| n != from) {
        return Err(SoundError::Taken(there));
    }
    let Some((kind, bytes)) = sounds.user_bytes(from) else {
        return Err(SoundError::Missing(from.to_owned()));
    };
    let (Some(old), Some(new)) = (sounds.user_file(from, kind), sounds.user_file(to, kind)) else {
        return Err(SoundError::Name(
            to.to_owned(),
            "a file's name cannot hold it",
        ));
    };
    let (old, new) = (
        crate::store::mover::locate(&old),
        crate::store::mover::current(&new),
    );
    // Names differing in case alone are one file on some file systems:
    // that one is renamed in place (on the others, it is two names).
    if from.to_lowercase() == to.to_lowercase() && old.parent() == new.parent() {
        return Ok(durable::rename_durable(&old, &new)?);
    }
    // Its bytes as they are (its remarks kept).
    durable::write_atomic(&new, &bytes)?;
    remove_user_files(sounds, from)
}

#[cfg(test)]
mod tests;
