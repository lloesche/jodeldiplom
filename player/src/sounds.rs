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
//!   atoms (`Chime`, `SlamClap`), `Brass`, and each built-in theme's own
//!   variants, named after the theme (`Winter Chime`, `Halloween Pop`).
//!   Each patch is whole: read over its engine's defaults.
//! - **The user's sounds**, in the data folder (`sounds/`,
//!   [`crate::store::dirs::Data::sounds`]). One named like a built-in
//!   sound, of its kind, is the user's edit of it ([`Origin::Edited`]): a
//!   patch is read over the built-in one (a parameter it leaves out is the
//!   built-in one's), a layered one stands in its place; removed, the
//!   sound is as built again. One with a name of its own is a sound of the
//!   user's ([`Origin::Own`]), a patch read over its engine's defaults. A
//!   file that does not read is as if it were not there (an edit's
//!   built-in sound stands), and so is one of the other kind than the
//!   built-in sound of its name (a stray `Brass.txt` beside `Brass`).
//!
//! A sound's name is exactly its file's: names differing in case alone are
//! one sound's to the library (a new one is refused: [`Sounds::clash`]),
//! but a file the user makes by hand under another case than the built-in
//! sound's (`chime.txt`) is a sound of its own, not an edit of `Chime`.
//!
//! [`Sounds`] reads the library (the user's folder listed once:
//! [`Sounds::scan`]); [`Library`] writes the user's folder, whole or not
//! at all ([`durable`]), where the data folder is now
//! ([`crate::store::mover`]). Editing a sound changes it wherever it is
//! played: every theme that plays it plays the edit (a theme of its own
//! variant is a sound kept under a new name and mapped to the role).

mod library;
mod shelf;

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

pub use library::Library;
pub use shelf::Shelf;

use crate::store::cache;

/// The built-in sounds' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/sounds.rs"));
}

/// A sound's kind: what its file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A patch of the synth: `<name>.txt`.
    Patch,
    /// Other sounds struck together: `<name>.layers`.
    Layered,
}

impl Kind {
    /// Both kinds, a patch's first.
    pub const ALL: [Kind; 2] = [Kind::Patch, Kind::Layered];

    /// The extension of its files.
    pub fn extension(self) -> &'static str {
        match self {
            Kind::Patch => "txt",
            Kind::Layered => "layers",
        }
    }

    /// The kind whose files have `extension`.
    pub(crate) fn of_extension(extension: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.extension() == extension)
    }

    /// The name and kind of the sound in the file named `file`, if it is
    /// one's.
    pub(crate) fn of_file(file: &str) -> Option<(&str, Kind)> {
        let (name, extension) = file.rsplit_once('.')?;
        Some((name, Kind::of_extension(extension)?))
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
    /// names differing only in case are one sound's).
    Taken(String),
    /// There is no sound of that name.
    Missing(String),
    /// New sounds written together are given that name twice (case
    /// aside).
    Twice(String),
    /// It is a built-in sound: it can be edited and set back as built, not
    /// deleted or renamed.
    BuiltIn(String),
    /// It is the user's own sound: there is nothing to set it back to.
    Own(String),
    /// An edit of a built-in sound is of the other kind than it.
    Kind(String),
    /// The file system's.
    Io(io::Error),
    /// Renamed, but these themes (their files did not read or could not be
    /// written) still map the old name.
    Remap(Vec<String>),
}

impl fmt::Display for SoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SoundError::Name(name, why) => write!(f, "{name:?} cannot be a sound's name: {why}"),
            SoundError::Taken(name) => write!(f, "there is a sound named {name} already"),
            SoundError::Missing(name) => write!(f, "there is no sound named {name}"),
            SoundError::Twice(name) => write!(f, "{name} would be written twice"),
            SoundError::BuiltIn(name) => write!(f, "{name} is built in"),
            SoundError::Own(name) => write!(f, "{name} is your own: it has no built-in sound"),
            SoundError::Kind(name) => write!(f, "{name} is built in as another kind of sound"),
            SoundError::Io(e) => e.fmt(f),
            SoundError::Remap(themes) => {
                write!(
                    f,
                    "these themes still map its old name: {}",
                    themes.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for SoundError {}

impl From<io::Error> for SoundError {
    fn from(e: io::Error) -> SoundError {
        SoundError::Io(e)
    }
}

/// Whether `name` may be a sound's ([`crate::store::names::check`]); else
/// why not.
pub fn check_name(name: &str) -> Result<(), &'static str> {
    crate::store::names::check(name)
}

/// `patch` as a user's file has it, in [`cache::PATCH`]'s version.
pub fn to_text(patch: &Patch) -> String {
    cache::PATCH.wrap(&patch.to_text())
}

/// The patch in `body` (its lines, `#` remarks and those `skip` says
/// passed over), read over `under` (none: over its engine's defaults).
fn read_body(body: &str, under: Option<Patch>, skip: impl Fn(&str) -> bool) -> Option<Patch> {
    let said = |l: &&str| {
        let l = l.trim_start();
        !(l.is_empty() || l.starts_with('#') || skip(l))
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

/// The patch in a sound's file's `text`, read over `under` (none: over its
/// engine's defaults); in any version of [`cache::PATCH`] up to this
/// player's (the user's work is kept; a built-in file has no header), or
/// none.
pub fn from_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    read_body(body, under, |_| false)
}

/// The patch in an instrument's file as the player kept them before there
/// was a sound library ([`from_text`]), version 1's lines naming its theme
/// and atom read past: for taking those files over
/// ([`crate::store::rekey`], [`crate::themes::migrate`]).
pub fn from_v1_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    read_body(body, under, |l| {
        version == 1 && (l.starts_with("theme ") || l.starts_with("atom "))
    })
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

/// The built-in sounds: each name's kind and bytes, in their files'
/// order, and each name by its lower case.
struct BuiltIn {
    sounds: Vec<(&'static str, Kind, &'static [u8])>,
    lower: HashMap<String, &'static str>,
}

static BUILT_IN: LazyLock<BuiltIn> = LazyLock::new(|| {
    let sounds: Vec<(&'static str, Kind, &'static [u8])> = (built_in::FILES.iter())
        .filter_map(|(file, bytes)| {
            let (name, kind) = Kind::of_file(file)?;
            Some((name, kind, *bytes))
        })
        .collect();
    let lower = (sounds.iter())
        .map(|(name, ..)| (name.to_lowercase(), *name))
        .collect();
    BuiltIn { sounds, lower }
});

/// The built-in sound `name`'s file: its kind and bytes (a patch's first,
/// were there both).
fn built_in_file(name: &str) -> Option<(Kind, &'static [u8])> {
    (BUILT_IN.sounds.iter())
        .find(|(n, ..)| *n == name)
        .map(|(_, kind, bytes)| (*kind, *bytes))
}

/// The user's folder as last listed ([`Sounds::scan`]): each sound's name
/// and the kinds of its files, and the names by their lower case (more
/// than one on a file system that tells case apart).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Index {
    files: HashMap<String, Vec<Kind>>,
    lower: HashMap<String, Vec<String>>,
}

impl Index {
    /// The folder `dir` listed, wherever it is now.
    fn of(dir: &Path) -> Index {
        let mut index = Index::default();
        for file in crate::store::mover::names(dir) {
            if durable::is_temporary(&file) {
                continue;
            }
            let Some((name, kind)) = Kind::of_file(&file) else {
                continue;
            };
            if check_name(name).is_err() {
                continue;
            }
            let kinds = index.files.entry(name.to_owned()).or_default();
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
            let spelled = index.lower.entry(name.to_lowercase()).or_default();
            if !spelled.iter().any(|n| n == name) {
                spelled.push(name.to_owned());
            }
        }
        index
    }
}

/// The sound library as read: the built-in sounds, and the user's over
/// them ([`Sounds::over`]), their folder listed when it is made
/// ([`Sounds::scan`]); their files are read when asked for, wherever the
/// data folder is now. [`Library`] writes them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sounds {
    /// The user's sounds' folder, if there is one.
    user: Option<PathBuf>,
    /// It as last listed.
    index: Index,
}

impl Sounds {
    /// The built-in sounds alone: as built.
    pub fn built_in() -> Sounds {
        Sounds::default()
    }

    /// The user's sounds in the folder `user` over the built-in ones, the
    /// folder listed now.
    pub fn over(user: impl Into<PathBuf>) -> Sounds {
        let mut sounds = Sounds {
            user: Some(user.into()),
            index: Index::default(),
        };
        sounds.scan();
        sounds
    }

    /// The user's folder listed again (after it changed).
    pub fn scan(&mut self) {
        self.index = self.user.as_deref().map(Index::of).unwrap_or_default();
    }

    /// The user's sounds' folder, if there is one.
    pub fn folder(&self) -> Option<&Path> {
        self.user.as_deref()
    }

    /// The kind of the user's file of `name` that counts: the built-in
    /// sound's kind if there is one, else a patch's before a layered
    /// one's.
    fn user_kind(&self, name: &str) -> Option<Kind> {
        let kinds = self.index.files.get(name)?;
        match built_in_file(name) {
            Some((kind, _)) => kinds.contains(&kind).then_some(kind),
            None => Kind::ALL.into_iter().find(|k| kinds.contains(k)),
        }
    }

    /// Where the user's file of kind `kind` for `name` is (there or not).
    fn user_path(&self, name: &str, kind: Kind) -> Option<PathBuf> {
        let dir = self.user.as_deref()?;
        Some(dir.join(format!("{name}.{}", kind.extension())))
    }

    /// The user's file of `name` that counts: its kind and bytes.
    fn user_bytes(&self, name: &str) -> Option<(Kind, Vec<u8>)> {
        let kind = self.user_kind(name)?;
        let bytes = crate::store::mover::read(&self.user_path(name, kind)?).ok()?;
        Some((kind, bytes))
    }

    /// Every sound there is: the built-in ones (edited or not) in their
    /// names' order, then the user's own in theirs (case aside).
    pub fn list(&self) -> Vec<Entry> {
        let mut list: Vec<Entry> = (BUILT_IN.sounds.iter())
            .map(|(name, kind, _)| Entry {
                name: (*name).to_owned(),
                kind: *kind,
                origin: match self.user_kind(name) {
                    Some(_) => Origin::Edited,
                    None => Origin::BuiltIn,
                },
            })
            .collect();
        let mut own: Vec<Entry> = (self.index.files.keys())
            .filter(|name| built_in_file(name).is_none())
            .filter_map(|name| {
                Some(Entry {
                    name: name.clone(),
                    kind: self.user_kind(name)?,
                    origin: Origin::Own,
                })
            })
            .collect();
        own.sort_by_cached_key(|e| (e.name.to_lowercase(), e.name.clone()));
        list.extend(own);
        list
    }

    /// The sound `name` in the list, if there is one.
    pub fn entry(&self, name: &str) -> Option<Entry> {
        let built = built_in_file(name).map(|(kind, _)| kind);
        let user = self.user_kind(name);
        let (kind, origin) = match (built, user) {
            (Some(kind), Some(_)) => (kind, Origin::Edited),
            (Some(kind), None) => (kind, Origin::BuiltIn),
            (None, Some(kind)) => (kind, Origin::Own),
            (None, None) => return None,
        };
        Some(Entry {
            name: name.to_owned(),
            kind,
            origin,
        })
    }

    /// The name of a sound there is whose name is `name` but for case
    /// (`name` itself if it is one), if there is one: a new sound cannot
    /// have it.
    pub fn clash(&self, name: &str) -> Option<String> {
        if self.entry(name).is_some() {
            return Some(name.to_owned());
        }
        let lower = name.to_lowercase();
        let built = BUILT_IN.lower.get(&lower).map(|n| (*n).to_owned());
        built.or_else(|| self.index.lower.get(&lower)?.first().cloned())
    }

    /// The name of a user's file spelled otherwise than `name` but for
    /// case, if there is one (`chime.txt` beside the built-in `Chime`: on
    /// a file system that does not tell case apart, writing `Chime.txt`
    /// would write over it).
    pub(crate) fn user_clash(&self, name: &str) -> Option<String> {
        let spelled = self.index.lower.get(&name.to_lowercase())?;
        spelled.iter().find(|n| *n != name).cloned()
    }

    /// Whether a new sound of the user's may be named `name`: a name a file
    /// can have that no sound has, case aside ([`Library::save_as`]
    /// refuses what this refuses).
    pub fn check_new(&self, name: &str) -> Result<(), SoundError> {
        check_name(name).map_err(|why| SoundError::Name(name.to_owned(), why))?;
        match self.clash(name) {
            Some(there) => Err(SoundError::Taken(there)),
            None => Ok(()),
        }
    }

    /// Whether new sounds of the user's may be named `names`, written
    /// together: each as [`Sounds::check_new`] checks it, and none given
    /// twice (case aside).
    pub fn check_new_all(&self, names: &[&str]) -> Result<(), SoundError> {
        for (k, name) in names.iter().enumerate() {
            self.check_new(name)?;
            let lower = name.to_lowercase();
            if names[..k].iter().any(|m| m.to_lowercase() == lower) {
                return Err(SoundError::Twice((*name).to_owned()));
            }
        }
        Ok(())
    }

    /// Whether the user's own sound `from` may be renamed `to` (to its own
    /// name, or the same in another case, too: [`Library::rename`] refuses
    /// what this refuses).
    pub fn check_rename(&self, from: &str, to: &str) -> Result<(), SoundError> {
        check_name(to).map_err(|why| SoundError::Name(to.to_owned(), why))?;
        match self.entry(from).map(|e| e.origin) {
            None => return Err(SoundError::Missing(from.to_owned())),
            Some(Origin::BuiltIn | Origin::Edited) => {
                return Err(SoundError::BuiltIn(from.to_owned()))
            }
            Some(Origin::Own) => {}
        }
        if from == to {
            return Ok(());
        }
        let other = self.clash(to).filter(|n| n != from);
        let user = self.user_clash(to).filter(|n| n != from);
        match other.or(user) {
            Some(there) => Err(SoundError::Taken(there)),
            None => Ok(()),
        }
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
    /// none, or it does not read).
    pub fn split(&self, name: &str) -> (Option<Sound>, Option<Sound>) {
        let built = self.as_built(name);
        let Some((kind, bytes)) = self.user_bytes(name) else {
            return (built, None);
        };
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

#[cfg(test)]
mod tests;
