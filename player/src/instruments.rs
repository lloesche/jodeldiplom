//! The instruments: the synth's sounds, each by its name, the library the
//! Synth tab makes ([`crate::library`]), knowing nothing of themes or the
//! game (a theme swaps one for another: [`crate::themes::swaps`]; the
//! jingles play them: [`crate::jingle`]). An instrument is one of two
//! kinds ([`Kind`]):
//!
//! - **A patch** of our own synth ([`jodel_synth`]): `<name>.txt`, in
//!   [`cache::PATCH`]'s schema ([`to_text`]: `engine` its engine, then
//!   each parameter of the patch that applies, `KEY = VALUE`; lines
//!   starting `#` say what it is).
//! - **Layered**: `<name>.layers`, an instrument's name a line (`#` a
//!   remark), every note struck on each (`Brass`: its saw and its phase
//!   distortion).
//!
//! The built-in ones are `player/instruments/` (one for each instrument the
//! jingles and the code play, `Brass`, and each built-in theme's own
//! variants, named after the theme: `Winter Chime`), each patch whole; the
//! user's are `instruments/` in the data folder
//! ([`crate::store::dirs::Data::instruments`]). An edit of a built-in patch
//! is read over it (a parameter it leaves out is the built-in one's); a
//! layered edit stands in its place. Editing an instrument changes it
//! wherever it is played: every theme that plays it plays the edit (a
//! theme of its own variant keeps one under a new name and swaps it in).

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use crate::library::{BuiltIn, Collection, Item};
use crate::store::cache;

/// The built-in instruments' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/instruments.rs"));
}

/// An instrument's kind: what its file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A patch of the synth: `<name>.txt`.
    Patch,
    /// Other instruments struck together: `<name>.layers`.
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

    /// The name and kind of the instrument in the file named `file`, if it
    /// is one's.
    pub(crate) fn of_file(file: &str) -> Option<(&str, Kind)> {
        crate::library::of_file::<Instrument>(file)
    }
}

/// An instrument: a patch, or the names of the instruments it strikes
/// together.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "a patch is plain data, copied as the synth's bank holds it; few instruments are held at a time"
)]
pub enum Instrument {
    /// A patch of the synth.
    Patch(Patch),
    /// The instruments it is layered of, by their names, in order.
    Layers(Vec<String>),
}

impl Instrument {
    /// Its patch, if it is one.
    pub fn patch(&self) -> Option<&Patch> {
        match self {
            Instrument::Patch(p) => Some(p),
            Instrument::Layers(_) => None,
        }
    }
}

impl Item for Instrument {
    const WHAT: &'static str = "instrument";

    type Kind = Kind;

    fn kinds() -> &'static [Kind] {
        &Kind::ALL
    }

    fn extension(kind: Kind) -> &'static str {
        kind.extension()
    }

    fn kind(&self) -> Kind {
        match self {
            Instrument::Patch(_) => Kind::Patch,
            Instrument::Layers(_) => Kind::Layered,
        }
    }

    fn built_in() -> &'static BuiltIn<Instrument> {
        static BUILT_IN: std::sync::LazyLock<BuiltIn<Instrument>> =
            std::sync::LazyLock::new(|| BuiltIn::of(built_in::FILES));
        &BUILT_IN
    }

    /// A patch read over `under`'s patch (none: over its engine's
    /// defaults, [`from_text`]); layers as they are.
    fn read(_name: &str, kind: Kind, bytes: &[u8], under: Option<&Instrument>) -> Option<Self> {
        let text = std::str::from_utf8(bytes).ok()?;
        match kind {
            Kind::Patch => {
                let under = under.and_then(Instrument::patch).copied();
                from_text(text, under).map(Instrument::Patch)
            }
            Kind::Layered => layers_from_text(text).map(Instrument::Layers),
        }
    }

    fn to_text(&self) -> String {
        match self {
            Instrument::Patch(p) => to_text(p),
            Instrument::Layers(names) => names.iter().map(|n| format!("{n}\n")).collect(),
        }
    }

    fn names(&self) -> Vec<String> {
        match self {
            Instrument::Patch(_) => Vec::new(),
            Instrument::Layers(names) => names.clone(),
        }
    }

    /// A layered instrument strikes one layer at least (a file of none
    /// would not read).
    fn whole(&self) -> bool {
        !matches!(self, Instrument::Layers(names) if names.is_empty())
    }
}

/// The instruments as read: the built-in ones and the user's over them.
pub type Instruments = Collection<Instrument>;

/// The instruments as the window lists them.
pub type Shelf = crate::library::Shelf<Instrument>;

/// An instrument in the list.
pub type Entry = crate::library::Entry<Kind>;

impl Collection<Instrument> {
    /// The instrument `name`'s patch as it stands, if it is one.
    pub fn patch(&self, name: &str) -> Option<Patch> {
        match self.get(name)? {
            Instrument::Patch(p) => Some(p),
            Instrument::Layers(_) => None,
        }
    }

    /// The patches the instrument `name` strikes, each by its instrument's
    /// name, as they stand: a patch's itself, a layered one's each layer's
    /// (a layer that is no patch there is passed over, and noted); none if
    /// it strikes none. (The game strikes them through a theme's swaps:
    /// [`crate::themes::swaps::struck`].)
    #[cfg(test)]
    pub fn patches(&self, name: &str) -> Option<Vec<(String, Patch)>> {
        let found: Vec<(String, Patch)> = match self.get(name)? {
            Instrument::Patch(p) => vec![(name.to_owned(), p)],
            Instrument::Layers(names) => (names.into_iter())
                .filter_map(|layer| {
                    let patch = self.patch(&layer);
                    if patch.is_none() {
                        crate::trace::note(format_args!(
                            "instruments: {name}'s layer {layer} is no patch: passed over"
                        ));
                    }
                    Some((layer, patch?))
                })
                .collect(),
        };
        (!found.is_empty()).then_some(found)
    }
}

/// The built-in instrument `name`'s patch, as built, if it is one.
pub fn built_in_patch(name: &str) -> Option<Patch> {
    static BUILT_IN: std::sync::LazyLock<Instruments> =
        std::sync::LazyLock::new(Instruments::built_in);
    BUILT_IN.patch(name)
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

/// The patch in an instrument's file's `text`, read over `under` (none:
/// over its engine's defaults); in any version of [`cache::PATCH`] up to
/// this player's (the user's work is kept; a built-in file has no header),
/// or none.
pub fn from_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    read_body(body, under, |_| false)
}

/// The patch in an instrument's file as the player kept them before there
/// was a library ([`from_text`]), version 1's lines naming its theme and
/// atom read past: for taking those files over ([`crate::store::rekey`],
/// [`crate::themes::migrate`]).
pub fn from_v1_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    read_body(body, under, |l| {
        version == 1 && (l.starts_with("theme ") || l.starts_with("atom "))
    })
}

/// The names in a layered instrument's file's `text`: a line each, `#` a
/// remark; none if it names none. In their order by name ([`sort_layers`]),
/// whatever the file's.
pub fn layers_from_text(text: &str) -> Option<Vec<String>> {
    let mut names: Vec<String> = (text.lines().map(str::trim))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect();
    sort_layers(&mut names);
    (!names.is_empty()).then_some(names)
}

/// A layered instrument's layers in their order by name, the way names are
/// read ([`crate::browser::natural_cmp`]): its layers all sound together,
/// so their order says nothing but where to find one.
pub fn sort_layers(names: &mut [String]) {
    names.sort_by(|a, b| crate::browser::natural_cmp(a, b));
}

#[cfg(test)]
mod tests;
