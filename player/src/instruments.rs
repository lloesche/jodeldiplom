//! The instruments: the synth's sounds, each by its name, the library the
//! Synth tab makes ([`crate::library`]), knowing nothing of themes or the
//! game (a theme swaps one for another: [`crate::themes::swaps`]; the
//! jingles play them: [`crate::jingle`]).
//!
//! An instrument is one to [`MOST_LAYERS`] sounds struck together, its
//! layers ([`Layer`]: a short label and a patch of our own synth,
//! [`jodel_synth`]), every one held in the instrument's own file: no
//! instrument names another. A layer taken from another instrument is a
//! copy of it as it was then; that one's later edits are its own. Its
//! layers all sound together, so they are kept in their order by label
//! ([`crate::browser::natural_cmp`]), easy to find; an instrument of one
//! layer is plain, that layer labelled as the instrument.
//!
//! Its file is `<name>.txt`, in [`cache::PATCH`]'s schema
//! ([`Instrument::to_text`]): a plain one's patch, `engine` its engine,
//! then each parameter of the patch that applies, `KEY = VALUE`; several
//! layers, a section each, starting with its line `layer <label>`, then
//! its patch the same way. Lines starting `#` say what it is. A section's
//! patch starts at its `engine` line; the lines before it are the
//! section's own (none is read yet: a later one may name what it was
//! copied from).
//!
//! The built-in ones are `player/instruments/` (one for each instrument the
//! jingles and the code play, and each built-in theme's own variants,
//! named after the theme: `Winter Chime`), each whole; the user's are
//! `instruments/` in the data folder
//! ([`crate::store::dirs::Data::instruments`]). An edit of a built-in one
//! is read over it (a parameter a layer leaves out is the built-in layer's
//! of its label). Editing an instrument changes it wherever it is played:
//! every theme that plays it plays the edit (a theme of its own variant
//! keeps one under a new name and swaps it in).

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use crate::library::{BuiltIn, Collection, Item};
use crate::store::cache;

/// The built-in instruments' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/instruments.rs"));
}

/// The most layers an instrument has: a six-note chord of them is half the
/// synth's voices.
pub const MOST_LAYERS: usize = 8;

/// How a layer's section starts in an instrument's file.
const LAYER: &str = "layer ";

/// One of an instrument's sounds: its label (unique in its instrument)
/// and its patch.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// What it is called in its instrument.
    pub label: String,
    /// Its patch.
    pub patch: Patch,
}

/// An instrument: its layers, one to [`MOST_LAYERS`], in their order by
/// label, no two labelled alike; a plain one's labelled as the instrument.
/// Only made whole ([`Instrument::new`], [`Instrument::joined`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Instrument {
    layers: Vec<Layer>,
}

/// Whether `label` may be a layer's: a name a file could have
/// ([`crate::store::names::check`]: no line breaks, nothing at its ends
/// that would be lost).
fn sound_label(label: &str) -> bool {
    crate::store::names::check(label).is_ok()
}

/// `wish`, or numbered where one of `layers` has it (`Chime 2`; `Chime 3`
/// for a `Chime 2` taken: numbered from its name without its number): the
/// first label none of them has.
fn free_label(layers: &[Layer], wish: &str) -> String {
    let free = |l: &String| layers.iter().all(|m| m.label != *l);
    let base = (wish.rsplit_once(' '))
        .filter(|(_, n)| n.parse::<u32>().is_ok())
        .map_or(wish, |(base, _)| base);
    std::iter::once(wish.to_owned())
        .chain((2..).map(|n| format!("{base} {n}")))
        .find(free)
        .expect("fewer layers than numbers")
}

impl Instrument {
    /// The instrument `name` of the one layer `patch`.
    pub fn plain(name: &str, patch: Patch) -> Instrument {
        let label = name.to_owned();
        Instrument {
            layers: vec![Layer { label, patch }],
        }
    }

    /// The instrument `name` of `layers`, in their order by label (one
    /// alone labelled `name`); none if there are none, more than
    /// [`MOST_LAYERS`], two labelled alike, or a label that cannot be one.
    pub fn new(name: &str, mut layers: Vec<Layer>) -> Option<Instrument> {
        if let [one] = layers.as_mut_slice() {
            name.clone_into(&mut one.label);
        }
        layers.sort_by(|a, b| crate::browser::natural_cmp(&a.label, &b.label));
        let alike = layers.windows(2).any(|w| w[0].label == w[1].label);
        let whole = (1..=MOST_LAYERS).contains(&layers.len())
            && !alike
            && layers.iter().all(|l| sound_label(&l.label));
        whole.then_some(Instrument { layers })
    }

    /// The instrument `name` of `layers` and `more` (each of `more`
    /// labelled clear of the others, `Chime 2` beside a `Chime`), and the
    /// labels `more` was given, in their order by label; refused past
    /// [`MOST_LAYERS`], said.
    pub fn joined(
        name: &str,
        mut layers: Vec<Layer>,
        more: Vec<Layer>,
    ) -> Result<(Instrument, Vec<String>), String> {
        let n = layers.len() + more.len();
        if n > MOST_LAYERS {
            return Err(format!(
                "{name} would have {n} layers: an instrument has {MOST_LAYERS} at most"
            ));
        }
        let kept: Vec<String> = layers.iter().map(|l| l.label.clone()).collect();
        for mut layer in more {
            layer.label = free_label(&layers, &layer.label);
            layers.push(layer);
        }
        let made = Instrument::new(name, layers)
            .ok_or_else(|| format!("{name}'s layers cannot be labelled so"))?;
        let given = (made.labels().into_iter())
            .filter(|l| !kept.contains(l))
            .collect();
        Ok((made, given))
    }

    /// Its layers, in their order by label.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Its layers' labels, in their order.
    pub fn labels(&self) -> Vec<String> {
        self.layers.iter().map(|l| l.label.clone()).collect()
    }

    /// Its layer labelled `label`, if it has one.
    pub fn layer(&self, label: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.label == label)
    }

    /// Its layers' patches, in their order.
    pub fn patches(&self) -> impl Iterator<Item = Patch> + '_ {
        self.layers.iter().map(|l| l.patch)
    }

    /// Its patch, if it is plain.
    pub fn plain_patch(&self) -> Option<Patch> {
        match self.layers.as_slice() {
            [one] => Some(one.patch),
            _ => None,
        }
    }

    /// The patch of its layer at `k`, to change (its label stays).
    pub fn patch_mut(&mut self, k: usize) -> Option<&mut Patch> {
        self.layers.get_mut(k).map(|l| &mut l.patch)
    }

    /// The same, named `name`: a plain one's layer labelled so.
    pub fn named(mut self, name: &str) -> Instrument {
        if let [one] = self.layers.as_mut_slice() {
            name.clone_into(&mut one.label);
        }
        self
    }

    /// Its file's text, in [`cache::PATCH`]'s version (see the module): a
    /// plain one's patch, else a section a layer.
    pub fn to_text(&self) -> String {
        let body = match self.layers.as_slice() {
            [one] => one.patch.to_text(),
            all => (all.iter())
                .map(|l| format!("{LAYER}{}\n{}", l.label, l.patch.to_text()))
                .collect(),
        };
        cache::PATCH.wrap(&body)
    }

    /// The instrument `name` in its file's `text`, each layer read over
    /// `under`'s of its label (none: over its engine's defaults); in any
    /// version of [`cache::PATCH`] up to this player's (the user's work is
    /// kept; a built-in file has no header), or none if it is not whole.
    pub fn from_text(name: &str, text: &str, under: Option<&Instrument>) -> Option<Instrument> {
        let (version, body) = cache::PATCH.open(text)?;
        if version > cache::PATCH.version {
            return None;
        }
        let layers = sections(name, body)?
            .into_iter()
            .map(|(label, lines)| {
                let beneath = under.and_then(|i| i.layer(&label)).map(|l| l.patch);
                let patch = read_body(&lines, beneath, |_| false)?;
                Some(Layer { label, patch })
            })
            .collect::<Option<Vec<Layer>>>()?;
        Instrument::new(name, layers)
    }
}

/// The lines of `body` it says something on: not blank, not `#` remarks.
fn said(body: &str) -> impl Iterator<Item = &str> {
    (body.lines()).filter(|l| {
        let l = l.trim_start();
        !(l.is_empty() || l.starts_with('#'))
    })
}

/// The layers in an instrument's file's `body`: each one's label and its
/// patch's lines (from its `engine` line on: those before it its own); one
/// labelled `name` holding them all where no line starts a layer. None
/// where a line stands before the first layer's.
fn sections(name: &str, body: &str) -> Option<Vec<(String, String)>> {
    let mut lines = said(body).peekable();
    if !lines.peek()?.starts_with(LAYER) {
        let all: Vec<&str> = lines.collect();
        if all.iter().any(|l| l.starts_with(LAYER)) {
            return None;
        }
        let all = all.iter().map(|l| format!("{l}\n")).collect();
        return Some(vec![(name.to_owned(), all)]);
    }
    let mut found: Vec<(String, String)> = Vec::new();
    for line in lines {
        match line.strip_prefix(LAYER) {
            Some(label) => found.push((label.trim().to_owned(), String::new())),
            None => {
                let (_, patch) = found.last_mut()?;
                if !patch.is_empty() || line.starts_with("engine ") {
                    patch.push_str(line);
                    patch.push('\n');
                }
            }
        }
    }
    Some(found)
}

impl Item for Instrument {
    const WHAT: &'static str = "instrument";

    const EXTENSION: &'static str = "txt";

    fn built_in() -> &'static BuiltIn<Instrument> {
        static BUILT_IN: std::sync::LazyLock<BuiltIn<Instrument>> =
            std::sync::LazyLock::new(|| BuiltIn::of(built_in::FILES));
        &BUILT_IN
    }

    /// Its layers read over `under`'s ([`Instrument::from_text`]).
    fn read(name: &str, bytes: &[u8], under: Option<&Instrument>) -> Option<Self> {
        Instrument::from_text(name, std::str::from_utf8(bytes).ok()?, under)
    }

    fn to_text(&self) -> String {
        Instrument::to_text(self)
    }
}

/// The instruments as read: the built-in ones and the user's over them.
pub type Instruments = Collection<Instrument>;

/// The instruments as the window lists them.
pub type Shelf = crate::library::Shelf<Instrument>;

/// An instrument in the list.
pub type Entry = crate::library::Entry;

/// The built-in instrument `name` as built, if there is one.
pub fn built_in(name: &str) -> Option<Instrument> {
    static BUILT_IN: std::sync::LazyLock<Instruments> =
        std::sync::LazyLock::new(Instruments::built_in);
    BUILT_IN.get(name)
}

/// The built-in plain instrument `name`'s patch, as built, if it is one
/// (an atom's: [`crate::sfx::conductor::Atom`]).
pub fn built_in_patch(name: &str) -> Option<Patch> {
    built_in(name)?.plain_patch()
}

/// The patch in `body` (its lines, `#` remarks and those `skip` says
/// passed over), read over `under` (none: over its engine's defaults).
fn read_body(body: &str, under: Option<Patch>, skip: impl Fn(&str) -> bool) -> Option<Patch> {
    let body: String = said(body)
        .filter(|l| !skip(l.trim_start()))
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

/// The patch in a plain instrument's file as the player kept them before
/// there was a library, version 1's lines naming its theme and atom read
/// past (and later versions' plain files as they are): for taking those
/// files over ([`crate::store::rekey`], [`crate::themes::migrate`]).
pub fn from_v1_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    read_body(body, under, |l| {
        version == 1 && (l.starts_with("theme ") || l.starts_with("atom "))
    })
}

#[cfg(test)]
mod tests;
