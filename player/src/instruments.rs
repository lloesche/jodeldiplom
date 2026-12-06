//! The instruments: the synth's sounds, each by its name, the library the
//! Synth tab makes ([`crate::library`]), knowing nothing of themes or the
//! game (a theme swaps one for another: [`crate::themes::swaps`]; the
//! jingles play them: [`crate::jingle`]).
//!
//! An instrument is one to [`MOST_LAYERS`] sounds struck together, its
//! layers ([`Layer`]: a short label, a patch of our own synth,
//! [`jodel_synth`], and the sound's id), every one held in the
//! instrument's own file: no instrument names another. A layer taken from
//! another instrument is a copy of it as it was then, linked to its
//! original ([`links`]): saving either later offers to take the edit to
//! the other (one hop, never further: a ring of links a hand edit made
//! ends there too, each file written at most once). Its layers all sound
//! together, so they are kept in their order by label
//! ([`crate::browser::natural_cmp`]), easy to find; an instrument of one
//! layer is plain, that layer labelled as the instrument.
//!
//! Its file is `<name>.txt`, in [`cache::PATCH`]'s schema
//! ([`Instrument::to_text`]): a section a layer, starting with its line
//! `layer <label>`, then the sound's own lines (`id <hex>`, its 32 hex
//! characters; for a copy `from <hex>`, its original's id, and `own` once
//! it is kept as its instrument's own), then its patch: `engine` its
//! engine, then each parameter of the patch that applies, `KEY = VALUE`.
//! Lines starting `#` say what it is. Every instrument is written so, a
//! plain one too (a file of one patch alone has nowhere for an id), but a
//! plain file of its patch alone, as older players wrote them, still
//! reads. A layer without an id (an older file) reads with the built-in
//! layer's of its label beneath it, else one worked out from the
//! instrument's name and its label ([`SoundId::stable`]), and the library
//! writes it into the file once, as soon as it is read ([`with_ids`],
//! [`crate::store::library::Libraries::write_ids`]); a rename writes the
//! ids it had under its old name ([`Item::renamed`]). Other lines before a
//! section's `engine` are read past.
//!
//! ```text
//! layer Chime
//! id 6f1c0de2a9b84c7e93d05a1b2c3d4e5f
//! from 0b8e4f7a1c2d3e4f5a6b7c8d9e0f1a2b
//! engine fm
//! voice level = -7
//! ```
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

pub mod links;

pub use links::{Link, SoundId};

/// The most layers an instrument has: a six-note chord of them is half the
/// synth's voices.
pub const MOST_LAYERS: usize = 8;

/// How a layer's section starts in an instrument's file.
const LAYER: &str = "layer ";

/// A section's line of its sound's id.
const ID: &str = "id ";

/// A section's line of the original a copy is linked to.
const FROM: &str = "from ";

/// A section's line saying a copy is kept as its instrument's own.
const OWN: &str = "own";

/// One of an instrument's sounds: its label (unique in its instrument),
/// its patch, its id, and for a copy the original it is linked to.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// What it is called in its instrument.
    pub label: String,
    /// Its patch.
    pub patch: Patch,
    /// The sound's id: never changed ([`links`]).
    pub id: SoundId,
    /// The original it was copied from (none: it is no copy).
    pub link: Option<Link>,
}

impl Layer {
    /// Its section of an instrument's file: its `layer` line, its own
    /// lines, its patch.
    fn to_text(&self) -> String {
        let mut text = format!("{LAYER}{}\n{ID}{}\n", self.label, self.id);
        if let Some(link) = self.link {
            text += &format!("{FROM}{}\n", link.from);
            if link.own {
                text += &format!("{OWN}\n");
            }
        }
        text + &self.patch.to_text()
    }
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
    /// The instrument `name` of the one layer `patch`, its id the one a
    /// plain file of that name without one reads with
    /// ([`SoundId::stable`]; a new sound mints one: [`Layer::new`]).
    pub fn plain(name: &str, patch: Patch) -> Instrument {
        Instrument::plain_over(name, patch, None)
    }

    /// The instrument `name` of the one layer `patch` over `under` (the
    /// built-in instrument of its name, if there is one): its id that one's
    /// layer of its label, as a file of it without an id reads
    /// ([`Instrument::from_text`]), else [`SoundId::stable`]'s.
    pub fn plain_over(name: &str, patch: Patch, under: Option<&Instrument>) -> Instrument {
        let label = name.to_owned();
        let id = (under.and_then(|u| u.layer(name)))
            .map_or_else(|| SoundId::stable(name, &label), |l| l.id);
        Instrument {
            layers: vec![Layer {
                id,
                label,
                patch,
                link: None,
            }],
        }
    }

    /// Its copy as Save as makes it: every layer a copy of its own
    /// ([`Layer::copy`]: a new id, linked to its original).
    pub fn copied(&self) -> Instrument {
        Instrument {
            layers: self.layers.iter().map(Layer::copy).collect(),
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
    /// section a layer, a plain one's too.
    pub fn to_text(&self) -> String {
        let body: String = self.layers.iter().map(Layer::to_text).collect();
        cache::PATCH.wrap(&body)
    }

    /// The instrument `name` in its file's `text`, each layer read over
    /// `under`'s of its label (none: over its engine's defaults; a layer
    /// without an id takes that one's, else [`SoundId::stable`]'s); in any
    /// version of [`cache::PATCH`] up to this player's (the user's work is
    /// kept; a built-in file has no header), or none if it is not whole.
    pub fn from_text(name: &str, text: &str, under: Option<&Instrument>) -> Option<Instrument> {
        let (version, body) = cache::PATCH.open(text)?;
        if version > cache::PATCH.version {
            return None;
        }
        let layers = sections(name, body)?
            .into_iter()
            .map(|s| {
                let beneath = under.and_then(|i| i.layer(&s.label));
                let patch = read_body(&s.patch, beneath.map(|l| l.patch), |_| false)?;
                let id = (s.id)
                    .or(beneath.map(|l| l.id))
                    .unwrap_or_else(|| SoundId::stable(name, &s.label));
                let link = s.from.map(|from| Link { from, own: s.own });
                Some(Layer {
                    label: s.label,
                    patch,
                    id,
                    link,
                })
            })
            .collect::<Option<Vec<Layer>>>()?;
        Instrument::new(name, layers)
    }
}

/// The file `text` of the instrument `name` with every sound's id `ids`
/// has (the instrument as read, its ids made apart) on its `id` line: each
/// section's line put in or written over, a plain file (a patch alone)
/// given its section line and its id line; the rest kept as it is, its
/// remarks too, and the header made this player's where the file is of an
/// older version. None where it does not read, or would not read back as
/// `ids` over `under`: never the whole patch in its place, which would cut
/// a partial edit of a built-in instrument off from it.
pub fn with_ids(
    name: &str,
    text: &str,
    ids: &Instrument,
    under: Option<&Instrument>,
) -> Option<String> {
    rewrite_ids(name, text, ids)
        .filter(|t| Instrument::from_text(name, t, under).as_ref() == Some(ids))
}

/// [`with_ids`]' text, unchecked.
fn rewrite_ids(name: &str, text: &str, ids: &Instrument) -> Option<String> {
    let (version, body) = cache::PATCH.open(text)?;
    let one = match ids.layers() {
        [one] => Some(one.id),
        _ => None,
    };
    let id_of = |label: &str| one.or_else(|| ids.layer(label).map(|l| l.id));
    let mut out = String::new();
    let plain = !said(body).next()?.starts_with(LAYER);
    let mut own_lines = false;
    for line in body.lines() {
        let trimmed = line.trim_start();
        if plain && trimmed.starts_with("engine ") && !own_lines {
            out += &format!("{LAYER}{name}\n{ID}{}\n", one?);
            own_lines = true;
        }
        if let Some(label) = line.strip_prefix(LAYER).filter(|_| !plain) {
            out += &format!("{line}\n{ID}{}\n", id_of(label.trim())?);
            own_lines = true;
            continue;
        }
        if trimmed.starts_with("engine ") && !plain {
            own_lines = false;
        }
        if own_lines && !plain && trimmed.starts_with(ID) {
            continue;
        }
        out += line;
        out.push('\n');
    }
    let head = text.len() - body.len();
    Some(match version < cache::PATCH.version || head == 0 {
        true => cache::PATCH.wrap(&out),
        false => format!("{}{out}", &text[..head]),
    })
}

/// A layer's section of an instrument's file, as read: its label, its own
/// lines' id, link and `own`, and its patch's lines.
#[derive(Debug, Default)]
struct Section {
    label: String,
    id: Option<SoundId>,
    from: Option<SoundId>,
    own: bool,
    patch: String,
}

impl Section {
    /// One of the section's own lines (before its `engine` line) taken in:
    /// its id, its link, `own`; any other read past.
    fn own_line(&mut self, line: &str) {
        let line = line.trim();
        if let Some(id) = line.strip_prefix(ID).and_then(SoundId::parse) {
            self.id = Some(id);
        } else if let Some(from) = line.strip_prefix(FROM).and_then(SoundId::parse) {
            self.from = Some(from);
        } else if line == OWN {
            self.own = true;
        }
    }
}

/// The lines of `body` it says something on: not blank, not `#` remarks.
fn said(body: &str) -> impl Iterator<Item = &str> {
    (body.lines()).filter(|l| {
        let l = l.trim_start();
        !(l.is_empty() || l.starts_with('#'))
    })
}

/// The layers in an instrument's file's `body`: each one's label, its own
/// lines (before its `engine` line) and its patch's lines (from its
/// `engine` line on); one labelled `name` holding them all where no line
/// starts a layer (a plain file, as older players wrote them: no id).
/// None where a line stands before the first layer's.
fn sections(name: &str, body: &str) -> Option<Vec<Section>> {
    let mut lines = said(body).peekable();
    if !lines.peek()?.starts_with(LAYER) {
        let all: Vec<&str> = lines.collect();
        if all.iter().any(|l| l.starts_with(LAYER)) {
            return None;
        }
        let patch = all.iter().map(|l| format!("{l}\n")).collect();
        let label = name.to_owned();
        return Some(vec![Section {
            label,
            patch,
            ..Section::default()
        }]);
    }
    let mut found: Vec<Section> = Vec::new();
    for line in lines {
        match line.strip_prefix(LAYER) {
            Some(label) => found.push(Section {
                label: label.trim().to_owned(),
                ..Section::default()
            }),
            None => {
                let section = found.last_mut()?;
                if !section.patch.is_empty() || line.starts_with("engine ") {
                    section.patch.push_str(line);
                    section.patch.push('\n');
                } else {
                    section.own_line(line);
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

    /// Its file as renamed from `from` to `to`: every sound's id as it read
    /// under its old name written in ([`with_ids`]), so that one worked out
    /// from the name ([`SoundId::stable`]) stays its id; the rest as it is.
    /// Only the user's own instrument is renamed, so nothing lies beneath
    /// it: a file whose ids cannot be written in so is written whole.
    fn renamed(bytes: &[u8], from: &str, to: &str) -> Vec<u8> {
        let Some(text) = std::str::from_utf8(bytes).ok() else {
            return bytes.to_vec();
        };
        let Some(was) = Instrument::from_text(from, text, None) else {
            return bytes.to_vec();
        };
        let was = was.named(to);
        with_ids(to, text, &was, None)
            .unwrap_or_else(|| was.to_text())
            .into_bytes()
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
/// files over ([`crate::store::rekey`], [`crate::themes::migrate`]). A
/// file of one section (as plain ones are written since version 4) gives
/// its section's patch.
pub fn from_v1_text(text: &str, under: Option<Patch>) -> Option<Patch> {
    let (version, body) = cache::PATCH.open(text)?;
    if version > cache::PATCH.version {
        return None;
    }
    if version >= 4 {
        return match sections("", body)?.as_slice() {
            [one] => read_body(&one.patch, under, |_| false),
            _ => None,
        };
    }
    read_body(body, under, |l| {
        version == 1 && (l.starts_with("theme ") || l.starts_with("atom "))
    })
}

#[cfg(test)]
mod tests;
