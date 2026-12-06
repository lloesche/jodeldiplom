//! The Synth tab as the window shows it ([`crate::gui::synth`]): the
//! instrument library's list (the instruments the search finds, the one
//! selected marked, the user's own and an edited built-in one marked, one with
//! edits not saved marked too), the instrument selected (its name, where it
//! comes from, its layers as edited with the one shown lit and each one
//! changed since saved marked, where the one shown comes from (a copy's
//! original, or how many copies it has), what each layer
//! action does, the list a layer is chosen from), what its header can do,
//! the prompt while a name is written or a removal confirmed (why the name
//! cannot be one said), the shown layer's patch (its engine, its envelope,
//! its parameters that apply, each off the patch beneath or not) and the
//! keyboard (the keys held lit, the computer's keys written on theirs).
//! Its outline ([`SynthView`]'s `Display`) is what the shots write.

use std::fmt;

use jodel_synth::params::Knob;
use jodel_synth::patch::{Adsr, ENVELOPE};

use crate::core::book::Status;
use crate::core::header;
use crate::core::keymap::{self, Context, KeyCode, Op};
use crate::core::synth_tab::{self, layers, Can, InstrumentLibrary, Search, KEYS};
use crate::core::synth_tab::{LayerAsk, LayerChoice, LayerOption, PickFor};
use crate::core::State;
use crate::instruments::{links, Layer};
use crate::library::Origin;

use super::choices::{Entry, List, Mark};
use super::header::origin_said;
pub use super::header::PromptView;

/// The tab.
pub struct SynthView {
    /// The instruments listed.
    pub rows: Vec<InstrumentRow>,
    /// How many instruments the library has.
    pub total: usize,
    /// The search: what is typed, and whether it is still typed.
    pub search: Option<(String, bool)>,
    /// The instrument selected (none while the one named is being written).
    pub instrument: Option<InstrumentHead>,
    /// The name of the instrument being written, while it is.
    pub waiting: Option<String>,
    /// Its layers as edited (a plain one's one).
    pub layers: Vec<LayerChip>,
    /// Where the layer shown comes from, said briefly (none: a sound no
    /// other is linked with).
    pub link: Option<String>,
    /// What each layer action does now, in [`LayerAsk::ALL`]'s order.
    pub layer_can: [bool; LayerAsk::ALL.len()],
    /// The list a layer is chosen from, while it is open.
    pub picker: Option<LayerPicker>,
    /// The shown layer's patch.
    pub patch: Option<PatchView>,
    /// What the header can do.
    pub can: Can,
    /// The prompt, while a name is written or a removal confirmed.
    pub prompt: Option<PromptView>,
    /// The keyboard.
    pub keyboard: Keyboard,
}

/// An instrument in the list.
pub struct InstrumentRow {
    /// Its name.
    pub name: String,
    /// How many layers it has.
    pub layers: usize,
    /// Where it comes from.
    pub origin: Origin,
    /// Whether it is the one selected.
    pub selected: bool,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// The instrument selected, as the header says it.
pub struct InstrumentHead {
    /// Its name.
    pub name: String,
    /// How many layers it has.
    pub layers: usize,
    /// Where it comes from.
    pub origin: Origin,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// A layer of the selected instrument.
pub struct LayerChip {
    /// Its label.
    pub name: String,
    /// Its place among the instrument's.
    pub place: usize,
    /// Whether it is the one shown.
    pub shown: bool,
    /// Whether it is not as saved (or built): edited, or new.
    pub unsaved: bool,
}

/// The list a layer is chosen from, open.
pub struct LayerPicker {
    /// What it chooses for.
    pub mode: PickFor,
    /// What it chooses, said.
    pub title: String,
    /// Its search as typed.
    pub search: String,
    /// What it finds, the keys' entry lit.
    pub list: List,
    /// What each entry chooses, by its place in the list.
    pub choices: Vec<LayerChoice>,
}

/// A parameter shown: what it is now, and whether that is off the patch
/// beneath's.
pub struct KnobRow {
    /// It.
    pub knob: Knob,
    /// Off the patch beneath (in the accent).
    pub off: bool,
}

impl KnobRow {
    /// Its value as it is shown.
    pub fn text(&self) -> String {
        self.knob.spec.kind.text(self.knob.value)
    }
}

/// The shown layer's patch.
pub struct PatchView {
    /// Whose: its layer's label.
    pub name: String,
    /// Where it stands.
    pub status: Status,
    /// Its engine.
    pub engine: &'static str,
    /// Its envelope.
    pub adsr: Adsr,
    /// Its parameters that apply, its own first, then its engine's.
    pub knobs: Vec<KnobRow>,
    /// The parameter whose slider the pointer holds.
    pub held: Option<usize>,
}

impl PatchView {
    /// The envelope's parameters.
    pub fn envelope(&self) -> impl Iterator<Item = &KnobRow> {
        (self.knobs.iter()).filter(|r| r.knob.spec.group == ENVELOPE)
    }

    /// The other parameters in their groups, the engine's first, each
    /// group in the order its first parameter comes.
    pub fn groups(&self) -> Vec<(&'static str, Vec<&KnobRow>)> {
        let engine_first = (self.knobs.iter().filter(|r| r.knob.of_engine))
            .chain(self.knobs.iter().filter(|r| !r.knob.of_engine));
        let mut groups: Vec<(&'static str, Vec<&KnobRow>)> = Vec::new();
        for row in engine_first.filter(|r| r.knob.spec.group != ENVELOPE) {
            let group = row.knob.spec.group;
            match groups.iter_mut().find(|(g, _)| *g == group) {
                Some((_, rows)) => rows.push(row),
                None => groups.push((group, vec![row])),
            }
        }
        groups
    }
}

/// The keyboard: the keys lit (held), the labels on keys (the computer's
/// keys', the Cs), the computer keys' octave and the instrument it plays, and
/// the notes held.
pub struct Keyboard {
    /// The keys lit, from the lowest C.
    pub lit: Vec<u8>,
    /// The labels on keys.
    pub labels: Vec<(u8, String)>,
    /// The computer keys' octave shift.
    pub octave: i32,
    /// The instrument it plays.
    pub plays: Option<String>,
    /// The notes held.
    pub held: Vec<f32>,
}

/// The layer `layer` of the instrument `name` as it is stored (kept, or
/// as built), if it has one of its label: what it is edited from.
fn stored_layer<'a>(state: &'a State, name: &str, layer: &Layer) -> Option<&'a Layer> {
    state.instruments.stored(name)?.layer(&layer.label)
}

impl SynthView {
    /// The tab as `state` has it.
    pub fn of(state: &State) -> SynthView {
        let tab = &state.synth;
        let selected = synth_tab::selected(state);
        let chosen = selected.map(|e| e.name.as_str());
        let rows = synth_tab::listed(state)
            .map(|e| InstrumentRow {
                name: e.name.clone(),
                layers: synth_tab::layer_count(state, &e.name),
                origin: e.origin,
                selected: Some(e.name.as_str()) == chosen,
                unsaved: synth_tab::has_edits(state, e),
            })
            .collect();
        let shown = synth_tab::shown(state);
        let layers = match (chosen, synth_tab::instrument(state)) {
            (Some(name), Some(i)) => (i.layers().iter().enumerate())
                .map(|(place, l)| LayerChip {
                    name: l.label.clone(),
                    place,
                    shown: place == shown,
                    unsaved: stored_layer(state, name, l) != Some(l),
                })
                .collect(),
            _ => Vec::new(),
        };
        let prompt = (tab.header.prompt.as_ref())
            .map(|p| PromptView::of::<InstrumentLibrary>(state, p, "instrument"));
        SynthView {
            rows,
            total: state.catalog.shelf.entries().len(),
            search: (tab.search.as_ref())
                .map(|s| (s.text().to_owned(), matches!(s, Search::Typing(_)))),
            instrument: selected.map(|e| InstrumentHead {
                name: e.name.clone(),
                layers: synth_tab::layer_count(state, &e.name),
                origin: e.origin,
                unsaved: synth_tab::has_edits(state, e),
            }),
            waiting: (tab.header.waiting.as_ref())
                .cloned()
                .filter(|_| selected.is_none()),
            layers,
            link: synth_tab::layer(state).and_then(|l| link_said(state, l)),
            layer_can: layers::can(state),
            picker: picker(state),
            patch: (chosen.zip(synth_tab::layer(state))).map(|(name, l)| patch(state, name, l)),
            can: header::can::<InstrumentLibrary>(state),
            prompt,
            keyboard: keyboard(state),
        }
    }
}

/// Where the layer `l` comes from, in a few words, as the book has the
/// instruments now: a linked copy's original and its instrument ("copy of
/// Chime · Chime"; one gone said), a copy kept as its own and where from
/// ("own, copied from Chime"), how many linked copies it has elsewhere
/// ("original of 2 copies"); none for a sound no other is linked with.
fn link_said(state: &State, l: &Layer) -> Option<String> {
    let all = state.instruments.shelved();
    let mut said = Vec::new();
    if let Some(from) = l.copied_from() {
        let original = links::find(&all, from);
        said.push(match (original, l.linked_to().is_some()) {
            (Some((at, o)), true) => format!("copy of {} · {}", o.label, at.name),
            (None, true) => "copy, its original gone".to_owned(),
            (Some((at, _)), false) => format!("own, copied from {}", at.name),
            (None, false) => "own copy".to_owned(),
        });
    }
    match links::copies(&all, l.id).len() {
        0 => {}
        1 => said.push("original of 1 copy".to_owned()),
        n => said.push(format!("original of {n} copies")),
    }
    (!said.is_empty()).then(|| said.join(" · "))
}

/// What a choice of the layers' list is, in a few words: a new layer's
/// patch, or a copy's layers and where its instrument comes from.
fn option_said(o: &LayerOption) -> String {
    let origin = o.origin.and_then(origin_said);
    let layers = (o.layers > 1).then(|| format!("{} layers", o.layers));
    match o.choice {
        LayerChoice::New => "a patch at its defaults".to_owned(),
        LayerChoice::Instrument(_) => (layers.into_iter())
            .chain(origin.map(str::to_owned))
            .collect::<Vec<_>>()
            .join(", "),
    }
}

/// The list a layer is chosen from, if it is open: what the search finds,
/// the keys' entry lit.
fn picker(state: &State) -> Option<LayerPicker> {
    let open = state.synth.picking.as_ref()?;
    let found = layers::shown_options(state);
    let at = open.list.at(found.len());
    let entries = (found.iter().enumerate())
        .map(|(index, o)| Entry {
            index,
            mark: Mark::Other,
            name: o.said.clone(),
            detail: option_said(o),
            selected: index == at,
        })
        .collect();
    let title = match open.mode {
        PickFor::Add => format!("A layer for {}", open.of),
        PickFor::Replace => format!("Swap {}'s layer for", open.of),
    };
    let note = found
        .is_empty()
        .then(|| format!("no name holds \u{201c}{}\u{201d}", open.list.search));
    Some(LayerPicker {
        mode: open.mode,
        title,
        search: open.list.search.clone(),
        list: List { entries, note },
        choices: found.into_iter().map(|o| o.choice).collect(),
    })
}

/// The instrument `name`'s layer `l` as the tab shows it: each parameter
/// off the layer of its label beneath (as built; the user's own: as saved)
/// or not.
fn patch(state: &State, name: &str, l: &Layer) -> PatchView {
    let book = &state.instruments;
    let p = l.patch;
    let beneath = (book.beneath(name).or(book.kept(name)))
        .and_then(|i| i.layer(&l.label))
        .map_or(p, |b| b.patch);
    let same_engine = beneath.engine.engine() == p.engine.engine();
    let knobs = (p.knobs().filter(|n| n.applies))
        .map(|knob| {
            let was = (same_engine || !knob.of_engine)
                .then(|| beneath.knob(knob.k))
                .flatten()
                .map(|n| n.value);
            KnobRow {
                knob,
                off: was != Some(knob.value),
            }
        })
        .collect();
    PatchView {
        name: l.label.clone(),
        status: book.status(name),
        engine: p.engine.engine(),
        adsr: p.adsr,
        knobs,
        held: state.synth.dragging,
    }
}

/// The keyboard: lit where held, the computer's keys written on theirs,
/// the Cs on theirs where no computer key is. It shows the octaves the
/// computer's keys play (shifted with them), so a key typed is always on
/// screen.
fn keyboard(state: &State) -> Keyboard {
    let tab = &state.synth;
    let low = synth_tab::key_note(tab.octave, 0);
    let on_screen = |note: f32| {
        let k = (note - low).round();
        (0.0..f32::from(KEYS)).contains(&k).then_some(k as u8)
    };
    let held: Vec<f32> = (tab.held.iter().map(|h| h.1)).chain(tab.mouse).collect();
    let lit = held.iter().copied().filter_map(on_screen).collect();
    let mut labels: Vec<(u8, String)> = computer_keys()
        .filter_map(|(k, c)| {
            Some((
                on_screen(synth_tab::key_note(tab.octave, k))?,
                c.to_string(),
            ))
        })
        .collect();
    for c in [0u8, 12] {
        if !labels.iter().any(|(k, _)| *k == c) {
            labels.push((c, format!("C{}", 4 + tab.octave + i32::from(c / 12))));
        }
    }
    Keyboard {
        lit,
        labels,
        octave: tab.octave,
        plays: synth_tab::selected(state).map(|e| e.name.clone()),
        held,
    }
}

/// A layer action as the strip's button and the outline say it.
pub fn layer_ask_said(ask: LayerAsk) -> &'static str {
    match ask {
        LayerAsk::Add => "Add layer",
        LayerAsk::Replace => "Swap",
        LayerAsk::Remove => "Take out",
    }
}

/// The computer's keys of the keyboard, each its place over the lowest C
/// and its letter: the keys of the Synth tab's rows ([`Op::SynthNote`]).
fn computer_keys() -> impl Iterator<Item = (u8, char)> {
    (0..KEYS).filter_map(|k| {
        let op = Op::SynthNote(i8::try_from(k).ok()?);
        match keymap::keys_for(Context::Synth, op).first()?.code {
            KeyCode::Char(c) => Some((k, c)),
            _ => None,
        }
    })
}

/// The outline: the search, the instruments listed (the selected one marked,
/// each one's marks); the instrument selected, its layers, what the header can
/// do, the prompt; the patch shown, each parameter that applies with its
/// value; the keys held.
impl fmt::Display for SynthView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = self.rows.len();
        writeln!(f, "synth: {shown} of {} instruments", self.total)?;
        if let Some((text, typing)) = &self.search {
            let caret = if *typing { "▏" } else { "" };
            writeln!(f, "search: {text}{caret}")?;
        }
        for r in &self.rows {
            let mark = if r.selected { ">" } else { " " };
            let mut said: Vec<&str> = Vec::new();
            if r.layers > 1 {
                said.push("layered");
            }
            said.extend(origin_said(r.origin));
            if r.unsaved {
                said.push("unsaved");
            }
            let said = if said.is_empty() {
                String::new()
            } else {
                format!(" ({})", said.join(", "))
            };
            writeln!(f, "{mark} {}{said}", r.name)?;
        }
        match (&self.instrument, &self.waiting) {
            (Some(s), _) => {
                let origin = origin_said(s.origin).unwrap_or("built in");
                let unsaved = if s.unsaved { ", unsaved edits" } else { "" };
                writeln!(f, "instrument {} ({origin}{unsaved})", s.name)?;
            }
            (None, Some(name)) => writeln!(f, "instrument {name} (being written)")?,
            (None, None) => writeln!(f, "no instrument")?,
        }
        super::header::outline(f, self.can, self.prompt.as_ref())?;
        for l in &self.layers {
            let mark = if l.shown { ">" } else { " " };
            let unsaved = if l.unsaved { " (unsaved)" } else { "" };
            writeln!(f, "layer{mark} {}{unsaved}", l.name)?;
        }
        if let Some(link) = &self.link {
            writeln!(f, "layer from: {link}")?;
        }
        let can: Vec<&str> = (LayerAsk::ALL.iter().zip(self.layer_can))
            .filter(|(_, can)| *can)
            .map(|(a, _)| layer_ask_said(*a))
            .collect();
        writeln!(f, "layer actions: {}", can.join(", "))?;
        if let Some(p) = &self.picker {
            writeln!(f, "list: {} (search: {:?})", p.title, p.search)?;
            p.list.outline(f, "   ")?;
        }
        if let Some(p) = &self.patch {
            writeln!(f, "patch {} ({}) on {}", p.name, p.status.name(), p.engine)?;
            for r in &p.knobs {
                writeln!(f, "  {} = {}", r.knob.spec.key(), r.text())?;
            }
        }
        let held: Vec<String> = (self.keyboard.held.iter())
            .map(|n| format!("{n:.0}"))
            .collect();
        writeln!(f, "keys held: {}", held.join(" "))
    }
}
