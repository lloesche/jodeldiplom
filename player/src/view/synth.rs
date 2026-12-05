//! The Synth tab as the window shows it ([`crate::gui::synth`]): the
//! instrument library's list (the instruments the search finds, the one
//! selected marked, the user's own and an edited built-in one marked, one with
//! edits not saved marked too), the instrument selected (its name, where it
//! comes from, its layers as edited with the one shown lit, what each layer
//! action does, the list a layer is chosen from), what its header can do,
//! the prompt while a name is written or a removal confirmed (why the name
//! cannot be one said), the shown layer's patch (its engine, its envelope,
//! its parameters that apply, each off the patch beneath or not) and the
//! keyboard (the keys held lit, the computer's keys written on theirs).
//! Its outline ([`SynthView`]'s `Display`) is what the shots write.

use std::fmt;

use jodel_synth::params::Knob;
use jodel_synth::patch::{Adsr, ENVELOPE};
use jodel_synth::Patch;

use crate::core::book::Status;
use crate::core::header;
use crate::core::keymap::{self, Context, KeyCode, Op};
use crate::core::synth_tab::{self, layers, Can, InstrumentLibrary, Search, KEYS, LOW};
use crate::core::synth_tab::{LayerAsk, LayerChoice, PickFor};
use crate::core::State;
use crate::instruments::Kind;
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
    /// Its layers as edited: a layered instrument's, a patch's itself
    /// alone.
    pub layers: Vec<LayerChip>,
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
    /// Its kind.
    pub kind: Kind,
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
    /// Its kind.
    pub kind: Kind,
    /// Where it comes from.
    pub origin: Origin,
    /// Whether it has edits not saved yet.
    pub unsaved: bool,
}

/// A layer of the selected instrument.
pub struct LayerChip {
    /// Its instrument's name.
    pub name: String,
    /// Its place among the instrument's.
    pub place: usize,
    /// Whether it is the one shown.
    pub shown: bool,
    /// Whether it has edits not saved yet.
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
    /// What it finds, the layer shown's own marked (a swap's), the keys'
    /// entry lit.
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
    /// Whose: its instrument's name.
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

/// Whether the instrument `name`'s patch has edits not saved yet.
fn unsaved(state: &State, name: &str) -> bool {
    state.patches.status(name).is_edited()
}

impl SynthView {
    /// The tab as `state` has it.
    pub fn of(state: &State) -> SynthView {
        let tab = &state.synth;
        let selected = synth_tab::selected(state);
        let chosen = selected.map(|e| e.name.as_str());
        let any_unsaved = |e: &crate::instruments::Entry| {
            state.layers.status(&e.name).is_edited()
                || (state.patches.struck(&state.layers, &e.name).iter())
                    .any(|(n, _)| unsaved(state, n))
        };
        let rows = synth_tab::listed(state)
            .map(|e| InstrumentRow {
                name: e.name.clone(),
                kind: e.kind,
                origin: e.origin,
                selected: Some(e.name.as_str()) == chosen,
                unsaved: any_unsaved(e),
            })
            .collect();
        let shown = synth_tab::layer(state);
        let layers = (synth_tab::patches(state).iter().enumerate())
            .map(|(place, (name, _))| LayerChip {
                name: name.clone(),
                place,
                shown: shown.as_ref().is_some_and(|(s, _)| s == name),
                unsaved: unsaved(state, name),
            })
            .collect();
        let layered = selected.is_some_and(|e| state.layers.layered(&e.name).is_some());
        let prompt = (tab.header.prompt.as_ref())
            .map(|p| PromptView::of::<InstrumentLibrary>(state, p, "instrument"));
        SynthView {
            rows,
            total: state.catalog.shelf.entries().len(),
            search: (tab.search.as_ref())
                .map(|s| (s.text().to_owned(), matches!(s, Search::Typing(_)))),
            instrument: selected.map(|e| InstrumentHead {
                name: e.name.clone(),
                kind: if layered { Kind::Layered } else { e.kind },
                origin: e.origin,
                unsaved: any_unsaved(e),
            }),
            waiting: (tab.header.waiting.as_ref())
                .cloned()
                .filter(|_| selected.is_none()),
            layers,
            layer_can: layers::can(state),
            picker: picker(state),
            patch: shown.map(|(name, p)| patch(state, &name, p)),
            can: header::can::<InstrumentLibrary>(state),
            prompt,
            keyboard: keyboard(state),
        }
    }
}

/// The list a layer is chosen from, if it is open: what the search finds,
/// a swap's layer shown marked, the keys' entry lit.
fn picker(state: &State) -> Option<LayerPicker> {
    let open = state.synth.picking.as_ref()?;
    let found = layers::shown_options(state);
    let at = layers::cursor(open, found.len());
    let entries = (found.iter().enumerate())
        .map(|(index, o)| Entry {
            index,
            mark: if o.current { Mark::Chosen } else { Mark::Other },
            name: o.said.clone(),
            detail: match (&o.choice, o.origin) {
                (LayerChoice::New, _) => "a patch at its defaults".to_owned(),
                (_, Some(origin)) => origin_said(origin).unwrap_or_default().to_owned(),
                (_, None) => String::new(),
            },
            selected: index == at,
        })
        .collect();
    let title = match open.mode {
        PickFor::Add => format!("A layer for {}", open.of),
        PickFor::Replace => format!("Swap {}'s layer for", open.of),
    };
    let note = found
        .is_empty()
        .then(|| format!("no name holds \u{201c}{}\u{201d}", open.search));
    Some(LayerPicker {
        mode: open.mode,
        title,
        search: open.search.clone(),
        list: List { entries, note },
        choices: found.into_iter().map(|o| o.choice).collect(),
    })
}

/// The instrument `name`'s patch `p` as the tab shows it: each parameter off
/// the patch beneath (as built; the user's own: as saved) or not.
fn patch(state: &State, name: &str, p: Patch) -> PatchView {
    let book = &state.patches;
    let beneath = (book.beneath(name))
        .or(book.kept(name))
        .copied()
        .unwrap_or(p);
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
        name: name.to_owned(),
        status: book.status(name),
        engine: p.engine.engine(),
        adsr: p.adsr,
        knobs,
        held: state.synth.dragging,
    }
}

/// The keyboard: lit where held, the computer's keys written on theirs,
/// the Cs on theirs where no computer key is.
fn keyboard(state: &State) -> Keyboard {
    let tab = &state.synth;
    let on_screen = |note: f32| {
        let k = (note - LOW).round();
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
            labels.push((c, format!("C{}", 4 + c / 12)));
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
        LayerAsk::Before => "Move ‹",
        LayerAsk::After => "Move ›",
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
            if r.kind == Kind::Layered {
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
