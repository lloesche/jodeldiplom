//! The Synth tab ([`Side::Synth`]): a synth and nothing else, knowing
//! nothing of themes or the game. On the left the instrument library, one list
//! ([`State::shelf`]: the built-in instruments, then the user's own; an edited
//! built-in one and the user's own marked), searched by name after `/`;
//! the instrument selected is loaded into the editor in the middle: its patch
//! (its engine, its envelope, its parameters, by their tables:
//! [`jodel_synth::params`]), a layered instrument's layers each edited on its
//! own, added, taken out, moved and swapped ([`layers`]: a patch made
//! layered too). An edit lives in the state's books of instruments and
//! their layers ([`crate::core::book`]) until it is saved or discarded,
//! each a step of the tab's history ([`crate::core::history`]: `ctrl+z`
//! undoes it); the
//! header's actions write the library ([`library`]: New, Save, Save as, As
//! built, Discard edits, Rename, Delete), the name a new instrument is given checked as
//! the library checks it. The keyboard plays the instrument selected, as
//! edited: two octaves on screen, and the computer's keys (`a` to `'` the
//! white keys, `w e t y u o p` the black ones, `z` and `x` an octave down
//! and up), each note held as long as its key (its own: the others held
//! hold on); a layered instrument's note is struck on every layer.

pub mod layers;
mod library;

pub use layers::{LayerAsk, LayerChoice, LayerOption, PickFor, Picking};
pub(crate) use library::InstrumentLibrary;

pub use crate::core::header::{Ask, Can, Prompt, Refusal, Search};

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::header::{self, Header};
use super::keymap::Op;
use super::{Bench, Effect, Side, State, Struck};
use crate::instruments::{Entry, Kind};
use crate::sfx::bench::Held;

/// The keyboard's lowest note on screen (C4).
pub const LOW: f32 = 60.0;
/// The keys it has on screen: two octaves.
pub const KEYS: u8 = 24;

/// The farthest the computer's keys shift by octaves, either way.
const OCTAVES: i32 = 2;

/// The Synth tab.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SynthTab {
    /// The instrument selected, by its name (none: the first listed).
    pub instrument: Option<String>,
    /// Which of its layers is shown (a layered instrument's).
    pub layer: usize,
    /// The search: what is typed, and whether it is still typed.
    pub search: Option<Search>,
    /// The header's prompt, the instrument waited for, the edits to drop
    /// ([`library`]).
    pub header: Header,
    /// The computer's keys held: each one's place on the keyboard and its
    /// note.
    pub held: Vec<(u8, f32)>,
    /// The note the pointer holds on the keyboard.
    pub mouse: Option<f32>,
    /// The instrument the notes held play (another selected lets them go).
    pub on: Option<String>,
    /// The computer's keys' octave shift.
    pub octave: i32,
    /// The parameter whose slider the pointer holds.
    pub dragging: Option<usize>,
    /// The list a layer is chosen from, while it is open ([`layers`]).
    pub picking: Option<Picking>,
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug, PartialEq)]
pub enum SynthAction {
    /// An instrument clicked in the list: selected.
    Pick(String),
    /// One of the selected instrument's layers shown.
    Layer(usize),
    /// The layer's patch on another engine, at its default parameters.
    Engine(&'static str),
    /// A parameter's slider pressed or dragged to `share` of its way.
    Slide {
        /// The parameter (its place among the patch's knobs:
        /// [`Patch::knobs`]).
        knob: usize,
        /// Where, 0 to 1.
        share: f32,
    },
    /// The slider let go of.
    SlideEnd,
    /// A parameter set to `value` (a choice's option, a switch).
    Set {
        /// The parameter.
        knob: usize,
        /// Its value.
        value: f32,
    },
    /// The search being typed (a click on its field).
    Search,
    /// A header's action: done, or its prompt opened where it asks first.
    Ask(Ask),
    /// The prompt's answer: done as asked, if it can be.
    Confirm,
    /// The prompt closed, nothing done.
    Cancel,
    /// The instrument heard once (middle C).
    Tap,
    /// The instrument named heard once (middle C), the one selected or
    /// not (its row's ▶ in the list).
    Hear(String),
    /// The pointer holds this note on the keyboard (none: no note).
    Press(Option<f32>),
    /// Every key let go of (the window left).
    LetGo,
    /// A layer action ([`layers`]): the list opened to add or swap one,
    /// the layer shown taken out or moved.
    Layers(LayerAsk),
    /// A layer chosen from the list open.
    LayerChoose(LayerChoice),
    /// The list closed, nothing chosen.
    LayerClose,
    /// The layer shown heard alone, once (middle C).
    LayerSolo,
}

/// The instruments listed: the library's, those whose names hold the search
/// (case aside).
pub fn listed(state: &State) -> impl Iterator<Item = &Entry> + '_ {
    header::listed::<InstrumentLibrary>(state)
}

/// The instrument selected ([`header::selected`]: the one named, else the first
/// listed; none while the one named is waited for).
pub fn selected(state: &State) -> Option<&Entry> {
    header::selected::<InstrumentLibrary>(state)
}

/// The selected instrument's patches, each by its instrument's name, as the
/// books have them (edited, saved, or built in): a patch's itself, a layered
/// instrument's each layer, as edited (one that is no patch passed over).
pub fn patches(state: &State) -> Vec<(String, Patch)> {
    let Some(entry) = selected(state) else {
        return Vec::new();
    };
    (state.patches.struck(&state.layers, &entry.name).into_iter())
        .filter_map(|(n, p)| Some((n, p?)))
        .collect()
}

/// The instrument `entry`'s kind as edited: layered where its layers are
/// (a patch made layered, not saved yet, too). The list, the header and
/// the library's actions all go by it.
pub fn kind(state: &State, entry: &Entry) -> Kind {
    match state.layers.layered(&entry.name) {
        Some(_) => Kind::Layered,
        None => entry.kind,
    }
}

/// The names of `entry`'s patches with edits not saved yet (a new layer
/// among them), its layers as edited.
pub(crate) fn unsaved(state: &State, entry: &Entry) -> Vec<String> {
    (state.patches.struck(&state.layers, &entry.name).into_iter())
        .map(|(n, _)| n)
        .filter(|n| state.patches.status(n).is_edited())
        .collect()
}

/// Whether `entry` has edits not saved yet: of its patches, or of its
/// layers (what the list's dot, the header and Save go by).
pub fn has_edits(state: &State, entry: &Entry) -> bool {
    state.layers.status(&entry.name).is_edited() || !unsaved(state, entry).is_empty()
}

/// The layer shown: its instrument's name and its patch.
pub fn layer(state: &State) -> Option<(String, Patch)> {
    let all = patches(state);
    let k = state.synth.layer.min(all.len().saturating_sub(1));
    all.into_iter().nth(k)
}

/// The note on the keyboard at the computer key's place `k`, the keys
/// shifted `octave` octaves.
pub fn key_note(octave: i32, k: u8) -> f32 {
    LOW + 12.0 * octave as f32 + f32::from(k)
}

/// The layer shown changed by `change`, if that changes it.
fn edit(state: &mut State, change: impl FnOnce(&mut Patch)) {
    if let Some((name, _)) = layer(state) {
        state.patches.edit(&mut state.history, &name, change);
    }
}

/// The instrument `name` selected, its first layer shown.
fn select(state: &mut State, name: &str) {
    if state.synth.instrument.as_deref() != Some(name) {
        state.synth.instrument = Some(name.to_owned());
        state.synth.layer = 0;
    }
}

/// The patch `name` shown after an undo or a redo put it back
/// ([`crate::core::history::restore`]): as the layer of the instrument
/// selected that it is, else as a layer of an instrument it is one of
/// (a new layer, not in the library yet), else as the instrument selected.
pub(crate) fn reveal(state: &mut State, name: &str) {
    if let Some(k) = patches(state).iter().position(|(n, _)| n == name) {
        state.synth.layer = k;
        return;
    }
    let of = state.layers.users(name).into_iter().next();
    match of.filter(|_| state.catalog.shelf.entry(name).is_none()) {
        Some(instrument) => {
            select(state, &instrument);
            if let Some(k) = patches(state).iter().position(|(n, _)| n == name) {
                state.synth.layer = k;
            }
        }
        None => select(state, name),
    }
}

/// The instrument `name`'s layers shown after an undo or a redo put them
/// back (`was`: before): it selected, the first layer that changed shown
/// (none changed: the one shown stays).
pub(crate) fn reveal_layers(state: &mut State, name: &str, was: &[String]) {
    select(state, name);
    let now = patches(state);
    let n = now.len().max(was.len());
    if let Some(k) = (0..n).find(|&k| now.get(k).map(|(l, _)| l) != was.get(k)) {
        state.synth.layer = k.min(now.len().saturating_sub(1));
    }
}

/// A note of the keyboard pressed, on the instrument selected, held by `held`.
fn down(state: &mut State, note: f32, held: Held, fx: &mut Vec<Effect>) {
    let Some(instrument) = selected(state).map(|e| e.name.clone()) else {
        return;
    };
    state.synth.on = Some(instrument.clone());
    fx.push(Effect::Bench(Bench::Down {
        instrument,
        note,
        held,
    }));
}

/// A note held by `held` let go of; none held any more, no instrument played
/// on.
fn up(state: &mut State, held: Held, fx: &mut Vec<Effect>) {
    fx.push(Effect::Bench(Bench::Up { held }));
    if state.synth.held.is_empty() && state.synth.mouse.is_none() {
        state.synth.on = None;
    }
}

/// Every note held let go of, and a slider.
fn let_go(state: &mut State, fx: &mut Vec<Effect>) {
    let mut held: Vec<Held> = state.synth.held.drain(..).map(|h| Held::Key(h.0)).collect();
    held.extend(state.synth.mouse.take().map(|_| Held::Pointer));
    for h in held {
        up(state, h, fx);
    }
    state.synth.on = None;
    state.synth.dragging = None;
}

/// The computer key at place `k` of the keyboard let go of
/// ([`crate::core::Action::Released`] of [`Op::SynthNote`]): its note,
/// if it held one.
pub(crate) fn key_up(state: &mut State, k: i8, fx: &mut Vec<Effect>) {
    let Ok(k) = u8::try_from(k) else {
        return;
    };
    if let Some(i) = state.synth.held.iter().position(|h| h.0 == k) {
        state.synth.held.remove(i);
        up(state, Held::Key(k), fx);
    }
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: SynthAction, fx: &mut Vec<Effect>) {
    match what {
        SynthAction::Pick(name) => select(state, &name),
        SynthAction::Layer(k) => {
            let n = patches(state).len();
            state.synth.layer = k.min(n.saturating_sub(1));
        }
        SynthAction::Engine(name) => {
            if let Some(engine) = AnyParams::of_engine(name) {
                edit(state, |p| {
                    if p.engine.engine() != name {
                        p.engine = engine;
                    }
                });
            }
        }
        SynthAction::Slide { knob, share } => {
            state.synth.dragging = Some(knob);
            edit(state, |p| {
                if let Some(n) = p.knob(knob) {
                    p.set(knob, n.spec.kind.at(share));
                }
            });
        }
        SynthAction::SlideEnd => state.synth.dragging = None,
        SynthAction::Set { knob, value } => edit(state, |p| {
            p.set(knob, value);
        }),
        SynthAction::Search => {
            state.synth.picking = None;
            Search::begin(&mut state.synth.search);
        }
        SynthAction::Ask(ask) => {
            state.synth.picking = None;
            header::ask::<InstrumentLibrary>(state, ask, fx);
        }
        SynthAction::Confirm => header::confirm::<InstrumentLibrary>(state, fx),
        SynthAction::Cancel => state.synth.header.prompt = None,
        SynthAction::Tap => {
            if let Some(instrument) = selected(state).map(|e| e.name.clone()) {
                act(state, SynthAction::Hear(instrument), fx);
            }
        }
        SynthAction::Hear(instrument) => {
            let what = Struck::Instrument(instrument);
            fx.push(Effect::Bench(Bench::Tap { what, note: LOW }));
        }
        SynthAction::Press(note) => {
            if note != state.synth.mouse {
                if std::mem::replace(&mut state.synth.mouse, note).is_some() {
                    up(state, Held::Pointer, fx);
                }
                if let Some(new) = note {
                    down(state, new, Held::Pointer, fx);
                }
            }
        }
        SynthAction::LetGo => let_go(state, fx),
        SynthAction::Layers(ask) => layers::ask(state, ask),
        SynthAction::LayerChoose(choice) => layers::choose(state, choice),
        SynthAction::LayerClose => state.synth.picking = None,
        SynthAction::LayerSolo => layers::solo(state, fx),
    }
}

/// Whether the list a layer is chosen from is open (the keys are its).
pub fn picking(state: &State) -> bool {
    state.showing(Side::Synth) && state.synth.picking.is_some()
}

/// Whether the search is being typed (the keys type it).
pub fn searching(state: &State) -> bool {
    state.showing(Side::Synth) && header::searching::<InstrumentLibrary>(state)
}

/// Whether a name is being written, or a removal confirmed (the keys are
/// the prompt's).
pub fn writing(state: &State) -> bool {
    state.showing(Side::Synth) && header::writing::<InstrumentLibrary>(state)
}

/// A character typed into the prompt's name, or the search, while it is
/// typed; whether it was. A search typed selects the first instrument it finds
/// unless the one selected is among them.
pub fn typed(state: &mut State, c: char) -> bool {
    if writing(state) {
        header::typed::<InstrumentLibrary>(state, c);
        return true;
    }
    if picking(state) {
        return layers::typed(state, c);
    }
    if !searching(state) {
        return false;
    }
    header::search_typed::<InstrumentLibrary>(state, c);
    true
}

/// What a key does on the tab; whether it was the tab's. While a name is
/// written the keys are the prompt's ([`header::key`]); while the search
/// is typed, its own (`enter` keeps it, `esc` clears it).
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if writing(state) {
        return header::key::<InstrumentLibrary>(state, op, fx);
    }
    if picking(state) {
        return layers::key(state, op);
    }
    if searching(state) {
        return header::search_key::<InstrumentLibrary>(state, op);
    }
    if header::list_key::<InstrumentLibrary>(state, op) {
        return true;
    }
    if let Some(ask) = layers::of_op(op) {
        layers::ask(state, ask);
        return true;
    }
    match op {
        Op::Open => act(state, SynthAction::Tap, fx),
        Op::SynthAtom(by) => {
            let n = patches(state).len().max(1) as i32;
            state.synth.layer = (state.synth.layer as i32 + i32::from(by)).rem_euclid(n) as usize;
        }
        Op::SynthNote(k) => {
            let Ok(k) = u8::try_from(k) else {
                return true;
            };
            if !state.synth.held.iter().any(|h| h.0 == k) {
                let note = key_note(state.synth.octave, k);
                state.synth.held.push((k, note));
                down(state, note, Held::Key(k), fx);
            }
        }
        Op::SynthOctave(by) => {
            state.synth.octave = (state.synth.octave + i32::from(by)).clamp(-OCTAVES, OCTAVES);
        }
        op => return header::key_op::<InstrumentLibrary>(state, op, fx),
    }
    true
}

/// After any action: the notes held are let go of, and a slider, once the
/// tab is left, and the search typed and the prompt close; the notes, once
/// another instrument is selected. An instrument named that the library no
/// longer has (and none waited for) gives way to the first listed.
pub(crate) fn settle(state: &mut State, fx: &mut Vec<Effect>) {
    if !state.showing(Side::Synth) {
        state.synth.header.prompt = None;
        state.synth.picking = None;
        Search::settle(&mut state.synth.search);
    }
    header::settle::<InstrumentLibrary>(state);
    layers::settle(state);
    let t = &state.synth;
    let left = !state.showing(Side::Synth)
        && (!t.held.is_empty() || t.mouse.is_some() || t.dragging.is_some());
    let shown = selected(state).map(|e| e.name.as_str());
    if left || t.on.as_deref().is_some_and(|on| Some(on) != shown) {
        let_go(state, fx);
    }
}

#[cfg(test)]
mod tests;
