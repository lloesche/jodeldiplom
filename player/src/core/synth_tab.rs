//! The Synth tab ([`Side::Synth`]): a synth and nothing else, knowing
//! nothing of themes or the game. On the left the instrument library, one list
//! ([`State::shelf`]: the built-in instruments, then the user's own; an edited
//! built-in one and the user's own marked), searched by name after `/`;
//! the instrument selected is loaded into the editor in the middle: its patch
//! (its engine, its envelope, its parameters, by their tables:
//! [`jodel_synth::params`]), a layered instrument's layers each edited on its
//! own. An edit lives in the state's book of instruments
//! ([`crate::core::book`]) until it is saved or undone; the header's
//! actions write the library ([`library`]: New, Save, Save as, As built,
//! Undo edits, Rename, Delete), the name a new instrument is given checked as
//! the library checks it. The keyboard plays the instrument selected, as
//! edited: two octaves on screen, and the computer's keys (`a` to `'` the
//! white keys, `w e t y u o p` the black ones, `z` and `x` an octave down
//! and up), each note held as long as its key (its own: the others held
//! hold on); a layered instrument's note is struck on every layer.

mod library;

pub(crate) use library::answered;
pub use library::{can, check, problem, Ask, Can, Drop, Prompt, Refusal};

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::keymap::Op;
use super::{Bench, Effect, Side, State, Struck};
use crate::instruments::Entry;
use crate::sfx::bench::Held;

/// The keyboard's lowest note on screen (C4).
pub const LOW: f32 = 60.0;
/// The keys it has on screen: two octaves.
pub const KEYS: u8 = 24;

/// The farthest the computer's keys shift by octaves, either way.
const OCTAVES: i32 = 2;

/// The instruments `page up` and `page down` step over.
const PAGE: isize = 10;

/// The Synth tab.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SynthTab {
    /// The instrument selected, by its name (none: the first listed).
    pub instrument: Option<String>,
    /// Which of its layers is shown (a layered instrument's).
    pub layer: usize,
    /// The search: what is typed, and whether it is still typed.
    pub search: Option<Search>,
    /// The name being written for a new instrument or a rename, or a removal
    /// asked to be confirmed.
    pub prompt: Option<Prompt>,
    /// The instrument selected that is asked written and whose answer from the
    /// library's writer has not come yet (shown once it is written).
    pub waiting: Option<String>,
    /// The edits Save as took, dropped as the writer says each copy is
    /// written.
    pub drops: Vec<Drop>,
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
}

/// The search of the instruments by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Search {
    /// Being typed: the keys type it.
    Typing(String),
    /// Typed: the list stays searched, the keys are the tab's.
    Held(String),
}

impl Search {
    /// What is typed.
    pub fn text(&self) -> &str {
        match self {
            Search::Typing(s) | Search::Held(s) => s,
        }
    }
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
}

/// The instruments listed: the library's, those whose names hold the search
/// (case aside).
pub fn listed(state: &State) -> impl Iterator<Item = &Entry> + '_ {
    let find = (state.synth.search.as_ref())
        .map(|s| s.text().to_lowercase())
        .filter(|f| !f.is_empty());
    (state.catalog.shelf.entries().iter())
        .filter(move |e| (find.as_ref()).is_none_or(|f| e.name.to_lowercase().contains(f)))
}

/// Whether the instrument `name` is waited for.
fn waiting_for(state: &State, name: &str) -> bool {
    state.synth.waiting.as_deref() == Some(name)
}

/// The instrument selected: the one named, else (none named, or one the library
/// does not have and none waited for) the first listed; none while the one
/// named is waited for.
pub fn selected(state: &State) -> Option<&Entry> {
    let first = || {
        listed(state)
            .next()
            .or_else(|| state.catalog.shelf.entries().first())
    };
    match &state.synth.instrument {
        Some(name) => match state.catalog.shelf.entry(name) {
            Some(e) => Some(e),
            None if waiting_for(state, name) => None,
            None => first(),
        },
        None => first(),
    }
}

/// The selected instrument's patches, each by its instrument's name, as the
/// book has them (edited, saved, or built in): a patch's itself, a layered
/// instrument's each layer (one that is no patch passed over).
pub fn patches(state: &State) -> Vec<(String, Patch)> {
    let Some(entry) = selected(state) else {
        return Vec::new();
    };
    (state
        .patches
        .struck(&state.catalog.shelf, &entry.name)
        .into_iter())
    .filter_map(|(n, p)| Some((n, p?)))
    .collect()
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
        state.patches.edit(&name, change);
    }
}

/// The instrument `name` selected, its first layer shown.
fn select(state: &mut State, name: &str) {
    if state.synth.instrument.as_deref() != Some(name) {
        state.synth.instrument = Some(name.to_owned());
        state.synth.layer = 0;
    }
}

/// The instrument `by` places on from the selected one in the list (from
/// before the first, none of it selected), within it.
fn step(state: &mut State, by: isize) {
    let list: Vec<&Entry> = listed(state).collect();
    let Some(last) = list.len().checked_sub(1) else {
        return;
    };
    let at = selected(state).and_then(|s| list.iter().position(|e| e.name == s.name));
    let to = match at {
        Some(k) => (k as isize).saturating_add(by).clamp(0, last as isize) as usize,
        None if by < 0 => 0,
        None => (by.saturating_sub(1)).clamp(0, last as isize) as usize,
    };
    let name = list[to].name.clone();
    select(state, &name);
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
            let text =
                (state.synth.search.take()).map_or_else(String::new, |s| s.text().to_owned());
            state.synth.search = Some(Search::Typing(text));
        }
        SynthAction::Ask(ask) => library::ask(state, ask, fx),
        SynthAction::Confirm => library::confirm(state, fx),
        SynthAction::Cancel => state.synth.prompt = None,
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
    }
}

/// Whether the search is being typed (the keys type it).
pub fn searching(state: &State) -> bool {
    state.showing(Side::Synth) && matches!(state.synth.search, Some(Search::Typing(_)))
}

/// Whether a name is being written, or a removal confirmed (the keys are
/// the prompt's).
pub fn writing(state: &State) -> bool {
    state.showing(Side::Synth) && state.synth.prompt.is_some()
}

/// A character typed into the prompt's name, or the search, while it is
/// typed; whether it was. A search typed selects the first instrument it finds
/// unless the one selected is among them.
pub fn typed(state: &mut State, c: char) -> bool {
    if writing(state) {
        if let Some(p) = state.synth.prompt.as_mut() {
            p.typed(c);
        }
        return true;
    }
    if !searching(state) {
        return false;
    }
    if let Some(Search::Typing(text)) = &mut state.synth.search {
        text.push(c);
    }
    follow_search(state);
    true
}

/// The selection on an instrument the search finds: the one selected if it is
/// among them, else the first.
fn follow_search(state: &mut State) {
    let chosen = selected(state).map(|e| e.name.clone());
    if listed(state).any(|e| Some(&e.name) == chosen.as_ref()) {
        return;
    }
    let first = listed(state).next().map(|e| e.name.clone());
    if let Some(first) = first {
        select(state, &first);
    }
}

/// What a key does on the tab; whether it was the tab's. While a name is
/// written the keys are the prompt's ([`library::key`]); while the search
/// is typed, its own (`enter` keeps it, `esc` clears it).
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if writing(state) {
        return library::key(state, op, fx);
    }
    if searching(state) {
        match op {
            Op::Erase => {
                if let Some(Search::Typing(text)) = &mut state.synth.search {
                    text.pop();
                }
                follow_search(state);
            }
            Op::Accept => {
                if let Some(Search::Typing(text)) = state.synth.search.take() {
                    state.synth.search = (!text.is_empty()).then_some(Search::Held(text));
                }
            }
            Op::Back => state.synth.search = None,
            _ => return false,
        }
        return true;
    }
    match op {
        Op::Up => step(state, -1),
        Op::Down => step(state, 1),
        Op::PageUp => step(state, -PAGE),
        Op::PageDown => step(state, PAGE),
        Op::Top => step(state, isize::MIN),
        Op::Bottom => step(state, isize::MAX),
        Op::Open => act(state, SynthAction::Tap, fx),
        Op::Filter => act(state, SynthAction::Search, fx),
        Op::Back if state.synth.search.is_some() => state.synth.search = None,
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
        Op::SynthDelete => library::ask_removal(state, fx),
        op => match Ask::of_op(op) {
            Some(ask) => library::ask(state, ask, fx),
            None => return false,
        },
    }
    true
}

/// After any action: the notes held are let go of, and a slider, once the
/// tab is left, and the search typed and the prompt close; the notes, once
/// another instrument is selected. An instrument named that the library no
/// longer has (and none waited for) gives way to the first listed.
pub(crate) fn settle(state: &mut State, fx: &mut Vec<Effect>) {
    if !state.showing(Side::Synth) {
        state.synth.prompt = None;
        if let Some(Search::Typing(text)) = state.synth.search.take() {
            state.synth.search = (!text.is_empty()).then_some(Search::Held(text));
        }
    }
    let gone = (state.synth.instrument.as_deref())
        .is_some_and(|n| state.catalog.shelf.entry(n).is_none() && !waiting_for(state, n));
    if gone {
        state.synth.instrument = selected(state).map(|e| e.name.clone());
        state.synth.layer = 0;
    }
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
