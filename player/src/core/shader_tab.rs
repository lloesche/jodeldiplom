//! The Shader tab ([`Side::Shader`]): a workbench for Karaoke mode's looks
//! ([`jodel_looks`]). The song heard's pictures are drawn under the stage:
//! its story's scenes as the mode draws them wherever it has them (the
//! game on or off), else its cover sharp and still, else a built-in
//! picture, never the dark ground ([`crate::gui::backdrop::Shows::of`]);
//! the tab's look in force while it shows ([`State::look`]), moved by the
//! song exactly as in the game (nothing queued: a made-up one at 120 a
//! minute, [`made_up_beat`]). The presets are listed by family (the user's
//! own first), searched by `/`; one picked is the stack edited: its
//! passes added, taken out and moved, each pass's knobs on sliders (their
//! ranges and meanings from the pass), each knob's driver chosen and how
//! far it moves it. What the guards measure
//! on what is drawn shows beside it ([`Readout`]): the most flashes in a
//! second, the lyrics' contrast, the frame's exposure and the strength the
//! look draws at; the stack's cost against the budget beside them.
//!
//! The looks are a book ([`crate::core::book::LookBook`], [`State::looks`]),
//! kept as the Synth and Sequencer tabs keep theirs: the tab holds the id
//! of the one selected (the list's cursor is on it), every edit is that
//! look's edit in the book (it stays while another is picked, marked
//! edited), each a step of the tab's history ([`crate::core::history`]:
//! `ctrl+z` undoes it, the look and its pass selected again). Keep writes
//! the look under its id (a preset's as the user's edit over it), Discard
//! edits drops what is not kept, As built (asked first) sets a preset
//! back, its file over it deleted, and Delete (asked first) deletes one of
//! the user's own. The writer ([`crate::store::looks::LookStore`]) answers
//! each job with the looks read again ([`State::take_looks`]).

use jodel_looks::presets;
use jodel_looks::{Driver, Layer, Look, Pass};

use super::book::Status;
use super::header::{Ask, Prompt};
use super::keymap::Op;
use super::{Effect, Side, State};
use crate::store::looks::LookJob;

/// The family the user's own looks are listed in.
pub const YOURS: &str = "yours";

/// What the guards measured on what the tab drew lately: the most
/// flashes in any second of the last few, the lyric band's contrast
/// (white words against its brightest tenth, 1 to 21), the frame's
/// exposure (the share of it clipped, its mean light) and the strength the
/// look draws at to keep it (1: as made). (What the stack costs and what
/// the budget drops are the look's own: [`Look::check`].)
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Readout {
    /// The most flashes in a second.
    pub flashes: usize,
    /// The lyrics' contrast.
    pub contrast: f32,
    /// The share clipped.
    pub clipped: f32,
    /// The mean light.
    pub mean: f32,
    /// The strength it draws at.
    pub strength: f32,
}

/// The Shader tab.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShaderTab {
    /// The look selected, edited, by its id in the book ([`State::looks`];
    /// none, or one not there: the first preset). The list's cursor is on
    /// it ([`cursor`]).
    pub selected: Option<String>,
    /// The search (none: none).
    pub search: Option<Search>,
    /// The pass of the stack selected.
    pub layer: usize,
    /// The slider the pointer holds.
    pub dragging: Option<KnobRef>,
    /// What the guards measured.
    pub readout: Readout,
    /// As built or Delete asked to be confirmed.
    pub prompt: Option<Prompt>,
}

/// The search over the presets: being typed, or held (typed, then
/// accepted).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Search {
    /// Being typed.
    Typing(String),
    /// Held.
    Held(String),
}

impl Search {
    /// What it searches for.
    pub fn text(&self) -> &str {
        match self {
            Search::Typing(t) | Search::Held(t) => t,
        }
    }
}

/// A slider of the selected pass: a slot's ([`Pass::slots`]: a knob's, or
/// the mix's) value, or how far its driver moves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnobRef {
    /// The slot.
    pub slot: usize,
    /// Which of its sliders.
    pub part: Part,
}

/// Which of a slot's sliders: its value, or its driver's amount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Its value.
    Value,
    /// Its driver's amount.
    Amount,
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug, PartialEq)]
pub enum ShaderAction {
    /// The look at its place in [`listed`] picked: the stack is it.
    Pick(usize),
    /// A pass of the stack selected.
    Layer(usize),
    /// A pass added after the one selected.
    Add(&'static str),
    /// A pass of the stack taken out.
    Remove(usize),
    /// A pass moved so many places on (back, when negative).
    Move(usize, i32),
    /// A slider of the selected pass set to `share` of its way (a value
    /// from the least to the most; a driver's amount from -1 to 1).
    Set {
        /// The slider.
        at: KnobRef,
        /// Where, 0 to 1.
        share: f32,
    },
    /// The slider let go of.
    SlideEnd,
    /// A slot's driver a step round (none, then every driver).
    Driver {
        /// The slot.
        slot: usize,
        /// Which way.
        by: i32,
    },
    /// The search's text.
    Search(String),
    /// The look's edits kept, under its id.
    Keep,
    /// The look's edits not kept dropped.
    Discard,
    /// A preset set back as built, or one of the user's own deleted: asked
    /// to be confirmed first ([`removal`]).
    Removal,
    /// The prompt's answer: done as asked.
    Confirm,
    /// The prompt closed, nothing done.
    Cancel,
    /// What the guards measured on the frames drawn.
    Readout(Readout),
}

/// Whether the tab shows.
pub fn shows(state: &State) -> bool {
    state.showing(Side::Shader)
}

/// Whether the tab moves its look with a made-up song: it shows and
/// nothing is queued to hear (a song queued is heard as in the game,
/// analysed or not, playing or not).
pub fn made_up_beat(state: &State) -> bool {
    shows(state) && super::karaoke::song_index(state).is_none()
}

/// The user's own looks (each as the book has it; nothing built in under
/// their ids), in their ids' order.
pub fn kept(state: &State) -> Vec<&Look> {
    (state.looks.names())
        .filter(|id| state.looks.kept(id).is_some() && state.looks.beneath(id).is_none())
        .filter_map(|id| state.looks.get(id))
        .collect()
}

/// The looks the list shows: the user's own, then every preset family's,
/// then every pass as a look of its own under its pass family's group,
/// each with its group's name and as the book has it (a preset's edits
/// kept over it in its own row), as the search finds them (none: all).
pub fn listed(state: &State) -> Vec<(&str, &Look)> {
    let words: Vec<String> = (state.shader.search.as_ref())
        .map(|s| s.text().to_lowercase())
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let found = |family: &str, l: &Look| {
        let text = format!("{family} {} {} {}", l.id, l.name, l.tags.join(" ")).to_lowercase();
        words.iter().all(|w| text.contains(w.as_str()))
    };
    let kept = kept(state).into_iter().map(|l| (YOURS, l));
    let built = (presets::families().iter())
        .chain(presets::pass_families())
        .flat_map(|f| {
            (f.looks.iter()).map(move |l| (f.family.as_str(), state.looks.get(&l.id).unwrap_or(l)))
        });
    kept.chain(built).filter(|(f, l)| found(f, l)).collect()
}

/// The id of the look selected: the tab's, where the book has it, else the
/// first preset's (the built-in presets are never none: a test holds
/// them).
pub fn selected(state: &State) -> &str {
    match state.shader.selected.as_deref() {
        Some(id) if state.looks.get(id).is_some() => id,
        _ => &presets::all()[0].id,
    }
}

/// Where the list's cursor is: the look selected's row (none: the search
/// hides it).
pub fn cursor(state: &State) -> Option<usize> {
    let id = selected(state);
    listed(state).iter().position(|(_, l)| l.id == id)
}

/// The stack edited: the look selected as the book has it.
pub fn look(state: &State) -> &Look {
    let id = selected(state);
    state.looks.get(id).unwrap_or(&presets::all()[0])
}

/// The pass of the stack selected, and its place.
pub fn layer(state: &State) -> Option<(usize, &Layer, &'static Pass)> {
    let look = look(state);
    let i = state.shader.layer.min(look.layers.len().checked_sub(1)?);
    let l = &look.layers[i];
    Some((i, l, jodel_looks::passes::named(&l.pass)?))
}

/// The value of `layer`'s slot `slot` on its `pass` ([`Layer::values`]).
pub fn value(layer: &Layer, pass: &Pass, slot: usize) -> f32 {
    layer.values(pass).get(slot).copied().unwrap_or(0.0)
}

/// The music moving `layer`'s slot `slot` on its `pass` (none: none):
/// what moves it and how far ([`Layer::drives`]).
pub fn drive(layer: &Layer, pass: &Pass, slot: usize) -> Option<(Driver, f32)> {
    let name = pass.slot(slot)?.name;
    (layer.drives(pass).iter())
        .find(|d| d.knob == name)
        .map(|d| (d.by, d.amount))
}

/// Whether the look `id` has edits not kept yet (what Keep writes and
/// Discard edits drops).
pub fn edited(state: &State, id: &str) -> bool {
    state.looks.status(id).is_edited()
}

/// What the removal key asks of the look selected: Delete for one of the
/// user's own, As built for a preset that is not as built; none for a
/// preset as built.
pub fn removal(state: &State) -> Option<Ask> {
    let id = selected(state);
    if state.looks.beneath(id).is_none() {
        return Some(Ask::Delete);
    }
    (state.looks.status(id) != Status::AsBuilt).then_some(Ask::AsBuilt)
}

/// The look selected changed by `change` in the book (a step of the
/// history), the selected pass kept in it.
fn edit(state: &mut State, change: impl FnOnce(&mut Look, &mut usize)) {
    let id = selected(state).to_owned();
    let mut at = state.shader.layer;
    (state.looks).edit(&mut state.history, &id, |look| change(look, &mut at));
    state.shader.layer = at.min(look(state).layers.len().saturating_sub(1));
}

/// The selected pass changed by `change`.
fn edit_layer(state: &mut State, change: impl FnOnce(&mut Layer, &'static Pass)) {
    let Some((i, _, pass)) = layer(state) else {
        return;
    };
    edit(state, |look, _| change(&mut look.layers[i], pass));
}

/// `layer`'s drives on its `pass` as its own (as they move it:
/// [`Layer::drives`]).
fn own_drives<'a>(layer: &'a mut Layer, pass: &Pass) -> &'a mut Vec<jodel_looks::Drive> {
    layer.drive.get_or_insert_with(|| pass.natural.to_vec())
}

/// The look at `k` in the list selected (as the book has it), its first
/// pass selected.
fn pick(state: &mut State, k: usize) {
    let listed = listed(state);
    let Some(last) = listed.len().checked_sub(1) else {
        return;
    };
    let id = listed[k.min(last)].1.id.clone();
    state.shader.layer = 0;
    state.shader.selected = Some(id);
}

/// The look `id` selected; a search that hides it cleared, so the list's
/// cursor is on it.
fn select(state: &mut State, id: &str) {
    state.shader.selected = Some(id.to_owned());
    if cursor(state).is_none() {
        state.shader.search = None;
    }
}

/// The look `id` shown after an undo or a redo put it back
/// ([`crate::core::history::restore`]; `was`: it before): selected, and
/// the first pass that changed (none changed: the pass selected stays).
pub(crate) fn reveal(state: &mut State, id: &str, was: &Look) {
    select(state, id);
    let now = &look(state).layers;
    let n = now.len().max(was.layers.len());
    if let Some(i) = (0..n).find(|&i| now.get(i) != was.layers.get(i)) {
        state.shader.layer = i.min(now.len().saturating_sub(1));
    }
}

/// The look `by` rows on from the cursor's (from before the first, none of
/// them on it), within the list.
fn step(state: &mut State, by: isize) {
    let n = listed(state).len();
    let Some(last) = n.checked_sub(1) else {
        return;
    };
    let to = match cursor(state) {
        Some(k) => (k as isize).saturating_add(by).clamp(0, last as isize) as usize,
        None if by < 0 => 0,
        None => (by.saturating_sub(1)).clamp(0, last as isize) as usize,
    };
    pick(state, to);
}

/// The first look of the family `by` families on from the selected
/// one's.
fn family_step(state: &mut State, by: i32) {
    let listed = listed(state);
    let mut families: Vec<&str> = listed.iter().map(|(f, _)| *f).collect();
    families.dedup();
    let now = cursor(state).and_then(|k| listed.get(k)).map(|(f, _)| *f);
    let at = families.iter().position(|f| Some(*f) == now).unwrap_or(0) as i32;
    let to = families.get((at + by).clamp(0, families.len() as i32 - 1).max(0) as usize);
    if let Some(k) = to.and_then(|to| listed.iter().position(|(f, _)| f == to)) {
        pick(state, k);
    }
}

/// The look selected's edits kept under its id (a preset's as the user's
/// edit over it, the user's own in its file): what to write, the book read
/// again once it is (one that is not written is an edit again).
fn keep(state: &mut State, fx: &mut Vec<Effect>) {
    let id = selected(state).to_owned();
    match state.looks.keep(&id) {
        Ok(look) => {
            fx.push(Effect::Look(LookJob::Keep(look)));
            state.info(format!("{id} kept"));
        }
        Err(_) => state.info(format!("{id} has no edits to keep")),
    }
}

/// The look selected's edits not kept dropped (a step of the history).
fn discard(state: &mut State) {
    let id = selected(state).to_owned();
    if state.looks.discard(&mut state.history, &id) {
        state.info(format!("{id}: edits discarded"));
    } else {
        state.info(format!("{id} has no edits to discard"));
    }
}

/// The removal key or button: its prompt opened ([`removal`]), or said
/// why there is nothing to do.
fn ask_removal(state: &mut State) {
    let id = selected(state).to_owned();
    match removal(state) {
        Some(ask) => {
            state.shader.prompt = Some(Prompt {
                ask,
                item: id,
                text: String::new(),
                save: None,
            });
        }
        None => state.info(format!("{id} is as built")),
    }
}

/// The prompt's answer: As built (the preset's edits dropped, a step of
/// the history, and its file over it deleted) or Delete (the user's own
/// look's file deleted; the book and the history follow once it is gone,
/// the next look listed selected now). A look gone meanwhile, it closes.
fn confirm(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(p) = state.shader.prompt.take() else {
        return;
    };
    let id = p.item;
    if state.looks.get(&id).is_none() {
        state.info(format!("{id} is no longer there"));
        return;
    }
    match p.ask {
        Ask::AsBuilt => {
            let saved = state.looks.kept(&id).is_some();
            state.looks.revert(&mut state.history, &id);
            if saved {
                fx.push(Effect::Look(LookJob::Revert(id.clone())));
            }
            state.info(format!("{id} as built"));
            let n = look(state).layers.len();
            state.shader.layer = (state.shader.layer).min(n.saturating_sub(1));
        }
        Ask::Delete => {
            let list: Vec<String> = listed(state).iter().map(|(_, l)| l.id.clone()).collect();
            let next = (list.iter().position(|n| *n == id))
                .and_then(|k| {
                    list.get(k + 1)
                        .or(k.checked_sub(1).and_then(|k| list.get(k)))
                })
                .cloned();
            fx.push(Effect::Look(LookJob::Delete(id.clone())));
            if let Some(next) = next {
                select(state, &next);
                state.shader.layer = 0;
            }
            state.info(format!("{id} deleted"));
        }
        _ => {}
    }
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: ShaderAction, fx: &mut Vec<Effect>) {
    match what {
        ShaderAction::Pick(k) => pick(state, k),
        ShaderAction::Layer(i) => state.shader.layer = i,
        ShaderAction::Add(name) => edit(state, |look, at| {
            let to = if look.layers.is_empty() { 0 } else { *at + 1 };
            look.layers
                .insert(to.min(look.layers.len()), Layer::of(name));
            *at = to;
        }),
        ShaderAction::Remove(i) => edit(state, |look, at| {
            if i < look.layers.len() {
                look.layers.remove(i);
                *at = (*at).min(look.layers.len().saturating_sub(1));
            }
        }),
        ShaderAction::Move(i, by) => edit(state, |look, at| {
            let n = look.layers.len() as i32;
            let to = (i as i32 + by).clamp(0, (n - 1).max(0)) as usize;
            if i < look.layers.len() && to != i {
                let l = look.layers.remove(i);
                look.layers.insert(to, l);
                *at = to;
            }
        }),
        ShaderAction::Set { at, share } => {
            state.shader.dragging = Some(at);
            let share = share.clamp(0.0, 1.0);
            edit_layer(state, |l, pass| {
                let Some(k) = pass.slot(at.slot) else {
                    return;
                };
                match at.part {
                    Part::Value => l.set(pass, at.slot, k.lo + (k.hi - k.lo) * share),
                    Part::Amount => {
                        if let Some(d) = own_drives(l, pass).iter_mut().find(|d| d.knob == k.name) {
                            d.amount = share * 2.0 - 1.0;
                        }
                    }
                }
            });
        }
        ShaderAction::SlideEnd => state.shader.dragging = None,
        ShaderAction::Driver { slot, by } => edit_layer(state, |l, pass| {
            let Some(name) = pass.slot(slot).map(|k| k.name) else {
                return;
            };
            let now = drive(l, pass, slot).map(|(d, _)| d);
            let at = now.map_or(0, |d| 1 + d as i32);
            let n = Driver::COUNT as i32 + 1;
            let to = (at + by).rem_euclid(n);
            let drives = own_drives(l, pass);
            let amount = (drives.iter().find(|d| d.knob == name)).map_or(0.5, |d| d.amount);
            drives.retain(|d| d.knob != name);
            if to > 0 {
                drives.push(jodel_looks::Drive {
                    knob: name.into(),
                    by: Driver::ALL[(to - 1) as usize],
                    amount,
                });
            }
        }),
        ShaderAction::Search(text) => state.shader.search = Some(Search::Typing(text)),
        ShaderAction::Keep => keep(state, fx),
        ShaderAction::Discard => discard(state),
        ShaderAction::Removal => ask_removal(state),
        ShaderAction::Confirm => confirm(state, fx),
        ShaderAction::Cancel => state.shader.prompt = None,
        ShaderAction::Readout(r) => state.shader.readout = r,
    }
}

/// A character typed into the search, while it is typed; whether it was.
pub fn typed(state: &mut State, c: char) -> bool {
    if !shows(state) {
        return false;
    }
    match &mut state.shader.search {
        Some(Search::Typing(text)) => {
            text.push(c);
            true
        }
        _ => false,
    }
}

/// Whether the search is being typed (its keys are the search's).
pub fn searching(state: &State) -> bool {
    shows(state) && matches!(state.shader.search, Some(Search::Typing(_)))
}

/// Whether As built or Delete is asked to be confirmed (the keys are the
/// prompt's).
pub fn confirming(state: &State) -> bool {
    shows(state) && state.shader.prompt.is_some()
}

/// What a key does on the tab; whether it was the tab's.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if confirming(state) {
        match op {
            Op::Accept => confirm(state, fx),
            Op::Back => state.shader.prompt = None,
            _ => return false,
        }
        return true;
    }
    if searching(state) {
        match op {
            Op::Erase => {
                if let Some(Search::Typing(text)) = &mut state.shader.search {
                    text.pop();
                }
            }
            Op::Accept => {
                if let Some(Search::Typing(text)) = state.shader.search.take() {
                    state.shader.search = Some(Search::Held(text));
                }
                pick(state, 0);
            }
            Op::Back => state.shader.search = None,
            _ => return false,
        }
        return true;
    }
    match op {
        Op::Up => step(state, -1),
        Op::Down => step(state, 1),
        Op::PageUp => family_step(state, -1),
        Op::PageDown => family_step(state, 1),
        Op::Top => step(state, isize::MIN),
        Op::Bottom => step(state, isize::MAX),
        Op::Filter => state.shader.search = Some(Search::Typing(String::new())),
        Op::Back if state.shader.search.is_some() => state.shader.search = None,
        Op::ShaderLayer(by) => {
            let n = look(state).layers.len().max(1) as i32;
            state.shader.layer = (state.shader.layer as i32 + i32::from(by)).rem_euclid(n) as usize;
        }
        Op::ShaderMove(by) => act(
            state,
            ShaderAction::Move(state.shader.layer, i32::from(by)),
            fx,
        ),
        Op::ShaderRemove => act(state, ShaderAction::Remove(state.shader.layer), fx),
        Op::ShaderKeep => keep(state, fx),
        Op::ShaderDiscard => discard(state),
        Op::ShaderDelete => ask_removal(state),
        _ => return false,
    }
    true
}

/// After any action: a slider held is let go of, and the prompt closes,
/// once the tab is left.
pub(crate) fn settle(state: &mut State) {
    if !shows(state) {
        state.shader.dragging = None;
        state.shader.prompt = None;
    }
}
