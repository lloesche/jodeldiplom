//! The Synth tab's layers ([`crate::core::book::LayerBook`]): the
//! instrument selected's layers added, taken out, moved and swapped, each
//! an edit of its layers (one step of the tab's history), saved, set back
//! and dropped with the instrument's other edits ([`super::library`]).
//!
//! - **Add a layer** puts one after the layer shown, chosen from a list
//!   ([`Picking`]): **New layer** (a patch made new on the engine shown, at
//!   its defaults, named after the instrument and a number, `Brass 1`: a
//!   draft until it is saved, an instrument of the user's own then), or an
//!   instrument of the library that is one patch (never a layered one: a
//!   layer is a patch, so no instrument is ever a layer of itself), not one
//!   of its layers already, not the instrument itself.
//! - **Add a layer to a patch** makes it layered (the user's own alone, and
//!   not one that is a layer of another): its patch kept as a draft named
//!   as a new layer is (`Glow 1`, its edits going with it), the new layer
//!   after it. Saved, the user's `Glow.layers` names both, `Glow 1.txt`
//!   holds the patch, and `Glow.txt` goes: one change, whole or not at all.
//!   A built-in patch is never made layered (save it as your own first):
//!   a layered file never stands over a built-in patch.
//! - **Swap the layer** shown for another, chosen from the same list.
//! - **Take out the layer** shown: its instrument stays in the library; the
//!   last layer stays (a layered instrument strikes one at least; undo
//!   takes a patch made layered back to one patch).
//! - **Move the layer** shown before or after its neighbour.
//!
//! A new layer's draft belongs to the layers that name it: its making is a
//! step of the history, and a draft no layers name any more (a layer taken
//! out, swapped, the edits discarded, set back or copied away) is taken
//! out in the same step ([`drop_drafts`]), so none outlives its layers nor
//! holds its name; an undo puts it back with them.
//!
//! The list is in the order names are read, a new layer first; its search
//! and keys are the lists' own ([`SearchList`]).

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{layer, selected, LOW};
use crate::core::keymap::Op;
use crate::core::pick::{Picked, SearchList};
use crate::core::{Bench, Effect, State, Struck};
use crate::instruments::Kind;
use crate::library::Origin;

/// What the list chooses for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickFor {
    /// A layer added after the one shown.
    Add,
    /// The layer shown swapped.
    Replace,
}

/// A choice of the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerChoice {
    /// A new patch on the engine shown, at its defaults.
    New,
    /// An instrument of the library, by its name.
    Instrument(String),
}

/// The list open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picking {
    /// What it chooses for.
    pub mode: PickFor,
    /// The instrument whose layers it chooses (another selected closes it).
    pub of: String,
    /// Its search and the entry the keys are on.
    pub list: SearchList,
}

/// An entry of the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerOption {
    /// What it chooses.
    pub choice: LayerChoice,
    /// What it is said as: its instrument's name, or the new layer's words.
    pub said: String,
    /// Where its instrument comes from (none: a new layer).
    pub origin: Option<Origin>,
    /// The layer shown's own (what a swap swaps).
    pub current: bool,
}

/// A layer action, as the strip's buttons and the keys ask it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAsk {
    /// A layer added (the list opened).
    Add,
    /// The layer shown swapped (the list opened).
    Replace,
    /// The layer shown taken out.
    Remove,
    /// The layer shown moved before its neighbour.
    Before,
    /// The layer shown moved after it.
    After,
}

impl LayerAsk {
    /// Every one, in the strip's order.
    pub const ALL: [LayerAsk; 5] = [
        LayerAsk::Add,
        LayerAsk::Replace,
        LayerAsk::Remove,
        LayerAsk::Before,
        LayerAsk::After,
    ];

    /// The key's operation that asks it.
    pub fn op(self) -> Op {
        match self {
            LayerAsk::Add => Op::SynthAddLayer,
            LayerAsk::Replace => Op::SynthReplaceLayer,
            LayerAsk::Remove => Op::SynthRemoveLayer,
            LayerAsk::Before => Op::SynthMoveLayer(-1),
            LayerAsk::After => Op::SynthMoveLayer(1),
        }
    }
}

/// The instrument selected's layers as the book has them, if it is layered.
fn layered(state: &State) -> Option<(String, Vec<String>)> {
    let name = selected(state)?.name.clone();
    let list = state.layers.layered(&name)?.to_vec();
    Some((name, list))
}

/// The place of the layer shown among `n`.
fn shown(state: &State, n: usize) -> usize {
    state.synth.layer.min(n.saturating_sub(1))
}

/// The instruments the instrument `name` is a layer of: as the library has
/// them, and as the layers are edited.
pub(super) fn layered_users(state: &State, name: &str) -> Vec<String> {
    let mut users = state.catalog.instrument_users(name).layered;
    for n in state.layers.users(name) {
        if !users.contains(&n) {
            users.push(n);
        }
    }
    users
}

/// Whether `ask` does anything to the instrument selected now; else why
/// not. The strip's fading and every refusal come from here.
pub fn check(state: &State, ask: LayerAsk) -> Result<(), String> {
    let Some(e) = selected(state) else {
        return Err("No instrument is selected".to_owned());
    };
    let name = &e.name;
    let Some(list) = state.layers.layered(name) else {
        return match ask {
            LayerAsk::Add => may_layer(state, name, e.origin),
            _ => Err(format!(
                "{name} is one patch: add a layer to it first to layer it"
            )),
        };
    };
    let k = shown(state, list.len());
    match ask {
        LayerAsk::Add | LayerAsk::Replace => Ok(()),
        LayerAsk::Remove if list.len() < 2 => Err(format!(
            "{name}'s last layer stays: a layered instrument strikes one at least"
        )),
        LayerAsk::Before if k == 0 => Err(format!("{} is {name}'s first layer", list[k])),
        LayerAsk::After if k + 1 >= list.len() => {
            Err(format!("{} is {name}'s last layer", list[k]))
        }
        LayerAsk::Remove | LayerAsk::Before | LayerAsk::After => Ok(()),
    }
}

/// Whether the patch `name` (from `origin`) may be made layered; else why
/// not.
fn may_layer(state: &State, name: &str, origin: Origin) -> Result<(), String> {
    if state.patches.patch(name).is_none() {
        return Err(format!("{name} plays no patch"));
    }
    if origin != Origin::Own {
        return Err(format!(
            "{name} is built in as one patch: save it as your own (Save as) to layer it"
        ));
    }
    let users = layered_users(state, name);
    if !users.is_empty() {
        return Err(format!(
            "{name} is a layer of {}: a layer is one patch",
            users.join(", ")
        ));
    }
    Ok(())
}

/// What each layer action does now, in [`LayerAsk::ALL`]'s order.
pub fn can(state: &State) -> [bool; LayerAsk::ALL.len()] {
    LayerAsk::ALL.map(|a| check(state, a).is_ok())
}

/// The engine a new layer is made on: the layer shown's (none: the first).
fn engine(state: &State) -> &'static str {
    layer(state).map_or(AnyParams::ENGINES[0], |(_, p)| p.engine.engine())
}

/// A name for a layer of `instrument` made new: `<instrument> <n>`, the
/// first no instrument of the library has (case aside), no draft has, and
/// none of `named` (taken already); none if none of the first 99 is.
fn fresh_name(state: &State, instrument: &str, named: &[String]) -> Option<String> {
    (1..100).map(|n| format!("{instrument} {n}")).find(|c| {
        let lower = c.to_lowercase();
        state.catalog.shelf.check_new(c).is_ok()
            && state.patches.get(c).is_none()
            && !named.iter().any(|m| m.to_lowercase() == lower)
    })
}

/// Every entry of the list for the instrument selected's layers in `mode`:
/// a new layer first, then each instrument of the library that may be one
/// of its layers, in the order names are read.
pub fn options(state: &State, mode: PickFor) -> Vec<LayerOption> {
    let Some(e) = selected(state) else {
        return Vec::new();
    };
    let name = &e.name;
    let list = state.layers.layered(name).unwrap_or_default();
    let current = (mode == PickFor::Replace)
        .then(|| list.get(shown(state, list.len())))
        .flatten();
    let mut found: Vec<LayerOption> = (state.catalog.shelf.entries().iter())
        .filter(|c| c.kind == Kind::Patch && &c.name != name)
        .filter(|c| state.layers.layered(&c.name).is_none())
        .filter(|c| state.patches.patch(&c.name).is_some())
        .filter(|c| Some(&c.name) == current || !list.contains(&c.name))
        .map(|c| LayerOption {
            choice: LayerChoice::Instrument(c.name.clone()),
            said: c.name.clone(),
            origin: Some(c.origin),
            current: Some(&c.name) == current,
        })
        .collect();
    found.sort_by(|a, b| crate::browser::natural_cmp(&a.said, &b.said));
    let new = LayerOption {
        choice: LayerChoice::New,
        said: format!("New layer on {}", engine(state)),
        origin: None,
        current: false,
    };
    std::iter::once(new).chain(found).collect()
}

/// The open list's entries the search finds, in order.
pub fn shown_options(state: &State) -> Vec<LayerOption> {
    let Some(p) = &state.synth.picking else {
        return Vec::new();
    };
    let mut all = options(state, p.mode);
    all.retain(|o| p.list.finds(&o.said));
    all
}

/// The list opened for `mode` (or closed, if it is the one open), the keys
/// on the layer shown's own for a swap; refused where it does nothing, and
/// said why.
pub(super) fn open(state: &mut State, mode: PickFor) {
    if (state.synth.picking.as_ref()).is_some_and(|p| p.mode == mode) {
        state.synth.picking = None;
        return;
    }
    let ask = match mode {
        PickFor::Add => LayerAsk::Add,
        PickFor::Replace => LayerAsk::Replace,
    };
    if let Err(why) = check(state, ask) {
        state.info(why);
        return;
    }
    let Some(of) = selected(state).map(|e| e.name.clone()) else {
        return;
    };
    let cursor = (options(state, mode).iter())
        .position(|o| o.current)
        .unwrap_or(0);
    state.synth.header.prompt = None;
    state.synth.picking = Some(Picking {
        mode,
        of,
        list: SearchList::on(cursor),
    });
}

/// The layer `choice` names, made if it is new (a draft on `engine`'s
/// defaults, named clear of `named`, which it is added to); none if no
/// name is free, said.
fn layer_of(
    state: &mut State,
    instrument: &str,
    choice: LayerChoice,
    named: &mut Vec<String>,
) -> Option<String> {
    let name = match choice {
        LayerChoice::Instrument(n) => n,
        LayerChoice::New => {
            let engine = engine(state);
            let params = AnyParams::of_engine(engine)?;
            let Some(n) = fresh_name(state, instrument, named) else {
                state.info(format!("No name is free for a new layer of {instrument}"));
                return None;
            };
            // Made at once, an edit with nothing beneath it (a step of
            // the history): struck, shown and edited as any layer, kept
            // when it is saved.
            state
                .patches
                .draft(&mut state.history, &n, Patch::new(params));
            n
        }
    };
    named.push(name.clone());
    Some(name)
}

/// `choice` chosen from the list open: a layer added after the one shown,
/// or the one shown swapped for it; the list closes. One that is no longer
/// a choice (the library changed) is refused, and said.
pub(super) fn choose(state: &mut State, choice: LayerChoice) {
    let Some(p) = state.synth.picking.take() else {
        return;
    };
    if let LayerChoice::Instrument(n) = &choice {
        if !(options(state, p.mode).iter()).any(|o| o.choice == choice) {
            state.info(format!("{n} cannot be a layer of {}", p.of));
            return;
        }
    }
    match p.mode {
        PickFor::Add => add(state, choice),
        PickFor::Replace => replace(state, choice),
    }
}

/// A layer `choice` added after the one shown, which it is then; a patch
/// made layered, its patch kept as a draft named as a new layer is (its
/// edits taken along), the new layer after it. One step.
fn add(state: &mut State, choice: LayerChoice) {
    if let Err(why) = check(state, LayerAsk::Add) {
        state.info(why);
        return;
    }
    let Some(instrument) = selected(state).map(|e| e.name.clone()) else {
        return;
    };
    let mut named = Vec::new();
    match state.layers.layered(&instrument).map(<[String]>::to_vec) {
        Some(mut list) => {
            let Some(n) = layer_of(state, &instrument, choice, &mut named) else {
                return;
            };
            let at = shown(state, list.len()) + 1;
            list.insert(at, n.clone());
            state.layers.set(&mut state.history, &instrument, list);
            state.synth.layer = at;
            state.info(format!("{instrument}: {n} added as a layer"));
        }
        None => make_layered(state, &instrument, choice),
    }
}

/// The patch `instrument` made layered, one step: its patch (as edited)
/// kept as a draft named as a new layer is, its edit going with it (the
/// patch is as kept again), the layer `choice` after it, shown.
fn make_layered(state: &mut State, instrument: &str, choice: LayerChoice) {
    let Some(patch) = state.patches.patch(instrument) else {
        return;
    };
    let Some(kept) = fresh_name(state, instrument, &[]) else {
        state.info(format!("No name is free for {instrument}'s patch"));
        return;
    };
    let Some(n) = layer_of(state, instrument, choice, &mut vec![kept.clone()]) else {
        return;
    };
    let history = &mut state.history;
    state.patches.draft(history, &kept, patch);
    state.patches.discard(history, instrument);
    let list = vec![kept.clone(), n.clone()];
    state.layers.set(history, instrument, list);
    state.synth.layer = 1;
    state.info(format!(
        "{instrument} layered: its patch is {kept} (saved with it), {n} added"
    ));
}

/// Every new layer's draft no layers name any more taken out, each in the
/// step of the action under way (an undo puts it back with its layers).
pub(super) fn drop_drafts(state: &mut State) {
    let layers = &state.layers;
    (state.patches).drop_drafts(&mut state.history, |n| layers.names_it(n));
}

/// The layer shown swapped for `choice`.
fn replace(state: &mut State, choice: LayerChoice) {
    if let Err(why) = check(state, LayerAsk::Replace) {
        state.info(why);
        return;
    }
    let Some((instrument, mut list)) = layered(state) else {
        return;
    };
    let k = shown(state, list.len());
    let Some(n) = layer_of(state, &instrument, choice, &mut Vec::new()) else {
        return;
    };
    let was = std::mem::replace(&mut list[k], n.clone());
    state.layers.set(&mut state.history, &instrument, list);
    drop_drafts(state);
    state.info(format!("{instrument}: {was} swapped for {n}"));
}

/// The layer shown taken out (its instrument stays), the one after it
/// shown (the last: the one before).
fn remove(state: &mut State) {
    if let Err(why) = check(state, LayerAsk::Remove) {
        state.info(why);
        return;
    }
    let Some((instrument, mut list)) = layered(state) else {
        return;
    };
    let k = shown(state, list.len());
    let gone = list.remove(k);
    let n = list.len();
    state.layers.set(&mut state.history, &instrument, list);
    drop_drafts(state);
    state.synth.layer = k.min(n - 1);
    state.info(format!("{instrument}: {gone} taken out"));
}

/// The layer shown moved `by` places (back, when negative), still shown.
fn move_by(state: &mut State, by: i32) {
    let ask = if by < 0 {
        LayerAsk::Before
    } else {
        LayerAsk::After
    };
    if let Err(why) = check(state, ask) {
        state.info(why);
        return;
    }
    let Some((instrument, mut list)) = layered(state) else {
        return;
    };
    let k = shown(state, list.len());
    let to = (k as i64 + i64::from(by)).clamp(0, list.len() as i64 - 1) as usize;
    let l = list.remove(k);
    list.insert(to, l);
    state.layers.set(&mut state.history, &instrument, list);
    state.synth.layer = to;
}

/// What a layer action does: the list opened, or the layer shown taken
/// out or moved.
pub(super) fn ask(state: &mut State, ask: LayerAsk) {
    match ask {
        LayerAsk::Add => open(state, PickFor::Add),
        LayerAsk::Replace => open(state, PickFor::Replace),
        LayerAsk::Remove => remove(state),
        LayerAsk::Before => move_by(state, -1),
        LayerAsk::After => move_by(state, 1),
    }
}

/// The layer shown heard alone, once (middle C), as edited.
pub(super) fn solo(state: &State, fx: &mut Vec<Effect>) {
    if let Some((_, patch)) = layer(state) {
        let what = Struck::Patches(vec![patch]);
        fx.push(Effect::Bench(Bench::Tap { what, note: LOW }));
    }
}

/// The layer action a key's operation asks, if it is one.
pub(super) fn of_op(op: Op) -> Option<LayerAsk> {
    LayerAsk::ALL.into_iter().find(|a| a.op() == op)
}

/// A key while the list is open; whether it was the list's.
pub(super) fn key(state: &mut State, op: Op) -> bool {
    let Some(mut open) = state.synth.picking.clone() else {
        return false;
    };
    let mut found = shown_options(state);
    match open.list.key(op, found.len()) {
        Picked::Choose(at) => choose(state, found.swap_remove(at).choice),
        Picked::Close => state.synth.picking = None,
        Picked::Handled => state.synth.picking = Some(open),
        Picked::NotMine => return false,
    }
    true
}

/// `c` typed into the open list's search, the keys on the first it finds;
/// whether a list is open.
pub(super) fn typed(state: &mut State, c: char) -> bool {
    let Some(p) = state.synth.picking.as_mut() else {
        return false;
    };
    p.list.typed(c);
    true
}

/// A draft whose layers are gone from the library (the user's layered
/// instrument deleted with a new layer not saved) taken out, as its layers
/// went: not a step (no input made it), its changes forgotten with them.
fn drop_orphans(state: &mut State) {
    for name in state.patches.drafts() {
        if !state.layers.names_it(&name) {
            state.patches.take_draft(&name);
            (state.history).forgot(&crate::core::history::Item::Instrument(name));
        }
    }
}

/// The list closed once another instrument is selected; a draft whose
/// layers are gone taken out.
pub(super) fn settle(state: &mut State) {
    drop_orphans(state);
    let of = state.synth.picking.as_ref().map(|p| p.of.as_str());
    if of.is_some() && of != selected(state).map(|e| e.name.as_str()) {
        state.synth.picking = None;
    }
}

#[cfg(test)]
mod tests;
