//! The Synth tab's layers: the instrument selected's layers added, taken
//! out and swapped, each an edit of the instrument (one step of the tab's
//! history), saved, set back and dropped with its other edits
//! ([`super::library`]). Every instrument has them, built in or the
//! user's own: a plain one is an instrument of one layer. Its layers all
//! sound together, so they are kept in their order by label, easy to find;
//! an instrument has [`MOST_LAYERS`] at most.
//!
//! - **Add a layer**, chosen from a list ([`Picking`]), the new one shown:
//!   **New layer** (a patch made new on the engine shown, at its defaults,
//!   labelled after its engine), or another instrument of the library,
//!   whose layers are copied in as they are now (a plain one's labelled
//!   after it; a label taken numbered, `Chime 2`). A copy is a sound of
//!   its own, linked to its original ([`crate::instruments::links`]): an
//!   edit of either reaches the other only once it is saved and the save's
//!   question is answered so ([`super::sync`]). Refused, and said, where
//!   the instrument would have more than [`MOST_LAYERS`].
//! - **Swap the layer** shown for another choice of the same list.
//! - **Take out the layer** shown; the last one stays.
//!
//! The list is in the order names are read, a new layer first; its search
//! and keys are the lists' own ([`SearchList`]).

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{instrument, layer, selected, shown, LOW};
use crate::core::keymap::Op;
use crate::core::pick::{Picked, SearchList};
use crate::core::{Bench, Effect, State, Struck};
use crate::instruments::{Instrument, Layer, MOST_LAYERS};
use crate::library::Origin;

/// What the list chooses for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickFor {
    /// A layer added.
    Add,
    /// The layer shown swapped.
    Replace,
}

/// A choice of the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerChoice {
    /// A new patch on the engine shown, at its defaults.
    New,
    /// Another instrument of the library, by its name: its layers copied.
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
    /// How many layers it adds.
    pub layers: usize,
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
}

impl LayerAsk {
    /// Every one, in the strip's order.
    pub const ALL: [LayerAsk; 3] = [LayerAsk::Add, LayerAsk::Replace, LayerAsk::Remove];

    /// The key's operation that asks it.
    pub fn op(self) -> Op {
        match self {
            LayerAsk::Add => Op::SynthAddLayer,
            LayerAsk::Replace => Op::SynthReplaceLayer,
            LayerAsk::Remove => Op::SynthRemoveLayer,
        }
    }
}

/// The instrument selected's name and its layers as the book has them.
fn selected_layers(state: &State) -> Option<(String, Vec<Layer>)> {
    let name = selected(state)?.name.clone();
    let layers = instrument(state)?.layers().to_vec();
    Some((name, layers))
}

/// Whether `ask` does anything to the instrument selected now; else why
/// not. The strip's fading and every refusal come from here.
pub fn check(state: &State, ask: LayerAsk) -> Result<(), String> {
    let Some((name, layers)) = selected_layers(state) else {
        return Err("No instrument is selected".to_owned());
    };
    match ask {
        LayerAsk::Add if layers.len() >= MOST_LAYERS => Err(format!(
            "{name} has {MOST_LAYERS} layers, the most an instrument has: \
             take one out or swap one first"
        )),
        LayerAsk::Remove if layers.len() < 2 => Err(format!(
            "{name}'s last layer stays: an instrument has one at least"
        )),
        LayerAsk::Add | LayerAsk::Replace | LayerAsk::Remove => Ok(()),
    }
}

/// What each layer action does now, in [`LayerAsk::ALL`]'s order.
pub fn can(state: &State) -> [bool; LayerAsk::ALL.len()] {
    LayerAsk::ALL.map(|a| check(state, a).is_ok())
}

/// The engine a new layer is made on: the layer shown's (none: the first).
fn engine(state: &State) -> &'static str {
    layer(state).map_or(AnyParams::ENGINES[0], |l| l.patch.engine.engine())
}

/// Every entry of the list for the instrument selected's layers: a new
/// layer first, then every other instrument of the library, in the order
/// names are read.
pub fn options(state: &State) -> Vec<LayerOption> {
    let Some(e) = selected(state) else {
        return Vec::new();
    };
    let mut found: Vec<LayerOption> = (state.catalog.shelf.entries().iter())
        .filter(|c| c.name != e.name)
        .filter_map(|c| {
            let layers = state.instruments.get(&c.name)?.layers().len();
            Some(LayerOption {
                choice: LayerChoice::Instrument(c.name.clone()),
                said: c.name.clone(),
                origin: Some(c.origin),
                layers,
            })
        })
        .collect();
    found.sort_by(|a, b| crate::browser::natural_cmp(&a.said, &b.said));
    let new = LayerOption {
        choice: LayerChoice::New,
        said: format!("New layer on {}", engine(state)),
        origin: None,
        layers: 1,
    };
    std::iter::once(new).chain(found).collect()
}

/// The open list's entries the search finds, in order.
pub fn shown_options(state: &State) -> Vec<LayerOption> {
    let Some(p) = &state.synth.picking else {
        return Vec::new();
    };
    let mut all = options(state);
    all.retain(|o| p.list.finds(&o.said));
    all
}

/// The list opened for `mode` (or closed, if it is the one open);
/// refused where it does nothing, and said why.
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
    state.synth.header.prompt = None;
    state.synth.picking = Some(Picking {
        mode,
        of,
        list: SearchList::on(0),
    });
}

/// The layers `choice` adds to the instrument `of`, as the book has them
/// now: a new sound on the engine shown, labelled after it, or a copy of
/// another instrument's layers (a plain one's labelled as it is named),
/// each a sound of its own linked to its original ([`Layer::copy`]); none
/// if it is no longer there, or is `of` itself.
fn copies(state: &State, of: &str, choice: &LayerChoice) -> Option<Vec<Layer>> {
    match choice {
        LayerChoice::New => {
            let engine = engine(state);
            let patch = Patch::new(AnyParams::of_engine(engine)?);
            Some(vec![Layer::new(engine, patch)])
        }
        LayerChoice::Instrument(n) if n == of => None,
        LayerChoice::Instrument(n) => {
            let from = state.instruments.get(n)?;
            Some(from.layers().iter().map(Layer::copy).collect())
        }
    }
}

/// `choice` chosen from the list open: its layers added, or put in the
/// place of the one shown; the first of them shown, the list closed. One
/// that is no longer there (the library changed), or would make the
/// instrument more than [`MOST_LAYERS`], is refused, and said.
pub(super) fn choose(state: &mut State, choice: LayerChoice) {
    let Some(p) = state.synth.picking.take() else {
        return;
    };
    let Some((name, mut layers)) = selected_layers(state).filter(|(n, _)| *n == p.of) else {
        return;
    };
    let Some(more) = copies(state, &name, &choice) else {
        state.info(format!("That is no longer a layer {name} can have"));
        return;
    };
    let was = match p.mode {
        PickFor::Add => None,
        PickFor::Replace => Some(layers.remove(shown(state))),
    };
    match Instrument::joined(&name, layers, more) {
        Ok((instrument, given)) => {
            state.synth.layer = (instrument.layers().iter())
                .position(|l| given.first() == Some(&l.label))
                .unwrap_or(0);
            state.instruments.set(&mut state.history, &name, instrument);
            let given = given.join(", ");
            state.info(match was {
                None => format!("{name}: {given} added"),
                Some(was) => format!("{name}: {} swapped for {given}", was.label),
            });
        }
        Err(why) => state.info(why),
    }
}

/// The layer shown taken out, the one after it shown (the last: the one
/// before).
fn remove(state: &mut State) {
    if let Err(why) = check(state, LayerAsk::Remove) {
        state.info(why);
        return;
    }
    let Some((name, mut layers)) = selected_layers(state) else {
        return;
    };
    let k = shown(state);
    let gone = layers.remove(k);
    let n = layers.len();
    if let Some(instrument) = Instrument::new(&name, layers) {
        state.instruments.set(&mut state.history, &name, instrument);
        state.synth.layer = k.min(n - 1);
        state.info(format!("{name}: {} taken out", gone.label));
    }
}

/// What a layer action does: the list opened, or the layer shown taken
/// out.
pub(super) fn ask(state: &mut State, ask: LayerAsk) {
    match ask {
        LayerAsk::Add => open(state, PickFor::Add),
        LayerAsk::Replace => open(state, PickFor::Replace),
        LayerAsk::Remove => remove(state),
    }
}

/// The layer shown heard alone, once (middle C), as edited.
pub(super) fn solo(state: &State, fx: &mut Vec<Effect>) {
    if let Some(l) = layer(state) {
        let what = Struck::Patches(vec![l.patch]);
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

/// The list closed once another instrument is selected.
pub(super) fn settle(state: &mut State) {
    let of = state.synth.picking.as_ref().map(|p| p.of.as_str());
    if of.is_some() && of != selected(state).map(|e| e.name.as_str()) {
        state.synth.picking = None;
    }
}

#[cfg(test)]
mod tests;
