//! The Synth tab's header over the instrument library ([`InstrumentLibrary`]: the
//! header's flow is [`crate::core::header`]'s), each change written by the
//! library's writer ([`crate::store::library::LibraryStore`], in the order
//! asked) and the tab's list read again once it is
//! ([`crate::instruments::Shelf`]).
//!
//! - **Save** keeps the instrument's edits: an edit of a built-in instrument becomes
//!   the user's file over it, the user's own instrument is written again (a
//!   layered instrument's edited layers, each).
//! - **Save as** keeps the instrument as it is now under a new name, the user's
//!   own. A layered instrument's edited layers are copied, each an instrument of its
//!   own named after the new one and what is left of the layer's name past
//!   the instrument's (`Brass`'s `BrassPd` saved as `Horns`: `Horns Pd`); its
//!   other layers are the originals, as they are. Once the writer says the
//!   copy is written, the original's edits are dropped (they went with
//!   the copy) and the copy is selected.
//! - **New** makes an instrument of the engine shown at its defaults.
//! - **As built** (a built-in instrument that is not as built: edited, or
//!   the user's file over it, or a layer of it so) drops its edits and
//!   takes the user's file away: the instrument as built again.
//! - **Discard edits** drops what is not saved; it writes nothing.
//!
//! Every edit dropped (Discard edits, As built, the edits a copy took) is
//! a step of the tab's history: undone, the edits come back.
//! - **Rename** and **Delete**, the user's own instruments alone, and not one a
//!   layered instrument strikes.

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{layer, select, Op};
use crate::core::book::Loss;
use crate::core::header::{self, Ask, Desk, Header, Prompt, Search};
use crate::core::{Effect, State};
use crate::instruments::{Entry, Instrument, Kind, Shelf};
use crate::library::Origin;
use crate::store::library::{ItemJob, LibraryJob};

/// The Synth tab's library: the instruments.
pub(crate) struct InstrumentLibrary;

/// What the instrument `entry` strikes, each with its patch as the book has it
/// (none: no patch).
fn struck(state: &State, entry: &Entry) -> Vec<(String, Option<Patch>)> {
    state.patches.struck(&state.catalog.shelf, &entry.name)
}

/// The names of `entry`'s patches with edits not saved yet.
fn unsaved(state: &State, entry: &Entry) -> Vec<String> {
    (struck(state, entry).into_iter())
        .map(|(n, _)| n)
        .filter(|n| state.patches.status(n).is_edited())
        .collect()
}

/// What setting the instrument `name` alone back as built takes away (a
/// layered one's own file, not its layers').
fn loss_of(state: &State, name: &str) -> Loss {
    let origin = state.catalog.shelf.entry(name).map(|e| e.origin);
    state.patches.loss(name, origin)
}

/// The names `entry`'s As built sets back: it, or a layer of it, where it
/// is a built-in instrument that is not as built.
fn set_back(state: &State, entry: &Entry) -> Vec<String> {
    let mut names = vec![entry.name.clone()];
    if entry.kind == Kind::Layered {
        names.extend(struck(state, entry).into_iter().map(|(n, _)| n));
    }
    names.retain(|n| loss_of(state, n).any());
    names
}

/// What is left of the layer `layer`'s name past the instrument `source`'s,
/// where it ends at a word's edge (what is left starts with a space, a
/// capital or a digit: `BrassPd` of `Brass` is `Pd`, `Brass 2` is `2`, but
/// `Brassy` stays `Brassy`), else all of it: what its copy is named after,
/// so names do not nest as copies are copied.
pub(super) fn rest<'a>(source: &str, layer: &'a str) -> &'a str {
    let edge = |r: &&str| {
        (r.chars().next()).is_some_and(|c| c == ' ' || c.is_uppercase() || c.is_ascii_digit())
    };
    (layer.strip_prefix(source))
        .filter(edge)
        .map(str::trim_start)
        .filter(|r| !r.is_empty())
        .unwrap_or(layer)
}

/// What saving `entry` as `name` writes: each layer it strikes with the
/// name it is saved under (a copy's, where its patch is edited, else its
/// own: a layered instrument's unedited layers stay the originals). A patch's
/// one layer is saved under `name` itself.
fn copies(state: &State, entry: &Entry, name: &str) -> Vec<(String, String)> {
    (struck(state, entry).into_iter())
        .map(|(layer, _)| {
            let copy = match entry.kind {
                Kind::Patch => name.to_owned(),
                Kind::Layered if state.patches.status(&layer).is_edited() => {
                    format!("{name} {}", rest(&entry.name, &layer))
                }
                Kind::Layered => layer.clone(),
            };
            (layer, copy)
        })
        .collect()
}

impl Desk for InstrumentLibrary {
    type Item = Instrument;

    fn header(state: &State) -> &Header {
        &state.synth.header
    }

    fn header_mut(state: &mut State) -> &mut Header {
        &mut state.synth.header
    }

    fn shelf(state: &State) -> &Shelf {
        &state.catalog.shelf
    }

    fn named(state: &State) -> Option<&str> {
        state.synth.instrument.as_deref()
    }

    fn select(state: &mut State, name: &str) {
        select(state, name);
    }

    fn search(state: &State) -> Option<&Search> {
        state.synth.search.as_ref()
    }

    fn search_mut(state: &mut State) -> &mut Option<Search> {
        &mut state.synth.search
    }

    fn op(ask: Ask) -> Op {
        match ask {
            Ask::New => Op::SynthNew,
            Ask::Save => Op::SynthSave,
            Ask::SaveAs => Op::SynthSaveAs,
            Ask::Discard => Op::SynthDiscard,
            Ask::Rename => Op::SynthRename,
            Ask::AsBuilt | Ask::Delete => Op::SynthDelete,
        }
    }

    fn job(job: ItemJob<Instrument>) -> LibraryJob {
        LibraryJob::Instrument(job)
    }

    fn of_job(job: &LibraryJob) -> Option<&ItemJob<Instrument>> {
        match job {
            LibraryJob::Instrument(job) => Some(job),
            _ => None,
        }
    }

    fn check(state: &State, name: Option<&str>, ask: Ask) -> Result<String, String> {
        let entry = name.and_then(|n| state.catalog.shelf.entry(n));
        match (ask, entry) {
            (Ask::New, _) => Ok("New instrument".to_owned()),
            (_, None) => Err("No instrument is selected".to_owned()),
            (Ask::Save | Ask::Discard, Some(e)) => {
                if unsaved(state, e).is_empty() {
                    return Err(format!("{} has no edits", e.name));
                }
                Ok(String::new())
            }
            (Ask::SaveAs, Some(e)) => {
                if let Some((layer, _)) = struck(state, e).into_iter().find(|(_, p)| p.is_none()) {
                    return Err(format!(
                        "{}'s layer {layer} is no patch: it is not copied",
                        e.name
                    ));
                }
                Ok(format!("{} copy", e.name))
            }
            (Ask::AsBuilt, Some(e)) => {
                if !Self::loss(state, &e.name).any() {
                    return Err(format!("{} is as built", e.name));
                }
                Ok(String::new())
            }
            (Ask::Rename | Ask::Delete, Some(e)) => {
                if e.origin != Origin::Own {
                    return Err(format!(
                        "{} is built in: only your own instruments are renamed or deleted",
                        e.name
                    ));
                }
                // A layered instrument's file is not rewritten: neither while one
                // plays it. The jingles and the swaps are renamed with it, so
                // it is only not deleted while they play it.
                let users = state.catalog.instrument_users(&e.name);
                if !users.layered.is_empty() {
                    let layered = users.layered.join(", ");
                    return Err(format!("{} is a layer of {layered}", e.name));
                }
                if ask == Ask::Delete && !users.is_empty() {
                    return Err(format!("{} is {}", e.name, users.said()));
                }
                if ask == Ask::Rename && !unsaved(state, e).is_empty() {
                    return Err(format!("Save or discard {}'s edits first", e.name));
                }
                Ok(match ask {
                    Ask::Rename => e.name.clone(),
                    _ => String::new(),
                })
            }
        }
    }

    fn problem(state: &State, prompt: &Prompt) -> Option<String> {
        let shelf = &state.catalog.shelf;
        let done = match prompt.ask {
            Ask::New => shelf.check_new(&prompt.text),
            Ask::SaveAs => {
                let e = shelf.entry(&prompt.item)?;
                let names: Vec<String> = (copies(state, e, &prompt.text).into_iter())
                    .filter(|(layer, copy)| layer != copy || e.kind == Kind::Patch)
                    .map(|(_, copy)| copy)
                    .chain((e.kind == Kind::Layered).then(|| prompt.text.clone()))
                    .collect();
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                shelf.check_new_all(&names)
            }
            Ask::Rename if prompt.text == prompt.item => {
                return Some("it has that name already".to_owned())
            }
            Ask::Rename => shelf.check_rename(&prompt.item, &prompt.text),
            _ => Ok(()),
        };
        done.err().map(|e| e.to_string())
    }

    /// A new instrument `name`, the shown layer's engine (none: the first
    /// engine) at its defaults.
    fn make(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
        let engine = layer(state).map_or(AnyParams::ENGINES[0], |(_, p)| p.engine.engine());
        let Some(params) = AnyParams::of_engine(engine) else {
            return;
        };
        let item = Instrument::Patch(Patch::new(params));
        let job = ItemJob::SaveAs {
            name: name.to_owned(),
            item,
            copies: Vec::new(),
        };
        header::send::<InstrumentLibrary>(job, fx);
        header::wait::<InstrumentLibrary>(state, name, Vec::new());
        state.info(format!("{name}: a new instrument on {engine}"));
    }

    /// The instrument `from` as it is now saved as the user's own `name`, one
    /// job written whole or not at all (a layered one's edited layers
    /// copied with it, its file naming the copies and the other layers);
    /// its edits dropped once it is written.
    fn save_as(state: &mut State, from: &str, name: &str, fx: &mut Vec<Effect>) {
        let Some(entry) = state.catalog.shelf.entry(from).cloned() else {
            return;
        };
        let mut took = Vec::new();
        let mut layers = Vec::new();
        let mut copied = Vec::new();
        for (layer, copy) in copies(state, &entry, name) {
            if entry.kind == Kind::Patch || layer != copy {
                // Every layer is a patch: the check refuses Save as
                // otherwise.
                let Some(patch) = state.patches.patch(&layer) else {
                    continue;
                };
                if state.patches.status(&layer).is_edited() {
                    took.push(layer);
                }
                copied.push((copy.clone(), Instrument::Patch(patch)));
            }
            layers.push(copy);
        }
        let job = match entry.kind {
            Kind::Patch => {
                let Some((_, patch)) = copied.pop() else {
                    return;
                };
                ItemJob::SaveAs {
                    name: name.to_owned(),
                    item: patch,
                    copies: Vec::new(),
                }
            }
            Kind::Layered => ItemJob::SaveAs {
                name: name.to_owned(),
                item: Instrument::Layers(layers),
                copies: copied,
            },
        };
        header::send::<InstrumentLibrary>(job, fx);
        header::wait::<InstrumentLibrary>(state, name, took);
        state.info(format!("{from} saved as {name}"));
    }

    /// What As built takes from the instrument `name` and each layer of it.
    fn loss(state: &State, name: &str) -> Loss {
        let Some(entry) = state.catalog.shelf.entry(name) else {
            return Loss::default();
        };
        (set_back(state, entry).iter()).fold(Loss::default(), |all, n| all.with(loss_of(state, n)))
    }

    /// The built-in instrument `name` as built: the edits of it and of each
    /// built-in layer of it dropped, and the user's files of them taken
    /// away.
    fn as_built(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
        let Some(entry) = state.catalog.shelf.entry(name).cloned() else {
            return;
        };
        for back in set_back(state, &entry) {
            let saved = loss_of(state, &back).saved;
            state.patches.revert(&mut state.history, &back);
            if saved {
                header::send::<InstrumentLibrary>(ItemJob::Revert { name: back }, fx);
            }
        }
        state.info(format!("{name} as built"));
    }

    /// The instrument `name`'s edits saved (`keep`: each edited patch of it
    /// written) or dropped (nothing written).
    fn edits(state: &mut State, name: &str, keep: bool, fx: &mut Vec<Effect>) {
        let Some(entry) = state.catalog.shelf.entry(name).cloned() else {
            return;
        };
        for layer in unsaved(state, &entry) {
            if !keep {
                state.patches.discard(&mut state.history, &layer);
            } else if let Ok(patch) = state.patches.keep(&layer) {
                let item = Instrument::Patch(patch);
                header::send::<InstrumentLibrary>(ItemJob::Save { name: layer, item }, fx);
            }
        }
        let done = if keep { "saved" } else { "edits discarded" };
        state.info(format!("{name}: {done}"));
    }

    fn drop_edits(state: &mut State, names: &[String]) {
        for name in names {
            state.patches.discard(&mut state.history, name);
        }
    }

    fn shown(state: &mut State, _name: &str) {
        state.synth.layer = 0;
    }
}
