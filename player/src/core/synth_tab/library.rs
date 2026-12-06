//! The Synth tab's header over the instrument library ([`InstrumentLibrary`]: the
//! header's flow is [`crate::core::header`]'s), each change written by the
//! library's writer ([`crate::store::library::LibraryStore`], in the order
//! asked) and the tab's list read again once it is
//! ([`crate::instruments::Shelf`]). Each acts on the instrument as a
//! whole, its layers and their patches together.
//!
//! - **Save** keeps the instrument's edits: an edit of a built-in instrument
//!   becomes the user's file over it, the user's own instrument is written
//!   again. Where the save would reach the copies of its sounds elsewhere,
//!   or a copied sound's original, it asks first ([`super::sync`]).
//! - **Save as** keeps the instrument as it is now under a new name, the
//!   user's own, every layer a copy linked to its original; the original's
//!   edits are dropped (they go with the copy), and the copy is selected
//!   once the writer says it is written.
//! - **New** makes an instrument of the engine shown at its defaults, a
//!   sound of its own.
//! - **As built** (a built-in instrument that is edited, or the user's file
//!   over it) drops its edits and takes the user's file away: the
//!   instrument as built again.
//! - **Discard edits** drops what is not saved; it writes nothing.
//! - **Rename** and **Delete**, the user's own instruments alone (Delete
//!   not while a jingle or a theme plays it: they are renamed with it).
//!
//! Every edit dropped (Discard edits, As built, the edits a copy took) is
//! a step of the tab's history: undone, the edits come back.

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{has_edits, layer, select, sync, Op};
use crate::core::book::Loss;
use crate::core::header::{self, Ask, Desk, Header, Prompt, SaveAnswer, SaveAsk, Search};
use crate::core::{Effect, State};
use crate::instruments::{Instrument, Layer, Shelf};
use crate::library::Origin;
use crate::store::library::{ItemJob, LibraryJob};

/// The Synth tab's library: the instruments.
pub(crate) struct InstrumentLibrary;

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
                if !has_edits(state, e) {
                    return Err(format!("{} has no edits", e.name));
                }
                Ok(String::new())
            }
            (Ask::SaveAs, Some(e)) => Ok(format!("{} copy", e.name)),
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
                // The jingles and the swaps are renamed with it, so it is
                // only not deleted while they play it.
                let users = state.catalog.instrument_users(&e.name);
                if ask == Ask::Delete && !users.is_empty() {
                    return Err(format!("{} is {}", e.name, users.said()));
                }
                if ask == Ask::Rename && has_edits(state, e) {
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
            Ask::New | Ask::SaveAs => shelf.check_new(&prompt.text),
            Ask::Rename if prompt.text == prompt.item => {
                return Some("it has that name already".to_owned())
            }
            Ask::Rename => shelf.check_rename(&prompt.item, &prompt.text),
            _ => Ok(()),
        };
        done.err().map(|e| e.to_string())
    }

    /// A new plain instrument `name`, the shown layer's engine (none: the
    /// first engine) at its defaults.
    fn make(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
        let engine = layer(state).map_or(AnyParams::ENGINES[0], |l| l.patch.engine.engine());
        let Some(params) = AnyParams::of_engine(engine) else {
            return;
        };
        let Some(item) = Instrument::new(name, vec![Layer::new(name, Patch::new(params))]) else {
            return;
        };
        let job = ItemJob::SaveAs {
            name: name.to_owned(),
            item,
        };
        header::send::<InstrumentLibrary>(job, fx);
        header::wait::<InstrumentLibrary>(state, name);
        state.info(format!("{name}: a new instrument on {engine}"));
    }

    /// The instrument `from` as it is now saved as the user's own `name`
    /// (a plain one's layer labelled `name`), every layer a copy linked to
    /// its original ([`Instrument::copied`]); its edits dropped (they go
    /// with the copy).
    fn save_as(state: &mut State, from: &str, name: &str, fx: &mut Vec<Effect>) {
        let Some(item) = state.instruments.get(from).map(Instrument::copied) else {
            return;
        };
        let job = ItemJob::SaveAs {
            name: name.to_owned(),
            item: item.named(name),
        };
        header::send::<InstrumentLibrary>(job, fx);
        state.instruments.discard(&mut state.history, from);
        header::wait::<InstrumentLibrary>(state, name);
        state.info(format!("{from} saved as {name}"));
    }

    /// What As built takes from the instrument `name`.
    fn loss(state: &State, name: &str) -> Loss {
        let origin = state.catalog.shelf.entry(name).map(|e| e.origin);
        state.instruments.loss(name, origin)
    }

    /// The built-in instrument `name` as built: its edits dropped, and the
    /// user's file of it taken away.
    fn as_built(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
        let saved = Self::loss(state, name).saved;
        state.instruments.revert(&mut state.history, name);
        if saved {
            let job = ItemJob::Revert {
                name: name.to_owned(),
            };
            header::send::<InstrumentLibrary>(job, fx);
        }
        state.info(format!("{name} as built"));
    }

    /// The instrument `name`'s edits saved (`keep`: nothing to ask first,
    /// [`sync::save`]) or dropped (nothing written).
    fn edits(state: &mut State, name: &str, keep: bool, fx: &mut Vec<Effect>) {
        if keep {
            sync::save(state, name, SaveAnswer::Unasked, fx);
        } else {
            state.instruments.discard(&mut state.history, name);
            state.info(format!("{name}: edits discarded"));
        }
    }

    fn shown(state: &mut State, _name: &str) {
        state.synth.layer = 0;
    }

    /// Saving the instrument `name` would update other instruments: their
    /// copies of its sounds, or a copied sound's original ([`sync::ask`]).
    fn save_ask(state: &State, name: &str) -> Option<SaveAsk> {
        sync::ask(state, name)
    }

    fn save_answered(state: &mut State, name: &str, answer: SaveAnswer, fx: &mut Vec<Effect>) {
        sync::save(state, name, answer, fx);
    }
}
