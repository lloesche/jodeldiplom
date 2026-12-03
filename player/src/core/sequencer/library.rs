//! The Sequencer tab's header over the jingles' library ([`JingleLibrary`]: the
//! header's flow is [`crate::core::header`]'s, as the Synth tab's), each
//! change written by the library's writer
//! ([`crate::store::library::LibraryStore`]) and the list read again once
//! it is ([`crate::jingle::Shelf`]).
//!
//! - **Save** keeps the jingle's edits: an edit of a built-in jingle
//!   becomes the user's file over it, the user's own is written again.
//! - **Save as** keeps the jingle as it is now under a new name, the
//!   user's own, sounding as it did ([`Jingle::named`]: its seed kept);
//!   once the writer says the copy is written, the original's edits are
//!   dropped and the copy is selected.
//! - **New** makes a jingle of one track of notes, none in it.
//! - **As built** (a built-in jingle with the user's file over it) takes
//!   the user's file away.
//! - **Undo edits** drops what is not saved; it writes nothing.
//! - **Rename** and **Delete**, the user's own jingles alone: neither
//!   while another jingle plays it inside it (its file is not rewritten),
//!   nor deleted while a theme's events play it (a rename takes the
//!   themes' lines along).

use super::{select, State};
use crate::core::header::{self, Ask, Desk, Header, Prompt, Search};
use crate::core::keymap::Op;
use crate::core::Effect;
use crate::jingle::{Jingle, Shelf, Toml};
use crate::library::{Entry, Origin};
use crate::store::library::{ItemJob, LibraryJob};

/// The instrument a new jingle's track plays (the grid's "+ Track" too).
pub const FIRST_INSTRUMENT: &str = "Pluck";

/// The Sequencer tab's library: the jingles.
pub(crate) struct JingleLibrary;

/// Whether the jingle `name` is a built-in one with the user's file over
/// it (or one kept this session, not read again yet).
fn over_built_in(state: &State, name: &str) -> bool {
    let book = &state.jingles;
    let edited = (state.catalog.jingles.entry(name)).is_some_and(|e| e.origin == Origin::Edited);
    edited || (book.beneath(name).is_some() && book.kept(name).is_some())
}

/// Whether the jingle `name` has edits not saved yet.
fn unsaved(state: &State, name: &str) -> bool {
    state.jingles.status(name).is_edited()
}

/// Whether the user's own jingle `e` may be renamed or deleted (`ask`):
/// the text its prompt starts with, or why not. A jingle's file is not
/// rewritten for the jingles inside it: neither while one plays it. The
/// themes' events are renamed with it, so it is only not deleted while
/// they play it.
fn removal(state: &State, e: &Entry<Toml>, ask: Ask) -> Result<String, String> {
    let name = &e.name;
    if e.origin != Origin::Own {
        return Err(format!(
            "{name} is built in: only your own jingles are renamed or deleted"
        ));
    }
    let users = state.catalog.jingle_users(name);
    if !users.jingles.is_empty() {
        let inside = users.jingles.join(", ");
        return Err(format!("{name} is played inside {inside}"));
    }
    match ask {
        Ask::Delete if !users.is_empty() => Err(format!("{name} is {}", users.said())),
        Ask::Rename if unsaved(state, name) => Err(format!("Save or undo {name}'s edits first")),
        Ask::Rename => Ok(name.clone()),
        _ => Ok(String::new()),
    }
}

impl Desk for JingleLibrary {
    type Item = Jingle;

    fn header(state: &State) -> &Header {
        &state.sequencer.header
    }

    fn header_mut(state: &mut State) -> &mut Header {
        &mut state.sequencer.header
    }

    fn shelf(state: &State) -> &Shelf {
        &state.catalog.jingles
    }

    fn named(state: &State) -> Option<&str> {
        state.sequencer.jingle.as_deref()
    }

    fn select(state: &mut State, name: &str) {
        select(state, name);
    }

    fn search(state: &State) -> Option<&Search> {
        state.sequencer.search.as_ref()
    }

    fn search_mut(state: &mut State) -> &mut Option<Search> {
        &mut state.sequencer.search
    }

    fn op(ask: Ask) -> Op {
        match ask {
            Ask::AsBuilt => Op::SeqLibrary(Ask::Delete),
            ask => Op::SeqLibrary(ask),
        }
    }

    fn job(job: ItemJob<Jingle>) -> LibraryJob {
        LibraryJob::Jingle(job)
    }

    fn of_job(job: &LibraryJob) -> Option<&ItemJob<Jingle>> {
        match job {
            LibraryJob::Jingle(job) => Some(job),
            _ => None,
        }
    }

    fn check(state: &State, name: Option<&str>, ask: Ask) -> Result<String, String> {
        let entry = name.and_then(|n| state.catalog.jingles.entry(n));
        match (ask, entry) {
            (Ask::New, _) => Ok("New jingle".to_owned()),
            (_, None) => Err("No jingle is selected".to_owned()),
            (Ask::Save | Ask::Undo, Some(e)) if !unsaved(state, &e.name) => {
                Err(format!("{} has no edits", e.name))
            }
            (Ask::AsBuilt, Some(e)) if !over_built_in(state, &e.name) => {
                Err(format!("{} is as built", e.name))
            }
            (Ask::Save | Ask::Undo | Ask::AsBuilt, Some(_)) => Ok(String::new()),
            (Ask::SaveAs, Some(e)) => Ok(format!("{} copy", e.name)),
            (Ask::Rename | Ask::Delete, Some(e)) => removal(state, e, ask),
        }
    }

    fn problem(state: &State, prompt: &Prompt) -> Option<String> {
        let shelf = &state.catalog.jingles;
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

    /// A new jingle `name`: one track of notes on [`FIRST_INSTRUMENT`],
    /// none in it, landing at once.
    fn make(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
        let job = ItemJob::SaveAs {
            name: name.to_owned(),
            item: Jingle::blank(name, FIRST_INSTRUMENT),
            copies: Vec::new(),
        };
        header::send::<JingleLibrary>(job, fx);
        header::wait::<JingleLibrary>(state, name, Vec::new());
        state.info(format!("{name}: a new jingle"));
    }

    /// The jingle `from` as it is now (edited, kept or as built) saved as
    /// the user's own `name`, sounding as it does; its edits dropped once
    /// it is written.
    fn save_as(state: &mut State, from: &str, name: &str, fx: &mut Vec<Effect>) {
        let Some(item) = state.jingles.get(from).map(|j| j.named(name)) else {
            return;
        };
        let took = match unsaved(state, from) {
            true => vec![from.to_owned()],
            false => Vec::new(),
        };
        let job = ItemJob::SaveAs {
            name: name.to_owned(),
            item,
            copies: Vec::new(),
        };
        header::send::<JingleLibrary>(job, fx);
        header::wait::<JingleLibrary>(state, name, took);
        state.info(format!("{from} saved as {name}"));
    }

    /// The built-in jingle `name` as built: the user's file of it taken
    /// away, and its edits.
    fn as_built(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
        let written = over_built_in(state, name);
        state.jingles.revert(name);
        if written {
            let job = ItemJob::Revert {
                name: name.to_owned(),
            };
            header::send::<JingleLibrary>(job, fx);
        }
        state.info(format!("{name} as built"));
    }

    /// The jingle `name`'s edits saved (`keep`: written) or dropped
    /// (nothing written).
    fn edits(state: &mut State, name: &str, keep: bool, fx: &mut Vec<Effect>) {
        if !keep {
            state.jingles.undo(name);
        } else if let Ok(item) = state.jingles.keep(name) {
            let name = name.to_owned();
            header::send::<JingleLibrary>(ItemJob::Save { name, item }, fx);
        }
        let done = if keep { "saved" } else { "edits undone" };
        state.info(format!("{name}: {done}"));
    }

    fn drop_edits(state: &mut State, names: &[String]) {
        for name in names {
            state.jingles.undo(name);
        }
    }
}
