//! The Synth tab's actions on the instrument library: what its header does to
//! the instrument selected, each written by the library's writer
//! ([`crate::store::library::LibraryStore`], in the order asked) and the
//! tab's list read again once it is ([`crate::instruments::Shelf`]).
//!
//! - **Save** keeps the instrument's edits: an edit of a built-in instrument
//!   becomes the user's file over it, the user's own instrument is written
//!   again (a layered instrument's edited layers, each).
//! - **Save as** keeps the instrument as it is now under a new name, the user's
//!   own. A layered instrument's edited layers are copied, each an instrument
//!   of its own named after the new one and what is left of the layer's name
//!   past the instrument's (`Brass`'s `BrassPd` saved as `Horns`: `Horns Pd`);
//!   its other layers are the originals, as they are. Once the writer says the
//!   copy is written, the original's edits are dropped (they went with
//!   the copy) and the copy is selected.
//! - **New** makes an instrument of the engine shown at its defaults.
//! - **As built** (a built-in instrument with the user's file over it, or a
//!   layer of it) takes the user's file away: the instrument as built again.
//! - **Undo edits** drops what is not saved; it writes nothing.
//! - **Rename** and **Delete**, the user's own instruments alone, and not one a
//!   layered instrument strikes.
//!
//! Whether an action does anything to the instrument selected is one check
//! ([`check`]), what the header fades by and what refuses it. A name is
//! asked first ([`Prompt`]), checked as it is written exactly as the
//! library checks it ([`problem`]: why it cannot be one is shown); a
//! removal (Delete, As built) is asked to be confirmed. While the library
//! is not written this session ([`State::library_read_only`]) every action
//! that writes is refused up front, with a notice.

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{layer, select, selected, Op};
use crate::core::{Effect, State};
use crate::instruments::{Entry, Instrument, Kind};
use crate::library::Origin;
use crate::store::library::{Answered, ItemJob, LibraryJob};

/// A header's action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// A new instrument (its name asked).
    New,
    /// The instrument's edits saved.
    Save,
    /// The instrument saved under a new name (asked).
    SaveAs,
    /// The built-in instrument set back as built (confirmed first).
    AsBuilt,
    /// The instrument's edits not saved dropped.
    Undo,
    /// The user's own instrument renamed (its new name asked).
    Rename,
    /// The user's own instrument deleted (confirmed first).
    Delete,
}

impl Ask {
    /// Every action, in the header's order.
    pub const ALL: [Ask; 7] = [
        Ask::New,
        Ask::Save,
        Ask::SaveAs,
        Ask::AsBuilt,
        Ask::Undo,
        Ask::Rename,
        Ask::Delete,
    ];

    /// What it is said as on its button.
    pub fn title(self) -> &'static str {
        match self {
            Ask::New => "New",
            Ask::Save => "Save",
            Ask::SaveAs => "Save as…",
            Ask::AsBuilt => "As built",
            Ask::Undo => "Undo edits",
            Ask::Rename => "Rename",
            Ask::Delete => "Delete",
        }
    }

    /// The prompt's answer, on its button.
    pub fn answer(self) -> &'static str {
        match self {
            Ask::New => "Make it",
            Ask::Rename => "Rename",
            Ask::Delete => "Delete",
            Ask::AsBuilt => "Set back",
            Ask::Save | Ask::SaveAs | Ask::Undo => "Save",
        }
    }

    /// What the prompt asks of the instrument `instrument`: before the name written,
    /// or the whole question of a confirmation.
    pub fn question(self, instrument: &str) -> String {
        match self {
            Ask::New => "A new instrument named".to_owned(),
            Ask::SaveAs => format!("Save {instrument} as"),
            Ask::Rename => format!("Rename {instrument} to"),
            Ask::Delete => format!("Delete {instrument}? It cannot be undone."),
            Ask::AsBuilt => format!("Set {instrument} back as built? Your saved changes to it go."),
            Ask::Save | Ask::Undo => String::new(),
        }
    }

    /// The key's operation that asks it (the removal key asks Delete or
    /// As built: [`Op::SynthDelete`]).
    pub fn op(self) -> Op {
        match self {
            Ask::New => Op::SynthNew,
            Ask::Save => Op::SynthSave,
            Ask::SaveAs => Op::SynthSaveAs,
            Ask::Undo => Op::SynthUndo,
            Ask::Rename => Op::SynthRename,
            Ask::AsBuilt | Ask::Delete => Op::SynthDelete,
        }
    }

    /// The action a key's operation asks (not the removal key's, which
    /// depends on the instrument).
    pub fn of_op(op: Op) -> Option<Ask> {
        (Ask::ALL.into_iter()).find(|a| a.op() == op && op != Op::SynthDelete)
    }

    /// Whether it asks a name.
    pub fn names(self) -> bool {
        matches!(self, Ask::New | Ask::SaveAs | Ask::Rename)
    }

    /// Whether it asks first (a name, or a confirmation).
    pub fn prompts(self) -> bool {
        !matches!(self, Ask::Save | Ask::Undo)
    }

    /// Whether it writes the library.
    fn writes(self) -> bool {
        self != Ask::Undo
    }
}

/// A header's action asking first: a name written, or a removal
/// confirmed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    /// What it asks.
    pub ask: Ask,
    /// The instrument it acts on (New: the one it takes its engine from).
    pub instrument: String,
    /// The name as written so far.
    pub text: String,
}

impl Prompt {
    /// `c` typed into its name (a confirmation takes none).
    pub(super) fn typed(&mut self, c: char) {
        if self.ask.names() {
            self.text.push(c);
        }
    }
}

/// The edits an instrument asked written took (Save as): dropped once the
/// library's writer says it is written, whatever is selected then.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Drop {
    /// The instrument written.
    pub name: String,
    /// The instruments whose edits went into it.
    pub took: Vec<String>,
}

/// Why an action is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// It does nothing to this instrument: why (the header fades it).
    Nothing(String),
    /// The library is not written this session.
    ReadOnly,
}

/// What the instrument `entry` strikes (none: no instrument selected), each
/// with its patch as the book has it (none: no patch).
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

/// Whether the instrument `name` is a built-in one with the user's file over
/// it (or one kept this session, not read again yet).
fn over_built_in(state: &State, name: &str) -> bool {
    let book = &state.patches;
    let edited = (state.catalog.shelf.entry(name)).is_some_and(|e| e.origin == Origin::Edited);
    edited || (book.beneath(name).is_some() && book.kept(name).is_some())
}

/// The names `entry`'s As built sets back: it, or a layer of it, where it
/// is a built-in instrument with the user's file over it.
fn set_back(state: &State, entry: &Entry) -> Vec<String> {
    let mut names = vec![entry.name.clone()];
    if entry.kind == Kind::Layered {
        names.extend(struck(state, entry).into_iter().map(|(n, _)| n));
    }
    names.retain(|n| over_built_in(state, n));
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

/// Whether `ask` does anything to the instrument `entry` (none: no instrument
/// selected), and may be done now: the text its prompt starts with (none
/// for one that asks nothing first: Save, Undo edits), or why not. The
/// header's fading and every refusal come from here.
pub fn check(state: &State, entry: Option<&Entry>, ask: Ask) -> Result<Option<String>, Refusal> {
    let nothing = |why: String| Err(Refusal::Nothing(why));
    let text = match (ask, entry) {
        (Ask::New, _) => "New instrument".to_owned(),
        (_, None) => return nothing("No instrument is selected".to_owned()),
        (Ask::Save | Ask::Undo, Some(e)) => {
            if unsaved(state, e).is_empty() {
                return nothing(format!("{} has no edits", e.name));
            }
            String::new()
        }
        (Ask::SaveAs, Some(e)) => {
            if let Some((layer, _)) = struck(state, e).into_iter().find(|(_, p)| p.is_none()) {
                return nothing(format!(
                    "{}'s layer {layer} is no patch: it is not copied",
                    e.name
                ));
            }
            format!("{} copy", e.name)
        }
        (Ask::AsBuilt, Some(e)) => {
            if set_back(state, e).is_empty() {
                return nothing(format!("{} is as built", e.name));
            }
            String::new()
        }
        (Ask::Rename | Ask::Delete, Some(e)) => {
            if e.origin != Origin::Own {
                return nothing(format!(
                    "{} is built in: only your own instruments are renamed or deleted",
                    e.name
                ));
            }
            // Not deleted while anything plays it, every one named. A layered
            // instrument's file is not rewritten: not renamed while one plays
            // it (the jingles and the swaps are renamed with it).
            let users = state.catalog.instrument_users(&e.name);
            if ask == Ask::Delete && !users.is_empty() {
                let said = users.said();
                return nothing(format!("{} is not deleted while it is {said}", e.name));
            }
            if !users.layered.is_empty() {
                let layered = users.layered.join(", ");
                return nothing(format!(
                    "{} is not renamed while it is a layer of {layered}",
                    e.name
                ));
            }
            if ask == Ask::Rename && !unsaved(state, e).is_empty() {
                return nothing(format!("Save or undo {}'s edits first", e.name));
            }
            if ask == Ask::Rename {
                e.name.clone()
            } else {
                String::new()
            }
        }
    };
    if ask.writes() && state.library_read_only {
        return Err(Refusal::ReadOnly);
    }
    Ok(ask.prompts().then_some(text))
}

/// What the tab's header can do to the instrument selected now: each action
/// that does something to it, in [`Ask::ALL`]'s order (one refused only
/// while the library is not written is not faded: pressed, it says why).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Can([bool; Ask::ALL.len()]);

impl Can {
    /// Whether `ask` does something.
    pub fn does(self, ask: Ask) -> bool {
        self.0[ask as usize]
    }
}

/// What the header can do now.
pub fn can(state: &State) -> Can {
    let entry = selected(state);
    Can(Ask::ALL.map(|a| !matches!(check(state, entry, a), Err(Refusal::Nothing(_)))))
}

/// Why the prompt cannot be done as it is written, exactly as the library
/// would refuse it; none: it can.
pub fn problem(state: &State, prompt: &Prompt) -> Option<String> {
    let shelf = &state.catalog.shelf;
    let done = match prompt.ask {
        Ask::New => shelf.check_new(&prompt.text),
        Ask::SaveAs => {
            let e = shelf.entry(&prompt.instrument)?;
            let names: Vec<String> = (copies(state, e, &prompt.text).into_iter())
                .filter(|(layer, copy)| layer != copy || e.kind == Kind::Patch)
                .map(|(_, copy)| copy)
                .chain((e.kind == Kind::Layered).then(|| prompt.text.clone()))
                .collect();
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            shelf.check_new_all(&names)
        }
        Ask::Rename if prompt.text == prompt.instrument => {
            return Some("it has that name already".to_owned())
        }
        Ask::Rename => shelf.check_rename(&prompt.instrument, &prompt.text),
        _ => Ok(()),
    };
    done.err().map(|e| e.to_string())
}

/// The notice for `ask` refused as the library is not written.
fn read_only(state: &mut State, ask: Ask) {
    state.error(format!(
        "{}: your instruments are not all in their new place yet, \
         so the library is not written this session",
        ask.title().trim_end_matches('…')
    ));
}

/// `job` asked of the library's writer.
fn send(job: ItemJob<Instrument>, fx: &mut Vec<Effect>) {
    fx.push(Effect::Library(Box::new(LibraryJob::Instrument(job))));
}

/// The instrument `name` selected, shown once the writer says it is written
/// (if it is still the one selected then), and the edits of `took` dropped
/// then (whatever is selected). Every job is answered (with no writer, by
/// the app with its failure), so the wait always ends.
fn wait(state: &mut State, name: &str, took: Vec<String>) {
    select(state, name);
    state.synth.waiting = Some(name.to_owned());
    if !took.is_empty() {
        state.synth.drops.push(Drop {
            name: name.to_owned(),
            took,
        });
    }
}

/// A header's action on the instrument selected: done, its prompt opened where
/// it asks first, or refused with why.
pub(super) fn ask(state: &mut State, ask: Ask, fx: &mut Vec<Effect>) {
    let entry = selected(state).cloned();
    match check(state, entry.as_ref(), ask) {
        Ok(Some(text)) => {
            state.synth.prompt = Some(Prompt {
                ask,
                instrument: entry.map_or_else(String::new, |e| e.name),
                text,
            });
        }
        Ok(None) => {
            if let Some(e) = entry {
                edits(state, &e, ask == Ask::Save, fx);
            }
        }
        Err(Refusal::Nothing(why)) => state.info(why),
        Err(Refusal::ReadOnly) => read_only(state, ask),
    }
}

/// The removal key (`delete`): the user's own instrument deleted, a built-in
/// one set back as built; each asked to be confirmed.
pub(super) fn ask_removal(state: &mut State, fx: &mut Vec<Effect>) {
    let own = selected(state).is_some_and(|e| e.origin == Origin::Own);
    ask(state, if own { Ask::Delete } else { Ask::AsBuilt }, fx);
}

/// The prompt's answer: done as it asks, if it can be (else it stays open,
/// and why it cannot is said; the instrument gone meanwhile, it closes).
pub(super) fn confirm(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(p) = state.synth.prompt.clone() else {
        return;
    };
    let entry = state.catalog.shelf.entry(&p.instrument).cloned();
    if entry.is_none() && p.ask != Ask::New {
        state.synth.prompt = None;
        state.info(format!("{} is no longer in the library", p.instrument));
        return;
    }
    if let Some(why) = problem(state, &p) {
        state.error(format!("{}: {why}", p.ask.title().trim_end_matches('…')));
        return;
    }
    state.synth.prompt = None;
    match (p.ask, entry) {
        (Ask::New, _) => new(state, &p.text, fx),
        (Ask::SaveAs, Some(e)) => save_as(state, &e, &p.text, fx),
        (Ask::Rename, Some(_)) => {
            let job = ItemJob::Rename {
                from: p.instrument.clone(),
                to: p.text.clone(),
            };
            send(job, fx);
            wait(state, &p.text, Vec::new());
            state.info(format!("{} renamed {}", p.instrument, p.text));
        }
        (Ask::Delete, Some(_)) => delete(state, &p.instrument, fx),
        (Ask::AsBuilt, Some(e)) => as_built(state, &e, fx),
        _ => {}
    }
}

/// A key while the prompt is open: `enter` does it, `backspace` takes a
/// character of the name back, `esc` closes it; whether it was the
/// prompt's.
pub(super) fn key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    match op {
        Op::Accept => confirm(state, fx),
        Op::Erase => {
            if let Some(p) = state.synth.prompt.as_mut() {
                p.text.pop();
            }
        }
        Op::Back => state.synth.prompt = None,
        _ => return false,
    }
    true
}

/// A new instrument `name`, the shown layer's engine (none: the first engine)
/// at its defaults.
fn new(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let engine = layer(state).map_or(AnyParams::ENGINES[0], |(_, p)| p.engine.engine());
    let Some(params) = AnyParams::of_engine(engine) else {
        return;
    };
    let item = Instrument::Patch(Patch::new(params));
    let name = name.to_owned();
    send(
        ItemJob::SaveAs {
            name: name.clone(),
            item,
            copies: Vec::new(),
        },
        fx,
    );
    wait(state, &name, Vec::new());
    state.info(format!("{name}: a new instrument on {engine}"));
}

/// The instrument `entry` as it is now saved as the user's own `name`, one job
/// written whole or not at all (a layered one's edited layers copied with
/// it, its file naming the copies and the other layers); its edits
/// dropped once it is written.
fn save_as(state: &mut State, entry: &Entry, name: &str, fx: &mut Vec<Effect>) {
    let mut took = Vec::new();
    let mut layers = Vec::new();
    let mut copied = Vec::new();
    for (layer, copy) in copies(state, entry, name) {
        if entry.kind == Kind::Patch || layer != copy {
            // Every layer is a patch: [`check`] refuses Save as otherwise.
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
    send(job, fx);
    wait(state, name, took);
    state.info(format!("{} saved as {name}", entry.name));
}
/// `entry`'s edits saved (`keep`: each edited patch of it written) or
/// dropped (nothing written).
fn edits(state: &mut State, entry: &Entry, keep: bool, fx: &mut Vec<Effect>) {
    for name in unsaved(state, entry) {
        if !keep {
            state.patches.undo(&name);
        } else if let Ok(patch) = state.patches.keep(&name) {
            let item = Instrument::Patch(patch);
            send(ItemJob::Save { name, item }, fx);
        }
    }
    let done = if keep { "saved" } else { "edits undone" };
    state.info(format!("{}: {done}", entry.name));
}

/// The user's own instrument `name` deleted, the next one listed selected.
fn delete(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let list: Vec<String> = super::listed(state).map(|e| e.name.clone()).collect();
    let next = (list.iter().position(|n| n == name))
        .and_then(|k| {
            list.get(k + 1)
                .or(k.checked_sub(1).and_then(|k| list.get(k)))
        })
        .cloned();
    send(
        ItemJob::Delete {
            name: name.to_owned(),
        },
        fx,
    );
    if let Some(next) = next {
        select(state, &next);
    }
    state.info(format!("{name} deleted"));
}

/// The built-in instrument `entry` as built: the user's file of it and of each
/// built-in layer of it taken away, and their edits.
fn as_built(state: &mut State, entry: &Entry, fx: &mut Vec<Effect>) {
    for name in set_back(state, entry) {
        state.patches.revert(&name);
        send(ItemJob::Revert { name }, fx);
    }
    state.info(format!("{} as built", entry.name));
}

/// The library's writer answered a job (the library read again with it):
/// where it writes an instrument whose Save as took edits, those dropped if it
/// was written (whatever is selected now); where it writes the instrument
/// waited for, the wait over: shown if it was written and is still the
/// one selected, else said (its failure said here, once). Whether it said
/// the job's failure.
pub(crate) fn answered(state: &mut State, answered: Option<&Answered>) -> bool {
    let Some(a) = answered else {
        return false;
    };
    let target = match &a.job {
        LibraryJob::Instrument(ItemJob::SaveAs { name, .. }) => name,
        LibraryJob::Instrument(ItemJob::Rename { to, .. }) => to,
        _ => return false,
    };
    if let Some(k) = state.synth.drops.iter().position(|d| d.name == *target) {
        let drop = state.synth.drops.remove(k);
        if a.done.is_ok() {
            for name in &drop.took {
                state.patches.undo(name);
            }
        }
    }
    if state.synth.waiting.as_ref() != Some(target) {
        return false;
    }
    state.synth.waiting = None;
    match &a.done {
        Ok(()) => {
            if state.synth.instrument.as_ref() == Some(target) {
                state.synth.layer = 0;
            }
            false
        }
        Err(why) => {
            state.error(format!("{target} is not selected: {why}"));
            true
        }
    }
}
