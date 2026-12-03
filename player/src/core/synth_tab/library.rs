//! The Synth tab's actions on the sound library: what its header does to
//! the sound selected, each written by the library's writer
//! ([`crate::store::library::LibraryStore`], in the order asked) and the
//! tab's list read again once it is ([`crate::sounds::Shelf`]).
//!
//! - **Save** keeps the sound's edits: an edit of a built-in sound becomes
//!   the user's file over it, the user's own sound is written again (a
//!   layered sound's edited layers, each).
//! - **Save as** keeps the sound as it is now under a new name, the user's
//!   own (a layered sound's layers copied too, each a sound of its own
//!   named after the new one and the layer, so editing the copy leaves the
//!   original as it was); the original's edits go with the copy, and the
//!   copy is selected.
//! - **New** makes a sound of the engine shown at its defaults.
//! - **As built** (a built-in sound with the user's file over it, or a
//!   layer of it) takes the user's file away: the sound as built again.
//! - **Undo edits** drops what is not saved; it writes nothing.
//! - **Rename** and **Delete**, the user's own sounds alone.
//!
//! A name is asked first ([`Prompt`]), checked as it is written as the
//! library checks it ([`problem`]: why it cannot be one is shown); a
//! removal (Delete, As built) is asked to be confirmed. While the library
//! is not written this session ([`State::sounds_read_only`]) every action
//! that writes is refused up front, with a notice.

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{layer, layer_names, listed, select, selected, Op};
use crate::core::sound_book::PatchStatus;
use crate::core::{Effect, State};
use crate::sounds::{Entry, Kind, Origin, Sound};
use crate::store::library::LibraryJob;

/// What the prompt asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// A new sound's name.
    New,
    /// The name the sound is saved as.
    SaveAs,
    /// The user's own sound's new name.
    Rename,
    /// Whether the user's own sound is deleted.
    Delete,
    /// Whether the built-in sound is set back as built.
    AsBuilt,
}

impl Ask {
    /// What it is said as on its button and over its prompt.
    pub fn title(self) -> &'static str {
        match self {
            Ask::New => "New sound",
            Ask::SaveAs => "Save as",
            Ask::Rename => "Rename",
            Ask::Delete => "Delete",
            Ask::AsBuilt => "As built",
        }
    }

    /// Whether it asks a name (else a confirmation).
    pub fn names(self) -> bool {
        matches!(self, Ask::New | Ask::SaveAs | Ask::Rename)
    }
}

/// A header's action asking first: a name written, or a removal
/// confirmed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    /// What it asks.
    pub ask: Ask,
    /// The sound it acts on (New: the one it takes its engine from).
    pub sound: String,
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

/// The name each copy of a layered sound's layers is saved as, saving it
/// as `name`: the new name, then the layer's.
fn copy_name(name: &str, layer: &str) -> String {
    format!("{name} {layer}")
}

/// Why the prompt cannot be done as it is written, as the library would
/// refuse it; none: it can.
pub fn problem(state: &State, prompt: &Prompt) -> Option<String> {
    let shelf = &state.shelf;
    match prompt.ask {
        Ask::New => shelf.new_name(&prompt.text),
        Ask::SaveAs => {
            let layered = shelf
                .entry(&prompt.sound)
                .filter(|e| e.kind == Kind::Layered);
            let copies = layered.map_or_else(Vec::new, |e| layer_names(state, e));
            (shelf.new_name(&prompt.text)).or_else(|| {
                (copies.iter()).find_map(|l| shelf.new_name(&copy_name(&prompt.text, l)))
            })
        }
        Ask::Rename => shelf.rename(&prompt.sound, &prompt.text),
        Ask::Delete | Ask::AsBuilt => None,
    }
}

/// Whether a change to the sound library is refused this session (it is
/// not written: [`State::sounds_read_only`]), said as `what` refused.
fn refused(state: &mut State, what: &str) -> bool {
    if state.sounds_read_only {
        state.error(format!(
            "{what}: your old instruments are not all in the sound library yet, \
             so it is not written this session"
        ));
    }
    state.sounds_read_only
}

/// The names of `entry`'s patches with edits not saved yet.
fn unsaved<'a>(state: &'a State, entry: &'a Entry) -> Vec<&'a str> {
    let edited = |n: &&str| {
        matches!(
            state.patches.status(n),
            PatchStatus::Edited | PatchStatus::KeptEdited
        )
    };
    layer_names(state, entry)
        .into_iter()
        .filter(edited)
        .collect()
}

/// Whether the sound `name` is a built-in one with the user's file over
/// it (or one kept this session, not read again yet).
fn over_built_in(state: &State, name: &str) -> bool {
    let book = &state.patches;
    let edited = state
        .shelf
        .entry(name)
        .is_some_and(|e| e.origin == Origin::Edited);
    edited || (book.beneath(name).is_some() && book.kept(name).is_some())
}

/// Whether As built does anything to `entry`: it, or a layer of it, is a
/// built-in sound with the user's file over it.
fn as_built_applies(state: &State, entry: &Entry) -> bool {
    over_built_in(state, &entry.name)
        || (layer_names(state, entry).iter()).any(|n| over_built_in(state, n))
}

/// What the tab's header can do to the sound selected now (each refused
/// up front while the library is not written, all the same).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Can {
    /// Save: it has edits.
    pub save: bool,
    /// Undo edits: it has edits.
    pub undo: bool,
    /// Save as: there is a sound.
    pub save_as: bool,
    /// As built: it is a built-in one with the user's file over it.
    pub as_built: bool,
    /// Rename and Delete: it is the user's own.
    pub own: bool,
}

/// What the header can do now.
pub fn can(state: &State) -> Can {
    let Some(entry) = selected(state) else {
        return Can::default();
    };
    let edits = !unsaved(state, entry).is_empty();
    Can {
        save: edits,
        undo: edits,
        save_as: true,
        as_built: as_built_applies(state, entry),
        own: entry.origin == Origin::Own,
    }
}

/// `job` asked of the library's writer, counted until the library is read
/// again ([`settle`]).
fn send(state: &mut State, job: LibraryJob, fx: &mut Vec<Effect>) {
    let jobs = &mut state.synth.jobs;
    if jobs.pending == 0 {
        jobs.seen = state.shelf.generation();
    }
    jobs.pending += 1;
    fx.push(Effect::Library(job));
}

/// The sound `name` selected once the library lists it.
fn wait(state: &mut State, name: &str) {
    select(state, name);
    state.synth.waiting = Some(name.to_owned());
}

/// A header's action that asks first: its prompt opened on the sound
/// selected, or refused (with why) where it cannot be done.
pub(super) fn ask(state: &mut State, ask: Ask) {
    let entry = selected(state).cloned();
    let name = entry.as_ref().map_or_else(String::new, |e| e.name.clone());
    let text = match (ask, &entry) {
        (Ask::New, _) => {
            if refused(state, "No new sound") {
                return;
            }
            "New sound".to_owned()
        }
        (_, None) => return,
        (Ask::SaveAs, Some(_)) => {
            if refused(state, "Not saved") {
                return;
            }
            format!("{name} copy")
        }
        (Ask::Rename | Ask::Delete, Some(e)) if e.origin != Origin::Own => {
            state.info(format!(
                "{name} is built in: only your own sounds are renamed or deleted"
            ));
            return;
        }
        (Ask::Rename, Some(e)) => {
            if refused(state, "Not renamed") {
                return;
            }
            if !unsaved(state, e).is_empty() {
                state.info(format!("Save or undo {name}'s edits first"));
                return;
            }
            name.clone()
        }
        (Ask::Delete, Some(_)) => {
            if refused(state, "Not deleted") {
                return;
            }
            String::new()
        }
        (Ask::AsBuilt, Some(e)) => {
            if !as_built_applies(state, e) {
                state.info(format!("{name} is as built"));
                return;
            }
            if refused(state, "Not set back") {
                return;
            }
            String::new()
        }
    };
    state.synth.prompt = Some(Prompt {
        ask,
        sound: name,
        text,
    });
}

/// The removal key (`delete`): the user's own sound deleted, a built-in
/// one with the user's file over it set back as built; each asked to be
/// confirmed.
pub(super) fn ask_removal(state: &mut State) {
    let Some(entry) = selected(state).cloned() else {
        return;
    };
    if entry.origin == Origin::Own {
        ask(state, Ask::Delete);
    } else if as_built_applies(state, &entry) {
        ask(state, Ask::AsBuilt);
    } else {
        state.info(format!(
            "{} is built in and as built: nothing to remove",
            entry.name
        ));
    }
}

/// The prompt's answer: done as it asks, if it can be (else it stays open,
/// and why it cannot is said).
pub(super) fn confirm(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(p) = state.synth.prompt.clone() else {
        return;
    };
    if let Some(why) = problem(state, &p) {
        state.error(format!("{}: {why}", p.ask.title()));
        return;
    }
    state.synth.prompt = None;
    match p.ask {
        Ask::New => new(state, &p.text, fx),
        Ask::SaveAs => save_as(state, &p.sound, &p.text, fx),
        Ask::Rename => {
            send(
                state,
                LibraryJob::Rename {
                    from: p.sound.clone(),
                    to: p.text.clone(),
                },
                fx,
            );
            wait(state, &p.text);
            state.info(format!("{} renamed {}", p.sound, p.text));
        }
        Ask::Delete => delete(state, &p.sound, fx),
        Ask::AsBuilt => as_built(state, &p.sound, fx),
    }
}

/// A key while the prompt is open: `enter` does it, `backspace` takes a
/// character of the name back, `esc` closes it; whether it was the
/// prompt's.
pub(super) fn key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    match op {
        Op::Accept | Op::Open => confirm(state, fx),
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

/// A new sound `name`, the shown layer's engine (none: the first engine)
/// at its defaults.
fn new(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let engine = layer(state).map_or(AnyParams::ENGINES[0], |(_, p)| p.engine.engine());
    let Some(params) = AnyParams::of_engine(engine) else {
        return;
    };
    let sound = Sound::Patch(Patch::new(params));
    let job = LibraryJob::SaveAs {
        name: name.to_owned(),
        sound,
    };
    send(state, job, fx);
    wait(state, name);
    state.info(format!("{name}: a new sound on {engine}"));
}

/// The sound `from` as it is now saved as the user's own `name` (a layered
/// one's layers copied, each first), its edits gone with it.
fn save_as(state: &mut State, from: &str, name: &str, fx: &mut Vec<Effect>) {
    let Some(entry) = state.shelf.entry(from).cloned() else {
        return;
    };
    let mut layers = Vec::new();
    for layer in layer_names(state, &entry)
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    {
        let Some(patch) = state.patches.patch(&layer) else {
            continue;
        };
        let copy = match entry.kind {
            Kind::Patch => name.to_owned(),
            Kind::Layered => copy_name(name, &layer),
        };
        let job = LibraryJob::SaveAs {
            name: copy.clone(),
            sound: Sound::Patch(patch),
        };
        send(state, job, fx);
        state.patches.undo(&layer);
        layers.push(copy);
    }
    if entry.kind == Kind::Layered {
        let job = LibraryJob::SaveAs {
            name: name.to_owned(),
            sound: Sound::Layers(layers),
        };
        send(state, job, fx);
    }
    wait(state, name);
    state.info(format!("{from} saved as {name}"));
}

/// The sound selected's edits saved: each edited patch of it written.
pub(super) fn save(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(entry) = selected(state).cloned() else {
        return;
    };
    let names: Vec<String> = (unsaved(state, &entry).into_iter())
        .map(str::to_owned)
        .collect();
    if names.is_empty() {
        state.info(format!("Nothing to save: {} has no edits", entry.name));
        return;
    }
    if refused(state, "Not saved") {
        return;
    }
    for name in names {
        if let Ok(patch) = state.patches.keep(&name) {
            let sound = Sound::Patch(patch);
            send(state, LibraryJob::Save { name, sound }, fx);
        }
    }
    state.info(format!("{} saved", entry.name));
}

/// The sound selected's edits not saved yet dropped (nothing written).
pub(super) fn undo(state: &mut State) {
    let Some(entry) = selected(state).cloned() else {
        return;
    };
    let names: Vec<String> = (unsaved(state, &entry).into_iter())
        .map(str::to_owned)
        .collect();
    if names.is_empty() {
        state.info(format!("Nothing to undo: {} has no edits", entry.name));
        return;
    }
    for name in &names {
        state.patches.undo(name);
    }
    state.info(format!("{}'s edits undone", entry.name));
}

/// The user's own sound `name` deleted, the next one listed selected.
fn delete(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let list: Vec<String> = listed(state).iter().map(|e| e.name.clone()).collect();
    let next = (list.iter().position(|n| n == name))
        .and_then(|k| {
            list.get(k + 1)
                .or(k.checked_sub(1).and_then(|k| list.get(k)))
        })
        .cloned();
    send(
        state,
        LibraryJob::Delete {
            name: name.to_owned(),
        },
        fx,
    );
    if let Some(next) = next {
        select(state, &next);
    }
    state.info(format!("{name} deleted"));
}

/// The built-in sound `name` as built: the user's file of it and of each
/// built-in layer of it taken away, and their edits.
fn as_built(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let Some(entry) = state.shelf.entry(name).cloned() else {
        return;
    };
    let mut names = vec![entry.name.clone()];
    if entry.kind == Kind::Layered {
        names.extend(layer_names(state, &entry).into_iter().map(str::to_owned));
    }
    for n in names {
        if !over_built_in(state, &n) {
            continue;
        }
        state.patches.revert(&n);
        send(state, LibraryJob::Revert { name: n }, fx);
    }
    state.info(format!("{name} as built"));
}

/// The library read again: a job of the tab's answered (each reading is
/// one); the sound waited for selected once it is listed, or given up
/// once every job asked is answered.
pub(super) fn settle(state: &mut State) {
    let generation = state.shelf.generation();
    let jobs = &mut state.synth.jobs;
    if jobs.pending > 0 && jobs.seen != generation {
        jobs.seen = generation;
        jobs.pending -= 1;
    }
    let Some(name) = state.synth.waiting.clone() else {
        return;
    };
    if state.shelf.entry(&name).is_some() {
        state.synth.waiting = None;
        select(state, &name);
    } else if state.synth.jobs.pending == 0 {
        state.synth.waiting = None;
    }
}
