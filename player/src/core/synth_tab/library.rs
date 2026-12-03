//! The Synth tab's actions on the sound library: what its header does to
//! the sound selected, each written by the library's writer
//! ([`crate::store::library::LibraryStore`], in the order asked) and the
//! tab's list read again once it is ([`crate::sounds::Shelf`]).
//!
//! - **Save** keeps the sound's edits: an edit of a built-in sound becomes
//!   the user's file over it, the user's own sound is written again (a
//!   layered sound's edited layers, each).
//! - **Save as** keeps the sound as it is now under a new name, the user's
//!   own. A layered sound's edited layers are copied, each a sound of its
//!   own named after the new one and what is left of the layer's name past
//!   the sound's (`Brass`'s `BrassPd` saved as `Horns`: `Horns Pd`); its
//!   other layers are the originals, as they are. Once the writer says the
//!   copy is written, the original's edits are dropped (they went with
//!   the copy) and the copy is selected.
//! - **New** makes a sound of the engine shown at its defaults.
//! - **As built** (a built-in sound with the user's file over it, or a
//!   layer of it) takes the user's file away: the sound as built again.
//! - **Undo edits** drops what is not saved; it writes nothing.
//! - **Rename** and **Delete**, the user's own sounds alone, and not one a
//!   layered sound strikes.
//!
//! Whether an action does anything to the sound selected is one check
//! ([`check`]), what the header fades by and what refuses it. A name is
//! asked first ([`Prompt`]), checked as it is written exactly as the
//! library checks it ([`problem`]: why it cannot be one is shown); a
//! removal (Delete, As built) is asked to be confirmed. While the library
//! is not written this session ([`State::sounds_read_only`]) every action
//! that writes is refused up front, with a notice. With no writer (no data
//! folder) nothing is waited for.

use jodel_synth::engines::AnyParams;
use jodel_synth::Patch;

use super::{layer, select, selected, Op};
use crate::core::{Effect, State};
use crate::sounds::{Entry, Kind, Origin, Sound};
use crate::store::library::{Answered, LibraryJob};

/// A header's action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// A new sound (its name asked).
    New,
    /// The sound's edits saved.
    Save,
    /// The sound saved under a new name (asked).
    SaveAs,
    /// The built-in sound set back as built (confirmed first).
    AsBuilt,
    /// The sound's edits not saved dropped.
    Undo,
    /// The user's own sound renamed (its new name asked).
    Rename,
    /// The user's own sound deleted (confirmed first).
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

    /// What the prompt asks of the sound `sound`: before the name written,
    /// or the whole question of a confirmation.
    pub fn question(self, sound: &str) -> String {
        match self {
            Ask::New => "A new sound named".to_owned(),
            Ask::SaveAs => format!("Save {sound} as"),
            Ask::Rename => format!("Rename {sound} to"),
            Ask::Delete => format!("Delete {sound}? It cannot be undone."),
            Ask::AsBuilt => format!("Set {sound} back as built? Your saved changes to it go."),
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
    /// depends on the sound).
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

/// A sound asked written whose answer has not come from the library's
/// writer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Waiting {
    /// Its name.
    pub name: String,
    /// The sounds whose edits went into it: dropped once it is written.
    pub took: Vec<String>,
}

/// Why an action is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// It does nothing to this sound: why (the header fades it).
    Nothing(String),
    /// The library is not written this session.
    ReadOnly,
}

/// What the sound `entry` strikes (none: no sound selected), each with its
/// patch as the book has it (none: no patch).
fn struck(state: &State, entry: &Entry) -> Vec<(String, Option<Patch>)> {
    state.patches.struck(&state.shelf, &entry.name)
}

/// The names of `entry`'s patches with edits not saved yet.
fn unsaved(state: &State, entry: &Entry) -> Vec<String> {
    (struck(state, entry).into_iter())
        .map(|(n, _)| n)
        .filter(|n| state.patches.status(n).is_edited())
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

/// The names `entry`'s As built sets back: it, or a layer of it, where it
/// is a built-in sound with the user's file over it.
fn set_back(state: &State, entry: &Entry) -> Vec<String> {
    let mut names = vec![entry.name.clone()];
    if entry.kind == Kind::Layered {
        names.extend(struck(state, entry).into_iter().map(|(n, _)| n));
    }
    names.retain(|n| over_built_in(state, n));
    names
}

/// What is left of the layer `layer`'s name past the sound `source`'s
/// (`BrassPd` of `Brass`: `Pd`), else all of it: what its copy is named
/// after, so names do not nest as copies are copied.
fn rest<'a>(source: &str, layer: &'a str) -> &'a str {
    (layer.strip_prefix(source))
        .map(str::trim_start)
        .filter(|r| !r.is_empty())
        .unwrap_or(layer)
}

/// What saving `entry` as `name` writes: each layer it strikes with the
/// name it is saved under (a copy's, where its patch is edited, else its
/// own: a layered sound's unedited layers stay the originals). A patch's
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

/// Whether `ask` does anything to the sound `entry` (none: no sound
/// selected), and may be done now: the text its prompt starts with (a
/// name's; empty for one that asks none), or why not. The header's fading
/// and every refusal come from here.
pub fn check(state: &State, entry: Option<&Entry>, ask: Ask) -> Result<String, Refusal> {
    let nothing = |why: String| Err(Refusal::Nothing(why));
    let text = match (ask, entry) {
        (Ask::New, _) => "New sound".to_owned(),
        (_, None) => return nothing("No sound is selected".to_owned()),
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
                    "{} is built in: only your own sounds are renamed or deleted",
                    e.name
                ));
            }
            let users = state.shelf.used_by(&e.name);
            if !users.is_empty() {
                return nothing(format!("{} is a layer of {}", e.name, users.join(", ")));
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
    if ask.writes() && state.sounds_read_only {
        return Err(Refusal::ReadOnly);
    }
    Ok(text)
}

/// What the tab's header can do to the sound selected now: each action
/// that does something to it (one refused only while the library is not
/// written is not faded: pressed, it says why).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Can(u8);

impl Can {
    /// Whether `ask` does something.
    pub fn does(self, ask: Ask) -> bool {
        self.0 & (1 << ask as u8) != 0
    }
}

/// What the header can do now.
pub fn can(state: &State) -> Can {
    let entry = selected(state);
    let bits = (Ask::ALL.into_iter())
        .filter(|&a| !matches!(check(state, entry, a), Err(Refusal::Nothing(_))))
        .fold(0, |bits, a| bits | (1 << a as u8));
    Can(bits)
}

/// Why the prompt cannot be done as it is written, exactly as the library
/// would refuse it; none: it can.
pub fn problem(state: &State, prompt: &Prompt) -> Option<String> {
    let shelf = &state.shelf;
    let done = match prompt.ask {
        Ask::New => shelf.check_new(&prompt.text),
        Ask::SaveAs => match shelf.entry(&prompt.sound) {
            Some(e) => (copies(state, e, &prompt.text).into_iter())
                .filter(|(layer, copy)| layer != copy || e.kind == Kind::Patch)
                .map(|(_, copy)| copy)
                .chain((e.kind == Kind::Layered).then(|| prompt.text.clone()))
                .try_for_each(|n| shelf.check_new(&n)),
            None => Ok(()),
        },
        Ask::Rename => shelf.check_rename(&prompt.sound, &prompt.text),
        _ => Ok(()),
    };
    done.err().map(|e| e.to_string())
}

/// The notice for `ask` refused as the library is not written.
fn read_only(state: &mut State, ask: Ask) {
    state.error(format!(
        "{}: your old instruments are not all in the sound library yet, \
         so it is not written this session",
        ask.title().trim_end_matches('…')
    ));
}

/// `job` asked of the library's writer.
fn send(job: LibraryJob, fx: &mut Vec<Effect>) {
    fx.push(Effect::Library(job));
}

/// The sound `name` selected once the writer says it is written, the
/// edits of `took` dropped then; with no writer (no data folder), selected
/// now, nothing waited for.
fn wait(state: &mut State, name: &str, took: Vec<String>) {
    select(state, name);
    if state.data_dir.is_some() {
        state.synth.waiting = Some(Waiting {
            name: name.to_owned(),
            took,
        });
    }
}

/// A header's action on the sound selected: done, its prompt opened where
/// it asks first, or refused with why.
pub(super) fn ask(state: &mut State, ask: Ask, fx: &mut Vec<Effect>) {
    let entry = selected(state).cloned();
    match check(state, entry.as_ref(), ask) {
        Ok(text) if ask.prompts() => {
            state.synth.prompt = Some(Prompt {
                ask,
                sound: entry.map_or_else(String::new, |e| e.name),
                text,
            });
        }
        Ok(_) => {
            if let Some(e) = entry {
                edits(state, &e, ask == Ask::Save, fx);
            }
        }
        Err(Refusal::Nothing(why)) => state.info(why),
        Err(Refusal::ReadOnly) => read_only(state, ask),
    }
}

/// The removal key (`delete`): the user's own sound deleted, a built-in
/// one set back as built; each asked to be confirmed.
pub(super) fn ask_removal(state: &mut State, fx: &mut Vec<Effect>) {
    let own = selected(state).is_some_and(|e| e.origin == Origin::Own);
    ask(state, if own { Ask::Delete } else { Ask::AsBuilt }, fx);
}

/// The prompt's answer: done as it asks, if it can be (else it stays open,
/// and why it cannot is said; the sound gone meanwhile, it closes).
pub(super) fn confirm(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(p) = state.synth.prompt.clone() else {
        return;
    };
    let entry = state.shelf.entry(&p.sound).cloned();
    if entry.is_none() && p.ask != Ask::New {
        state.synth.prompt = None;
        state.info(format!("{} is no longer in the library", p.sound));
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
            let job = LibraryJob::Rename {
                from: p.sound.clone(),
                to: p.text.clone(),
            };
            send(job, fx);
            wait(state, &p.text, Vec::new());
            state.info(format!("{} renamed {}", p.sound, p.text));
        }
        (Ask::Delete, Some(_)) => delete(state, &p.sound, fx),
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

/// A new sound `name`, the shown layer's engine (none: the first engine)
/// at its defaults.
fn new(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let engine = layer(state).map_or(AnyParams::ENGINES[0], |(_, p)| p.engine.engine());
    let Some(params) = AnyParams::of_engine(engine) else {
        return;
    };
    let sound = Sound::Patch(Patch::new(params));
    let name = name.to_owned();
    send(
        LibraryJob::SaveAs {
            name: name.clone(),
            sound,
        },
        fx,
    );
    wait(state, &name, Vec::new());
    state.info(format!("{name}: a new sound on {engine}"));
}

/// The sound `entry` as it is now saved as the user's own `name` (a
/// layered one's edited layers copied first, the copy's file naming the
/// copies and the other layers); its edits dropped once it is written.
fn save_as(state: &mut State, entry: &Entry, name: &str, fx: &mut Vec<Effect>) {
    let mut took = Vec::new();
    let mut layers = Vec::new();
    for (layer, copy) in copies(state, entry, name) {
        let copied = entry.kind == Kind::Patch || layer != copy;
        if copied {
            let Some(patch) = state.patches.patch(&layer) else {
                continue;
            };
            let job = LibraryJob::SaveAs {
                name: copy.clone(),
                sound: Sound::Patch(patch),
            };
            send(job, fx);
            if state.patches.status(&layer).is_edited() {
                took.push(layer);
            }
        }
        layers.push(copy);
    }
    if entry.kind == Kind::Layered {
        let job = LibraryJob::SaveAs {
            name: name.to_owned(),
            sound: Sound::Layers(layers),
        };
        send(job, fx);
    }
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
            let sound = Sound::Patch(patch);
            send(LibraryJob::Save { name, sound }, fx);
        }
    }
    let done = if keep { "saved" } else { "edits undone" };
    state.info(format!("{}: {done}", entry.name));
}

/// The user's own sound `name` deleted, the next one listed selected.
fn delete(state: &mut State, name: &str, fx: &mut Vec<Effect>) {
    let list: Vec<String> = super::listed(state).map(|e| e.name.clone()).collect();
    let next = (list.iter().position(|n| n == name))
        .and_then(|k| {
            list.get(k + 1)
                .or(k.checked_sub(1).and_then(|k| list.get(k)))
        })
        .cloned();
    send(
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

/// The built-in sound `entry` as built: the user's file of it and of each
/// built-in layer of it taken away, and their edits.
fn as_built(state: &mut State, entry: &Entry, fx: &mut Vec<Effect>) {
    for name in set_back(state, entry) {
        state.patches.revert(&name);
        send(LibraryJob::Revert { name }, fx);
    }
    state.info(format!("{} as built", entry.name));
}

/// The library's writer answered a job (the library read again with it):
/// the sound waited for, where this writes it, selected and the edits it
/// took dropped; where it failed, given up, and said.
pub(crate) fn answered(state: &mut State, answered: Option<&Answered>) {
    let Some(a) = answered else {
        return;
    };
    let target = match &a.job {
        LibraryJob::SaveAs { name, .. } => name,
        LibraryJob::Rename { to, .. } => to,
        _ => return,
    };
    if state
        .synth
        .waiting
        .as_ref()
        .is_none_or(|w| w.name != *target)
    {
        return;
    }
    let Some(w) = state.synth.waiting.take() else {
        return;
    };
    match &a.done {
        Ok(()) => {
            for name in &w.took {
                state.patches.undo(name);
            }
            select(state, &w.name);
        }
        Err(why) => state.error(format!("{} is not selected: {why}", w.name)),
    }
}
