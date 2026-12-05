//! Undo and redo: one history for the whole player, a timeline per tab
//! ([`Scope`]), each step a snapshot of what it changed, before and after
//! ([`Snapshot`]).
//!
//! - What is edited is recorded where it is kept, not by the tabs: the
//!   books' edits ([`crate::core::book::Book::edit`], `set`, `discard`,
//!   `revert`) note each change, and the changes of one action become one
//!   step once it is done ([`History::close`]); a change that ends where
//!   it began is none, a step of none is not kept.
//! - A gesture is one step: a press of the pointer until it is let go of,
//!   a key from its press until it is let go of (its repeats), as the
//!   window says them ([`Gesture`]). What is not the user's input (the
//!   library's writer answering) is a step of its own that nothing joins.
//! - Linear: an edit after an undo drops what could be redone. Saving
//!   changes nothing recorded (what is unsaved is a comparison with what
//!   is kept). At most [`BOUND`] steps a tab.
//! - The history follows the library: an item renamed is renamed in it, an
//!   instrument renamed is renamed in the jingles it holds, an item deleted
//!   is forgotten ([`History::follow`]).
//! - Undo and redo put the snapshots back ([`restore`]), each tab then
//!   showing its item; an item gone meanwhile is passed over, and said. A
//!   tab with no scope says so; while a widget holds the pointer's press
//!   (a slider, a note), they wait for it to be let go of.
//!
//! - The queue is a scope too: every change the user makes to it passes
//!   through one function ([`super::queue::edit`]), which notes the queue
//!   before and after; playback's own changes (a song started or ended,
//!   the engine's answers) are none. Its snapshots are put back by asking
//!   the engine for a queue built from them, the other end of the step and
//!   the queue as it plays now ([`super::queue::put_back`]), playback never
//!   touched.
//! - The lyrics editor is a scope too: every change of a song's lyrics it
//!   makes passes through one function ([`super::lyric_edit`]'s
//!   `changed`), which notes the lyrics before and after. Its snapshots are
//!   put back by the editor on their song, written as any change
//!   ([`super::lyric_edit::put_back`]); a song karaoke is no longer about
//!   is gone. Revert (every edit of a song forgotten) is a step too.
//!
//! A tab's scope is one [`Scope`], its items one [`Item`] and one
//! [`Snapshot`] variant; the rest is the same for all of them.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use jodel_looks::Look;
use jodel_lyrics::Lyrics;
use jodel_synth::Patch;

use super::{
    lyric_edit, queue, sequencer, shader_tab, shown_title, synth_tab, Effect, Screen, Side, State,
};
use crate::jingle::Jingle;
use crate::store::library::{Answered, ItemJob, LibraryJob};
use crate::store::looks::{LookAnswered, LookJob};

/// The steps a timeline keeps at most: older ones are forgotten.
pub const BOUND: usize = 200;

/// Which timeline a step belongs to: the tab it was made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    /// The Synth tab: the instruments' patches and their layers.
    Synth,
    /// The Sequencer tab: the jingles.
    Sequencer,
    /// The Shader tab: the looks.
    Shader,
    /// The queue's order, from the Queue tab and the Browser alike (they
    /// share the pane, and the browser's enqueues are queue edits).
    Queue,
    /// The lyrics editor: the songs' lyrics it edits.
    Lyrics,
}

impl Scope {
    /// The scope of what the window shows, if it has one.
    pub fn shown(state: &State) -> Option<Scope> {
        match &state.screen {
            Screen::Lyrics(_) => return Some(Scope::Lyrics),
            Screen::Main => {}
            _ => return None,
        }
        match state.side {
            Side::Synth => Some(Scope::Synth),
            Side::Sequencer => Some(Scope::Sequencer),
            Side::Shader => Some(Scope::Shader),
            Side::Browser | Side::Queue => Some(Scope::Queue),
            Side::Transition | Side::Karaoke | Side::Mixer | Side::Themes => None,
        }
    }

    /// What is said of its items an undo or a redo finds gone.
    fn gone(self) -> &'static str {
        match self {
            Scope::Lyrics => {
                "are not loaded now (karaoke is not about the song, or is asking for them again)"
            }
            Scope::Synth | Scope::Sequencer | Scope::Shader | Scope::Queue => {
                "is no longer in the library"
            }
        }
    }
}

/// Which item a snapshot is of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    /// An instrument's patch, by its name.
    Instrument(String),
    /// An instrument's layers, by its name.
    Layers(String),
    /// A jingle, by its name.
    Jingle(String),
    /// A look, by its id.
    Look(String),
    /// The queue.
    Queue,
    /// A song's lyrics, by the song's path (what the editor edits).
    Lyrics(PathBuf),
}

impl Item {
    /// The timeline it belongs to.
    pub fn scope(&self) -> Scope {
        match self {
            Item::Instrument(_) | Item::Layers(_) => Scope::Synth,
            Item::Jingle(_) => Scope::Sequencer,
            Item::Look(_) => Scope::Shader,
            Item::Queue => Scope::Queue,
            Item::Lyrics(_) => Scope::Lyrics,
        }
    }

    /// It said, in the status line (a song by its title in `state`).
    pub fn label(&self, state: &State) -> Cow<'_, str> {
        match self {
            Item::Instrument(name) | Item::Jingle(name) | Item::Look(name) => name.into(),
            Item::Layers(name) => format!("{name}'s layers").into(),
            Item::Queue => "the queue".into(),
            Item::Lyrics(path) => format!("the lyrics of {}", shown_title(state, path)).into(),
        }
    }
}

/// One item as it was or became: what a step puts back.
#[derive(Clone, Debug, PartialEq)]
pub enum Snapshot {
    /// An instrument's patch, by the instrument's name.
    Instrument {
        /// The instrument.
        name: String,
        /// Its patch (none: a new layer's draft not made yet, or taken out:
        /// [`crate::core::book::InstrumentBook::draft`]).
        patch: Option<Arc<Patch>>,
    },
    /// An instrument's layers, by the instrument's name (none: a patch
    /// alone).
    Layers {
        /// The instrument.
        name: String,
        /// Its layers' names, in order.
        layers: Arc<Vec<String>>,
    },
    /// A jingle, by its name.
    Jingle {
        /// The jingle's name.
        name: String,
        /// It.
        jingle: Arc<Jingle>,
    },
    /// A look, by its id.
    Look {
        /// The look's id.
        id: String,
        /// It.
        look: Arc<Look>,
    },
    /// The queue: its songs in order, and the one heard then (none:
    /// nothing was heard), which tells the songs that were to come.
    Queue {
        /// The songs.
        paths: Arc<Vec<PathBuf>>,
        /// The one heard then, by its place.
        current: Option<usize>,
    },
    /// A song's lyrics as the editor holds them (their text, times and
    /// marks), by the song's path.
    Lyrics {
        /// The song.
        path: PathBuf,
        /// Its lyrics.
        lyrics: Arc<Lyrics>,
    },
}

impl Snapshot {
    /// The item it is of.
    pub fn item(&self) -> Item {
        match self {
            Snapshot::Instrument { name, .. } => Item::Instrument(name.clone()),
            Snapshot::Layers { name, .. } => Item::Layers(name.clone()),
            Snapshot::Jingle { name, .. } => Item::Jingle(name.clone()),
            Snapshot::Look { id, .. } => Item::Look(id.clone()),
            Snapshot::Queue { .. } => Item::Queue,
            Snapshot::Lyrics { path, .. } => Item::Lyrics(path.clone()),
        }
    }

    /// The item `from` named `to` now (the library renamed it).
    fn rename(&mut self, from: &Item, to: &str) {
        if self.item() != *from {
            return;
        }
        match self {
            Snapshot::Instrument { name, .. }
            | Snapshot::Layers { name, .. }
            | Snapshot::Jingle { name, .. }
            | Snapshot::Look { id: name, .. } => {
                to.clone_into(name);
            }
            Snapshot::Queue { .. } | Snapshot::Lyrics { .. } => {}
        }
    }

    /// A jingle playing the instrument `from` made to play `to`, layers
    /// naming it made to name `to` (the library renamed the instrument).
    fn rename_instrument(&mut self, from: &str, to: &str) {
        match self {
            Snapshot::Jingle { jingle, .. } if jingle.instruments().contains(&from) => {
                Arc::make_mut(jingle).rename_instrument(from, to);
            }
            Snapshot::Layers { layers, .. } if layers.iter().any(|l| l == from) => {
                for l in Arc::make_mut(layers).iter_mut().filter(|l| *l == from) {
                    to.clone_into(l);
                }
            }
            _ => {}
        }
    }
}

/// A value a book keeps ([`crate::core::book::Book`]), as the history
/// snapshots it.
pub trait Recorded: Clone + PartialEq {
    /// The item `name` as `value`.
    fn snapshot(name: &str, value: Self) -> Snapshot;
}

impl Recorded for Patch {
    fn snapshot(name: &str, value: Patch) -> Snapshot {
        Snapshot::Instrument {
            name: name.to_owned(),
            patch: Some(Arc::new(value)),
        }
    }
}

impl Recorded for Vec<String> {
    fn snapshot(name: &str, value: Vec<String>) -> Snapshot {
        Snapshot::Layers {
            name: name.to_owned(),
            layers: Arc::new(value),
        }
    }
}

impl Recorded for Jingle {
    fn snapshot(name: &str, value: Jingle) -> Snapshot {
        Snapshot::Jingle {
            name: name.to_owned(),
            jingle: Arc::new(value),
        }
    }
}

impl Recorded for Look {
    fn snapshot(id: &str, value: Look) -> Snapshot {
        Snapshot::Look {
            id: id.to_owned(),
            look: Arc::new(value),
        }
    }
}

/// What the pointer and the keys say of a gesture, as the window hears
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gesture {
    /// The pointer's main button pressed: what it edits until it is let
    /// go of (a slider's, a knob's, a note's drag) is one step.
    Press,
    /// The same pressed on a widget that holds what it pressed until it is
    /// let go of (a slider's grab, a note held in the roll or a row): undo
    /// and redo wait, as the drag would go on on what they show.
    Hold,
    /// The pointer's main button let go of.
    Release,
    /// A key pressed (or repeated): what it edits until a key is let go
    /// of is one step.
    KeyDown,
    /// A key let go of.
    KeyUp,
}

/// One item's change: what it was and what it became.
#[derive(Clone, Debug, PartialEq)]
struct Change {
    before: Snapshot,
    after: Snapshot,
}

impl Change {
    /// Whether it ends where it began.
    fn none(&self) -> bool {
        self.before == self.after
    }
}

/// `change` taken into `changes`: one of an item changed already goes on
/// from there (its first `before` kept).
fn take(changes: &mut Vec<Change>, change: Change) {
    let item = change.after.item();
    match changes.iter_mut().find(|c| c.after.item() == item) {
        Some(c) => c.after = change.after,
        None => changes.push(change),
    }
}

/// A step: the items it changed and the gesture it was made in (none: not
/// in one, nothing joins it).
#[derive(Clone, Debug, PartialEq)]
struct Step {
    changes: Vec<Change>,
    gesture: Option<u64>,
}

/// A tab's steps in order, and how many of them are done (the rest were
/// undone and may be redone).
#[derive(Clone, Debug, Default)]
struct Timeline {
    steps: VecDeque<Step>,
    done: usize,
    /// Whether the last step done may take more edits (not once it was
    /// undone or redone).
    open: bool,
}

impl Timeline {
    /// `changes` made in `gesture`: added to the last step where it is of
    /// the same gesture and open, else a step of their own; what ends
    /// where it began dropped, a step left empty with it.
    fn record(&mut self, mut changes: Vec<Change>, gesture: Option<u64>) {
        // Open: the last step is the last done.
        let joins = self.open && gesture.is_some();
        match self
            .steps
            .back_mut()
            .filter(|s| joins && s.gesture == gesture)
        {
            Some(last) => {
                changes.into_iter().for_each(|c| take(&mut last.changes, c));
                last.changes.retain(|c| !c.none());
                if last.changes.is_empty() {
                    self.steps.pop_back();
                }
            }
            None => {
                changes.retain(|c| !c.none());
                if changes.is_empty() {
                    return;
                }
                self.steps.truncate(self.done);
                self.steps.push_back(Step { changes, gesture });
            }
        }
        if self.steps.len() > BOUND {
            self.steps.pop_front();
        }
        self.done = self.steps.len();
        self.open = true;
    }

    /// Every step's changes kept where `keep` says, the steps left empty
    /// forgotten.
    fn retain(&mut self, keep: impl Fn(&Change) -> bool) {
        let mut done = self.done;
        let mut k = 0;
        self.steps.retain_mut(|step| {
            step.changes.retain(&keep);
            let kept = !step.changes.is_empty();
            if !kept && k < self.done {
                done -= 1;
            }
            k += 1;
            kept
        });
        self.done = done;
    }

    /// Every snapshot changed by `change`.
    fn each(&mut self, mut change: impl FnMut(&mut Snapshot)) {
        for c in self.steps.iter_mut().flat_map(|s| s.changes.iter_mut()) {
            change(&mut c.before);
            change(&mut c.after);
        }
    }
}

/// The player's history: a timeline per tab, the changes of the action
/// under way, the gestures going on.
#[derive(Clone, Debug, Default)]
pub struct History {
    timelines: HashMap<Scope, Timeline>,
    /// The changes the action under way made, a step once it is done.
    pending: Vec<Change>,
    /// The pointer's gesture going on.
    pointer: Option<u64>,
    /// Whether a widget holds the pointer's press ([`Gesture::Hold`]).
    holding: bool,
    /// The key's gesture going on.
    key: Option<u64>,
    /// The gestures begun, each one's id.
    gestures: u64,
}

impl History {
    /// An item changed from `before` to `after` (a book's edit): part of
    /// the step the action under way makes.
    pub(crate) fn note(&mut self, before: Snapshot, after: Snapshot) {
        take(&mut self.pending, Change { before, after });
    }

    /// A new gesture's id.
    fn begin(&mut self) -> Option<u64> {
        self.gestures += 1;
        Some(self.gestures)
    }

    /// What the window says of a gesture.
    pub fn gesture(&mut self, gesture: Gesture) {
        match gesture {
            Gesture::Press | Gesture::Hold if self.pointer.is_none() => {
                self.pointer = self.begin();
            }
            Gesture::KeyDown if self.key.is_none() => self.key = self.begin(),
            Gesture::Press | Gesture::Hold | Gesture::KeyDown => {}
            Gesture::Release => {
                self.pointer = None;
                self.holding = false;
            }
            Gesture::KeyUp => self.key = None,
        }
        self.holding |= gesture == Gesture::Hold;
    }

    /// The gesture going on (the pointer's first), if any: what the user's
    /// input is made in.
    pub fn held(&self) -> Option<u64> {
        self.pointer.or(self.key)
    }

    /// Whether a widget holds the pointer's press going on (a slider's
    /// grab, a note held): undo waits for it to be let go of, as the drag
    /// would go on on what an undo shows. A plain press (a button's click,
    /// a palette row) holds nothing.
    pub fn holding(&self) -> bool {
        self.holding
    }

    /// The action under way done, made in `gesture` (none: not the user's
    /// input, a step nothing joins): its changes one step in each scope
    /// they touched, or added to the last one of the same gesture.
    pub fn close(&mut self, gesture: Option<u64>) {
        let mut by_scope: Vec<(Scope, Vec<Change>)> = Vec::new();
        for change in std::mem::take(&mut self.pending) {
            let scope = change.after.item().scope();
            match by_scope.iter_mut().find(|(s, _)| *s == scope) {
                Some((_, changes)) => changes.push(change),
                None => by_scope.push((scope, vec![change])),
            }
        }
        for (scope, changes) in by_scope {
            let line = self.timelines.entry(scope).or_default();
            line.record(changes, gesture);
        }
    }

    /// A store's writer answered (`answered`: the library's, the looks';
    /// what it holds read again with it): an item it renamed renamed in the
    /// history (an instrument's in the jingles too, as the library rewrote
    /// them), one it deleted forgotten.
    pub(crate) fn follow(&mut self, answered: Option<&impl Written>) {
        let Some((from, to)) = answered.and_then(Written::written) else {
            return;
        };
        match (&from, to) {
            (Item::Instrument(name), Some(to)) => {
                self.instrument_renamed(name, to);
                self.renamed(&from, to);
                self.renamed(&Item::Layers(name.clone()), to);
            }
            (Item::Instrument(name), None) => {
                self.forgot(&from);
                self.forgot(&Item::Layers(name.clone()));
            }
            (_, Some(to)) => self.renamed(&from, to),
            (_, None) => self.forgot(&from),
        }
    }

    /// The item `from` named `to` now.
    fn renamed(&mut self, from: &Item, to: &str) {
        if let Some(line) = self.timelines.get_mut(&from.scope()) {
            line.each(|s| s.rename(from, to));
        }
    }

    /// The instrument `from` named `to` now, in the jingles that play it
    /// and the layers that name it.
    fn instrument_renamed(&mut self, from: &str, to: &str) {
        for scope in [Scope::Sequencer, Scope::Synth] {
            if let Some(line) = self.timelines.get_mut(&scope) {
                line.each(|s| s.rename_instrument(from, to));
            }
        }
    }

    /// The item `item` gone: its changes forgotten, a step left empty with
    /// them (another item made under its name is not it). Also the lyrics
    /// editor's Revert with nothing to undo to, so no step puts the edits
    /// back over the lyrics found again.
    pub(crate) fn forgot(&mut self, item: &Item) {
        if let Some(line) = self.timelines.get_mut(&item.scope()) {
            line.retain(|c| c.after.item() != *item);
        }
    }

    /// The last step done in `scope` undone: what to put back, the last
    /// change first; none if there is nothing to undo.
    pub fn undo(&mut self, scope: Scope) -> Option<Vec<Turn>> {
        let line = self.timelines.get_mut(&scope)?;
        line.done = line.done.checked_sub(1)?;
        line.open = false;
        let step = &line.steps[line.done];
        let turn = |c: &Change| Turn {
            to: c.before.clone(),
            from: c.after.clone(),
        };
        Some(step.changes.iter().rev().map(turn).collect())
    }

    /// The first step undone in `scope` redone: what to put back; none if
    /// there is nothing to redo.
    pub fn redo(&mut self, scope: Scope) -> Option<Vec<Turn>> {
        let line = self.timelines.get_mut(&scope)?;
        let step = line.steps.get(line.done)?;
        let turn = |c: &Change| Turn {
            to: c.after.clone(),
            from: c.before.clone(),
        };
        let after = step.changes.iter().map(turn).collect();
        line.done += 1;
        line.open = false;
        Some(after)
    }

    /// How many steps of `scope` may be undone, and how many redone.
    pub fn depth(&self, scope: Scope) -> (usize, usize) {
        (self.timelines.get(&scope)).map_or((0, 0), |l| (l.done, l.steps.len() - l.done))
    }
}

/// What an undo or a redo puts back of one item: its snapshot, and the
/// one it takes the place of (the other end of the step: the queue's tells
/// what was heard and played since).
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    /// What is put back.
    pub to: Snapshot,
    /// What it takes the place of.
    pub from: Snapshot,
}

/// A store's writer's answer, as the history follows it: the item a job
/// that went well renamed (to its new name) or deleted (none).
pub(crate) trait Written {
    /// The item renamed or deleted, and its new name (none: deleted); none
    /// for any other job, or one that failed.
    fn written(&self) -> Option<(Item, Option<&str>)>;
}

impl Written for Answered {
    fn written(&self) -> Option<(Item, Option<&str>)> {
        let Answered { job, done: Ok(()) } = self else {
            return None;
        };
        Some(match job {
            LibraryJob::Instrument(ItemJob::Rename { from, to }) => {
                (Item::Instrument(from.clone()), Some(to))
            }
            LibraryJob::Jingle(ItemJob::Rename { from, to }) => {
                (Item::Jingle(from.clone()), Some(to))
            }
            LibraryJob::Instrument(ItemJob::Delete { name }) => {
                (Item::Instrument(name.clone()), None)
            }
            LibraryJob::Jingle(ItemJob::Delete { name }) => (Item::Jingle(name.clone()), None),
            _ => return None,
        })
    }
}

impl Written for LookAnswered {
    fn written(&self) -> Option<(Item, Option<&str>)> {
        match self {
            LookAnswered {
                job: LookJob::Delete(id),
                done: Ok(()),
            } => Some((Item::Look(id.clone()), None)),
            _ => None,
        }
    }
}

/// `turn`'s snapshot put back as its item's draft (not recorded), then
/// shown by its tab; whether its item is still there (one gone is passed
/// over). The queue's is laid over the queue as it plays now and asked of
/// the engine (`fx`: its command, [`queue::put_back`]); a song's lyrics are
/// put back by the editor, on their song, and written
/// ([`lyric_edit::put_back`]: gone where karaoke is no longer about the
/// song).
pub fn restore(state: &mut State, turn: &Turn, fx: &mut Vec<Effect>) -> bool {
    match (&turn.to, &turn.from) {
        // A new layer's draft taken out again, or made again.
        (Snapshot::Instrument { name, patch: None }, _) => {
            state.patches.take_draft(name);
        }
        (
            Snapshot::Instrument {
                name,
                patch: Some(patch),
            },
            Snapshot::Instrument { patch: None, .. },
        ) => {
            state.patches.put_draft(name, **patch);
        }
        (
            Snapshot::Instrument {
                name,
                patch: Some(patch),
            },
            _,
        ) => {
            if state.patches.get(name).is_none() {
                return false;
            }
            state.patches.put(name, **patch);
            synth_tab::reveal(state, name);
        }
        (Snapshot::Layers { name, layers }, _) => {
            let Some(was) = state.layers.get(name).cloned() else {
                return false;
            };
            state.layers.put(name, Vec::clone(layers));
            synth_tab::reveal_layers(state, name, &was);
        }
        (Snapshot::Jingle { name, jingle }, _) => {
            let Some(was) = state.jingles.get(name).cloned() else {
                return false;
            };
            state.jingles.put(name, Jingle::clone(jingle));
            sequencer::reveal(state, name, &was);
        }
        (Snapshot::Look { id, look }, _) => {
            let Some(was) = state.looks.get(id).cloned() else {
                return false;
            };
            state.looks.put(id, Look::clone(look));
            shader_tab::reveal(state, id, &was);
        }
        (Snapshot::Queue { paths, current }, from) => {
            let from = match from {
                Snapshot::Queue { paths, current } => Some((&paths[..], *current)),
                _ => None,
            };
            let (from, from_at) = from.unwrap_or((&[], None));
            queue::put_back(state, (paths, *current), (from, from_at), fx);
        }
        (Snapshot::Lyrics { path, lyrics }, Snapshot::Lyrics { lyrics: from, .. }) => {
            return lyric_edit::put_back(state, path, (lyrics, from), fx);
        }
        (Snapshot::Lyrics { .. }, _) => unreachable!("a step's two ends are of one item"),
    }
    true
}
/// `Op::Undo`: the last step on the tab shown undone ([`step`]).
pub(crate) fn undo(state: &mut State, fx: &mut Vec<Effect>) {
    step(state, true, fx);
}

/// `Op::Redo`: the last step undone on the tab shown redone ([`step`]).
pub(crate) fn redo(state: &mut State, fx: &mut Vec<Effect>) {
    step(state, false, fx);
}

/// The last step on the tab shown undone (`back`), or the last one undone
/// redone: each item it changed put back and shown ([`restore`]); said
/// what was, and where nothing could be.
fn step(state: &mut State, back: bool, fx: &mut Vec<Effect>) {
    let what = if back { "undo" } else { "redo" };
    let Some(scope) = Scope::shown(state) else {
        let why =
            "the Synth, Sequencer and Shader tabs, the queue and the lyrics editor keep a history";
        state.info(format!("Nothing to {what} here: {why}"));
        return;
    };
    if state.history.holding() {
        state.info(format!("Let go first, then {what}"));
        return;
    }
    let turns = match back {
        true => state.history.undo(scope),
        false => state.history.redo(scope),
    };
    let Some(turns) = turns else {
        state.info(format!("Nothing to {what}"));
        return;
    };
    let (mut done, mut gone) = (Vec::new(), Vec::new());
    for turn in &turns {
        let label = turn.to.item().label(state).into_owned();
        match restore(state, turn, fx) {
            true => done.push(label),
            false => gone.push(label),
        }
    }
    let verb = if back { "Undone" } else { "Redone" };
    let gone_said = format!("{} {}", gone.join(", "), scope.gone());
    let said = match (done.is_empty(), gone.is_empty()) {
        (_, true) => format!("{verb}: {}", done.join(", ")),
        (true, false) => gone_said,
        (false, false) => format!("{verb}: {} ({gone_said})", done.join(", ")),
    };
    state.info(said);
}

#[cfg(test)]
mod tests;
