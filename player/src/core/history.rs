//! Undo and redo: one history for the whole player, a timeline per tab
//! ([`Scope`]), each step a snapshot of what it changed, before and after
//! ([`Snapshot`]).
//!
//! - What is edited is recorded where it is kept, not by the tabs: the
//!   books' edits ([`crate::core::book::Book::edit`], `set`, `discard`,
//!   `revert`) note each change, and the changes of one action become one
//!   step once it is done ([`History::close`]).
//! - A gesture is one step: a press of the pointer until it is let go of,
//!   a key until it is let go of (a held key's repeats); edits of the same
//!   item within [`MERGE_MS`] in no gesture are one too ([`Gesture`]).
//! - Linear: an edit after an undo drops what could be redone. Saving
//!   changes nothing recorded (what is unsaved is a comparison with what
//!   is kept). At most [`BOUND`] steps a tab.
//! - Undo and redo put the snapshots back ([`restore`]): the item selected
//!   so the change shows, the book's revision carrying it to what plays
//!   it. A tab with no scope says so.
//!
//! A tab's scope is one [`Scope`] and its items one [`Snapshot`] variant;
//! the rest is the same for all of them.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use jodel_synth::Patch;

use super::{sequencer, synth_tab, Screen, Side, State};
use crate::jingle::Jingle;

/// The steps a timeline keeps at most: older ones are forgotten.
pub const BOUND: usize = 200;

/// Edits of the same item this close together (in milliseconds), in no
/// gesture, are one step: a key's repeats where no release is heard.
pub const MERGE_MS: u64 = 400;

/// Which timeline a step belongs to: the tab it was made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    /// The Synth tab: the instruments' patches.
    Synth,
    /// The Sequencer tab: the jingles.
    Sequencer,
}

impl Scope {
    /// The scope of what the window shows, if it has one.
    pub fn shown(state: &State) -> Option<Scope> {
        if state.screen != Screen::Main {
            return None;
        }
        match state.side {
            Side::Synth => Some(Scope::Synth),
            Side::Sequencer => Some(Scope::Sequencer),
            Side::Browser
            | Side::Queue
            | Side::Transition
            | Side::Karaoke
            | Side::Mixer
            | Side::Themes
            | Side::Shader => None,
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
        /// Its patch.
        patch: Arc<Patch>,
    },
    /// A jingle, by its name.
    Jingle {
        /// The jingle's name.
        name: String,
        /// It.
        jingle: Arc<Jingle>,
    },
}

impl Snapshot {
    /// The timeline it belongs to.
    pub fn scope(&self) -> Scope {
        match self {
            Snapshot::Instrument { .. } => Scope::Synth,
            Snapshot::Jingle { .. } => Scope::Sequencer,
        }
    }

    /// The item's name.
    pub fn name(&self) -> &str {
        match self {
            Snapshot::Instrument { name, .. } | Snapshot::Jingle { name, .. } => name,
        }
    }

    /// Whether it is of the same item as `other`.
    fn same_item(&self, other: &Snapshot) -> bool {
        self.scope() == other.scope() && self.name() == other.name()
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
            patch: Arc::new(value),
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

/// What the pointer and the keys say of a gesture, as the window hears
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gesture {
    /// A button of the pointer pressed: what it edits until it is let go
    /// of (a slider's, a knob's, a note's drag) is one step.
    Press,
    /// The pointer's button let go of.
    Release,
    /// A key let go of: what it edited since it was pressed (its repeats)
    /// was one step.
    KeyUp,
}

/// One item's change: what it was and what it became.
#[derive(Clone, Debug, PartialEq)]
struct Change {
    before: Snapshot,
    after: Snapshot,
}

/// `change` taken into `changes`: one of an item changed already goes on
/// from there (its first `before` kept).
fn take(changes: &mut Vec<Change>, change: Change) {
    match changes
        .iter_mut()
        .find(|c| c.after.same_item(&change.after))
    {
        Some(c) => c.after = change.after,
        None => changes.push(change),
    }
}

/// A step: the items it changed, the gesture it was made in, when it was
/// last added to.
#[derive(Clone, Debug, PartialEq)]
struct Step {
    changes: Vec<Change>,
    gesture: Option<u64>,
    at_ms: u64,
}

impl Step {
    /// Whether `changes`, made in `gesture` at `now_ms`, go into it: the
    /// same gesture, or none and the same items soon after.
    fn takes(&self, changes: &[Change], gesture: Option<u64>, now_ms: u64) -> bool {
        match gesture {
            Some(_) => self.gesture == gesture,
            None => {
                self.gesture.is_none()
                    && now_ms.saturating_sub(self.at_ms) <= MERGE_MS
                    && changes.len() == self.changes.len()
                    && (changes.iter())
                        .all(|c| self.changes.iter().any(|s| s.after.same_item(&c.after)))
            }
        }
    }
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

/// The player's history: a timeline per tab, the changes of the action
/// under way, the gestures going on.
#[derive(Clone, Debug, Default)]
pub struct History {
    timelines: HashMap<Scope, Timeline>,
    /// The changes the action under way made, a step once it is done.
    pending: Vec<Change>,
    /// The pointer's gesture going on.
    pointer: Option<u64>,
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
            Gesture::Press if self.pointer.is_none() => self.pointer = self.begin(),
            Gesture::Press => {}
            Gesture::Release => self.pointer = None,
            Gesture::KeyUp => self.key = None,
        }
    }

    /// A key pressed: a gesture of its own until a key is let go of, where
    /// none is going on.
    pub fn key_down(&mut self) {
        if self.pointer.is_none() && self.key.is_none() {
            self.key = self.begin();
        }
    }

    /// The action under way done (at `now_ms`): its changes one step in
    /// each scope they touched, or added to the last one where it is of
    /// the same gesture (or of no gesture, the same items and soon after).
    pub fn close(&mut self, now_ms: u64) {
        if self.pending.is_empty() {
            return;
        }
        let gesture = self.pointer.or(self.key);
        let mut by_scope: Vec<(Scope, Vec<Change>)> = Vec::new();
        for change in std::mem::take(&mut self.pending) {
            let scope = change.after.scope();
            match by_scope.iter_mut().find(|(s, _)| *s == scope) {
                Some((_, changes)) => changes.push(change),
                None => by_scope.push((scope, vec![change])),
            }
        }
        for (scope, changes) in by_scope {
            let line = self.timelines.entry(scope).or_default();
            line.steps.truncate(line.done);
            match line.steps.back_mut() {
                Some(last) if line.open && last.takes(&changes, gesture, now_ms) => {
                    for change in changes {
                        take(&mut last.changes, change);
                    }
                    last.at_ms = now_ms;
                }
                _ => line.steps.push_back(Step {
                    changes,
                    gesture,
                    at_ms: now_ms,
                }),
            }
            if line.steps.len() > BOUND {
                line.steps.pop_front();
            }
            line.done = line.steps.len();
            line.open = true;
        }
    }

    /// The last step done in `scope` undone: what to put back, the last
    /// change first; none if there is nothing to undo.
    pub fn undo(&mut self, scope: Scope) -> Option<Vec<Snapshot>> {
        let line = self.timelines.get_mut(&scope)?;
        line.done = line.done.checked_sub(1)?;
        line.open = false;
        let step = &line.steps[line.done];
        Some(
            step.changes
                .iter()
                .rev()
                .map(|c| c.before.clone())
                .collect(),
        )
    }

    /// The first step undone in `scope` redone: what to put back; none if
    /// there is nothing to redo.
    pub fn redo(&mut self, scope: Scope) -> Option<Vec<Snapshot>> {
        let line = self.timelines.get_mut(&scope)?;
        let step = line.steps.get(line.done)?;
        let after = step.changes.iter().map(|c| c.after.clone()).collect();
        line.done += 1;
        line.open = false;
        Some(after)
    }

    /// How many steps of `scope` may be undone, and how many redone.
    pub fn depth(&self, scope: Scope) -> (usize, usize) {
        self.timelines
            .get(&scope)
            .map_or((0, 0), |l| (l.done, l.steps.len() - l.done))
    }
}

/// `snapshot` put back as its item's draft (not recorded), the item
/// selected so the change shows: an instrument's patch as the layer of
/// the instrument selected that it is, else as the instrument selected.
/// The book's revision carries it to what plays it.
pub fn restore(state: &mut State, snapshot: &Snapshot) {
    match snapshot {
        Snapshot::Instrument { name, patch } => {
            state.patches.put(name, **patch);
            let layers = synth_tab::patches(state);
            match layers.iter().position(|(n, _)| n == name) {
                Some(k) => state.synth.layer = k,
                None => synth_tab::select(state, name),
            }
        }
        Snapshot::Jingle { name, jingle } => {
            state.jingles.put(name, Jingle::clone(jingle));
            sequencer::select(state, name);
        }
    }
}

/// `Op::Undo`: the last step on the tab shown undone ([`step`]).
pub(crate) fn undo(state: &mut State) {
    step(state, true);
}

/// `Op::Redo`: the last step undone on the tab shown redone ([`step`]).
pub(crate) fn redo(state: &mut State) {
    step(state, false);
}

/// The last step on the tab shown undone (`back`), or the last one undone
/// redone: each item it changed put back and selected ([`restore`]); said
/// where there is nothing to, or no history.
fn step(state: &mut State, back: bool) {
    let what = if back { "undo" } else { "redo" };
    let Some(scope) = Scope::shown(state) else {
        state.info(format!(
            "Nothing to {what} here: the Synth and Sequencer tabs keep a history"
        ));
        return;
    };
    let snapshots = match back {
        true => state.history.undo(scope),
        false => state.history.redo(scope),
    };
    let Some(snapshots) = snapshots else {
        state.info(format!("Nothing to {what}"));
        return;
    };
    for snapshot in &snapshots {
        restore(state, snapshot);
    }
    let names: Vec<&str> = snapshots.iter().map(Snapshot::name).collect();
    let done = if back { "Undone" } else { "Redone" };
    state.info(format!("{done}: {}", names.join(", ")));
}

#[cfg(test)]
mod tests;
