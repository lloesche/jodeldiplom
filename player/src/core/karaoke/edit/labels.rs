//! Inspect's label lane: what else is heard over a stretch of the song (a
//! breath, backing vocals, a shout: [`LabelKind`]), marked by hand for the
//! dataset the audits make ([`crate::work::lyrics::edits::record`]).
//!
//! - Labels may overlap: the lane stacks them in rows of its own, each in
//!   the first row free over its span ([`stack`]), as many as needed.
//! - The kind a drag places is picked from the lane's palette or with the
//!   number keys (`1` the first, `0` the tenth: [`LabelKind::ALL`]). A
//!   press on the lane off every label, dragged across, places one; a press
//!   on a label's edge resizes it, on its body moves it, and selects it
//!   (one thing selected at a time, a word or a label:
//!   [`crate::core::lyric_edit::Selected`]). `delete` (or a right-click on
//!   it) takes it out. A label held is Edit Mode's [`super::Doing`], as a
//!   word held is: nothing else is done meanwhile.
//! - Every change passes through [`changed`]: a step of the song's
//!   history, among its words' (undo and redo put the labels back:
//!   [`put_back`]); a drag is one step once let go of.
//! - What they are is known once read with the song's takes, or as the
//!   write of them still in flight has them; until then nothing but an
//!   undo puts any in place, and a save keeps the record's
//!   ([`Labels::written`]).

use std::path::Path;
use std::sync::Arc;

pub use crate::work::lyrics::edits::record::{Label, LabelKind};

use super::{edit_mode, edit_mut, on_its_song, Doing, Holding, State};
use crate::core::history::Snapshot;
use crate::core::lyric_edit::Selected;

/// The shortest a label is placed, in seconds: a press let go of without a
/// drag places none.
pub const SHORTEST: f64 = 0.05;

/// The labels of the song Edit Mode is on.
#[derive(Clone, Debug, PartialEq)]
pub struct Labels {
    /// The labels as edited, in the order they were placed; none while
    /// they are not known (not read, nothing put back).
    list: Option<Vec<Label>>,
    /// As the song's record holds them (last saved, or read); none while
    /// that is not known.
    saved: Option<Vec<Label>>,
    /// The kind a drag across the lane places.
    pub kind: LabelKind,
    /// The labels as the history's last step left them: the next step's
    /// start shares them while they are the same.
    noted: Option<Arc<Vec<Label>>>,
}

impl Default for Labels {
    fn default() -> Labels {
        Labels {
            list: None,
            saved: None,
            kind: LabelKind::ALL[0],
            noted: None,
        }
    }
}

/// What of a label the pointer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grip {
    /// Its start: it is made longer or shorter there.
    Start,
    /// Its end.
    End,
    /// Its body: it moves.
    Body,
}

/// A label held by the pointer ([`super::Holding::Label`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    /// Its place among the labels.
    label: usize,
    /// What of it.
    grip: Grip,
    /// When the press was, seconds into the song.
    at: f64,
    /// The label as the press found it (one being placed: none long, at
    /// the press).
    from: Label,
    /// The labels as the press found them (one being placed: without it).
    before: Vec<Label>,
}

impl Labels {
    /// Labels known to be `labels`, as the record holds them (a write of
    /// them in flight).
    pub(crate) fn known(labels: Vec<Label>) -> Labels {
        Labels {
            saved: Some(labels.clone()),
            list: Some(labels),
            ..Labels::default()
        }
    }

    /// Labels whose write failed: `labels`, not saved (what the record
    /// holds known once read).
    pub(crate) fn failed(labels: Vec<Label>) -> Labels {
        Labels {
            list: Some(labels),
            ..Labels::default()
        }
    }

    /// The record's labels read (`None`: it cannot be read now): what was
    /// not known yet (those in flight, failed or put back stay; so does the
    /// kind picked).
    pub(crate) fn read(&mut self, labels: Option<Vec<Label>>) {
        if self.saved.is_none() {
            self.saved.clone_from(&labels);
        }
        if self.list.is_none() {
            self.list = labels;
        }
    }

    /// The labels as edited (none while not known).
    pub fn list(&self) -> &[Label] {
        self.list.as_deref().unwrap_or_default()
    }

    /// Whether they are known (else nothing changes them).
    pub fn editable(&self) -> bool {
        self.list.is_some()
    }

    /// Whether they differ from the record's (known, and the record's not
    /// known: put back, or a write of them failed).
    pub fn unsaved(&self) -> bool {
        match (&self.list, &self.saved) {
            (Some(list), Some(saved)) => list != saved,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// What a save writes of them: as they are, where known.
    pub fn written(&self) -> Option<Vec<Label>> {
        self.list.clone()
    }

    /// They are written now (the record's, once it answers).
    pub(crate) fn saved_now(&mut self) {
        self.saved.clone_from(&self.list);
    }

    /// Their write failed: not saved, what the record holds not known.
    pub(crate) fn write_failed(&mut self) {
        if self.list.is_some() {
            self.saved = None;
        }
    }

    /// The label at `time` in the lane's row `row` ([`stack`]), `slack`
    /// seconds round it taking it too: the one whose span is nearest.
    fn at(&self, time: f64, row: usize, slack: f64) -> Option<usize> {
        let list = self.list();
        let (rows, _) = stack(list);
        (0..list.len())
            .filter(|&k| rows[k] == row)
            .filter(|&k| time >= list[k].start - slack && time <= list[k].end + slack)
            .min_by(|&a, &b| {
                let off = |k: usize| (list[k].start - time).max(time - list[k].end).max(0.0);
                off(a).total_cmp(&off(b))
            })
    }
}

/// The lane's row of each of `labels` (in their order) and how many rows
/// there are: each, in the order they start, in the first row free over its
/// span (none there ending after it starts), a new row where none is.
pub fn stack(labels: &[Label]) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_by(|&a, &b| labels[a].start.total_cmp(&labels[b].start));
    let mut ends: Vec<f64> = Vec::new();
    let mut rows = vec![0; labels.len()];
    for k in order {
        let l = labels[k];
        let row = match ends.iter().position(|&end| end <= l.start) {
            Some(free) => free,
            None => {
                ends.push(f64::NEG_INFINITY);
                ends.len() - 1
            }
        };
        ends[row] = l.end;
        rows[k] = row;
    }
    (rows, ends.len())
}

/// What is done on the label lane ([`super::EditAct::Label`]).
#[derive(Clone, Debug, PartialEq)]
pub enum LabelAct {
    /// The kind a drag places from now on.
    Kind(LabelKind),
    /// A press at `time` (seconds into the song) on the lane's row `row`,
    /// `slack` seconds taking a label's edge: a label there selected and
    /// held (by its edge or its body), else one placed there.
    Press {
        /// When, under the pointer.
        time: f64,
        /// The lane's row.
        row: usize,
        /// How near an edge takes it, seconds.
        slack: f64,
    },
    /// The pointer holding a label at `time` now (let go of: Edit Mode's
    /// [`super::EditAct::Drop`]).
    Drag(f64),
    /// A right-click at `time` on the row `row`: the label there taken out.
    Remove {
        /// When, under the pointer.
        time: f64,
        /// The lane's row.
        row: usize,
    },
}

/// Carries out `what` on the label lane (Edit Mode's gates passed: no
/// take shown in the draft's place).
pub(super) fn act(state: &mut State, what: LabelAct) {
    match what {
        LabelAct::Kind(kind) => {
            if let Some(e) = edit_mut(state) {
                e.labels.kind = kind;
            }
        }
        LabelAct::Press { time, row, slack } => press(state, time, row, slack),
        LabelAct::Drag(time) => drag(state, time),
        LabelAct::Remove { time, row } => {
            let at = idle(state).and_then(|e| e.labels.at(time, row, 0.0));
            remove(state, at);
        }
    }
}

/// Edit Mode on its song, doing nothing else, its labels known.
fn idle(state: &State) -> Option<&super::EditMode> {
    edit_mode(state)
        .filter(|e| matches!(e.doing, Doing::Idle) && e.labels.editable() && on_its_song(state))
}

/// A press at `time` on the row `row`: the label there held by its edge
/// within `slack` (its start, else its end) or its body, and selected;
/// else a label of the kind picked placed from there.
fn press(state: &mut State, time: f64, row: usize, slack: f64) {
    if !time.is_finite() || idle(state).is_none() {
        return;
    }
    let Some(e) = edit_mut(state) else {
        return;
    };
    let found = e.labels.at(time, row, slack);
    let kind = e.labels.kind;
    let Some(list) = e.labels.list.as_mut() else {
        return;
    };
    let before = list.clone();
    let (label, grip) = match found {
        Some(k) => {
            let l = list[k];
            let edge = slack.min((l.end - l.start) / 3.0);
            let grip = if (time - l.start).abs() <= edge {
                Grip::Start
            } else if (time - l.end).abs() <= edge {
                Grip::End
            } else {
                Grip::Body
            };
            (k, grip)
        }
        None => {
            let at = time.max(0.0);
            list.push(Label {
                kind,
                start: at,
                end: at,
            });
            (list.len() - 1, Grip::End)
        }
    };
    e.editor.selected = Some(Selected::Label(label));
    e.doing = Doing::Held(Holding::Label(Held {
        label,
        grip,
        at: time,
        from: list[label],
        before,
    }));
}

/// The label held, the pointer at `time` now: its edge there (a label
/// being placed reaching from its press to there, either way), or its body
/// moved by as much as the pointer moved, never before the song's start.
fn drag(state: &mut State, time: f64) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let (Doing::Held(Holding::Label(held)), Some(list)) = (&e.doing, e.labels.list.as_mut()) else {
        return;
    };
    if !time.is_finite() {
        return;
    }
    let time = time.max(0.0);
    let from = held.from;
    let placing = held.label == held.before.len();
    let label = &mut list[held.label];
    match held.grip {
        _ if placing => (label.start, label.end) = (from.start.min(time), from.start.max(time)),
        Grip::Start => label.start = time.min(from.end - SHORTEST),
        Grip::End => label.end = time.max(from.start + SHORTEST),
        Grip::Body => {
            let by = (time - held.at).max(-from.start);
            (label.start, label.end) = (from.start + by, from.end + by);
        }
    }
}

/// The label held let go of: a change once it moved (one placed shorter
/// than [`SHORTEST`] taken back, nothing changed).
pub(super) fn drop_held(state: &mut State) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let held = match std::mem::take(&mut e.doing) {
        Doing::Held(Holding::Label(held)) => held,
        other => {
            e.doing = other;
            return;
        }
    };
    let Some(list) = e.labels.list.as_mut() else {
        return;
    };
    let placing = held.label == held.before.len();
    if placing && list[held.label].end - list[held.label].start < SHORTEST {
        list.pop();
        e.editor.selected = None;
        return;
    }
    if *list != held.before {
        changed(state, held.before);
    }
}

/// The label at `at` taken out, a change (the selection with it, where it
/// was a label).
pub(super) fn remove(state: &mut State, at: Option<usize>) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let Some(list) = e.labels.list.as_mut() else {
        return;
    };
    let Some(k) = at.filter(|&k| k < list.len()) else {
        return;
    };
    let before = list.clone();
    list.remove(k);
    if matches!(e.editor.selected, Some(Selected::Label(_))) {
        e.editor.selected = None;
    }
    changed(state, before);
}

/// The labels changed from `before` (placed, moved, made longer or
/// shorter, taken out, Discard): the one place each change of them passes
/// through, noted in the history as the words' are.
pub(super) fn changed(state: &mut State, before: Vec<Label>) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let before = match e.labels.noted.take() {
        Some(noted) if *noted == before => noted,
        _ => Arc::new(before),
    };
    let after = Arc::new(e.labels.list().to_vec());
    e.labels.noted = Some(Arc::clone(&after));
    let path = e.editor.path.clone();
    let snapshot = |labels| Snapshot::Labels {
        path: path.clone(),
        labels,
    };
    state.history.note(snapshot(before), snapshot(after));
}

/// The labels put back as they were saved (Discard): a change, where they
/// differ.
pub(super) fn discard(state: &mut State) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    if !e.labels.unsaved() {
        return;
    }
    let saved = e.labels.saved.clone();
    let before = std::mem::replace(&mut e.labels.list, saved).unwrap_or_default();
    changed(state, before);
}

/// An undo or a redo ([`crate::core::history::restore`]): `labels` put
/// back as the song at `path`'s, not saved, no label selected (known from
/// then on, read or not). Only in Edit Mode on that song: whether they
/// were put back.
pub(crate) fn put_back(state: &mut State, path: &Path, labels: &Arc<Vec<Label>>) -> bool {
    let Some(e) = edit_mut(state).filter(|e| e.editor.path == path) else {
        return false;
    };
    e.labels.list = Some(Vec::clone(labels));
    e.labels.noted = Some(Arc::clone(labels));
    if matches!(e.editor.selected, Some(Selected::Label(_))) {
        e.editor.selected = None;
    }
    if matches!(e.doing, Doing::Held(Holding::Label(_))) {
        e.doing = Doing::Idle;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label(start: f64, end: f64) -> Label {
        Label {
            kind: LabelKind::Breath,
            start,
            end,
        }
    }

    /// Each label goes into the first row free over its span: overlapping
    /// ones apart, one that starts as another ends beside it, as many rows
    /// as the most that overlap at once.
    #[test]
    fn overlapping_labels_stack_into_the_first_free_row() {
        let labels = [
            label(1.0, 3.0),
            label(2.0, 4.0),
            label(3.0, 5.0),
            label(2.5, 3.5),
            label(6.0, 7.0),
        ];
        let (rows, count) = stack(&labels);
        assert_eq!(rows, [0, 1, 0, 2, 0]);
        assert_eq!(count, 3);
        assert_eq!(stack(&[]), (vec![], 0));
    }

    /// What is not known yet is taken from the record's read; what is
    /// known (in flight, failed, put back) and the kind picked stay.
    #[test]
    fn a_read_fills_only_what_is_not_known() {
        let (a, b) = (vec![label(1.0, 2.0)], vec![label(3.0, 4.0)]);
        let mut unknown = Labels {
            kind: LabelKind::Spoken,
            ..Labels::default()
        };
        assert!(!unknown.editable() && !unknown.unsaved());
        unknown.read(Some(a.clone()));
        assert_eq!((unknown.list(), unknown.kind), (&a[..], LabelKind::Spoken));
        assert!(!unknown.unsaved());
        let mut flying = Labels::known(b.clone());
        flying.read(Some(a.clone()));
        assert_eq!(flying.list(), &b[..]);
        assert!(!flying.unsaved());
        let mut failed = Labels::failed(b.clone());
        assert!(failed.unsaved());
        failed.read(Some(a));
        assert_eq!(failed.list(), &b[..]);
        assert!(failed.unsaved());
        let mut unreadable = Labels::default();
        unreadable.read(None);
        assert!(!unreadable.editable());
    }
}
