//! Edit Mode's labels: what else is heard over a stretch of the song (a
//! breath, backing vocals, a shout: [`LabelKind`]), marked by hand for the
//! dataset the audits make ([`crate::work::lyrics::edits::record`]). They
//! lie in the pill box under the words, on the words' time map, so their
//! edges are set against the words' by eye.
//!
//! - **Rows** ([`stack`]): labels may overlap, of any kind. Those the song
//!   was read with (in the order they start) lie wherever they fit, each in
//!   the first row where it overlaps none before it, compactly. Each placed
//!   since, in the order placed, lies in the row under the lowest of the
//!   older ones it overlaps (the top row where it overlaps none), so it is
//!   always below every older label it overlaps: moved across one it drops
//!   under it, and back up once clear; an older one never moves for it.
//! - **Placed** from the palette: its kind dragged onto the pill box and
//!   let go of there ([`LabelAct::Place`]: [`DEFAULT`] long, from there),
//!   or the kind picked (the palette, or the number keys:
//!   `1` the first, `0` the tenth) placed by a press on the label band off
//!   every label, dragged across.
//! - **Held** as a word's pill is ([`LabelAct::Press`]): by an edge it is
//!   made longer or shorter, by its body it moves, each by as far as the
//!   pointer goes from the press, and it is selected (one
//!   thing selected at a time, a word or a label:
//!   [`crate::core::lyric_edit::Selected`]); `delete` takes the one selected
//!   out. A label held is Edit Mode's [`super::Doing`], as a word held is:
//!   nothing else is done meanwhile. A right-click on one hears its stretch
//!   ([`super::EditAct::Listen`]).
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
use crate::core::lyric_edit::{Part, Selected};

/// The shortest a label is, in seconds: a press let go of without a drag
/// places none, and an edge stops this far from the other.
pub const SHORTEST: f64 = 0.05;

/// How long a label dropped from the palette is, in seconds.
pub const DEFAULT: f64 = 1.0;

/// The labels of the song Edit Mode is on.
#[derive(Clone, Debug, PartialEq)]
pub struct Labels {
    /// The labels as edited, in the order they were placed; none while
    /// they are not known (not read, nothing put back).
    list: Option<Vec<Label>>,
    /// As the song's record holds them (last saved, or read), in the order
    /// they start; none while that is not known.
    saved: Option<Vec<Label>>,
    /// How many of the labels, the first of the list, the song was read
    /// with (or known with): those [`stack`] lays out compactly.
    base: usize,
    /// The kind a drag across the label band places.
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
            base: 0,
            kind: LabelKind::ALL[0],
            noted: None,
        }
    }
}

/// A label held by the pointer ([`super::Holding::Label`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    /// Its place among the labels.
    label: usize,
    /// What of it, as a word's pill is held.
    part: Part,
    /// When the press was, seconds into the song.
    at: f64,
    /// The label as the press found it (one being placed: none long, at
    /// the press).
    from: Label,
    /// The labels as the press found them (one being placed: without it).
    before: Vec<Label>,
}

impl Held {
    /// Its place among the labels.
    pub fn label(&self) -> usize {
        self.label
    }
}

impl Labels {
    /// Labels known to be `labels`, as the record holds them (a write of
    /// them in flight).
    pub(crate) fn known(labels: Vec<Label>) -> Labels {
        let labels = by_start(labels);
        Labels {
            saved: Some(labels.clone()),
            base: labels.len(),
            list: Some(labels),
            ..Labels::default()
        }
    }

    /// Labels whose write failed: `labels`, not saved (what the record
    /// holds known once read).
    pub(crate) fn failed(labels: Vec<Label>) -> Labels {
        Labels {
            base: labels.len(),
            list: Some(by_start(labels)),
            ..Labels::default()
        }
    }

    /// The record's labels read (`None`: it cannot be read now): what was
    /// not known yet (those in flight, failed or put back stay; so does the
    /// kind picked).
    pub(crate) fn read(&mut self, labels: Option<Vec<Label>>) {
        let labels = labels.map(by_start);
        if self.saved.is_none() {
            self.saved.clone_from(&labels);
        }
        if self.list.is_none() {
            self.base = labels.as_ref().map_or(0, Vec::len);
            self.list = labels;
        }
    }

    /// The labels as edited (none while not known).
    pub fn list(&self) -> &[Label] {
        self.list.as_deref().unwrap_or_default()
    }

    /// How many of them, the first of the list, the song was read with:
    /// the rest were placed since ([`stack`]).
    pub fn base(&self) -> usize {
        self.base
    }

    /// Whether they are known (else nothing changes them).
    pub fn editable(&self) -> bool {
        self.list.is_some()
    }

    /// Whether they differ from the record's (known, and the record's not
    /// known: put back, or a write of them failed); the order they were
    /// placed in is no difference.
    pub fn unsaved(&self) -> bool {
        match (&self.list, &self.saved) {
            (Some(list), Some(saved)) => by_start(list.clone()) != *saved,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// What a save writes of them: as they are, where known, in the order
    /// they start (the order placed is the editing's alone, never the
    /// record's).
    pub fn written(&self) -> Option<Vec<Label>> {
        self.list.clone().map(by_start)
    }

    /// They are written now (the record's, once it answers).
    pub(crate) fn saved_now(&mut self) {
        self.saved = self.written();
    }

    /// Their write failed: not saved, what the record holds not known.
    pub(crate) fn write_failed(&mut self) {
        if self.list.is_some() {
            self.saved = None;
        }
    }
}

/// `labels` in the order they start (then end, then by kind): as a song's
/// are read and written. Read so, they stack compactly ([`stack`]); from
/// then on the list keeps the order they were placed in.
fn by_start(mut labels: Vec<Label>) -> Vec<Label> {
    let kind = |l: &Label| LabelKind::ALL.iter().position(|&k| k == l.kind);
    labels.sort_by(|a, b| {
        (a.start.total_cmp(&b.start))
            .then(a.end.total_cmp(&b.end))
            .then(kind(a).cmp(&kind(b)))
    });
    labels
}

/// A label kind as Edit Mode names it, short (its palette, its labels).
pub fn kind_name(kind: LabelKind) -> &'static str {
    match kind {
        LabelKind::Breath => "Breath",
        LabelKind::BackingVocals => "Backing",
        LabelKind::ExtraSinging => "Extra singing",
        LabelKind::Vocalise => "Vocalise",
        LabelKind::Spoken => "Spoken",
        LabelKind::ShoutOrLaugh => "Shout, laugh",
        LabelKind::TwoLeadVoices => "Two leads",
        LabelKind::HeavyEffect => "Heavy effect",
        LabelKind::Unclear => "Unclear",
        LabelKind::VoiceLikeInstrument => "Instrument",
    }
}

/// The label band's rows ([`stack`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    /// The row of each label, in the labels' order (0 the top).
    pub of: Vec<usize>,
    /// How many rows there are.
    pub count: usize,
}

/// The label band's rows of `labels`, the first `base` of them those the
/// song was read with (in the order they start), the rest placed since (in
/// the order placed): each read one in the first row where it overlaps none
/// before it (wherever it fits); each placed since in the row under the
/// lowest of the older ones it overlaps, the top row where it overlaps
/// none, so it is always below every older label it overlaps and an older
/// one never moves for it.
pub fn stack(labels: &[Label], base: usize) -> Rows {
    let mut rows = Rows::default();
    for (k, l) in labels.iter().enumerate() {
        let over = (labels[..k].iter().zip(&rows.of))
            .filter(|(o, _)| o.start < l.end && l.start < o.end)
            .map(|(_, &r)| r);
        let row = if k < base {
            let taken: Vec<usize> = over.collect();
            (0..).find(|r| !taken.contains(r)).unwrap_or_default()
        } else {
            over.max().map_or(0, |r| r + 1)
        };
        rows.count = rows.count.max(row + 1);
        rows.of.push(row);
    }
    rows
}

/// What is done to the labels ([`super::EditAct::Label`]).
#[derive(Clone, Debug, PartialEq)]
pub enum LabelAct {
    /// The kind a drag across the label band places from now on.
    Kind(LabelKind),
    /// A press at `time` (seconds into the song) on the label band: on a
    /// label (`on`: its place and what of it, as the stage found it under
    /// the pointer), that label selected and held; off every label, one of
    /// the kind picked placed from there.
    Press {
        /// When, under the pointer.
        time: f64,
        /// The label pressed and what of it; none: off every label.
        on: Option<(usize, Part)>,
    },
    /// The pointer holding a label at `time` now (let go of: Edit Mode's
    /// [`super::EditAct::Drop`]).
    Drag(f64),
    /// A kind dragged from the palette and let go of on the pill box at
    /// `time`: a label of it placed there, [`DEFAULT`] long, a change.
    Place {
        /// The kind.
        kind: LabelKind,
        /// When, under the pointer.
        time: f64,
    },
}

/// Carries out `what` on the labels (Edit Mode's gates passed: no take
/// shown in the draft's place).
pub(super) fn act(state: &mut State, what: LabelAct) {
    match what {
        LabelAct::Kind(kind) => {
            if let Some(e) = edit_mut(state) {
                e.labels.kind = kind;
            }
        }
        LabelAct::Press { time, on } => press(state, time, on),
        LabelAct::Drag(time) => drag(state, time),
        LabelAct::Place { kind, time } => place(state, kind, time),
    }
}

/// Edit Mode on its song, doing nothing else, its labels known.
fn idle(state: &State) -> Option<&super::EditMode> {
    edit_mode(state)
        .filter(|e| matches!(e.doing, Doing::Idle) && e.labels.editable() && on_its_song(state))
}

/// A press at `time`: the label `on` (by its edge or its body) held and
/// selected; off every label, one of the kind picked placed from there.
fn press(state: &mut State, time: f64, on: Option<(usize, Part)>) {
    if !time.is_finite() || idle(state).is_none() {
        return;
    }
    let Some(e) = edit_mut(state) else {
        return;
    };
    let kind = e.labels.kind;
    let Some(list) = e.labels.list.as_mut() else {
        return;
    };
    let before = list.clone();
    let (label, part) = match on.filter(|&(k, _)| k < list.len()) {
        Some(on) => on,
        None => {
            let at = time.max(0.0);
            list.push(Label {
                kind,
                start: at,
                end: at,
            });
            (list.len() - 1, Part::End)
        }
    };
    e.editor.selected = Some(Selected::Label(label));
    e.doing = Doing::Held(Holding::Label(Held {
        label,
        part,
        at: time,
        from: list[label],
        before,
    }));
}

/// The label held, the pointer at `time` now: its edge or its body moved by
/// as much as the pointer moved from the press, as a word's pill is (a
/// label being placed reaching from its press to the pointer, either way);
/// never before the song's start, nor shorter than [`SHORTEST`].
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
    let (from, by) = (held.from, time - held.at);
    let placing = held.label == held.before.len();
    let label = &mut list[held.label];
    match held.part {
        _ if placing => {
            let to = time.max(0.0);
            (label.start, label.end) = (from.start.min(to), from.start.max(to));
        }
        Part::Start => label.start = (from.start + by).min(from.end - SHORTEST).max(0.0),
        Part::End => label.end = (from.end + by).max(from.start + SHORTEST),
        Part::Middle => {
            let by = by.max(-from.start);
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

/// A label of `kind` dropped at `time` from the palette: placed from there
/// (never before the song's start) [`DEFAULT`] long, and selected, a
/// change.
fn place(state: &mut State, kind: LabelKind, time: f64) {
    if !time.is_finite() || idle(state).is_none() {
        return;
    }
    let Some(e) = edit_mut(state) else {
        return;
    };
    let Some(list) = e.labels.list.as_mut() else {
        return;
    };
    let before = list.clone();
    let start = time.max(0.0);
    list.push(Label {
        kind,
        start,
        end: start + DEFAULT,
    });
    e.editor.selected = Some(Selected::Label(list.len() - 1));
    changed(state, before);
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
    if k < e.labels.base {
        e.labels.base -= 1;
    }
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
    e.labels.base = saved.as_ref().map_or(0, Vec::len);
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
    e.labels.base = e.labels.base.min(labels.len());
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

    fn label(kind: LabelKind, start: f64, end: f64) -> Label {
        Label { kind, start, end }
    }

    /// The rows of `labels`, all placed since the song was read ([`stack`]).
    fn rows(labels: &[Label]) -> Vec<usize> {
        stack(labels, 0).of
    }

    /// Each label placed, in the order placed, lies under the lowest older
    /// one it overlaps, the top row where it overlaps none: one that starts
    /// as another ends beside it, as many rows as needed.
    #[test]
    fn labels_stack_by_the_order_they_were_placed() {
        use LabelKind::*;
        let labels = [
            label(Breath, 3.0, 5.0),
            label(Spoken, 1.0, 3.0),
            label(Unclear, 2.0, 4.0),
            label(Breath, 6.0, 7.0),
        ];
        assert_eq!(
            stack(&labels, 0),
            Rows {
                of: vec![0, 0, 1, 0],
                count: 2
            }
        );
        assert_eq!(stack(&[], 0), Rows::default());
    }

    /// The labels a song was read with lie wherever they fit: a chain of
    /// overlapping ones takes two rows, not a staircase; one placed since
    /// over the chain lies below every one of them it overlaps.
    #[test]
    fn labels_read_lie_wherever_they_fit_and_one_placed_since_under_them() {
        use LabelKind::*;
        let mut labels = vec![
            label(Breath, 1.0, 3.0),
            label(Spoken, 2.0, 4.0),
            label(Unclear, 3.0, 5.0),
        ];
        assert_eq!(stack(&labels, 3).of, [0, 1, 0]);
        assert_eq!(stack(&labels, 0).of, [0, 1, 2], "placed so: a staircase");
        labels.push(label(Vocalise, 2.5, 3.5));
        assert_eq!(stack(&labels, 3).of, [0, 1, 0, 2]);
        labels[3] = label(Vocalise, 4.5, 6.0);
        assert_eq!(stack(&labels, 3).of, [0, 1, 0, 1], "under the last alone");
        labels[3] = label(Vocalise, 6.0, 7.0);
        assert_eq!(stack(&labels, 3).of, [0, 1, 0, 0], "clear of them");
    }

    /// A new label is below every older one it overlaps, even where a row
    /// above is free over its own span: A in the top row, B under it, C
    /// (overlapping B alone) under B, never beside A above B.
    #[test]
    fn a_label_is_below_every_older_one_it_overlaps() {
        use LabelKind::*;
        let labels = [
            label(Breath, 0.0, 2.0),
            label(Spoken, 1.0, 3.0),
            label(Unclear, 2.5, 4.0),
        ];
        assert_eq!(rows(&labels), [0, 1, 2]);
    }

    /// The newest label dragged across older ones drops under each while
    /// they overlap and comes back up once clear, never above one; the older
    /// ones keep their rows throughout.
    #[test]
    fn a_label_moved_never_goes_above_an_older_one() {
        use LabelKind::*;
        let mut labels = vec![
            label(Spoken, 4.0, 6.0),
            label(Unclear, 5.5, 8.0),
            label(Breath, 0.0, 1.0),
        ];
        let steps = [
            (0.0, 0),
            (3.5, 1),
            (4.5, 1),
            (5.2, 2),
            (7.5, 2),
            (8.0, 0),
            (9.0, 0),
        ];
        for (at, row) in steps {
            labels[2] = label(Breath, at, at + 1.0);
            assert_eq!(rows(&labels), [0, 1, row], "the newest at {at}");
        }
        // The oldest moved over the others: it stays on top.
        labels[2] = label(Breath, 0.0, 1.0);
        for at in [-0.5, 0.5, 3.0] {
            labels[0] = label(Spoken, at, at + 2.0);
            assert_eq!(rows(&labels)[0], 0, "the oldest at {at}");
        }
    }

    /// A song's labels read in any order lie as their start order stacks
    /// them; a save writes them in that order whatever order they were
    /// placed in since, and what was saved is no change in that order.
    #[test]
    fn labels_read_stack_by_start_and_save_in_start_order() {
        use LabelKind::*;
        let placed = [
            label(Unclear, 2.0, 4.0),
            label(Breath, 3.0, 5.0),
            label(Spoken, 1.0, 3.0),
        ];
        let mut read = Labels::default();
        read.read(Some(placed.to_vec()));
        let list = read.list().to_vec();
        assert_eq!(list, [placed[2], placed[0], placed[1]]);
        assert_eq!(read.base(), 3);
        assert_eq!(stack(&list, read.base()).of, [0, 1, 0]);
        let mut edited = Labels::known(list.clone());
        if let Some(l) = edited.list.as_mut() {
            l.push(label(Breath, 0.5, 0.8));
        }
        let written = edited.written().unwrap();
        assert!(written.windows(2).all(|w| w[0].start <= w[1].start));
        assert!(edited.unsaved());
        edited.saved_now();
        assert!(!edited.unsaved(), "saved, in whatever order placed");
    }

    /// What is not known yet is taken from the record's read; what is
    /// known (in flight, failed, put back) and the kind picked stay.
    #[test]
    fn a_read_fills_only_what_is_not_known() {
        let breath = |a, b| label(LabelKind::Breath, a, b);
        let (a, b) = (vec![breath(1.0, 2.0)], vec![breath(3.0, 4.0)]);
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
