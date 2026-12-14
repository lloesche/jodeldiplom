//! Edit Mode's labels: what else is heard over a stretch of the song (a
//! breath, backing vocals, a shout: [`LabelKind`]), marked by hand for the
//! dataset the audits make ([`crate::work::lyrics::edits::record`]). They
//! lie in the pill box under the words, on the words' time map, so their
//! edges are set against the words' by eye.
//!
//! - **Rows** ([`Laid`]): labels may overlap, of any kind. As the song's
//!   labels become known each is given its row once ([`Laid::first_fit`]:
//!   in the order they start, the first row where it overlaps none before
//!   it), and keeps it for the session: in memory only, never written. Only
//!   a label moved by its body and one newly dropped look for a row
//!   ([`Laid::below`]): the lowest free for it under every other label it
//!   overlaps, never above one. A label made longer or shorter keeps its
//!   row while it fits there; moving or stretching a label never moves
//!   another.
//! - **Shown** a few rows at a time, as many as the stage has room for
//!   ([`Seen::Rows`]): from the first row scrolled to
//!   ([`LabelAct::Scroll`]), the one held or carried, else the row of the
//!   one last let go of or placed, in view ([`first_shown`]).
//! - **Placed** only from the palette: a kind picked up there and carried
//!   over the pill box ([`Seen::Carry`]) lies where it would land, in the
//!   row it would take, as long as the chip it was picked up from is wide
//!   at the zoom there; let go of there it is placed ([`LabelAct::Place`]),
//!   anywhere else nothing is.
//! - What the frame shows of them ([`Seen`]) is told as it changes, not by
//!   the user: no input of theirs ([`crate::core::Action::LabelsSeen`]).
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
//!   [`put_back`], in the rows they had then); a drag is one step once let
//!   go of.
//! - What they are is known once read with the song's takes, or as the
//!   write of them still in flight has them; until then nothing but an
//!   undo puts any in place, and a save keeps the record's
//!   ([`Labels::written`]).

use std::path::Path;
use std::sync::Arc;

pub use crate::work::lyrics::edits::record::{Label, LabelKind};

use super::{edit_mode, edit_mut, on_its_song, Doing, EditMode, Holding, Showing, State};
use crate::core::history::Snapshot;
use crate::core::lyric_edit::{Part, Selected};

/// The shortest a label is, in seconds: an edge stops this far from the
/// other, and nothing shorter is placed.
pub const SHORTEST: f64 = 0.05;

/// Labels in their rows: each label and its row, in the order they were
/// placed (0 the top row). Made only as the song's labels are first laid
/// out ([`Laid::first_fit`]) and changed only by its own ways, so every
/// label has its row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Laid {
    /// Each label and its row.
    placed: Vec<(Label, usize)>,
}

impl Laid {
    /// `labels` (in the order they start) as the song's labels are first
    /// given their rows: each in the first row where it overlaps none before
    /// it, compactly.
    pub fn first_fit(labels: Vec<Label>) -> Laid {
        let mut laid = Laid::default();
        for l in labels {
            let taken: Vec<usize> = (laid.placed.iter())
                .filter(|(o, _)| overlap(o, &l))
                .map(|&(_, r)| r)
                .collect();
            let row = (0..).find(|r| !taken.contains(r)).unwrap_or_default();
            laid.placed.push((l, row));
        }
        laid
    }

    /// The labels, in the order placed.
    pub fn labels(&self) -> impl Iterator<Item = &Label> {
        self.placed.iter().map(|(l, _)| l)
    }

    /// The `k`th label and its row.
    pub fn get(&self, k: usize) -> Option<(Label, usize)> {
        self.placed.get(k).copied()
    }

    /// The row of each label, in the order placed.
    pub fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.placed.iter().map(|&(_, r)| r)
    }

    /// How many labels there are.
    fn len(&self) -> usize {
        self.placed.len()
    }

    /// Whether there are none.
    fn is_empty(&self) -> bool {
        self.placed.is_empty()
    }

    /// The labels alone, in the order placed.
    fn list(&self) -> Vec<Label> {
        self.labels().copied().collect()
    }

    /// The row a label `l` looks for among them (but the `skip`th, itself):
    /// the lowest free for it under every other it overlaps, never above
    /// one; the top row where it overlaps none.
    pub fn below(&self, skip: Option<usize>, l: &Label) -> usize {
        (self.placed.iter().enumerate())
            .filter(|&(k, (o, _))| Some(k) != skip && overlap(o, l))
            .map(|(_, &(_, r))| r + 1)
            .max()
            .unwrap_or(0)
    }

    /// Whether `l` fits in `row` among them (but the `skip`th, itself): it
    /// overlaps none there.
    fn fits(&self, skip: usize, l: &Label, row: usize) -> bool {
        (self.placed.iter().enumerate())
            .all(|(k, &(o, r))| k == skip || r != row || !overlap(&o, l))
    }

    /// `l` placed last, in the row it looks for ([`Laid::below`]): its row.
    fn push(&mut self, l: Label) -> usize {
        let row = self.below(None, &l);
        self.placed.push((l, row));
        row
    }

    /// `labels` in place of these (Discard, Revert): each still among them
    /// in its row here, each other, in the order of `labels`, in the row it
    /// looks for among those given theirs so far.
    pub fn relaid(&self, labels: &[Label]) -> Laid {
        let mut used = vec![false; self.placed.len()];
        let kept: Vec<Option<usize>> = (labels.iter())
            .map(|l| {
                let k = (0..self.placed.len()).find(|&k| !used[k] && self.placed[k].0 == *l)?;
                used[k] = true;
                Some(self.placed[k].1)
            })
            .collect();
        let mut out = Laid::default();
        for (l, row) in labels.iter().zip(&kept) {
            let given = Laid {
                placed: (labels.iter().zip(&kept))
                    .filter_map(|(l, r)| Some((*l, (*r)?)))
                    .chain(out.placed.iter().copied())
                    .collect(),
            };
            let row = row.unwrap_or_else(|| given.below(None, l));
            out.placed.push((*l, row));
        }
        out
    }
}

/// The labels of the song Edit Mode is on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Labels {
    /// The labels as edited, in their rows; none while they are not known
    /// (not read, nothing put back).
    laid: Option<Laid>,
    /// As the song's record holds them (last saved, or read), in the order
    /// they start; none while that is not known.
    saved: Option<Vec<Label>>,
    /// A kind carried from the palette, and where it would land.
    carried: Option<Carried>,
    /// The first row the pill box shows, as scrolled ([`first_shown`]).
    first: usize,
    /// The row of the label last let go of or placed, kept in view until
    /// the rows are scrolled or the labels change otherwise.
    kept: Option<usize>,
    /// How many rows the pill box shows at once, as the stage said last
    /// (none: not said yet).
    showing: Option<usize>,
    /// The labels as the history's last step left them: the next step's
    /// start shares them while they are the same.
    noted: Option<Arc<Laid>>,
}

/// A kind carried from the palette ([`Seen::Carry`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Carried {
    /// The kind.
    kind: LabelKind,
    /// Where it would land (seconds into the song: its start and its end);
    /// none off the pill box.
    over: Option<(f64, f64)>,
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
    /// The label as the press found it.
    from: Label,
    /// Its row as the press found it.
    row: usize,
    /// The labels as the press found them.
    before: Laid,
}

impl Held {
    /// Its place among the labels.
    pub fn label(&self) -> usize {
        self.label
    }
}

impl Labels {
    /// Labels known to be `labels` (the record's as written, or as a write
    /// of them failed), each in its row ([`Laid::first_fit`]).
    fn of(labels: Vec<Label>) -> Labels {
        Labels {
            laid: Some(Laid::first_fit(by_start(labels))),
            ..Labels::default()
        }
    }

    /// Labels known to be `labels`, as the record holds them (a write of
    /// them in flight).
    pub(crate) fn known(labels: Vec<Label>) -> Labels {
        Labels {
            saved: Some(by_start(labels.clone())),
            ..Labels::of(labels)
        }
    }

    /// Labels whose write failed: `labels`, not saved (what the record
    /// holds known once read).
    pub(crate) fn failed(labels: Vec<Label>) -> Labels {
        Labels::of(labels)
    }

    /// The record's labels read (`None`: it cannot be read now): what was
    /// not known yet (those in flight, failed or put back stay, in their
    /// rows).
    pub(crate) fn read(&mut self, labels: Option<Vec<Label>>) {
        let labels = labels.map(by_start);
        if self.saved.is_none() {
            self.saved.clone_from(&labels);
        }
        if self.laid.is_none() {
            self.laid = labels.map(Laid::first_fit);
        }
    }

    /// The labels as edited, in their rows (none while not known).
    pub fn laid(&self) -> Option<&Laid> {
        self.laid.as_ref()
    }

    /// The labels as edited (none while not known).
    pub fn list(&self) -> Vec<Label> {
        self.laid.as_ref().map(Laid::list).unwrap_or_default()
    }

    /// The `k`th label, where there is one.
    pub fn get(&self, k: usize) -> Option<Label> {
        Some(self.laid.as_ref()?.get(k)?.0)
    }

    /// The label carried from the palette over the pill box, as it would
    /// land, and the row it would take there ([`Laid::below`]); none while
    /// none is carried, or it is off the pill box. Whether Edit Mode takes
    /// it now is its own to say ([`EditMode::carried`]).
    fn carried_raw(&self) -> Option<(Label, usize)> {
        let c = self.carried?;
        let (start, end) = c.over?;
        let label = Label {
            kind: c.kind,
            start,
            end,
        };
        let row = self
            .laid
            .as_ref()
            .map_or(0, |laid| laid.below(None, &label));
        Some((label, row))
    }

    /// The row kept in view: the one last let go of or placed.
    pub fn kept(&self) -> Option<usize> {
        self.kept
    }

    /// How many rows the pill box shows at once, as the stage said last
    /// (none: not said yet).
    pub fn showing(&self) -> Option<usize> {
        self.showing
    }

    /// Whether they are known (else nothing changes them).
    pub fn editable(&self) -> bool {
        self.laid.is_some()
    }

    /// Whether they differ from the record's (known, and the record's not
    /// known: put back, or a write of them failed); the order they were
    /// placed in is no difference.
    pub fn unsaved(&self) -> bool {
        match (&self.laid, &self.saved) {
            (Some(laid), Some(saved)) => by_start(laid.list()) != *saved,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// What a save writes of them: as they are, where known, in the order
    /// they start (the order placed is the editing's alone, never the
    /// record's).
    pub fn written(&self) -> Option<Vec<Label>> {
        self.laid.as_ref().map(|laid| by_start(laid.list()))
    }

    /// They are written now (the record's, once it answers).
    pub(crate) fn saved_now(&mut self) {
        self.saved = self.written();
    }

    /// What the song's record holds of them (none while not known).
    pub(crate) fn saved(&self) -> Option<Vec<Label>> {
        self.saved.clone()
    }

    /// A Revert's write failed: the record holds what it held before
    /// (`saved`, [`Labels::saved`] as Revert was asked).
    pub(crate) fn revert_failed(&mut self, saved: Option<Vec<Label>>) {
        self.saved = saved;
    }

    /// Their write failed: not saved, what the record holds not known.
    pub(crate) fn write_failed(&mut self) {
        if self.laid.is_some() {
            self.saved = None;
        }
    }

    /// The labels become `labels` (Discard, Revert), not a step: each still
    /// among them in its row ([`Laid::relaid`]). How they lay before.
    fn replace(&mut self, labels: Option<Vec<Label>>) -> Laid {
        let before = self.laid.clone().unwrap_or_default();
        self.laid = labels.map(|new| before.relaid(&new));
        before
    }
}

/// `labels` in the order they start (then end, then by kind): as a song's
/// are read and written, and their rows first given ([`Laid::first_fit`]);
/// from then on the list keeps the order they were placed in.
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

/// Whether `a` and `b` overlap (one ending as the other starts does not).
fn overlap(a: &Label, b: &Label) -> bool {
    a.start < b.end && b.start < a.end
}

/// How many rows `rows` take (none for none).
pub fn row_count(rows: impl IntoIterator<Item = usize>) -> usize {
    rows.into_iter().max().map_or(0, |r| r + 1)
}

impl EditMode {
    /// Whether it takes a label from the palette now, as far as it alone
    /// says: doing nothing else, its labels known, the draft shown (not a
    /// take in its place). [`takes_a_label`] asks its song too.
    fn takes_labels(&self) -> bool {
        matches!(self.doing, Doing::Idle)
            && self.labels.editable()
            && self.showing() == Showing::Draft
    }

    /// The label carried from the palette over the pill box, as it would
    /// land, and the row it would take there ([`Laid::below`]); none while
    /// none is carried, it is off the pill box, or Edit Mode takes no label
    /// now (what was carried is kept, for when it takes one again).
    pub fn carried(&self) -> Option<(Label, usize)> {
        self.labels.carried_raw().filter(|_| self.takes_labels())
    }

    /// The kind carried from the palette, wherever it is; none while Edit
    /// Mode takes no label now.
    pub fn carrying(&self) -> Option<LabelKind> {
        let kind = self.labels.carried.map(|c| c.kind);
        kind.filter(|_| self.takes_labels())
    }
}

/// How many rows `e`'s labels take, with the row of the one carried
/// ([`EditMode::carried`]).
fn rows_taken(e: &EditMode) -> usize {
    let carried = e.carried().map(|(_, r)| r);
    row_count(e.labels.laid.iter().flat_map(Laid::rows).chain(carried))
}

/// The last row the pill box can be shown from: the one that leaves no row
/// empty under `e`'s labels ([`rows_taken`]), as many showing as the stage
/// said (before it said, the last of them).
fn last_first(e: &EditMode) -> usize {
    rows_taken(e).saturating_sub(e.labels.showing.unwrap_or(1))
}

/// The first row the pill box shows of `e`'s labels: as scrolled, moved
/// only as far as it takes to show the row of the label held, else of the
/// one carried, else the row kept ([`Labels::kept`]); never past
/// [`last_first`]. Before the stage said how many rows show, or with room
/// for none, as scrolled.
pub fn first_shown(e: &EditMode) -> usize {
    let labels = &e.labels;
    let Some(showing) = labels.showing.filter(|&n| n > 0) else {
        return labels.first;
    };
    let held = match &e.doing {
        Doing::Held(Holding::Label(held)) => labels.laid.as_ref().and_then(|l| l.get(held.label)),
        _ => None,
    };
    let carried = e.carried().map(|(_, r)| r);
    let mut first = labels.first;
    if let Some(r) = held.map(|(_, r)| r).or(carried).or(labels.kept) {
        first = first.min(r).max((r + 1).saturating_sub(showing));
    }
    first.min(last_first(e))
}

/// No row kept in view any more (the labels changed otherwise than by one
/// let go of or placed): the rows shown from where they are shown now.
fn unkeep(e: &mut EditMode) {
    e.labels.first = first_shown(e);
    e.labels.kept = None;
}

/// What is done to the labels ([`super::EditAct::Label`]).
#[derive(Clone, Debug, PartialEq)]
pub enum LabelAct {
    /// A press at `time` (seconds into the song) on the `label`th label, by
    /// `part` of it (as the stage found it under the pointer): that label
    /// selected and held.
    Press {
        /// When, under the pointer.
        time: f64,
        /// The label pressed.
        label: usize,
        /// What of it.
        part: Part,
    },
    /// The pointer holding a label at `time` now (let go of: Edit Mode's
    /// [`super::EditAct::Drop`]).
    Drag(f64),
    /// The kind carried let go of: a label of it placed where it would land
    /// over the pill box ([`Seen::Carry`]), a change; off it, nothing.
    Place,
    /// The pill box's rows scrolled by so many (down more than none), from
    /// the first shown ([`first_shown`]).
    Scroll(i32),
}

impl LabelAct {
    /// Whether it changes the labels by the pointer's hold (never while a
    /// take is shown in the draft's place). Placing a kind (it says for
    /// itself) and scrolling do not.
    pub(super) fn drafts(&self) -> bool {
        matches!(self, LabelAct::Press { .. } | LabelAct::Drag(_))
    }
}

/// What the frame shows of the labels, told the core as it changes (the
/// window's, not the user's: [`crate::core::Action::LabelsSeen`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Seen {
    /// A kind carried from the palette: over the pill box (`over`: where it
    /// would land, seconds into the song, its start and its end), else off
    /// it.
    Carry {
        /// The kind.
        kind: LabelKind,
        /// Where it would land; none off the pill box.
        over: Option<(f64, f64)>,
    },
    /// The pill box shows so many rows at once now (none where there is no
    /// room for one).
    Rows(usize),
}

/// Carries out `what` on the labels (Edit Mode's gates passed: no take
/// shown in the draft's place where it drafts).
pub(super) fn act(state: &mut State, what: LabelAct) {
    match what {
        LabelAct::Press { time, label, part } => press(state, time, (label, part)),
        LabelAct::Drag(time) => drag(state, time),
        LabelAct::Place => place(state),
        LabelAct::Scroll(by) => {
            if let Some(e) = edit_mut(state) {
                let from = first_shown(e);
                let most = last_first(e);
                e.labels.first = (from as i64 + i64::from(by)).clamp(0, most as i64) as usize;
                e.labels.kept = None;
            }
        }
    }
}

/// What the frame shows of the labels now ([`Seen`]).
pub fn seen(state: &mut State, what: Seen) {
    match what {
        Seen::Carry { kind, over } => carry(state, kind, over),
        Seen::Rows(rows) => {
            if let Some(e) = edit_mut(state) {
                // Where they were shown from stays shown from.
                e.labels.first = first_shown(e);
                e.labels.showing = Some(rows);
            }
        }
    }
}

/// Edit Mode on its song, doing nothing else, its labels known.
fn idle(state: &State) -> Option<&EditMode> {
    edit_mode(state)
        .filter(|e| matches!(e.doing, Doing::Idle) && e.labels.editable() && on_its_song(state))
}

/// Edit Mode taking a label from the palette now: on its song, as it says
/// itself ([`EditMode::takes_labels`]).
pub fn takes_a_label(state: &State) -> bool {
    on_its_song(state) && edit_mode(state).is_some_and(EditMode::takes_labels)
}

/// A press at `time` on the label `on` (by its edge or its body): held and
/// selected.
fn press(state: &mut State, time: f64, (label, part): (usize, Part)) {
    if !time.is_finite() || idle(state).is_none() {
        return;
    }
    let Some(e) = edit_mut(state) else {
        return;
    };
    let Some(laid) = e.labels.laid.as_ref() else {
        return;
    };
    let Some((from, row)) = laid.get(label) else {
        return;
    };
    let before = laid.clone();
    e.editor.selected = Some(Selected::Label(label));
    e.doing = Doing::Held(Holding::Label(Held {
        label,
        part,
        at: time,
        from,
        row,
        before,
    }));
}

/// The label held, the pointer at `time` now: its edge or its body moved by
/// as much as the pointer moved from the press, as a word's pill is; never
/// before the song's start, nor shorter than [`SHORTEST`]. Moved, it looks
/// for its row ([`Laid::below`]); made longer or shorter, it keeps its row
/// while it fits there. No other label moves.
fn drag(state: &mut State, time: f64) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let (Doing::Held(Holding::Label(held)), Some(laid)) = (&e.doing, e.labels.laid.as_mut()) else {
        return;
    };
    if !time.is_finite() {
        return;
    }
    let (from, by, k) = (held.from, time - held.at, held.label);
    let mut label = from;
    match held.part {
        Part::Start => label.start = (from.start + by).min(from.end - SHORTEST).max(0.0),
        Part::End => label.end = (from.end + by).max(from.start + SHORTEST),
        Part::Middle => {
            let by = by.max(-from.start);
            (label.start, label.end) = (from.start + by, from.end + by);
        }
    }
    let row = match held.part {
        Part::Middle if label == from => held.row,
        Part::Middle => laid.below(Some(k), &label),
        _ if laid.fits(k, &label, held.row) => held.row,
        _ => laid.below(Some(k), &label),
    };
    // Its place is the one pressed: the labels change under no hold.
    laid.placed[k] = (label, row);
}

/// The label held let go of: its row kept in view, a change once it moved.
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
    let Some(laid) = e.labels.laid.as_ref() else {
        return;
    };
    e.labels.kept = laid.get(held.label).map(|(_, r)| r);
    if *laid != held.before {
        changed(state, held.before);
    }
}

/// `(start, end)` as a label lies: its ends in order, [`SHORTEST`] apart
/// at least, never before the song's start (moved later as a whole); none
/// where they are not times. Where a kind carried would land, and lands.
pub fn span((start, end): (f64, f64)) -> Option<(f64, f64)> {
    if !(start.is_finite() && end.is_finite()) {
        return None;
    }
    let a = start.min(end);
    let b = start.max(end).max(a + SHORTEST);
    let by = (-a).max(0.0);
    Some((a + by, b + by))
}

/// A kind of `kind` carried from the palette, over the pill box where it
/// would land at `over` ([`span`]), else off it: kept as the frame shows
/// it, whatever Edit Mode does (it takes it only while it takes a label:
/// [`EditMode::carried`]).
fn carry(state: &mut State, kind: LabelKind, over: Option<(f64, f64)>) {
    if let Some(e) = edit_mut(state) {
        e.labels.carried = Some(Carried {
            kind,
            over: over.and_then(span),
        });
    }
}

/// The kind carried let go of, whatever comes of it: where it would land
/// over the pill box ([`EditMode::carried`]) and Edit Mode takes a label now
/// ([`takes_a_label`]), a label of it placed there in the row it was shown
/// in ([`Laid::below`]), its row kept in view, and selected, a change.
fn place(state: &mut State) {
    let takes = takes_a_label(state);
    let Some(e) = edit_mut(state) else {
        return;
    };
    let carried = e.labels.carried_raw().filter(|_| takes);
    e.labels.carried = None;
    let (Some((label, _)), Some(laid)) = (carried, e.labels.laid.as_mut()) else {
        return;
    };
    let before = laid.clone();
    let row = laid.push(label);
    e.labels.kept = Some(row);
    e.editor.selected = Some(Selected::Label(laid.len() - 1));
    changed(state, before);
}

/// The label at `at` taken out, a change (the selection with it, where it
/// was a label, and no row kept in view); the others stay in their rows.
pub(super) fn remove(state: &mut State, at: Option<usize>) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let Some(laid) = e.labels.laid.as_mut() else {
        return;
    };
    let Some(k) = at.filter(|&k| k < laid.len()) else {
        return;
    };
    let before = laid.clone();
    laid.placed.remove(k);
    unkeep(e);
    if matches!(e.editor.selected, Some(Selected::Label(_))) {
        e.editor.selected = None;
    }
    changed(state, before);
}

/// The labels changed from `before` (placed, moved, made longer or
/// shorter, taken out, Discard, Revert): the one place each change of them
/// passes through, noted in the history as the words' are.
pub(super) fn changed(state: &mut State, before: Laid) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let before = match e.labels.noted.take() {
        Some(noted) if *noted == before => noted,
        _ => Arc::new(before),
    };
    let after = Arc::new(e.labels.laid.clone().unwrap_or_default());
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
    unkeep(e);
    let before = e.labels.replace(saved);
    changed(state, before);
}

/// Revert: no labels, as the record is set aside; saved so (a change, where
/// there were any).
pub(super) fn forget(state: &mut State) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    unkeep(e);
    let before = e.labels.replace(Some(Vec::new()));
    e.labels.saved = Some(Vec::new());
    if !before.is_empty() {
        changed(state, before);
    }
}

/// An undo or a redo ([`crate::core::history::restore`]): `laid` put back
/// as the song at `path`'s, each in the row it had then, not saved, no
/// label selected nor row kept in view (known from then on, read or not).
/// Only in Edit Mode on that song: whether they were put back.
pub(crate) fn put_back(state: &mut State, path: &Path, laid: &Arc<Laid>) -> bool {
    let Some(e) = edit_mut(state).filter(|e| e.editor.path == path) else {
        return false;
    };
    unkeep(e);
    e.labels.laid = Some(Laid::clone(laid));
    e.labels.noted = Some(Arc::clone(laid));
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

    /// The song's labels, in the order they start, each in the first row
    /// where it overlaps none before it: a chain of overlapping ones takes
    /// two rows, not a staircase; one that starts as another ends lies
    /// beside it.
    #[test]
    fn the_song_s_labels_lie_wherever_they_fit() {
        use LabelKind::*;
        let laid = Laid::first_fit(vec![
            label(Breath, 1.0, 3.0),
            label(Spoken, 2.0, 4.0),
            label(Unclear, 3.0, 5.0),
            label(Breath, 5.0, 6.0),
        ]);
        assert_eq!(laid.rows().collect::<Vec<_>>(), [0, 1, 0, 0]);
        assert_eq!(row_count(laid.rows()), 2);
        assert!(Laid::first_fit(vec![]).is_empty());
        assert_eq!(row_count([]), 0);
    }

    /// A label looking for a row lies under every other it overlaps, even
    /// where a row above is free over its own span: A in the top row, B
    /// under it, C (overlapping B alone) under B, never beside A above B.
    #[test]
    fn a_label_looking_for_a_row_lies_under_every_one_it_overlaps() {
        use LabelKind::*;
        let laid = Laid::first_fit(vec![label(Breath, 0.0, 2.0), label(Spoken, 1.0, 3.0)]);
        assert_eq!(laid.below(None, &label(Unclear, 2.5, 4.0)), 2);
        assert_eq!(laid.below(None, &label(Unclear, 0.5, 0.8)), 1);
        assert_eq!(laid.below(None, &label(Unclear, 3.0, 4.0)), 0);
        assert_eq!(laid.below(Some(1), &label(Unclear, 2.5, 4.0)), 0);
    }

    /// Labels in place of others keep their rows where they are still
    /// among them; one not among them before looks for its own.
    #[test]
    fn labels_relaid_keep_their_rows() {
        use LabelKind::*;
        let old = Laid {
            placed: vec![
                (label(Breath, 0.0, 2.0), 0),
                (label(Spoken, 1.0, 3.0), 2),
                (label(Unclear, 1.5, 2.5), 1),
            ],
        };
        let rows = |l: &Laid| l.rows().collect::<Vec<_>>();
        let (b, s) = (old.placed[0].0, old.placed[1].0);
        assert_eq!(
            rows(&old.relaid(&[s, label(Vocalise, 0.2, 0.8), b])),
            [2, 1, 0]
        );
        let under = old.relaid(&[s, label(Vocalise, 0.5, 1.2), b]);
        assert_eq!(rows(&under), [2, 3, 0], "under both");
    }

    /// A song's labels read in any order lie as their start order gives
    /// them rows; a save writes them in that order whatever order they were
    /// placed in since, and what was saved is no change in that order.
    #[test]
    fn labels_read_lie_by_start_and_save_in_start_order() {
        use LabelKind::*;
        let placed = [
            label(Unclear, 2.0, 4.0),
            label(Breath, 3.0, 5.0),
            label(Spoken, 1.0, 3.0),
        ];
        let mut read = Labels::default();
        read.read(Some(placed.to_vec()));
        assert_eq!(read.list(), [placed[2], placed[0], placed[1]]);
        let rows: Vec<usize> = read.laid().unwrap().rows().collect();
        assert_eq!(rows, [0, 1, 0]);
        let mut edited = Labels::known(read.list());
        if let Some(l) = edited.laid.as_mut() {
            l.push(label(Breath, 0.5, 0.8));
        }
        let written = edited.written().unwrap();
        assert!(written.windows(2).all(|w| w[0].start <= w[1].start));
        assert!(edited.unsaved());
        edited.saved_now();
        assert!(!edited.unsaved(), "saved, in whatever order placed");
    }

    /// What is not known yet is taken from the record's read; what is
    /// known (in flight, failed, put back) stays, in its rows.
    #[test]
    fn a_read_fills_only_what_is_not_known() {
        let breath = |a, b| label(LabelKind::Breath, a, b);
        let (a, b) = (vec![breath(1.0, 2.0)], vec![breath(3.0, 4.0)]);
        let mut unknown = Labels::default();
        assert!(!unknown.editable() && !unknown.unsaved());
        unknown.read(Some(a.clone()));
        assert_eq!(unknown.list(), a);
        assert!(!unknown.unsaved());
        let mut flying = Labels::known(b.clone());
        flying.read(Some(a.clone()));
        assert_eq!(flying.list(), b);
        assert!(!flying.unsaved());
        let mut failed = Labels::failed(b.clone());
        assert!(failed.unsaved());
        failed.read(Some(a));
        assert_eq!(failed.list(), b);
        assert!(failed.unsaved());
        let mut unreadable = Labels::default();
        unreadable.read(None);
        assert!(!unreadable.editable());
    }

    /// What lands of a stretch: in order, never before the song's start
    /// (moved later whole), [`SHORTEST`] long at least.
    #[test]
    fn a_stretch_lands_in_order_after_the_start() {
        assert_eq!(span((3.0, 2.0)), Some((2.0, 3.0)));
        assert_eq!(span((-0.5, 0.5)), Some((0.0, 1.0)));
        assert_eq!(
            span((1.0, 1.01)),
            Some((1.0, 1.0 + SHORTEST)),
            "as long as may be"
        );
        assert_eq!(span((f64::NAN, 1.0)), None);
    }
}
