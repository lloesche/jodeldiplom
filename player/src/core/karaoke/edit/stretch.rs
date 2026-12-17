//! A stretch of the song marked on Edit Mode's waveform and Inspect's rows
//! ([`Stretch`]), on their one time map:
//!
//! - **Marked** by a left-drag there ([`StretchAct::Draw`], heard as it is
//!   let go of: [`StretchAct::Drawn`]), or by a click on a word of an
//!   aligner's row (its stretch as that row timed it, heard at once:
//!   [`StretchAct::Word`]). It stays until `esc`, a click off it
//!   ([`StretchAct::Clear`]) or a new mark; its edges drag to make it longer
//!   or shorter ([`StretchAct::Edge`]), and a click inside hears it again
//!   ([`StretchAct::Play`]): as a right-click on a word hears it
//!   ([`super::listen`]), the voice alone with `shift`, a seek to its start
//!   while the song plays. Marking and hearing change nothing of the draft,
//!   a take shown in its place or not.
//! - **Carried** from inside it down onto the pill lane
//!   ([`StretchAct::Carry`], [`Holding::Stretch`]): over it the draft shows
//!   where a word would land, exactly over the stretch, the words it
//!   overlaps trimmed back to its edges ([`crate::core::lyric_edit::place`]);
//!   anywhere else, the draft as it was. Let go of over the lane
//!   ([`StretchAct::Let`]), that word is placed and written at once, its
//!   text first [`crate::core::lyric_edit::prefill`]'s ([`Dropped`]): `enter`
//!   places the text kept (a word of it the stretch overlaps moved there,
//!   never doubled; the drop and the text one step of the history), `esc` puts
//!   the draft back exactly as before the carry. Anywhere else nothing is
//!   placed, the mark kept. Never while a take is shown in the draft's
//!   place.

use super::*;
use crate::core::lyric_edit::{place, prefill};
pub use crate::work::lyrics::tracks::Mark;

/// A stretch marked, seconds into the song.
#[derive(Clone, Debug, PartialEq)]
pub struct Stretch {
    /// Its start.
    pub start: f64,
    /// Its end.
    pub end: f64,
    /// The word of an aligner's row it was marked from, where it was: what
    /// a word placed over it is written with first.
    pub word: Option<String>,
    /// Being drawn by the pointer: heard as it is let go of.
    drawing: bool,
}

impl Stretch {
    /// Its start and its end.
    pub fn span(&self) -> (f64, f64) {
        (self.start, self.end)
    }
}

/// What of a stretch the pointer is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grip {
    /// Its start's edge.
    Start,
    /// Its end's edge.
    End,
    /// Inside it, off its edges.
    Inside,
    /// Off it.
    Outside,
}

/// What of the stretch `(start, end)` is at `time`: an edge within `reach`
/// seconds of it (no more than a third of the stretch, so its middle is
/// always there), else inside it or off it.
pub fn grip((start, end): (f64, f64), time: f64, reach: f64) -> Grip {
    let reach = reach.abs().min((end - start) / 3.0);
    if (time - start).abs() <= reach {
        Grip::Start
    } else if (time - end).abs() <= reach {
        Grip::End
    } else if start < time && time < end {
        Grip::Inside
    } else {
        Grip::Outside
    }
}

/// The mark of `marks` (a row's, in the order they start) at `time`: the
/// one it lies in (where several, the one whose middle is nearest).
pub fn mark_at(marks: &[Mark], time: f64) -> Option<&Mark> {
    let middle = |m: &Mark| ((m.start + m.end) / 2.0 - time).abs();
    (marks.iter())
        .filter(|m| m.start <= time && time <= m.end && m.end > m.start)
        .min_by(|a, b| middle(a).total_cmp(&middle(b)))
}

/// What is done to the stretch marked ([`super::EditAct::Stretch`]).
#[derive(Clone, Debug, PartialEq)]
pub enum StretchAct {
    /// Drawn by the pointer from the first time to the second (in either
    /// order): the stretch marked in place of any as a gesture's drawing
    /// begins, then drawn on while it goes on (not once `esc` took it away).
    Draw(f64, f64),
    /// The pointer drawing it let go of: the stretch drawn heard.
    Drawn(Hear),
    /// Its start's or its end's edge dragged to this time.
    Edge(Part, f64),
    /// A click on a word of an aligner's row: its stretch as that row
    /// timed it marked, and heard.
    Word {
        /// Its start and its end.
        span: (f64, f64),
        /// Its text.
        text: String,
        /// What of the song is heard.
        hear: Hear,
    },
    /// A click inside it: heard again.
    Play(Hear),
    /// A click off it: no stretch marked.
    Clear,
    /// Carried from inside it: over the pill lane (true), or not.
    Carry(bool),
    /// The carry let go of.
    Let,
}

impl StretchAct {
    /// Whether it changes the draft (carried onto the pill lane, let go of
    /// there): never while a take is shown in its place.
    pub(super) fn drafts(&self) -> bool {
        matches!(self, StretchAct::Carry(_) | StretchAct::Let)
    }

    /// Whether it is a press of the pointer's on the waveform or the rows:
    /// a text written keeps first.
    pub(super) fn presses(&self) -> bool {
        !matches!(self, StretchAct::Drawn(_) | StretchAct::Let)
    }
}

/// The stretch carried toward the pill lane ([`Holding::Stretch`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Carried {
    /// The draft as the carry found it.
    before: Before,
    /// Where it lands over the pill lane: the draft with the word placed,
    /// where it is, its text; none where no line takes it.
    lands: Option<(Lyrics, WordAt, String)>,
    /// Whether it is over the pill lane.
    over: bool,
}

/// A word dropped from the stretch onto the pill lane, its text being
/// written ([`Writing::dropped`]): the draft as it was before the carry,
/// and the stretch, where the text kept is placed
/// ([`crate::core::lyric_edit::place`]: a word of that text it overlaps
/// moved there, else a new one).
#[derive(Clone, Debug, PartialEq)]
pub struct Dropped {
    /// The draft before the carry.
    pub(super) before: Before,
    /// The stretch.
    span: (f64, f64),
}

impl EditMode {
    /// The stretch marked, if one is.
    pub fn stretch(&self) -> Option<&Stretch> {
        self.stretch.as_ref()
    }

    /// The take of the aligner whose timing the draft is (or whose timing
    /// its hand work corrected), as it timed the song: the kept take where
    /// there is one, else the draft itself.
    fn aligner_take(&self) -> Option<&Lyrics> {
        let draft = &self.editor.lyrics;
        let maker = match &draft.timing.origin {
            jodel_lyrics::Origin::Hand {
                corrected: Some(m), ..
            } => Some(m),
            origin => origin.aligner(),
        }?;
        (self.takes().iter())
            .map(|t| &**t)
            .find(|t| t.timing.origin.aligner() == Some(maker))
            .or_else(|| draft.timing.origin.aligner().is_some().then_some(draft))
    }

    /// Where a word over `stretch` lands among the draft's words, written
    /// with its text first ([`prefill`]: placed by it, [`place`]).
    fn lands(&self, stretch: &Stretch) -> Option<(Lyrics, WordAt, String)> {
        let draft = &self.editor.lyrics;
        let span = stretch.span();
        let text = prefill(stretch.word.as_deref(), self.aligner_take(), draft, span);
        let (lyrics, at) = place(draft, span, &text)?;
        let text = lyrics[at].text.clone();
        Some((lyrics, at, text))
    }
}

/// Whether the stretch marked may be carried onto the pill lane now: one is
/// marked, Edit Mode does nothing else on its song, the draft shown (no
/// take in its place) with its words timed.
pub fn carries(state: &State) -> bool {
    on_its_song(state)
        && edit_mode(state).is_some_and(|e| {
            e.stretch.is_some()
                && matches!(e.doing, Doing::Idle)
                && e.showing() == Showing::Draft
                && crate::core::lyric_edit::ready(&e.editor.lyrics)
        })
}

/// Carries out `what` (Edit Mode's gates passed: no take shown in the
/// draft's place where it drafts).
pub(super) fn act(state: &mut State, what: StretchAct, fx: &mut Vec<Effect>) {
    match what {
        StretchAct::Draw(a, b) => draw(state, (a, b)),
        StretchAct::Drawn(hear) => {
            let drawn = marking(state)
                .and_then(|e| e.stretch.as_mut())
                .is_some_and(|s| std::mem::take(&mut s.drawing));
            if drawn {
                listen::stretch(state, hear, fx);
            }
        }
        StretchAct::Edge(part, time) => edge(state, part, time),
        StretchAct::Word { span, text, hear } => {
            if mark(state, span, Some(text), false) {
                listen::stretch(state, hear, fx);
            }
        }
        StretchAct::Play(hear) => listen::stretch(state, hear, fx),
        StretchAct::Clear => {
            if let Some(e) = marking(state) {
                e.stretch = None;
            }
        }
        StretchAct::Carry(over) => carry(state, over),
        StretchAct::Let => let_go(state, true),
    }
}

/// Edit Mode where a stretch may be marked: nothing held, no question
/// asked.
fn marking(state: &mut State) -> Option<&mut EditMode> {
    edit_mut(state).filter(|e| matches!(e.doing, Doing::Idle | Doing::Writing(_)))
}

/// The pointer drawing from `a` to `b`: the first of its gesture's draws
/// marks a new stretch; the rest draw on the one it marked while it is
/// still marked and drawn (`esc` took it away: nothing more of the gesture
/// marks one). Draws outside the pointer's gestures each mark one.
fn draw(state: &mut State, span: (f64, f64)) {
    let gesture = state.history.held();
    let Some(e) = marking(state) else {
        return;
    };
    if gesture.is_none() || e.drew != gesture {
        e.drew = gesture;
        mark(state, span, None, true);
    } else if let (Some(s), Some((start, end))) = (e.stretch.as_mut(), labels::span(span)) {
        if s.drawing {
            (s.start, s.end) = (start, end);
        }
    }
}

/// `span` marked in place of any stretch (`word`: the word of an aligner's
/// row it is; `drawing`: by the pointer, heard as it is let go of), as a
/// stretch lies ([`labels::span`]): whether it was.
fn mark(state: &mut State, span: (f64, f64), word: Option<String>, drawing: bool) -> bool {
    let (Some(e), Some((start, end))) = (marking(state), labels::span(span)) else {
        return false;
    };
    e.stretch = Some(Stretch {
        start,
        end,
        word,
        drawing,
    });
    true
}

/// The stretch's `part` edge dragged to `time`: never before the song's
/// start, nor shorter than a label may be ([`labels::SHORTEST`]).
fn edge(state: &mut State, part: Part, time: f64) {
    let Some(s) = marking(state).and_then(|e| e.stretch.as_mut()) else {
        return;
    };
    if !time.is_finite() {
        return;
    }
    match part {
        Part::Start => s.start = time.min(s.end - labels::SHORTEST).max(0.0),
        Part::End => s.end = time.max(s.start + labels::SHORTEST),
        Part::Middle => {}
    }
}

/// The stretch carried, over the pill lane (`over`) or not: the carry
/// begun where it may be ([`carries`]); over the lane, the draft shown with
/// the word placed where it lands (none where no line takes it); off it,
/// as it was.
fn carry(state: &mut State, over: bool) {
    let begins = carries(state);
    let Some(e) = edit_mut(state) else {
        return;
    };
    if begins {
        let lands = e.stretch.as_ref().and_then(|s| e.lands(s));
        let before = Before {
            lyrics: e.editor.lyrics.clone(),
            selected: e.editor.selected,
        };
        let carried = Carried {
            before,
            lands,
            over: false,
        };
        e.doing = Doing::Held(Holding::Stretch(Box::new(carried)));
    }
    let Doing::Held(Holding::Stretch(c)) = &mut e.doing else {
        return;
    };
    if c.over == over {
        return;
    }
    c.over = over;
    match (over, &c.lands) {
        (true, Some((lyrics, at, _))) => {
            e.editor.lyrics = lyrics.clone();
            e.editor.selected = Some(Selected::Word(*at));
        }
        _ => {
            e.editor.lyrics = c.before.lyrics.clone();
            e.editor.selected = c.before.selected;
        }
    }
    show(state);
}

/// The stretch carried let go of: over the pill lane where it lands (and
/// `place`), the word placed there written at once, what was before kept
/// with it ([`Dropped`]); anywhere else (or `esc`, Edit Mode left),
/// the draft as it was.
pub(super) fn let_go(state: &mut State, place: bool) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let c = match std::mem::take(&mut e.doing) {
        Doing::Held(Holding::Stretch(c)) => *c,
        other => {
            e.doing = other;
            return;
        }
    };
    let span = e.stretch.as_ref().map(Stretch::span);
    match (c.lands.filter(|_| c.over && place), span) {
        (Some((_, at, text)), Some(span)) => {
            e.editor.select(at);
            let dropped = Dropped {
                before: c.before,
                span,
            };
            e.doing = Doing::Writing(Writing {
                target: Target::Word(at),
                text,
                dropped: Some(Box::new(dropped)),
            });
        }
        _ => undrop(state, c.before),
    }
}

/// The word dropped written: `text` placed over the stretch in the draft
/// as it was before the carry ([`place`]: a word of that text the stretch
/// overlaps moved there, else a new one), written as typed; one change
/// from that draft. No text: as if it was never dropped.
pub(super) fn keep(state: &mut State, text: String, dropped: Dropped) {
    let placed = place(&dropped.before.lyrics, dropped.span, &text);
    let Some((lyrics, at)) = placed.filter(|_| !text.trim().is_empty()) else {
        return undrop(state, dropped.before);
    };
    let Some(e) = edit_mut(state) else {
        return;
    };
    e.editor.lyrics = lyrics;
    e.editor.select(at);
    let _ = e.editor.apply(Change::ReplaceWord(text));
    changed(state, dropped.before.lyrics);
}

/// `esc` with a stretch marked: the carry let go of (nothing placed), no
/// stretch marked.
pub(super) fn clear(state: &mut State) {
    let_go(state, false);
    if let Some(e) = edit_mut(state) {
        e.stretch = None;
    }
}

/// The draft put back as it was `before` the stretch was carried (let go
/// of elsewhere, or the word dropped left), what was selected then selected
/// again, Edit Mode idle: no change.
pub(super) fn undrop(state: &mut State, before: Before) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    e.editor.lyrics = before.lyrics;
    e.editor.selected = before.selected;
    e.doing = Doing::Idle;
    show(state);
}

#[cfg(test)]
mod tests;
