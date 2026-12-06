//! The Sequencer tab's grid: the jingle selected's tracks over its steps,
//! the track chosen (its row unfolded into its roll, or its settings), the
//! keys' cursor (in the roll on the track unfolded, on a row else), a
//! track's name written, a setting's slider held. Every edit goes through
//! [`edit`]: checked, the track chosen and the cursor following the tracks
//! ([`remap_track`]), the tracks muted or soloed too
//! ([`super::preview::Hearing::follow`]). A note pressed or placed is heard
//! ([`super::preview::audition`]), and one moved to another pitch, once a
//! pitch.

use super::{jingle, name, preview, shown, State};
use crate::core::keymap::Op;
use crate::core::Effect;
use crate::jingle::cursor::{Focus, On, Press, Span};
use crate::jingle::edit::{remap_track, Edit, NoteOp, TrackOp};
use crate::jingle::knobs::knobs;
use crate::jingle::played_inside;
use crate::library::Item;

/// The pointer and the window on the grid.
#[derive(Clone, Debug, PartialEq)]
pub enum GridAction {
    /// A track chosen: its row unfolds (the one unfolded before folds);
    /// none: it folds.
    Track(Option<usize>),
    /// The jingle changed.
    Edit(Edit),
    /// A press on the grid: the keys' cursor put there (the keys the
    /// grid's; nothing unfolded or folded), and the jingle changed there
    /// (none: the cursor alone).
    Press {
        /// Where.
        focus: Focus,
        /// What it asks.
        edit: Option<Edit>,
    },
    /// The keys the grid's (or given back).
    Keys(bool),
    /// A setting's slider of the chosen track pressed or dragged to
    /// `share` of its way.
    Knob {
        /// The setting (its place in the track's table: [`knobs`]).
        k: usize,
        /// Where, 0 to 1.
        share: f64,
    },
    /// The slider let go of.
    KnobEnd,
    /// The chosen track's name to be written (the keys type it: `enter`
    /// keeps it, `esc` leaves it).
    Name,
}

/// `track` chosen (none: none): a name being written of another track and
/// a slider held let go.
fn select_track(state: &mut State, track: Option<usize>) {
    let tab = &mut state.sequencer;
    if tab.track != track {
        tab.dragging = None;
    }
    if tab.naming.as_ref().is_some_and(|(t, _)| Some(*t) != track) {
        tab.naming = None;
    }
    tab.track = track;
}

/// The track chosen and the cursor kept within the jingle selected.
pub(super) fn settle(state: &mut State) {
    let tracks = jingle(state).map_or(0, |m| m.tracks().len());
    let track = state.sequencer.track.filter(|&t| t < tracks);
    select_track(state, track);
    let cursor = &mut state.sequencer.cursor.track;
    *cursor = (*cursor).min(tracks.saturating_sub(1));
}

/// `e` made on the jingle selected, the track chosen, the cursor and the
/// tracks muted or soloed following the tracks ([`remap_track`]; a track
/// added chosen); one refused said. Whether it was made.
pub(super) fn edit(state: &mut State, e: &Edit) -> bool {
    let Some(name) = name(state).map(str::to_owned) else {
        return false;
    };
    let Some(now) = jingle(state) else {
        return false;
    };
    let next = match refused(state, &name, e) {
        Some(why) => Err(why),
        None => now.applied(e),
    };
    match next {
        Ok(next) => {
            state.jingles.set(&mut state.history, &name, next);
        }
        Err(why) => {
            state.info(format!("Not so: {why}"));
            return false;
        }
    }
    let chosen = match e {
        Edit::Add { .. } => jingle(state).map_or(0, |m| m.tracks().len()).checked_sub(1),
        e => remap_track(e, state.sequencer.track),
    };
    let tab = &mut state.sequencer;
    tab.cursor.track = remap_track(e, Some(tab.cursor.track)).unwrap_or(0);
    tab.hearing.follow(e);
    select_track(state, chosen);
    settle(state);
    true
}

/// Why the library refuses `e` on the jingle `name`, if it does: what the
/// jingle's own check cannot know ([`Jingle::applied`] holds it to what
/// its file may say), a jingle inside never one that plays `name`.
fn refused(state: &State, name: &str, e: &Edit) -> Option<String> {
    match e {
        Edit::Track {
            op: TrackOp::Jingle(inside),
            ..
        } if !may_play_inside(state, name, inside) => {
            Some(format!("{inside} cannot play inside {name}"))
        }
        _ => None,
    }
}

/// Whether the jingle `inside` may be played inside the jingle `name`:
/// the library has it, and it is not `name`, nor plays `name` inside it
/// (through others too: [`played_inside`]), so no jingle comes to play
/// itself.
pub fn may_play_inside(state: &State, name: &str, inside: &str) -> bool {
    let subs = |n: &str| state.jingles.get(n).map(Item::names).unwrap_or_default();
    state.jingles.get(inside).is_some()
        && inside != name
        && !played_inside(inside, subs).iter().any(|n| n == name)
}
/// `e` (if any) made, then `moved` (the cursor put where the press or
/// the key asks) only where it landed: an edit refused moves nothing.
/// Whether it landed.
fn landed(state: &mut State, e: Option<&Edit>, moved: impl FnOnce(&mut State)) -> bool {
    let made = e.is_none_or(|e| edit(state, e));
    if made {
        moved(state);
    }
    made
}

/// The chosen track's setting `k` at `share` of its way.
fn knob(state: &mut State, k: usize, share: f64) {
    let Some(track) = state.sequencer.track else {
        return;
    };
    let Some(knob) = jingle(state)
        .and_then(|m| m.tracks().get(track))
        .and_then(|t| knobs(t).into_iter().nth(k))
    else {
        return;
    };
    state.sequencer.dragging = Some(k);
    let value = knob.at(share);
    if value != knob.value {
        let param = knob.param;
        edit(state, &Edit::track(track, TrackOp::Param { param, value }));
    }
}

/// Whether a press there is heard: a note pressed (none asked of it), a
/// note placed (one is there once it landed), a note moved onto another
/// row than the cursor was on (once a pitch, not a step).
fn heard(e: Option<&Edit>, was: Focus, focus: Focus) -> bool {
    match e {
        None => true,
        Some(Edit::Track {
            op: TrackOp::Toggle { .. },
            ..
        }) => true,
        Some(Edit::Track {
            op:
                TrackOp::Note {
                    op: NoteOp::Move { .. },
                    ..
                },
            ..
        }) => focus.row != was.row || focus.track != was.track,
        Some(_) => false,
    }
}

/// A press on the grid: it takes the keys; the cursor goes there only
/// where its edit lands (a row pressed unfolds nothing: a name does), and
/// the note there is heard where the press asks it ([`heard`]).
fn press(state: &mut State, focus: Focus, e: Option<Edit>, fx: &mut Vec<Effect>) {
    let was = state.sequencer.cursor;
    state.sequencer.keys = true;
    let made = landed(state, e.as_ref(), |state| {
        state.sequencer.cursor = focus;
        settle(state);
    });
    if made && heard(e.as_ref(), was, focus) {
        preview::audition(state, fx);
    }
}

/// The keys to the grid, the cursor at the start of the track unfolded
/// (in its roll), else of the first track.
pub(super) fn take_keys(state: &mut State) {
    let tab = &mut state.sequencer;
    tab.keys = true;
    let t = tab.track.unwrap_or(0);
    if let Some(f) = jingle(state).map(|m| Focus::start(m, t)) {
        state.sequencer.cursor = f;
    }
}

/// What the pointer and the window do on the grid.
pub(super) fn act(state: &mut State, what: GridAction, fx: &mut Vec<Effect>) {
    match what {
        GridAction::Track(t) => {
            select_track(state, t);
            if let Some(f) = t.and_then(|t| jingle(state).map(|m| Focus::start(m, t))) {
                state.sequencer.cursor = f;
            }
            settle(state);
        }
        GridAction::Edit(e) => {
            edit(state, &e);
        }
        GridAction::Press { focus, edit } => press(state, focus, edit, fx),
        GridAction::Keys(on) => state.sequencer.keys = on,
        GridAction::Knob { k, share } => knob(state, k, share),
        GridAction::KnobEnd => state.sequencer.dragging = None,
        GridAction::Name => {
            let Some(t) = state.sequencer.track else {
                return;
            };
            let name = jingle(state)
                .and_then(|m| m.tracks().get(t))
                .map(|track| (t, track.name().unwrap_or("").to_owned()));
            state.sequencer.naming = name;
        }
    }
}

/// `c` typed into the track's name being written; whether it was.
pub(super) fn typed(state: &mut State, c: char) -> bool {
    let shown = shown(state);
    match state.sequencer.naming.as_mut().filter(|_| shown) {
        Some((_, name)) => {
            name.push(c);
            true
        }
        None => false,
    }
}

/// A key while a track's name is written: `enter` keeps it (the track's
/// it was begun on), `esc` leaves it as it was, `backspace` takes a
/// character back.
pub(super) fn name_key(state: &mut State, op: Op) -> bool {
    match op {
        Op::Accept | Op::Open => {
            if let Some((track, name)) = state.sequencer.naming.take() {
                edit(state, &Edit::track(track, TrackOp::Rename(Some(name))));
            }
        }
        Op::Erase => {
            if let Some((_, name)) = state.sequencer.naming.as_mut() {
                name.pop();
            }
        }
        Op::Back => state.sequencer.naming = None,
        _ => return false,
    }
    true
}

/// A key while the grid has the keys: its cursor's, `r` the cursor's
/// track unfolded or folded, `esc` the track unfolded folded, else the
/// keys back to the list; whether it was the grid's. A note placed, or
/// moved a degree, is heard.
pub(super) fn key(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    match op {
        Op::Seq(press) => {
            let Some(m) = jingle(state) else {
                return true;
            };
            let tab = &state.sequencer;
            let answer = tab.cursor.press(press, tab.track, Span::of(m), m);
            // An edit the key asks refused: the cursor stays where it was.
            let made = landed(state, answer.edit.as_ref(), |state| {
                state.sequencer.cursor = answer.focus;
            });
            let placed = matches!(press, Press::Enter | Press::Raise | Press::Lower);
            if made && placed && answer.edit.is_some() {
                preview::audition(state, fx);
            }
        }
        Op::Back if state.sequencer.track.is_some() => select_track(state, None),
        Op::Back => state.sequencer.keys = false,
        Op::SeqSwitch => {
            let tab = &state.sequencer;
            let t = tab.cursor.track;
            let unfolded = (tab.on() == On::Steps).then_some(t);
            select_track(state, unfolded);
        }
        _ => return false,
    }
    true
}
