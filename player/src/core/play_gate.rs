//! Prepare-before-play gate: a song cannot start playing until every active
//! preparation job in [`State::preparing`] is done for it (stems + analysis,
//! lyrics + timing evidence + singing-score reference, and story when Story
//! Mode is on).
//!
//! Every playback trigger (play, click/enter row, next/previous, queue
//! advance, transition, Karaoke) checks this gate:
//!
//! - When `state.preparing` is empty or every active job for the song is
//!   already done, playback starts immediately.
//! - Otherwise the target song is held in [`State::pending_play`], moved to
//!   the front of preparation priority ([`super::work::prepare`]), and a clear
//!   status line names what preparation is left. Its analysis and stems,
//!   its lyrics' look-up and their timing come next after the step under
//!   way (a hearing, where no lyrics were found, after the timings
//!   waiting); once its lyrics are settled its story is asked for
//!   first, as the song held ([`super::work::want_stories`]), and a story
//!   round under way that did not begin with it gives way to it at its
//!   next safe point, keeping what it made.
//! - As soon as its last remaining job finishes, [`settle`] starts playback
//!   automatically.
//! - Stopping, playing another prepared track, entering Karaoke mode, or
//!   removing the waiting song cancels the wait cleanly.
//! - Browser preview ([`super::preview`]) bypasses this gate so browsing
//!   remains instant.

use std::path::{Path, PathBuf};

use jodel_playback::Command;

use super::browse::shown_title;
use super::karaoke;
use super::queue::Edit;
use super::work;
use super::{Effect, State};

/// A queued track waiting for its preparation to finish before playback
/// starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPlay {
    /// Its row in `state.queue.paths`.
    pub index: usize,
    /// Its file path, kept to follow queue edits and removals.
    pub path: PathBuf,
}

/// Whether queue row `index` is fully prepared and ready to play.
pub fn is_ready(state: &State, index: usize) -> bool {
    waiting_for_index(state, index).is_none()
}

/// Human-readable summary of everything still being prepared for `path`, or
/// `None` when the track is fully prepared.
pub fn waiting_for(state: &State, path: &Path) -> Option<String> {
    let active = state
        .preparing
        .iter()
        .copied()
        .filter(|&job| state.prepares(job));
    work::describe_remaining(state, path, active)
}

/// [`waiting_for`] for queue row `index`.
pub fn waiting_for_index(state: &State, index: usize) -> Option<String> {
    let path = state.queue.paths.get(index)?;
    waiting_for(state, path)
}

/// The status line shown while a song is waiting for preparation before
/// playing.
pub fn line(state: &State) -> Option<String> {
    let pending = state.pending_play.as_ref()?;
    let what = waiting_for(state, &pending.path)?;
    Some(waiting_line(state, &pending.path, &what))
}

fn waiting_line(state: &State, path: &Path, what: &str) -> String {
    let title = shown_title(state, path);
    format!("Preparing {title} before playing: {what}")
}

/// Requests playback of queue row `index`: starts immediately if prepared,
/// else holds it in [`State::pending_play`] and reports what preparation is
/// left. Returns `true` when playback was started immediately.
pub(crate) fn play(state: &mut State, index: usize, fx: &mut Vec<Effect>) -> bool {
    if index >= state.queue.paths.len() {
        return false;
    }
    match waiting_for_index(state, index) {
        None => {
            cancel(state);
            start_now(state, index, fx);
            true
        }
        Some(what) => {
            hold(state, index, &what);
            false
        }
    }
}

/// Starts prepared queue row `index` immediately, ensuring `HoldAtEnd` is
/// synchronized before `Command::Play` so a short track cannot advance into an
/// unprepared successor.
fn start_now(state: &mut State, index: usize, fx: &mut Vec<Effect>) {
    state.hold_for = Some(index);
    sync_hold(state, fx);
    fx.push(Effect::Engine(Command::Play(index)));
}

/// Holds queue row `index` until its remaining preparation (`what`) finishes.
pub(crate) fn hold(state: &mut State, index: usize, what: &str) {
    let Some(path) = state.queue.paths.get(index).cloned() else {
        return;
    };
    let msg = waiting_line(state, &path, what);
    state.pending_play = Some(PendingPlay { index, path });
    state.info(msg);
}

/// Cancels any pending prepare-before-play wait cleanly.
pub(crate) fn cancel(state: &mut State) {
    if state.pending_play.take().is_some()
        && state
            .message
            .as_ref()
            .is_some_and(|m| m.text.starts_with("Preparing "))
    {
        state.message = None;
    }
}

#[derive(Clone, Copy)]
enum StepDir {
    Next,
    Previous,
}

fn step(state: &mut State, fx: &mut Vec<Effect>, dir: StepDir) {
    let command = match dir {
        StepDir::Next => Command::Next,
        StepDir::Previous => Command::Previous,
    };
    let len = state.queue.paths.len();
    if let Some(pending) = &state.pending_play {
        let target = match dir {
            StepDir::Next => {
                let next = pending.index + 1;
                if next >= len {
                    return;
                }
                next
            }
            StepDir::Previous => {
                let Some(prev) = pending.index.checked_sub(1) else {
                    return;
                };
                prev
            }
        };
        if let Some(what) = waiting_for_index(state, target) {
            hold(state, target, &what);
            return;
        }
        cancel(state);
        start_now(state, target, fx);
        return;
    }
    let in_flight = state.hold_for.is_some();
    let base = state
        .hold_for
        .or_else(|| state.playing.track.as_ref().map(|t| t.index))
        .or(state.queue.current);
    if let Some(base) = base {
        let target = match dir {
            StepDir::Next => base + 1,
            StepDir::Previous => base.saturating_sub(1),
        };
        if target >= len {
            if in_flight {
                return;
            }
        } else {
            if let Some(what) = waiting_for_index(state, target) {
                hold(state, target, &what);
                return;
            }
            if in_flight {
                start_now(state, target, fx);
                return;
            }
            state.hold_for = Some(target);
            sync_hold(state, fx);
        }
    }
    fx.push(Effect::Engine(command));
}

/// Cuts to the next track (`Op::Skip` without a transition), gating it if
/// unprepared.
pub(crate) fn next_cut(state: &mut State, fx: &mut Vec<Effect>) {
    step(state, fx, StepDir::Next);
}

/// Goes to the previous track (`Op::Previous`), gating it if unprepared.
pub(crate) fn previous(state: &mut State, fx: &mut Vec<Effect>) {
    step(state, fx, StepDir::Previous);
}

/// Called when the engine holds at a track's end (`Event::Held`) outside
/// Karaoke mode because the next track was not prepared yet.
pub(crate) fn held_at_end(state: &mut State, index: usize) {
    if state.pending_play.is_some() {
        return;
    }
    let Some(path) = state.queue.paths.get(index).cloned() else {
        return;
    };
    state.queue.current = Some(index);
    if let Some(what) = waiting_for(state, &path) {
        state.info(waiting_line(state, &path, &what));
    }
    state.pending_play = Some(PendingPlay { index, path });
}

/// Updates or cancels `state.pending_play` across a user queue edit.
pub(crate) fn queue_edited(state: &mut State, edit: &Edit) {
    let Some(pending) = state.pending_play.as_mut() else {
        return;
    };
    match edit.row_after(pending.index) {
        Some(row) => pending.index = row,
        None => cancel(state),
    }
}

/// Re-validates `state.pending_play` after an external queue replacement
/// (undo/redo or engine `QueueChanged`).
pub(crate) fn sync_queue(state: &mut State) {
    let Some(pending) = state.pending_play.as_mut() else {
        return;
    };
    if state.queue.paths.get(pending.index) == Some(&pending.path) {
        return;
    }
    if let Some(row) = state.queue.paths.iter().position(|p| *p == pending.path) {
        pending.index = row;
    } else {
        cancel(state);
    }
}

/// Whether the engine should hold at the end of the currently playing track:
/// always in Karaoke mode, and whenever the next queued track is not yet
/// prepared.
fn hold_wanted(state: &State) -> bool {
    if karaoke::in_mode(state) {
        return true;
    }
    let active = state
        .hold_for
        .or_else(|| state.playing.track.as_ref().map(|t| t.index));
    let Some(next) = active.map(|i| i + 1) else {
        return false;
    };
    next < state.queue.paths.len() && !is_ready(state, next)
}

/// Sends `Command::HoldAtEnd` whenever the desired hold state changed.
pub(crate) fn sync_hold(state: &mut State, fx: &mut Vec<Effect>) {
    let want = hold_wanted(state);
    if want != state.hold_sent {
        state.hold_sent = want;
        fx.push(Effect::Engine(Command::HoldAtEnd(want)));
    }
}

/// A new engine started: reset hold tracking and send what is due.
pub fn engine_started(state: &mut State, fx: &mut Vec<Effect>) {
    state.hold_sent = false;
    state.hold_for = None;
    sync_hold(state, fx);
}

/// After every action: if a waiting song has finished preparing, start it
/// automatically; and keep the engine's `HoldAtEnd` state in sync with
/// whether the next track is prepared.
pub(crate) fn settle(state: &mut State, fx: &mut Vec<Effect>) {
    if let Some(pending) = state.pending_play.clone() {
        if state.queue.paths.get(pending.index) != Some(&pending.path) {
            cancel(state);
        } else if waiting_for(state, &pending.path).is_none() {
            cancel(state);
            start_now(state, pending.index, fx);
        }
    }
    sync_hold(state, fx);
}
