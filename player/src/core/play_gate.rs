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
//!   status line names what preparation is left.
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
use super::{Effect, Job, Rhythm, State};

/// A queued track waiting for its preparation to finish before playback
/// starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPlay {
    /// Its row in `state.queue.paths`.
    pub index: usize,
    /// Its file path, kept to follow queue edits and removals.
    pub path: PathBuf,
}

/// Active preparation jobs not yet finished for queue row `index`.
pub fn jobs_left(state: &State, index: usize) -> Vec<Job> {
    let Some(path) = state.queue.paths.get(index) else {
        return Vec::new();
    };
    jobs_left_for_path(state, path)
}

/// Active preparation jobs not yet finished for `path`.
pub fn jobs_left_for_path(state: &State, path: &Path) -> Vec<Job> {
    state
        .preparing
        .iter()
        .copied()
        .filter(|&job| state.prepares(job) && !job_ready(state, path, job))
        .collect()
}

/// Whether queue row `index` is fully prepared and ready to play.
pub fn is_ready(state: &State, index: usize) -> bool {
    jobs_left(state, index).is_empty()
}

/// Whether `job` is done for `path` for playback gating.
///
/// Mirrors [`work::job_done`], and also accounts for the first action that
/// queues and plays a song before [`work::prepare`] has populated
/// `state.prepared.recipe`.
fn job_ready(state: &State, path: &Path, job: Job) -> bool {
    if job == Job::Rhythm
        && state.prepared.recipe.is_none()
        && state.prepared.order.is_empty()
        && state.config.bpm
    {
        if state
            .working
            .get(path)
            .is_some_and(|jobs| jobs.contains(&Job::Rhythm))
        {
            return false;
        }
        if let Some(recipe) = work::rhythm_recipe(state) {
            let told = state
                .ready
                .get(path)
                .is_some_and(|jobs| jobs.contains(&Job::Rhythm));
            return told
                || match state.rhythm.get(path) {
                    Some(Rhythm::Failed) => true,
                    Some(Rhythm::Ready(_)) => !recipe.stems,
                    _ => false,
                };
        }
        return true;
    }
    work::job_done(state, path, job)
}

/// Human-readable summary of the jobs in `left` still remaining for `path`.
pub fn describe_left(state: &State, path: &Path, left: &[Job]) -> String {
    left.iter()
        .map(|&job| work::job_words(state, path, job))
        .collect::<Vec<_>>()
        .join("; ")
}

/// The status line shown while a song is waiting for preparation before
/// playing.
pub fn line(state: &State) -> Option<String> {
    let pending = state.pending_play.as_ref()?;
    let left = jobs_left_for_path(state, &pending.path);
    if left.is_empty() {
        return None;
    }
    Some(waiting_line(state, &pending.path, &left))
}

fn waiting_line(state: &State, path: &Path, left: &[Job]) -> String {
    let title = shown_title(state, path);
    let what = describe_left(state, path, left);
    format!("Preparing {title} before playing: {what}")
}

/// Requests playback of queue row `index`: starts immediately if prepared,
/// else holds it in [`State::pending_play`] and reports what preparation is
/// left. Returns `true` when playback was started immediately.
pub(crate) fn play(state: &mut State, index: usize, fx: &mut Vec<Effect>) -> bool {
    if index >= state.queue.paths.len() {
        return false;
    }
    let left = jobs_left(state, index);
    if left.is_empty() {
        cancel(state);
        start_now(state, index, fx);
        true
    } else {
        hold(state, index, &left);
        false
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

/// Holds queue row `index` until its remaining preparation jobs `left` finish.
pub(crate) fn hold(state: &mut State, index: usize, left: &[Job]) {
    let Some(path) = state.queue.paths.get(index).cloned() else {
        return;
    };
    let msg = waiting_line(state, &path, left);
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

/// Cuts to the next track (`Op::Skip` without a transition), gating it if
/// unprepared.
pub(crate) fn next_cut(state: &mut State, fx: &mut Vec<Effect>) {
    let target = state
        .pending_play
        .as_ref()
        .map(|p| p.index + 1)
        .or_else(|| state.playing.track.as_ref().map(|t| t.index + 1))
        .or_else(|| state.queue.current.map(|c| c + 1));
    if let Some(idx) = target.filter(|&i| i < state.queue.paths.len()) {
        let left = jobs_left(state, idx);
        if !left.is_empty() {
            hold(state, idx, &left);
            return;
        }
        if state.pending_play.is_some() {
            cancel(state);
            start_now(state, idx, fx);
            return;
        }
    }
    cancel(state);
    fx.push(Effect::Engine(Command::Next));
}

/// Goes to the previous track (`Op::Previous`), gating it if unprepared.
pub(crate) fn previous(state: &mut State, fx: &mut Vec<Effect>) {
    let target = state
        .pending_play
        .as_ref()
        .map(|p| p.index.saturating_sub(1))
        .or_else(|| {
            state
                .playing
                .track
                .as_ref()
                .map(|t| t.index.saturating_sub(1))
        })
        .or_else(|| state.queue.current.map(|c| c.saturating_sub(1)));
    if let Some(idx) = target.filter(|&i| i < state.queue.paths.len()) {
        let left = jobs_left(state, idx);
        if !left.is_empty() {
            hold(state, idx, &left);
            return;
        }
        if state.pending_play.is_some() {
            cancel(state);
            start_now(state, idx, fx);
            return;
        }
    }
    cancel(state);
    fx.push(Effect::Engine(Command::Previous));
}

/// Called when the engine holds at a track's end (`Event::Held`) outside
/// Karaoke mode because the next track was not prepared yet.
pub(crate) fn held_at_end(state: &mut State, index: usize) {
    let Some(path) = state.queue.paths.get(index).cloned() else {
        return;
    };
    state.queue.current = Some(index);
    let left = jobs_left_for_path(state, &path);
    if !left.is_empty() {
        state.info(waiting_line(state, &path, &left));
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
        .playing
        .track
        .as_ref()
        .map(|t| t.index)
        .or(state.hold_for);
    let Some(next) = active.map(|i| i + 1) else {
        return false;
    };
    next < state.queue.paths.len() && !jobs_left(state, next).is_empty()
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
        } else if jobs_left_for_path(state, &pending.path).is_empty() {
            cancel(state);
            start_now(state, pending.index, fx);
        }
    }
    sync_hold(state, fx);
}
