//! Tests for the single prepare-before-play gate (`core::play_gate`):
//! - Starting an unprepared track holds playback, moves it to the front of
//!   preparation priority, shows one clear status line, and auto-starts once
//!   its last active preparation job finishes.
//! - Story Mode on gates on `Job::Story`; Story Mode off does not.
//! - Stopping, picking another prepared track, or removing the waiting track
//!   cancels the pending wait cleanly.
//! - Browser preview bypasses the gate and plays immediately.
//! - Transitions never arm or skip-mix into an unprepared next track.
//! - Queue advance holds at track end for an unprepared next track and
//!   releases the hold if it finishes preparing in time.
//! - Empty `state.preparing` (or all active jobs ready) starts immediately.

use std::path::{Path, PathBuf};

use jodel_playback::{Command, Event, PlayState, TrackStart};
use jodeldiplom::browser::{Entry, EntryKind};
use jodeldiplom::config::Config;
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::play_gate::PendingPlay;
use jodeldiplom::core::preview::{Ctrl, Preview, HOLD_MS};
use jodeldiplom::core::transition::Status;
use jodeldiplom::core::{update, Action, Effect, Gpu, Job, Side, State, MESSAGE_MS};
use jodeldiplom::view::bottom::Bar;

use crate::common;

fn engine(fx: &[Effect]) -> Vec<Command> {
    fx.iter()
        .filter_map(|e| match e {
            Effect::Engine(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

fn prepare_order(fx: &[Effect]) -> Option<Vec<PathBuf>> {
    fx.iter().rev().find_map(|e| match e {
        Effect::Prepare(order, _) => Some(order.clone()),
        _ => None,
    })
}

fn want_rhythm(fx: &[Effect]) -> Option<Vec<PathBuf>> {
    fx.iter().rev().find_map(|e| match e {
        Effect::WantRhythm(paths, _) => Some(paths.clone()),
        _ => None,
    })
}

/// The songs whose stories were last asked for, and whether the first is
/// held to play.
fn want_stories(fx: &[Effect]) -> Option<(Vec<PathBuf>, bool)> {
    fx.iter().rev().find_map(|e| match e {
        Effect::WantStories { songs, held } => {
            Some((songs.iter().map(|s| s.path.clone()).collect(), *held))
        }
        _ => None,
    })
}

fn mark_ready(state: &mut State, path: &Path, jobs: &[Job]) {
    let entry = state.ready.entry(path.to_path_buf()).or_default();
    for &job in jobs {
        if !entry.contains(&job) {
            entry.push(job);
        }
    }
}

fn ready_action(path: &Path, job: Job) -> Action {
    Action::Ready {
        path: path.to_path_buf(),
        job,
        facts: None,
    }
}

fn track_started(state: &State, index: usize) -> Action {
    let now = common::now_track(44_100, state.config.settings(), index);
    Action::Engine(Event::TrackStarted(Box::new(TrackStart {
        index: now.index,
        info: now.info,
        route: now.route,
        output: now.output,
        device: now.device,
        output_frame: 0,
        from_frame: 0,
        head: 0,
    })))
}

fn gated_state(jobs: &[Job], story_mode: bool) -> (State, Vec<PathBuf>) {
    let config = Config {
        story_mode,
        ..Config::default()
    };
    let mut state = State::new(PathBuf::from("/music"), config);
    state.gpu = Gpu::Present("Test GPU".into());
    state.preparing = jobs.to_vec();
    let paths: Vec<PathBuf> = ["01 Alpha.flac", "02 Beta.flac", "03 Gamma.flac"]
        .into_iter()
        .map(|name| PathBuf::from("/music").join(name))
        .collect();
    state.browser.loading = false;
    state.browser.entries = paths
        .iter()
        .map(|path| Entry {
            name: path.file_name().unwrap().to_string_lossy().into_owned(),
            path: path.clone(),
            kind: EntryKind::File,
            relative: None,
        })
        .collect();
    state.queue.paths = paths.clone();
    state.side = Side::Queue;
    common::fit(&mut state, 120, 40);
    // Sync initial preparation recipe so pre-marked ready tracks keep Job::Rhythm.
    update(&mut state, Action::Tick(0));
    (state, paths)
}

#[test]
fn unprepared_track_is_held_prioritized_and_auto_starts_when_ready() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics, Job::Story], true);
    state.queue.cursor = 2;

    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(
        !engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::Play(_) | Command::Next | Command::Previous)),
        "unprepared track must not start playing: {fx:?}"
    );
    assert_eq!(
        state.pending_play,
        Some(PendingPlay {
            index: 2,
            path: paths[2].clone(),
        })
    );
    assert_eq!(
        prepare_order(&fx).as_deref(),
        Some(&[paths[2].clone(), paths[0].clone(), paths[1].clone()][..]),
        "waiting track moves to the front of preparation priority"
    );
    assert_eq!(
        want_rhythm(&fx).as_deref().and_then(|v| v.first()),
        Some(&paths[2]),
        "waiting track is prioritized first for rhythm analysis"
    );

    let msg = state.message.as_ref().expect("status message").text.clone();
    assert!(msg.contains("Preparing"), "{msg}");
    assert!(msg.contains("analysis"), "{msg}");
    assert!(msg.contains("lyrics"), "{msg}");
    assert!(msg.contains("story"), "{msg}");

    // Even after a transient message expires, the bottom bar continues to
    // display the live preparation status line while waiting.
    let later = state.now_ms + MESSAGE_MS + 1_000;
    update(&mut state, Action::Tick(later));
    let bar_msg = Bar::of(&state, 1000.0, false).message;
    assert!(bar_msg.contains("Preparing"), "{bar_msg}");
    assert!(bar_msg.contains("story"), "{bar_msg}");

    // Finish Rhythm: still held for Lyrics and Story.
    let fx = update(&mut state, ready_action(&paths[2], Job::Rhythm));
    assert!(engine(&fx).is_empty(), "still waiting on lyrics + story");
    assert!(state.pending_play.is_some());
    let bar_msg = Bar::of(&state, 1000.0, false).message;
    assert!(!bar_msg.contains("analysis"), "{bar_msg}");
    assert!(bar_msg.contains("lyrics"), "{bar_msg}");
    assert!(bar_msg.contains("story"), "{bar_msg}");

    // Finish Lyrics: its story asked for first, as the song held to play
    // (a round under way gives way to it); still held for Story.
    let fx = update(&mut state, ready_action(&paths[2], Job::Lyrics));
    assert!(engine(&fx).is_empty(), "still waiting on story");
    assert_eq!(want_stories(&fx), Some((vec![paths[2].clone()], true)));
    let bar_msg = Bar::of(&state, 1000.0, false).message;
    assert!(!bar_msg.contains("lyrics"), "{bar_msg}");
    assert!(bar_msg.contains("story"), "{bar_msg}");

    // Finish Story: playback starts automatically!
    let fx = update(&mut state, ready_action(&paths[2], Job::Story));
    assert!(state.pending_play.is_none());
    assert!(
        engine(&fx).contains(&Command::Play(2)),
        "auto-starts once final prep job finishes: {fx:?}"
    );
    // Held no more: its story asked for as any other's.
    let fx = update(&mut state, Action::Tick(later + 1));
    assert_eq!(want_stories(&fx), Some((vec![paths[2].clone()], false)));
}

#[test]
fn story_mode_off_does_not_wait_for_story() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics, Job::Story], false);
    state.queue.cursor = 1;

    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(!engine(&fx).contains(&Command::Play(1)));
    let msg = state.message.as_ref().unwrap().text.clone();
    assert!(!msg.contains("story"), "story mode is off: {msg}");

    update(&mut state, ready_action(&paths[1], Job::Rhythm));
    let fx = update(&mut state, ready_action(&paths[1], Job::Lyrics));
    assert!(state.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Play(1)));
}

#[test]
fn stop_picking_another_prepared_track_or_removing_cancels_pending_wait() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);

    // 1. Stop cancels wait.
    state.queue.cursor = 2;
    update(&mut state, Action::Op(Op::Open));
    assert!(state.pending_play.is_some());
    let fx = update(&mut state, Action::Op(Op::Stop));
    assert!(state.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Stop));
    // Finishing track 2 later does not start playback.
    let fx = update(&mut state, ready_action(&paths[2], Job::Rhythm));
    assert!(!engine(&fx).iter().any(|c| matches!(c, Command::Play(_))));

    // 2. Picking another prepared track cancels wait and plays it immediately.
    state.ready.remove(&paths[2]);
    state.queue.cursor = 2;
    update(&mut state, Action::Op(Op::Open));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(2));
    state.queue.cursor = 0;
    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(state.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Play(0)));
    // Finishing track 2 later does not hijack track 0.
    update(&mut state, ready_action(&paths[2], Job::Rhythm));
    let fx = update(&mut state, ready_action(&paths[2], Job::Lyrics));
    assert!(!engine(&fx).iter().any(|c| matches!(c, Command::Play(_))));

    // 3. Removing the waiting track from the queue cancels the wait.
    state.ready.remove(&paths[1]);
    state.queue.cursor = 1;
    update(&mut state, Action::Op(Op::Open));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(1));
    update(&mut state, Action::Op(Op::QueueRemove));
    assert!(state.pending_play.is_none());
}

#[test]
fn browser_preview_plays_immediately_for_unprepared_track() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    state.side = Side::Browser;
    state.browser.cursor = 1;

    update(&mut state, Action::Ctrl(Ctrl::Pressed));
    let due = state.now_ms + HOLD_MS + 10;
    let fx = update(&mut state, Action::Tick(due));

    assert!(state.pending_play.is_none(), "preview is never gated");
    assert!(
        fx.iter()
            .any(|e| matches!(e, Effect::Preview(Preview::Play { path }) if *path == paths[1])),
        "browser preview starts immediately even when unprepared: {fx:?}"
    );
}

#[test]
fn transitions_do_not_arm_or_skip_mix_into_unprepared_next_track() {
    let mut state = common::transition_state(120, 40);
    state.preparing = vec![Job::Rhythm, Job::Lyrics];
    let playing = state.queue.paths[1].clone();
    let next = state.queue.paths[2].clone();
    mark_ready(&mut state, &playing, &[Job::Rhythm, Job::Lyrics]);
    // Track 2 has Rhythm ready, but NOT Lyrics yet.
    mark_ready(&mut state, &next, &[Job::Rhythm]);

    // Set cues on both tracks.
    state.side = Side::Transition;
    update(&mut state, Action::Op(Op::Up));
    update(&mut state, Action::Op(Op::Accept));
    update(&mut state, Action::Op(Op::Down));
    update(&mut state, Action::Op(Op::Accept));

    // Trying to arm (`g` / Op::TransitionGo) is refused while next track is unprepared.
    let fx = update(&mut state, Action::Op(Op::TransitionGo));
    assert!(
        !engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::Transition(_))),
        "must not arm into unprepared next track: {fx:?}"
    );
    assert_eq!(state.transition.draft.status, Status::Draft);
    let msg = state
        .message
        .as_ref()
        .expect("refusal message")
        .text
        .clone();
    assert!(msg.contains("still being prepared"), "{msg}");
    assert!(msg.contains("lyrics"), "{msg}");

    // `Op::Skip` with `skip_mix = true` also does NOT start a transition into
    // an unprepared next track: it holds and prioritizes track 2 instead.
    state.config.skip_mix = true;
    let fx = update(&mut state, Action::Op(Op::Skip));
    assert!(
        !engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::Transition(_) | Command::Next | Command::Play(_))),
        "skip_mix must not transition or cut into unprepared track: {fx:?}"
    );
    assert_eq!(
        state.pending_play,
        Some(PendingPlay {
            index: 2,
            path: next.clone(),
        })
    );
    assert_eq!(
        prepare_order(&fx).as_deref().and_then(|v| v.first()),
        Some(&next)
    );

    // Once track 2 finishes Lyrics (with pending wait cleared), arming succeeds.
    state.pending_play = None;
    update(&mut state, ready_action(&next, Job::Lyrics));
    let fx = update(&mut state, Action::Op(Op::TransitionGo));
    assert!(
        engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::Transition(_))),
        "once prepared, transition arms normally: {fx:?}"
    );
}

#[test]
fn queue_advance_holds_at_end_for_unprepared_next_track_and_releases_when_ready() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    // Track 1 is NOT prepared yet.

    state.queue.cursor = 0;
    let fx = update(&mut state, Action::Op(Op::Open));
    let cmds = engine(&fx);
    let hold_pos = cmds
        .iter()
        .position(|c| *c == Command::HoldAtEnd(true))
        .expect("HoldAtEnd(true) sent before Play when next track is unprepared");
    let play_pos = cmds
        .iter()
        .position(|c| *c == Command::Play(0))
        .expect("Play(0) sent for prepared track 0");
    assert!(
        hold_pos < play_pos,
        "HoldAtEnd(true) precedes Play(0): {cmds:?}"
    );

    // Track 0 starts and plays to its end; engine emits Event::Held { index: 1 }.
    let started = track_started(&state, 0);
    update(&mut state, started);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    let fx = update(&mut state, Action::Engine(Event::Held { index: 1 }));
    assert_eq!(
        state.pending_play,
        Some(PendingPlay {
            index: 1,
            path: paths[1].clone(),
        })
    );
    assert_eq!(
        prepare_order(&fx).as_deref().and_then(|v| v.first()),
        Some(&paths[1])
    );

    // Track 1 finishes preparing -> auto-starts!
    update(&mut state, ready_action(&paths[1], Job::Rhythm));
    let fx = update(&mut state, ready_action(&paths[1], Job::Lyrics));
    assert!(state.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Play(1)));

    // Second scenario: track 1 is playing and track 2 finishes preparing BEFORE
    // track 1 ends -> HoldAtEnd(false) is sent so advance is seamless.
    let started = track_started(&state, 1);
    update(&mut state, started);
    assert!(state.hold_sent, "holding because track 2 is unprepared");
    update(&mut state, ready_action(&paths[2], Job::Rhythm));
    let fx = update(&mut state, ready_action(&paths[2], Job::Lyrics));
    assert!(!state.hold_sent);
    assert!(
        engine(&fx).contains(&Command::HoldAtEnd(false)),
        "releases hold once next track finishes preparing: {fx:?}"
    );
}

#[test]
fn next_previous_gate_unprepared_tracks_and_empty_preparing_starts_immediately() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[1], &[Job::Rhythm, Job::Lyrics]);
    state.queue.current = Some(1);
    state.playing.track = Some(common::now_track(44_100, state.config.settings(), 1));
    state.playing.state = PlayState::Playing;
    state.config.skip_mix = false;

    // Next (`Op::Skip` cut) into unprepared track 2 holds it.
    let fx = update(&mut state, Action::Op(Op::Skip));
    assert!(!engine(&fx).contains(&Command::Next));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(2));

    // Previous (`Op::Previous`) from track 1 into unprepared track 0 holds it.
    state.pending_play = None;
    let fx = update(&mut state, Action::Op(Op::Previous));
    assert!(!engine(&fx).contains(&Command::Previous));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(0));

    // Clean test compatibility: when `state.preparing` is empty, playback
    // starts immediately without gating.
    let (mut empty_prep, _) = gated_state(&[], false);
    empty_prep.queue.cursor = 2;
    let fx = update(&mut empty_prep, Action::Op(Op::Open));
    assert!(empty_prep.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Play(2)));
}

#[test]
fn hold_for_takes_precedence_over_playing_track_and_survives_stale_track_started() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    mark_ready(&mut state, &paths[1], &[Job::Rhythm, Job::Lyrics]);
    // Track 2 is NOT ready.

    // Start track 0: next track (1) is ready, so no hold is sent.
    let started0 = track_started(&state, 0);
    update(&mut state, started0);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    assert!(!state.hold_sent);

    // Cut to ready track 1 while track 0 is still reported as playing:
    // hold_for(1) must take precedence over playing.track(0) so HoldAtEnd(true)
    // is sent BEFORE Command::Next (because track 2 is unprepared).
    state.config.skip_mix = false;
    let fx = update(&mut state, Action::Op(Op::Skip));
    let cmds = engine(&fx);
    let hold_pos = cmds
        .iter()
        .position(|c| *c == Command::HoldAtEnd(true))
        .expect("HoldAtEnd(true) sent before Command::Next");
    let next_pos = cmds
        .iter()
        .position(|c| *c == Command::Next)
        .expect("Command::Next sent for ready track 1");
    assert!(
        hold_pos < next_pos,
        "HoldAtEnd(true) must precede Command::Next: {cmds:?}"
    );

    // A stale TrackStarted(0) must NOT clear hold_for = Some(1) or drop the hold.
    let stale0 = track_started(&state, 0);
    let fx = update(&mut state, stale0);
    assert!(
        state.hold_sent,
        "stale TrackStarted(0) must keep HoldAtEnd(true): {fx:?}"
    );
    assert!(!engine(&fx).contains(&Command::HoldAtEnd(false)));

    // Once TrackStarted(1) arrives, hold_for clears and playing.track(1) sustains the hold.
    let started1 = track_started(&state, 1);
    update(&mut state, started1);
    assert!(state.hold_sent);
}

#[test]
fn queue_edit_and_undo_send_hold_at_end_before_engine_queue_command() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    mark_ready(&mut state, &paths[1], &[Job::Rhythm, Job::Lyrics]);
    // Track 2 is NOT ready.

    let started0 = track_started(&state, 0);
    update(&mut state, started0);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    assert!(!state.hold_sent);

    // Removing ready track 1 exposes unprepared track 2 as next:
    // HoldAtEnd(true) must precede Command::Remove(1).
    state.side = Side::Queue;
    state.queue.cursor = 1;
    let fx = update(&mut state, Action::Op(Op::QueueRemove));
    let cmds = engine(&fx);
    let hold_pos = cmds
        .iter()
        .position(|c| *c == Command::HoldAtEnd(true))
        .expect("HoldAtEnd(true) sent when edit exposes unprepared successor");
    let remove_pos = cmds
        .iter()
        .position(|c| *c == Command::Remove(1))
        .expect("Command::Remove(1) sent");
    assert!(
        hold_pos < remove_pos,
        "HoldAtEnd(true) must precede Command::Remove(1): {cmds:?}"
    );

    // Undo restores ready track 1 next (releasing hold); redo re-exposes
    // unprepared track 2 via put_back -> HoldAtEnd(true) must precede Command::Arrange.
    let fx = update(&mut state, Action::Op(Op::Undo));
    assert!(engine(&fx).contains(&Command::HoldAtEnd(false)));
    assert!(!state.hold_sent);

    let fx = update(&mut state, Action::Op(Op::Redo));
    let cmds = engine(&fx);
    let hold_pos = cmds
        .iter()
        .position(|c| *c == Command::HoldAtEnd(true))
        .expect("HoldAtEnd(true) sent on redo");
    let arrange_pos = cmds
        .iter()
        .position(|c| matches!(c, Command::Arrange(_)))
        .expect("Command::Arrange sent on redo");
    assert!(
        hold_pos < arrange_pos,
        "HoldAtEnd(true) must precede Command::Arrange: {cmds:?}"
    );
}

#[test]
fn gpu_looking_gates_rhythm_until_gpu_known_and_prepared() {
    let (mut state, paths) = gated_state(&[Job::Rhythm], false);
    state.gpu = Gpu::Looking;
    state.prepared.recipe = None;
    state.prepared.order.clear();
    state.config.bpm = true;

    state.queue.cursor = 0;
    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(
        !engine(&fx).iter().any(|c| matches!(c, Command::Play(_))),
        "must not start playback while Gpu::Looking with stems enabled: {fx:?}"
    );
    assert_eq!(
        state.pending_play,
        Some(PendingPlay {
            index: 0,
            path: paths[0].clone(),
        })
    );

    // GPU becomes known -> still held until Rhythm finishes.
    let fx = update(&mut state, Action::Gpu("Test GPU".into()));
    assert!(!engine(&fx).iter().any(|c| matches!(c, Command::Play(_))));
    assert!(state.pending_play.is_some());

    // Rhythm finishes -> auto-starts playback.
    let fx = update(&mut state, ready_action(&paths[0], Job::Rhythm));
    assert!(state.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Play(0)));
}

#[test]
fn skip_with_pending_play_and_held_at_end_preserve_pending_play() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    mark_ready(&mut state, &paths[2], &[Job::Rhythm, Job::Lyrics]);
    // Track 1 is NOT ready.

    let started0 = track_started(&state, 0);
    update(&mut state, started0);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    state.config.skip_mix = true;

    // First skip holds unprepared track 1.
    let fx = update(&mut state, Action::Op(Op::Skip));
    assert!(!engine(&fx)
        .iter()
        .any(|c| matches!(c, Command::Play(_) | Command::Next)));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(1));

    // A late Event::Held for another track must NOT overwrite an existing pending_play.
    update(&mut state, Action::Engine(Event::Held { index: 0 }));
    assert_eq!(
        state.pending_play,
        Some(PendingPlay {
            index: 1,
            path: paths[1].clone(),
        })
    );

    // Pressing Skip again while pending_play is set (even with skip_mix = true)
    // falls through to next_cut, advancing past track 1 directly to ready track 2.
    let fx = update(&mut state, Action::Op(Op::Skip));
    assert!(state.pending_play.is_none());
    assert!(
        engine(&fx).contains(&Command::Play(2)),
        "second skip should advance past held track 1 to ready track 2: {fx:?}"
    );
}

#[test]
fn skip_while_waiting_on_last_track_keeps_waiting_and_never_plays_unchecked_middle() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    // Tracks 1 and 2 are NOT ready.
    let started0 = track_started(&state, 0);
    update(&mut state, started0);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    state.config.skip_mix = false;

    // Request unprepared track 2 (the last row): it waits in pending_play.
    state.side = Side::Queue;
    state.queue.cursor = 2;
    let fx = update(&mut state, Action::Op(Op::Open));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(2));
    assert!(!engine(&fx)
        .iter()
        .any(|c| matches!(c, Command::Play(_) | Command::Next)));

    // Pressing Skip while waiting on the last row must keep waiting on row 2
    // and must NOT send Command::Next (which would play unchecked row 1).
    let fx = update(&mut state, Action::Op(Op::Skip));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(2));
    assert!(
        !engine(&fx)
            .iter()
            .any(|c| matches!(c, Command::Play(_) | Command::Next)),
        "must not leak unchecked Command::Next while waiting on last row: {fx:?}"
    );
}

#[test]
fn rapid_double_skip_gates_second_target_and_track_started_clears_stale_hold() {
    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    mark_ready(&mut state, &paths[1], &[Job::Rhythm, Job::Lyrics]);
    // Track 2 is NOT ready.
    let started0 = track_started(&state, 0);
    update(&mut state, started0);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    state.config.skip_mix = false;

    // First Skip checks ready track 1, sets hold_for = Some(1), and sends Command::Next.
    let fx1 = update(&mut state, Action::Op(Op::Skip));
    assert!(engine(&fx1).contains(&Command::Next));
    assert!(state.pending_play.is_none());

    // Second Skip arrives BEFORE TrackStarted(1): must resolve from hold_for(1) -> 2,
    // see that track 2 is unprepared, and hold track 2 instead of sending Command::Next.
    let fx2 = update(&mut state, Action::Op(Op::Skip));
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(2));
    assert!(
        !engine(&fx2)
            .iter()
            .any(|c| matches!(c, Command::Play(_) | Command::Next)),
        "second rapid skip must gate unprepared track 2: {fx2:?}"
    );

    // If track 1 failed to open and engine skipped it, Event::Error { skipped: true }
    // clears hold_for(1) so hold tracking follows TrackStarted(2) cleanly.
    mark_ready(&mut state, &paths[2], &[Job::Rhythm, Job::Lyrics]);
    update(
        &mut state,
        Action::Engine(Event::Error {
            index: Some(1),
            error: jodel_playback::Error::Source {
                path: paths[1].clone(),
                message: "unreadable".into(),
            },
            skipped: true,
        }),
    );
    let started2 = track_started(&state, 2);
    let fx3 = update(&mut state, started2);
    assert!(!state.hold_sent, "hold should clear at last track: {fx3:?}");
}

#[test]
fn rapid_double_skip_keeps_hold_for_second_command_across_intermediate_track_started() {
    let (mut state, mut paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    let track3 = PathBuf::from("/music/04 Delta.flac");
    state.queue.paths.push(track3.clone());
    paths.push(track3);
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);
    mark_ready(&mut state, &paths[1], &[Job::Rhythm, Job::Lyrics]);
    mark_ready(&mut state, &paths[2], &[Job::Rhythm, Job::Lyrics]);
    // Track 3 is NOT ready.

    let started0 = track_started(&state, 0);
    update(&mut state, started0);
    update(&mut state, Action::Engine(Event::State(PlayState::Playing)));
    state.config.skip_mix = false;

    // Skip #1 -> track 1 (ready, successor 2 ready -> HoldAtEnd stays false).
    let fx1 = update(&mut state, Action::Op(Op::Skip));
    assert!(engine(&fx1).contains(&Command::Next));
    assert!(!state.hold_sent);

    // Skip #2 before TrackStarted(1) -> track 2 (ready, successor 3 UNREADY ->
    // HoldAtEnd(true) precedes Play(2)).
    let fx2 = update(&mut state, Action::Op(Op::Skip));
    assert!(engine(&fx2).contains(&Command::HoldAtEnd(true)));
    assert!(engine(&fx2).contains(&Command::Play(2)));
    assert!(state.hold_sent);

    // Intermediate TrackStarted(1) from Skip #1 must NOT clear hold_for(2) or
    // emit HoldAtEnd(false) while Play(2) is still in flight.
    let started1 = track_started(&state, 1);
    let fx3 = update(&mut state, started1);
    assert!(
        state.hold_sent,
        "intermediate TrackStarted(1) must keep HoldAtEnd(true): {fx3:?}"
    );
    assert!(!engine(&fx3).contains(&Command::HoldAtEnd(false)));

    // Once TrackStarted(2) arrives, hold_for clears and playing.track(2) sustains hold.
    let started2 = track_started(&state, 2);
    let fx4 = update(&mut state, started2);
    assert!(state.hold_sent);
    assert!(!engine(&fx4).contains(&Command::HoldAtEnd(false)));
}

#[test]
fn look_strengths_gate_playback_and_retrigger_on_look_edit_regrid_and_lyrics() {
    use jodeldiplom::core::{Facts, LookStrengthStamp, LyricsFacts, SettledLyrics};
    use jodeldiplom::theme::Theme;
    use jodeldiplom::work::look_strengths::LookStrengths;

    static THEME_WITH_LOOK: Theme = Theme {
        look: Some("noir"),
        ..Theme::PLAIN
    };

    let (mut state, paths) = gated_state(&[Job::Rhythm, Job::Lyrics], false);
    state.config.karaoke_theme = &THEME_WITH_LOOK;
    state.look_strengths.enabled = true;
    mark_ready(&mut state, &paths[0], &[Job::Rhythm, Job::Lyrics]);

    // Opening track 0 when look strengths haven't arrived yet must gate playback
    // and ask the look-strengths worker for track 0.
    state.side = Side::Queue;
    state.queue.cursor = 0;
    let fx = update(&mut state, Action::Op(Op::Open));
    assert!(
        !engine(&fx).iter().any(|c| matches!(c, Command::Play(_))),
        "must gate playback until look strengths are verified: {fx:?}"
    );
    assert_eq!(state.pending_play.as_ref().map(|p| p.index), Some(0));
    let (asked_stamp, asked_count) = fx
        .iter()
        .find_map(|e| match e {
            Effect::WantLookStrengths(asks, _) => asks
                .iter()
                .find(|a| a.path == paths[0])
                .map(|a| (a.stamp.clone(), asks.len())),
            _ => None,
        })
        .expect("WantLookStrengths emitted for prepared cached track");
    assert_eq!(asked_count, 1);

    // A stale Action::LookStrengths with a mismatched stamp must be ignored.
    let mut stale_stamp = asked_stamp.clone();
    stale_stamp.looks_hash ^= 1;
    let fx = update(
        &mut state,
        Action::LookStrengths {
            path: paths[0].clone(),
            stamp: stale_stamp,
            strengths: std::sync::Arc::new(LookStrengths::default()),
        },
    );
    assert!(
        state.pending_play.is_some(),
        "stale LookStrengths must not unlock playback: {fx:?}"
    );

    // Delivering Action::LookStrengths with the current stamp unlocks playback.
    let fx = update(
        &mut state,
        Action::LookStrengths {
            path: paths[0].clone(),
            stamp: asked_stamp.clone(),
            strengths: std::sync::Arc::new(LookStrengths::default()),
        },
    );
    assert!(state.pending_play.is_none());
    assert!(engine(&fx).contains(&Command::Play(0)));

    // Editing the theme look changes looks_hash and re-requests WantLookStrengths.
    let mut edited_look = jodel_looks::presets::named("noir")
        .expect("noir preset")
        .clone();
    edited_look.layers[0].mix = 0.42;
    let fx = update(
        &mut state,
        Action::LooksChanged(Box::new(jodeldiplom::store::looks::LooksRead {
            kept: vec![edited_look],
            answered: None,
        })),
    );
    let after_look_edit: LookStrengthStamp = fx
        .iter()
        .find_map(|e| match e {
            Effect::WantLookStrengths(asks, _) => asks
                .iter()
                .find(|a| a.path == paths[0])
                .map(|a| a.stamp.clone()),
            _ => None,
        })
        .expect("look edit must re-trigger WantLookStrengths");
    assert_ne!(after_look_edit.looks_hash, asked_stamp.looks_hash);

    // Settling updated lyrics changes lyrics_print and re-requests WantLookStrengths.
    let fx = update(
        &mut state,
        Action::Ready {
            path: paths[0].clone(),
            job: Job::Lyrics,
            facts: Some(Facts::Lyrics(SettledLyrics {
                how: LyricsFacts::Timed,
                print: 0x1234_5678,
                said: "timed".into(),
            })),
        },
    );
    let after_lyrics: LookStrengthStamp = fx
        .iter()
        .find_map(|e| match e {
            Effect::WantLookStrengths(asks, _) => asks
                .iter()
                .find(|a| a.path == paths[0])
                .map(|a| a.stamp.clone()),
            _ => None,
        })
        .expect("lyric change must re-trigger WantLookStrengths");
    assert_eq!(after_lyrics.lyrics_print, 0x1234_5678);
    assert_ne!(after_lyrics.lyrics_print, after_look_edit.lyrics_print);

    // Toggling tempo off cancels queued look-strength work cleanly.
    let fx = update(&mut state, Action::Op(Op::ToggleBpm));
    assert!(
        fx.iter()
            .any(|e| matches!(e, Effect::WantLookStrengths(asks, _) if asks.is_empty())),
        "turning bpm off must cancel queued look-strength work: {fx:?}"
    );
}
