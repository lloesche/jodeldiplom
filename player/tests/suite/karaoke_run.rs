//! A song's run of the game in Karaoke mode (K3d): "When starting the next
//! song always should reset, in terms of game state." However a song comes
//! to be sung from its start (entering the mode, Next after the result,
//! previous or next in the mode mid-song, a song's end holding the next),
//! nothing of the run before is left: in the core (the score, the streak
//! and its rung, the phrases' tiers, the moments, the demo) and on the
//! stage (the marquee's bulbs, the edges on fire, the rainbow, the bursts,
//! the badge), and Start plays the song shown.

use crate::common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::karaoke_tab as tab;
use jodel_playback::{Command, Event, PlayState};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::shine::{Shone, Tier};
use jodeldiplom::core::singing::Tally;
use jodeldiplom::core::{karaoke, update, Action, Effect, State};
use jodeldiplom::gui::stage::gpu::{Shape, StageFrame};
use jodeldiplom::gui::stage::{Song, Stage, Tint};

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

/// Whether `fx` start track `index` with its count-in.
fn plays(fx: &[Effect], index: usize) -> bool {
    fx.iter()
        .any(|e| matches!(e, Effect::Engine(Command::PlayIn { index: i, .. }) if *i == index))
}

/// Whether `fx` stop the engine.
fn stops(fx: &[Effect]) -> bool {
    fx.contains(&Effect::Engine(Command::Stop))
}

/// Track `index`'s notes made: a line of four words a second each on C4
/// from 2 s, another from 8 s; its singing ready to be scored (as the
/// microphone's thread makes it ready for the song in the mode).
fn notes_for(state: &mut State, index: usize) {
    let fps = 100;
    let mut melody = jodel_rhythm::waveform::Melody {
        cents: vec![0; 20 * fps],
        sure: vec![0; 20 * fps],
    };
    let line = |from: f64| jodel_lyrics::Line {
        words: (0..4)
            .map(|k| jodel_lyrics::Word {
                start: Some(from + f64::from(k)),
                end: Some(from + f64::from(k) + 1.0),
                ..jodel_lyrics::Word::new("la")
            })
            .collect(),
        ..jodel_lyrics::Line::default()
    };
    for from in [2, 8] {
        for i in from * fps..(from + 4) * fps {
            melody.cents[i] = 6000;
            melody.sure[i] = 255;
        }
    }
    let lyrics = Arc::new(jodel_lyrics::Lyrics {
        lines: vec![line(2.0), line(8.0)],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    });
    let path = state.queue.paths[index].clone();
    let waveform = jodeldiplom::core::singing::melodic(&melody);
    state.karaoke.singing.prepare(&path, &lyrics, &waveform);
}

/// The engine's word that track `index` started from its start and plays.
fn heard_from_its_start(state: &mut State, index: usize) {
    let track = common::now_track(44_100, state.config.settings(), index);
    let start = jodel_playback::TrackStart {
        index,
        head: 0,
        info: track.info,
        route: track.route,
        output: track.output,
        device: track.device,
        output_frame: 0,
        from_frame: 0,
    };
    update(state, Action::Engine(Event::TrackStarted(Box::new(start))));
    update(state, Action::Engine(Event::State(PlayState::Playing)));
    state.playing.position = 0.0;
}

/// In the mode, the game on, two songs queued: song `index` started with
/// Next and heard from its start, its notes made.
fn started(index: usize) -> State {
    let mut state = tab();
    state.queue.paths.truncate(2);
    state.queue.current = Some(index);
    state.playing.track = None;
    state.playing.state = PlayState::Stopped;
    op(&mut state, Op::KaraokeEnter);
    assert_eq!(state.karaoke.held, Some(index));
    assert!(plays(&op(&mut state, Op::KaraokeNext), index));
    heard_from_its_start(&mut state, index);
    notes_for(&mut state, index);
    state
}

/// The singer heard in tune from 2 s to `to` seconds, the song where they
/// are; the streak then up past the top rung and the last phrase at the
/// top tier: the game at its loudest (the marquee, the edges on fire).
fn sung_to_the_top(state: &mut State, to: f64) {
    let mut i = 200;
    while f64::from(i) / 100.0 <= to {
        let t = f64::from(i) / 100.0;
        state.karaoke.singing.hear(t, Some(6000.0));
        state.playing.position = t;
        i += 1;
    }
    let singing = &mut state.karaoke.singing;
    assert!(singing.tally.score > 0, "scored");
    singing.tally.streak = Tier::TOP.spec().streak + 3;
    let top = Shone {
        line: 0,
        end: to,
        value: 1.0,
        top: 0.9,
        tier: Some(Tier::TOP),
    };
    singing.decided(to, top);
}

/// The shapes and bursts of the game's tiers and rungs (the rainbow, the
/// lane's glow and flames, the edges on fire, the marquee's bulbs, the
/// slam, their bursts).
const RUN_LOOKS: [&str; 12] = [
    "bands",
    "swirl",
    "glow",
    "blaze",
    "edge fire",
    "bulbs",
    "slam",
    "StepUp",
    "DiscoBalls",
    "Jackpot",
    "CoinFlick",
    "SlamDust",
];

/// Each kind of shape and burst in `frame`, counted.
fn kinds(frame: &StageFrame) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let shapes = (frame
        .behind
        .iter()
        .chain(&frame.instances)
        .chain(&frame.top))
    .chain(&frame.lights)
    .chain(&frame.screen);
    for i in shapes {
        *counts
            .entry(Shape::name_of(i.params[0]).to_owned())
            .or_insert(0) += 1;
    }
    // The screen passes' bits of felt and clay are the marquee's bulbs.
    let bulbs = (frame.screen.iter())
        .filter(|i| i.is(Shape::FeltBit) || i.is(Shape::ClayBit))
        .count();
    if bulbs > 0 {
        *counts.entry("bulbs".to_owned()).or_insert(0) += bulbs;
    }
    let sprays = (frame.sprays.iter().chain(&frame.light_sprays)).chain(&frame.under_sprays);
    for s in sprays {
        *counts.entry(format!("{:?}", s.kind)).or_insert(0) += 1;
    }
    counts
}

/// The run's looks among `counts`.
fn run_looks(counts: &BTreeMap<String, usize>) -> Vec<&str> {
    RUN_LOOKS
        .into_iter()
        .filter(|k| counts.get(*k).is_some_and(|&n| n > 0))
        .collect()
}

/// `stage` (the window's, kept from frame to frame) drawing `state` from
/// `from` to `to` seconds into the song, at 60 frames a second, as the
/// window does: every kind drawn, counted over the frames.
fn draw(stage: &mut Stage, state: &State, (from, to): (f64, f64)) -> BTreeMap<String, usize> {
    let mut all = BTreeMap::new();
    let mut t = from;
    while t <= to {
        let picture = jodeldiplom::view::karaoke::picture(state, 0.1, t);
        let song = Song::of(state, None, jodel_looks::Signals::QUIET, None);
        let lane = jodeldiplom::gui::stage::wanted(state);
        let area = (0.0, 0.0, 1600.0, 900.0);
        let frame = stage.scene((&song, lane), &picture, area, (t, 1.0 / 60.0), &Tint::STAGE);
        for (k, n) in frame.as_ref().map(kinds).unwrap_or_default() {
            *all.entry(k).or_insert(0) += n;
        }
        t += 1.0 / 60.0;
    }
    all
}

/// Nothing of a run is left in the core: no score, streak or rung, no
/// moment, no phrase's tier, nothing heard, no demo.
fn nothing_of_the_run(state: &State) {
    let singing = &state.karaoke.singing;
    assert_eq!(singing.tally, Tally::default());
    assert!(singing.happenings().is_empty() && singing.heard.is_empty());
    assert_eq!((singing.rung(), singing.tier(true)), (None, None));
    assert!(!state.karaoke.demo.held());
}

/// The score the stage shows: none, or nothing scored.
fn score_shown(state: &State) -> Option<u32> {
    let picture = jodeldiplom::view::karaoke::picture(state, 0.1, 0.0);
    picture.score.map(|s| s.points)
}

/// Previous mid-song in the mode (the controls' button, or `P`): the song
/// before is held at its start with nothing of the run sung: no score, no
/// marquee, no fire; Start plays it. Next (the controls' button) holds the
/// song sung before again, as clean (its score 0, its lane bare); Start
/// plays it.
#[test]
fn a_song_changed_mid_run_leaves_nothing_of_the_run() {
    let mut state = started(1);
    let mut stage = Stage::default();
    sung_to_the_top(&mut state, 5.0);
    let loud = draw(&mut stage, &state, (4.0, 5.5));
    for look in ["bulbs", "edge fire", "bands"] {
        assert!(run_looks(&loud).contains(&look), "{look}: {loud:?}");
    }
    let starts = state.karaoke.singing.starts();

    // Previous: song 0 held at its start, the engine stopped.
    let fx = op(&mut state, Op::Previous);
    assert!(stops(&fx) && state.karaoke.held == Some(0));
    update(
        &mut state,
        Action::Engine(Event::TrackEnded {
            index: 1,
            finished: false,
        }),
    );
    update(&mut state, Action::Engine(Event::State(PlayState::Stopped)));
    assert!(state.karaoke.singing.starts() > starts);
    nothing_of_the_run(&state);
    assert_eq!(karaoke::awaited(&state), Some(0));
    assert_eq!(score_shown(&state), None, "song 0 has no singing yet");
    let shown = draw(&mut stage, &state, (0.0, 0.5));
    assert!(run_looks(&shown).is_empty(), "{shown:?}");

    // Next: song 1 held again, as clean; its notes are still made.
    let fx = op(&mut state, Op::Skip);
    assert!(stops(&fx) && state.karaoke.held == Some(1));
    nothing_of_the_run(&state);
    assert!(state.karaoke.singing.is_of(&state.queue.paths[1]));
    assert_eq!(score_shown(&state), Some(0));
    let shown = draw(&mut stage, &state, (0.0, 0.5));
    assert!(run_looks(&shown).is_empty(), "{shown:?}");

    // Start plays it, its count-in under way, the stage as bare.
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(plays(&fx, 1) && state.karaoke.countdown.is_some());
    heard_from_its_start(&mut state, 1);
    let shown = draw(&mut stage, &state, (0.0, 1.5));
    assert!(run_looks(&shown).is_empty(), "{shown:?}");
    assert_eq!(score_shown(&state), Some(0));

    // And Start on the song before, once it is held, plays that one.
    op(&mut state, Op::Previous);
    update(&mut state, Action::Engine(Event::State(PlayState::Stopped)));
    let fx = op(&mut state, Op::KaraokeNext);
    assert!(plays(&fx, 0), "{fx:?}");
}

/// The result shown after a song sung at the top, then Next: the next song
/// starts with nothing of the run before on the stage (no marquee, no
/// fire, no rainbow, no badge) until it scores a phrase of its own, its
/// score at 0.
#[test]
fn after_the_result_the_next_song_starts_with_a_bare_stage() {
    let mut state = started(0);
    let mut stage = Stage::default();
    sung_to_the_top(&mut state, 5.0);
    let loud = draw(&mut stage, &state, (4.0, 5.5));
    for look in ["bulbs", "edge fire", "bands"] {
        assert!(run_looks(&loud).contains(&look), "{look}: {loud:?}");
    }
    // Played out: its result shows, the next song held.
    update(
        &mut state,
        Action::Engine(Event::TrackEnded {
            index: 0,
            finished: true,
        }),
    );
    update(&mut state, Action::Engine(Event::Held { index: 1 }));
    update(&mut state, Action::Engine(Event::State(PlayState::Stopped)));
    assert!(karaoke::result_shown(&state).is_some());
    draw(&mut stage, &state, (0.0, 0.5));
    // Next completes the reveal; Next again starts the song.
    op(&mut state, Op::KaraokeNext);
    assert!(plays(&op(&mut state, Op::KaraokeNext), 1));
    nothing_of_the_run(&state);
    // Its count-in, then heard, its notes made: nothing of the run before
    // until its first phrase (from 2 s).
    let lead = draw(&mut stage, &state, (-3.0, -0.1));
    assert!(run_looks(&lead).is_empty(), "{lead:?}");
    heard_from_its_start(&mut state, 1);
    notes_for(&mut state, 1);
    let shown = draw(&mut stage, &state, (0.0, 1.9));
    assert!(run_looks(&shown).is_empty(), "{shown:?}");
    assert_eq!(score_shown(&state), Some(0));
}

/// Entering the mode, and a song's end holding the next, start a run too:
/// whatever was sung before (the demo held, a streak) is gone.
#[test]
fn entering_the_mode_and_a_song_held_start_a_new_run() {
    let mut state = started(0);
    sung_to_the_top(&mut state, 5.0);
    state.karaoke.demo.hold();
    op(&mut state, Op::Back);
    assert!(!karaoke::in_mode(&state));
    op(&mut state, Op::KaraokeEnter);
    assert!(karaoke::in_mode(&state));
    nothing_of_the_run(&state);

    // Sung again, the game off (no result to take it): the next held
    // starts afresh all the same.
    let mut state = started(0);
    state.config.karaoke_game = false;
    sung_to_the_top(&mut state, 5.0);
    update(
        &mut state,
        Action::Engine(Event::TrackEnded {
            index: 0,
            finished: true,
        }),
    );
    update(&mut state, Action::Engine(Event::Held { index: 1 }));
    nothing_of_the_run(&state);
}

/// The scoring started over mid-song otherwise than by a new run: a seek
/// back of more than a second (the singer's next frame from before), or
/// the song's notes made anew (its lyrics edited, timed again): the stage
/// keeps nothing of what was sung before either.
#[test]
fn the_scoring_started_over_mid_song_leaves_a_bare_stage() {
    // A seek back: the next frame heard is from 3 s before the last.
    let mut state = started(0);
    let mut stage = Stage::default();
    sung_to_the_top(&mut state, 5.0);
    let loud = draw(&mut stage, &state, (4.0, 5.5));
    assert!(run_looks(&loud).contains(&"bulbs"), "{loud:?}");
    let starts = state.karaoke.singing.starts();
    state.karaoke.singing.hear(2.0, None);
    state.playing.position = 2.0;
    assert!(state.karaoke.singing.starts() > starts);
    assert_eq!(state.karaoke.singing.tally, Tally::default());
    let shown = draw(&mut stage, &state, (2.0, 2.5));
    assert!(run_looks(&shown).is_empty(), "{shown:?}");

    // The notes made anew mid-song.
    let mut state = started(0);
    let mut stage = Stage::default();
    sung_to_the_top(&mut state, 5.0);
    let loud = draw(&mut stage, &state, (4.0, 5.5));
    assert!(run_looks(&loud).contains(&"bulbs"), "{loud:?}");
    let starts = state.karaoke.singing.starts();
    notes_for(&mut state, 0);
    assert!(state.karaoke.singing.starts() > starts);
    let shown = draw(&mut stage, &state, (5.5, 6.0));
    assert!(run_looks(&shown).is_empty(), "{shown:?}");
}
