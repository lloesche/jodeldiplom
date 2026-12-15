//! The song's time as the frames draw it, and the looks with it, keep time
//! with the song as it is heard: the whole player on a memory device
//! playing on the test's time (each window frame 1/60 s, or 1/120 s, of
//! the app's clock and as much played by the device). The time each frame
//! is drawn at ([`App::heard_for_frame`], what the stage, the arrow and the
//! lyrics go by) moves on with the device; the Shader tab's look
//! is read at it over a song whose beats are known, through a pause and a
//! seek.

use crate::common;

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use jodel_looks::Driver;
use jodel_output::mixer::Timebase;
use jodel_output::{Capabilities, SampleFormat, SimClock, SimTime, StreamFormat};
use jodel_playback::{Captures, PlayState};
use jodeldiplom::app::{App, AppClock, AppOptions, MemoryOutput, Output};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::{Action, Rhythmed, Side};
use jodeldiplom::gui::backdrop::music::Song;
use jodeldiplom::gui::backdrop::song_look::{Looks, Under};

const RATE: u32 = 48_000;
const GUARD: Duration = Duration::from_secs(60);

/// Held by each test for its whole: one player at a time. The engine tells
/// the position from its own thread, on the wall clock, and a machine
/// loaded (by the other test's player) delays a report past the frames'
/// tolerance; nothing else is shared between them.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// [`ONE_AT_A_TIME`], held (a test that failed holding it still lets the
/// next go).
fn one_at_a_time() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until the mixer has filled the device for its next period.
fn mixer_waits(device: &SimTime, timebase: impl Fn() -> Timebase) {
    let guard = Instant::now() + GUARD;
    while !timebase().waits_for(device) {
        assert!(Instant::now() < guard, "the mixer fills the device");
        std::thread::yield_now();
    }
}

/// The time of the device `captures` opened first.
fn device_time(captures: &Captures) -> SimTime {
    let guard = Instant::now() + GUARD;
    loop {
        if let Some(c) = captures.list().first() {
            return c.time.clone().expect("a device on the test's time");
        }
        assert!(Instant::now() < guard, "the device opened");
        std::thread::yield_now();
    }
}

/// The window's frames on the test's time, each `frame` device frames
/// long.
struct Window {
    clock: AppClock,
    time: SimTime,
    frame: u64,
}

impl Window {
    /// A frame: its time passes, the device plays it, the app draws:
    /// where the song is heard.
    fn frame(&mut self, app: &mut App) -> f64 {
        let timebase = |a: &App| a.desk().unwrap().master.timebase;
        mixer_waits(&self.time, || timebase(app));
        self.clock.step(Duration::from_nanos(
            self.frame * 1_000_000_000 / u64::from(RATE),
        ));
        self.time.advance(self.frame).unwrap();
        mixer_waits(&self.time, || timebase(app));
        app.pump();
        app.heard_for_frame()
    }
}

/// The whole player on a memory device on the test's time, a 30 s chord
/// (`tag` names its folder) playing, its window's frames `frame` device
/// frames long; what the device captures.
fn playing(tag: &str, frame: u64) -> (App, Window, Captures) {
    let dir = jodel_testkit::thread_dir(tag);
    let file = dir.join("a.wav");
    common::write_wav(&file, RATE, 30.0);
    let mut caps = Capabilities::new();
    caps.insert(StreamFormat::new(RATE, 2, SampleFormat::S24In32Low));
    let memory = MemoryOutput::new(caps, SimClock::Manual);
    let mut options = AppOptions::new(dir.clone());
    let clock = AppClock::stepped();
    options.clock = clock.clone();
    options.output = Output::Memory(memory.clone());
    options.devices = Arc::new(|| Ok(Vec::new()));
    options.mic = Arc::new(|_| Err("no microphone".into()));
    options.mics = Arc::new(|| Ok(Vec::new()));
    options.config.beat_voting = false;
    options.config.beat_method = jodel_rhythm::Method::Flux;
    options.separate_stems = false;
    options.config.karaoke_effects.mute = true;
    options.autoplay = Some(file);
    let mut app = common::fitted_app(options, 120, 36);
    let engine = memory.captures().last().expect("an engine").clone();
    let mut window = Window {
        clock,
        time: device_time(&engine),
        frame,
    };
    let guard = Instant::now() + GUARD;
    while app.state.playing.state != PlayState::Playing {
        assert!(Instant::now() < guard, "playing");
        window.frame(&mut app);
    }
    (app, window, engine)
}

/// The song's time as each frame draws it ([`App::heard_for_frame`], what
/// the stage, the arrow and the lyrics go by) against the song as the
/// device plays it (from its first frame of the chord, in the bytes it
/// played): past its first two seconds, at 60 and at 120 frames a second,
/// every frame moves on by a frame's time (within a quarter of one: no
/// step at the reports), and it is never two frames from where the song
/// is heard (the engine tells the position on its own thread, so a report
/// may come a frame after the one it was made in).
#[test]
fn the_song_s_time_as_drawn_moves_by_the_frame_with_the_device() {
    let _one = one_at_a_time();
    for fps in [60, 120] {
        let frame = RATE as u64 / fps;
        let (mut app, mut window, engine) = playing("song-time", frame);
        let device = |a: &App| a.desk().unwrap().master.timebase.heard;
        let drawn: Vec<(f64, u64)> = (0..5 * fps)
            .map(|_| {
                let heard = window.frame(&mut app);
                (heard, device(&app))
            })
            .collect();
        let bytes = engine.list()[0].sink.bytes();
        let frame_bytes = StreamFormat::new(RATE, 2, SampleFormat::S24In32Low).frame_bytes();
        let first = (bytes.chunks_exact(frame_bytes))
            .position(|f| f.iter().any(|&b| b != 0))
            .expect("the chord played") as u64;
        let dt = 1.0 / fps as f64;
        let settled = &drawn[2 * fps as usize..];
        for (k, pair) in settled.windows(2).enumerate() {
            let ((was, _), (heard, played)) = (pair[0], pair[1]);
            let step = heard - was;
            assert!(
                (step - dt).abs() < dt / 4.0,
                "{fps}: frame {k}: a step of {step:.4} s"
            );
            let truth = played.saturating_sub(first) as f64 / f64::from(RATE);
            let off = heard - truth;
            assert!(
                off.abs() < 2.0 * dt,
                "{fps}: frame {k}: {off:+.4} s from the song heard"
            );
        }
        app.shutdown();
    }
}

/// The last frame can already have drawn a little past where the pause
/// stands (the engine's word on its way): within a frame it stays there,
/// through the pause and a resume not yet heard going on (the pace the
/// pause told). A deliberate short seek still lands.
#[test]
fn a_pause_standing_within_a_frame_behind_the_drawn_time_keeps_it() {
    use jodel_playback::{Event, Position};
    let _one = one_at_a_time();
    let (mut app, window, _) = playing("pause-clock", 800);
    app.state.screen = jodeldiplom::core::Screen::Karaoke;
    let index = app.state.playing.track.as_ref().unwrap().index;
    let report = |frame: u64, pace| {
        Action::Engine(Event::Position(Position {
            index,
            head: 0,
            frame,
            output_frame: frame,
            key: 0,
            pace,
            seconds: frame as f64 / f64::from(RATE),
        }))
    };
    app.dispatch(report(480_000, 1.));
    assert_eq!(app.heard_for_frame(), 10.);
    window.clock.step(Duration::from_millis(16));
    let before = app.heard_for_frame();
    assert!(before > 10.015);
    app.dispatch(report(480_720, 0.));
    app.dispatch(Action::Engine(Event::State(PlayState::Paused)));
    let paused = app.heard_for_frame();
    assert_eq!(
        paused,
        before,
        "pause stepped back by {} samples",
        (before - paused) * f64::from(RATE)
    );
    assert_eq!(app.state.playing.position, 10.015);
    window.clock.step(Duration::from_secs(2));
    assert_eq!(app.heard_for_frame(), paused);
    window.clock.step(Duration::from_secs(2));
    app.dispatch(Action::Engine(Event::State(PlayState::Playing)));
    assert_eq!(app.heard_for_frame(), paused);
    app.dispatch(Action::Engine(Event::State(PlayState::Paused)));
    assert_eq!(app.heard_for_frame(), paused);
    app.dispatch(Action::Engine(Event::Seeked {
        index,
        seconds: 10.01,
    }));
    assert_eq!(app.heard_for_frame(), 10.01);
    app.shutdown();
}

/// The drawn time well ahead of where a pause stands (the song stalled
/// before it, say) goes back to the stand while paused, at rest, so the
/// resume does not stall on it: told the first frame heard past the stand,
/// it runs on from there at once.
#[test]
fn a_pause_standing_behind_the_drawn_time_takes_it_back_before_the_resume() {
    use jodel_playback::{Event, Position};
    let _one = one_at_a_time();
    let (mut app, window, _) = playing("pause-behind", 800);
    app.state.screen = jodeldiplom::core::Screen::Karaoke;
    let index = app.state.playing.track.as_ref().unwrap().index;
    let report = |frame: u64, pace| {
        Action::Engine(Event::Position(Position {
            index,
            head: 0,
            frame,
            output_frame: frame,
            key: 0,
            pace,
            seconds: frame as f64 / f64::from(RATE),
        }))
    };
    app.dispatch(report(480_000, 1.));
    assert_eq!(app.heard_for_frame(), 10.);
    window.clock.step(Duration::from_millis(100));
    assert!(app.heard_for_frame() > 10.09);
    // It stands at 10.015 s: further back than a frame.
    app.dispatch(report(480_720, 0.));
    app.dispatch(Action::Engine(Event::State(PlayState::Paused)));
    assert_eq!(app.heard_for_frame(), 10.015);
    window.clock.step(Duration::from_millis(16));
    assert_eq!(app.heard_for_frame(), 10.015);
    // Resumed, not yet heard going on: it stands.
    app.dispatch(Action::Engine(Event::State(PlayState::Playing)));
    window.clock.step(Duration::from_millis(50));
    assert_eq!(app.heard_for_frame(), 10.015);
    // Heard going on: it runs from there, every frame.
    app.dispatch(report(480_960, 1.));
    let mut was = app.heard_for_frame();
    assert!(was > 10.015, "{was}");
    for _ in 0..5 {
        window.clock.step(Duration::from_millis(16));
        let now = app.heard_for_frame();
        assert!(now - was > 0.01 && now - was < 0.03, "{was} then {now}");
        was = now;
    }
    app.shutdown();
}

/// The song's time as the device has played it: its frames played (the
/// chord's, not the silence of a pause, a run of 32 zero frames or more)
/// since its first, in seconds.
fn song_played(bytes: &[u8], played: u64) -> f64 {
    let frame_bytes = StreamFormat::new(RATE, 2, SampleFormat::S24In32Low).frame_bytes();
    let frames: Vec<bool> = (bytes.chunks_exact(frame_bytes))
        .take(played as usize)
        .map(|f| f.iter().any(|&b| b != 0))
        .collect();
    let Some(first) = frames.iter().position(|&sound| sound) else {
        return 0.0;
    };
    let (mut song, mut zeros) = (0, 0);
    for &sound in &frames[first..] {
        if sound {
            song += if zeros < 32 { zeros + 1 } else { 1 };
            zeros = 0;
        } else {
            zeros += 1;
        }
    }
    // Zeros still running: the chord's own unless they go on.
    if zeros < 32 {
        song += zeros;
    }
    song as f64 / f64::from(RATE)
}

/// A pause and its resume move the song's time as drawn by nothing: paused,
/// it goes on with what the device still plays of the song and stands
/// where the song goes on from (the engine's word, and the device's), never
/// back, never a jump; resumed, it stands until the song is heard again and
/// then runs on with it at once, never ahead of it, with no stall or snap.
#[test]
fn a_pause_and_a_resume_move_the_drawn_time_by_nothing() {
    let _one = one_at_a_time();
    let (mut app, mut window, engine) = playing("pause-resume", RATE as u64 / 60);
    let dt = 1.0 / 60.0;
    let frame = |app: &mut App, window: &mut Window| {
        let heard = window.frame(app);
        let played = app.desk().unwrap().master.timebase.heard;
        (heard, song_played(&engine.list()[0].sink.bytes(), played))
    };
    for _ in 0..120 {
        frame(&mut app, &mut window);
    }
    // Paused: on with the song still heard, then still, where it stands.
    app.dispatch(Action::Op(Op::PlayPause));
    let paused: Vec<(f64, f64)> = (0..40).map(|_| frame(&mut app, &mut window)).collect();
    assert_eq!(app.state.playing.state, PlayState::Paused);
    for (k, w) in paused.windows(2).enumerate() {
        let step = w[1].0 - w[0].0;
        assert!(
            (0.0..=dt + 1e-9).contains(&step),
            "paused, frame {k}: a step of {step:+.4} s"
        );
    }
    let (stand, heard) = *paused.last().unwrap();
    assert!(
        paused[20..].iter().all(|&(h, _)| h == stand),
        "paused: still once the song is: {paused:?}"
    );
    assert_eq!(stand, app.state.playing.position, "where the engine says");
    assert!(
        (stand - heard).abs() < 1e-3,
        "stands at {stand:.4} s, the song heard to {heard:.4} s"
    );
    // Resumed: on with the song as soon as it is heard, never ahead of it.
    app.dispatch(Action::Op(Op::PlayPause));
    let resumed: Vec<(f64, f64)> = (0..90).map(|_| frame(&mut app, &mut window)).collect();
    let mut prev = (stand, heard);
    let mut lagging = 0;
    for (k, &(drawn, song)) in resumed.iter().enumerate() {
        let step = drawn - prev.0;
        assert!(
            (0.0..=1.5 * dt).contains(&step),
            "resumed, frame {k}: a step of {step:+.4} s"
        );
        assert!(
            drawn - song < dt,
            "resumed, frame {k}: drawn at {drawn:.4} s, the song heard to {song:.4} s"
        );
        // A frame standing while the song moved: the stand's last frame,
        // or one before the position told after the resume came.
        if step == 0.0 && song > prev.1 {
            lagging += 1;
        }
        if k >= 10 {
            assert!(
                (drawn - song).abs() < 2.0 * dt,
                "resumed, frame {k}: drawn at {drawn:.4} s, the song at {song:.4} s"
            );
        }
        prev = (drawn, song);
    }
    assert!(lagging <= 2, "stood {lagging} frames as the song went on");
    app.shutdown();
}

/// A frame of the look: where the song is heard, and the downbeat's and
/// the kick's pulses its passes are moved by.
#[derive(Clone, Copy, Debug)]
struct Seen {
    heard: f64,
    downbeat: f32,
    kick: f32,
}

/// The frames of `seen` in runs of the song heard on (none paused or
/// sought within them).
fn runs(seen: &[Seen]) -> Vec<&[Seen]> {
    let mut out = Vec::new();
    let mut from = 0;
    for i in 1..=seen.len() {
        let step = seen.get(i).map(|s| s.heard - seen[i - 1].heard);
        if step.is_none_or(|d| !(0.001..0.1).contains(&d)) {
            if i - from > 10 {
                out.push(&seen[from..i]);
            }
            from = i;
        }
    }
    out
}

/// Every moment of `moments` well inside `run` peaks on the frame whose
/// heard time is nearest it, give or take one frame, by `pulse`.
fn lands(run: &[Seen], moments: &[f64], pulse: impl Fn(&Seen) -> f32) -> usize {
    let (first, last) = (run[2].heard, run[run.len() - 3].heard);
    let mut landed = 0;
    for &m in moments.iter().filter(|&&m| m > first && m < last) {
        let near = (0..run.len())
            .min_by(|&a, &b| {
                (run[a].heard - m)
                    .abs()
                    .total_cmp(&(run[b].heard - m).abs())
            })
            .unwrap();
        let window = near.saturating_sub(4)..(near + 5).min(run.len());
        let peak = window
            .clone()
            .max_by(|&a, &b| pulse(&run[a]).total_cmp(&pulse(&run[b])))
            .unwrap();
        assert!(
            peak.abs_diff(near) <= 1,
            "the moment at {m:.3} s peaks at {:.3} s, the nearest frame {:.3} s",
            run[peak].heard,
            run[near].heard
        );
        landed += 1;
    }
    landed
}

/// The Shader tab's look is read at each frame's heard time, the same
/// time the stage draws at, with the song's curves at that time exactly:
/// every bar's first beat and every kick peaks on the frame whose heard
/// time is nearest it (within one frame), before a pause, after it and
/// after a seek; while paused the look holds still.
#[test]
fn the_looks_land_on_the_heard_beats_across_a_seek_and_a_pause() {
    let _one = one_at_a_time();
    let (mut app, mut window, _) = playing("looks-sync", RATE as u64 / 60);
    app.dispatch(Action::ShowSide(Side::Shader));
    // The song's beats as the look hears them: a steady grid at 120 a
    // minute, bars of four, from the song's start.
    let made = jodel_looks::demo::Song::new(30.0, 120.0);
    let rhythmed = Rhythmed::new(made.analysis.clone(), Some(made.waveform.clone()));
    let song = Song::of(&rhythmed);
    let curves =
        jodel_looks::Curves::new(&made.analysis, Some(&made.waveform), &song.sections, &[]);
    let mut looks = Looks::default();
    let mut seen = Vec::new();
    let mut look_at = |app: &App, heard: f64, seen: &mut Vec<Seen>| {
        let song_heard = looks.hear(&app.state, (Some(&song), false), (heard, 1.0 / 60.0));
        let cue = looks
            .cue(
                &app.state,
                (None, Under::Grey, &song_heard),
                1.0 / 60.0,
                (320, 180),
            )
            .expect("the tab's look");
        assert_eq!(cue.t, heard, "the look at the time heard");
        let want = curves.at(heard);
        for d in [Driver::Downbeat, Driver::Kick, Driver::Bass, Driver::Chorus] {
            assert_eq!(cue.signals.get(d), want.get(d), "{d:?} at {heard}");
        }
        seen.push(Seen {
            heard,
            downbeat: cue.signals.get(Driver::Downbeat),
            kick: cue.signals.get(Driver::Kick),
        });
    };
    for _ in 0..240 {
        let heard = window.frame(&mut app);
        look_at(&app, heard, &mut seen);
    }
    // A pause: once the engine has said so, the look holds still.
    app.dispatch(Action::Op(Op::PlayPause));
    let guard = Instant::now() + GUARD;
    let mut paused = Vec::new();
    while app.state.playing.state != PlayState::Paused {
        assert!(Instant::now() < guard, "paused");
        let heard = window.frame(&mut app);
        look_at(&app, heard, &mut paused);
    }
    let from = paused.len();
    for _ in 0..30 {
        let heard = window.frame(&mut app);
        look_at(&app, heard, &mut paused);
    }
    // (What the device still plays of the song as it pauses goes by first:
    // a few frames at most.)
    let held = paused[from + 10];
    assert!(
        paused[from + 10..]
            .iter()
            .all(|s| s.heard == held.heard && s.downbeat == held.downbeat),
        "still while paused"
    );
    assert!(
        paused[from..].windows(2).all(|w| w[1].heard >= w[0].heard),
        "never back while paused"
    );
    app.dispatch(Action::Op(Op::PlayPause));
    for _ in 0..240 {
        let heard = window.frame(&mut app);
        look_at(&app, heard, &mut seen);
    }
    // A seek forward (the engine's, on its own thread, while the frames go
    // on: the device plays only as they step it).
    let before = seen.last().unwrap().heard;
    app.dispatch(Action::Op(Op::SeekForward));
    for _ in 0..300 {
        let heard = window.frame(&mut app);
        look_at(&app, heard, &mut seen);
    }
    assert!(seen.last().unwrap().heard > before + 7.0, "sought forward");
    let runs = runs(&seen);
    // The pause's frames were looked at apart: the song heard goes on from
    // where it held, one run with what came before it; the seek starts
    // another.
    assert!(runs.len() >= 2, "before and after the seek: {}", runs.len());
    let bar_starts: Vec<f64> = (made.analysis.downbeats.iter())
        .map(|&i| made.analysis.beats[i])
        .collect();
    let (mut bars, mut kicks) = (0, 0);
    for run in &runs {
        bars += lands(run, &bar_starts, |s| s.downbeat);
        kicks += lands(run, curves.kicks(), |s| s.kick);
    }
    assert!(bars >= 4 && kicks >= 8, "{bars} bars, {kicks} kicks");
}
