//! Scrubbing ([`Command::Scrub`]): the playing track heard backwards and
//! forwards at twice the speed while held, its positions following, and
//! let go, playing on (or staying paused) from where it got to, with no
//! click anywhere in what is heard.

use crate::common;

use std::sync::mpsc::Receiver;

use common::*;
use jodel_output::SampleFormat;
use jodel_playback::{Event, PlayState, Player, SCRUB_SPEED};
use jodel_testkit::TempDir;

const RATE: u32 = 44_100;

/// A slow sine (40 Hz) at half scale, both channels, `seconds` long.
fn sine(seconds: u32) -> Vec<i32> {
    (0..seconds * RATE)
        .flat_map(|n| {
            let x = (2.0 * std::f64::consts::PI * 40.0 * f64::from(n) / f64::from(RATE)).sin();
            let s = (x * 4_194_304.0).round() as i32;
            [s, s]
        })
        .collect()
}

/// A song of `seconds` of [`sine`] at `path`, its stems kept, and a player
/// on `target` that finds them.
fn song_with_stems(
    dir: &TempDir,
    seconds: u32,
    target: GatedTarget,
) -> (std::path::PathBuf, Player, Receiver<Event>) {
    let path = dir.join("sine.wav");
    let samples = sine(seconds);
    write_wav(&path, RATE, 2, &samples);
    let options = jodel_playback::PlayerOptions {
        stem_store: Some(common::lanes::kept(dir, &path, &samples)),
        ..player_options()
    };
    let (player, events) = Player::new(Box::new(target), options);
    (path, player, events)
}
/// The positions told among `events`, in seconds.
fn positions(events: &[Event]) -> Vec<f64> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Position(p) => Some(p.seconds),
            _ => None,
        })
        .collect()
}

/// Lets `frames` more through, and collects the events until they are
/// written.
fn let_through(gate: &Gate, events: &Receiver<Event>, frames: u64) -> Vec<Event> {
    let to = gate.written() + frames;
    gate.allow(to);
    // (Paused, the engine writes no more once its scrub handed back.)
    gate.written_within(to, std::time::Duration::from_secs(5));
    // The positions of what was written, told as it was.
    std::thread::sleep(std::time::Duration::from_millis(20));
    events.try_iter().collect()
}

/// The largest step from one sample to the next of a channel (a click is
/// a step far larger than the sine's own).
fn largest_step(samples: &[i32]) -> i32 {
    samples
        .as_chunks::<2>()
        .0
        .iter()
        .map(|f| f[0])
        .collect::<Vec<_>>()
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .max()
        .unwrap_or(0)
}

#[test]
fn held_back_it_plays_backwards_then_on_from_there() {
    let dir = TempDir::new("scrub-back");
    let (target, captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (path, player, events) = song_with_stems(&dir, 6, target);
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, 3 * u64::from(RATE));
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    // Until it is heard.
    let mut seen = Vec::new();
    let mut from = None;
    while from.is_none() {
        let more = let_through(&gate, &events, 512);
        from = more.iter().find_map(|e| match e {
            Event::Scrubbing { seconds, .. } => Some(*seconds),
            _ => None,
        });
        seen.extend(more);
    }
    let from = from.unwrap();
    assert!((2.9..3.2).contains(&from), "from {from}");
    // The output full (shut), the scrub waits for it: no spinning.
    let refused = gate.refused();
    std::thread::sleep(std::time::Duration::from_millis(200));
    let tries = gate.refused() - refused;
    assert!(tries < 50, "{tries} writes tried in 0.2 s");
    // A second held: about the ramp's way there, then twice the speed back.
    let held = let_through(&gate, &events, u64::from(RATE));
    let back = positions(&held);
    assert!(back.windows(2).filter(|w| w[1] < w[0]).count() > back.len() / 2);
    let lowest = back.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(lowest < from - 1.2, "{lowest} after {from}");
    assert!(held
        .iter()
        .any(|e| matches!(e, Event::Position(p) if p.pace < -1.9)));
    player.scrub(None).unwrap();
    let mut after = Vec::new();
    let mut to = None;
    while to.is_none() {
        let more = let_through(&gate, &events, 512);
        to = more.iter().find_map(|e| match e {
            Event::Scrubbed { seconds, .. } => Some(*seconds),
            _ => None,
        });
        after.extend(more);
    }
    let to = to.unwrap();
    assert!(to < lowest + 0.1 && to > 0.5, "handed back at {to}");
    // On from there, at its own speed.
    let on = positions(&let_through(&gate, &events, u64::from(RATE) / 2));
    assert!(on.windows(2).all(|w| w[1] >= w[0]), "{on:?}");
    assert!(on.first().unwrap() - to < 0.2 && on.last().unwrap() - to > 0.3);
    assert!(!seen.iter().chain(&after).any(|e| matches!(
        e,
        Event::State(_) | Event::Error { .. } | Event::Notice { .. }
    )));
    gate.allow_all();
    drop(player);
    // Never a click: at most a step twice the sine's own (read at twice the
    // speed), with room for the windowed reading.
    let streams = captured(&captures);
    let got = samples(&streams[0].1);
    let own = (2.0 * std::f64::consts::PI * 40.0 / f64::from(RATE) * 4_194_304.0) as i32;
    let step = largest_step(&got);
    assert!(step < 3 * own, "a step of {step} (the sine's own {own})");
}

#[test]
fn paused_it_stays_paused_where_the_scrub_left_it() {
    let dir = TempDir::new("scrub-paused");
    let (target, _captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (path, player, events) = song_with_stems(&dir, 6, target);
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, u64::from(RATE));
    player.pause().unwrap();
    collect_until(&events, |e| matches!(e, Event::State(PlayState::Paused)));
    player.scrub(Some(SCRUB_SPEED)).unwrap();
    let mut seen = Vec::new();
    while !seen.iter().any(|e| matches!(e, Event::Scrubbing { .. })) {
        seen.extend(let_through(&gate, &events, 512));
    }
    seen.extend(let_through(&gate, &events, u64::from(RATE)));
    player.scrub(None).unwrap();
    let mut to = None;
    while to.is_none() {
        let more = let_through(&gate, &events, 512);
        to = more.iter().find_map(|e| match e {
            Event::Scrubbed { seconds, .. } => Some(*seconds),
            _ => None,
        });
        seen.extend(more);
    }
    let to = to.unwrap();
    // From a stand to twice the speed for a second or so: well on.
    assert!(to > 2.5, "handed back at {to}");
    assert!(positions(&seen).windows(2).all(|w| w[1] >= w[0] - 1e-9));
    assert!(
        !seen.iter().any(|e| matches!(e, Event::State(_))),
        "still paused"
    );
    // Nothing more is heard: paused there.
    gate.allow_all();
    std::thread::sleep(std::time::Duration::from_millis(100));
    let later = positions(&events.try_iter().collect::<Vec<_>>());
    assert!(later.iter().all(|&s| (s - to).abs() < 0.01), "{later:?}");
    drop(player);
}

#[test]
fn no_scrub_during_a_count_in() {
    let dir = TempDir::new("scrub-count-in");
    let (target, _captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (path, player, events) = song_with_stems(&dir, 2, target);
    player.load(vec![path]).unwrap();
    gate.allow(1_000);
    player.play_in(0, 1.0).unwrap();
    gate.wait_written(1_000);
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    let seen = collect_until(&events, |e| matches!(e, Event::Notice { .. }));
    assert!(seen
        .iter()
        .any(|e| matches!(e, Event::Notice { message, .. } if message.contains("count-in"))));
    gate.allow_all();
    drop(player);
}

/// The frames let through `step` at a time until an event `done` says is
/// there has come; the events.
fn pace_until(gate: &Gate, events: &Receiver<Event>, done: impl Fn(&Event) -> bool) -> Vec<Event> {
    let mut seen: Vec<Event> = Vec::new();
    while !seen.iter().any(&done) {
        seen.extend(let_through(gate, events, 512));
    }
    seen
}

/// On an output of lanes, the stems kept: the scrub writes them as parts
/// that add up to main, says they are there, and ends them over a mixer's
/// switch before it hands back (the control words keep their promise); main
/// never clicks.
#[test]
fn on_lanes_the_parts_are_scrubbed_and_end_before_the_hand_back() {
    use common::lanes::{broken, kept, options, wide_target, Wide};
    use jodel_playback::{MakeStems, PlayerOptions};
    let dir = TempDir::new("scrub-lanes");
    let path = dir.join("sine.wav");
    let samples = sine(6);
    write_wav(&path, RATE, 2, &samples);
    let options = PlayerOptions {
        stem_store: Some(kept(&dir, &path, &samples)),
        ..options(false, broken)
    };
    let (target, captures, gate) = wide_target(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (player, events) = Player::new(Box::new(target), options);
    player.make_stems(MakeStems::Kept).unwrap();
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, 2 * u64::from(RATE));
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    pace_until(&gate, &events, |e| matches!(e, Event::Scrubbing { .. }));
    let_through(&gate, &events, u64::from(RATE));
    player.scrub(None).unwrap();
    let seen = pace_until(&gate, &events, |e| matches!(e, Event::Scrubbed { .. }));
    let_through(&gate, &events, u64::from(RATE));
    assert!(!seen
        .iter()
        .any(|e| matches!(e, Event::PartsStopped { .. } | Event::Error { .. })));
    gate.allow_all();
    drop(player);
    let wide = Wide::of(&captures);
    wide.keeps_the_promise(&[]).unwrap();
    assert!(
        !wide.saying(2).is_empty(),
        "the parts ended before the hand-back"
    );
    // The parts (kept at 16 bits) add up to main wherever they are there.
    let (worst, there) = wide.worst(0..wide.frames());
    assert!(
        there > RATE as usize && worst <= 4 * 256,
        "{worst} off on {there}"
    );
    let own = (2.0 * std::f64::consts::PI * 40.0 / f64::from(RATE) * 4_194_304.0) as i32;
    let step = largest_step(&wide.main);
    assert!(step < 3 * own, "a step of {step} (the sine's own {own})");
}

/// On an output of lanes, the scrub starting while the track's parts end
/// (no more made: they run out a switch after the end began, within the
/// scrub's fade in): its first frames, faded from the track's, go on with
/// that end as the promise has it (`Ending` for a whole switch, then
/// `None`) before its own parts come, and wherever parts are said to be
/// there they add up to main.
#[test]
fn on_lanes_parts_running_out_as_the_scrub_starts_end_as_promised() {
    use common::lanes::{broken, kept, options, wide_target, Wide};
    use jodel_playback::{MakeStems, PlayerOptions};
    let dir = TempDir::new("scrub-lanes-run-out");
    let path = dir.join("sine.wav");
    let samples = sine(6);
    write_wav(&path, RATE, 2, &samples);
    let options = PlayerOptions {
        stem_store: Some(kept(&dir, &path, &samples)),
        ..options(false, broken)
    };
    let (target, captures, gate) = wide_target(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (player, events) = Player::new(Box::new(target), options);
    player.make_stems(MakeStems::Kept).unwrap();
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    // In real time (from a first piece) until the parts are there.
    let start = std::time::Instant::now();
    loop {
        let open = !captures.list().is_empty();
        if open && Wide::of(&captures).control.last() == Some(&1) {
            break;
        }
        assert!(
            gate.written() < u64::from(RATE),
            "no parts by {}",
            gate.written()
        );
        let real = (start.elapsed().as_secs_f64() * f64::from(RATE)) as u64;
        gate.allow(4096 + real);
        std::thread::sleep(std::time::Duration::from_millis(5));
        events.try_iter().for_each(drop);
    }
    let_through(&gate, &events, u64::from(RATE) - gate.written());
    // No more parts made: they end once what the track laid out is
    // written; 200 frames of the end written before the scrub starts (held
    // there while it arms).
    player.make_stems(MakeStems::Never).unwrap();
    let ends = loop {
        let_through(&gate, &events, 128);
        if let Some(f) = Wide::of(&captures).control.iter().position(|&w| w == 2) {
            break f;
        }
        assert!(gate.written() < 2 * u64::from(RATE), "no end");
    };
    let_through(
        &gate,
        &events,
        (ends as u64 + 200).saturating_sub(gate.written()),
    );
    let at = gate.written() as usize;
    assert!(at < ends + 300, "the end at {ends}, written to {at}");
    // Held there until the scrub has its tape and starts (its cue heard at
    // once, the output having played all it was given), however slow the
    // machine: on any other frame this would test another case.
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let from = loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        assert!(!left.is_zero(), "the scrub did not start in 10 s");
        if let Ok(Event::Scrubbing { seconds, .. }) = events.recv_timeout(left) {
            break seconds;
        }
    };
    assert_eq!(gate.written() as usize, at, "nothing more let through");
    // The track played from 0 at its own speed: its second at frame `at`.
    let start = (from * f64::from(RATE)).round() as usize;
    assert_eq!(start, at, "the scrub starts on the frame held");
    let_through(&gate, &events, u64::from(RATE) / 2);
    player.scrub(None).unwrap();
    pace_until(&gate, &events, |e| matches!(e, Event::Scrubbed { .. }));
    let_through(&gate, &events, u64::from(RATE) / 2);
    gate.allow_all();
    drop(player);
    let wide = Wide::of(&captures);
    wide.keeps_the_promise(&[]).unwrap();
    // The end began before the scrub and went on into its first frames.
    let e = jodel_output::lanes::ending_frames(RATE) as usize;
    let words = &wide.control;
    let changes: Vec<(usize, i32)> = (0..words.len())
        .filter(|&f| f == 0 || words[f] != words[f - 1])
        .map(|f| (f, words[f]))
        .collect();
    assert_eq!(
        (words[ends - 1], words[ends]),
        (1, 2),
        "the end at {ends}, the scrub at {at}: {changes:?}"
    );
    let none = (ends..words.len()).find(|&f| words[f] == 0).unwrap();
    assert!(
        none > at && none >= ends + e,
        "ending {ends}..{none}, the scrub at {at}"
    );
    // Then the scrub's own parts.
    assert!(words[none..].contains(&1));
    let (worst, there) = wide.worst(0..wide.frames());
    assert!(worst <= 4 * 256, "{worst} off on {there}");
}

/// Let go and grabbed again the other way before it handed back: one
/// scrub, turned through zero again, no hand-back in between; Left then
/// Right held turns it too.
#[test]
fn grabbed_again_while_let_go_it_turns_without_a_hand_back() {
    let dir = TempDir::new("scrub-again");
    let (target, _captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (path, player, events) = song_with_stems(&dir, 8, target);
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, 4 * u64::from(RATE));
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    pace_until(&gate, &events, |e| matches!(e, Event::Scrubbing { .. }));
    let_through(&gate, &events, u64::from(RATE) / 2);
    player.scrub(None).unwrap();
    let_through(&gate, &events, 512);
    player.scrub(Some(SCRUB_SPEED)).unwrap();
    let on = let_through(&gate, &events, u64::from(RATE));
    assert!(!on
        .iter()
        .any(|e| matches!(e, Event::Scrubbed { .. } | Event::Scrubbing { .. })));
    assert!(on
        .iter()
        .any(|e| matches!(e, Event::Position(p) if p.pace > 1.9)));
    let ahead = positions(&on);
    assert!(ahead.windows(2).filter(|w| w[1] > w[0]).count() > ahead.len() / 2);
    player.scrub(None).unwrap();
    pace_until(&gate, &events, |e| matches!(e, Event::Scrubbed { .. }));
    gate.allow_all();
    drop(player);
}

/// A tap let go of before the scrub has its tape: nothing happens, no
/// event, no notice; the song plays on as it was, without a break.
#[test]
fn a_tap_shorter_than_its_start_does_nothing() {
    let dir = TempDir::new("scrub-tap");
    let (target, captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (path, player, events) = song_with_stems(&dir, 4, target);
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, u64::from(RATE));
    // Both taken on one turn: let go before it could start.
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    player.scrub(None).unwrap();
    let seen = let_through(&gate, &events, u64::from(RATE));
    assert!(!seen.iter().any(|e| matches!(
        e,
        Event::Scrubbing { .. }
            | Event::Scrubbed { .. }
            | Event::Notice { .. }
            | Event::Seeked { .. }
    )));
    let on = positions(&seen);
    assert!(on.windows(2).all(|w| w[1] >= w[0]) && on.last().unwrap() > &1.9);
    gate.allow_all();
    drop(player);
    let got = samples(&captured(&captures)[0].1);
    let own = (2.0 * std::f64::consts::PI * 40.0 / f64::from(RATE) * 4_194_304.0) as i32;
    assert!(largest_step(&got) < 2 * own);
}

/// A track whose stems are not kept is not scrubbed: a notice says why.
#[test]
fn no_scrub_without_the_stems_kept() {
    let dir = TempDir::new("scrub-no-stems");
    let path = dir.join("sine.wav");
    write_wav(&path, RATE, 2, &sine(2));
    let (target, _captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (player, events) = Player::new(Box::new(target), player_options());
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, 4_096);
    player.scrub(Some(SCRUB_SPEED)).unwrap();
    let seen = collect_until(&events, |e| matches!(e, Event::Notice { .. }));
    assert!(seen.iter().any(
        |e| matches!(e, Event::Notice { message, .. } if message.contains("stems are not kept"))
    ));
    gate.allow_all();
    drop(player);
}

/// Pause or play asked while a scrub waits to start is the player's own: a
/// paused song held and played on before it started plays on (and is said
/// to); a playing one paused so stays paused, its output too.
#[test]
fn pause_and_play_before_the_scrub_starts_are_the_player_s() {
    let dir = TempDir::new("scrub-pause-early");
    let (target, _captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (path, player, events) = song_with_stems(&dir, 6, target);
    player.load(vec![path]).unwrap();
    player.play(0).unwrap();
    let_through(&gate, &events, u64::from(RATE));
    player.pause().unwrap();
    collect_until(&events, |e| matches!(e, Event::State(PlayState::Paused)));
    // Held, played on, let go: all before it could start.
    player.scrub(Some(-SCRUB_SPEED)).unwrap();
    player.resume().unwrap();
    player.scrub(None).unwrap();
    let seen = let_through(&gate, &events, u64::from(RATE) / 2);
    assert!(seen
        .iter()
        .any(|e| matches!(e, Event::State(PlayState::Playing))));
    let on = positions(&seen);
    assert!(on.last().unwrap() > &1.3, "{on:?}");
    // Playing: held, paused, let go.
    player.scrub(Some(SCRUB_SPEED)).unwrap();
    player.pause().unwrap();
    player.scrub(None).unwrap();
    let seen = collect_until(&events, |e| matches!(e, Event::State(PlayState::Paused)));
    let at = positions(&seen).last().copied();
    let after = let_through(&gate, &events, 4_096);
    assert!(positions(&after)
        .iter()
        .all(|&s| Some(s) == at || at.is_none()));
    assert!(!after
        .iter()
        .any(|e| matches!(e, Event::State(_) | Event::Scrubbing { .. })));
    gate.allow_all();
    drop(player);
}
