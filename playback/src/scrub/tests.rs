use std::f64::consts::PI;

use super::feed::{Feed, WIDTH};
use super::tape::Tape;
use super::*;

/// The tape and output rates of the tests (a desk at 48 kHz).
const TAPE: u32 = 44_100;
const OUT: u32 = 48_000;

/// A tape of `frames` frames of a sine of `hz` (every sample the same in a
/// frame), at amplitude `amp`, from frame 0, the track ending there.
fn sine_tape(hz: f64, frames: usize, amp: f64) -> Tape {
    let mut tape = Tape::new(WIDTH);
    let data: Vec<f32> = (0..frames)
        .flat_map(|n| {
            let x = amp * (2.0 * PI * hz * n as f64 / f64::from(TAPE)).sin();
            [x as f32; WIDTH]
        })
        .collect();
    assert!(tape.put(0, &data));
    tape.set_track_end(frames as i64);
    tape
}

/// The sine of [`sine_tape`] at tape position `pos`.
fn sine_at(hz: f64, amp: f64, pos: f64) -> f64 {
    amp * (2.0 * PI * hz * pos / f64::from(TAPE)).sin()
}

#[test]
fn the_ease_and_the_level_are_smooth_and_end_where_they_should() {
    assert_eq!((ease(0.0), ease(1.0)), (0.0, 1.0));
    assert_eq!(
        (level(0.0), level(QUIET), level(-SCRUB_SPEED)),
        (0.0, 1.0, 1.0)
    );
    // No step anywhere: a thousandth of a speed apart, a little apart.
    let mut last = 0.0;
    for i in 1..=1000 {
        let l = level(f64::from(i) / 1000.0 * QUIET);
        assert!(l >= last && l - last < 0.002, "{i}: {last} to {l}");
        last = l;
    }
}

/// The speed's way from playing (1) to back at twice the speed: eased
/// (still at both ends), through zero once, there in [`SCRUB_RAMP`].
#[test]
fn the_speed_eases_through_zero_to_where_it_is_asked() {
    let len = (SCRUB_RAMP.as_secs_f64() * f64::from(OUT)) as u64;
    let mut speed = Speed::at(1.0);
    speed.go(-SCRUB_SPEED, len);
    let mut seen = vec![speed.now()];
    for _ in 0..len + 10 {
        speed.step();
        seen.push(speed.now());
    }
    assert_eq!(seen[0], 1.0);
    assert!(speed.settled());
    assert_eq!(*seen.last().unwrap(), -SCRUB_SPEED);
    assert!(seen.windows(2).all(|w| w[1] <= w[0]), "only down");
    let crossings = seen
        .windows(2)
        .filter(|w| w[0] > 0.0 && w[1] <= 0.0)
        .count();
    assert_eq!(crossings, 1);
    // Eased: slow at both ends, fastest in the middle.
    let d = |i: usize| (seen[i] - seen[i + 1]).abs();
    let mid = len as usize / 2;
    assert!(d(0) < d(mid) / 100.0 && d(len as usize - 2) < d(mid) / 100.0);
    // A change asked half way goes on from where it got to: no jump.
    let mut speed = Speed::at(-SCRUB_SPEED);
    speed.go(SCRUB_SPEED, len);
    for _ in 0..len / 2 {
        speed.step();
    }
    let here = speed.now();
    speed.go(1.0, len);
    assert_eq!(speed.now(), here);
    speed.step();
    assert!((speed.now() - here).abs() < 1e-3);
}

/// Read at twice the speed forward, a sine sounds an octave up and goes on
/// from where it was; backwards, it is the same sine read in reverse.
#[test]
fn twice_the_speed_reads_the_tape_forward_and_back() {
    let (hz, amp) = (220.0, 1_000_000.0);
    let tape = sine_tape(hz, 4 * TAPE as usize, amp);
    let step = f64::from(TAPE) / f64::from(OUT);
    for speed in [SCRUB_SPEED, -SCRUB_SPEED] {
        let start = 2.0 * f64::from(TAPE);
        let mut s = Scrubber::new(start, speed, TAPE, OUT);
        let mut out = Vec::new();
        let n = 20_000;
        s.render(&tape, n, &mut out);
        let worst = (0..n)
            .map(|i| {
                let want = sine_at(hz, amp, start + speed * step * i as f64);
                (out[i * WIDTH] - want).abs()
            })
            .fold(0.0, f64::max);
        assert!(worst < amp * 1e-3, "{speed}: {worst} off");
        assert!((s.position() - (start + speed * step * n as f64)).abs() < 1e-6);
    }
}

/// Faster than the tape's rate, what is above the output's half rate is
/// not folded down: a tone just under the tape's half rate read at twice
/// the speed comes out (nearly) silent.
#[test]
fn reading_fast_does_not_fold_high_tones_down() {
    let amp = 1_000_000.0;
    let tape = sine_tape(18_000.0, 2 * TAPE as usize, amp);
    let mut s = Scrubber::new(f64::from(TAPE), SCRUB_SPEED, TAPE, OUT);
    let mut out = Vec::new();
    s.render(&tape, 4_000, &mut out);
    let peak = out
        .iter()
        .step_by(WIDTH)
        .fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(peak < amp * 0.01, "{peak} of {amp}");
}

/// Grabbed while playing and turned back, then let go back to playing: the
/// position never jumps (each frame moves it by the speed there), the
/// speed passes zero where the sound is silent, and nothing clicks (a
/// steady level never jumps from one frame to the next).
#[test]
fn a_grab_and_a_let_go_move_on_smoothly() {
    let level_dc = 1_000_000.0;
    let mut tape = Tape::new(WIDTH);
    let frames = 8 * TAPE as usize;
    assert!(tape.put(0, &vec![level_dc as f32; frames * WIDTH]));
    let start = 4.0 * f64::from(TAPE);
    let mut s = Scrubber::new(start, 1.0, TAPE, OUT);
    s.go(-SCRUB_SPEED);
    let mut out = Vec::new();
    let mut positions = vec![s.position()];
    let mut speeds = vec![s.speed()];
    let ramp = (SCRUB_RAMP.as_secs_f64() * f64::from(OUT)) as usize;
    for i in 0..3 * ramp {
        if i == 2 * ramp {
            s.go(1.0);
        }
        s.render(&tape, 1, &mut out);
        positions.push(s.position());
        speeds.push(s.speed());
    }
    let step = s.step();
    for i in 0..positions.len() - 1 {
        let moved = positions[i + 1] - positions[i];
        assert!((moved - speeds[i] * step).abs() < 1e-9, "frame {i}");
    }
    // The speed crossed zero twice, the level there nothing.
    let zero = speeds.iter().position(|&v| v <= 0.0).unwrap();
    assert!(out[zero * WIDTH].abs() < 0.05 * level_dc);
    assert!(
        speeds
            .windows(2)
            .filter(|w| w[0].signum() != w[1].signum())
            .count()
            >= 2
    );
    // A steady level heard through it: no step bigger than the fade's.
    let largest = out
        .iter()
        .step_by(WIDTH)
        .collect::<Vec<_>>()
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    assert!(largest < 0.01 * level_dc, "a step of {largest}");
    assert_eq!(*speeds.last().unwrap(), 1.0);
}

/// From a stand (paused) and back to one: silent at both ends, fading in
/// and out, the position moving on only while it turns.
#[test]
fn from_a_stand_it_fades_in_and_back_to_one_it_fades_out() {
    let tape = sine_tape(440.0, 4 * TAPE as usize, 1_000_000.0);
    let start = 2.0 * f64::from(TAPE);
    let mut s = Scrubber::new(start, 0.0, TAPE, OUT);
    let mut out = Vec::new();
    s.go(SCRUB_SPEED);
    let ramp = (SCRUB_RAMP.as_secs_f64() * f64::from(OUT)) as usize;
    s.render(&tape, 2 * ramp, &mut out);
    s.go(0.0);
    s.render(&tape, 2 * ramp, &mut out);
    let first = out[0].abs();
    let last = out[out.len() - WIDTH].abs();
    assert!(first < 1.0 && last < 1.0, "{first} {last}");
    assert!(out.iter().any(|x| x.abs() > 500_000.0), "it sounds between");
    let at_rest = s.position();
    s.render(&tape, 1_000, &mut out);
    assert_eq!(s.position(), at_rest, "at a stand it stays");
}

/// Before the track's start and after its end it is silent, and the
/// position goes no further than either.
#[test]
fn the_track_s_ends_stop_the_reading() {
    let tape = sine_tape(440.0, TAPE as usize, 1_000_000.0);
    let mut s = Scrubber::new(100.0, -SCRUB_SPEED, TAPE, OUT);
    s.set_end(f64::from(TAPE));
    let mut out = Vec::new();
    s.render(&tape, 2_000, &mut out);
    assert_eq!(s.position(), 0.0);
    assert!(out[out.len() - WIDTH].abs() < 1.0);
    s.go(SCRUB_SPEED);
    s.render(&tape, OUT as usize, &mut out);
    assert_eq!(s.position(), f64::from(TAPE));
}

/// A tape holds what follows what it holds, or comes just before it, and
/// lets go of what is far.
#[test]
fn a_tape_holds_one_stretch() {
    let mut tape = Tape::new(2);
    assert!(tape.put(10, &[1.0, 1.0, 2.0, 2.0]));
    assert!(tape.put(12, &[3.0, 3.0]));
    assert!(tape.put(8, &[0.0; 4]));
    assert!(!tape.put(20, &[9.0, 9.0]), "a gap");
    assert_eq!((tape.start(), tape.end()), (8, 13));
    assert!(tape.covers(8, 13) && !tape.covers(7, 13));
    tape.keep(10, 12);
    assert_eq!((tape.start(), tape.end()), (10, 12));
    // Past the track's end: silence, so covered.
    tape.set_track_end(12);
    assert!(tape.covers(10, 20) && !tape.covers(9, 20));
    assert!(tape.covers(-5, 0));
}

/// Where the tape runs short (its feed behind), the reading eases to a
/// stand before it runs out, silent there, the frames going on; once the
/// tape has room again it goes on as asked, and never a step on the way.
#[test]
fn short_of_tape_it_eases_to_a_stand_and_goes_on_when_there_is_more() {
    let level_dc = 1_000_000.0;
    let mut tape = Tape::new(WIDTH);
    let second = TAPE as usize;
    // Held: from 2 s to 4 s of a 4-second track.
    assert!(tape.put(
        2 * second as i64,
        &vec![level_dc as f32; 2 * second * WIDTH]
    ));
    tape.set_track_end(4 * second as i64);
    let start = 3.5 * f64::from(TAPE);
    let mut s = Scrubber::new(start, 1.0, TAPE, OUT);
    s.go(-SCRUB_SPEED);
    let mut out = Vec::new();
    s.render(&tape, 2 * OUT as usize, &mut out);
    assert!(s.starved() && s.speed() == 0.0, "a stand");
    assert!(s.position() > 2.0 * f64::from(TAPE), "within what is held");
    assert_eq!(out.len(), 2 * OUT as usize * WIDTH, "the frames go on");
    assert!(out[out.len() - WIDTH].abs() < 1.0, "silent at a stand");
    // More before it: on backwards again.
    assert!(tape.put(0, &vec![level_dc as f32; 2 * second * WIDTH]));
    s.render(&tape, OUT as usize, &mut out);
    assert!(!s.starved() && s.speed() == -SCRUB_SPEED);
    let largest = out
        .iter()
        .step_by(WIDTH)
        .collect::<Vec<_>>()
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    assert!(largest < 0.01 * level_dc, "a step of {largest}");
}

/// A track's stems kept: `samples` (stereo) a quarter in each stem.
struct Kept {
    track: std::path::PathBuf,
    stems: std::path::PathBuf,
}

impl crate::stem_file::StemStore for Kept {
    fn open(&self, path: &std::path::Path) -> Option<crate::stem_file::StemFile> {
        (path == self.track)
            .then(|| crate::stem_file::StemFile::open(&self.stems).ok())
            .flatten()
    }
}

/// Held backwards at twice the speed for many seconds, the feed keeps the
/// tape ahead of the reading from the stems kept, what is read is the track
/// read backwards (the stems' sum), and the tape stays a few seconds long.
#[test]
fn a_long_hold_backwards_reads_the_stems_backwards() {
    use crate::stem_file::StemWriter;
    use crate::stems::PerStem;
    let dir = jodel_testkit::TempDir::new("scrub-long");
    let (hz, amp) = (50.0, 2_000_000.0);
    let frames = 30 * TAPE as usize;
    let full = f64::from(1u32 << 23);
    let quarter: Vec<f32> = (0..frames)
        .map(|n| (sine_at(hz, amp, n as f64) / full / 4.0) as f32)
        .collect();
    let stems = dir.join("kept.stems");
    let mut w = StemWriter::create(&stems, TAPE, "test").unwrap();
    w.push(PerStem::from_fn(|_| [&quarter[..], &quarter[..]]))
        .unwrap();
    w.finish().unwrap();
    let track = dir.join("song.flac");
    let store = std::sync::Arc::new(Kept {
        track: track.clone(),
        stems,
    });
    let (mut feed, mut tape) = Feed::new(track, TAPE, Some(frames as u64), store);
    let start = 28.0 * f64::from(TAPE);
    let mut s = Scrubber::new(start, -SCRUB_SPEED, TAPE, OUT);
    // Twelve seconds of the track, backwards: six of output, a piece at a
    // time once the feed has the tape ahead of it.
    let (total, piece) = (6 * OUT as usize, 4_096);
    let ahead = i64::from(TAPE);
    let mut out = Vec::new();
    let (mut made, mut longest) = (0, 0);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while made < total {
        assert!(
            std::time::Instant::now() < deadline,
            "only {made} of {total}"
        );
        feed.fill(&mut tape, s.position());
        assert!(feed.failed().is_none());
        let p = s.position() as i64;
        if !tape.covers((p - ahead).max(0), p + 1) {
            std::thread::sleep(std::time::Duration::from_millis(1));
            continue;
        }
        out.clear();
        let n = piece.min(total - made);
        s.render(&tape, n, &mut out);
        assert!(!s.starved());
        let step = s.step();
        for i in (0..n).step_by(97) {
            let pos = start - SCRUB_SPEED * step * (made + i) as f64;
            // The stems' left channels sum to the track.
            let got: f64 = (0..4).map(|k| out[i * WIDTH + 2 * k]).sum();
            let want = sine_at(hz, amp, pos);
            assert!((got - want).abs() < amp * 2e-3, "at {pos}: {got} vs {want}");
        }
        made += n;
        longest = longest.max(tape.frames());
    }
    assert!((s.position() - (start - 12.0 * f64::from(TAPE))).abs() < 1.0);
    // Six seconds either side at most, a stretch besides.
    assert!(longest < 15 * TAPE as usize, "{longest} frames held");
}
