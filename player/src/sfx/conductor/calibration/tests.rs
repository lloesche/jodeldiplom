//! The rule: a fixed distance under the music across quiet and loud
//! passages, never over 0 dB, the floor under near silence; the numbers of
//! the songs it was set by (Fast Car's verses and chorus, My Immortal's
//! quiet and loud parts, Joyride); and within a song ([`Course`]):
//! measured songs with a quiet intro, a quiet bridge, silent breaks and a
//! loud chorus read by the meter the songs are read by, and song-wide,
//! over long curves of jumps, silences and spikes, every level the rule's
//! for the quietest window of its passage.

use super::*;
use jodel_rhythm::loudness::Meter;

/// A word's pop with its clinks at 0 dB, rendered by the conductor and
/// read as a meter reads it: its loudest momentary loudness (400 ms),
/// LUFS.
const POP: f64 = -21.9;

/// How far a pop sits under music at `lufs`, LU (positive: under).
fn pop_under(lufs: f64) -> f64 {
    lufs - (POP + f64::from(level(lufs)))
}

fn near(a: f32, b: f32, within: f32) -> bool {
    (a - b).abs() <= within
}

/// Under the reference the sounds follow the music one for one: the same
/// distance under it at every loudness down to the floor's; at the
/// reference and over it, 0 dB and never more; silence, near silence and
/// a number that is none, the floor.
#[test]
fn the_sounds_keep_a_fixed_distance_under_the_music_and_never_go_over_0_db() {
    let distance = REFERENCE - POP;
    let mut lufs = REFERENCE - f64::from(-FLOOR);
    while lufs <= REFERENCE {
        assert!(near(level(lufs), (lufs - REFERENCE) as f32, 1e-5), "{lufs}");
        assert!((pop_under(lufs) - distance).abs() < 1e-5, "{lufs}");
        lufs += 0.1;
    }
    for lufs in [REFERENCE, -9.0, -5.0, 0.0, 10.0, f64::INFINITY] {
        assert_eq!(level(lufs), 0.0, "{lufs} LUFS");
        assert!(pop_under(lufs) >= distance - 1e-9);
    }
    for lufs in [-31.0, -40.0, -70.0, -200.0, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(level(lufs), FLOOR, "{lufs} LUFS");
    }
    // The levels never go up as the music goes down.
    let levels: Vec<f32> = (0..=600)
        .map(|k| level(-60.0 + 0.1 * f64::from(k)))
        .collect();
    assert!(levels.windows(2).all(|w| w[0] <= w[1]));
    assert!(levels.iter().all(|&l| (FLOOR..=0.0).contains(&l)));
}

/// The songs the rule was set by, short-term as played (voice muted):
/// over Fast Car's verses (-25.3 to -23.1 LUFS, where a pop sat level
/// with the music) and its chorus (-17.7), My Immortal's quiet part (-26)
/// and loud part (-11.5), and Joyride (-14.8 to -9.5, its median -11.5:
/// a pop about 10 LU under, which sounded right) a pop sits at least 10 LU
/// under the music, and about 11 wherever the music is under the
/// reference.
#[test]
fn the_songs_numbers_land_a_pop_about_ten_lu_under_the_music() {
    for (song, lufs) in [
        ("Fast Car, verse", -25.3),
        ("Fast Car, verse", -24.3),
        ("Fast Car, verse", -23.1),
        ("Fast Car, chorus", -17.7),
        ("My Immortal, quiet", -26.0),
        ("Joyride, quiet", -14.8),
    ] {
        let under = pop_under(lufs);
        assert!(
            (10.5..11.5).contains(&under),
            "{song} at {lufs}: {under:.1} LU"
        );
    }
    for (song, lufs) in [
        ("My Immortal, loud", -11.5),
        ("Joyride, median", -11.5),
        ("Joyride, loud", -9.5),
    ] {
        let under = pop_under(lufs);
        assert!(
            (10.0..13.0).contains(&under),
            "{song} at {lufs}: {under:.1} LU"
        );
    }
    // Fast Car's verse takes the sounds 13 dB down or more.
    assert!(level(-24.3) <= -13.0);
}

/// The rate the test songs are made at, Hz.
const RATE_HZ: u32 = 16_000;

/// A song of stereo sines at 1 kHz, each part its level (dBFS at its
/// peak, which reads as as many LUFS; none: silence) for its seconds, as
/// the karaoke's meter reads it: its integrated loudness and short-term
/// curve.
fn song(parts: &[(Option<f64>, f64)]) -> (Option<f64>, Vec<f64>) {
    let mut meter = Meter::new(RATE_HZ);
    let mut at = 0usize;
    for &(level, seconds) in parts {
        let n = (seconds * f64::from(RATE_HZ)) as usize;
        let amplitude = level.map_or(0.0, |l| jodel_synth::maths::pow_f64(10.0, l / 20.0));
        let x: Vec<f32> = (at..at + n)
            .map(|i| {
                let t = i as f64 / f64::from(RATE_HZ);
                (amplitude * jodel_synth::maths::sin_f64(std::f64::consts::TAU * 1_000.0 * t))
                    as f32
            })
            .collect();
        meter.push(&x, &x);
        at += n;
    }
    (meter.integrated(), meter.short_term())
}

/// A quiet intro (30 s at -26 LUFS, then -12): the sounds in the intro
/// take the rule's level for it, 14 dB under the loud part's; the loud
/// part's is the song's whole level (the intro gated out of it, as
/// BS.1770 gates). A sound takes the quietest of the 3 s before it and
/// the 3 s after: the intro's until the loud part has been under way 3 s.
#[test]
fn a_quiet_intro_takes_the_sounds_lower() {
    let (lufs, short) = song(&[(Some(-26.0), 30.0), (Some(-12.0), 60.0)]);
    let course = Course::of(lufs, &short);
    let (quiet, loud) = (level(-26.0), level(-12.0));
    assert!(near(course.whole(), loud, 0.05), "{}", course.whole());
    for t in [0.0, 10.0, 20.0, 29.9] {
        assert!(near(course.at(t), quiet, 0.05), "{} at {t} s", course.at(t));
    }
    for t in [33.0, 45.0, 60.0, 89.0, 200.0] {
        assert!(near(course.at(t), loud, 0.05), "{} at {t} s", course.at(t));
    }
    // The intro's last seconds still in the window: on the way up.
    let between = course.at(31.0);
    assert!(quiet + 0.5 < between && between < loud - 0.5, "{between}");
    assert!(near(quiet, loud - 14.0, 0.05));
}

/// A quiet bridge between loud parts takes the sounds down by the rule
/// while it plays, and from 3 s before it starts (the drop seen coming);
/// back up only once the loud part after it is under way.
#[test]
fn a_quiet_bridge_takes_the_sounds_lower_before_it_starts() {
    let parts = [
        (Some(-12.0), 40.0),
        (Some(-26.0), 20.0),
        (Some(-12.0), 40.0),
    ];
    let (lufs, short) = song(&parts);
    let course = Course::of(lufs, &short);
    let (quiet, loud) = (level(-26.0), level(-12.0));
    for t in [20.0, 36.5, 63.0, 80.0] {
        assert!(near(course.at(t), loud, 0.05), "{} at {t} s", course.at(t));
    }
    for t in [37.5, 39.9, 43.0, 50.0, 59.9] {
        assert!(course.at(t) < loud - 0.5, "{} at {t} s", course.at(t));
    }
    for t in [43.0, 50.0, 59.9] {
        assert!(near(course.at(t), quiet, 0.05), "{} at {t} s", course.at(t));
    }
}

/// Silence and near silence take the sounds to the floor, never held up
/// to the song's quieter passages: a silent start, a break and a silent
/// end; the music around them keeps its own level. A song that is all
/// silence: the floor throughout, and as a whole.
#[test]
fn silence_takes_the_sounds_to_the_floor() {
    let parts = [
        (None, 5.0),
        (Some(-12.0), 40.0),
        (None, 30.0),
        (Some(-12.0), 40.0),
        (None, 10.0),
    ];
    let (lufs, short) = song(&parts);
    let course = Course::of(lufs, &short);
    let loud = level(-12.0);
    assert!(near(course.whole(), loud, 0.05));
    for t in [0.0, 2.0, 50.0, 60.0, 70.0, 300.0] {
        assert_eq!(course.at(t), FLOOR, "at {t} s");
    }
    for t in [25.0, 100.0] {
        assert!(near(course.at(t), loud, 0.05), "{} at {t} s", course.at(t));
    }
    let (lufs, short) = song(&[(None, 20.0)]);
    let course = Course::of(lufs, &short);
    assert_eq!(course.whole(), FLOOR);
    assert!(course.levels().iter().all(|&l| l == FLOOR));
}

/// A loud chorus takes the sounds to 0 dB and no higher, however loud.
#[test]
fn a_loud_chorus_takes_the_sounds_no_higher_than_0_db() {
    let parts = [(Some(-16.0), 40.0), (Some(-4.0), 20.0), (Some(-16.0), 40.0)];
    let (lufs, short) = song(&parts);
    let course = Course::of(lufs, &short);
    assert_eq!(course.at(50.0), 0.0);
    assert!(course.levels().iter().all(|&l| l <= 0.0));
    assert!(near(course.at(20.0), level(-16.0), 0.05));
}

/// No short-term values: the whole's level throughout.
#[test]
fn a_course_with_no_curve_is_the_whole_s() {
    let flat = Course::of(Some(-18.0), &[]);
    assert_eq!(flat.whole(), level(-18.0));
    for t in [-1.0, 0.0, 100.0, f64::NAN] {
        assert_eq!(flat.at(t), level(-18.0));
    }
    assert_eq!(Course::of(None, &[]).at(3.0), FLOOR);
}

/// A pseudo-random generator for the long curves (the same every run).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A short-term curve of `steps` values: stretches of random length (a
/// step to 20 s) at random levels, silence, near silence and single
/// spikes among them.
fn wild_curve(seed: u64, steps: usize) -> Vec<f64> {
    let mut r = Lcg(seed);
    let mut out = Vec::with_capacity(steps);
    while out.len() < steps {
        let len = 1 + (r.next() * 200.0) as usize;
        let pick = r.next();
        let level = if pick < 0.1 {
            f64::NEG_INFINITY
        } else if pick < 0.15 {
            -80.0
        } else if pick < 0.25 {
            -60.0 + 20.0 * r.next()
        } else if pick < 0.3 {
            // A spike: loud and brief.
            out.push(-2.0);
            continue;
        } else {
            -35.0 + 30.0 * r.next()
        };
        out.extend(std::iter::repeat_n(level, len));
    }
    out.truncate(steps);
    out
}

/// Song-wide, over long curves of jumps, silences and spikes (an hour
/// each): every level is the rule's for the quietest window of its
/// passage (those ending from it to 3 s later), so no sound is ever
/// louder than the rule allows over any of the music it sits on; within
/// [`FLOOR`] and 0 dB; and the level at a moment is the one of the window
/// last ended then, sampled every 10 ms.
#[test]
fn every_level_is_the_rule_s_for_the_quietest_of_its_passage() {
    let ahead = (AHEAD / STEP).round() as usize;
    for seed in 1..=8 {
        let short = wild_curve(seed, 36_000);
        let lufs = Some(-30.0 + 25.0 * Lcg(seed).next());
        let course = Course::of(lufs, &short);
        let levels = course.levels();
        assert_eq!(levels.len(), short.len());
        for (k, &got) in levels.iter().enumerate() {
            let passage = &short[k..(k + ahead + 1).min(short.len())];
            let want = passage.iter().map(|&l| level(l)).fold(0.0, f32::min);
            assert_eq!(got, want, "seed {seed} at {k}");
            assert!(passage.iter().all(|&l| got <= level(l)));
            assert!((FLOOR..=0.0).contains(&got));
        }
        let mut t = 0.0;
        while t < short.len() as f64 * STEP + 5.0 {
            let k =
                (((t - SHORT_TERM) / STEP + 1e-9).floor().max(0.0) as usize).min(levels.len() - 1);
            assert_eq!(course.at(t), levels[k], "seed {seed} at {t:.2} s");
            t += 0.01;
        }
    }
}
