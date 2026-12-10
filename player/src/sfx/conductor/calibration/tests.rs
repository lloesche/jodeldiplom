//! The law across songs (the six set by ear, the fit's scatter as
//! [`UP`]) and within one ([`Course`]): measured songs with a quiet intro,
//! a quiet bridge, a silent break and a loud chorus, read by the meter
//! the songs are read by; and, song-wide, that every level is the law's
//! for its window and within its bounds, over long curves of jumps,
//! silences and spikes.

use super::*;
use jodel_rhythm::loudness::Meter;

#[test]
fn the_level_follows_the_loudness_by_the_slope_and_no_further_than_most() {
    assert_eq!(trim(Some(REFERENCE)), 0.0);
    assert_eq!(trim(None), 0.0);
    assert_eq!(trim(Some(f64::NEG_INFINITY)), 0.0);
    assert!((trim(Some(REFERENCE + 4.0)) - 1.08).abs() < 1e-5);
    assert!((trim(Some(REFERENCE - 2.0)) + 0.54).abs() < 1e-5);
    assert_eq!(trim(Some(REFERENCE + 40.0)), MOST as f32);
    assert_eq!(trim(Some(REFERENCE - 40.0)), -MOST as f32);
}

/// The six songs set by ear: their loudness as played and the Effects
/// strip's setting (at the old bus level, 8 dB): a louder song is never
/// put under a quieter one, and each lands within 1.0 dB of its setting
/// (all but one within 0.6); off the line by [`UP`] as a root mean
/// square.
#[test]
fn the_songs_set_by_ear_land_near_their_settings_in_order() {
    let set = [
        (-11.06, -3.0),
        (-14.96, -5.0),
        (-14.95, -5.0),
        (-9.35, -4.0),
        (-10.39, -4.0),
        (-22.16, -7.0),
    ];
    let old = super::super::LEVEL - 8.0;
    let mut off = Vec::new();
    for (lufs, strip) in set {
        let at = f64::from(old + trim(Some(lufs)));
        off.push((at - strip).abs());
        assert!(
            (at - strip).abs() <= 1.0,
            "{lufs} LUFS: {at:.2} dB, set {strip}"
        );
    }
    assert_eq!(off.iter().filter(|&&d| d > 0.6).count(), 1, "{off:?}");
    let rms = (off.iter().map(|d| d * d).sum::<f64>() / off.len() as f64).sqrt();
    assert!((rms - UP).abs() < 0.005, "the fit's scatter {rms:.3} dB");
    let mut by_loudness = set.map(|(lufs, _)| lufs);
    by_loudness.sort_by(f64::total_cmp);
    let levels = by_loudness.map(|l| trim(Some(l)));
    assert!(levels.windows(2).all(|w| w[0] <= w[1]), "{levels:?}");
    assert!(levels[0] < 0.0 && levels[5] > 0.0);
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

/// The law's level for a passage at `lufs`, dB.
fn law_at(lufs: f64) -> f32 {
    (SLOPE * (lufs - REFERENCE)) as f32
}

fn near(a: f32, b: f32, within: f32) -> bool {
    (a - b).abs() <= within
}

/// A quiet intro (30 s at -26 LUFS, then -12): the sounds in the intro
/// take the law's level for it, 3.8 dB under the loud part's; the loud
/// part's is the song's whole level (the intro gated out of it, as
/// BS.1770 gates). A sound takes the level of the 3 s up to it: the
/// intro's until the loud part starts, the loud part's 3 s in.
#[test]
fn a_quiet_intro_takes_the_sounds_lower() {
    let (lufs, short) = song(&[(Some(-26.0), 30.0), (Some(-12.0), 60.0)]);
    let course = Course::of(lufs, &short);
    let (quiet, loud) = (law_at(-26.0), law_at(-12.0));
    assert!(near(course.whole(), loud, 0.05), "{}", course.whole());
    for t in [0.0, 10.0, 20.0, 29.9] {
        assert!(near(course.at(t), quiet, 0.05), "{} at {t} s", course.at(t));
    }
    for t in [33.0, 45.0, 60.0, 89.0, 200.0] {
        assert!(near(course.at(t), loud, 0.05), "{} at {t} s", course.at(t));
    }
    let between = course.at(31.0);
    assert!(quiet + 0.5 < between && between < loud - 0.5, "{between}");
    assert!(quiet < loud - 3.5);
}

/// A quiet bridge between loud parts takes the sounds down by the law
/// while it plays, and back up after it.
#[test]
fn a_quiet_bridge_takes_the_sounds_lower() {
    let parts = [
        (Some(-12.0), 40.0),
        (Some(-26.0), 20.0),
        (Some(-12.0), 40.0),
    ];
    let (lufs, short) = song(&parts);
    let course = Course::of(lufs, &short);
    let (quiet, loud) = (law_at(-26.0), law_at(-12.0));
    for t in [20.0, 39.9, 63.0, 80.0] {
        assert!(near(course.at(t), loud, 0.05), "{} at {t} s", course.at(t));
    }
    for t in [43.0, 50.0, 59.9] {
        assert!(near(course.at(t), quiet, 0.05), "{} at {t} s", course.at(t));
    }
}

/// Silence is not the programme: a silent break, a silent start and a
/// silent end take the level of the song's quietest passages (the low
/// end of its range: here windows partly over a silence), never the
/// clamp, however long they last; the music around them keeps its own.
#[test]
fn silence_does_not_drive_the_level_to_the_clamp() {
    let parts = [
        (None, 5.0),
        (Some(-12.0), 40.0),
        (None, 30.0),
        (Some(-12.0), 40.0),
        (None, 10.0),
    ];
    let (lufs, short) = song(&parts);
    let course = Course::of(lufs, &short);
    let loud = law_at(-12.0);
    let (low, _) = range(&short).unwrap();
    let floor = law_at(low);
    assert!(near(course.whole(), loud, 0.05));
    for t in [0.0, 2.0, 55.0, 60.0, 70.0, 300.0] {
        assert!(near(course.at(t), floor, 1e-4), "{} at {t} s", course.at(t));
    }
    for t in [25.0, 100.0] {
        assert!(near(course.at(t), loud, 0.05), "{} at {t} s", course.at(t));
    }
    let least = course.levels().iter().copied().fold(f32::MAX, f32::min);
    assert!(near(least, floor, 1e-4), "{least} dB");
    assert!(least > loud - 1.0, "{least} dB, {low} LUFS");
    assert!(least > -MOST as f32 + 2.0);
    // A song that is all silence: flat, at the reference.
    let (lufs, short) = song(&[(None, 20.0)]);
    assert_eq!(Course::of(lufs, &short), Course::flat(None));
    assert_eq!(Course::of(lufs, &short).at(5.0), 0.0);
}

/// A loud chorus over a song otherwise at -16 LUFS takes the sounds no
/// more than [`UP`] over the song's whole level, however loud it is.
#[test]
fn a_loud_chorus_lifts_the_sounds_no_further_than_up() {
    let parts = [(Some(-16.0), 40.0), (Some(-6.0), 20.0), (Some(-16.0), 40.0)];
    let (lufs, short) = song(&parts);
    let course = Course::of(lufs, &short);
    let top = course.whole() + UP as f32;
    assert!(law_at(-6.0) > top + 1.0, "the law would go higher");
    assert!(near(course.at(55.0), top, 1e-4), "{}", course.at(55.0));
    assert!(course.levels().iter().all(|&l| l <= top + 1e-6));
}

/// Not measured over time (or not at all): the whole's level throughout.
#[test]
fn a_course_with_no_curve_is_the_whole_s() {
    let flat = Course::flat(Some(-8.0));
    assert_eq!(flat.whole(), trim(Some(-8.0)));
    for t in [-1.0, 0.0, 100.0, f64::NAN] {
        assert_eq!(flat.at(t), trim(Some(-8.0)));
    }
    assert_eq!(Course::of(Some(-8.0), &[]), flat);
    assert_eq!(Course::flat(None).at(3.0), 0.0);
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
/// each): every level is the law's for its window, held to the song's
/// range, within [-[`MOST`], whole + [`UP`]]; and the level at a moment is
/// the one of the window last ended then, sampled every 10 ms.
#[test]
fn every_level_is_the_law_s_for_its_window() {
    for seed in 1..=8 {
        let short = wild_curve(seed, 36_000);
        let lufs = Some(-30.0 + 25.0 * Lcg(seed).next());
        let course = Course::of(lufs, &short);
        let levels = course.levels();
        assert_eq!(levels.len(), short.len());
        let (low, high) = range(&short).unwrap();
        let top = (course.whole() + UP as f32).min(MOST as f32);
        for (k, (&level, &l)) in levels.iter().zip(&short).enumerate() {
            let law = law_at(l.clamp(low, high)).clamp(-MOST as f32, top);
            assert!(near(level, law, 1e-5), "seed {seed} at {k}: {level}, {law}");
            assert!((-MOST as f32 - 1e-6..=top + 1e-6).contains(&level));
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
