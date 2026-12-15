//! The pitch of one voice as it is sung (a singer at a microphone), frame
//! by frame as the samples come in: YIN (de Cheveigné and Kawahara, 2002).
//! [`crate::pitch`] hears a whole song at once and needs the frames around
//! each; this needs only the last [`WINDOW`] seconds, a frame every
//! [`HOP`] seconds, so it keeps up live on the processor.
//!
//! The voice comes in at any rate and is brought to [`RATE`] (a box filter
//! over each output sample's input span), then to the band its pitch is
//! clearest in, [`BAND_LOW`] to [`BAND_HIGH`]. For each frame
//! over [`WINDOW`]: the difference of the signal with itself `tau` samples
//! later, normalised by its running mean (YIN's cumulative mean normalised
//! difference), the first dip under [`THRESHOLD`] from the shortest period
//! up (else none: not a clear pitch), refined between its neighbours by a
//! parabola. A frame quieter than [`QUIET_DB`] in the band has none either
//! (breath, the room); one as loud or louder has a voice there, with a
//! pitch or without ([`Yin::push_voiced`]: a scream, a rapped consonant).
//!
//! The band matters at a laptop's own microphone: what the echo canceller
//! leaves of the music's cymbals and hi-hats, and a fan's hiss, lie above
//! a kilohertz, as loud as the voice; a fan's rumble and the bass below
//! the voice. In the difference they weigh as much as the voice does, so
//! a voice sung clearly under them has no dip under the threshold. A
//! voice's period shows as well in its harmonics in the band; a bass's
//! too, its lowest notes under [`BAND_LOW`]: its harmonics repeat at its
//! own period.

use crate::biquad::Biquad;

/// The rate the voice is heard at.
pub const RATE: u32 = 16_000;
/// The seconds a frame hears.
pub const WINDOW: f64 = 0.04;
/// The seconds from frame to frame (as [`crate::waveform::FPS`]).
pub const HOP: f64 = 0.01;
/// The lowest pitch heard, in Hz (a bass's low notes).
pub const LOWEST: f64 = 70.0;
/// The highest, in Hz (a soprano's high ones).
pub const HIGHEST: f64 = 1000.0;
/// How clear a period must be (YIN's threshold: lower is stricter).
pub const THRESHOLD: f32 = 0.15;
/// The band the voice is heard in, Hz: a fourth-order high-pass at the
/// low edge, a second-order low-pass at the high one (both Butterworth).
/// On kept singing at a laptop, the low edge anywhere from 110 to 130 Hz
/// hears as much; from 150 Hz a low voice's notes jump an octave more
/// often, and without it a bass left by the echo canceller is a pitch.
pub const BAND_LOW: f64 = 120.0;
/// See [`BAND_LOW`].
pub const BAND_HIGH: f64 = 1000.0;
/// A frame quieter than this (dB of full scale, RMS) has no pitch.
pub const QUIET_DB: f32 = -50.0;

/// A live pitch tracker: [`Yin::push`] the voice as it comes, a pitch (or
/// none) a frame.
pub struct Yin {
    /// Working sample rate (capped at [`RATE`]; native rate when below it).
    rate: u32,
    /// Input samples to an output one, and how far into the next one.
    step: f64,
    at: f64,
    sum: f32,
    count: u32,
    /// The voice at `self.rate`: up to two windows of it, the last
    /// [`WINDOW`] the one heard.
    voice: Vec<f32>,
    /// Samples since the last frame.
    since: usize,
    window: usize,
    hop: usize,
    diff: Vec<f32>,
    band: Band,
}

/// The filter to the voice's band, at the working rate.
struct Band([Biquad<f32>; 3]);

impl Band {
    fn new(rate: u32) -> Band {
        // A fourth-order Butterworth's two sections: quality 1/(2·cos(π/8))
        // and 1/(2·cos(3π/8)).
        let sr = f64::from(rate);
        Band([
            section(BAND_LOW, 0.541_196_1, true, sr),
            section(BAND_LOW, 1.306_563, true, sr),
            section(BAND_HIGH, std::f64::consts::FRAC_1_SQRT_2, false, sr),
        ])
    }

    fn run(&mut self, x: f32) -> f32 {
        self.0.iter_mut().fold(x, |y, section| section.run(y))
    }
}

/// A high-pass (`high`) or low-pass section at `hz` with quality `q`, at
/// `rate` Hz (pass-through when `hz` is too close to Nyquist).
fn section(hz: f64, q: f64, high: bool, rate: f64) -> Biquad<f32> {
    if !rate.is_finite() || rate <= 0.0 || hz >= 0.45 * rate {
        return Biquad::new([1.0, 0.0, 0.0], [0.0, 0.0]);
    }
    let w = std::f64::consts::TAU * hz / rate;
    let (sin, cos) = w.sin_cos();
    let alpha = sin / (2.0 * q);
    let a0 = 1.0 + alpha;
    let (b0, b1) = if high {
        ((1.0 + cos) / 2.0, -(1.0 + cos))
    } else {
        ((1.0 - cos) / 2.0, 1.0 - cos)
    };
    Biquad::new(
        [(b0 / a0) as f32, (b1 / a0) as f32, (b0 / a0) as f32],
        [(-2.0 * cos / a0) as f32, ((1.0 - alpha) / a0) as f32],
    )
}

impl Yin {
    /// A tracker for a voice at `rate` samples a second.
    pub fn new(rate: u32) -> Yin {
        let input_rate = rate.max(1);
        let work_rate = input_rate.min(RATE);
        let window = ((WINDOW * f64::from(work_rate)).round() as usize).max(4);
        let hop = ((HOP * f64::from(work_rate)).round() as usize).max(1);
        Yin {
            rate: work_rate,
            step: f64::from(input_rate) / f64::from(work_rate),
            at: 0.0,
            sum: 0.0,
            count: 0,
            voice: Vec::with_capacity(2 * window),
            since: 0,
            window,
            hop,
            diff: Vec::new(),
            band: Band::new(work_rate),
        }
    }

    /// Takes `samples` of the voice; calls `frame` with each frame's pitch
    /// (hundredths of a MIDI note, 6900 the A at 440 Hz) or none, in order.
    pub fn push(&mut self, samples: &[f32], mut frame: impl FnMut(Option<f32>)) {
        self.push_voiced(samples, |pitch, _| frame(pitch));
    }

    /// As [`Yin::push`], each frame's pitch (or none) told with whether a
    /// voice is there at all: the band no quieter than [`QUIET_DB`], with a
    /// pitch or without (a rapped consonant, a scream).
    pub fn push_voiced(&mut self, samples: &[f32], mut frame: impl FnMut(Option<f32>, bool)) {
        for &x in samples {
            self.sum += x;
            self.count += 1;
            self.at += 1.0;
            if self.at < self.step {
                continue;
            }
            self.at -= self.step;
            let y = self.band.run(self.sum / self.count as f32);
            self.sum = 0.0;
            self.count = 0;
            // The voice grows to two windows, then drops the older one: a
            // window moved once a window, not once a sample.
            if self.voice.len() == 2 * self.window {
                self.voice.drain(..self.window);
            }
            self.voice.push(y);
            self.since += 1;
            if self.since >= self.hop && self.voice.len() >= self.window {
                self.since = 0;
                let voiced = self.voiced();
                frame(if voiced { self.pitch() } else { None }, voiced);
            }
        }
    }

    /// Every frame of a whole recording, `samples` at `rate`: frame `k`
    /// hears the [`WINDOW`] that ends `k` [`HOP`]s after the first full
    /// one, so its middle is `WINDOW / 2 + k · HOP` seconds in.
    pub fn track(samples: &[f32], rate: u32) -> Vec<Option<f32>> {
        let mut yin = Yin::new(rate);
        let mut out = Vec::with_capacity(samples.len() / (yin.hop.max(1)) + 1);
        yin.push(samples, |p| out.push(p));
        out
    }

    /// Whether a voice is in the last [`WINDOW`]: its band no quieter
    /// than [`QUIET_DB`].
    fn voiced(&self) -> bool {
        let x = &self.voice[self.voice.len() - self.window..];
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        20.0 * rms.max(1e-9).log10() >= QUIET_DB
    }

    /// The pitch of the last [`WINDOW`], if clear (its voice there:
    /// [`Yin::voiced`]).
    fn pitch(&mut self) -> Option<f32> {
        let x = &self.voice[self.voice.len() - self.window..];
        let rate = f64::from(self.rate);
        let shortest = (rate / HIGHEST).floor() as usize;
        let longest = ((rate / LOWEST).ceil() as usize).min(x.len() / 2);
        if longest <= shortest.max(2) {
            return None;
        }
        let span = x.len() - longest;
        self.diff.clear();
        self.diff.resize(longest + 1, 0.0);
        for (tau, slot) in self.diff.iter_mut().enumerate().skip(1) {
            *slot = x[..span]
                .iter()
                .zip(&x[tau..tau + span])
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
        }
        // The cumulative mean normalised difference.
        let mut running = 0.0f32;
        self.diff[0] = 1.0;
        for (tau, slot) in self.diff.iter_mut().enumerate().skip(1) {
            running += *slot;
            *slot = if running > 0.0 {
                *slot * tau as f32 / running
            } else {
                1.0
            };
        }
        let d = &self.diff;
        let mut tau = shortest.max(2);
        while tau < longest {
            if d[tau] < THRESHOLD {
                // To the bottom of the dip.
                while tau + 1 < longest && d[tau + 1] < d[tau] {
                    tau += 1;
                }
                let (a, b, c) = (d[tau - 1], d[tau], d[tau + 1]);
                let bend = a - 2.0 * b + c;
                let shift = if bend.abs() > 1e-9 {
                    0.5 * (a - c) / bend
                } else {
                    0.0
                };
                let period = tau as f64 + f64::from(shift.clamp(-1.0, 1.0));
                let hz = rate / period;
                return Some((100.0 * (69.0 + 12.0 * (hz / 440.0).log2())) as f32);
            }
            tau += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, seconds: f64, level: f64) -> Vec<f32> {
        (0..(seconds * f64::from(rate)) as usize)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                // A voice-like tone: its fundamental and two overtones.
                (level
                    * (0.6 * (std::f64::consts::TAU * hz * t).sin()
                        + 0.3 * (std::f64::consts::TAU * 2.0 * hz * t).sin()
                        + 0.1 * (std::f64::consts::TAU * 3.0 * hz * t).sin()))
                    as f32
            })
            .collect()
    }

    fn frames(rate: u32, samples: &[f32]) -> Vec<Option<f32>> {
        let mut yin = Yin::new(rate);
        let mut out = Vec::new();
        // In pieces, as a device gives them.
        for piece in samples.chunks(441) {
            yin.push(piece, |p| out.push(p));
        }
        out
    }

    #[test]
    fn a_sung_note_is_heard_at_its_pitch_at_any_rate() {
        for rate in [16_000, 44_100, 48_000] {
            for (hz, cents) in [(110.0, 4500.0), (220.0, 5700.0), (523.25, 7200.0)] {
                let out = frames(rate, &tone(rate, hz, 0.5, 0.3));
                // A frame each 10 ms once the first window is full.
                assert!((44..=47).contains(&out.len()), "{rate} {hz}: {}", out.len());
                // The first window holds the band's filter settling on the
                // note's sudden start: a little off.
                for (k, p) in out.iter().enumerate() {
                    let p = p.expect("a pitch");
                    let off = if k == 0 { 20.0 } else { 10.0 };
                    assert!((p - cents).abs() < off, "{rate} {hz} frame {k}: {p}");
                }
            }
        }
    }

    /// White noise: `n` samples in -0.5..0.5 from `seed`.
    fn noise(mut seed: u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// `x` brought to `rms`.
    fn at_rms(mut x: Vec<f32>, rms: f64) -> Vec<f32> {
        let now = (x.iter().map(|v| f64::from(v * v)).sum::<f64>() / x.len() as f64).sqrt();
        for v in &mut x {
            *v = (f64::from(*v) * rms / now) as f32;
        }
        x
    }

    /// A sung vowel at `hz`: its overtones up to 4 kHz, the `k`th at 1/k.
    fn vowel(rate: u32, hz: f64, seconds: f64, rms: f64) -> Vec<f32> {
        let overtones = (4000.0 / hz) as usize;
        let x = (0..(seconds * f64::from(rate)) as usize)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (1..=overtones)
                    .map(|k| (std::f64::consts::TAU * k as f64 * hz * t).sin() / k as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        at_rms(x, rms)
    }

    /// `x` through two one-pole low-passes at `hz`.
    fn smoothed(rate: u32, x: &[f32], hz: f64) -> Vec<f32> {
        let k = (-std::f64::consts::TAU * hz / f64::from(rate)).exp() as f32;
        let (mut a, mut b) = (0.0f32, 0.0f32);
        x.iter()
            .map(|&v| {
                a = k * a + (1.0 - k) * v;
                b = k * b + (1.0 - k) * a;
                b
            })
            .collect()
    }

    /// Hiss from 1.5 to 8 kHz (the cymbals an echo canceller leaves, a
    /// fan's hiss): white noise less its part under 1.5 kHz, smoothed
    /// above 8.
    fn hiss(rate: u32, seconds: f64, rms: f64, seed: u32) -> Vec<f32> {
        let x = noise(seed, (seconds * f64::from(rate)) as usize);
        let low = smoothed(rate, &x, 1500.0);
        let high: Vec<f32> = x.iter().zip(&low).map(|(v, l)| v - l).collect();
        at_rms(smoothed(rate, &high, 8000.0), rms)
    }

    /// Rumble under 80 Hz (a fan's, or the bass left in the room).
    fn rumble(rate: u32, seconds: f64, rms: f64, seed: u32) -> Vec<f32> {
        let x = noise(seed, (seconds * f64::from(rate)) as usize);
        at_rms(smoothed(rate, &x, 80.0), rms)
    }

    /// `parts` played together.
    fn mixed(parts: &[&[f32]]) -> Vec<f32> {
        let n = parts.iter().map(|p| p.len()).min().unwrap_or(0);
        (0..n).map(|i| parts.iter().map(|p| p[i]).sum()).collect()
    }

    fn cents(hz: f64) -> f32 {
        (100.0 * (69.0 + 12.0 * (hz / 440.0).log2())) as f32
    }

    /// The share of `heard` at `cents`, within `off`.
    fn share_at(heard: &[Option<f32>], cents: f32, off: f32) -> f64 {
        let on = heard
            .iter()
            .filter(|p| p.is_some_and(|p| (p - cents).abs() < off))
            .count();
        on as f64 / heard.len() as f64
    }

    #[test]
    fn quiet_or_noise_has_no_pitch() {
        let quiet = frames(48_000, &tone(48_000, 220.0, 0.3, 0.001));
        assert!(quiet.iter().all(Option::is_none));
        // Noise: no clear period.
        let heard = frames(48_000, &noise(1, 14_400));
        let pitched = heard.iter().filter(|p| p.is_some()).count();
        assert!(pitched * 10 < heard.len(), "{pitched} of {}", heard.len());
    }

    /// A sound with no pitch (noise in the voice's band, as a scream or a
    /// rapped consonant) is a voice there all the same; a quiet tone is
    /// none.
    #[test]
    fn a_sound_without_a_pitch_is_voiced_and_quiet_is_not() {
        let voiced = |samples: &[f32]| {
            let mut yin = Yin::new(48_000);
            let mut out = Vec::new();
            yin.push_voiced(samples, |p, v| out.push((p, v)));
            out
        };
        let noisy = voiced(&noise(1, 14_400));
        let there = noisy.iter().filter(|f| f.1).count();
        let pitched = noisy.iter().filter(|f| f.0.is_some()).count();
        assert!(there * 10 > noisy.len() * 9, "{there} of {}", noisy.len());
        assert!(pitched * 10 < noisy.len(), "{pitched}");
        let quiet = voiced(&tone(48_000, 220.0, 0.3, 0.001));
        assert!(quiet.iter().all(|f| !f.1 && f.0.is_none()));
    }

    /// A voice sung clearly under hiss as loud as it (what a laptop's echo
    /// canceller leaves of the music's cymbals): the hiss lies above the
    /// voice's band, so the voice is heard.
    #[test]
    fn a_voice_under_hiss_as_loud_is_heard() {
        let voice = vowel(48_000, 140.0, 1.0, 0.03);
        let hiss = hiss(48_000, 1.0, 0.03, 7);
        let heard = frames(48_000, &mixed(&[&voice, &hiss]));
        let share = share_at(&heard, cents(140.0), 25.0);
        assert!(share > 0.9, "{share}");
    }

    /// A laptop's fan, its rumble and its hiss, louder than the room: a
    /// voice over it is heard, the fan alone is no pitch.
    #[test]
    fn a_voice_over_a_fan_is_heard_and_the_fan_alone_is_no_pitch() {
        let fan = mixed(&[
            &hiss(48_000, 2.0, 0.02, 3),
            &rumble(48_000, 2.0, 0.02, 5),
            &at_rms(noise(9, 96_000), 0.005),
        ]);
        let alone = frames(48_000, &fan);
        let pitched = alone.iter().filter(|p| p.is_some()).count();
        assert_eq!(pitched, 0, "{pitched} of {}", alone.len());
        let voice = vowel(48_000, 140.0, 2.0, 0.03);
        let heard = frames(48_000, &mixed(&[&voice, &fan]));
        let share = share_at(&heard, cents(140.0), 25.0);
        assert!(share > 0.8, "{share}");
    }

    /// The frames (as bits) of `pieces` with the window moved for every
    /// sample, as [`Yin::push`] once did: the voice kept at exactly a
    /// window.
    fn frames_moving_every_sample(rate: u32, pieces: &[&[f32]]) -> Vec<Option<u32>> {
        let mut yin = Yin::new(rate);
        let mut heard = Vec::new();
        for &x in pieces.iter().flat_map(|p| p.iter()) {
            yin.sum += x;
            yin.count += 1;
            yin.at += 1.0;
            if yin.at < yin.step {
                continue;
            }
            yin.at -= yin.step;
            let y = yin.band.run(yin.sum / yin.count as f32);
            yin.sum = 0.0;
            yin.count = 0;
            yin.voice.push(y);
            if yin.voice.len() > yin.window {
                yin.voice.drain(..yin.voice.len() - yin.window);
            }
            yin.since += 1;
            if yin.since >= yin.hop && yin.voice.len() == yin.window {
                yin.since = 0;
                heard.push(yin.pitch().map(f32::to_bits));
            }
        }
        heard
    }

    /// A voice gliding from 140 to 320 Hz under hiss, with rests, at
    /// 44.1 kHz in pieces of uneven length (as a device gives them): the
    /// window moved once a window gives every frame, bit for bit, that
    /// moving it every sample gives.
    #[test]
    fn the_window_moves_without_changing_a_frame() {
        let rate = 44_100;
        let glide: Vec<f32> = (0..rate as usize)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                let phase = std::f64::consts::TAU * (140.0 * t + 90.0 * t * t);
                let sung = if (t * 4.0).fract() > 0.8 { 0.0 } else { 0.05 };
                (sung * (phase.sin() + 0.5 * (2.0 * phase).sin())) as f32
            })
            .collect();
        let block = mixed(&[&glide, &hiss(rate, 1.0, 0.01, 11)]);
        let mut pieces = Vec::new();
        let mut at = 0;
        for size in [1, 7, 441, 64, 1000, 3, 256].iter().cycle() {
            if at >= block.len() {
                break;
            }
            let end = (at + size).min(block.len());
            pieces.push(&block[at..end]);
            at = end;
        }
        let mut yin = Yin::new(rate);
        let mut heard = Vec::new();
        for piece in &pieces {
            yin.push(piece, |p| heard.push(p.map(f32::to_bits)));
        }
        let voiced = heard.iter().filter(|p| p.is_some()).count();
        assert!(
            voiced > 50 && voiced + 10 < heard.len(),
            "{voiced} of {}",
            heard.len()
        );
        assert_eq!(heard, frames_moving_every_sample(rate, &pieces));
    }

    /// A bass's low note, its fundamental under the band: heard at its own
    /// pitch, not an octave up; a soprano's high one, its overtones over
    /// the band, too.
    #[test]
    fn the_lowest_and_highest_notes_are_heard_at_their_pitch() {
        for hz in [75.0, 950.0] {
            let heard = frames(44_100, &vowel(44_100, hz, 0.5, 0.05));
            let share = share_at(&heard[1..], cents(hz), 15.0);
            assert!(share == 1.0, "{hz}: {share}");
        }
    }

    /// Below [`RATE`] (e.g. an 8 kHz Bluetooth headset) YIN runs at the
    /// native rate without `at` drifting or shifting pitches by an octave,
    /// and degenerate tiny/zero rates never panic.
    #[test]
    fn low_sample_rates_track_pitch_without_drift() {
        let rate = 8_000;
        for (hz, expected) in [(110.0, 4500.0), (220.0, 5700.0), (523.25, 7200.0)] {
            let mut yin = Yin::new(rate);
            let mut out = Vec::new();
            yin.push(&tone(rate, hz, 0.5, 0.3), |p| out.push(p));
            assert!((44..=47).contains(&out.len()), "{hz}: {}", out.len());
            assert!(yin.at < yin.step, "at drifted: {} vs {}", yin.at, yin.step);
            for (k, p) in out.iter().enumerate() {
                let p = p.expect("a pitch at 8 kHz");
                let off = if k == 0 { 25.0 } else { 15.0 };
                assert!((p - expected).abs() < off, "8 kHz {hz} frame {k}: {p}");
            }
        }
        // Zero and tiny sample rates do not panic.
        for bad_rate in [0, 1, 500] {
            let mut yin = Yin::new(bad_rate);
            yin.push(&[0.25; 64], |_| {});
        }
    }
}
