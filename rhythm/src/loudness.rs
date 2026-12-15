//! A whole track's loudness as ITU-R BS.1770-4 measures it: its
//! integrated loudness, in LUFS; and its loudness over time, the
//! short-term loudness of EBU Tech 3341 (a window of 3 s, every 100 ms),
//! with the range it spans (EBU Tech 3342's loudness range).
//!
//! Each channel is K-weighted (two biquads: a high shelf of about +4 dB
//! above 1.5 kHz, the head's effect, then a high pass at about 38 Hz, the
//! RLB curve), its square summed over blocks of 400 ms that start every
//! 100 ms (three quarters overlapped), the two channels' added (each
//! weighed 1). A block's loudness is `-0.691 + 10 log10` of that mean
//! square. Blocks under -70 LUFS are gated out (the absolute gate), then
//! those more than 10 LU under the loudness of the rest (the relative
//! gate); the mean square of those left is the track's loudness. A
//! stereo sine at 1 kHz peaking at -20 dBFS is -20 LUFS.
//!
//! The filters are those of the standard's table at 48 kHz, made for any
//! rate from their analogue prototype (its corner, gain and Q) by the
//! bilinear transform: at 48 kHz they are the table's to six places. A
//! mono track is measured as it is heard, on both sides.
//!
//! The short-term loudness is the same mean square over a window of 3 s
//! (30 steps), ungated, one a step: the `k`th covers the track from
//! `k` × [`STEP`] to that plus [`SHORT_TERM`] seconds (none for a track
//! under 3 s). Silence reads minus infinity. Its range ([`range`]) is EBU
//! Tech 3342's: the short-term values over [`ABSOLUTE_GATE`] and over
//! [`RANGE_GATE`] under their mean (taken as power), their 10th and 95th
//! percentiles ([`RANGE_LOW`], [`RANGE_HIGH`]) its ends; the quietest
//! tenth (fades, the ends) and the loudest twentieth (single peaks) not
//! counted.

use crate::biquad::Biquad;

/// The gate under which a block is not counted at all, LUFS.
pub const ABSOLUTE_GATE: f64 = -70.0;
/// How far under the loudness of the blocks over [`ABSOLUTE_GATE`] a block
/// is not counted either, LU.
pub const RELATIVE_GATE: f64 = 10.0;
/// The steps a block takes (400 ms in steps of 100 ms).
const STEPS: usize = 4;
/// A step, seconds: blocks and short-term windows start one apart.
pub const STEP: f64 = 0.1;
/// The short-term loudness's window, seconds (EBU Tech 3341).
pub const SHORT_TERM: f64 = 3.0;
/// The steps a short-term window takes.
const SHORT_STEPS: usize = 30;
/// How far under the mean of the short-term values over
/// [`ABSOLUTE_GATE`] one is not counted in the loudness range, LU (EBU
/// Tech 3342).
pub const RANGE_GATE: f64 = 20.0;
/// The percentile of the counted short-term values the loudness range
/// starts at (EBU Tech 3342).
pub const RANGE_LOW: f64 = 0.10;
/// The percentile it ends at (EBU Tech 3342).
pub const RANGE_HIGH: f64 = 0.95;

/// The lowest sample rate [`k_weighting`] supports (well above the 1.68 kHz
/// high-shelf Nyquist limit so the bilinear transform stays stable).
pub const MIN_RATE: u32 = 8_000;

/// The K-weighting at `rate` Hz: the shelf, then the high pass (pass-through
/// below [`MIN_RATE`] or non-finite rates so the biquads stay stable).
fn k_weighting(rate: f64) -> [Biquad<f64>; 2] {
    if !rate.is_finite() || rate < f64::from(MIN_RATE) {
        let bypass = Biquad::new([1.0, 0.0, 0.0], [0.0, 0.0]);
        return [bypass, bypass];
    }
    // The shelf: its corner (Hz), gain (dB) and Q, fitted to the table.
    let (f0, gain, q) = (
        1_681.974_450_955_533,
        3.999_843_853_973_347,
        0.707_175_236_955_419_6,
    );
    let k = (std::f64::consts::PI * f0 / rate).tan();
    let vh = 10f64.powf(gain / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad::new(
        [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
    );
    // The high pass.
    let (f0, q) = (38.135_470_876_024_44, 0.500_327_037_323_877_3);
    let k = (std::f64::consts::PI * f0 / rate).tan();
    let a0 = 1.0 + k / q + k * k;
    let high_pass = Biquad::new(
        [1.0, -2.0, 1.0],
        [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
    );
    [shelf, high_pass]
}

/// Loudness from a mean square (the channels' summed).
fn lufs(mean_square: f64) -> f64 {
    -0.691 + 10.0 * mean_square.log10()
}

/// A loudness meter over a whole track, fed stereo at one rate.
#[derive(Clone, Debug)]
pub struct Meter {
    filters: [[Biquad<f64>; 2]; 2],
    /// Frames a step takes, and those of the step under way so far.
    step: usize,
    filled: usize,
    /// The K-weighted squares of the step under way, the channels' summed.
    sum: f64,
    /// Each step's summed squares, in order.
    steps: Vec<f64>,
}

impl Meter {
    /// A meter for stereo at `rate` Hz.
    pub fn new(rate: u32) -> Meter {
        let rate = rate.max(1);
        let weighting = k_weighting(f64::from(rate));
        Meter {
            filters: [weighting, weighting],
            step: ((f64::from(rate) / 10.0).round() as usize).max(1),
            filled: 0,
            sum: 0.0,
            steps: Vec::new(),
        }
    }

    /// The next frames, the two sides (the shorter's length of each).
    pub fn push(&mut self, left: &[f32], right: &[f32]) {
        for (&l, &r) in left.iter().zip(right) {
            let [fl, fr] = &mut self.filters;
            let l = if l.is_finite() { f64::from(l) } else { 0.0 };
            let r = if r.is_finite() { f64::from(r) } else { 0.0 };
            let l = fl.iter_mut().fold(l, |x, f| f.run(x));
            let r = fr.iter_mut().fold(r, |x, f| f.run(x));
            self.sum += l * l + r * r;
            self.filled += 1;
            if self.filled == self.step {
                self.steps.push(self.sum);
                self.sum = 0.0;
                self.filled = 0;
            }
        }
    }

    /// The integrated loudness of all pushed so far, LUFS (a last part
    /// step not counted); `None` when no block is over the gates (silence,
    /// or less than 400 ms).
    pub fn integrated(&self) -> Option<f64> {
        let frames = (STEPS * self.step) as f64;
        let blocks: Vec<f64> = self
            .steps
            .windows(STEPS)
            .map(|w| w.iter().sum::<f64>() / frames)
            .filter(|&z| z > 0.0 && lufs(z) > ABSOLUTE_GATE)
            .collect();
        let mean = |zs: &mut dyn Iterator<Item = f64>| {
            let (sum, n) = zs.fold((0.0, 0usize), |(s, n), z| (s + z, n + 1));
            (n > 0).then(|| sum / n as f64)
        };
        let relative = lufs(mean(&mut blocks.iter().copied())?) - RELATIVE_GATE;
        let gated = mean(&mut blocks.iter().copied().filter(|&z| lufs(z) > relative))?;
        Some(lufs(gated))
    }

    /// The short-term loudness of all pushed so far, LUFS, one a step
    /// ([`STEP`]): the `k`th over the window from `k` steps in, [`SHORT_TERM`]
    /// long (a last part step not counted; minus infinity for silence; none
    /// under 3 s).
    pub fn short_term(&self) -> Vec<f64> {
        let frames = (SHORT_STEPS * self.step) as f64;
        self.steps
            .windows(SHORT_STEPS)
            .map(|w| lufs(w.iter().sum::<f64>() / frames))
            .collect()
    }
}

/// The loudness range of `short` (short-term values, LUFS: [`Meter::short_term`])
/// as EBU Tech 3342 has it: its low and high ends, LUFS (none: no value
/// over the gates).
pub fn range(short: &[f64]) -> Option<(f64, f64)> {
    let gate = range_gate(short)?;
    let mut kept: Vec<f64> = short
        .iter()
        .copied()
        .filter(|&l| l.is_finite() && l > gate)
        .collect();
    if kept.is_empty() {
        return None;
    }
    kept.sort_by(f64::total_cmp);
    let at = |p: f64| kept[((kept.len() - 1) as f64 * p).round() as usize];
    Some((at(RANGE_LOW), at(RANGE_HIGH)))
}

/// The gate under which a short-term value of `short` is not the
/// programme's (silence, a fade's tail), LUFS: EBU Tech 3342's, as
/// [`range`] gates (none: no value over [`ABSOLUTE_GATE`]).
pub fn range_gate(short: &[f64]) -> Option<f64> {
    let over: Vec<f64> = short
        .iter()
        .copied()
        .filter(|&l| l.is_finite() && l > ABSOLUTE_GATE)
        .collect();
    if over.is_empty() {
        return None;
    }
    // Shift by the loudest value so 10^((l - max) / 10) never overflows;
    // the -0.691 offset cancels out when converting back to LUFS.
    let max = over.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = over
        .iter()
        .map(|&l| 10f64.powf((l - max) / 10.0))
        .sum::<f64>()
        / over.len() as f64;
    let gate = (max + 10.0 * mean.log10() - RANGE_GATE).max(ABSOLUTE_GATE);
    gate.is_finite().then_some(gate)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `seconds` of a stereo sine of `hz` at `dbfs` (its peak), into `meter`.
    fn sine(meter: &mut Meter, rate: u32, hz: f64, dbfs: f64, seconds: f64) {
        let amplitude = 10f64.powf(dbfs / 20.0);
        let n = (seconds * f64::from(rate)) as usize;
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (amplitude * (std::f64::consts::TAU * hz * t).sin()) as f32
            })
            .collect();
        meter.push(&x, &x);
    }

    #[test]
    fn the_filters_are_the_tables_at_48_khz() {
        let [shelf, high_pass] = k_weighting(48_000.0);
        let table_shelf = (
            [
                1.535_124_859_586_97,
                -2.691_696_189_406_38,
                1.198_392_810_852_85,
            ],
            [-1.690_659_293_182_41, 0.732_480_774_215_85],
        );
        let table_high_pass = (
            [1.0, -2.0, 1.0],
            [-1.990_047_454_833_98, 0.990_072_250_366_21],
        );
        for (f, (b, a)) in [(shelf, table_shelf), (high_pass, table_high_pass)] {
            let (fb, fa) = f.coefficients();
            for (x, y) in fb.iter().zip(b).chain(fa.iter().zip(a)) {
                assert!((x - y).abs() < 1e-6, "{x} against the table's {y}");
            }
        }
    }

    /// A stereo sine at 1 kHz peaking at -20 dBFS is -20 LUFS (the
    /// standard's -0.691 is the K-weighting's gain there), at the rates a
    /// track comes in.
    #[test]
    fn a_sine_at_minus_20_dbfs_is_minus_20_lufs() {
        for rate in [44_100, 48_000, 96_000] {
            let mut meter = Meter::new(rate);
            sine(&mut meter, rate, 1_000.0, -20.0, 20.0);
            let l = meter.integrated().unwrap();
            assert!((l + 20.0).abs() < 0.05, "{l} LUFS at {rate} Hz");
        }
    }

    /// The gates: quiet stretches around a loud one count not at all when
    /// more than 10 LU under it (EBU Tech 3341's third case), and silence
    /// is no loudness.
    #[test]
    fn quiet_stretches_are_gated_out() {
        let rate = 48_000;
        let mut meter = Meter::new(rate);
        sine(&mut meter, rate, 1_000.0, -36.0, 10.0);
        sine(&mut meter, rate, 1_000.0, -23.0, 60.0);
        sine(&mut meter, rate, 1_000.0, -36.0, 10.0);
        let l = meter.integrated().unwrap();
        assert!((l + 23.0).abs() < 0.1, "{l} LUFS");
        // Under 10 LU down they count (its fifth: -26, -20, -26 dBFS).
        let mut meter = Meter::new(rate);
        sine(&mut meter, rate, 1_000.0, -26.0, 20.0);
        sine(&mut meter, rate, 1_000.0, -20.0, 20.1);
        sine(&mut meter, rate, 1_000.0, -26.0, 20.0);
        let l = meter.integrated().unwrap();
        assert!((l + 23.0).abs() < 0.1, "{l} LUFS");
        let mut silent = Meter::new(rate);
        silent.push(&[0.0; 48_000], &[0.0; 48_000]);
        assert_eq!(silent.integrated(), None);
        assert_eq!(Meter::new(rate).integrated(), None);
    }

    /// The short-term loudness of a steady stereo sine at 1 kHz is its
    /// level, at every window (EBU Tech 3341's first two cases: -23 and
    /// -33 dBFS read -23 and -33 LUFS, within 0.1), one a step from the
    /// first full window; silence reads minus infinity, and a track under
    /// a window none.
    #[test]
    fn short_term_loudness_reads_a_steady_sine_at_its_level() {
        for rate in [44_100, 48_000] {
            for level in [-23.0, -33.0] {
                let mut meter = Meter::new(rate);
                sine(&mut meter, rate, 1_000.0, level, 20.0);
                let short = meter.short_term();
                // 200 steps, a window of 30 each: 171 windows.
                assert_eq!(short.len(), 171, "at {rate} Hz");
                // The filters settle in the first few ms.
                for (k, l) in short.iter().enumerate() {
                    assert!((l - level).abs() < 0.1, "{l} LUFS at {k}, {rate} Hz");
                }
            }
        }
        let mut silent = Meter::new(48_000);
        silent.push(&[0.0; 4 * 48_000], &[0.0; 4 * 48_000]);
        let short = silent.short_term();
        assert_eq!(short.len(), 11);
        assert!(short.iter().all(|&l| l == f64::NEG_INFINITY));
        let mut brief = Meter::new(48_000);
        brief.push(&[0.1; 48_000], &[0.1; 48_000]);
        assert!(brief.short_term().is_empty());
    }

    /// A window follows the track: one over a step up reads between the two
    /// levels, the first wholly after it the louder level.
    #[test]
    fn short_term_loudness_follows_a_step() {
        let rate = 48_000;
        let mut meter = Meter::new(rate);
        sine(&mut meter, rate, 1_000.0, -36.0, 10.0);
        sine(&mut meter, rate, 1_000.0, -23.0, 10.0);
        let short = meter.short_term();
        // The window from 7 s on is all quiet, from 10 s on all loud.
        assert!((short[70] + 36.0).abs() < 0.1, "{}", short[70]);
        assert!((short[100] + 23.0).abs() < 0.1, "{}", short[100]);
        let between = short[85];
        assert!(-36.0 < between && between < -23.0, "{between}");
        assert!(short[70..=100].windows(2).all(|w| w[0] <= w[1] + 0.01));
    }

    /// EBU Tech 3342's loudness range cases, stereo sines at 1 kHz, each
    /// part 20 s: -20 then -30 dBFS spans 10 LU, -20 then -15 spans 5,
    /// -40 then -20 spans 20 (all within 1), and -50, -35, -20, -35, -50
    /// spans 15 (the -50 parts gated out, more than 20 LU under the mean).
    /// Nothing over the gates has no range.
    #[test]
    fn the_loudness_range_is_tech_3342_s() {
        let rate = 48_000;
        for (parts, lra) in [
            (&[-20.0, -30.0][..], 10.0),
            (&[-20.0, -15.0][..], 5.0),
            (&[-40.0, -20.0][..], 20.0),
            (&[-50.0, -35.0, -20.0, -35.0, -50.0][..], 15.0),
        ] {
            let mut meter = Meter::new(rate);
            for &level in parts {
                sine(&mut meter, rate, 1_000.0, level, 20.0);
            }
            let (low, high) = range(&meter.short_term()).unwrap();
            assert!(
                ((high - low) - lra).abs() < 1.0,
                "{parts:?}: {low} to {high}"
            );
        }
        assert_eq!(range(&[f64::NEG_INFINITY; 40]), None);
        assert_eq!(range(&[-80.0; 40]), None);
        assert_eq!(range_gate(&[-80.0; 40]), None);
        // The gate: 20 LU under the mean of those over -70 LUFS.
        let gate = range_gate(&[-20.0, -20.0, f64::NEG_INFINITY]).unwrap();
        assert!((gate + 40.0).abs() < 1e-9, "{gate}");
    }

    #[test]
    fn range_and_k_weighting_handle_non_finite_and_low_rates() {
        // Silence, NaN, and Inf inputs do not panic or underflow.
        assert_eq!(range(&[]), None);
        assert_eq!(range(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]), None);
        assert_eq!(
            range(&[f64::INFINITY, -20.0, -30.0, f64::NAN]),
            Some((-30.0, -20.0))
        );
        // Extreme finite LUFS values do not overflow 10^(l/10).
        let (lo, hi) = range(&[10_000.0, -20.0]).unwrap();
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi);

        // Tiny or zero sample rates stay finite and stable.
        for rate in [0, 1, 1_000, 3_364] {
            let mut meter = Meter::new(rate);
            let samples = vec![0.5f32; 4_000];
            meter.push(&samples, &samples);
            if let Some(l) = meter.integrated() {
                assert!(l.is_finite(), "rate {rate}: {l}");
            }
        }
    }
}
