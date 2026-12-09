//! What the audio tower is given: a clip's log-mel spectrogram (32 kHz
//! mono; frames of 1024 samples, 320 apart, centred with the clip mirrored
//! at either end, under a periodic Hann window; their power through 128
//! triangular filters on the HTK mel scale from 50 Hz to 16 kHz, unscaled;
//! in dB of at least 1e-10), cut into patches of 16 bins × 16 frames.
//!
//! The frames are made up to a whole number of patches with the clip's
//! quietest value. The patches go frequency band by band (8 of them, the
//! lowest first), each band's in time order; a patch's values bin by bin,
//! each bin's 16 frames in time order.

use jodel_dsp::fft::{Complex, RealFft};
use jodel_dsp::window::hann;

/// The rate the tower hears at.
pub const RATE: u32 = 32_000;
/// The frames' length and their spacing, in samples.
const N_FFT: usize = 1024;
pub const HOP: usize = 320;
/// The mel bands.
const MELS: usize = 128;
/// A patch's side, in bins and in frames.
pub const PATCH: usize = 16;
/// A patch's values.
pub const PATCH_VALUES: usize = PATCH * PATCH;
/// The patches a time column has (one per 16 bins).
pub const FREQ_ROWS: usize = MELS / PATCH;
/// The lowest and highest filters' edges, in Hz.
const F_MIN: f64 = 50.0;
const F_MAX: f64 = 16_000.0;

/// A clip's patches: `columns` time columns of [`FREQ_ROWS`] patches,
/// band by band ([`FREQ_ROWS`]` · columns` patches of [`PATCH_VALUES`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Patches {
    pub columns: usize,
    pub values: Vec<f32>,
}

impl Patches {
    /// How many patches there are: the tower's tokens.
    pub fn count(&self) -> usize {
        FREQ_ROWS * self.columns
    }
}

/// The time columns of a clip of `samples`: its frames
/// (`1 + samples / HOP`, at least one window's worth) made up to whole
/// patches.
pub fn columns(samples: usize) -> usize {
    (1 + samples.max(N_FFT) / HOP).div_ceil(PATCH)
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// The filters: for each of the FFT's 513 bins, its weight in each band.
fn filters() -> Vec<[f64; MELS]> {
    let bins = N_FFT / 2 + 1;
    let (lo, hi) = (hz_to_mel(F_MIN), hz_to_mel(F_MAX));
    let edges: Vec<f64> = (0..MELS + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (MELS + 1) as f64))
        .collect();
    let nyquist = f64::from(RATE / 2);
    (0..bins)
        .map(|k| {
            let f = nyquist * k as f64 / (bins - 1) as f64;
            let mut w = [0.0; MELS];
            for (m, slot) in w.iter_mut().enumerate() {
                let down = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
                let up = (f - edges[m]) / (edges[m + 1] - edges[m]);
                *slot = down.min(up).max(0.0);
            }
            w
        })
        .collect()
}

/// The log-mel spectrogram of `clip` (32 kHz mono): each frame's
/// [`MELS`] values.
fn log_mel(clip: &[f32]) -> Vec<[f32; MELS]> {
    let mut x: Vec<f64> = clip.iter().map(|&v| f64::from(v)).collect();
    x.resize(x.len().max(N_FFT), 0.0);
    let n = x.len();
    let half = N_FFT / 2;
    // Mirrored at either end (not repeating the edge sample).
    let at = |i: isize| -> f64 {
        let last = n as isize - 1;
        let mut j = i;
        if j < 0 {
            j = -j;
        }
        if j > last {
            j = 2 * last - j;
        }
        x[j.clamp(0, last) as usize]
    };
    let window = hann(N_FFT);
    let filters = filters();
    let mut fft = RealFft::<f64>::new(N_FFT);
    let mut frame = vec![0.0; N_FFT];
    let mut spectrum = vec![Complex::default(); half + 1];
    (0..1 + n / HOP)
        .map(|f| {
            let start = (f * HOP) as isize - half as isize;
            for (i, v) in frame.iter_mut().enumerate() {
                *v = at(start + i as isize) * window[i];
            }
            fft.spectrum(&frame, &mut spectrum);
            let mut mel = [0.0f64; MELS];
            for (s, w) in spectrum.iter().zip(&filters) {
                let power = s.re * s.re + s.im * s.im;
                for (m, wm) in mel.iter_mut().zip(w) {
                    *m += power * wm;
                }
            }
            mel.map(|m| (10.0 * m.max(1e-10).log10()) as f32)
        })
        .collect()
}

/// `clip` (32 kHz mono) as the tower's patches.
pub fn patches(clip: &[f32]) -> Patches {
    let mut mel = log_mel(clip);
    let columns = mel.len().div_ceil(PATCH);
    let floor = mel.iter().flatten().copied().fold(f32::INFINITY, f32::min);
    mel.resize(columns * PATCH, [floor; MELS]);
    let mut values = Vec::with_capacity(FREQ_ROWS * columns * PATCH_VALUES);
    for band in 0..FREQ_ROWS {
        for column in 0..columns {
            for bin in band * PATCH..(band + 1) * PATCH {
                for frame in &mel[column * PATCH..(column + 1) * PATCH] {
                    values.push(frame[bin]);
                }
            }
        }
    }
    Patches { columns, values }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_seconds_make_63_columns() {
        assert_eq!(columns(10 * RATE as usize), 63);
        assert_eq!(columns(30 * RATE as usize), 188);
        // A clip shorter than a window is made up to one.
        assert_eq!(columns(10), 1);
        let p = patches(&vec![0.0; 10 * RATE as usize]);
        assert_eq!((p.columns, p.count()), (63, 504));
        assert_eq!(p.values.len(), 504 * PATCH_VALUES);
    }

    #[test]
    fn silence_is_the_floor_and_a_tone_lands_in_its_band() {
        let p = patches(&[0.0; 4000]);
        assert!(p.values.iter().all(|&v| v == -100.0));
        // 1 kHz: mel 1000, the centre of band 33 of 128 (the third patch row).
        let tone: Vec<f32> = (0..32_000)
            .map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / 32_000.0).sin() as f32)
            .collect();
        let p = patches(&tone);
        let band_of = |v: usize| (v / (p.columns * PATCH_VALUES), (v % PATCH_VALUES) / PATCH);
        let loudest = (0..p.values.len())
            .max_by(|&a, &b| p.values[a].total_cmp(&p.values[b]))
            .unwrap();
        let (row, bin) = band_of(loudest);
        assert_eq!(row * PATCH + bin, 33, "{row} {bin}");
    }
}
