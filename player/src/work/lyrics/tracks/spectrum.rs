//! The voice's spectrogram, as the vocal tracks keep it: a column every
//! 10 ms of 64 bands, a byte each, from the voice at 16 kHz. The Hann
//! window is centred on its interval, so the spectrogram is not late
//! against the waveform.
use jodel_dsp::{fft::RealFft, window::hann};
const BANDS: usize = 64;
const RATE: usize = jodel_lyrics::VOCALS_RATE as usize;
const HOP: usize = RATE / 100;
const N: usize = 512;

/// The spectrogram: its columns.
#[derive(Clone, Default, PartialEq)]
pub struct Spectrum(pub Vec<[u8; BANDS]>);
impl std::fmt::Debug for Spectrum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Spectrum").field(&self.0.len()).finish()
    }
}
impl Spectrum {
    /// The spectrogram of `samples`, the voice at 16 kHz.
    pub fn new(samples: &[f32]) -> Self {
        let mut fft = RealFft::<f32>::new(N);
        let win = hann(N);
        let mut buf = [0.; N];
        let mut mag = [0.; N / 2 + 1];
        // Equal spacing on a log(1 + frequency/500 Hz) axis, DC to 8 kHz.
        let edges: [usize; BANDS + 1] = std::array::from_fn(|i| {
            ((17f64.powf(i as f64 / BANDS as f64) - 1.) * 500. * N as f64 / RATE as f64).round()
                as usize
        });
        let mut frames = Vec::with_capacity(samples.len().div_ceil(HOP));
        for start in (0..samples.len()).step_by(HOP) {
            for (i, x) in buf.iter_mut().enumerate() {
                let at = (start + HOP / 2 + i).checked_sub(N / 2);
                *x = at.and_then(|k| samples.get(k)).copied().unwrap_or_default() * win[i] as f32;
            }
            fft.magnitudes(&buf, &mut mag);
            frames.push(std::array::from_fn(|k| {
                let a = edges[k];
                let b = edges[k + 1].max(a + 1);
                let peak = mag[a..b].iter().copied().fold(0., f32::max);
                let db = 20. * (peak * (4. / N as f32)).max(1e-6).log10();
                ((db + 80.) * 255. / 64.).clamp(0., 255.) as u8
            }));
        }
        Self(frames)
    }

    /// Keep a brief attack visible when several frames fall in one pixel.
    pub fn column(&self, from: f64, to: f64) -> [u8; BANDS] {
        let mut out = [0; BANDS];
        if to <= 0. {
            return out;
        }
        let a = ((from * 100.).floor() as usize).min(self.0.len());
        let b = ((to * 100.).ceil() as usize).clamp(a, self.0.len());
        for frame in &self.0[a..b] {
            for (value, &level) in out.iter_mut().zip(frame) {
                *value = (*value).max(level);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_and_time_follow_the_voice() {
        let mut voice = vec![0.; RATE];
        for (i, s) in voice.iter_mut().enumerate() {
            let hz = match i * 4 / RATE {
                1 => 250.,
                2 => 4000.,
                _ => continue,
            };
            *s = 0.1 * (std::f32::consts::TAU * i as f32 * hz / RATE as f32).sin();
        }
        let spectrum = Spectrum::new(&voice);
        let peak = |t| {
            spectrum
                .column(t, t + 0.02)
                .into_iter()
                .enumerate()
                .max_by_key(|x| x.1)
                .unwrap()
                .0
        };
        assert!((7..=11).contains(&peak(0.35)));
        assert!((48..=51).contains(&peak(0.65)));
        for t in [-0.1, 0., 0.9, 1.1] {
            assert_eq!(spectrum.column(t, t + 0.05), [0; BANDS]);
        }
    }
}
