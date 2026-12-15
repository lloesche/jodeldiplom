//! The speech model's framing, levels and piece-wise CTC emissions for
//! `facebook/wav2vec2-base-960h` (Apache 2.0), run on the GPU by
//! `jodel_gpu::GpuSpeech`.
//!
//! The input is normalised to zero mean and unit variance first, as the
//! model's feature extractor does. Long voices go through in pieces of
//! [`PIECE_SECONDS`], each with [`CONTEXT_SECONDS`] of context either side
//! whose frames are dropped. Both normalisations over time, the input's
//! and the GroupNorm's, are measured once over the whole voice
//! ([`Levels`]), so a piece is heard as it would be in the whole song.

use crate::ctc::Emissions;
use crate::{Maker, VOCALS_RATE};

/// Seconds between the model's frames (one every 320 samples).
pub const FRAME_SECONDS: f64 = 0.02;
/// The samples one frame sees.
pub const RECEPTIVE: usize = 400;
/// Samples between frames.
pub const HOP: usize = 320;
/// The voice is run in pieces of this many seconds.
pub const PIECE_SECONDS: f64 = 30.0;
/// The context either side of a piece, whose frames are dropped.
pub const CONTEXT_SECONDS: f64 = 2.0;

/// The convolutions' kernels and strides.
pub const CONV: [(usize, usize); 7] = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)];
const CHANNELS: usize = 512;
const TOKENS: usize = 32;
const EPS: f32 = 1e-5;

/// The frames `samples` give through the feature-extractor convolutions.
pub fn frames_of(samples: usize) -> usize {
    if samples < RECEPTIVE {
        0
    } else {
        (samples - RECEPTIVE) / HOP + 1
    }
}

/// The first convolution's kernel and stride.
const K0: usize = CONV[0].0;
const S0: usize = CONV[0].1;

/// The sums of the first convolution's windows (`K0` samples, `S0`
/// apart), their samples' and their samples' products: what each channel's
/// mean and variance over those windows follow from, the convolution being
/// linear and without a bias.
#[derive(Clone, Debug, Default)]
struct Moments {
    count: f64,
    first: [f64; K0],
    second: [[f64; K0]; K0],
}

impl Moments {
    /// The windows of `x` that start in `from..to` (sample numbers, a
    /// window every `S0`).
    fn of(x: &[f32], from: usize, to: usize) -> Moments {
        let mut m = Moments::default();
        let mut start = from.div_ceil(S0) * S0;
        while start < to && start + K0 <= x.len() {
            let w: [f64; K0] = std::array::from_fn(|j| f64::from(x[start + j]));
            for i in 0..K0 {
                m.first[i] += w[i];
                for j in i..K0 {
                    m.second[i][j] += w[i] * w[j];
                }
            }
            m.count += 1.0;
            start += S0;
        }
        m
    }

    fn add(&mut self, other: &Moments) {
        self.count += other.count;
        for i in 0..K0 {
            self.first[i] += other.first[i];
            for j in i..K0 {
                self.second[i][j] += other.second[i][j];
            }
        }
    }

    /// The mean and variance over the windows of the channel of `weights`.
    fn channel(&self, weights: &[f32]) -> (f64, f64) {
        let w: [f64; K0] = std::array::from_fn(|j| f64::from(weights[j]));
        let count = self.count.max(1.0);
        let mean = (0..K0).map(|j| w[j] * self.first[j]).sum::<f64>() / count;
        let mut squares = 0.0;
        for i in 0..K0 {
            squares += w[i] * w[i] * self.second[i][i];
            for j in i + 1..K0 {
                squares += 2.0 * w[i] * w[j] * self.second[i][j];
            }
        }
        (mean, (squares / count - mean * mean).max(0.0))
    }

    /// The windows' mean power (their samples').
    fn power(&self) -> f64 {
        (0..K0).map(|i| self.second[i][i]).sum::<f64>() / (self.count.max(1.0) * K0 as f64)
    }
}

/// How far the model may lift a quiet piece: never more than this many dB
/// above where the song's singing is.
pub const LIFT_DB: f64 = 15.0;
/// The seconds of the song where singing is: those within this many dB
/// of its loud seconds (the 95th percentile).
pub const SUNG_DB: f64 = 20.0;

/// How loud a voice is, as the model measures it. The model brings what
/// it hears to one level twice: the voice to zero mean and unit variance
/// (its feature extractor), and each channel of its first convolution to
/// zero mean and unit variance over time (the GroupNorm, which undoes any
/// gain before it). Over each piece on its own, as the model was trained
/// (on utterances of some seconds), a quiet verse is heard as well as a
/// loud chorus, but a piece with no singing (an intro's leftovers of the
/// separation, 40 dB under the voice) is lifted to the level of speech
/// too, and the model hears letters in that noise. So each piece is
/// brought to its own level as before, but never lifted more than
/// [`LIFT_DB`] above where the whole song's singing is: a channel's
/// variance is taken as at least the song's singing's, that far down.
#[derive(Clone, Debug, PartialEq)]
pub struct Levels {
    /// The voice's mean.
    pub mean: f64,
    /// What scales the voice to unit variance.
    pub scale: f64,
    /// The first convolution, `[512][10]`.
    conv0: Vec<f32>,
    /// Each channel's least variance.
    floor: Vec<f64>,
}

impl Levels {
    /// The levels of `voice` (at 16 kHz) through the first convolution
    /// `conv0` (`[512][10]`).
    pub fn of(conv0: &[f32], voice: &[f32]) -> Levels {
        let n = voice.len().max(1) as f64;
        let mean = voice.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = voice
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let scale = 1.0 / (var + 1e-7).sqrt();
        let mut levels = Levels {
            mean,
            scale,
            conv0: conv0.to_vec(),
            floor: Vec::new(),
        };
        // The song's seconds, and those with singing in them.
        let x = levels.normalise(voice);
        let second = VOCALS_RATE as usize;
        let seconds: Vec<Moments> = (0..x.len().div_ceil(second))
            .map(|s| Moments::of(&x, s * second, (s + 1) * second))
            .filter(|m| m.count > 0.0)
            .collect();
        let mut powers: Vec<f64> = seconds.iter().map(Moments::power).collect();
        powers.sort_by(f64::total_cmp);
        let loud = powers.get(powers.len() * 95 / 100).copied().unwrap_or(0.0);
        let sung_at = loud * 10f64.powf(-SUNG_DB / 10.0);
        let mut sung = Moments::default();
        for m in seconds.iter().filter(|m| m.power() >= sung_at) {
            sung.add(m);
        }
        let lift = 10f64.powf(-LIFT_DB / 10.0);
        levels.floor = conv0
            .as_chunks::<K0>()
            .0
            .iter()
            .map(|w| sung.channel(w).1 * lift)
            .collect();
        levels
    }

    /// `piece` of the voice at zero mean and unit variance by the whole
    /// voice's.
    pub fn normalise(&self, piece: &[f32]) -> Vec<f32> {
        piece
            .iter()
            .map(|&v| ((f64::from(v) - self.mean) * self.scale) as f32)
            .collect()
    }

    /// Each channel of the first convolution over a piece `x` (as
    /// [`Levels::normalise`] gives it): its mean and what scales it to
    /// unit variance, side by side (`2 × 512`), its variance at least the
    /// channel's least.
    pub fn channels(&self, x: &[f32]) -> Vec<f32> {
        let m = Moments::of(x, 0, x.len());
        let mut out = Vec::with_capacity(2 * CHANNELS);
        for (w, &floor) in self.conv0.as_chunks::<K0>().0.iter().zip(&self.floor) {
            let (mean, var) = m.channel(w);
            out.push(mean as f32);
            out.push((1.0 / (var.max(floor) + f64::from(EPS)).sqrt()) as f32);
        }
        out
    }
}

/// Log-softmax of each row of `logits` (`tokens` a row), in place.
pub fn log_softmax(logits: &mut [f32], tokens: usize) {
    for row in logits.chunks_exact_mut(tokens) {
        let best = row.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = row.iter().map(|&v| (v - best).exp()).sum();
        let log = best + sum.ln();
        for v in row.iter_mut() {
            *v -= log;
        }
    }
}

/// The emissions of a whole voice: pieces of [`PIECE_SECONDS`] with
/// [`CONTEXT_SECONDS`] either side, each piece's own frames kept, by
/// `logits`. `None` when `logits` gives none for a piece, or fewer frames
/// than the piece has ([`frames_of`]).
pub fn emissions_in_pieces(
    voice: &[f32],
    mut logits: impl FnMut(&[f32]) -> Option<Vec<f32>>,
) -> Option<Emissions> {
    let rate = VOCALS_RATE as usize;
    let total = frames_of(voice.len());
    let per_frame = HOP;
    let piece = (PIECE_SECONDS * rate as f64) as usize / per_frame;
    let context = (CONTEXT_SECONDS * rate as f64) as usize / per_frame;
    let mut out = Vec::with_capacity(total * TOKENS);
    let mut first = 0;
    while first < total {
        let last = (first + piece).min(total);
        // The piece's frames, with context either side.
        let from = first.saturating_sub(context);
        let to = (last + context).min(total);
        let start = from * per_frame;
        let end = ((to - 1) * per_frame + RECEPTIVE).min(voice.len());
        let mut l = logits(&voice[start..end])?;
        // A model gives a piece the frames of its convolutions
        // ([`frames_of`]): every one of `from..to`.
        let (skip, keep) = (first - from, last - first);
        let got = l.len() / TOKENS;
        debug_assert!(got >= skip + keep, "{got} frames, {} asked", skip + keep);
        if got < skip + keep {
            return None;
        }
        log_softmax(&mut l, TOKENS);
        out.extend_from_slice(&l[skip * TOKENS..(skip + keep) * TOKENS]);
        first = last;
    }
    Some(Emissions {
        logp: out,
        tokens: TOKENS,
        frame_seconds: FRAME_SECONDS,
    })
}

/// The speech model's name and version, the same on the CPU and the GPU
/// (`jodel_gpu::GpuSpeech`): a change to what it hears raises the version,
/// and timings made before are made again. 2: a quiet piece lifted at most
/// [`LIFT_DB`].
pub fn maker() -> Maker {
    Maker::new("wav2vec2-base-960h", 2)
}

/// A speech model giving CTC emissions for the voice, in
/// [`crate::tokens::WAV2VEC2_960H`] (run on the GPU by `jodel_gpu::GpuSpeech`).
pub trait Acoustic {
    /// Its name and version.
    fn maker(&self) -> Maker;

    /// Its emissions for the voice at [`VOCALS_RATE`]; `None` when it
    /// cannot run.
    fn emissions(&self, vocals_16k: &[f32]) -> Option<Emissions>;
}

/// A model shared between threads is a model.
impl<A: Acoustic + ?Sized> Acoustic for std::sync::Arc<A> {
    fn maker(&self) -> Maker {
        (**self).maker()
    }

    fn emissions(&self, vocals_16k: &[f32]) -> Option<Emissions> {
        (**self).emissions(vocals_16k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frames_are_those_of_the_convolutions() {
        assert_eq!(frames_of(399), 0);
        assert_eq!(frames_of(400), 1);
        assert_eq!(frames_of(16_000), 49);
        assert_eq!(frames_of(48_000), 149);
        assert_eq!(frames_of(192_000), 599);
        // The convolutions one after the other give as many, so a piece gets
        // every frame `emissions_in_pieces` asks of it.
        for samples in 0..20_000 {
            let frames = CONV.iter().fold(
                samples,
                |n, &(k, s)| if n < k { 0 } else { (n - k) / s + 1 },
            );
            assert_eq!(frames, frames_of(samples), "{samples}");
        }
    }

    #[test]
    fn a_quiet_piece_is_lifted_no_further_than_the_singing_allows() {
        // Noise: 60 s loud, 20 s 10 dB under, 20 s 60 dB under (an
        // intro's leftovers of the separation). Two channels: the sample
        // and a difference of neighbours.
        let mut state = 7u64;
        let mut noise = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let rate = VOCALS_RATE as usize;
        let voice: Vec<f32> = (0..100 * rate)
            .map(|i| {
                let gain = match i / rate {
                    0..60 => 0.3,
                    60..80 => 0.3 * 10f32.powf(-0.5),
                    _ => 0.3e-3,
                };
                gain * noise()
            })
            .collect();
        let mut conv0 = vec![0.0f32; 2 * K0];
        conv0[0] = 1.0;
        conv0[K0] = 1.0;
        conv0[K0 + 1] = -1.0;
        let levels = Levels::of(&conv0, &voice);
        let x = levels.normalise(&voice);
        // A channel's variance over a stretch's windows, summed directly.
        let var = |c: usize, from: usize, to: usize| {
            let w = &conv0[c * K0..(c + 1) * K0];
            let out: Vec<f64> = (from..to)
                .step_by(S0)
                .filter(|s| s + K0 <= x.len())
                .map(|s| (0..K0).map(|j| f64::from(w[j] * x[s + j])).sum())
                .collect();
            let mean = out.iter().sum::<f64>() / out.len() as f64;
            out.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / out.len() as f64
        };
        let scale = |from: usize, to: usize| levels.channels(&x[from..to]);
        let near = |got: f32, want: f64| ((f64::from(got) - want) / want).abs() < 1e-3;
        // The loud piece and the one 10 dB under: each at its own level.
        for (from, to) in [(0, 30 * rate), (60 * rate, 80 * rate)] {
            let k = scale(from, to);
            for c in 0..2 {
                let want = 1.0 / (var(c, from, to) + f64::from(EPS)).sqrt();
                assert!(
                    near(k[2 * c + 1], want),
                    "{from} {c}: {} {want}",
                    k[2 * c + 1]
                );
            }
        }
        // The noise: lifted only to LIFT_DB under the singing (the first
        // 80 s, all within SUNG_DB of the loudest).
        let k = scale(80 * rate, 100 * rate);
        for c in 0..2 {
            let sung = (var(c, 0, 60 * rate) * 60.0 + var(c, 60 * rate, 80 * rate) * 20.0) / 80.0;
            let floor = sung * 10f64.powf(-LIFT_DB / 10.0);
            let want = 1.0 / (floor + f64::from(EPS)).sqrt();
            assert!(near(k[2 * c + 1], want), "{c}: {} {want}", k[2 * c + 1]);
        }
    }

    #[test]
    fn pieces_keep_their_own_frames() {
        // A fake model that marks each frame by its place in the whole
        // voice (the sample number its window starts at): the token of
        // that frame number, modulo the tokens.
        let voice: Vec<f32> = (0..16_000 * 70).map(|i| i as f32).collect();
        let e = emissions_in_pieces(&voice, |piece| {
            let frames = frames_of(piece.len());
            let mut l = vec![-100.0f32; frames * TOKENS];
            for f in 0..frames {
                let frame = (piece[f * HOP] as usize) / HOP;
                l[f * TOKENS + frame % TOKENS] = 0.0;
            }
            Some(l)
        })
        .unwrap();
        assert_eq!(e.frames(), frames_of(voice.len()));
        for f in 0..e.frames() {
            assert!(e.at(f, (f % TOKENS) as u32) > -1e-3, "frame {f}");
        }
    }
}
