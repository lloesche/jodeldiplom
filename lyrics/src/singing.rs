//! The voice's singing, frame by frame on a 10 ms grid of its own
//! ([`FPS`], whatever the speech model's frames): how loud it is, how
//! surely it sings, where a sound starts, and its pitch ([`Track`]). The
//! path's costs, the pauses, the phrases and the words' durations all read
//! this one analysis.

use crate::notes::{Pitch, Voice, SURE};
use crate::{ctc::FrameClock, VOCALS_RATE};
use jodel_dsp::{fft::RealFft, window::hann};

/// The singing's frames a second: a 10 ms grid.
pub const FPS: f64 = 100.;

/// How sure a frame is sung ([`Frame::active`]) for it to count as singing.
pub const ACTIVE: f32 = 0.1;

/// The samples of the voice a frame steps on by.
const HOP: usize = VOCALS_RATE as usize / FPS as usize;

/// The spectrum's size, in samples: a frame's 20 ms window (two
/// [`HOP`]s), zero-padded.
const FFT: usize = 512;

/// How far either side, in frames (a second), a frame's level is held
/// against the loudest near it.
const LOUDEST_AROUND: usize = 100;

/// The loudest level near a frame taken as at least this, in dB: the
/// noise of a quiet stretch is not singing.
const LOUDEST_LEAST: f32 = -35.;

/// How far under the loudest near it, in dB, a frame starts to sound.
const RANGE: f32 = 36.;

/// The level, in dB, under which a frame never sounds, however quiet the
/// singing near it.
const QUIETEST: f32 = -65.;

/// The dB over which a frame goes from silent to fully sounding.
const RISE: f32 = 16.;

/// The level, in dB, above which a frame with a sure pitch is as sung as
/// the tracker is sure of it.
const PITCHED_LEAST: f32 = -75.;

/// The pitch's hundredths in a note ([`Pitch::cents`]).
pub(crate) const CENTS: f32 = 100.;

/// How far either side, in seconds, a stretch must be silent too for it
/// to be silent ([`Track::silent`]): a quiet consonant's margin.
const SILENT_MARGIN: f64 = 0.10;

/// One 10 ms frame of the singer's voice (its stem).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    /// Its mean square sample: its power.
    pub power: f32,
    /// How surely it is sung, 0 to 1: its level against the loudest near
    /// it, or how sure the pitch tracker is, where that is surer.
    pub active: f32,
    /// How much its spectrum rose from the frame before (its rises summed,
    /// divided by its magnitude), where it is sung: a sound starting.
    pub attack: f32,
    /// Its pitch in MIDI notes with their fraction, where the tracker is
    /// sure of one ([`SURE`]).
    pub pitch: Option<f32>,
}

/// The voice's frames ([`Frame`]), in order; empty when not known.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track(pub Vec<Frame>);

impl Track {
    /// The frames of `samples` (the voice, mono at [`VOCALS_RATE`]) with
    /// its `pitch`: each frame's power, its spectrum over two frames for
    /// its attack, and how surely it is sung.
    pub fn analyse(samples: &[f32], pitch: &Pitch) -> Self {
        let mut fft = RealFft::<f32>::new(FFT);
        let win = hann(2 * HOP);
        let mut buf = [0.; FFT];
        let mut prev = [0.; FFT / 2 + 1];
        let mut mag = [0.; FFT / 2 + 1];
        let powers: Vec<f32> = samples
            .chunks(HOP)
            .map(|s| s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32)
            .collect();
        let levels: Vec<_> = powers.iter().map(|p| 10. * p.max(1e-12).log10()).collect();
        Self(
            levels
                .iter()
                .enumerate()
                .map(|(i, &db)| {
                    for (j, &w) in win.iter().enumerate() {
                        buf[j] = samples.get(i * HOP + j).copied().unwrap_or_default() * w as f32;
                    }
                    fft.magnitudes(&buf, &mut mag);
                    let flux = mag
                        .iter()
                        .zip(prev)
                        .map(|(x, y)| (x - y).max(0.))
                        .sum::<f32>();
                    let attack = flux / (mag.iter().sum::<f32>() + 1e-4);
                    prev = mag;
                    let around = i.saturating_sub(LOUDEST_AROUND)
                        ..(i + LOUDEST_AROUND + 1).min(levels.len());
                    let peak = levels[around].iter().copied().fold(LOUDEST_LEAST, f32::max);
                    let energy = ((db - (peak - RANGE).max(QUIETEST)) / RISE).clamp(0., 1.);
                    let sure = pitch.sure.get(i).copied().unwrap_or_default();
                    let pitch = pitch
                        .cents
                        .get(i)
                        .filter(|&&c| c > 0 && sure >= SURE)
                        .map(|&c| f32::from(c) / CENTS);
                    let active = if pitch.is_some() && db > PITCHED_LEAST {
                        energy.max(f32::from(sure) / f32::from(u8::MAX))
                    } else {
                        energy
                    };
                    Frame {
                        power: powers[i],
                        active,
                        attack: attack * active,
                        pitch,
                    }
                })
                .collect(),
        )
    }

    /// The frame at `t` seconds (the one after the last past the end).
    pub(crate) fn index(&self, t: f64) -> usize {
        ((t * FPS).round() as usize).min(self.0.len())
    }

    /// The voice on `clock`'s frames ([`Voice`]): each frame's level from
    /// the power of the frames it covers; its pitch the median of the sure
    /// pitches of those and one either side, where at least two are.
    pub fn voice(&self, clock: FrameClock) -> Voice {
        let mut voice = Voice::default();
        for f in 0..clock.frames {
            let a = self.index(clock.time(f));
            let b = self.index(clock.time(f + 1));
            let power = self.0[a..b].iter().map(|x| x.power).sum::<f32>() / (b - a).max(1) as f32;
            voice.level.push(10. * power.max(1e-12).log10());
            let mut pitches: Vec<_> = self.0[a.saturating_sub(1)..(b + 1).min(self.0.len())]
                .iter()
                .filter_map(|x| x.pitch)
                .collect();
            pitches.sort_by(f32::total_cmp);
            voice
                .pitch
                .push((pitches.len() >= 2).then(|| pitches[pitches.len() / 2]));
        }
        voice
    }

    /// Where the voice is heard ([`crate::spread::vocal_stretches`]), from
    /// the power of each two frames (the speech model's 20 ms).
    pub(crate) fn stretches(&self) -> Vec<(f64, f64)> {
        let levels = self
            .0
            .chunks(2)
            .map(|p| {
                let power = p.iter().map(|x| f64::from(x.power)).sum::<f64>() / p.len() as f64;
                10. * power.max(1e-12).log10()
            })
            .collect();
        crate::spread::from_levels(levels)
    }

    /// Whether nothing is sung from `a` to `b` seconds, nor for a
    /// consonant's margin either side ([`SILENT_MARGIN`]): no frame there
    /// [`ACTIVE`].
    pub fn silent(&self, a: f64, b: f64) -> bool {
        let from = self.index(a - SILENT_MARGIN);
        let to = self.index(b + SILENT_MARGIN);
        from < to && self.0[from..to].iter().all(|f| f.active < ACTIVE)
    }
}
