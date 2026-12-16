//! The aligner as it was at version 27: the voice read straight from its
//! samples on the speech model's frames, the steps after the path one
//! after another (each on the one before's timing), and its own last pass
//! putting the words in order ([`finish`]).
//!
//! Its reading of the voice and its last pass are its own, not choices of
//! a [`Policy`]: written into the shared steps, each would be a second way
//! of doing a whole step, chosen by a flag only this version sets.

use super::{frozen, steps, Aligner, Recording};
use crate::ctc::{CtcSettings, FrameClock};
use crate::notes::{Pitch, Voice, PITCH_FPS, SURE};
use crate::policy::{Pace, Policy, Refrains, Supplied};
use crate::singing::{Track, CENTS, FPS};
use crate::{boundaries, phrases, spread, Fit, Lyrics, Maker, Word, VOCALS_RATE};

/// Its version.
const VERSION: u32 = 27;

/// The shortest a word is kept by its last pass, in seconds: a frame of
/// the singing's grid, less rounding.
const FINISH_SHORTEST: f64 = 0.0099;

/// How far apart, in seconds, the starts of two words whose letters the
/// path heard apart may be for a shared attack to be split between them.
const ATTACK_APART: f64 = 0.2;

/// The aligner frozen at version 27: the text read through a file
/// ([`frozen::input`]), the voice read from its samples
/// ([`sampled_voice`]), on the path; then, one after another, the words in
/// another script where a recogniser heard them, the words' starts where
/// their letters most likely start, the phrases sung, and its last pass
/// ([`finish`]); the result given through a file ([`frozen::output`]).
pub struct V27;

impl V27 {
    /// Its settings, every number and choice as it had them: none of the
    /// choices that came after it, and every refrain another rendition
    /// gives the timing for retimed.
    pub const SETTINGS: CtcSettings = CtcSettings {
        skip_penalty: 4.0,
        confident: 0.4,
        inside_word: 5.0,
        window_penalty: 30.0,
        opening_pull: 1.0,
        unheard: 5.0,
        glimpse_penalty: 20.0,
        island_words: 4,
        island_heard: 0.5,
        scaffold: 10.0,
        policy: Policy {
            supplied: Supplied::AllInOrder,
            cadence: false,
            sections: false,
            pace: Pace::AllWords,
            keep_runs: false,
            refrains: Refrains::All,
            precise_scaffold: false,
        },
    };
}

impl Aligner for V27 {
    fn maker(&self) -> Maker {
        steps::maker(VERSION)
    }

    fn name(&self) -> &str {
        "Step by step, every word on elapsed time"
    }

    fn decode(
        &self,
        recording: &Recording,
        text: &Lyrics,
        _: Option<Fit>,
    ) -> Result<Lyrics, String> {
        steps::check(recording)?;
        let settings = &Self::SETTINGS;
        let text = frozen::input(recording, text);
        let sung = steps::Sung {
            singing: Track::analyse(recording.voice, recording.pitch),
            stretches: spread::vocal_stretches(recording.voice),
        };
        let mut out = steps::path(settings, VERSION, recording, &text, &sung, |clock| {
            sampled_voice(recording.voice, recording.pitch, clock)
        });
        if steps::multilingual(recording, &sung, &mut out) {
            steps::by_words(&mut out, VERSION);
        }
        if let Some(e) = recording.emissions {
            boundaries::refine(&mut out, &sung.singing, e, &steps::VOCAB);
        }
        let refrains = settings.policy.refrains;
        phrases::fit(&mut out, &sung.singing, &sung.stretches, refrains);
        finish(&sung.singing, &mut out);
        frozen::output(&out, VERSION)
    }
}

/// The voice `vocals_16k` (mono at [`VOCALS_RATE`]) and its `pitch` on
/// `clock`'s frames: each frame's level from its own samples, its pitch
/// the median of the sure ones ([`SURE`]) on it and one either side,
/// where at least two are.
fn sampled_voice(vocals_16k: &[f32], pitch: &Pitch, clock: FrameClock) -> Voice {
    let rate = f64::from(VOCALS_RATE);
    let sample = |t: f64| ((t * rate).round().max(0.0) as usize).min(vocals_16k.len());
    let level = (0..clock.frames)
        .map(|f| {
            let chunk = &vocals_16k[sample(clock.time(f))..sample(clock.time(f + 1))];
            let power = chunk.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>()
                / chunk.len().max(1) as f64;
            (10.0 * power.max(1e-12).log10()) as f32
        })
        .collect();
    let count = pitch.cents.len();
    let at = |t: f64| ((t * PITCH_FPS).round().max(0.0) as usize).min(count);
    let sure = |i: usize| pitch.cents[i] > 0 && pitch.sure.get(i).is_some_and(|&s| s >= SURE);
    let pitch = (0..clock.frames)
        .map(|f| {
            let (a, b) = (
                at(clock.time(f)).saturating_sub(1),
                at(clock.time(f + 1)) + 1,
            );
            let mut near: Vec<u16> = (a..b.min(count))
                .filter(|&i| sure(i))
                .map(|i| pitch.cents[i])
                .collect();
            if near.len() < 2 {
                return None;
            }
            near.sort_unstable();
            Some(f32::from(near[near.len() / 2]) / CENTS)
        })
        .collect();
    Voice { level, pitch }
}

/// Its last pass over the lead words of `lyrics`, one after another, on
/// the singing `track`: two words whose shared attack the path collapsed
/// onto the first (too short, or silent) given the letters it heard of
/// each apart ([`Word::raw`], [`ATTACK_APART`]); each word ended by the
/// next one set by hand's start, and by the singing's end; each started
/// after the one before, and one left with no time ([`FINISH_SHORTEST`]) or
/// silent left out. The words set by hand keep their times.
fn finish(track: &Track, lyrics: &mut Lyrics) {
    let mut lead: Vec<_> = lyrics
        .lines
        .iter_mut()
        .flat_map(|l| &mut l.words)
        .filter(|w| !w.backing && !w.edit.not_sung)
        .collect();
    let limit = if track.0.is_empty() {
        f64::INFINITY
    } else {
        track.0.len() as f64 / FPS
    };
    // If a shared attack collapsed the first syllable, recover
    // distinct adjacent emissions before enforcing chronology.
    for i in 1..lead.len() {
        let (before, after) = lead.split_at_mut(i);
        let (left, right) = (&mut before[i - 1], &mut after[0]);
        let (Some((a, b)), Some((c, d)), Some(end), Some(start)) =
            (left.raw, right.raw, left.end, right.start)
        else {
            continue;
        };
        if left.edit.pin.is_some()
            || right.edit.pin.is_some()
            || left.omitted
            || right.omitted
            || left.edit.pitch.is_some()
            || right.edit.pitch.is_some()
        {
            continue;
        }
        if left
            .start
            .is_some_and(|s| end - s < FINISH_SHORTEST || track.silent(s, end))
            && start <= a
            && a < b
            && b <= c
            && c < d
            && c - a <= ATTACK_APART
            && right.end.is_some_and(|t| t > c)
            && !track.silent(a, b)
        {
            left.start = Some(a);
            left.end = Some(b);
            right.start = Some(c);
            right.letters.clear();
        }
    }
    let mut ceiling = limit;
    for w in lead.iter_mut().rev() {
        if let Some((a, _)) = w.edit.pin {
            ceiling = ceiling.min(a);
        } else if let Some(b) = w.end {
            w.end = Some(b.min(ceiling));
        }
    }
    let mut floor = 0.0f64;
    for w in &mut lead {
        if w.keep_pin() {
            floor = floor.max(w.end.unwrap_or(floor));
            continue;
        }
        let Some((a, b)) = w.start.zip(w.end) else {
            continue;
        };
        let start = a.max(floor);
        if w.omitted
            || !start.is_finite()
            || !b.is_finite()
            || b - start < FINISH_SHORTEST
            || track.silent(start, b)
        {
            omit(w);
            continue;
        }
        if start > a {
            for t in &mut w.letters {
                *t = (*t - (start - a) as f32).max(0.);
            }
        }
        w.start = Some(start);
        w.clip_letters();
        floor = b;
    }
}

/// `w` left out: no times, no letters.
fn omit(w: &mut Word) {
    w.omitted = true;
    w.start = None;
    w.end = None;
    w.letters.clear();
}
