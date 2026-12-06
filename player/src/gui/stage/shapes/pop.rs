//! The word bubbles (the note targets) as the stage reads them: each word's
//! bubble as the singing filled it ([`Bubbles`], [`Liquid`], as every
//! frontend has it), how far along its word its fill reaches unbroken
//! ([`front`]), its strain for the GPU ([`strain`], the lyrics set in the
//! middle) and the sparks of a word scored ([`scored`]). The stage's words
//! draw it as their dough (`crate::gui::stage::words`). Made afresh each
//! frame from the bubbles as the picture's are: one burst a bubble, none
//! after a seek back before it. All of it goes by the singing's clock.

use std::collections::HashMap;

use super::snake::Snake;
use crate::core::bubbles;
use crate::core::singing::Singing;
use crate::gui::particles::{Kind, Spray, ALL};
use crate::gui::stage::gpu::Strain;
use crate::gui::stage::palette::GOLD;
use crate::view::bubbles::Liquid;

/// A bubble's strain on the GPU, as its [`Liquid`] has it.
pub fn strain(b: &Liquid) -> Strain {
    Strain {
        pressure: b.pressure() as f32,
        phase: super::liquid::phase(b.seed),
        popping: b
            .pops_at
            .filter(|_| b.swelling().is_some())
            .map(|p| p as f32),
    }
}

/// Where a word is on the stage: its middle line, its ends across (its
/// round ends included), and where across a time of its singing is.
#[derive(Clone, Copy)]
pub struct Laid<'a> {
    /// Its middle line.
    pub snake: &'a Snake,
    /// Its start and end across (its left and right; its right and left
    /// on a lane running right to left).
    pub ends: (f32, f32),
    /// Where across a time of the song is along it.
    pub across: &'a dyn Fn(f64) -> f32,
}

/// Where part `i` of bubble `b` is across its word laid as `at`: from its
/// note's start to its end, the first from the word's start, the last to
/// its end.
fn span(b: &Liquid, i: usize, at: &Laid) -> (f32, f32) {
    let p = &b.parts[i];
    let x0 = if i == 0 {
        at.ends.0
    } else {
        (at.across)(p.time.0)
    };
    let last = i + 1 == b.parts.len();
    let x1 = if last {
        at.ends.1
    } else {
        (at.across)(p.time.1)
    };
    // At least a pixel long, the way the word runs.
    let d = if at.ends.1 < at.ends.0 { -1.0 } else { 1.0 };
    (x0, d * (d * x1).max(d * x0 + 1.0))
}

/// How far across bubble `b`, laid as `at`, its liquid reaches unbroken
/// from its left: its parts full one after another, up to the first that
/// is not, as far as that one is filled (from its start: its right on a
/// lane running right to left).
pub fn front(b: &Liquid, at: &Laid) -> f32 {
    let mut to = at.ends.0;
    for (i, p) in b.parts.iter().enumerate() {
        let (x0, x1) = span(b, i, at);
        to = x0 + (x1 - x0) * p.level.clamp(0.0, 1.0) as f32;
        if p.level < 1.0 {
            break;
        }
    }
    to
}

/// How much further and larger the bits of a bubble burst the biggest
/// fly, a share of any's ([`Liquid::size`]).
pub const BIGGER: f32 = 0.6;

/// The bubbles of the stage's words in a frame: each line's bubbles made
/// once.
pub struct Bubbles<'a> {
    singing: &'a Singing,
    clock: f64,
    lines: HashMap<usize, bubbles::Bubbles>,
}

impl<'a> Bubbles<'a> {
    /// For `singing` at `clock` (the singing's time).
    pub fn new(singing: &'a Singing, clock: f64) -> Bubbles<'a> {
        Bubbles {
            singing,
            clock,
            lines: HashMap::new(),
        }
    }

    /// Line `l`'s word `word`'s bubble as the singing filled it, with the
    /// game on (`game`; off, none).
    pub fn liquid(&mut self, game: bool, l: usize, word: usize) -> Option<Liquid> {
        let notes = self.singing.notes.lines.get(l).filter(|_| game)?;
        let singing = self.singing;
        let b = self
            .lines
            .entry(l)
            .or_insert_with(|| bubbles::line(singing, l, f64::INFINITY));
        let b = b.word(word)?;
        Some(Liquid::of(b, l, &notes.notes, self.clock))
    }
}

/// A word ending at `end` scored at (`x`, `y`) at `clock`, the stage's
/// words `px` high, the lane going across at `speed` now (pixels a
/// second): its sparks (scattered by its end).
pub fn scored((x, y): (f32, f32), px: f32, clock: f64, speed: f32, end: f64) -> Spray {
    Spray {
        at: (x, y),
        half: (0.0, 0.0),
        start: clock as f32,
        drift: -speed,
        size: px * 0.65,
        seed: (end * 1000.0) as u32,
        rgb: GOLD,
        kind: Kind::Scored,
        dress: 0,
        shows: ALL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::bubbles::{BURST, SWELL};

    /// "lala" a second, its first half on C4, its second on G4 (two notes,
    /// one bubble), sung as `sung` says at each moment (cents, or none),
    /// heard `late` seconds late: frame by frame at 60 a second, as the
    /// stage goes by the singing's time (the song's less `late`), on to
    /// 1.7 s (past its end, where it bursts), back to 0.83 s, on again.
    /// Each frame's bubble.
    fn frames(sung: impl Fn(f64) -> Option<f32>, late: f64) -> Vec<(f64, Liquid)> {
        let mut m = jodel_rhythm::waveform::Melody {
            cents: vec![0; 200],
            sure: vec![255; 200],
        };
        for (i, c) in m.cents.iter_mut().enumerate() {
            *c = if i < 50 { 6000 } else { 6700 };
        }
        let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
            lines: vec![jodel_lyrics::Line {
                words: vec![jodel_lyrics::Word {
                    start: Some(0.0),
                    end: Some(1.0),
                    confidence: 0.9,
                    ..jodel_lyrics::Word::new("lala")
                }],
                ..jodel_lyrics::Line::default()
            }],
            source: jodel_lyrics::Source::Unknown,
            timing: jodel_lyrics::Timing::default(),
        });
        let mut s = Singing::default();
        s.prepare(
            std::path::Path::new("a"),
            &lyrics,
            &crate::core::singing::melodic(&m),
        );
        let mut out = Vec::new();
        let mut heard = 0;
        for f in (0..102).chain(50..120) {
            let now = f64::from(f) / 60.0;
            let clock = now - late;
            // The frames come `late` after the song is heard.
            if (f64::from(heard) / 100.0) > clock + 0.02 {
                heard = (clock * 100.0).max(0.0).floor() as u32;
            }
            while f64::from(heard) / 100.0 <= clock {
                let t = f64::from(heard) / 100.0;
                s.hear(t, sung(t));
                heard += 1;
            }
            let b = bubbles::line(&s, 0, f64::INFINITY);
            let b = b.word(0).expect("its bubble");
            out.push((clock, Liquid::of(b, 0, &s.notes.lines[0].notes, clock)));
        }
        out
    }

    /// However late the voice: the word counts and its one bubble (over
    /// both notes) sweeps full and bursts once, torn after its
    /// overfilling; sought back before, it shows again, and bursts again
    /// on the way.
    #[test]
    fn a_word_s_bubble_bursts_once_however_late_the_voice() {
        for late in [0.0, 0.264] {
            let frames = frames(|t| (t < 0.15).then_some(6000.0), late);
            let liquid = |f: &(f64, Liquid)| f.1.clone();
            assert!(frames.iter().all(|f| liquid(f).parts.len() == 2));
            let mut starts: Vec<f64> = Vec::new();
            for f in &frames {
                let b = liquid(f);
                if b.bursting().is_some() {
                    let start = b.pops_at.unwrap();
                    assert!((start..start + BURST).contains(&f.0));
                    assert_eq!(b.swelling().is_some(), f.0 - start < SWELL);
                    if !starts.contains(&start) {
                        starts.push(start);
                    }
                }
            }
            assert_eq!(starts.len(), 1, "late {late}: it bursts once");
            let start = starts[0];
            for f in &frames {
                assert_eq!(liquid(f).torn(), f.0 - start >= SWELL, "late {late}");
            }
            let first = frames.iter().position(|f| liquid(f).torn()).unwrap();
            let back = frames[first..].iter().find(|f| f.0 < start).unwrap();
            assert!(!liquid(back).begun());
            assert_eq!(liquid(&frames[0]).pressure(), 0.0);
            // The sweep seen part way: more than what was sung, less than
            // the whole word.
            let filled = frames.iter().map(|(_, p)| p.filled());
            assert!(filled.clone().any(|f| f > 0.2 && f < 0.9), "late {late}");
        }
    }

    /// The word sung 5 % (under the tenth it asks, its first part a tenth
    /// full): no burst, no strain, its liquid kept.
    #[test]
    fn a_bubble_partly_filled_never_pops() {
        let frames = frames(|t| (t < 0.05).then_some(6000.0), 0.0);
        let mut filled = 0.0f64;
        for (_, b) in &frames {
            assert!(!b.begun() && b.pops_at.is_none(), "{b:?}");
            assert_eq!(b.pressure(), 0.0, "it never strains");
            filled = filled.max(b.filled());
        }
        assert!(filled > 0.03 && filled < 0.08, "{filled}");
        let last = &frames.last().unwrap().1;
        assert!(last.parts[0].level > 0.08, "its liquid kept");
    }
}
