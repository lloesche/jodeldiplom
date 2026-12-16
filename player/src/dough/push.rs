//! How the singing pushes a word's new dough into its old one: the model
//! the GPU's kneading works (`crate::gui::stage::gpu::knead`), as numbers
//! (the yield zone's shape, the folds' places, how many steps a word's push
//! is, how many sparkles and chips it carries) and as the push's path step
//! by step ([`Stir`], [`Stir::at`]). Everything here is plain arithmetic,
//! the same on every machine.
//!
//! Lengths are in half widths of the string. A word's place along it (its
//! push's front, where it is sung) counts from its middle line's start (0
//! to its length, less before it, more past its end). Its strip is `s`
//! along (0 to [`strip`] of its length) by `t` across (-1 to 1): the
//! middle line from [`CAP`] to [`CAP`] on from its length, and its round
//! ends either side, so every pixel of the string reads its dough at its
//! own place along it, measured from the start, round ends and all.

/// The yield zone's length (1.6 of the string's widths).
pub const ZONE: f32 = 3.2;
/// How far from the source the push is felt.
pub const REACH: f32 = 0.6 * ZONE;
/// How soft the source is at its middle.
pub const EPS: f32 = 0.18;
/// The source's core, where the new dough comes in whole (a little wider
/// the better the word is sung: the shader's `knead_core`).
pub const CORE: f32 = 0.4;
/// How far the source wanders across the string: its turns bulge the new
/// dough sideways and fold it back.
const TURN: f32 = 1.4 * 0.45;
/// How hard the push is, in the front's speeds.
const PUSH: f32 = 1.15;
/// How hard the drag along the string is, in the front's speeds.
const SHEAR: f32 = 0.9;
/// How far the kneading reaches along and across, and how much it evens
/// out a step at the zone's middle, sung shakily and well.
pub const KNEAD: (f32, f32, f32, f32) = (0.16, 0.1, 0.35, 0.9);
/// How far past the yield's edge the kneading reaches ahead of the source
/// (a share of the push's reach): the band where the pushed dough meets
/// the old.
pub const KNEAD_OUT: f32 = 1.2;
/// Where the first fold starts behind the source (a share of the zone):
/// past the push's reach and the kneading's (their edge's wavering too),
/// where the dough is let be.
pub const FOLD_FROM: f32 = 0.72;
/// Where the last fold ends behind the source (a share of the zone).
pub const FOLD_TO: f32 = FOLD_FROM + 0.22 + 0.18;
/// How much nearer the yield's edge is across than along (a distance
/// across counts this much more: the zone a lobe round the source, its
/// front curved), and how much its edge wavers (a share of the reach).
pub const ROUND: (f32, f32) = (1.6, 0.35);
/// How far ahead of the source the push's front is (half widths): where
/// the pushed dough meets the old about half and half
/// ([`Stir::progress_at`]).
pub const EDGE: f32 = 1.0;
/// How far past the front any of the pushed dough reaches at most, its
/// sparkles and chips too (half widths: its kneading's farthest wisps
/// lie up to 0.9 past it, a step a little more).
pub const BAND: f32 = 1.25;
/// How far a word's strip reaches past each end of its middle line (half
/// widths): over its round ends and more, as far as the string at its most
/// swollen reaches past an end, its edge's wobble and soft pixel too
/// (`gui::stage::shapes::dough` holds it to that).
pub const CAP: f32 = 2.0;
/// How far the source goes along in a step at most: a step count follows
/// from a word's length.
const STEP_ALONG: f32 = 0.32;
/// The fewest and the most steps of a word's push.
pub const STEPS: (u32, u32) = (48, 192);
/// The most sparkles and chips a word carries.
pub const MOST: (u32, u32) = (4096, 512);
/// How many sparkles and chips a word carries for each half width of its
/// length (the densest a Diva's, about as the reference photo's; the most
/// confetti a long streak's).
const BITS_PER: (f32, f32) = (139.0, 9.3);

/// How a word's dough is stirred: its seed (its pattern its own), its
/// length (half widths: the word's, the same each frame; the kneader
/// keeps the first it is given for a word), how well it is sung (0
/// shakily to 1 well), how far (0 to 1), and how many times the singing
/// was sought back to before it (a new number starts the word over).
///
/// `quality` must change smoothly: the second fold takes `1 - quality` as
/// its weight column by column as it passes, so a jump between two steps
/// shows as a seam between the columns they fold. The caller passes the
/// singing's quality smoothed (a running mean over the word so far).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stir {
    /// Its seed.
    pub seed: u32,
    /// Its length along the string.
    pub length: f32,
    /// How well it is sung.
    pub quality: f32,
    /// How far it is sung.
    pub progress: f32,
    /// How many seeks back the singing has had (a rewind starts it over).
    pub seek: u32,
}

/// One step of a word's push, as numbers: the progress after it and the
/// source then (along, across), where it was the step before, and where
/// two steps before (how far back the step before changed cells); the
/// source's flux and the drag over the step; how well it is sung.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    /// The progress after the step.
    pub progress: f32,
    /// The source, along the strip and across.
    pub source: [f32; 2],
    /// Where it was the step before.
    pub was: [f32; 2],
    /// Where it was two steps before, along.
    pub twice: f32,
    /// How much new dough comes in over the step.
    pub flux: f32,
    /// How far the drag moves the dough over the step.
    pub drag: f32,
    /// How well it is sung (0 to 1).
    pub quality: f32,
}

/// How far before a word's start the stir's front starts (a share of the
/// zone).
const BEFORE: f32 = 0.2;
/// How far behind the stir's front its source is (a share of the zone).
const BEHIND: f32 = 0.35;
/// How far before a word's strip its source starts (a share of the zone).
const START: f32 = BEFORE + BEHIND;

/// How long the strip of a word `length` long is (half widths): its
/// middle line and [`CAP`] past each of its ends.
pub fn strip(length: f32) -> f32 {
    length + 2.0 * CAP
}

/// How far the source of a word `length` long travels: from before its
/// strip's start to past its end, so every cell is pushed and its folds
/// done by the last step, its round ends' too.
fn span(length: f32) -> f32 {
    length.max(0.5) + 2.0 * CAP + (START + FOLD_TO + 0.1) * ZONE
}

impl Stir {
    /// How far its source travels ([`span`]).
    fn span(&self) -> f32 {
        span(self.length)
    }

    /// How long its strip is ([`strip`]).
    pub fn strip(&self) -> f32 {
        strip(self.length)
    }

    /// How many steps its whole push is.
    pub fn steps(&self) -> u32 {
        ((self.span() / STEP_ALONG).ceil() as u32).clamp(STEPS.0, STEPS.1)
    }

    /// How many sparkles and how many chips it carries.
    pub fn bits(&self) -> (u32, u32) {
        let n = |per: f32, most: u32| ((per * self.strip()).ceil() as u32).clamp(1, most);
        (n(BITS_PER.0, MOST.0), n(BITS_PER.1, MOST.1))
    }

    /// The progress that puts the push's front `front` half widths along
    /// a word `length` long, from its middle line's start (before its
    /// strip's start: 0; far enough past its end that the folds are done:
    /// 1). The front is [`EDGE`] ahead of the source, where the pushed
    /// dough meets the old half and half.
    pub fn progress_at(length: f32, front: f32) -> f32 {
        ((front + CAP - EDGE + START * ZONE) / span(length)).clamp(0.0, 1.0)
    }

    /// The step the singing has reached.
    pub fn step(&self) -> u32 {
        let n = self.steps();
        ((self.progress.clamp(0.0, 1.0) * n as f32).round() as u32).min(n)
    }

    /// Where the source is at `progress` (along its strip, from the strip's
    /// start: [`CAP`] more than along the word; and across from its
    /// middle): a little behind the front, wandering across.
    pub fn source(&self, progress: f32) -> [f32; 2] {
        let front = -BEFORE * ZONE + progress * self.span();
        let sx = front - BEHIND * ZONE;
        let cycles = (0.8 + 0.6 * 1.4) * front / 8.0;
        let ph = phases(self.seed);
        let tau = std::f32::consts::TAU;
        let sy = TURN * ((tau * cycles + ph[0]).sin() + 0.35 * (tau * 2.3 * cycles + ph[1]).sin())
            / 1.35;
        [sx, sy]
    }

    /// How the voice wavers at `progress` (1 steady): more the shakier.
    fn waver(&self, progress: f32) -> f32 {
        let amount = 0.45 - 0.39 * self.quality.clamp(0.0, 1.0);
        let tau = std::f32::consts::TAU;
        let ph = phases(self.seed);
        1.0 + amount
            * (0.6 * (tau * 6.75 * progress + ph[2]).sin()
                + 0.4 * (tau * 10.75 * progress + 1.3).sin())
    }

    /// Step `k` (1 to [`Stir::steps`]).
    pub fn at(&self, k: u32) -> At {
        let n = self.steps() as f32;
        let p = k as f32 / n;
        let q = self.quality.clamp(0.0, 1.0);
        let (strength, keep) = (0.75 + 0.25 * q, 0.6 + 0.32 * q);
        let flux = 2.6 * keep * strength.sqrt() * self.waver(p).clamp(0.4, 1.6) * PUSH * 2.0;
        let span = self.span();
        At {
            progress: p,
            source: self.source(p),
            was: self.source((k as f32 - 1.0) / n),
            twice: self.source((k as f32 - 2.0) / n)[0],
            flux: flux * span / n,
            drag: SHEAR * span * strength / n,
            quality: q,
        }
    }
}

/// What makes a word's kneading its own, from its seed: the drag's two
/// waves across the string (their frequencies, their phases) and their
/// mean over the width, the yield's edge's phases, each fold's wave along.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Looks {
    /// The drag's waves: two frequencies, two phases.
    pub drag: [f32; 4],
    /// Their mean over the width.
    pub mean: f32,
    /// The yield's edge's two phases.
    pub edge: [f32; 2],
    /// Each fold's wave: its length's share and its phase, the first fold's
    /// then the second's.
    pub folds: [f32; 4],
}

impl Looks {
    /// The word `seed`'s.
    pub fn of(seed: u32) -> Looks {
        let pi = std::f32::consts::PI;
        let h = numbers(seed, 0x51ed);
        let (w1, w2) = (pi * (0.7 + 0.6 * h[0]), pi * (1.9 + h[0]));
        let (p1, p2) = (2.0 * pi * h[1], 2.0 * pi * h[2]);
        let whole = |w: f32, p: f32, a: f32| a * ((p - w).cos() - (w + p).cos()) / w;
        let f = numbers(seed, 0xf01d);
        Looks {
            drag: [w1, w2, p1, p2],
            mean: 0.5 * (whole(w1, p1, 0.6) + whole(w2, p2, 0.4)),
            edge: [2.0 * pi * h[3], 2.0 * pi * h[4]],
            folds: [f[0], f[1], f[2], f[3]],
        }
    }
}

/// Five numbers in 0..1 fixed by `seed` and `key`.
fn numbers(seed: u32, key: u32) -> [f32; 5] {
    let mut h = seed.wrapping_mul(0x9e37_79b9) ^ key.wrapping_mul(0x85eb_ca6b);
    std::array::from_fn(|_| {
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297a_2d39);
        h ^= h >> 15;
        (h >> 8) as f32 / 16_777_216.0
    })
}

/// Three phases fixed by `seed`.
fn phases(seed: u32) -> [f32; 3] {
    let n = numbers(seed, 1);
    [n[0], n[1], n[2]].map(|v| v * std::f32::consts::TAU)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stir() -> Stir {
        Stir {
            seed: 7,
            length: 20.0,
            quality: 1.0,
            progress: 0.0,
            seek: 0,
        }
    }

    /// The progress a front asks for puts the source [`EDGE`] behind it,
    /// all along a word.
    #[test]
    fn the_progress_at_a_front_puts_the_source_behind_it() {
        let stir = stir();
        for k in 0..=40 {
            let front = -CAP + stir.strip() * k as f32 / 40.0;
            let p = Stir::progress_at(stir.length, front);
            let sx = stir.source(p)[0];
            // The source along the strip: the front's place on it, less
            // the edge.
            assert!((sx - (front + CAP - EDGE)).abs() < 1e-4, "{front}: {sx}");
        }
    }

    /// A word's push: the source starts before the word's strip (its round
    /// start too) and ends past it with time for the last folds; longer
    /// words take more steps (within their bounds); the singing's place
    /// picks the step; the source wanders across within the string.
    #[test]
    fn a_word_s_push_runs_from_before_it_to_past_it() {
        let stir = stir();
        assert!(stir.source(0.0)[0] < -ZONE * 0.5);
        assert!(stir.source(1.0)[0] - FOLD_TO * ZONE > stir.strip());
        assert_eq!(stir.strip(), stir.length + 2.0 * CAP);
        let short = Stir {
            length: 2.0,
            ..stir
        };
        let long = Stir {
            length: 200.0,
            ..stir
        };
        assert!(short.steps() == STEPS.0 && long.steps() == STEPS.1);
        assert!(stir.steps() > STEPS.0 && stir.steps() < STEPS.1);
        let half = Stir {
            progress: 0.5,
            ..stir
        };
        assert_eq!(half.step(), stir.steps() / 2 + stir.steps() % 2);
        assert_eq!(
            Stir {
                progress: 1.5,
                ..stir
            }
            .step(),
            stir.steps()
        );
        for k in 0..100 {
            let sy = stir.source(k as f32 / 100.0)[1];
            assert!(sy.abs() < 0.9, "{sy}");
        }
        let at = stir.at(10);
        // The step before's source (to its last bits: a sine worked out
        // when built and one worked out when run may differ in the last).
        let before = stir.source(9.0 / stir.steps() as f32);
        assert!(
            (0..2).all(|i| (at.was[i] - before[i]).abs() < 1e-5),
            "{:?} {before:?}",
            at.was
        );
        assert!(at.twice < at.was[0] && at.was[0] < at.source[0]);
        // Sung shakily, the push is weaker.
        assert!(
            Stir {
                quality: 0.0,
                ..stir
            }
            .at(10)
            .drag
                < at.drag
        );
    }
}
