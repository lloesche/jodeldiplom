//! Where a word's push front is as a frame shows it ([`push`]) and how the
//! voice presses the dough there ([`voice_press`]): the playhead pushing a
//! wave of new dough on ahead of the singer's bead, its mixing and its
//! bulge in front of it, now and then surging further and settling, the
//! bulge leaning to the side the voice is off its note. Worked out afresh
//! each frame from where the playhead is and what was heard, so a seek
//! leaves nothing behind.

use super::super::{Lane, Song, BEAD, BEAT};
use super::Word;
use crate::dough::push::{Stir, BAND, EDGE};

/// How slowly the push's front eases after the playhead (seconds: the time
/// constant of its easing, from rest at the word's start).
pub(super) const EASE: f64 = 0.1;
/// How far the singer's bead reaches past the playhead (half widths of the
/// string: its radius at its biggest beat, and its clay's rim and glow).
const BEAD_REACH: f32 = 2.0 * BEAD * (1.0 + BEAT) + 0.25;
/// How far past the bead's reach the push's source rests (half widths):
/// as far as the pushed dough reaches ahead of the front ([`BAND`]), so
/// the whole band where the old dough and the new mix, and the bulge round
/// the source, lie in front of the bead.
const CLEAR: f32 = BAND;
/// Where the push's front (the new dough half the mix: [`EDGE`] past its
/// source) rests once under way: this far ahead of the playhead (half
/// widths), the bead pushing a wave of dough on in front of it.
pub(super) const REST: f32 = BEAD_REACH + CLEAR + EDGE;
/// How far a surge squishes the front on past where it rests at its
/// height (half widths of the string).
pub(super) const SURGE_AHEAD: f32 = 0.3;
/// How long from one surge to the next (seconds: each word its own,
/// between these).
const SURGE_EVERY: (f64, f64) = (0.7, 1.1);
/// The share of a surge spent squishing forward; the rest settles back.
const SURGE_RISE: f64 = 0.3;
/// How long a word's surges take to come in (seconds from its start).
const SURGE_IN: f64 = 0.3;
/// The longest a surge may run the lane's time on (seconds), whatever the
/// lane's speed and the string's width make of [`SURGE_AHEAD`].
const SURGE_MOST: f64 = 0.16;
/// How softly the front meets its cap (half widths): it eases onto it
/// rather than stopping at it.
pub(super) const SOFT: f32 = 0.25;
/// How far the push's front may lead the playhead (half widths of the
/// string): where it rests and a surge's squish on top, with room to
/// spare, so it holds only near the word's end. The pushed dough, its
/// sparkles and chips reach [`BAND`] past it at most.
pub(super) const LEAD: f32 = REST + 2.0 * SURGE_AHEAD + SOFT + 0.15;

// A surge runs the lane's time on before the front is eased after it, so
// the front never goes back as long as that time never does: a settle's
// steepest slope (a smoothstep's 1.5 over its share of the shortest
// surge) times the most a surge runs on stays under 1.
const _: () = assert!(SURGE_MOST * 1.5 / ((1.0 - SURGE_RISE) * SURGE_EVERY.0) < 1.0);
// The surge is sized across, so where the string bends it runs further
// along it: room under the cap, short of its soft start, for a squish
// about twice as long as on the flat (a bend of 60 degrees; a steeper one
// may touch the cap, which only eases it).
const _: () = assert!(REST + 2.0 * SURGE_AHEAD + SOFT < LEAD);

/// How far a word's push surges at `u` seconds since the playhead met its
/// left (0 to 1): now and then a quick squish forward ([`SURGE_RISE`] of
/// it), then a slower settle, as a thumb pressing the dough on; each word
/// (`seed`) its own pace ([`SURGE_EVERY`]), coming in over its first
/// moments ([`SURGE_IN`]). Smooth in time.
fn surge(u: f64, seed: u32) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    let pick = |k: i32| f64::from(jodel_looks::math::hash2(seed as i32, k, 91));
    let period = SURGE_EVERY.0 + (SURGE_EVERY.1 - SURGE_EVERY.0) * pick(0);
    let f = (u / period + pick(1)).rem_euclid(1.0);
    let ease = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let shape = if f < SURGE_RISE {
        ease(f / SURGE_RISE)
    } else {
        1.0 - ease((f - SURGE_RISE) / (1.0 - SURGE_RISE))
    };
    shape * (u / SURGE_IN).min(1.0)
}

/// The smaller of `a` and `b`, eased over `k` where they meet (never more
/// than either, and growing as each grows).
fn soft_min(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k / 4.0
}

/// A word's push as a frame shows it ([`push`]): its front (half widths
/// along its string), how far its dough is pushed for that (its
/// [`Stir`] progress) and how far it surges now (0 to 1).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code, reason = "the front is the tests'"))]
pub(super) struct Push {
    pub front: f32,
    pub progress: f32,
    pub surge: f32,
}

/// `word`'s push on `lane` (the song's: its playhead, and its map from the
/// word's time to across, which the front keeps to), its bubble's fill reaching `fill` across (none: full, the word
/// counted): the front eased after the playhead from rest ([`EASE`]) to
/// [`REST`] ahead of it, surging now and then ([`surge`]: a run of the
/// lane's time [`SURGE_AHEAD`] long in this word's half widths, so where
/// it rests and how far it squishes are the same at any size and speed),
/// never more than [`LEAD`] past the playhead (less near the word's end,
/// reached only once the playhead is there, the front easing onto that
/// cap: [`SOFT`]) nor past the fill; along the string's bends. Past the
/// word's end it goes on (the folds done), eased as before: no pop.
pub(super) fn push(word: &Word, lane: &Lane, fill: Option<f32>, seed: u32) -> Push {
    let snake = &word.snake;
    let r = snake.radius.max(0.5);
    let last = snake.points[snake.points.len() - 1].0;
    let length = (snake.along(last) / r).max(1e-3);
    let (head, x0) = (lane.head, word.x.0);
    // How long since the playhead met its start.
    let u = lane.took(lane.behind_by(x0));
    // Time on the lane's way: aimed ahead by the easing's lag (coming in
    // as it starts), a surge running it on a little more; then eased.
    let rise = if u > 0.0 {
        1.0 - (-u / EASE).exp()
    } else {
        0.0
    };
    let surge = surge(u, seed);
    let run = (-lane.took(-(SURGE_AHEAD * r))).min(SURGE_MOST);
    let v = u + EASE * rise + run * surge;
    let eased = if v > 0.0 {
        v - EASE * (1.0 - (-v / EASE).exp())
    } else {
        0.0
    };
    let to = lane.on(x0, lane.map.ahead(word.left, eased));
    // Its lead shrinks to nothing at the word's end, and grows back past
    // it: the end is reached only once the playhead has.
    let at = snake.along(head) / r;
    let lead = LEAD.min(0.5 * (length - at).abs());
    // Then on along the string to rest ahead of the playhead.
    let rest = REST * (rise * rise) as f32;
    let mut front = soft_min(snake.along(to) / r + rest, at + lead, SOFT);
    if let Some(fill) = fill {
        front = front.min(snake.along(fill) / r);
    }
    Push {
        front,
        progress: Stir::progress_at(length, front),
        surge: surge as f32,
    }
}

/// How long a moment of the voice the press at the push's front follows
/// (seconds): its frames weighed most at its middle, none at its ends, so
/// it eases in and out with no step.
const PRESS: f64 = 0.2;
/// How far off its note the voice leans the press all the way to one side
/// (hundredths of a semitone): a semitone and a half, past what a sung
/// note wavers by (a vibrato's half a semitone or so), so the lean shows
/// how well the voice follows the note without pinning at a side.
const LEAN_REACH: f64 = 150.0;

/// How the voice presses a word's dough where it is pushed now: how hard
/// (the share of its frames that hit, 0 to 1) and to which side (-1 the
/// lower to 1 the upper: how far above its note the voice is).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Press {
    pub hits: f32,
    pub lean: f32,
}

/// How the voice presses line `l`'s word sung over `time` at `clock`, over
/// the last moment ([`PRESS`]) of it: the hits and the lean, a mean of
/// each frame's ([`LEAN_REACH`] off its note all the way). A moment not
/// heard, sung silently or over the word's end counts as none: no voice,
/// no press, no lean.
pub(super) fn voice_press(song: &Song, l: usize, (start, end): (f64, f64), clock: f64) -> Press {
    let (mut hits, mut lean) = (0.0, 0.0);
    let from = (clock - PRESS).max(start);
    for h in song.singing.heard_on(l, from, clock.min(end)) {
        let age = (clock - h.t) / PRESS;
        let w = (1.0 - (2.0 * age - 1.0).abs()).max(0.0);
        hits += w * f64::from(u8::from(h.hit));
        if let Some(off) = h.off {
            // Each frame's share held to a side's worth, so one frame
            // heard far off (an octave folded, up to six semitones) moves
            // the mean no more than its weight.
            lean += w * (off / LEAN_REACH).clamp(-1.0, 1.0);
        }
    }
    // The weights of a whole moment's frames: the triangle's area over
    // frames one hop apart.
    let all = PRESS / (2.0 * jodel_rhythm::yin::HOP);
    Press {
        hits: (hits / all).min(1.0) as f32,
        // Each frame within ±1, the mean is too, but for the triangle's
        // sum over whole frames coming out a little over its area.
        lean: (lean / all).clamp(-1.0, 1.0) as f32,
    }
}
