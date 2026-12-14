//! The singer's bead's tail, as a comet's: no solid body, light and
//! broken clay. Its light is one quad over the whole fan ([`Shape::Comet`],
//! `comet.wgsl`), worked out pixel by pixel: the path the singer took (its
//! places as the lane carries them away, so it curves as the voice went)
//! is laid into the frame's paths as a short polyline, a point at each
//! fixed moment of the song ([`PATH_STEP`], so it is the same at any frame
//! rate), and each pixel finds its nearest point on it (a halving search
//! across, then the segments round it: bounded), how far back along it
//! that is and how far across. From those: a short, soft glowing neck
//! behind the bead; a broad, warm, translucent fan of light widening back
//! like a spearhead and fading to nothing, six uneven streaks down it with
//! gaps between; beside it a fainter, cooler tail running straight back,
//! as a comet's second tail. The light is added over what is under it (no
//! cover, no outline), and it is what carries the tail over a word.
//!
//! The tail has weight: its path is not the voice's own but a spring
//! pulled after it ([`Heavy`]), so where the voice jumps the tail swings
//! after it in a curve, a little past and back, the bead pulling the part
//! nearest it along ([`BEND`]). A piece broken off while it swings keeps
//! on that way a while ([`FLING`]).
//!
//! In the warm fan, fine pieces of clay break off the head and stream
//! back, each at a moment of its own (on a grid of [`GAP`], jittered,
//! skipped in clusters so there are real gaps), see-through in part, of a
//! size and a shape of their own: dense and bigger by the head, the fan
//! spreading wider further back and the pieces sparser, smaller and
//! fainter there. Some burn: warm, glowing, shrinking faster as they fade.
//! The bead itself keeps its size ([`super::BEAD`]): all of it comes off
//! it, never out of it. All of it is worked out afresh each frame from the
//! path and the song's time, each piece by its own number: the same at any
//! frame rate. Stardust is sprinkled along it as before (sparks thrown off
//! the singer slowly, [`DUST`] a second, carried away with the lane).
//!
//! The better the singing, the bigger the tail: the multiplier's rung (the
//! streak's, as the badge has it) sets how far it grows, up to
//! [`LENGTH_TOP`] times as long and [`WIDTH_TOP`] times as wide at the top
//! rung, easing there and back over about half a second of the song
//! ([`EASE`]). At the top rung the streaks twist round the path's middle
//! (as a helix, [`strand`]), turning with the song's
//! time: brighter and a little thicker where a streak passes in front,
//! dimmer and thinner behind. The twist fades in and out the same way.

use std::collections::VecDeque;
use std::f32::consts::TAU;

use iced::Color;
use jodel_looks::math::smoothstep;

use super::gpu::Shape;
use super::palette::{rgba, Rgb};
use super::shapes::made::{self, role};
use super::{Instance, Lane, BEAD};
use crate::gui::sparks::rand;
use crate::gui::widgets::plate::Clay;
use crate::tiers::Tier;

/// How long a trail it keeps: the singer's places this far back.
const LONG: f64 = 1.8;

/// How far back the warm glow reaches, seconds of the path, at no rung.
const GLOW_LONG: f64 = 0.8;
/// How many times as long and as wide the tail is at the top rung than at
/// none; the rungs between grow it evenly.
const LENGTH_TOP: f32 = 2.0;
const WIDTH_TOP: f32 = 1.6;
const _: () = assert!(GLOW_LONG * (LENGTH_TOP as f64) < LONG);
/// How quickly the tail's size and twist ease toward the rung's, seconds
/// of the song (a time constant: settled in about three of it), and the
/// longest step of the song an ease takes at once.
const EASE: f64 = 0.16;
const EASE_STEP_MOST: f64 = 0.1;
/// How often along the path a point of its polyline is laid, in seconds
/// of the song: at fixed moments, so it is the same at any frame rate.
const PATH_STEP: f64 = 1.0 / 60.0;
/// The most points the polyline has (its moments and the head), and how
/// many halvings find a pixel's place among them: the shader's loops are
/// bounded by these.
const POINTS: usize = 128;
const _: () = assert!((GLOW_LONG * LENGTH_TOP as f64 / PATH_STEP) as usize + 3 <= POINTS);
const SEARCH: u32 = 8;
const _: () = assert!(1 << (SEARCH - 1) >= POINTS);
/// How many segments either side of a pixel's place it looks at for the
/// nearest point.
const WINDOW: i32 = 8;
/// How close to a moment of [`PATH_STEP`] the head may be and still be
/// that point, seconds.
const HEAD_APART: f64 = 1e-6;
/// The warm fan's soft body: how strong by the head, how far it reaches
/// (a share of the fan's half width) and how fast it fades back (to this
/// power of the share left).
const BODY: f32 = 0.2;
const SPREAD: f32 = 1.3;
const FADE: f32 = 1.6;
/// The most light any of it adds (a share of its colour).
const MOST: f32 = 1.2;
/// The warm glow's colour: a creamy, warm light, and how much of the
/// bead's colour is in it.
const GLOW_CREAM: Rgb = [1.0, 0.88, 0.62];
const GLOW_TINT: f32 = 0.3;
/// The neck: how far back it reaches (seconds), its reach (a share of a
/// pill) and how strong it is.
const NECK: f64 = 0.07;
const NECK_REACH: f32 = 0.42;
const NECK_LIGHT: f32 = 0.4;
/// The second, cooler tail: its colour, how far back (seconds), its reach
/// by the head and at its end (shares of a pill), how strong, and how far
/// below the head it has drifted at its end (a share of a pill).
const COOL: Rgb = [0.45, 0.82, 0.95];
const COOL_LONG: f64 = 0.6;
const COOL_NEAR: f32 = 0.25;
const COOL_FAR: f32 = 0.7;
const COOL_LIGHT: f32 = 0.16;
const COOL_DROP: f32 = 0.55;

/// The streaks inside the warm fan: where each runs across it (a share
/// of its half width, -1 to 1: uneven, gaps between), how wide (the same
/// share; at least [`RAY_LEAST`] of a pill), and how strong at most.
const RAYS: [f32; 6] = [-0.92, -0.58, -0.21, 0.12, 0.47, 0.83];
const RAY_WIDTH: f32 = 0.08;
const RAY_LEAST: f32 = 0.04;
const RAY_LIGHT: f32 = 0.45;
/// The twist at the top rung: how many turns the strands make along the
/// whole tail, how fast they turn (radians a second of the song), how far
/// they swing across (a share of the fan's half width, so they widen with
/// it), and how much brighter (and thicker) a strand is in front, dimmer
/// (and thinner) behind.
const TURNS: f32 = 2.5;
const SPIN: f64 = std::f64::consts::TAU * 0.7;
const HELIX_RADIUS: f32 = 0.8;
const DEPTH_LIGHT: f32 = 0.5;
const DEPTH_WIDTH: f32 = 0.35;
/// The fan's half width, a share of a pill: by the head, and at its far
/// end ([`GLOW_LONG`] back): a long spearhead, opening steadily.
const FAN_NEAR: f32 = 0.18;
const FAN_FAR: f32 = 1.6;
/// How often a piece may break off, in seconds of the song.
const GAP: f64 = 1.0 / 360.0;
/// The longest a piece lasts, seconds: most go much sooner, by the head.
const PIECE_LIFE: f64 = 0.6;
const _: () = assert!(PIECE_LIFE <= LONG);
/// How many pieces have numbers of their own (their hands, by
/// [`role::TAIL`]): more than live at once, so no two alive share a hand.
const NUMBERS: u32 = 256;
const _: () = assert!(NUMBERS as f64 * GAP > PIECE_LIFE);
/// The share of the grid's moments that break nothing off at least, and
/// how much more where a gap between clusters falls.
const SKIP: f32 = 0.25;
const CLUSTER_SKIP: f32 = 0.65;
/// How many moments of [`GAP`] a cluster (or a gap) spans.
const CLUSTER: f64 = 9.0;
/// How far into its moment a piece may break off (a share of [`GAP`]).
const JITTER: f64 = 0.85;
/// How far back of the head a piece breaks off at most, seconds of path.
const BREAK: f64 = 0.06;
/// How much of the lane's speed a piece is carried back at once it is
/// off: less than the lane, so it trails the head.
const CARRY: f32 = 0.8;
/// How far a piece strays from its streak, a share of the fan's half
/// width.
const STRAY: f32 = 0.12;
/// A piece's size, a share of the bead's radius: the least, and how much
/// more the biggest (few) are; and how much smaller it is at the far end
/// of the fan.
const PIECE_LEAST: f32 = 0.14;
const PIECE_MORE: f32 = 0.32;
const PIECE_BACK: f32 = 0.6;
/// How see-through a piece is: the least and the most of it that shows.
const PIECE_SHOWS: (f32, f32) = (0.45, 0.9);
/// How much lighter a piece's clay is than the bead's (a share of the way
/// to white).
const PIECE_LIGHTER: f32 = 0.25;
/// How much light a piece gives off, and how high it stands.
const PIECE_EMIT: f32 = 0.35;
const PIECE_HEIGHT: f32 = 0.45;
/// The share of pieces that burn, the ember they glow toward (how far
/// toward it), how much light they give off, and how much faster they
/// shrink (a power over the share of life left).
const BURN: f32 = 0.3;
const EMBER: Color = Color::from_rgb(1.0, 0.62, 0.25);
const EMBER_SHARE: f32 = 0.6;
const BURN_EMIT: f32 = 0.95;
const BURN_SHRINK: f32 = 1.6;
/// The fan's far end, for the pieces' sizes and how much of them shows:
/// seconds of the lane back from the head.
const FAN_LONG: f64 = 0.5;
/// The tail's weight: its path is a heavy follower of the voice's (a
/// spring, [`Heavy`]), how quickly it swings after it (radians a second)
/// and how much it is damped (below 1: it swings a little past, and back).
const SWING: f32 = 11.0;
const DAMPING: f32 = 0.7;
/// How many steps of the spring a moment of [`PATH_STEP`] takes.
const SPRING_STEPS: u32 = 4;
/// How far back of the head the tail bends from the bead to the heavy
/// path, seconds of path: the bead pulls it along there.
const BEND: f64 = 0.14;
/// A piece breaking off while the tail swings keeps its swing: how long
/// it keeps on (seconds: the share it goes of the way the swing would
/// carry it in that long), the least share of it a piece keeps, and the
/// farthest it goes (a share of a pill).
const FLING: f32 = 0.12;
const FLING_LEAST: f32 = 0.35;
const FLING_MOST: f32 = 1.4;
/// Stardust off the arrow a second.
pub const DUST: f32 = 90.0;

/// Whether `i` is a piece of the singer's tail (for the tests), by its
/// shape and its hand's role. A theme's sprayed figure's clay takes its
/// hands from its spray (`fx::crafts`' `hand_of`, up to 60 000): one may
/// fall among the tail's numbers.
pub fn is_crumb(i: &Instance) -> bool {
    let seed = i.params[3] as u32;
    i.is(Shape::Clay) && (role::TAIL..role::TAIL + NUMBERS).contains(&seed)
}

/// Whether `i` is the singer's tail's light (for the tests).
pub fn is_glow(i: &Instance) -> bool {
    i.is(Shape::Comet)
}

/// Streak `k` fully twisted round the path's middle as a helix, `s` of the
/// way back along the tail, the twist turned `spin` (radians): where across
/// (a share of the fan's half width) and how far in front (1) or behind
/// (-1). As the shader's `comet_strand`.
fn strand(k: usize, s: f32, spin: f32) -> (f32, f32) {
    let along = TAU * TURNS * s - spin;
    let a = TAU * k as f32 / RAYS.len() as f32 + along;
    (HELIX_RADIUS * a.sin(), a.cos())
}

/// Streak `k` twisted by `w` (0: straight, as at the rungs below the
/// top; 1: fully): where across, and how bright and how thick (times
/// its own). As the shader's streaks.
fn streak(k: usize, s: f32, spin: f32, w: f32) -> (f32, f32, f32) {
    let (across, depth) = strand(k, s, spin);
    (
        RAYS[k] + (across - RAYS[k]) * w,
        1.0 + DEPTH_LIGHT * depth * w,
        1.0 + DEPTH_WIDTH * depth * w,
    )
}

/// Whether the tail streams to the right of the bead as the shader reads
/// it (`uv.z`): 1 on a lane running right to left, else none.
fn mirrored(lane: &Lane) -> f32 {
    if lane.dir < 0.0 {
        1.0
    } else {
        0.0
    }
}

/// How far the twist has turned at `now` (the song's time), radians: it
/// stands while the song does.
fn spin(now: f64) -> f32 {
    (now * SPIN).rem_euclid(std::f64::consts::TAU) as f32
}

/// How far the tail grows (0 to 1) and how much it twists (0 or 1) at
/// `rung` (none: ×1).
fn reach(rung: Option<Tier>) -> (f32, f32) {
    let Some(t) = rung else {
        return (0.0, 0.0);
    };
    let grow = (t.index() + 1) as f32 / Tier::COUNT as f32;
    (grow, if t == Tier::TOP { 1.0 } else { 0.0 })
}

/// Each streak's strength (0.4 to 1: uneven).
fn ray_strengths() -> [f32; RAYS.len()] {
    std::array::from_fn(|k| 0.4 + 0.6 * rand(0x5a75, k as u32, 0))
}

/// The tail's light's numbers as its shader takes them (`COMET_*`), and
/// the shader (`comet.wgsl`).
pub fn wgsl() -> String {
    let list = |v: &[f32]| {
        let v: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
        format!("array<f32, {}>({})", v.len(), v.join(", "))
    };
    let f = [
        ("FADE", FADE),
        ("BODY", BODY),
        ("SPREAD", SPREAD),
        ("MOST", MOST),
        ("FAN_NEAR", FAN_NEAR),
        ("FAN_FAR", FAN_FAR),
        ("RAY_WIDTH", RAY_WIDTH),
        ("RAY_LEAST", RAY_LEAST),
        ("RAY_LIGHT", RAY_LIGHT),
        ("NECK", (NECK / GLOW_LONG) as f32),
        ("NECK_REACH", NECK_REACH),
        ("NECK_LIGHT", NECK_LIGHT),
        ("COOL", (COOL_LONG / GLOW_LONG) as f32),
        ("COOL_NEAR", COOL_NEAR),
        ("COOL_FAR", COOL_FAR),
        ("COOL_LIGHT", COOL_LIGHT),
        ("COOL_DROP", COOL_DROP),
        ("TURNS", TURNS),
        ("HELIX_RADIUS", HELIX_RADIUS),
        ("DEPTH_LIGHT", DEPTH_LIGHT),
        ("DEPTH_WIDTH", DEPTH_WIDTH),
        ("TAU", TAU),
    ];
    let mut s: String = (f.iter())
        .map(|(n, v)| format!("const COMET_{n}: f32 = {v:?};\n"))
        .collect();
    s += &format!("const COMET_POINTS: u32 = {POINTS}u;\n");
    s += &format!("const COMET_SEARCH: u32 = {SEARCH}u;\n");
    s += &format!("const COMET_WINDOW: i32 = {WINDOW};\n");
    s += &format!("const COMET_RAY_COUNT: u32 = {}u;\n", RAYS.len());
    s += &format!("const COMET_RAYS = {};\n", list(&RAYS));
    s += &format!("const COMET_RAY_STRONG = {};\n", list(&ray_strengths()));
    s + include_str!("comet.wgsl")
}

/// The arrow's places lately: when (the song's time on the lane) and how
/// far down.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Comet {
    path: VecDeque<(f64, f32)>,
    /// The heavy path, at each moment of [`PATH_STEP`] the path reaches
    /// back to (oldest first).
    heavy: VecDeque<Heavy>,
    /// How far it has grown (0 to 1, eased toward the rung's).
    grow: f32,
    /// How much it twists (0 to 1, eased toward the rung's).
    twist: f32,
}

/// The tail's heavy path at the `n`th moment of [`PATH_STEP`]: a spring
/// pulled after the voice ([`SWING`], [`DAMPING`]), so where the voice
/// jumps the tail swings after it in a curve, a little past and back,
/// never in a corner. How far down it is, and how fast it moves (pixels a
/// second).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Heavy {
    n: i64,
    y: f32,
    v: f32,
}

impl Heavy {
    /// A moment on, pulled towards `to` (as the voice was then).
    fn next(self, to: f32) -> Heavy {
        let dt = (PATH_STEP / f64::from(SPRING_STEPS)) as f32;
        let (mut y, mut v) = (self.y, self.v);
        for _ in 0..SPRING_STEPS {
            v += (SWING * SWING * (to - y) - 2.0 * DAMPING * SWING * v) * dt;
            y += v * dt;
        }
        Heavy {
            n: self.n + 1,
            y,
            v,
        }
    }

    /// Its moment, seconds of the song.
    fn at(self) -> f64 {
        self.n as f64 * PATH_STEP
    }
}

/// A piece of the tail as it is drawn: its middle, half its size, how
/// round its corners are (a share of its smaller half), how much of it
/// shows, whether it burns (how much: 0 for none) and its number.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Crumb {
    at: (f32, f32),
    half: (f32, f32),
    round: f32,
    shown: f32,
    burn: f32,
    number: u32,
}

/// How the tail is drawn: its clay's colour, how much of it shows, the
/// pills' height and the pixels a point.
#[derive(Clone, Copy, Debug)]
pub(super) struct Look {
    /// Its clay's colour: the bead's.
    pub color: Color,
    /// How much of it shows (0 to 1): as much as the bead.
    pub shown: f32,
    /// A pill's height, pixels.
    pub pill: f32,
    /// Pixels a point.
    pub unit: f32,
}

impl Comet {
    /// It moved `by` pixels down with the lane (Inspect opening or closing):
    /// every place it keeps of the arrow as far.
    pub(super) fn lower(&mut self, by: f32) {
        self.path.iter_mut().for_each(|p| p.1 += by);
        self.heavy.iter_mut().for_each(|h| h.y += by);
    }

    /// The arrow at `at` (when, how far down; none: not shown, the tail
    /// gone), the multiplier at `rung`: the tail's size and twist eased
    /// toward the rung's over the song's time since its last place.
    pub fn step(&mut self, at: Option<(f64, f32)>, rung: Option<Tier>) {
        let Some((now, y)) = at else {
            self.path.clear();
            self.heavy.clear();
            return;
        };
        let dt = (self.path.back()).map_or(0.0, |&(t, _)| (now - t).clamp(0.0, EASE_STEP_MOST));
        let k = (1.0 - (-dt / EASE).exp()) as f32;
        let (grow, twist) = reach(rung);
        self.grow += (grow - self.grow) * k;
        self.twist += (twist - self.twist) * k;
        // A jump back (a seek): a tail afresh.
        if self.path.back().is_some_and(|&(t, _)| t > now) {
            self.path.clear();
            self.heavy.clear();
        }
        // The clock holding still (paused): the same place moved, not one
        // more, so the path never grows while time stands.
        match self.path.back_mut() {
            Some(last) if last.0 == now => last.1 = y,
            _ => self.path.push_back((now, y)),
        }
        while self.path.front().is_some_and(|&(t, _)| now - t > LONG) {
            self.path.pop_front();
        }
        self.follow(now);
    }

    /// The heavy path on to the last moment of [`PATH_STEP`] by `now`, each
    /// moment pulled towards where the voice was then; from rest where the
    /// path starts. None older than the path.
    fn follow(&mut self, now: f64) {
        let last = (now / PATH_STEP).floor() as i64;
        if self.heavy.is_empty() {
            let Some(&(first, _)) = self.path.front() else {
                return;
            };
            let n = (first / PATH_STEP).ceil() as i64;
            if let Some(y) = (n <= last)
                .then(|| self.y_at(n as f64 * PATH_STEP))
                .flatten()
            {
                self.heavy.push_back(Heavy { n, y, v: 0.0 });
            }
        }
        while let Some(&h) = self.heavy.back().filter(|h| h.n < last) {
            let Some(to) = self.y_at((h.n + 1) as f64 * PATH_STEP) else {
                break;
            };
            self.heavy.push_back(h.next(to));
        }
        while self.heavy.front().is_some_and(|h| now - h.at() > LONG) {
            self.heavy.pop_front();
        }
    }

    /// The heavy path at `t` (the song's time), between its moments, held
    /// past its last; none before its first.
    fn heavy_at(&self, t: f64) -> Option<Heavy> {
        let i = self.heavy.partition_point(|h| h.at() < t);
        let Some(&b) = self.heavy.get(i) else {
            return self.heavy.back().copied();
        };
        let Some(&a) = i.checked_sub(1).and_then(|k| self.heavy.get(k)) else {
            return (b.at() - t < 1e-9).then_some(b);
        };
        let f = ((t - a.at()) / PATH_STEP) as f32;
        Some(Heavy {
            n: a.n,
            y: a.y + (b.y - a.y) * f,
            v: a.v + (b.v - a.v) * f,
        })
    }

    /// Where the tail is down at `t`, at `now` (the head's time): the heavy
    /// path, bent towards the bead over the last [`BEND`] (all the way at
    /// the head); the voice's own path where the heavy one does not reach.
    fn tail_y(&self, t: f64, now: f64) -> Option<f32> {
        let (Some(h), Some(&(_, y_now)), Some(end)) =
            (self.heavy_at(t), self.path.back(), self.heavy_at(now))
        else {
            return self.y_at(t);
        };
        let pull = 1.0 - smoothstep(0.0, BEND as f32, (now - t) as f32);
        Some(h.y + (y_now - end.y) * pull)
    }

    /// How far a piece broken off at `born` has gone on the way the tail
    /// swung then, `age` seconds on, the pills `p` high: on as the swing
    /// was, slowing over [`FLING`], never past [`FLING_MOST`].
    fn flung(&self, born: f64, age: f64, p: f32) -> f32 {
        let swung = self.heavy_at(born).map_or(0.0, |h| h.v);
        let gone = swung * FLING * (1.0 - (-(age as f32) / FLING).exp());
        gone.clamp(-FLING_MOST * p, FLING_MOST * p)
    }

    /// How many times as long and as wide as at no rung it is now.
    fn size(&self) -> (f32, f32) {
        (
            1.0 + (LENGTH_TOP - 1.0) * self.grow,
            1.0 + (WIDTH_TOP - 1.0) * self.grow,
        )
    }

    /// How far back its glow reaches now, seconds of the path.
    fn glow_long(&self) -> f64 {
        GLOW_LONG * f64::from(self.size().0)
    }

    /// Where it was down at `t` (the song's time), between its places;
    /// none before its first.
    fn y_at(&self, t: f64) -> Option<f32> {
        let i = self.path.partition_point(|&(at, _)| at < t);
        let b = *self.path.get(i)?;
        let Some(&a) = i.checked_sub(1).and_then(|k| self.path.get(k)) else {
            return (b.0 - t < 1e-9).then_some(b.1);
        };
        let f = ((t - a.0) / (b.0 - a.0).max(1e-9)) as f32;
        Some(a.1 + (b.1 - a.1) * f)
    }

    /// The light into `out` on `lane`, drawn as `look` says: one quad over
    /// the whole fan, its path laid into `paths` (oldest first, at the
    /// moments of [`PATH_STEP`] it reaches back to, then the head); none
    /// while the path has less than a segment.
    fn light(&self, out: &mut Vec<Instance>, paths: &mut Vec<[f32; 4]>, lane: &Lane, look: &Look) {
        let Some(&(now, y_now)) = self.path.back() else {
            return;
        };
        if look.shown <= 0.0 {
            return;
        }
        let p = lane.pill;
        let (lengthen, widen) = self.size();
        let glow_long = self.glow_long();
        let first = paths.len();
        let last = (now / PATH_STEP).floor() as i64;
        let back = (glow_long / PATH_STEP).ceil() as i64;
        let (mut top, mut bottom) = (y_now, y_now);
        for n in (last - back).max(0)..=last {
            let t = n as f64 * PATH_STEP;
            let s = ((now - t) / glow_long) as f32;
            if !(0.0..1.0).contains(&s) || now - t < HEAD_APART {
                continue;
            }
            let Some(y) = self.tail_y(t, now) else {
                continue;
            };
            (top, bottom) = (top.min(y), bottom.max(y));
            paths.push([lane.x(t), y, s, 0.0]);
        }
        let head = lane.x(now);
        paths.push([head, y_now, 0.0, 0.0]);
        let count = paths.len() - first;
        if count < 2 {
            paths.truncate(first);
            return;
        }
        // Its box: from the oldest point (none of it before the song's
        // start) to the neck round the head, as wide as the fan and the
        // cool tail reach.
        let wide = p * FAN_FAR * SPREAD * widen;
        let ahead = p * NECK_REACH.max(FAN_NEAR * SPREAD * widen).max(COOL_NEAR);
        let (tail, front) = (paths[first][0], lane.on(head, ahead));
        let quad = [
            tail.min(front),
            top - wide,
            tail.max(front),
            (bottom + wide).max(y_now + p * (COOL_DROP + COOL_FAR)),
        ];
        let color = look.color;
        let cream: Rgb = std::array::from_fn(|k| {
            let bead = [color.r, color.g, color.b][k];
            GLOW_CREAM[k] + (bead - GLOW_CREAM[k]) * GLOW_TINT
        });
        let length = lane.moved(glow_long);
        let numbers = [first as f32, count as f32, p, length];
        // How far back the tail reaches yet (a share of its full length,
        // 1 once grown): a young tail fades out at its own oldest point,
        // never cut off where its path begins.
        let since = self.path.front().map_or(0.0, |&(t, _)| now - t);
        let young = (since / glow_long).clamp(0.0, 1.0) as f32;
        // The twist turns with the song's time (paused, it stands).
        let spin = spin(now);
        out.push(
            Instance::of(Shape::Comet, quad, numbers)
                .colors(rgba(cream, look.shown), rgba(COOL, 0.0))
                .uv([head, y_now, mirrored(lane), young])
                .strain([widen, lengthen, self.twist, spin]),
        );
    }

    /// The warm fan's half width `s` of the way to its far end, for pills
    /// `p` high, as wide as it has grown.
    fn fan(&self, s: f32, p: f32) -> f32 {
        p * self.size().1 * (FAN_NEAR + (FAN_FAR - FAN_NEAR) * s.clamp(0.0, 1.0))
    }

    /// Piece `n` (broken off on the `n`th step of [`GAP`] of the song) at
    /// `now` on `lane`, the pills `p` high, in a twisted streak; none
    /// where it never breaks off, has not yet or is gone, or the path does
    /// not reach back to it.
    fn crumb(&self, n: i64, now: f64, (lane, p): (&Lane, f32)) -> Option<Crumb> {
        let seed = u32::try_from(n).ok()?;
        let r = |k: u32| rand(0x7a11, seed, k);
        // Clusters and gaps: a slow lump over the moments says how many
        // are skipped here.
        let k = n as f64 / CLUSTER;
        let (i, f) = (k.floor(), (k - k.floor()) as f32);
        let lump = |m: f64| rand(0x6c05, m as i64 as u32, 0);
        let gap = lump(i) + (lump(i + 1.0) - lump(i)) * smoothstep(0.0, 1.0, f);
        if r(0) < SKIP + CLUSTER_SKIP * gap {
            return None;
        }
        let born = (n as f64 + JITTER * f64::from(r(1))) * GAP;
        // Most go soon (by the head), a few last to the fan's end.
        let life = PIECE_LIFE * f64::from(0.15 + 0.85 * r(2) * r(2) * r(2));
        let age = now - born;
        if !(0.0..life).contains(&age) {
            return None;
        }
        let f = (age / life) as f32;
        // Where it came off (just behind the head, where the voice was),
        // carried back since, slower than the lane.
        let from = born - BREAK * f64::from(r(3) * r(3));
        let y_from = self.y_at(from)?;
        let x = lane.on(lane.x(from), lane.moved(age) * (1.0 - CARRY));
        // Along the path the voice took where it is now; the fan wider the
        // further back, each piece its own way across it.
        let behind = lane.behind_by(x).max(0.0);
        let y_path = self.tail_y(now - lane.took(behind), now);
        let flung = self.flung(born, age, p) * (FLING_LEAST + (1.0 - FLING_LEAST) * r(11));
        // In one of the streaks, straying a little from it.
        let s = behind / lane.moved(self.glow_long());
        let k = (r(4) * RAYS.len() as f32) as usize % RAYS.len();
        let (ray, _, _) = streak(k, s.clamp(0.0, 1.0), spin(now), self.twist);
        let across = (ray + STRAY * (r(5) - 0.5)) * self.fan(s, p);
        let at = (x, y_path.unwrap_or(y_from) + across + flung);
        // Smaller and fainter the further back, and the older.
        let far = (behind / lane.moved(FAN_LONG)).min(1.0);
        let burn = if r(6) < BURN { 1.0 - f } else { 0.0 };
        let shrink = if burn > 0.0 { BURN_SHRINK } else { 0.9 };
        let big = r(7);
        let size = p * BEAD * (PIECE_LEAST + PIECE_MORE * big * big * big);
        let size = size * (1.0 - PIECE_BACK * far) * (1.0 - f).powf(shrink);
        let squash = (r(8) - 0.5) * 0.6;
        let (least, most) = PIECE_SHOWS;
        let shows = least + (most - least) * r(9);
        Some(Crumb {
            at,
            half: (size * (1.0 + squash), size * (1.0 - 0.6 * squash)),
            round: 0.7 + 0.3 * r(10),
            shown: shows * (1.0 - f).powf(1.3) * (1.0 - 0.5 * far),
            burn,
            number: seed % NUMBERS,
        })
    }

    /// The tail into `out` on `lane`, drawn as `look` says: its light (its
    /// path laid into `paths`, the frame's), then the pieces breaking off
    /// in it.
    pub(super) fn draw(
        &self,
        out: &mut Vec<Instance>,
        paths: &mut Vec<[f32; 4]>,
        lane: &Lane,
        look: &Look,
    ) {
        let Some(&(now, _)) = self.path.back() else {
            return;
        };
        let (p, unit) = (look.pill, look.unit);
        self.light(out, paths, lane, look);
        let tone = crate::gui::style::mix(look.color, Color::WHITE, PIECE_LIGHTER);
        let last = (now / GAP).floor() as i64;
        // Oldest first: the newest, biggest, over them, by the bead.
        for n in (last - (PIECE_LIFE / GAP).ceil() as i64 - 1).max(0)..=last {
            let Some(c) = self.crumb(n, now, (lane, p)) else {
                continue;
            };
            if c.half.0 < 0.25 || c.half.1 < 0.25 {
                continue;
            }
            let corner = c.round * c.half.0.min(c.half.1) / unit;
            let mut clay = Clay::new(made::rect(c.at, c.half, unit), corner, tone)
                .bead()
                .height(PIECE_HEIGHT)
                .emit(PIECE_EMIT)
                .seed(role::TAIL + c.number)
                .shade_in(Color::BLACK);
            if c.burn > 0.0 {
                let ember = crate::gui::style::mix(tone, EMBER, EMBER_SHARE);
                clay = Clay::new(made::rect(c.at, c.half, unit), corner, ember)
                    .bead()
                    .height(PIECE_HEIGHT)
                    .emit(BURN_EMIT)
                    .glow(Color { a: c.burn, ..EMBER })
                    .seed(role::TAIL + c.number)
                    .shade_in(Color::BLACK);
            }
            out.push(made::instance(
                &clay.piece().faded(look.shown * c.shown),
                unit,
            ));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::super::gpu::Group;
    use super::*;

    /// The tail keeps the arrow's last places, no older than its length,
    /// and starts afresh after a jump back or when the arrow goes; a clock
    /// holding still moves the last place, adds none.
    #[test]
    fn the_tail_follows_the_arrow_back_its_length() {
        let mut c = Comet::default();
        for k in 0..60 {
            c.step(Some((f64::from(k) / 60.0, k as f32)), None);
        }
        let first = c.path.front().unwrap().0;
        assert!((59.0 / 60.0 - first) <= LONG + 1e-9, "{first}");
        assert_eq!(c.path.back(), Some(&(59.0 / 60.0, 59.0)));
        let n = c.path.len();
        c.step(Some((59.0 / 60.0, 3.0)), None);
        assert_eq!(
            (c.path.len(), c.path.back()),
            (n, Some(&(59.0 / 60.0, 3.0)))
        );
        c.step(Some((0.2, 1.0)), None);
        assert_eq!(c.path.len(), 1);
        c.step(None, None);
        assert!(c.path.is_empty());
    }

    /// A lane 30 pixels a pill, its playhead at 300, 200 pixels a second,
    /// at `until`.
    fn lane(until: f64) -> Lane {
        Lane {
            head: 300.0,
            map: crate::gui::stage::LaneMap::steady(200.0),
            band: (0.0, 400.0),
            foot: 0.0,
            down: 0.0,
            pill: 30.0,
            now: until,
            dir: 1.0,
            back: 300.0,
        }
    }

    /// The arrow on [`lane`] from the song's start at `fps` frames a
    /// second up to `until`, `y` down at each moment, its tail drawn then:
    /// its instances and the paths it laid.
    fn traced(until: f64, fps: f64, y: impl Fn(f64) -> f32) -> (Vec<Instance>, Vec<[f32; 4]>) {
        traced_at(until, fps, y, None)
    }

    /// [`traced`], the multiplier at `rung` all along.
    fn traced_at(
        until: f64,
        fps: f64,
        y: impl Fn(f64) -> f32,
        rung: Option<Tier>,
    ) -> (Vec<Instance>, Vec<[f32; 4]>) {
        let mut c = Comet::default();
        let mut k = 0;
        while f64::from(k) / fps <= until + 1e-9 {
            let t = f64::from(k) / fps;
            c.step(Some((t, y(t))), rung);
            k += 1;
        }
        let (mut out, mut paths) = (Vec::new(), vec![[0.0; 4]; 3]);
        let look = Look {
            color: Color::WHITE,
            shown: 1.0,
            pill: 30.0,
            unit: 1.0,
        };
        c.draw(&mut out, &mut paths, &lane(until), &look);
        (out, paths)
    }

    /// [`traced`]'s instances.
    fn drawn(until: f64, fps: f64, y: impl Fn(f64) -> f32) -> Vec<Instance> {
        traced(until, fps, y).0
    }

    /// At 100 down for half a second, then at 200.
    fn jump(t: f64) -> f32 {
        if t < 0.5 {
            100.0
        } else {
            200.0
        }
    }

    /// On a lane running right to left the tail streams behind the bead
    /// the other way: its path falling across from its oldest point (on
    /// the right) to the head, its box from just past the head to that
    /// point, the shader told it runs mirrored, its pieces right of the
    /// playhead.
    #[test]
    fn on_a_mirrored_lane_the_tail_streams_to_the_right() {
        let mirrored = Lane {
            head: 1300.0,
            dir: -1.0,
            ..lane(0.95)
        };
        let mut c = Comet::default();
        for k in 0..=114 {
            let t = f64::from(k) / 120.0;
            c.step(Some((t, jump(t))), None);
        }
        let (mut out, mut paths) = (Vec::new(), Vec::new());
        let look = Look {
            color: Color::WHITE,
            shown: 1.0,
            pill: 30.0,
            unit: 1.0,
        };
        c.draw(&mut out, &mut paths, &mirrored, &look);
        let fan = out.iter().find(|i| is_glow(i)).expect("its light");
        let line = &paths[fan.shape[0] as usize..];
        assert!(line.windows(2).all(|w| w[1][0] < w[0][0]), "falling across");
        assert_eq!(line[line.len() - 1][0], mirrored.head);
        assert!(line[0][0] > mirrored.head + 100.0, "back on the right");
        assert_eq!(fan.uv[2], 1.0);
        assert!(fan.quad[0] < mirrored.head && fan.quad[2] == line[0][0]);
        let pieces: Vec<f32> = (0..2000)
            .filter_map(|n| c.crumb(n, 0.95, (&mirrored, 30.0)))
            .map(|p| p.at.0)
            .collect();
        assert!(!pieces.is_empty() && pieces.iter().all(|&x| x >= mirrored.head - 1e-3));
    }

    /// The light is one draw: a single quad of its own kind (its own    /// pipeline) over the whole fan, light only (its shader adds, covers
    /// nothing), its path laid after what was in the paths already: a
    /// bounded polyline running left to right, oldest first, along the
    /// path the voice took (where it was before the jump, where it went
    /// after), back [`GLOW_LONG`] at points [`PATH_STEP`] apart, the head
    /// last.
    #[test]
    fn the_light_is_one_quad_over_a_polyline_of_the_path() {
        let (out, paths) = traced(0.95, 120.0, jump);
        let light: Vec<&Instance> = out.iter().filter(|i| is_glow(i)).collect();
        assert_eq!(light.len(), 1);
        let fan = light[0];
        assert_eq!(Group::of(fan), Group::Comet);
        let src = wgsl();
        assert!(src.contains("return vec4<f32>(light * shown, 0.0);"));
        assert!(!src.contains("while"));
        let (first, n) = (fan.shape[0] as usize, fan.shape[1] as usize);
        assert_eq!((first, first + n), (3, paths.len()));
        assert!(n <= POINTS && n >= (GLOW_LONG / PATH_STEP) as usize, "{n}");
        let line = &paths[first..];
        assert!(line
            .windows(2)
            .all(|w| w[1][0] > w[0][0] && w[1][2] < w[0][2]));
        let lane = lane(0.95);
        assert_eq!(line[n - 1], [lane.x(0.95), 200.0, 0.0, 0.0]);
        for w in line.windows(2) {
            assert!((w[0][2] - w[1][2] - (PATH_STEP / GLOW_LONG) as f32).abs() < 0.03);
        }
        // Where it was before the jump; swung after it in a curve (no step
        // between two points), a little past, settled near it later.
        for q in line {
            if q[0] < lane.x(0.49) {
                assert_eq!(q[1], 100.0);
            } else if q[0] > lane.x(0.85) {
                assert!((q[1] - 200.0).abs() < 8.0, "{q:?}");
            }
        }
        assert!(line.windows(2).all(|w| (w[1][1] - w[0][1]).abs() < 25.0));
        assert!(line.iter().any(|q| q[1] > 202.0), "a little past");
        assert!(line.iter().all(|q| q[1] < 220.0), "only a little");
        // Its box holds the fan at its widest either side of the path and
        // the cool tail below; from the oldest point to past the head.
        let wide = lane.pill * FAN_FAR;
        assert!(fan.quad[1] <= 100.0 - wide && fan.quad[3] >= 200.0 + wide);
        assert_eq!(fan.quad[0], line[0][0]);
        assert!(fan.quad[2] > lane.x(0.95));
        assert_eq!(fan.uv[..2], [lane.x(0.95), 200.0]);
        // Paused: the same frame again adds no points.
        let mut c = Comet::default();
        for k in 0..=42 {
            c.step(Some((f64::from(k) / 60.0, 150.0)), None);
        }
        let look = Look {
            color: Color::WHITE,
            shown: 1.0,
            pill: 30.0,
            unit: 1.0,
        };
        let mut counts = Vec::new();
        for _ in 0..3 {
            c.step(Some((0.7, 150.0)), None);
            let (mut out, mut paths) = (Vec::new(), Vec::new());
            c.draw(&mut out, &mut paths, &lane, &look);
            counts.push(paths.len());
        }
        assert!(counts.windows(2).all(|w| w[0] == w[1]), "{counts:?}");
    }

    /// On a lane slowing down after a dense stretch, the path keeps to the
    /// lane's map: each point where the map puts its moment, the head (the
    /// bead) at the playhead, the fan as long as the lane ran over it.
    #[test]
    fn the_path_keeps_to_the_lane_s_map() {
        let now = 0.95;
        let lane = Lane {
            map: crate::gui::stage::LaneMap::new(200.0, &[(0.5, 0.7, 1500.0)]),
            ..lane(now)
        };
        let mut c = Comet::default();
        for k in 0..=114 {
            c.step(Some((f64::from(k) / 120.0, 150.0)), None);
        }
        let look = Look {
            color: Color::WHITE,
            shown: 1.0,
            pill: 30.0,
            unit: 1.0,
        };
        let (mut out, mut paths) = (Vec::new(), Vec::new());
        c.draw(&mut out, &mut paths, &lane, &look);
        assert!(paths.len() > 2);
        assert_eq!(paths[paths.len() - 1][0], lane.head);
        for q in &paths {
            let t = now - f64::from(q[2]) * GLOW_LONG;
            assert!((q[0] - lane.x(t)).abs() < 0.05, "{q:?}");
        }
        let fan = out.iter().find(|i| is_glow(i)).expect("its light");
        assert_eq!(fan.shape[3], lane.moved(GLOW_LONG));
    }

    /// The streaks' strengths are uneven, and the shader's numbers are
    /// this file's.
    #[test]
    fn the_streaks_are_uneven() {
        let strong = ray_strengths();
        let (least, most) = strong
            .iter()
            .fold((1.0f32, 0.0f32), |(a, b), &s| (a.min(s), b.max(s)));
        assert!(
            least >= 0.4 && most <= 1.0 && most - least > 0.2,
            "{strong:?}"
        );
        let src = wgsl();
        assert!(src.contains(&format!("const COMET_FAN_FAR: f32 = {FAN_FAR:?};")));
        assert!(src.contains(&format!("const COMET_POINTS: u32 = {POINTS}u;")));
    }

    /// Pieces break off the head and stream back in a fan: each smaller
    /// than the bead and see-through in part; many by the head, sparser,
    /// smaller, fainter and spread wider further back; real gaps between
    /// them; some burning.
    #[test]
    fn pieces_stream_back_in_a_widening_broken_fan() {
        let lane = lane(0.7);
        let (mut near, mut far) = (Vec::new(), Vec::new());
        let mut burning = 0;
        let middle = lane.head - lane.moved(FAN_LONG) / 2.0;
        for k in 0..30 {
            let now = 0.6 + f64::from(k) / 60.0;
            for i in drawn(now, 60.0, |_| 150.0).iter().filter(|i| is_crumb(i)) {
                assert!(i.shape[2] < lane.pill * BEAD * 0.6, "{:?}", i.shape);
                assert!(i.color[3] < 1.0, "see-through");
                burning += usize::from(i.color2[3] > 0.0);
                if i.shape[0] >= middle {
                    near.push(*i);
                } else {
                    far.push(*i);
                }
            }
        }
        assert!(burning > 0);
        assert!(
            2 * near.len() >= 3 * far.len(),
            "{} {}",
            near.len(),
            far.len()
        );
        let mean = |v: &[Instance], f: &dyn Fn(&Instance) -> f32| {
            v.iter().map(f).sum::<f32>() / v.len() as f32
        };
        let spread = |i: &Instance| (i.shape[1] - 150.0).abs();
        assert!(mean(&far, &spread) > mean(&near, &spread));
        assert!(mean(&far, &|i| i.shape[2]) < mean(&near, &|i| i.shape[2]));
        assert!(mean(&far, &|i| i.color[3]) < mean(&near, &|i| i.color[3]));
        // Gaps: across one frame, some far wider than the usual.
        let out = drawn(0.7, 60.0, |_| 150.0);
        let mut xs: Vec<f32> = out
            .iter()
            .filter(|i| is_crumb(i))
            .map(|i| i.shape[0])
            .collect();
        xs.sort_by(f32::total_cmp);
        let gaps: Vec<f32> = xs.windows(2).map(|w| w[1] - w[0]).collect();
        let typical = gaps.iter().sum::<f32>() / gaps.len() as f32;
        assert!(gaps.iter().any(|&g| g > 3.0 * typical), "{gaps:?}");
    }

    /// Just after a jump the tail runs from the bead (at the new place)
    /// back in a curve to where the voice was, the heavy path barely moved
    /// yet; pieces broken off as it swings are flung on the jump's way.
    #[test]
    fn a_jump_swings_the_tail_after_the_bead() {
        let (_, paths) = traced(0.53, 120.0, jump);
        let line = &paths[3..];
        let head = line[line.len() - 1];
        assert_eq!(head[1], 200.0);
        let lane = lane(0.53);
        let before = line.iter().filter(|q| q[0] < lane.x(0.53 - BEND));
        assert!(before.clone().count() > 5 && before.clone().all(|q| q[1] == 100.0));
        // From there to the bead: bent up to it in a curve, never a corner.
        let between: Vec<f32> = (line.iter())
            .filter(|q| q[0] > lane.x(0.53 - BEND))
            .map(|q| q[1])
            .collect();
        assert!(between.windows(2).all(|w| w[1] >= w[0]), "{between:?}");
        assert!(between.iter().any(|&y| y > 110.0 && y < 190.0));
        // A piece broken off as it swung down goes on down a while, as far
        // as its most; one broken off at rest stays.
        let mut c = Comet::default();
        for k in 0..=96 {
            let t = f64::from(k) / 120.0;
            c.step(Some((t, jump(t))), None);
        }
        assert_eq!(c.flung(0.3, 0.2, 30.0), 0.0);
        let (soon, later) = (c.flung(0.55, 0.05, 30.0), c.flung(0.55, 0.3, 30.0));
        assert!(soon > 2.0 && later > soon, "{soon} {later}");
        assert!(c.flung(0.55, 10.0, 30.0) <= FLING_MOST * 30.0);
    }

    /// A piece shrinks and fades as it ages, keeping its hand.
    #[test]
    fn a_crumb_shrinks_and_fades_as_it_ages() {
        let mut c = Comet::default();
        for k in 0..=120 {
            c.step(Some((f64::from(k) / 120.0, 100.0)), None);
        }
        let lane = lane(1.0);
        let at = |now: f64, n: i64| c.crumb(n, now, (&lane, 30.0));
        let mut seen = 0;
        let alive = ((0.9 - PIECE_LIFE) / GAP) as i64..(0.9 / GAP) as i64 + 1;
        for n in alive {
            let (Some(a), Some(b)) = (at(0.9, n), at(0.95, n)) else {
                continue;
            };
            seen += 1;
            assert!(b.half.0 < a.half.0 && b.half.1 < a.half.1, "{n}");
            assert!(b.shown < a.shown, "{n}");
            assert_eq!(a.number, b.number);
        }
        assert!(seen >= 3, "{seen}");
    }

    /// The same tail at the same moment at 60 frames a second and at 144:
    /// the same light over the same polyline and the same pieces, of the
    /// same sizes and hands, in the same places.
    #[test]
    fn the_tail_is_the_same_at_any_frame_rate() {
        let ((a, pa), (b, pb)) = (
            traced(0.75, 60.0, |_| 150.0),
            traced(0.75, 144.0, |_| 150.0),
        );
        assert_eq!(pa.len(), pb.len());
        for (p, q) in pa.iter().zip(&pb) {
            assert!(p.iter().zip(q).all(|(p, q)| (p - q).abs() < 1e-4));
        }
        assert!(
            a.len() >= 8 && a.len() == b.len(),
            "{} {}",
            a.len(),
            b.len()
        );
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.params, y.params);
            assert!(x
                .shape
                .iter()
                .zip(&y.shape)
                .all(|(p, q)| (p - q).abs() < 1e-3));
            assert!(x
                .color2
                .iter()
                .zip(&y.color2)
                .all(|(p, q)| (p - q).abs() < 1e-4));
        }
    }

    /// The tail's light at `rung` after singing there long enough to
    /// settle, and how many points its path has.
    fn settled(rung: Option<Tier>) -> (Instance, usize) {
        let (out, paths) = traced_at(1.9, 60.0, |_| 150.0, rung);
        let fan = *out.iter().find(|i| is_glow(i)).unwrap();
        (fan, paths.len() - 3)
    }

    /// The higher the rung, the longer and the wider the tail: today's at
    /// none, about twice as long and 1.6 times as wide at the top; its
    /// path holds enough points for the longest.
    #[test]
    fn the_tail_grows_with_the_rung() {
        let rungs = std::iter::once(None).chain(Tier::ALL.map(Some));
        let seen: Vec<(Instance, usize)> = rungs.map(settled).collect();
        for w in seen.windows(2) {
            let ((a, na), (b, nb)) = (&w[0], &w[1]);
            assert!(b.strain[0] > a.strain[0] && b.strain[1] > a.strain[1]);
            assert!(b.shape[3] > a.shape[3] && nb > na, "{na} {nb}");
            assert!(b.quad[3] - b.quad[1] > a.quad[3] - a.quad[1]);
        }
        let (none, top) = (&seen[0].0, &seen[Tier::COUNT].0);
        assert_eq!(none.strain[..3], [1.0, 1.0, 0.0]);
        assert!((top.strain[0] - WIDTH_TOP).abs() < 0.01, "{:?}", top.strain);
        assert!(
            (top.strain[1] - LENGTH_TOP).abs() < 0.01,
            "{:?}",
            top.strain
        );
        let longest = seen[Tier::COUNT].1;
        assert!(
            longest <= POINTS && longest as f64 >= 1.55 / PATH_STEP,
            "{longest}"
        );
    }

    /// The size and the twist ease toward the rung's, there and back,
    /// never a jump between frames: most of the way in half a second.
    #[test]
    fn the_tail_eases_to_its_rung_and_back() {
        let fps = 144.0;
        let rung = |t: f64| (0.5..1.5).contains(&t).then_some(Tier::TOP);
        let mut c = Comet::default();
        let mut was = (0.0, 0.0);
        let most = (1.0 / fps / EASE) as f32 + 1e-4;
        let mut at = Vec::new();
        for k in 0..(2.5 * fps) as i32 {
            let t = f64::from(k) / fps;
            c.step(Some((t, 150.0)), rung(t));
            assert!((c.grow - was.0).abs() <= most && (c.twist - was.1).abs() <= most);
            was = (c.grow, c.twist);
            at.push((t, c.grow, c.twist));
        }
        let when = |t: f64| *at.iter().find(|a| a.0 >= t).unwrap();
        assert!(when(0.49).1 == 0.0 && when(1.0).1 > 0.95 && when(1.0).2 > 0.95);
        assert!(when(2.0).1 < 0.05 && when(2.0).2 < 0.05);
        // Below the top rung, it grows but never twists.
        let mut c = Comet::default();
        for k in 0..120 {
            c.step(Some((f64::from(k) / 60.0, 150.0)), Some(Tier::ALL[3]));
        }
        assert!(c.grow > 0.5 && c.twist == 0.0);
        assert_eq!(settled(Some(Tier::ALL[3])).0.strain[2], 0.0);
    }

    /// Streak `k` twisted by `w` and `spin`, sampled down the
    /// tail.
    fn down(k: usize, w: f32, spin: f32) -> Vec<(f32, f32, f32)> {
        (0..=SAMPLES)
            .map(|i| streak(k, i as f32 / SAMPLES as f32, spin, w))
            .collect()
    }

    /// How many places down the tail the tests look at.
    const SAMPLES: usize = 400;

    /// At the top rung, the twist moves every streak across along the
    /// tail, brighter and thicker in front, dimmer and thinner behind, and
    /// each two cross at least once over its length; untwisted (below the
    /// top) they run straight, where they always were.
    #[test]
    fn at_the_top_the_streaks_twist_and_cross() {
        for spin in [0.0, 1.3, 4.0] {
            let lines: Vec<_> = (0..RAYS.len()).map(|k| down(k, 1.0, spin)).collect();
            for (k, line) in lines.iter().enumerate() {
                let (lo, hi) =
                    (line.iter()).fold((9.0f32, -9.0f32), |(a, b), q| (a.min(q.0), b.max(q.0)));
                assert!(hi - lo > 0.3, "{k}");
                assert!(line.iter().any(|q| q.1 > 1.3 && q.2 > 1.2));
                assert!(line.iter().any(|q| q.1 < 0.7 && q.2 < 0.8));
            }
            for a in 0..RAYS.len() {
                for b in a + 1..RAYS.len() {
                    let side = |i: usize| (lines[a][i].0 - lines[b][i].0).signum();
                    let crossings = (1..=SAMPLES).filter(|&i| side(i) != side(i - 1));
                    assert!(crossings.count() >= 1, "{a} {b}");
                }
            }
            for (k, &ray) in RAYS.iter().enumerate() {
                let straight = down(k, 0.0, spin);
                assert!(straight.iter().all(|q| *q == (ray, 1.0, 1.0)));
            }
        }
    }

    /// The twist turns with the song's time: the same at 60 frames a second
    /// and at 144, standing still while the clock does.
    #[test]
    fn the_twist_turns_with_the_song() {
        let top = Some(Tier::TOP);
        let fan = |fps: f64| {
            let out = traced_at(1.25, fps, |_| 150.0, top).0;
            *out.iter().find(|i| is_glow(i)).unwrap()
        };
        let (a, b) = (fan(60.0), fan(144.0));
        assert!(a
            .strain
            .iter()
            .zip(&b.strain)
            .all(|(p, q)| (p - q).abs() < 1e-3));
        assert!(a.strain[2] > 0.9);
        let mut c = Comet::default();
        let look = Look {
            color: Color::WHITE,
            shown: 1.0,
            pill: 30.0,
            unit: 1.0,
        };
        for k in 0..=60 {
            c.step(Some((f64::from(k) / 60.0, 150.0)), top);
        }
        let mut spins = Vec::new();
        for _ in 0..3 {
            c.step(Some((1.0, 150.0)), top);
            let (mut out, mut paths) = (Vec::new(), Vec::new());
            c.draw(&mut out, &mut paths, &lane(1.0), &look);
            let fan = out.iter().find(|i| is_glow(i)).unwrap();
            spins.push(fan.strain);
        }
        assert!(spins.windows(2).all(|w| w[0] == w[1]), "{spins:?}");
    }

    /// Sung from the song's very start: a tail of its own already (glow
    /// and pieces), none of it from before the start.
    #[test]
    fn the_tail_starts_with_the_song() {
        let out = drawn(0.1, 60.0, |_| 150.0);
        let start = lane(0.1).x(0.0);
        assert!(out.iter().any(is_glow) && out.iter().any(is_crumb));
        assert!(out
            .iter()
            .filter(|i| is_crumb(i))
            .all(|i| i.shape[0] > start - 30.0));
        assert!(out
            .iter()
            .filter(|i| is_glow(i))
            .all(|i| i.quad[0] >= start - 1e-3));
    }
}
