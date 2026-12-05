//! The singer's bead's tail, as a comet's: a strand of its clay pulled
//! back from it along the path the singer took (its places as the lane
//! carries them away, so it curves as the voice went), widest at the bead
//! (a little under its width) and tapering to a point over [`STRAND`] of
//! the path, thinning and fraying in lumps toward its end, as dough pulled
//! off the bead. Its core is lighter and warmer by the head, its rim
//! darker, a shade under it and the bead's glow along its first part,
//! fading back (`bits.wgsl`'s `made_strand`): it reads over a word of any
//! colour. Its middle line goes to the GPU in the frame's path buffer,
//! a point at each fixed moment of the song ([`STEP`]), so its lumps stay
//! where they are as it goes by ([`super::shapes::bits::strand`]).
//!
//! Fine crumbs of its clay peel off its edges and its end: each at a
//! moment of its own (on a grid of [`GAP`], jittered, some skipped), most
//! near the head and the biggest there, a few off its tip, each of a size
//! and a shape of its own, scattering a little outward and back as it
//! goes, shrinking and fading over a life of its own. The bead itself
//! keeps its size ([`super::BEAD`]): the strand and the crumbs come off
//! it, never out of it. All of it is worked out afresh each frame from the
//! path and the song's time, each crumb by its own number: the same at any
//! frame rate. Stardust is sprinkled along it as before (sparks thrown off
//! the singer slowly, [`DUST`] a second, carried away with the lane).

use std::collections::VecDeque;

use iced::Color;

use super::gpu::Shape;
use super::shapes::bits;
use super::shapes::made::{self, role};
use super::{Instance, Lane, BEAD};
use crate::gui::sparks::rand;
use crate::gui::widgets::plate::Clay;

/// How long a trail it keeps: the singer's places this far back.
const LONG: f64 = 0.6;
/// How long a stretch of the path the strand is pulled along, seconds.
pub const STRAND: f64 = 0.5;
const _: () = assert!(STRAND < LONG);
/// How often the strand's middle line has a point, in seconds of the
/// song: at fixed moments, so it is the same at any frame rate.
const STEP: f64 = 1.0 / 120.0;
/// How wide the strand is at the head, a share of the bead's width: a
/// little under it.
pub const WIDE: f32 = 0.9;
/// How it tapers: its width at a share `s` of the way to its tip is
/// `(1 - s)` to this power of its head's.
const TAPER: f32 = 0.55;
/// Where along it (a share of the way to its tip) it starts to fray, and
/// how much of its width a lump takes at most at its tip.
const FRAY_FROM: f32 = 0.4;
const FRAY: f32 = 0.6;
/// How many of its points one lump spans.
const LUMP: f64 = 3.0;
/// How high its clay stands, a share of a button's: lower than the bead.
const STRAND_HEIGHT: f32 = 0.6;
/// How much of its colour's light it gives off from within.
const STRAND_EMIT: f32 = 0.2;
/// How strong its glow is at the head (it fades back along it).
const STRAND_GLOW: f32 = 0.6;

/// How often a crumb may peel off, in seconds of the song.
const GAP: f64 = 1.0 / 360.0;
/// The longest a crumb lasts, seconds: most go much sooner, near the
/// head (the lane carries each away from it as it lasts).
const CRUMB_LIFE: f64 = 0.28;
const _: () = assert!(CRUMB_LIFE <= LONG);
/// How many crumbs have numbers of their own (their hands, by
/// [`role::TAIL`]): more than live at once, so no two alive share a hand.
const NUMBERS: u32 = 128;
const _: () = assert!(NUMBERS as f64 * GAP > CRUMB_LIFE);
/// The share of the grid's moments that peel nothing off: not a dotted
/// line.
const SKIP: f32 = 0.2;
/// How far into its moment a crumb may peel off (a share of [`GAP`]).
const JITTER: f64 = 0.85;
/// The share of crumbs that come off the strand's tip, not its edges.
const OFF_TIP: f32 = 0.1;
/// A crumb's size, a share of the bead's radius: the least, and how much
/// more the biggest (few) are.
const CRUMB_LEAST: f32 = 0.2;
const CRUMB_MORE: f32 = 0.35;
/// How much smaller a crumb is the further back along the strand it peels
/// off (at the tip, a share of its size by the head).
const CRUMB_BACK: f32 = 0.55;
/// How much of the lane's speed a crumb is carried back at once it is
/// off: less than the strand's clay, so it trails the head as it goes,
/// not the lane.
const CARRY: f32 = 0.45;
/// How far a crumb scatters outward and back over its life, a share of
/// a pill's height.
const SCATTER: f32 = 0.7;
const BACK: f32 = 0.5;
/// How much lighter a crumb's clay is than the strand's (a share of the
/// way to white): it shows against the strand it comes off.
const CRUMB_LIGHTER: f32 = 0.3;
/// Stardust off the arrow a second.
pub const DUST: f32 = 90.0;

/// Whether `i` is a crumb of the singer's tail (for the tests), by its
/// shape and its hand's role. A theme's sprayed figure's clay takes its
/// hands from its spray (`fx::crafts`' `hand_of`, up to 60 000): one may
/// fall among the tail's numbers.
pub fn is_crumb(i: &Instance) -> bool {
    let seed = i.params[3] as u32;
    i.is(Shape::Clay) && (role::TAIL..role::TAIL + NUMBERS).contains(&seed)
}

/// Whether `i` is the singer's tail's strand (for the tests).
pub fn is_strand(i: &Instance) -> bool {
    bits::is_strand(i) && bits::seed_of(i) == role::STRAND
}

/// The arrow's places lately: when (the song's time on the lane) and how
/// far down.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Comet {
    path: VecDeque<(f64, f32)>,
}

/// A crumb of the tail as it is drawn: its middle, half its size, how
/// round its corners are (a share of its smaller half), how much of it
/// shows, and its number.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Crumb {
    at: (f32, f32),
    half: (f32, f32),
    round: f32,
    shown: f32,
    number: u32,
}

/// How the tail is drawn: its clay's colour, the glow round it, how much
/// of it shows, the pills' height and the pixels a point.
#[derive(Clone, Copy, Debug)]
pub(super) struct Look {
    /// Its clay's colour: the bead's.
    pub color: Color,
    /// Its glow: the bead's.
    pub glow: Color,
    /// How much of it shows (0 to 1): as much as the bead.
    pub shown: f32,
    /// A pill's height, pixels.
    pub pill: f32,
    /// Pixels a point.
    pub unit: f32,
}

/// `smoothstep` from `a` to `b`.
fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Comet {
    /// The arrow at `at` (when, how far down; none: not shown, the tail
    /// gone).
    pub fn step(&mut self, at: Option<(f64, f32)>) {
        let Some((now, y)) = at else {
            self.path.clear();
            return;
        };
        // A jump back (a seek): a tail afresh.
        if self.path.back().is_some_and(|&(t, _)| t > now) {
            self.path.clear();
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

    /// When the strand's tip is now: [`STRAND`] back, or the path's first
    /// place where it reaches less far (the song's start); none without a
    /// path.
    fn tip(&self) -> Option<(f64, f64)> {
        let (&(first, _), &(now, _)) = (self.path.front()?, self.path.back()?);
        Some(((now - STRAND).max(first), now))
    }

    /// How much of the strand's width is left at `t` (the song's time),
    /// `s` of the way from its head to its tip: past [`FRAY_FROM`] it
    /// frays in lumps fixed to their moment.
    fn frayed(t: f64, s: f32) -> f32 {
        let k = t / (STEP * LUMP);
        let i = k.floor();
        let f = (k - i) as f32;
        let n = i as i64 as u32;
        let lump = |n: u32| rand(0x57a2, n, 0);
        let smooth = f * f * (3.0 - 2.0 * f);
        let v = lump(n) + (lump(n.wrapping_add(1)) - lump(n)) * smooth;
        1.0 - FRAY * ease(FRAY_FROM, 1.0, s) * v
    }

    /// The strand's middle line on `lane` for pills `p` high, oldest first
    /// (sorted across, as the shader looks along it), each point put by
    /// `put`: its place across and down, its share of the way from the
    /// head (0) to the tip (1), and its half width there. Its tip, the
    /// moments of [`STEP`] between, and the head; nothing where the path
    /// is too short for two.
    fn strand(&self, lane: &Lane, p: f32, mut put: impl FnMut([f32; 4])) {
        let Some((tip, now)) = self.tip() else {
            return;
        };
        let long = now - tip;
        if long < STEP / 2.0 {
            return;
        }
        let head = p * BEAD * WIDE;
        let mut at = |t: f64| {
            let Some(y) = self.y_at(t) else {
                return;
            };
            let s = ((now - t) / long).clamp(0.0, 1.0) as f32;
            let r = head * (1.0 - s).powf(TAPER) * Comet::frayed(t, s);
            put([lane.x(t), y, s, r]);
        };
        // Apart by more than this, or two points may fall on one pixel.
        let apart = STEP / 4.0;
        at(tip);
        let first = (tip / STEP).floor() as i64 + 1;
        let last = (now / STEP).ceil() as i64 - 1;
        for n in first..=last {
            let t = n as f64 * STEP;
            if t > tip + apart && t < now - apart {
                at(t);
            }
        }
        at(now);
    }

    /// The strand's half width at `s` of the way to its tip (no fraying),
    /// for pills `p` high.
    fn width_at(s: f32, p: f32) -> f32 {
        p * BEAD * WIDE * (1.0 - s.clamp(0.0, 1.0)).powf(TAPER)
    }

    /// Crumb `n` (peeled off on the `n`th step of [`GAP`] of the song) at
    /// `now` on `lane`, the pills `p` high; none where it never peels off,
    /// has not yet or is gone, or the path does not reach back to it.
    fn crumb(&self, n: i64, now: f64, (lane, p): (&Lane, f32)) -> Option<Crumb> {
        let seed = u32::try_from(n).ok()?;
        let r = |k: u32| rand(0x7a11, seed, k);
        if r(0) < SKIP {
            return None;
        }
        let born = (n as f64 + JITTER * f64::from(r(1))) * GAP;
        // Most go soon (near the head), a few last to the tail's end.
        let life = CRUMB_LIFE * f64::from(0.15 + 0.85 * r(2) * r(2) * r(2));
        let age = now - born;
        if !(0.0..life).contains(&age) {
            return None;
        }
        let f = (age / life) as f32;
        // Where along the strand it peels off as it was then: most near
        // the head, some off its tip; the clay there, where the voice was.
        let along = if r(3) < OFF_TIP { 1.0 } else { r(4).powi(4) };
        let from = born - f64::from(along) * STRAND;
        let y = self.y_at(from)?;
        // Off its edge, one side or the other, square to the path there.
        let dt = STEP;
        let slope = match (self.y_at(from - dt), self.y_at(from + dt)) {
            (Some(a), Some(b)) => (b - a) / (2.0 * dt as f32 * lane.pps).max(1e-3),
            _ => 0.0,
        };
        let norm = 1.0 / (1.0 + slope * slope).sqrt();
        let (nx, ny) = (-slope * norm, norm);
        let side = if r(5) < 0.5 { -1.0 } else { 1.0 };
        let edge = Comet::width_at(along, p) * (0.6 + 0.4 * r(6));
        // Scattering outward and back as it ages.
        let out = edge + p * SCATTER * r(7) * f.powf(0.8);
        let back = p * BACK * r(8) * f;
        // Where it came off as it was then, carried back since.
        let off = lane.x(from) + (age as f32) * lane.pps * (1.0 - CARRY);
        let at = (off + side * nx * out - back, y + side * ny * out);
        // Fine, most small, a few chunks; the biggest by the head; smaller
        // the older, all the way down.
        let big = r(9);
        let head = p * BEAD;
        let size = head * (CRUMB_LEAST + CRUMB_MORE * big * big * big);
        let size = size * (1.0 - CRUMB_BACK * along) * (1.0 - f).powf(0.9);
        let squash = (r(10) - 0.5) * 0.6;
        Some(Crumb {
            at,
            half: (size * (1.0 + squash), size * (1.0 - 0.6 * squash)),
            round: 0.7 + 0.3 * r(11),
            shown: (1.0 - f).powf(1.3),
            number: seed % NUMBERS,
        })
    }

    /// The tail into `out` on `lane`, its strand's middle line into
    /// `paths` (the frame's path buffer): the strand of the bead's clay,
    /// then the crumbs peeling off it, drawn as `look` says.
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
        let first = paths.len();
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        self.strand(lane, p, |q| {
            bounds = [
                bounds[0].min(q[0] - q[3]),
                bounds[1].min(q[1] - q[3]),
                bounds[2].max(q[0] + q[3]),
                bounds[3].max(q[1] + q[3]),
            ];
            paths.push(q);
        });
        let count = paths.len() - first;
        if count >= 2 {
            let c = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0);
            let half = (
                ((bounds[2] - bounds[0]) / 2.0).max(0.5),
                ((bounds[3] - bounds[1]) / 2.0).max(0.5),
            );
            let glow = Color {
                a: STRAND_GLOW,
                ..look.glow
            };
            let clay = made::clay_at(c, half, look.color, unit)
                .height(STRAND_HEIGHT)
                .emit(STRAND_EMIT)
                .glow(glow)
                .seed(role::STRAND);
            let piece = clay.piece().faded(look.shown);
            out.push(bits::strand(&piece, (first, count), unit));
        } else {
            paths.truncate(first);
        }
        let tone = crate::gui::style::mix(look.color, Color::WHITE, CRUMB_LIGHTER);
        let last = (now / GAP).floor() as i64;
        // Oldest first: the newest, biggest, over them, by the bead.
        for n in (last - (CRUMB_LIFE / GAP).ceil() as i64 - 1).max(0)..=last {
            let Some(c) = self.crumb(n, now, (lane, p)) else {
                continue;
            };
            let corner = c.round * c.half.0.min(c.half.1) / unit;
            let crumb = Clay::new(made::rect(c.at, c.half, unit), corner, tone)
                .bead()
                .height(0.45)
                .emit(0.5)
                .seed(role::TAIL + c.number)
                .shade_in(Color::BLACK);
            out.push(made::instance(
                &crumb.piece().faded(look.shown * c.shown),
                unit,
            ));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The tail keeps the arrow's last places, no older than its length,
    /// and starts afresh after a jump back or when the arrow goes.
    #[test]
    fn the_tail_follows_the_arrow_back_its_length() {
        let mut c = Comet::default();
        for k in 0..60 {
            c.step(Some((f64::from(k) / 60.0, k as f32)));
        }
        let first = c.path.front().unwrap().0;
        assert!((59.0 / 60.0 - first) <= LONG + 1e-9, "{first}");
        assert_eq!(c.path.back(), Some(&(59.0 / 60.0, 59.0)));
        c.step(Some((0.2, 1.0)));
        assert_eq!(c.path.len(), 1);
        c.step(None);
        assert!(c.path.is_empty());
    }

    /// A lane 30 pixels a pill, its playhead at 300, 200 pixels a second,
    /// at `until`.
    fn lane(until: f64) -> Lane {
        Lane {
            head: 300.0,
            pps: 200.0,
            band: (0.0, 400.0),
            pill: 30.0,
            now: until,
        }
    }

    /// The tail drawn: its shapes, and its strand's points.
    struct Drawn {
        out: Vec<Instance>,
        paths: Vec<[f32; 4]>,
    }

    impl Drawn {
        /// Its strand's points, oldest first.
        fn strand(&self) -> &[[f32; 4]] {
            let s = self.out.iter().find(|i| is_strand(i)).expect("a strand");
            &self.paths[bits::strand_points(s)]
        }

        /// Its crumbs.
        fn crumbs(&self) -> impl Iterator<Item = &Instance> {
            self.out.iter().filter(|i| is_crumb(i))
        }
    }

    /// The arrow on [`lane`] from the song's start at `fps` frames a
    /// second up to `until`, `y` down at each moment, its tail drawn then
    /// (after a word's points already in the path buffer).
    fn drawn(until: f64, fps: f64, y: impl Fn(f64) -> f32) -> Drawn {
        let mut c = Comet::default();
        let mut k = 0;
        while f64::from(k) / fps <= until + 1e-9 {
            let t = f64::from(k) / fps;
            c.step(Some((t, y(t))));
            k += 1;
        }
        let (mut out, mut paths) = (Vec::new(), vec![[0.0; 4]; 5]);
        let look = Look {
            color: Color::WHITE,
            glow: Color::WHITE,
            shown: 1.0,
            pill: 30.0,
            unit: 1.0,
        };
        c.draw(&mut out, &mut paths, &lane(until), &look);
        Drawn { out, paths }
    }

    /// At 100 down for half a second, then at 200.
    fn jump(t: f64) -> f32 {
        if t < 0.5 {
            100.0
        } else {
            200.0
        }
    }

    /// The strand: one piece of clay, its middle line after the points
    /// before it, sorted across from its tip ([`STRAND`] back) to the
    /// singer at the playhead; widest there (a little under the bead,
    /// which keeps its size: the strand is drawn apart from it), tapering
    /// to a point, never wider than its taper, frayed toward its end;
    /// where the voice went before the jump and after it.
    #[test]
    fn the_strand_tapers_from_the_head_along_the_pitch_path() {
        let (d, lane) = (drawn(0.7, 120.0, jump), lane(0.7));
        assert_eq!(d.out.iter().filter(|i| is_strand(i)).count(), 1);
        let s = d.strand();
        assert!(s.len() >= (STRAND / STEP) as usize, "{}", s.len());
        assert!(s.windows(2).all(|w| w[0][0] < w[1][0]), "sorted across");
        let (tip, head) = (s[0], s[s.len() - 1]);
        assert_eq!((head[0], head[1], head[2]), (lane.head, 200.0, 0.0));
        let bead = lane.pill * BEAD;
        assert!((head[3] - bead * WIDE).abs() < 1e-4 && head[3] < bead);
        assert!((tip[0] - lane.x(0.7 - STRAND)).abs() < 1e-3);
        assert!(tip[2] == 1.0 && tip[3] < 1e-3, "{tip:?}");
        for q in s {
            assert!(q[3] <= Comet::width_at(q[2], lane.pill) + 1e-4, "{q:?}");
        }
        // Tapering: each quarter thinner than the one before, on the whole.
        let quarter = |k: usize| {
            let part = &s[s.len() * k / 4..s.len() * (k + 1) / 4];
            part.iter().map(|q| q[3]).sum::<f32>() / part.len() as f32
        };
        for k in 0..3 {
            assert!(quarter(k) < quarter(k + 1), "{k}");
        }
        assert!(quarter(3) > 3.0 * quarter(0));
        // Frayed toward its end: narrower there than its taper somewhere.
        let mut frayed = s.iter().filter(|q| q[2] > 0.6);
        assert!(frayed.any(|q| q[3] < 0.8 * Comet::width_at(q[2], 30.0)));
        // Along the pitch path: where it was before the jump, where it went
        // after (the jump itself between).
        let (before, after) = (lane.x(0.5 - STEP) - 0.01, lane.x(0.5) + 0.01);
        for q in s {
            if q[0] < before {
                assert!((q[1] - 100.0).abs() < 1e-2, "{q:?}");
            } else if q[0] > after {
                assert!((q[1] - 200.0).abs() < 1e-2, "{q:?}");
            }
        }
        assert!(s.iter().filter(|q| q[0] < before).count() >= 4);
    }

    /// Crumbs peel off the strand and fall behind: every one smaller than
    /// the bead, near the path the voice took, of many sizes and never
    /// evenly spaced; densest by the head.
    #[test]
    fn crumbs_peel_off_the_strand_densest_by_the_head() {
        let (d, lane) = (drawn(0.7, 120.0, |_| 150.0), lane(0.7));
        let crumbs: Vec<&Instance> = d.crumbs().collect();
        assert!(crumbs.len() >= 12, "{}", crumbs.len());
        let bead = lane.pill * BEAD;
        for i in &crumbs {
            assert!(
                i.shape[2] < bead * 0.6 && i.shape[3] < bead * 0.6,
                "{:?}",
                i.shape
            );
            assert!(i.shape[0] < lane.head + lane.pill, "{:?}", i.shape);
            assert!(
                (i.shape[1] - 150.0).abs() < 1.5 * lane.pill,
                "{:?}",
                i.shape
            );
        }
        // Densest by the head: over half a second of frames, half as many
        // again over the strand's first half as over its second.
        let (mut near, mut far) = (0, 0);
        for k in 0..30 {
            let now = 0.6 + f64::from(k) / 60.0;
            let middle = super::tests::lane(now).x(now - STRAND / 2.0);
            for i in drawn(now, 60.0, |_| 150.0).crumbs() {
                if i.shape[0] >= middle {
                    near += 1;
                } else {
                    far += 1;
                }
            }
        }
        assert!(2 * near >= 3 * far, "{near} {far}");
        // Of many sizes, and not a dotted line.
        let sizes: Vec<f32> = crumbs.iter().map(|i| i.shape[2]).collect();
        let (lo, hi) = sizes
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), &s| (a.min(s), b.max(s)));
        assert!(hi > 2.0 * lo, "{lo} {hi}");
        let mut xs: Vec<f32> = crumbs.iter().map(|i| i.shape[0]).collect();
        xs.sort_by(f32::total_cmp);
        let gaps: Vec<f32> = xs.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
        let spread = gaps.iter().map(|g| (g - mean).abs()).sum::<f32>() / gaps.len() as f32;
        assert!(spread > 0.3 * mean, "{mean} {spread}");
    }

    /// A crumb shrinks and fades as it ages, keeping its hand.
    #[test]
    fn a_crumb_shrinks_and_fades_as_it_ages() {
        let mut c = Comet::default();
        for k in 0..=120 {
            c.step(Some((f64::from(k) / 120.0, 100.0)));
        }
        let lane = lane(1.0);
        // Crumbs alive now, then the same crumbs a little later.
        let at = |now: f64, n: i64| c.crumb(n, now, (&lane, 30.0));
        let mut seen = 0;
        let alive = ((0.9 - CRUMB_LIFE) / GAP) as i64..(0.9 / GAP) as i64 + 1;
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
    /// the same strand, point for point, and the same crumbs, of the same
    /// sizes and hands, in the same places.
    #[test]
    fn the_tail_is_the_same_at_any_frame_rate() {
        let (a, b) = (drawn(0.75, 60.0, |_| 150.0), drawn(0.75, 144.0, |_| 150.0));
        assert!(
            a.out.len() >= 8 && a.out.len() == b.out.len(),
            "{} {}",
            a.out.len(),
            b.out.len()
        );
        assert_eq!(a.paths.len(), b.paths.len());
        for (p, q) in a.paths.iter().zip(&b.paths) {
            assert!(
                p.iter().zip(q).all(|(x, y)| (x - y).abs() < 1e-3),
                "{p:?} {q:?}"
            );
        }
        for (x, y) in a.out.iter().zip(&b.out) {
            assert_eq!(x.params, y.params);
            assert!(x
                .shape
                .iter()
                .zip(&y.shape)
                .all(|(p, q)| (p - q).abs() < 1e-3));
        }
    }

    /// Sung from the song's very start: a tail of its own already (its
    /// strand as long as the path, crumbs off it), none of it from before
    /// the start.
    #[test]
    fn the_tail_starts_with_the_song() {
        let d = drawn(0.1, 60.0, |_| 150.0);
        let start = lane(0.1).x(0.0);
        let s = d.strand();
        assert!(s.len() >= 2 && (s[0][0] - start).abs() < 1e-3, "{s:?}");
        assert!(d.crumbs().count() > 0);
        assert!(d.crumbs().all(|i| i.shape[0] > start - 30.0));
        // The first frame: too short a path for a strand, nothing put.
        let first = drawn(0.0, 60.0, |_| 150.0);
        assert!(first.out.iter().all(|i| !is_strand(i)) && first.paths.len() == 5);
    }
}
