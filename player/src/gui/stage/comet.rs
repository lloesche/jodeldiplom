//! The singer's bead's tail, as a comet's: little crumbs of its clay
//! breaking off its back and drifting away behind it, back along the path
//! the singer took (its places as the lane carries them away), so the
//! tail curves as the voice went. Each crumb breaks off at a moment of its
//! own (on a grid of [`GAP`], jittered, some skipped), from somewhere on
//! the bead's back, of a size and a shape of its own (most small, a few
//! bigger chunks, squashed one way or the other), and drifts a little
//! apart from the path as it goes, shrinking and fading over a life of its
//! own: dense and large by the head, a few tiny bits at the end. The bead
//! itself keeps its size ([`super::BEAD`]): the crumbs come off it,
//! never out of it. All of it is worked out afresh each frame from the
//! path and the song's time, each crumb by its own number: the same at
//! any frame rate. Stardust is sprinkled along it as before (sparks
//! thrown off the singer slowly, [`DUST`] a second, carried away with the
//! lane).

use std::collections::VecDeque;

use iced::Color;

use super::gpu::Shape;
use super::shapes::made::{self, role};
use super::{Instance, Lane, BEAD};
use crate::gui::sparks::rand;
use crate::gui::widgets::plate::Clay;

/// How long a trail it keeps: the singer's places this far back.
const LONG: f64 = 0.45;
/// How often a crumb may break off, in seconds of the song.
const GAP: f64 = 1.0 / 90.0;
/// How many crumbs have numbers of their own (their hands, by [`role::TAIL`]):
/// more than live at once, so no two alive share a hand.
const NUMBERS: u32 = 64;
const _: () = assert!(NUMBERS as f64 * GAP > LONG);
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
        self.path.push_back((now, y));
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

    /// Crumb `n` (broken off on the `n`th step of [`GAP`] of the song) at
    /// `now` on `lane`, the pills `p` high; none where it never breaks off,
    /// has not yet or is gone, or the path does not reach back to it.
    fn crumb(&self, n: i64, now: f64, (lane, p): (&Lane, f32)) -> Option<Crumb> {
        let seed = u32::try_from(n).ok()?;
        let r = |k: u32| rand(0x7a11, seed, k);
        // Some steps break nothing off: not a dotted line.
        if r(0) < 0.2 {
            return None;
        }
        let born = (n as f64 + 0.85 * f64::from(r(1))) * GAP;
        // Most go soon, a few last to the tail's end.
        let life = LONG * f64::from(0.25 + 0.75 * r(2) * r(2));
        let age = now - born;
        if !(0.0..life).contains(&age) {
            return None;
        }
        let y = self.y_at(born)?;
        let f = (age / life) as f32;
        let head = p * BEAD;
        // Where on the bead's back it comes off, and how it drifts apart
        // from the path: further the older, its own way up or down.
        let side = (r(3) - 0.5) * 1.1;
        let back = head * (0.25 + 0.35 * r(4));
        let apart = side * head + (r(5) - 0.5) * p * 0.9 * f.powf(0.8);
        let behind = p * 0.4 * r(6) * f;
        let at = (lane.x(born) - back - behind, y + apart);
        // Most small, a few chunks; smaller the older, all the way down.
        let big = r(7);
        let size = head * (0.28 + 0.28 * big * big * big + 0.1 * r(8));
        let size = size * (1.0 - f).powf(0.9);
        let squash = (r(9) - 0.5) * 0.6;
        Some(Crumb {
            at,
            half: (size * (1.0 + squash), size * (1.0 - 0.6 * squash)),
            round: 0.7 + 0.3 * r(10),
            shown: (1.0 - f).powf(1.3),
            number: seed % NUMBERS,
        })
    }

    /// The tail into `out` on `lane`: crumbs of `color`'s clay (a little
    /// lighter) breaking off the singer's bead, for pills `p` high, as much
    /// as the singer shows (`shown`), at `unit` pixels a point.
    pub(super) fn draw(
        &self,
        out: &mut Vec<Instance>,
        lane: &Lane,
        (color, p): (Color, f32),
        (shown, unit): (f32, f32),
    ) {
        let Some(&(now, _)) = self.path.back() else {
            return;
        };
        let tone = crate::gui::style::mix(color, Color::WHITE, 0.2);
        let last = (now / GAP).floor() as i64;
        // Oldest first: the newest, biggest, over them, by the bead.
        for n in (last - (LONG / GAP).ceil() as i64 - 1).max(0)..=last {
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
            out.push(made::instance(&crumb.piece().faded(shown * c.shown), unit));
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

    /// The arrow on [`lane`] from the song's start at `fps` frames a
    /// second up to `until`, `y` down at each moment, its tail drawn then.
    fn drawn(until: f64, fps: f64, y: impl Fn(f64) -> f32) -> Vec<Instance> {
        let mut c = Comet::default();
        let mut k = 0;
        while f64::from(k) / fps <= until + 1e-9 {
            let t = f64::from(k) / fps;
            c.step(Some((t, y(t))));
            k += 1;
        }
        let mut out = Vec::new();
        c.draw(&mut out, &lane(until), (Color::WHITE, 30.0), (1.0, 1.0));
        out
    }

    /// At 100 down for half a second, then at 200.
    fn jump(t: f64) -> f32 {
        if t < 0.5 {
            100.0
        } else {
            200.0
        }
    }

    /// Crumbs break off the singer's bead and fall behind it: every one
    /// smaller than the bead (which keeps its size: the crumbs are drawn
    /// apart from it), behind the playhead, along the path the voice took
    /// (the older ones where it was, the newer ones where it went), of
    /// many sizes and never evenly spaced.
    #[test]
    fn crumbs_break_off_the_singer_and_follow_its_path() {
        let (out, lane) = (drawn(0.7, 120.0, jump), lane(0.7));
        assert!(out.len() >= 8 && out.iter().all(is_crumb), "{}", out.len());
        let head = lane.pill * BEAD;
        for i in &out {
            assert!(i.shape[2] < head && i.shape[3] < head, "{:?}", i.shape);
            assert!(i.shape[0] < lane.head, "{:?}", i.shape);
        }
        // Broken off before the jump (0.2 s back: 40 pixels, and as far as a
        // crumb drifts behind and breaks off behind the playhead), where it
        // was; since well after it, where it went.
        let old: Vec<_> = out
            .iter()
            .filter(|i| i.shape[0] < lane.head - 66.0)
            .collect();
        let new: Vec<_> = out
            .iter()
            .filter(|i| i.shape[0] > lane.head - 30.0)
            .collect();
        assert!(!old.is_empty() && !new.is_empty());
        assert!(old.iter().all(|i| (i.shape[1] - 100.0).abs() < 30.0));
        assert!(new.iter().all(|i| (i.shape[1] - 200.0).abs() < 30.0));
        // Of many sizes, and not a dotted line.
        let sizes: Vec<f32> = out.iter().map(|i| i.shape[2]).collect();
        let (lo, hi) = sizes
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), &s| (a.min(s), b.max(s)));
        assert!(hi > 2.0 * lo, "{lo} {hi}");
        let mut xs: Vec<f32> = out.iter().map(|i| i.shape[0]).collect();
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
        for n in 45..81 {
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
    /// the same crumbs, of the same sizes and hands, in the same places.
    #[test]
    fn the_tail_is_the_same_at_any_frame_rate() {
        let (a, b) = (drawn(0.75, 60.0, |_| 150.0), drawn(0.75, 144.0, |_| 150.0));
        assert!(
            a.len() >= 8 && a.len() == b.len(),
            "{} {}",
            a.len(),
            b.len()
        );
        for (x, y) in a.iter().zip(&b) {
            assert_eq!((x.params, &x.shape[2..]), (y.params, &y.shape[2..]));
            assert!(
                (x.shape[0] - y.shape[0]).abs() < 1e-3 && (x.shape[1] - y.shape[1]).abs() < 1e-3
            );
        }
    }

    /// Sung from the song's very start: a tail of its own already, none of
    /// it from before the start.
    #[test]
    fn the_tail_starts_with_the_song() {
        let out = drawn(0.1, 60.0, |_| 150.0);
        assert!(!out.is_empty() && out.iter().all(is_crumb));
        assert!(out.iter().all(|i| i.shape[0] > lane(0.1).x(0.0) - 30.0));
    }
}
