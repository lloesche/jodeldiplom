//! What the certificate is made of, besides its words: the menus' felt
//! and clay ([`crate::gui::stage::shapes::made`]) at the room's scale, and
//! running stitches of thread sewn through the felt ([`running`]: its
//! inner border, its rules, the signature, the seal's place), each stitch
//! a short line of thread with a soft shade under it. A sewing button
//! ([`button`]) is clay cut as one (a raised rim, a dished middle, two or
//! four holes: the stage's button bit), its thread pulled through its
//! holes, crossed or in two stitches side by side ([`Sewing`]).

use std::f32::consts::TAU;

use iced::Color;

use super::super::palette::rgb_color;
use super::super::{rgba, segment, Rgb};
use super::Room;
use crate::gui::look::radius;
use crate::gui::stage::gpu::Instance;
use crate::gui::stage::shapes::bits::{self, Holes, Outline};
use crate::gui::stage::shapes::made;
use crate::gui::widgets::plate::{Clay, Piece, THREAD_HALF, THREAD_SOFT};

/// How dark a stitch's shade is, a share of its thread's alpha, and how
/// far it drops, a share of the thread's half width.
const STITCH_SHADE: (f32, f32) = (0.3, 0.9);

/// A running stitch: each stitch's length and the gap to the next, and
/// half the thread's width (pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Stitch {
    pub on: f32,
    pub off: f32,
    pub half: f32,
}

impl Stitch {
    /// A stitch `on` long and `off` apart in the sheet's unit `s`, its
    /// thread the felt's own at `unit` pixels a point: as wide as the
    /// stitches the felt's shader sews round a piece ([`THREAD_HALF`]),
    /// its edge as soft ([`THREAD_SOFT`]: a line's own half pixel).
    pub(super) fn of(s: f32, unit: f32, (on, off): (f32, f32)) -> Stitch {
        Stitch {
            on: on * s,
            off: off * s,
            half: THREAD_HALF * unit + THREAD_SOFT - EDGE,
        }
    }
}

/// How far a line's edge reaches past its half width on the stage
/// (its coverage fades over a pixel round it: `stage.wgsl`'s segment).
const EDGE: f32 = 0.5;

/// A path's points and how far along it each is; its whole length.
fn walked(path: &[(f32, f32)]) -> (Vec<f32>, f32) {
    let mut along = Vec::with_capacity(path.len());
    let mut walked = 0.0f32;
    along.push(0.0);
    for w in path.windows(2) {
        walked += (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        along.push(walked);
    }
    (along, walked)
}

/// A running stitch along `path` (pixels) sewn as `stitch` says, in
/// `thread`: from its start, one stitch after another as far as the path
/// goes (the last cut short where it ends), each straight from where it
/// goes in to where it comes out.
pub(super) fn running(
    out: &mut Vec<Instance>,
    path: &[(f32, f32)],
    stitch: Stitch,
    thread: [f32; 4],
) {
    let (along, length) = walked(path);
    let period = (stitch.on + stitch.off).max(1.0);
    let stitches = (0..)
        .map(|k| k as f32 * period)
        .take_while(|&from| from < length)
        .map(|from| (from, (from + stitch.on).min(length)));
    lay(
        out,
        (path, &along),
        stitches,
        (stitch, thread),
        f32::INFINITY,
    );
}

/// A running stitch round the closed `path` (pixels: its last point its
/// first) sewn as `stitch` says, in `thread`, only the stitches wholly
/// above `below` (pixels down): its stitches fitted round it, a whole
/// number of them (each a little longer or shorter than asked), so none
/// is cut short or meets another where the path closes; each where it is
/// however much of it shows.
pub(super) fn running_round(
    out: &mut Vec<Instance>,
    path: &[(f32, f32)],
    stitch: Stitch,
    (thread, below): ([f32; 4], f32),
) {
    let (along, length) = walked(path);
    let asked = (stitch.on + stitch.off).max(1.0);
    let n = (length / asked).round().max(1.0) as usize;
    let period = length / n as f32;
    let on = stitch.on * period / asked;
    let stitches = (0..n).map(|k| (k as f32 * period, k as f32 * period + on));
    lay(out, (path, &along), stitches, (stitch, thread), below);
}

/// `stitches` (from and to, along the path) laid along `path` (its points
/// `along` it), each with its shade under it, in `thread`, but those
/// reaching down past `below`.
fn lay(
    out: &mut Vec<Instance>,
    (path, along): (&[(f32, f32)], &[f32]),
    stitches: impl Iterator<Item = (f32, f32)>,
    (stitch, thread): (Stitch, [f32; 4]),
    below: f32,
) {
    if thread[3] <= 0.004 || path.len() < 2 {
        return;
    }
    let mut piece = 0;
    let mut at = |d: f32| -> (f32, f32) {
        while piece + 2 < along.len() && along[piece + 1] < d {
            piece += 1;
        }
        let (a, b) = (path[piece], path[piece + 1]);
        let span = (along[piece + 1] - along[piece]).max(1e-4);
        let k = ((d - along[piece]) / span).clamp(0.0, 1.0);
        (a.0 + (b.0 - a.0) * k, a.1 + (b.1 - a.1) * k)
    };
    let shade = [0.0, 0.0, 0.0, thread[3] * STITCH_SHADE.0];
    let drop = stitch.half * STITCH_SHADE.1;
    for (from, to) in stitches {
        // The thread's round ends reach half its width past its line.
        let inset = stitch.half.min((to - from) / 2.0);
        let (a, b) = (at(from + inset), at(to - inset));
        if a.1.max(b.1) + stitch.half > below {
            continue;
        }
        let (sa, sb) = ((a.0, a.1 + drop), (b.0, b.1 + drop));
        out.push(segment(sa, sb, stitch.half, shade, [0.0; 4], 0.0));
        out.push(segment(a, b, stitch.half, thread, [0.0; 4], 0.0));
    }
}
/// The outline of a box (left, top, right, bottom, pixels) its corners
/// `r` round, clockwise from the middle of its top: what a border is sewn
/// along.
pub(super) fn round_box_path([l, t, r_, b]: [f32; 4], r: f32) -> Vec<(f32, f32)> {
    let r = r.min((r_ - l) / 2.0).min((b - t) / 2.0).max(0.0);
    let corners = [
        ((r_ - r, t + r), -0.25),
        ((r_ - r, b - r), 0.0),
        ((l + r, b - r), 0.25),
        ((l + r, t + r), 0.5),
    ];
    const ARC: usize = 8;
    let mut path = vec![((l + r_) / 2.0, t)];
    for ((cx, cy), start) in corners {
        for k in 0..=ARC {
            let a = (start + 0.25 * k as f32 / ARC as f32) * TAU;
            path.push((cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    path.push(((l + r_) / 2.0, t));
    path
}

/// A circle round `c`, `r` out, from its top, clockwise.
pub(super) fn circle_path(c: (f32, f32), r: f32) -> Vec<(f32, f32)> {
    let n = ((r * 0.6) as usize).clamp(24, 96);
    (0..=n)
        .map(|k| {
            let a = (k as f32 / n as f32 - 0.25) * TAU;
            (c.0 + r * a.cos(), c.1 + r * a.sin())
        })
        .collect()
}

/// How much a glint passing over a piece lights it, where the glint is
/// (`at`: -1.6 before it, 0 over its middle, past 1.6 gone): a short
/// bell.
pub(super) fn glinting(at: f32) -> f32 {
    (-(at * at * 2.0).min(40.0)).exp()
}

/// A disc of clay of `fill` round `c`, `r` out (pixels), in the room's
/// scale, its shade black (over the picture); its hand its `role`'s.
pub(super) fn disc(room: &Room, c: (f32, f32), r: f32, fill: Rgb, role: u32) -> Clay {
    Clay::new(
        made::rect(c, (r, r), room.unit),
        radius::PILL,
        rgb_color(fill, 1.0),
    )
    .seed(role)
    .shade_in(Color::BLACK)
}

/// `piece` (as the menus' builders make it, in the room's scale) into
/// `out`.
pub(super) fn put(out: &mut Vec<Instance>, room: &Room, piece: &Piece) {
    if piece.numbers().fill.a > 0.004 {
        out.push(made::instance(piece, room.unit));
    }
}

/// How a sewing button is sewn on: how many holes it has, its
/// thread through them crossed (four holes: corner to corner) or in two
/// stitches side by side (two holes: one stitch), the thread's colour, and
/// how far the button is turned (radians, clockwise).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Sewing {
    pub holes: Holes,
    pub crossed: bool,
    pub thread: Rgb,
    pub turn: f32,
}

impl Sewing {
    /// The pairs of holes its thread runs between (by their place in
    /// [`bits::holes`]).
    fn stitches(&self) -> &'static [(usize, usize)] {
        match (self.holes, self.crossed) {
            (Holes::Two, _) => &[(0, 1)],
            (Holes::Four, true) => &[(0, 2), (1, 3)],
            (Holes::Four, false) => &[(0, 3), (1, 2)],
        }
    }
}

/// A sewing button sewn on: `clay` ([`disc`]) cut as a sewing button (its
/// rim raised, its middle dished, its holes through it: the stage's
/// button bit) and turned as `sewing` says, `shows` of it, its thread
/// pulled through its holes in two strands, each with its shade.
pub(super) fn button(out: &mut Vec<Instance>, room: &Room, clay: Clay, sewing: Sewing, shows: f32) {
    let piece = clay.piece().faded(shows);
    if piece.numbers().fill.a <= 0.004 {
        return;
    }
    let outline = Outline::Button {
        holes: sewing.holes,
    };
    out.push(bits::bit(&piece, outline, sewing.turn, room.unit));
    // Its middle and radius, in pixels, as it is drawn.
    let body = piece.numbers().body;
    let c = (body.center_x() * room.unit, body.center_y() * room.unit);
    let r = body.width.min(body.height) / 2.0 * room.unit;
    let ink = rgba(sewing.thread, 0.95 * shows);
    if r < 3.0 || ink[3] <= 0.004 {
        return;
    }
    let holes = bits::holes(r, sewing.holes);
    let (sin, cos) = sewing.turn.sin_cos();
    let at = |i: usize| {
        let (x, y) = holes[i];
        (c.0 + cos * x - sin * y, c.1 + sin * x + cos * y)
    };
    let half = (r * 0.03).max(0.45);
    let shade = [0.0, 0.0, 0.0, 0.35 * ink[3]];
    for &(i, j) in sewing.stitches() {
        let (a, b) = (at(i), at(j));
        let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-3);
        let side = ((a.1 - b.1) / len, (b.0 - a.0) / len);
        // Two strands, a little apart, as sewn through twice.
        for k in [-1.0f32, 1.0] {
            let o = (side.0 * k * half * 0.9, side.1 * k * half * 0.9);
            let (sa, sb) = ((a.0 + o.0, a.1 + o.1), (b.0 + o.0, b.1 + o.1));
            let drop = half * 0.8;
            let (da, db) = ((sa.0, sa.1 + drop), (sb.0, sb.1 + drop));
            out.push(segment(da, db, half, shade, [0.0; 4], 0.0));
            out.push(segment(sa, sb, half, ink, [0.0; 4], 0.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::gpu::Shape;
    use jodel_looks::math::{round_box, v2};

    /// A running stitch along a straight line: one stitch a period, each
    /// as long as asked, the gaps between them bare, none past its end;
    /// the last cut short; each with its shade under it.
    #[test]
    fn a_running_stitch_goes_stitch_by_stitch() {
        let mut out = Vec::new();
        let stitch = Stitch {
            on: 6.0,
            off: 4.0,
            half: 1.0,
        };
        running(&mut out, &[(0.0, 0.0), (55.0, 0.0)], stitch, [1.0; 4]);
        let threads: Vec<[f32; 4]> = out.iter().skip(1).step_by(2).map(|i| i.shape).collect();
        assert!(out.iter().all(|i| i.is(Shape::Segment)));
        assert_eq!(threads.len(), 6);
        for (k, s) in threads.iter().enumerate() {
            let from = k as f32 * 10.0;
            assert!((s[0] - (from + 1.0)).abs() < 1e-3, "{k}: {s:?}");
            if k < 5 {
                assert!((s[2] - (from + 5.0)).abs() < 1e-3, "{k}: {s:?}");
            }
        }
        assert!(threads[5][2] <= 55.0 - 1.0 + 1e-3);
        // The shade under each, dropped.
        assert!(out[0].shape[1] > out[1].shape[1] && out[0].color[3] < out[1].color[3]);
    }

    /// A stitch along a path round corners follows it: every stitch's
    /// ends on the path (a box's outline: on its edges or corners).
    #[test]
    fn a_stitch_follows_its_path_round_corners() {
        let path = round_box_path([10.0, 20.0, 210.0, 120.0], 12.0);
        let mut out = Vec::new();
        let stitch = Stitch {
            on: 5.0,
            off: 3.0,
            half: 0.8,
        };
        running(&mut out, &path, stitch, [1.0; 4]);
        let length = 2.0 * (200.0 + 100.0) - (8.0 - TAU) * 12.0;
        let n = out.len() / 2;
        assert!((n as f32 - length / 8.0).abs() <= 1.5, "{n} for {length}");
        for i in out.iter().skip(1).step_by(2) {
            for (x, y) in [(i.shape[0], i.shape[1]), (i.shape[2], i.shape[3])] {
                let d = round_box(v2(x - 110.0, y - 70.0), v2(100.0, 50.0), 12.0);
                assert!(d.abs() < 0.6, "({x}, {y}) {d}");
            }
        }
    }

    /// A closed path round a box: a whole number of stitches round it,
    /// each the same length and as far from the next (none doubled where
    /// the path closes), every stitch's ends on the outline; only those
    /// above a front shown, each where it is round the whole box.
    #[test]
    fn a_stitch_round_a_closed_path_has_no_seam_and_stays_put() {
        let path = round_box_path([10.0, 20.0, 210.0, 120.0], 12.0);
        let stitch = Stitch {
            on: 5.0,
            off: 3.0,
            half: 0.8,
        };
        let sewn = |below: f32| {
            let mut out = Vec::new();
            running_round(&mut out, &path, stitch, ([1.0; 4], below));
            let threads: Vec<[f32; 4]> = out.iter().skip(1).step_by(2).map(|i| i.shape).collect();
            threads
        };
        let all = sewn(f32::INFINITY);
        let length = 2.0 * (200.0 + 100.0) - (8.0 - TAU) * 12.0;
        assert_eq!(all.len(), (length / 8.0).round() as usize);
        let lengths: Vec<f32> = all
            .iter()
            .map(|s| (s[2] - s[0]).hypot(s[3] - s[1]))
            .collect();
        // The first and the last: as long as the rest, a gap between them.
        let (first, last) = (all[0], all[all.len() - 1]);
        assert!(
            (lengths[0] - lengths[all.len() - 1]).abs() < 0.2,
            "{lengths:?}"
        );
        assert!((last[2] - first[0]).hypot(last[3] - first[1]) > 2.0);
        for s in &all {
            for (x, y) in [(s[0], s[1]), (s[2], s[3])] {
                let d = round_box(v2(x - 110.0, y - 70.0), v2(100.0, 50.0), 12.0);
                assert!(d.abs() < 0.6, "({x}, {y}) {d}");
            }
        }
        // Half of it shown: those stitches only, where they were.
        let half = sewn(70.0);
        assert!(!half.is_empty() && half.len() < all.len());
        for s in &half {
            assert!(s[1].max(s[3]) <= 70.0 && all.contains(s), "{s:?}");
        }
    }

    /// The thread is the felt's own: as wide as its shader's stitches.
    #[test]
    fn the_thread_is_the_felt_s() {
        assert_eq!(THREAD_SOFT, EDGE);
        let s = Stitch::of(6.0, 2.0, (1.0, 0.5));
        assert_eq!((s.on, s.off, s.half), (6.0, 3.0, THREAD_HALF * 2.0));
    }
}
