//! What the certificate is made of, besides its words: the menus' felt
//! and clay ([`crate::gui::stage::shapes::made`]) at the room's scale, and
//! running stitches of thread sewn through the felt ([`running`]: its
//! inner border, its rules, the signature, the seal's place), each stitch
//! a short line of thread with a soft shade under it. A sewn-on clay
//! button ([`button`]) is a disc of clay with a small cross of thread
//! over its middle.

use std::f32::consts::TAU;

use iced::Color;

use super::super::palette::rgb_color;
use super::super::{rgba, segment, Rgb};
use super::Room;
use crate::gui::look::radius;
use crate::gui::stage::gpu::Instance;
use crate::gui::stage::shapes::made;
use crate::gui::widgets::plate::{Clay, Piece};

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
    /// A stitch `on` long, `off` apart and `half` thick, in the sheet's
    /// unit `s` (the thread never under a pixel and a half wide).
    pub(super) fn of(s: f32, (on, off, half): (f32, f32, f32)) -> Stitch {
        Stitch {
            on: on * s,
            off: off * s,
            half: (half * s).max(0.7),
        }
    }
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
    if thread[3] <= 0.004 || path.len() < 2 {
        return;
    }
    // How far along the path each of its points is.
    let mut along = Vec::with_capacity(path.len());
    let mut walked = 0.0f32;
    along.push(0.0);
    for w in path.windows(2) {
        walked += (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        along.push(walked);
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
    let period = (stitch.on + stitch.off).max(1.0);
    let mut from = 0.0;
    while from < walked {
        // The thread's round ends reach half its width past its line.
        let to = (from + stitch.on).min(walked);
        let inset = stitch.half.min((to - from) / 2.0);
        let (a, b) = (at(from + inset), at(to - inset));
        let (sa, sb) = ((a.0, a.1 + drop), (b.0, b.1 + drop));
        out.push(segment(sa, sb, stitch.half, shade, [0.0; 4], 0.0));
        out.push(segment(a, b, stitch.half, thread, [0.0; 4], 0.0));
        from += period;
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

/// A clay button sewn on: `clay` round `c`, `r` out, `shows` of it, with
/// a small cross of `thread` over its middle, turned `turn` (radians).
pub(super) fn button(
    out: &mut Vec<Instance>,
    room: &Room,
    (clay, c, r): (Clay, (f32, f32), f32),
    (thread, turn): (Rgb, f32),
    shows: f32,
) {
    put(out, room, &clay.piece().faded(shows));
    let arm = r * 0.26;
    let half = (r * 0.07).max(0.6);
    let ink = rgba(thread, 0.85 * shows);
    if r < 3.0 || ink[3] <= 0.004 {
        return;
    }
    for k in [0.125f32, 0.375] {
        let (sin, cos) = (k * TAU + turn).sin_cos();
        let (dx, dy) = (cos * arm, sin * arm);
        let (a, b) = ((c.0 - dx, c.1 - dy), (c.0 + dx, c.1 + dy));
        out.push(segment(a, b, half, ink, [0.0; 4], 0.0));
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
}
