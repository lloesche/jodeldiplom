//! The diploma in the sun ([`crate::theme::Trim::Sun`], Summer's): palm
//! leaves growing in over each of the sheet's corners, each pair showing as
//! the sheet unrolls past it, swaying a little while the screen twinkles
//! ([`sheet`]: three fronds a corner, each a curving midrib and leaflets
//! along both its sides, longest in its middle); and a sun stamped on the
//! seal as it comes down, over the top of its wax and clear of its banner,
//! in the medal's colours (a gold sun, a pale silver one, a copper one):
//! a disc ringed by twelve rays, long and short in turn, wearing sunglasses
//! (two dark lenses and their bridge) and a smile ([`seal`]). Made in felt
//! and clay: felt fronds and leaflets, a clay sun with clay rays, felt
//! sunglasses and smile.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use super::super::super::Rgb;
use super::super::{ResultShown, Room};
use super::kit;
use crate::core::karaoke::result::{unrolled, Beat, Medal};
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::stage::gpu::StageFrame;
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::{mix3, sat};

/// What fixes the hands of its felt and clay: this, salted by each piece.
const SHEET_SEED: u32 = 2500;
const SEAL_SEED: u32 = 2600;

/// The palm leaves' green, light and deep (sRGB).
const LEAF: Rgb = [0.36, 0.76, 0.3];
const LEAF_DEEP: Rgb = [0.06, 0.34, 0.16];
/// A frond's length, in the sheet's units, and how far in from the
/// corner its leaves grow from.
const FROND: f32 = 13.0;
const IN: f32 = 1.2;
/// Each frond's angle from its corner's first side (radians) and how much
/// it curves in towards the middle one.
const FRONDS: [(f32, f32); 3] = [(0.18, 0.22), (0.78, 0.05), (1.38, -0.22)];
/// The leaflets along each side of a frond.
const LEAFLETS: u32 = 4;
/// The sun on the seal: its radius and how far above the seal's middle it
/// is, shares of the seal's radius (its rays clear of the banner).
const SUN: f32 = 0.55;
const UP: f32 = 0.15;
/// The sun's rays, and its sunglasses' and smile's ink (sRGB).
const RAYS: u32 = 12;
const INK: Rgb = [0.08, 0.05, 0.06];

/// The palm leaves on the sheet's corners in `room`, as far as the sheet
/// has unrolled: each corner's fronds fanning in over the sheet, turned a
/// quarter round from the one before (clockwise from the top left).
pub(super) fn sheet(d: &mut StageFrame, room: &Room, shown: &ResultShown) {
    let t = shown.t;
    let open = unrolled(shown.shown.reveal.age(Beat::Paper, t).unwrap_or(0.0)) as f32;
    let (_, _, sw, sh) = room.sheet;
    let s = room.s;
    let size = (FROND * s).min(sw.min(sh) * 0.2);
    let corners = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    for (k, (fx, fy)) in corners.into_iter().enumerate() {
        let shows = sat((open - fy * 0.98) * sh / (3.0 * s));
        if shows <= 0.0 {
            continue;
        }
        let corner = room.at(fx, fy);
        let c = (
            corner.0 + (1.0 - 2.0 * fx) * IN * s,
            corner.1 + (1.0 - 2.0 * fy) * IN * s,
        );
        let sway = 0.05 * (t as f32 * 1.3 + k as f32 * 1.7).sin() * room.calm;
        let turn = k as f32 * FRAC_PI_2;
        let mut kit = kit(d, room.unit, shows, SHEET_SEED + 40 * k as u32);
        for (j, &(angle, bend)) in FRONDS.iter().enumerate() {
            let angle = turn + angle + sway * (1.0 + 0.3 * j as f32);
            frond(&mut kit, (c, angle, bend), size);
        }
    }
}

/// A frond from `c` out along `angle`, curving by `bend`, `size` long,
/// into `kit`: its midrib of deep green felt in three pieces along its
/// curve, and its felt leaflets ([`super::leaf`]: the lit side light, the
/// other deeper) swept forward off both sides, longest in its middle.
fn frond(kit: &mut Kit, (c, angle, bend): ((f32, f32), f32, f32), size: f32) {
    let (ca, sa) = (angle.cos(), angle.sin());
    let at = |u: f32| {
        let (x, y) = (u, bend * u * u);
        (
            c.0 + (ca * x - sa * y) * size,
            c.1 + (sa * x + ca * y) * size,
        )
    };
    let thick = size * 0.022;
    for k in 0..3 {
        let (a, b) = (at(k as f32 / 3.0), at((k + 1) as f32 / 3.0));
        kit.strip((a, b), thick * (1.2 - 0.3 * k as f32), color(LEAF_DEEP));
    }
    for i in 0..LEAFLETS {
        let u = 0.18 + 0.78 * (i as f32 + 0.5) / LEAFLETS as f32;
        let from = at(u);
        let ahead = at(u + 0.01);
        let along = (ahead.1 - from.1).atan2(ahead.0 - from.0);
        let long = size * 0.24 * (PI * u).sin().max(0.0).sqrt();
        for (side, light) in [(1.0f32, 0.0f32), (-1.0, 1.0)] {
            let a = along + side * 0.7;
            let to = (from.0 + a.cos() * long, from.1 + a.sin() * long);
            let col = mix3(LEAF_DEEP, LEAF, 0.55 + 0.45 * light);
            super::leaf(kit, (from, to), size * 0.05, (col, LEAF_DEEP));
        }
    }
}
/// The sun's light and deep colours for `medal`'s seal.
fn colours(medal: Option<Medal>) -> (Rgb, Rgb) {
    match medal {
        Some(Medal::Silver) => ([0.96, 0.97, 1.0], [0.5, 0.55, 0.7]),
        Some(Medal::Bronze) => ([1.0, 0.7, 0.42], [0.6, 0.26, 0.08]),
        Some(Medal::Gold) | None => ([1.0, 0.9, 0.3], [0.95, 0.42, 0.06]),
    }
}

/// A sun stamped on the seal at `c` (`r` its radius as it is now), `shows`
/// of it, in the colours of the medal of `room`, made in felt and clay:
/// its rays (drops of its deep clay), its disc of its light clay on a
/// ring of its deep one, felt sunglasses and their bridge, a felt smile.
pub(super) fn seal(d: &mut StageFrame, room: &Room, (c, r): ((f32, f32), f32), shows: f32) {
    if shows <= 0.0 {
        return;
    }
    let (light, deep) = colours(room.look.medal());
    let at = (c.0, c.1 - UP * r);
    let size = SUN * r;
    let mut kit = kit(d, room.unit, shows, SEAL_SEED);
    for k in 0..RAYS {
        let a = k as f32 * TAU / RAYS as f32;
        let long = if k % 2 == 0 { 1.0 } else { 0.84 };
        let mid = 0.5 * (0.55 + long);
        kit.figure(at, size, 0.0);
        let ray = kit.clay(
            (mid * a.cos(), mid * a.sin()),
            (0.08, 0.5 * (long - 0.5)),
            color(deep),
        );
        kit.put_clay(ray, Outline::Drop, a + FRAC_PI_2);
    }
    kit.figure(at, size, 0.0);
    let ring = kit.clay((0.0, 0.0), (0.64, 0.64), color(deep));
    kit.put_clay(ring, Outline::Box, 0.0);
    let disc = kit.clay((0.0, 0.0), (0.57, 0.57), color(light));
    kit.put_clay(disc, Outline::Box, 0.0);
    let ink = color(INK);
    for side in [-1.0f32, 1.0] {
        let lens = kit.felt((side * 0.19, -0.06), (0.15, 0.1), ink).height(0.5);
        kit.put_felt(lens, Outline::Box, 0.0);
    }
    let p = |x: f32, y: f32| (at.0 + x * size, at.1 + y * size);
    kit.strip((p(-0.06, -0.1), p(0.06, -0.1)), 0.025 * size, ink);
    // The smile: an arc below the middle, in four strokes.
    let arc = |k: f32| {
        let a = PI * (0.22 + 0.14 * k);
        p(0.3 * a.cos(), 0.3 * a.sin() - 0.02)
    };
    for k in 0..4 {
        kit.strip((arc(k as f32), arc(k as f32 + 1.0)), 0.035 * size, ink);
    }
}
#[cfg(test)]
mod tests {
    use super::super::super::tests::{of_role, result};
    use super::super::tests::diploma;
    use crate::core::karaoke::result::{Medal, Reveal};
    use crate::gui::stage::gpu::{Shape, StageFrame};
    use crate::gui::stage::shapes::made::role;
    use crate::theme::{CLASSIC, SUMMER};

    /// In Summer palm leaves grow on the sheet's four corners once it has
    /// unrolled (the top two first), each inside its corner, and a sun is
    /// stamped on the seal (its disc above the seal's middle, inside the
    /// wax), in gold on a gold seal, paler on a silver one; in Classic
    /// neither.
    #[test]
    fn a_summer_diploma_has_a_sun_and_palms_on_its_corners() {
        let end = Reveal::of(&result(Some(Medal::Gold), true, None)).end() + 2.0;
        let bits = |f: &StageFrame| {
            (f.instances.iter())
                .filter(|i| i.is(Shape::FeltBit) || i.is(Shape::ClayBit))
                .count()
        };
        let (summer, classic) = (
            diploma(&SUMMER, Some(Medal::Gold), end),
            diploma(&CLASSIC, Some(Medal::Gold), end),
        );
        let more = bits(&summer) - bits(&classic);
        assert!(more >= 4 * 3 * (3 + 8) + 12, "{more}");
        let paper = of_role(&summer, role::SHEET).expect("the sheet");
        let [cx, cy, hx, hy] = paper.shape;
        let leaves: Vec<_> = (summer.instances.iter())
            .filter(|i| i.is(Shape::FeltBit) && i.color[1] > 1.5 * i.color[0])
            .collect();
        for corner in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let near = |i: &&&crate::gui::stage::gpu::Instance| {
                (i.shape[0] - cx) * corner.0 > hx * 0.7 && (i.shape[1] - cy) * corner.1 > hy * 0.6
            };
            assert!(leaves.iter().filter(near).count() >= 10, "{corner:?}");
        }
        for l in &leaves {
            assert!(
                (l.shape[0] - cx).abs() < hx && (l.shape[1] - cy).abs() < hy,
                "{l:?}"
            );
        }
        // The sun's disc: its light one, inside its deep ring.
        let sun = |f: &StageFrame| {
            let seal = of_role(f, role::MEDAL).expect("a medal");
            // The seal's radius as the trim was given it: its wax's half
            // size over the share its blob reaches past it.
            let r = 0.57 * 0.55 * seal.shape[2] / super::super::super::seal::WAX_HALF;
            let disc = (f.instances.iter())
                .find(|i| i.is(Shape::ClayBit) && (i.shape[2] - r).abs() < 0.5)
                .expect("the sun's disc");
            assert!(disc.shape[1] < seal.shape[1] && (disc.shape[0] - seal.shape[0]).abs() < 1.0);
            disc.color
        };
        let (gold, silver) = (
            sun(&summer),
            sun(&diploma(&SUMMER, Some(Medal::Silver), end)),
        );
        assert!(gold[2] < 0.2 && silver[2] > 0.8, "{gold:?} {silver:?}");
        let early = diploma(&SUMMER, Some(Medal::Gold), 0.2);
        let bottom = (early.instances.iter())
            .filter(|i| i.is(Shape::FeltBit) && i.color[1] > 1.5 * i.color[0])
            .filter(|i| i.shape[1] > cy + hy * 0.6)
            .count();
        assert_eq!(bottom, 0, "the bottom corners wait for the sheet");
    }
}
