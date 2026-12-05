//! The diploma trimmed with holly and snow ([`crate::theme::Trim::Holly`],
//! Winter's), made in felt and clay: a drift of white felt lying along the
//! sheet's top as it unrolls, with soft felt lumps; a sprig of holly at
//! each top corner, two felt leaves (their veins stitched) and three red
//! clay berries ([`sheet`]); and a sprig tucked at the seal's rim, coming
//! down with it ([`seal`]). Each made over what it trims: the sheet and
//! its entries, the seal's wax.

use super::super::super::Rgb;
use super::super::{fade, ResultShown, Room};
use super::{kit, leaf};
use crate::core::karaoke::result::Beat;
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::stage::gpu::StageFrame;
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::hash2;

/// The snow's white, the holly's greens and its berries' red.
const SNOW: Rgb = [0.97, 0.98, 1.0];
const LEAF: Rgb = [0.07, 0.34, 0.13];
const VEIN: Rgb = [0.3, 0.6, 0.32];
const BERRY: Rgb = [0.86, 0.08, 0.1];

/// What fixes the hands of its felt and clay: this, salted by each piece.
const SHEET_SEED: u32 = 2300;
const SEAL_SEED: u32 = 2320;

/// The sheet in `room` trimmed with holly and snow as `shown` is: the snow
/// and the sprigs at its corners as the paper unrolls.
pub(super) fn sheet(d: &mut StageFrame, room: &Room, shown: &ResultShown) {
    let paper = fade(shown.shown.reveal.age(Beat::Paper, shown.t), 0.5);
    if paper <= 0.0 {
        return;
    }
    let mut kit = kit(d, room.unit, paper, SHEET_SEED);
    snow(&mut kit, room);
    let s = room.s;
    sprig(&mut kit, room.at(0.035, 0.055), (1.0, 1.6 * s));
    sprig(&mut kit, room.at(0.965, 0.055), (-1.0, 1.6 * s));
}

/// The seal at `c` (`r` its radius as it is now), `shows` of it, a sprig
/// of holly tucked at its rim, at `unit` pixels a point.
pub(super) fn seal(d: &mut StageFrame, (c, r): ((f32, f32), f32), (shows, unit): (f32, f32)) {
    if shows <= 0.0 {
        return;
    }
    let at = (c.0 - 0.72 * r, c.1 - 0.72 * r);
    sprig(&mut kit(d, unit, shows, SEAL_SEED), at, (1.0, r * 0.14));
}

/// Snow lying along the sheet's top: a band of white felt with lumps
/// along it, each a little apart in size.
fn snow(kit: &mut Kit, room: &Room) {
    let (_, _, sw, _) = room.sheet;
    let s = room.s;
    let top = room.at(0.5, 0.0);
    let band = (sw / 2.0 - 1.5 * s, 0.8 * s);
    let white = color(SNOW);
    let lumps = ((sw - 3.0 * s) / (3.2 * s)).floor().max(1.0) as i32;
    for k in 0..=lumps {
        let x = top.0 - band.0 + (2.0 * band.0) * k as f32 / lumps as f32;
        let r = s * (1.0 + 0.9 * hash2(k, 0, 71));
        kit.figure((x, top.1 + 0.4 * s - 0.5 * r), r, 0.0);
        let lump = kit.felt((0.0, 0.0), (1.0, 1.0), white);
        kit.put_felt(lump, Outline::Box, 0.0);
    }
    kit.figure((top.0, top.1 + 0.3 * s), 1.0, 0.0);
    let drift = kit.felt((0.0, 0.0), band, white);
    kit.put_felt(drift, Outline::Box, 0.0);
}

/// A sprig of holly at `at`, its leaves reaching to the `side` (1 right,
/// -1 left) and down, `s` its unit: two felt leaves, a vein stitched down
/// each, and three clay berries where they meet.
fn sprig(kit: &mut Kit, at: (f32, f32), (side, s): (f32, f32)) {
    for (angle, long) in [(0.35f32, 4.2f32), (1.15, 3.6)] {
        let to = (
            at.0 + side * angle.cos() * long * s,
            at.1 + angle.sin() * long * s,
        );
        leaf(kit, (at, to), 0.85 * s, (LEAF, VEIN));
    }
    for (dx, dy) in [(-0.55f32, -0.2f32), (0.5, -0.45), (0.1, 0.45)] {
        kit.figure((at.0 + dx * s, at.1 + dy * s), 0.66 * s, 0.0);
        let berry = kit.clay((0.0, 0.0), (1.0, 1.0), color(BERRY));
        kit.put_clay(berry, Outline::Box, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{linear, of_role};
    use super::super::tests::diploma;
    use crate::core::karaoke::result::Medal;
    use crate::gui::stage::gpu::{Shape, StageFrame};
    use crate::gui::stage::shapes::made::role;
    use crate::theme::{CLASSIC, WINTER};

    /// Winter's diploma: its gold medal's seal gold as Classic's (the
    /// verdict's wax in every theme), its threads holly green, and snow and holly on it (felt and clay bits:
    /// the drift and its lumps, the leaves, the berries) that Classic's has
    /// none of.
    #[test]
    fn winter_s_diploma_is_gold_wax_in_holly_and_snow() {
        let (classic, winter) = (
            diploma(&CLASSIC, Some(Medal::Gold), 30.0),
            diploma(&WINTER, Some(Medal::Gold), 30.0),
        );
        let seal = |f: &StageFrame| of_role(f, role::MEDAL).expect("a medal").color;
        let (gold, winter_gold) = (seal(&classic), seal(&winter));
        assert!(gold[1] > 0.4 && gold[1] > 3.0 * gold[2], "{gold:?}");
        assert_eq!(gold, winter_gold);
        let paper = |f: &StageFrame| of_role(f, role::SHEET).expect("the sheet").color2;
        let border = WINTER.diploma.border.expect("its border").0;
        assert_eq!(paper(&winter)[..3], linear(border));
        assert_ne!(paper(&classic)[..3], linear(border));
        let bits = |f: &StageFrame| {
            (f.instances.iter())
                .filter(|i| i.is(Shape::FeltBit) || i.is(Shape::ClayBit))
                .count()
        };
        assert!(
            bits(&winter) > bits(&classic) + 20,
            "{} {}",
            bits(&winter),
            bits(&classic)
        );
        let berries = (winter.instances.iter())
            .filter(|i| i.is(Shape::ClayBit) && i.color[0] > 3.0 * i.color[1])
            .count();
        assert!(berries >= 9, "{berries}");
    }
}
