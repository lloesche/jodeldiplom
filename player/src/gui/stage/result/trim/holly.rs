//! The diploma trimmed with holly and snow ([`crate::theme::Trim::Holly`],
//! Winter's): snow lying along the sheet's top as it unrolls, a drift of
//! it with soft lumps; a sprig of holly at each top corner, two glossy
//! leaves and three red berries ([`sheet`]); and a sprig tucked at the
//! seal's rim, coming down with it ([`seal`]). Each drawn over what it
//! trims: the sheet and its entries, the seal's wax.

use super::super::super::{disc, pill, rgba, segment, Rgb};
use super::super::{fade, ResultShown, Room};
use crate::core::karaoke::result::Beat;
use crate::gui::stage::gpu::StageFrame;
use jodel_looks::math::hash2;

/// The snow's white, its shade, the holly's greens and its berries' red.
const SNOW: Rgb = [0.97, 0.98, 1.0];
const SNOW_SHADE: Rgb = [0.72, 0.8, 0.92];
const LEAF: Rgb = [0.07, 0.34, 0.13];
const VEIN: Rgb = [0.3, 0.6, 0.32];
const BERRY: Rgb = [0.86, 0.08, 0.1];

/// The sheet in `room` trimmed with holly and snow as `shown` is: the snow
/// and the sprigs at its corners as the paper unrolls.
pub(super) fn sheet(d: &mut StageFrame, room: &Room, shown: &ResultShown) {
    let paper = fade(shown.shown.reveal.age(Beat::Paper, shown.t), 0.5);
    if paper <= 0.0 {
        return;
    }
    snow(d, room, paper);
    let s = room.s;
    sprig(d, room.at(0.035, 0.055), (1.0, 1.6 * s), paper);
    sprig(d, room.at(0.965, 0.055), (-1.0, 1.6 * s), paper);
}

/// The seal at `c` (`r` its radius as it is now), `shows` of it, a sprig
/// of holly tucked at its rim.
pub(super) fn seal(d: &mut StageFrame, (c, r): ((f32, f32), f32), shows: f32) {
    let at = (c.0 - 0.72 * r, c.1 - 0.72 * r);
    sprig(d, at, (1.0, r * 0.14), shows);
}
/// Snow lying along the sheet's top: a band of it with lumps along it,
/// each a little apart in size, `shows` of it.
fn snow(d: &mut StageFrame, room: &Room, shows: f32) {
    let (_, _, sw, _) = room.sheet;
    let s = room.s;
    let top = room.at(0.5, 0.0);
    let band = (sw / 2.0 - 1.5 * s, 0.8 * s);
    d.instances.push(pill(
        (top.0, top.1 + 0.3 * s),
        band,
        rgba(SNOW, shows),
        rgba(SNOW_SHADE, 0.6 * shows),
        0.0,
        0.8,
        band.1,
    ));
    let lumps = ((sw - 3.0 * s) / (3.2 * s)).floor().max(1.0) as i32;
    for k in 0..=lumps {
        let x = top.0 - band.0 + (2.0 * band.0) * k as f32 / lumps as f32;
        let r = s * (1.0 + 0.9 * hash2(k, 0, 71));
        let y = top.1 + 0.4 * s - 0.5 * r;
        d.instances
            .push(disc((x, y), r, rgba(SNOW, shows), [0.0; 4], 0.0));
    }
}

/// A sprig of holly at `at`, its leaves reaching to the `side` (1 right,
/// -1 left) and down, `s` its unit, `shows` of it: two leaves, a vein down
/// each, and three berries where they meet, a glint on each.
fn sprig(d: &mut StageFrame, at: (f32, f32), (side, s): (f32, f32), shows: f32) {
    for (angle, long) in [(0.35f32, 4.2f32), (1.15, 3.6)] {
        let to = (
            at.0 + side * angle.cos() * long * s,
            at.1 + angle.sin() * long * s,
        );
        let edge = rgba(LEAF.map(|c| c * 0.6), shows);
        d.instances
            .push(segment(at, to, 1.05 * s, edge, [0.0; 4], 0.0));
        d.instances
            .push(segment(at, to, 0.85 * s, rgba(LEAF, shows), [0.0; 4], 0.0));
        let vein = rgba(VEIN, 0.8 * shows);
        d.instances
            .push(segment(at, to, 0.12 * s, vein, [0.0; 4], 0.0));
    }
    for (dx, dy) in [(-0.55f32, -0.2f32), (0.5, -0.45), (0.1, 0.45)] {
        let c = (at.0 + dx * s, at.1 + dy * s);
        let rim = rgba(BERRY.map(|v| v * 0.55), shows);
        d.instances.push(disc(c, 0.72 * s, rim, [0.0; 4], 0.0));
        d.instances
            .push(disc(c, 0.6 * s, rgba(BERRY, shows), [0.0; 4], 0.0));
        let glint = (c.0 - 0.2 * s, c.1 - 0.2 * s);
        d.instances.push(disc(
            glint,
            0.16 * s,
            rgba([1.0; 3], 0.8 * shows),
            [0.0; 4],
            0.0,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{picture, result, stage};
    use super::super::super::{Place, Tint};
    use crate::core::karaoke::result::Medal;
    use crate::gui::stage::gpu::{Shape, StageFrame};
    use crate::theme::{Theme, CLASSIC, WINTER};

    /// The diploma of a gold medal, settled, in `theme`.
    fn diploma(theme: &'static Theme) -> StageFrame {
        let mut stage = stage();
        let area = (0.0, 0.0, 1600.0, 900.0);
        let button = Place::of(&mut stage, area, 0.15, "Next");
        let pic = picture(&result(Some(Medal::Gold), true, None), 1, 30.0);
        let (frame, _) = stage
            .result(&pic, (&Tint::STAGE, theme), area, &button)
            .expect("a diploma");
        frame
    }

    /// Winter's diploma: its seal red wax where Classic's is gold, its
    /// border holly green, and snow and holly on it (more discs: the
    /// drift's lumps and the berries) that Classic's has none of.
    #[test]
    fn winter_s_diploma_is_red_wax_in_holly_and_snow() {
        let (classic, winter) = (diploma(&CLASSIC), diploma(&WINTER));
        let seal = |f: &StageFrame| {
            let i = f.instances.iter().find(|i| i.is(Shape::Seal));
            i.expect("a seal").color
        };
        let (gold, red) = (seal(&classic), seal(&winter));
        assert!(gold[1] > 0.6 && red[0] > 3.0 * red[1], "{gold:?} {red:?}");
        let paper = |f: &StageFrame| {
            let i = f.instances.iter().find(|i| i.is(Shape::Paper));
            i.expect("the sheet").color2
        };
        let border = WINTER.diploma.border.expect("its border").0;
        assert_eq!(paper(&winter)[..3], border);
        assert_ne!(paper(&classic)[..3], border);
        let discs = |f: &StageFrame| f.instances.iter().filter(|i| i.is(Shape::Disc)).count();
        assert!(
            discs(&winter) > discs(&classic) + 20,
            "{} {}",
            discs(&winter),
            discs(&classic)
        );
    }
}
