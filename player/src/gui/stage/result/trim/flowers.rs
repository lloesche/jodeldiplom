//! The diploma trimmed with flowers ([`crate::theme::Trim::Flowers`],
//! Spring's): a quarter of a wreath in each of the sheet's corners, round
//! the corner and inside it, growing in along its arc as the sheet unrolls
//! past it ([`sheet`]); and a whole wreath round the seal, coming down with
//! it ([`seal`]). A wreath is a green vine along its arc, two leaves at
//! each length of it, and at every other one a flower (five round petals,
//! blossom pink or lilac in turn, round a yellow heart), small white ones
//! between; drawn over what it trims, in the stage's plain discs and
//! capsules.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use super::super::super::{disc, rgba, segment, Rgb};
use super::super::{sat, ResultShown, Room};
use crate::core::karaoke::result::{unrolled, Beat};
use crate::gui::stage::gpu::StageFrame;

/// The flowers' two colours, the small ones' white, their hearts', the
/// leaves' and the vine's greens and the leaves' veins (sRGB).
const PETALS: [Rgb; 2] = [[0.96, 0.5, 0.68], [0.66, 0.52, 0.94]];
const SMALL: Rgb = [1.0, 0.96, 0.97];
const HEART: Rgb = [1.0, 0.8, 0.25];
const LEAF: Rgb = [0.24, 0.52, 0.22];
const VINE: Rgb = [0.2, 0.42, 0.18];
const VEIN: Rgb = [0.48, 0.74, 0.42];
/// A length of a wreath along its arc, in its flowers' sizes.
const LENGTH: f32 = 1.7;

/// The sheet in `room` trimmed with flowers as `shown` is: a quarter of a
/// wreath in each corner, growing in as the paper unrolls past it.
pub(super) fn sheet(d: &mut StageFrame, room: &Room, shown: &ResultShown) {
    let age = shown.shown.reveal.age(Beat::Paper, shown.t).unwrap_or(0.0);
    let open = unrolled(age) as f32;
    let (_, _, sw, sh) = room.sheet;
    let inset = 2.0 * room.s;
    let r = sw.min(sh) * 0.12;
    // Each corner: where it is on the sheet, which way is in, how far down
    // the sheet (when the front passes it), where its quarter starts.
    let each = [
        ((0.0, 0.0), (1.0, 1.0), 0.05, 0.0),
        ((1.0, 0.0), (-1.0, 1.0), 0.05, FRAC_PI_2),
        ((1.0, 1.0), (-1.0, -1.0), 0.6, PI),
        ((0.0, 1.0), (1.0, -1.0), 0.6, PI + FRAC_PI_2),
    ];
    for ((fx, fy), (ix, iy), down, from) in each {
        let grown = sat((open - down) * 2.5);
        let at = room.at(fx, fy);
        let c = (at.0 + ix * inset, at.1 + iy * inset);
        wreath(d, (c, r), (from, FRAC_PI_2), r * 0.3, (grown, 1.0));
    }
}

/// The seal at `c` (`r` its radius as it is now), `shows` of it, a wreath
/// of flowers round its rim.
pub(super) fn seal(d: &mut StageFrame, (c, r): ((f32, f32), f32), shows: f32) {
    wreath(d, (c, r * 1.12), (-FRAC_PI_2, TAU), r * 0.32, (1.0, shows));
}

/// A wreath round `c`, `radius` round, along the arc from the angle `from`
/// (radians, clockwise from the right) for `span`, its flowers `size`
/// across, `grown` of it grown in along the arc, `shows` of it showing.
fn wreath(
    d: &mut StageFrame,
    (c, radius): ((f32, f32), f32),
    (from, span): (f32, f32),
    size: f32,
    (grown, shows): (f32, f32),
) {
    if grown <= 0.0 || shows <= 0.0 {
        return;
    }
    let n = (span * radius / (size * LENGTH)).round().max(1.0) as usize;
    let at = |i: usize| {
        let a = from + span * (i as f32 + 0.5) / n as f32;
        (a, (c.0 + radius * a.cos(), c.1 + radius * a.sin()))
    };
    let grows = |i: usize| sat(grown * n as f32 - i as f32);
    // The vine, from one flower to the next as far as it has grown.
    let vine = rgba(VINE, shows);
    for i in 1..n {
        let g = grows(i);
        if g > 0.0 {
            let ((_, a), (_, b)) = (at(i - 1), at(i));
            let to = (a.0 + (b.0 - a.0) * g, a.1 + (b.1 - a.1) * g);
            d.instances
                .push(segment(a, to, size * 0.05, vine, [0.0; 4], 0.0));
        }
    }
    for i in 0..n {
        let g = grows(i);
        if g <= 0.0 {
            continue;
        }
        let (a, p) = at(i);
        let along = a + FRAC_PI_2;
        leaf(d, p, along + 0.5, (size * 0.85 * g, size * 0.2 * g), shows);
        leaf(
            d,
            p,
            along + PI - 0.5,
            (size * 0.85 * g, size * 0.2 * g),
            shows,
        );
        if i % 2 == 0 {
            let col = PETALS[(i / 2) % 2];
            flower(d, p, (size * 0.5 * g, a), col, shows);
        } else {
            flower(d, p, (size * 0.3 * g, a), SMALL, shows);
        }
    }
}

/// A leaf from `at` the way `angle` points, `long` and `wide` (each way),
/// `shows` of it ([`super::leaf`]).
fn leaf(d: &mut StageFrame, at: (f32, f32), angle: f32, (long, wide): (f32, f32), shows: f32) {
    let to = (at.0 + angle.cos() * long, at.1 + angle.sin() * long);
    super::leaf(d, (at, to), wide, (LEAF, VEIN), shows);
}

/// A flower at `c`, `f` across each way, turned `turn`, in `col`, `shows`
/// of it: five round petals round a yellow heart.
fn flower(d: &mut StageFrame, c: (f32, f32), (f, turn): (f32, f32), col: Rgb, shows: f32) {
    let rim = rgba(col.map(|v| v * 0.7), shows);
    let petal = rgba(col, shows);
    for (r, color) in [(0.46, rim), (0.4, petal)] {
        for k in 0..5 {
            let a = turn + k as f32 * TAU / 5.0;
            let at = (c.0 + 0.5 * f * a.cos(), c.1 + 0.5 * f * a.sin());
            d.instances.push(disc(at, r * f, color, [0.0; 4], 0.0));
        }
    }
    d.instances
        .push(disc(c, 0.26 * f, rgba(HEART, shows), [0.0; 4], 0.0));
}

#[cfg(test)]
mod tests {
    use super::super::tests::diploma;
    use crate::core::karaoke::result::Medal;
    use crate::gui::stage::gpu::{Shape, StageFrame};
    use crate::theme::{CLASSIC, SPRING};

    /// Spring's diploma: its border leaf green, and flowers on it (petals
    /// and hearts in pink and lilac, leaves) that Classic's has none of,
    /// round the seal and in the corners.
    #[test]
    fn spring_s_diploma_is_wreathed_in_flowers() {
        let (classic, spring) = (
            diploma(&CLASSIC, Some(Medal::Gold), 30.0),
            diploma(&SPRING, Some(Medal::Gold), 30.0),
        );
        let paper = |f: &StageFrame| {
            let i = f.instances.iter().find(|i| i.is(Shape::Paper));
            i.expect("the sheet").color2
        };
        let border = SPRING.diploma.border.expect("its border").0;
        assert_eq!(paper(&spring)[..3], border);
        let pink = |f: &StageFrame| {
            (f.instances.iter())
                .filter(|i| i.is(Shape::Disc) && i.color[0] > 0.9 && i.color[1] < 0.6)
                .count()
        };
        assert!(
            pink(&classic) == 0 && pink(&spring) > 30,
            "{}",
            pink(&spring)
        );
        let seal = f_seal(&spring);
        let near = (spring.instances.iter())
            .filter(|i| i.is(Shape::Disc))
            .filter(|i| (i.shape[0] - seal.0).hypot(i.shape[1] - seal.1) < seal.2 * 1.6)
            .count();
        assert!(near > 40, "a wreath round the seal: {near}");
    }

    /// Where the seal is and how large.
    fn f_seal(f: &StageFrame) -> (f32, f32, f32) {
        let i = f.instances.iter().find(|i| i.is(Shape::Seal));
        let s = i.expect("a seal").shape;
        (s[0], s[1], s[2])
    }
}
