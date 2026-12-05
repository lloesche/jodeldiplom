//! The diploma trimmed with flowers ([`crate::theme::Trim::Flowers`],
//! Spring's): a quarter of a wreath in each of the sheet's corners, round
//! the corner and inside it, growing in along its arc as the sheet unrolls
//! past it ([`sheet`]); and a whole wreath round the seal, coming down with
//! it ([`seal`]). A wreath is a green vine along its arc, two leaves at
//! each length of it, and at every other one a flower (five petals,
//! blossom pink or lilac in turn, round a yellow heart), small white ones
//! between; made over what it trims in felt and clay (a felt vine and
//! leaves, their veins stitched, felt petals round clay hearts).

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use super::super::super::Rgb;
use super::super::{sat, ResultShown, Room};
use super::kit;
use crate::core::karaoke::result::{unrolled, Beat};
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::fx::eggs::petals;
use crate::gui::stage::gpu::StageFrame;
use crate::gui::stage::shapes::bits::Outline;

/// The flowers' two colours, the small ones' white, their hearts', the
/// leaves' and the vine's greens and the leaves' veins (sRGB).
const PETALS: [Rgb; 2] = [[0.96, 0.5, 0.68], [0.66, 0.52, 0.94]];
const SMALL: Rgb = [1.0, 0.96, 0.97];
const HEART: Rgb = [1.0, 0.8, 0.25];
const LEAF: Rgb = [0.24, 0.52, 0.22];
const VINE: Rgb = [0.2, 0.42, 0.18];
const VEIN: Rgb = [0.48, 0.74, 0.42];
/// What fixes the hands of its felt and clay: this, salted by each piece.
const SHEET_SEED: u32 = 2400;
/// How far apart the corners' seeds are (room for a wreath's lengths).
const CORNER_SEEDS: u32 = 64;
/// The seal's, past the four corners', so no two pieces share a hand.
const SEAL_SEED: u32 = SHEET_SEED + 4 * CORNER_SEEDS;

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
    for (k, ((fx, fy), (ix, iy), down, from)) in each.into_iter().enumerate() {
        let grown = sat((open - down) * 2.5);
        let at = room.at(fx, fy);
        let c = (at.0 + ix * inset, at.1 + iy * inset);
        let seed = SHEET_SEED + CORNER_SEEDS * k as u32;
        let mut kit = kit(d, room.unit, 1.0, seed);
        wreath(&mut kit, (c, r), (from, FRAC_PI_2), r * 0.3, (grown, seed));
    }
}

/// The seal at `c` (`r` its radius as it is now), `shows` of it, a wreath
/// of flowers round its rim, at `unit` pixels a point.
pub(super) fn seal(d: &mut StageFrame, (c, r): ((f32, f32), f32), (shows, unit): (f32, f32)) {
    if shows <= 0.0 {
        return;
    }
    let mut kit = kit(d, unit, shows, SEAL_SEED);
    wreath(
        &mut kit,
        (c, r * 1.12),
        (-FRAC_PI_2, TAU),
        r * 0.32,
        (1.0, SEAL_SEED),
    );
}

/// A wreath round `c`, `radius` round, along the arc from the angle `from`
/// (radians, clockwise from the right) for `span`, its flowers `size`
/// across, `grown` of it grown in along the arc, into `kit`, each length
/// of its vine and each flower with its leaves by a hand of its own from
/// `seed` (put as they grow in, so each is seeded by its place).
fn wreath(
    kit: &mut Kit,
    (c, radius): ((f32, f32), f32),
    (from, span): (f32, f32),
    size: f32,
    (grown, seed): (f32, u32),
) {
    if grown <= 0.0 {
        return;
    }
    let n = (span * radius / (size * LENGTH)).round().max(1.0) as usize;
    debug_assert!(
        2 * n < CORNER_SEEDS as usize,
        "{n} lengths outgrow their seeds"
    );
    let at = |i: usize| {
        let a = from + span * (i as f32 + 0.5) / n as f32;
        (a, (c.0 + radius * a.cos(), c.1 + radius * a.sin()))
    };
    let grows = |i: usize| sat(grown * n as f32 - i as f32);
    // The vine, from one flower to the next as far as it has grown.
    for i in 1..n {
        let g = grows(i);
        if g > 0.0 {
            let ((_, a), (_, b)) = (at(i - 1), at(i));
            let to = (a.0 + (b.0 - a.0) * g, a.1 + (b.1 - a.1) * g);
            kit.seed(seed + 2 * i as u32);
            kit.strip((a, to), size * 0.05, color(VINE));
        }
    }
    for i in 0..n {
        let g = grows(i);
        if g <= 0.0 {
            continue;
        }
        let (a, p) = at(i);
        let along = a + FRAC_PI_2;
        kit.seed(seed + 2 * i as u32 + 1);
        leaf(kit, p, along + 0.5, (size * 0.85 * g, size * 0.2 * g));
        leaf(kit, p, along + PI - 0.5, (size * 0.85 * g, size * 0.2 * g));
        if i % 2 == 0 {
            let col = PETALS[(i / 2) % 2];
            flower(kit, p, (size * 0.5 * g, a), col);
        } else {
            flower(kit, p, (size * 0.3 * g, a), SMALL);
        }
    }
}

/// A leaf from `at` the way `angle` points, `long` and `wide` (each way)
/// ([`super::leaf`]).
fn leaf(kit: &mut Kit, at: (f32, f32), angle: f32, (long, wide): (f32, f32)) {
    let to = (at.0 + angle.cos() * long, at.1 + angle.sin() * long);
    super::leaf(kit, (at, to), wide, (LEAF, VEIN));
}

/// A flower at `c`, `f` across each way, turned `turn`, in `col`: five felt
/// petals round a heart of yellow clay.
fn flower(kit: &mut Kit, c: (f32, f32), (f, turn): (f32, f32), col: Rgb) {
    kit.figure(c, f, turn);
    petals(kit, color(col), 1.0);
    let heart = kit.clay((0.0, 0.0), (0.3, 0.3), color(HEART));
    kit.put_clay(heart, Outline::Box, 0.0);
}
#[cfg(test)]
mod tests {
    use super::super::super::tests::{linear, of_role};
    use super::super::tests::diploma;
    use crate::core::karaoke::result::Medal;
    use crate::gui::stage::gpu::{Shape, StageFrame};
    use crate::gui::stage::shapes::made::role;
    use crate::theme::{CLASSIC, SPRING};

    /// Spring's diploma: its border leaf green, and flowers on it (felt
    /// petals in pink and lilac round clay hearts, felt leaves) that
    /// Classic's has none of, round the seal and in the corners.
    #[test]
    fn spring_s_diploma_is_wreathed_in_flowers() {
        let (classic, spring) = (
            diploma(&CLASSIC, Some(Medal::Gold), 30.0),
            diploma(&SPRING, Some(Medal::Gold), 30.0),
        );
        let paper = |f: &StageFrame| of_role(f, role::SHEET).expect("the sheet").color2;
        let border = SPRING.diploma.border.expect("its border").0;
        assert_eq!(paper(&spring)[..3], linear(border));
        let pink = |f: &StageFrame| {
            (f.instances.iter())
                .filter(|i| i.is(Shape::FeltBit) && i.color[0] > 0.8 && i.color[1] < 0.3)
                .count()
        };
        assert!(
            pink(&classic) == 0 && pink(&spring) > 30,
            "{}",
            pink(&spring)
        );
        let seal = f_seal(&spring);
        let near = (spring.instances.iter())
            .filter(|i| i.is(Shape::FeltBit) || i.is(Shape::ClayBit))
            .filter(|i| (i.shape[0] - seal.0).hypot(i.shape[1] - seal.1) < seal.2 * 1.6)
            .count();
        assert!(near > 40, "a wreath round the seal: {near}");
    }

    /// A wreath's first length keeps its hands as the rest grows in: what
    /// it is made of alone (grown just as far as it) is there, unchanged,
    /// in a corner half grown and in one nearly grown.
    #[test]
    fn a_wreath_s_lengths_keep_their_hands_as_it_grows() {
        // A quarter wreath 100 round, flowers 30 across: three lengths.
        let corner = |grown: f32| {
            let mut d = StageFrame::default();
            let seed = super::SHEET_SEED;
            let mut kit = super::super::kit(&mut d, 1.0, 1.0, seed);
            let arc = (0.0, std::f32::consts::FRAC_PI_2);
            super::wreath(&mut kit, ((400.0, 400.0), 100.0), arc, 30.0, (grown, seed));
            d.instances
        };
        let first = corner(1.0 / 3.0);
        assert!(!first.is_empty());
        for grown in [0.5, 0.9] {
            let all = corner(grown);
            assert!(all.len() > first.len(), "{grown}: more has grown in");
            assert!(
                all.windows(first.len()).any(|w| w == first.as_slice()),
                "{grown}: the first length moved its hands"
            );
        }
    }

    /// Where the seal is and how large.
    fn f_seal(f: &StageFrame) -> (f32, f32, f32) {
        let s = of_role(f, role::MEDAL).expect("a medal").shape;
        (s[0], s[1], s[2])
    }
}
