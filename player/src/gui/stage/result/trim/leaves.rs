//! The diploma trimmed with a wreath of autumn leaves
//! ([`crate::theme::Trim::Leaves`], Fall's): round the seal, coming down
//! with it, two branches curving up either side from below, open at the
//! top, their leaves in pairs (one out, one in; rust, gold, olive, crimson
//! and mustard in turn, smaller towards the top), a copper berry here and
//! there ([`seal`]). Made in felt and clay over the seal's wax at its rim:
//! felt branches, felt leaves with their veins stitched, clay berries.

use super::super::super::Rgb;
use super::kit;
use crate::gui::fx::crafts::color;
use crate::gui::stage::gpu::StageFrame;
use crate::gui::stage::shapes::bits::Outline;

/// The places up each side a pair of leaves grows from.
const NODES: usize = 7;
/// How far round from straight down the branches start and how far they
/// reach (radians): open at the top.
const FROM: f32 = 0.22;
const REACH: f32 = 2.4;
/// How far out the wreath is, the seal's radii.
const RING: f32 = 1.12;
/// The leaves' colours (sRGB), in turn: rust, gold, olive, crimson,
/// mustard.
const LEAVES: [Rgb; 5] = [
    [0.72, 0.28, 0.1],
    [0.92, 0.66, 0.16],
    [0.46, 0.5, 0.16],
    [0.62, 0.12, 0.1],
    [0.82, 0.6, 0.2],
];
/// The branches' brown and the berries' copper (sRGB).
const BRANCH: Rgb = [0.32, 0.2, 0.1];
const BERRY: Rgb = [0.78, 0.42, 0.2];

/// What fixes the hands of its felt and clay: this, salted by each piece.
const SEED: u32 = 2700;

/// A place on a branch: where it is, the way up the branch, the way out.
type Branch = ((f32, f32), (f32, f32), (f32, f32));

/// Where pair `i` of a side (`side` -1 left, 1 right) sits on a wreath of
/// radius `r` round `c`, the way up its branch there and the way out.
fn on_branch(c: (f32, f32), r: f32, side: f32, i: usize) -> Branch {
    let a = FROM + REACH * i as f32 / (NODES - 1) as f32;
    let out = (side * a.sin(), a.cos());
    let at = (c.0 + out.0 * r, c.1 + out.1 * r);
    (at, (side * a.cos(), -a.sin()), out)
}

/// The seal at `c` (`radius` its radius as it is now), `shows` of it, a
/// wreath of leaves round its rim, at `unit` pixels a point.
pub(super) fn seal(d: &mut StageFrame, (c, radius): ((f32, f32), f32), (shows, unit): (f32, f32)) {
    if shows <= 0.0 {
        return;
    }
    let r = radius * RING;
    let mut kit = kit(d, unit, shows, SEED);
    for side in [-1.0f32, 1.0] {
        for i in 1..NODES {
            let (a, _, _) = on_branch(c, r, side, i - 1);
            let (b, _, _) = on_branch(c, r, side, i);
            kit.strip((a, b), 0.04 * r, color(BRANCH));
        }
        for i in 0..NODES {
            let (at, up, out) = on_branch(c, r, side, i);
            let small = 1.0 - 0.35 * i as f32 / (NODES - 1) as f32;
            let (len, thick) = (0.46 * r * small, 0.08 * r * small);
            // A pair: one leaning out, one in, both up the branch.
            for (k, lean) in [(0, 0.85f32), (1, -0.65)] {
                let dir = (up.0 + out.0 * lean, up.1 + out.1 * lean);
                let n = dir.0.hypot(dir.1).max(1e-4);
                let along = |f: f32| (at.0 + dir.0 / n * len * f, at.1 + dir.1 / n * len * f);
                let col = LEAVES[(2 * i + k + usize::from(side > 0.0) * 2) % LEAVES.len()];
                let vein = col.map(|v| v * 0.55);
                super::leaf(&mut kit, (along(0.25), along(0.9)), thick, (col, vein));
            }
            if i % 2 == 1 {
                kit.figure(at, 0.06 * r, 0.0);
                let berry = kit.clay((0.0, 0.0), (1.0, 1.0), color(BERRY));
                kit.put_clay(berry, Outline::Box, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{linear, of_role};
    use super::super::tests::diploma;
    use super::*;
    use crate::core::karaoke::result::Medal;
    use crate::gui::stage::gpu::Shape;
    use crate::gui::stage::shapes::made::role;
    use crate::theme::{CLASSIC, FALL};

    /// Fall's diploma: its seal the medal's metal as Classic's is, its border
    /// copper, a wreath of leaves round the seal (its felt leaves and
    /// branches) that Classic's has none of.
    #[test]
    fn fall_s_diploma_is_copper_with_a_leaf_wreath() {
        let gold = |theme| diploma(theme, Some(Medal::Gold), 30.0);
        let (classic, fall) = (gold(&CLASSIC), gold(&FALL));
        let seal = |f: &StageFrame| of_role(f, role::MEDAL).expect("a medal").color;
        assert_eq!(seal(&fall), seal(&classic), "the medal's gold");
        let paper = |f: &StageFrame| of_role(f, role::SHEET).expect("the sheet").color2;
        let border = FALL.diploma.border.expect("its border").0;
        assert_eq!(paper(&fall)[..3], linear(border));
        let felt = |f: &StageFrame| f.instances.iter().filter(|i| i.is(Shape::FeltBit)).count();
        assert!(
            felt(&fall) >= felt(&classic) + 2 * NODES * 2,
            "{} {}",
            felt(&fall),
            felt(&classic)
        );
    }

    /// The wreath's felt (its branches and its leaves: each one's middle
    /// and half size) round a seal at (500, 400) of radius 54, `shows` of
    /// it.
    fn wreath(shows: f32) -> Vec<[f32; 4]> {
        let mut d = StageFrame::bare(0.0, &crate::theme::FALL);
        seal(&mut d, ((500.0, 400.0), 54.0), (shows, 1.0));
        (d.instances.iter())
            .filter(|i| i.is(Shape::FeltBit))
            .map(|i| i.shape)
            .collect()
    }

    /// Nothing before the seal shows; then two branches of leaves in pairs
    /// round its rim, none over its middle nor across the top, where the
    /// wreath is open.
    #[test]
    fn a_wreath_of_leaves_rings_the_seal_open_at_the_top() {
        assert!(wreath(0.0).is_empty());
        let all = wreath(1.0);
        assert_eq!(all.len(), 2 * (NODES - 1) + 2 * NODES * 2);
        for s in &all {
            let (x, y) = (s[0], s[1]);
            let r = (x - 500.0).hypot(y - 400.0);
            assert!(r > 30.0 && r < 100.0, "{s:?}");
            assert!(y > 400.0 - 60.0 * 0.95 || (x - 500.0).abs() > 15.0, "{s:?}");
        }
    }
}
