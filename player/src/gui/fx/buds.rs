//! The marquee's bulbs as flower buds ([`crate::theme::BulbShape::Bud`],
//! Spring's), made in felt and clay ([`super::crafts`]), opening as they
//! are lit: unlit, a bud is closed, a pointed felt bud in the palette's
//! unlit colour held in felt sepals (the palette's rim), two felt leaves
//! under it (its socket's colour); lit (the chase's light,
//! [`Bulb::glowing`]), it opens out into five felt petals in the palette's
//! lit colour round a heart of clay, glowing softly.

use super::bulbs::Bulb;
use super::crafts::{color, toward, Kit};
use super::eggs::petals;
use super::helpers::smoothstep;
use crate::gui::stage::shapes::bits::Outline;
use crate::theme::Palette;

/// The flower's heart (sRGB).
const HEART: [f32; 3] = [1.0, 0.84, 0.3];

/// A bud made at `b`, opening as it is lit, in `pal`'s colours.
pub fn one(b: &Bulb, pal: &Palette, kit: &mut Kit) {
    let open = smoothstep(0.15, 0.9, b.lit());
    kit.figure(b.at, b.r, 0.0, false);
    for side in [-1.0f32, 1.0] {
        let leaf = kit.felt((side * 0.55, 0.62), (0.18, 0.42), color(pal.socket));
        kit.put_felt(leaf, Outline::Leaf, side * 1.0);
    }
    if open < 0.35 {
        let bud = kit.felt((0.0, -0.08), (0.42, 0.66), toward(pal.off, pal.on, open));
        kit.put_felt(bud, Outline::Drop, 0.0);
        let sepals = kit.felt((0.0, 0.36), (0.36, 0.2), color(pal.rim));
        kit.put_felt(sepals, Outline::Box, 0.0);
        return;
    }
    kit.figure(b.at, b.r * (0.75 + 0.35 * open), 0.0, false);
    petals(kit, toward(pal.off, pal.on, b.lit()), open);
    let heart = b.lamp(kit, ((0.0, 0.0), (0.26, 0.26)), color(HEART), pal.glow);
    kit.put_clay(heart, Outline::Box, 0.0);
}

#[cfg(test)]
mod tests {
    use super::super::bulbs::made_for_tests::bulb;
    use super::*;
    use crate::gui::stage::gpu::Shape;

    /// Closed unlit (a felt bud in its sepals, no clay), open lit: felt
    /// petals spread round a heart of yellow clay giving off its light;
    /// felt leaves either way.
    #[test]
    fn a_bud_opens_when_lit() {
        let pal = &crate::theme::SPRING.bulbs;
        let (closed, open) = (bulb(one, 0.0, 0, pal), bulb(one, 1.0, 0, pal));
        assert!(closed.iter().all(|i| i.is(Shape::FeltBit)));
        let reach = |bits: &[crate::gui::stage::gpu::Instance]| {
            bits.iter()
                .skip(2)
                .map(|i| (i.shape[0] - 100.0).hypot(i.shape[1] - 100.0) + i.shape[3])
                .fold(0.0, f32::max)
        };
        assert!(
            reach(&open) > reach(&closed) * 1.1,
            "{} {}",
            reach(&closed),
            reach(&open)
        );
        let heart = open.last().expect("its heart");
        assert!(heart.is(Shape::ClayBit) && heart.strain[1] > 0.5);
        assert!(
            heart.color[0] > 0.6 && heart.color[2] < 0.3,
            "{:?}",
            heart.color
        );
        for bits in [&closed, &open] {
            let leaves = &bits[..2];
            assert!(leaves
                .iter()
                .all(|l| l.is(Shape::FeltBit) && l.color[1] > l.color[0]));
        }
    }
}
