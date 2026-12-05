//! Fall's marquee bulbs, paper lanterns ([`crate::theme::BulbShape::Lantern`]),
//! made in felt and clay ([`super::crafts`]): a round lantern of clay, its
//! clay the palette's unlit colour going to its lit one as the chase
//! lights it, glowing from within round its candle and round itself, under
//! a felt cap and over a felt base, bronze between the socket's colour and
//! its rim's.

use super::bulbs::Bulb;
use super::crafts::{toward, Kit};
use crate::gui::stage::shapes::bits::Outline;
use crate::theme::Palette;

/// A lantern made at `b`, in `pal`'s colours.
pub fn one(b: &Bulb, pal: &Palette, kit: &mut Kit) {
    kit.figure(b.at, b.r, 0.0, false);
    let paper = toward(pal.off, pal.on, 0.25 + 0.75 * b.lit());
    let lantern = b.lamp(kit, ((0.0, 0.0), (0.8, 0.92)), paper, pal.glow);
    kit.put_clay(lantern, Outline::Box, 0.0);
    let bronze = toward(pal.socket, pal.rim, 0.5);
    let cap = kit.felt((0.0, -0.92), (0.46, 0.15), bronze);
    kit.put_felt(cap, Outline::Box, 0.0);
    let base = kit.felt((0.0, 0.94), (0.32, 0.12), bronze);
    kit.put_felt(base, Outline::Box, 0.0);
}

#[cfg(test)]
mod tests {
    use super::super::bulbs::made_for_tests::bulb;
    use super::*;
    use crate::gui::stage::gpu::Shape;

    /// A lantern's clay is warmer and brighter lit than unlit, amber, and
    /// gives off its light round its candle; its felt cap at its top and its
    /// base at its bottom.
    #[test]
    fn a_lantern_glows_amber_round_its_candle() {
        let pal = &crate::theme::FALL.bulbs;
        let (on, off) = (bulb(one, 1.0, 0, pal), bulb(one, 0.0, 0, pal));
        let (lit, dark) = (on[0], off[0]);
        assert!(lit.is(Shape::ClayBit) && lit.strain[1] > 0.7 && dark.strain[1] == 0.0);
        assert!(lit.color[0] > dark.color[0] && lit.color[1] > dark.color[1]);
        assert!(
            lit.color[0] >= lit.color[1] && lit.color[1] > lit.color[2],
            "amber: {:?}",
            lit.color
        );
        let (cap, base) = (on[1], on[2]);
        assert!(cap.is(Shape::FeltBit) && base.is(Shape::FeltBit));
        assert!(
            cap.shape[1] < 85.0 && base.shape[1] > 115.0,
            "{:?} {:?}",
            cap.shape,
            base.shape
        );
    }
}
