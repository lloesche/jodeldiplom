//! The marquee's bulbs as jack-o'-lanterns ([`crate::theme::BulbShape::Jack`],
//! Halloween's), made in felt and clay ([`super::crafts`]): each a pumpkin
//! of clay (a wide lobe behind, a tall one in front), its skin going from
//! dark to the pumpkin's orange as its candle burns with the chase, glowing
//! from within and round itself; its face cut in felt (two eyes, triangles
//! pointing up, and a grin), from embers to candle light as it is lit; a
//! felt stalk leaning out of its top.

use super::bulbs::Bulb;
use super::crafts::{color, toward, Kit};
use crate::gui::stage::shapes::bits::Outline;
use crate::theme::Palette;

/// A jack-o'-lantern's skin dark and lit, its face with its candle out
/// and burning, and its stalk (sRGB).
const SKIN_DARK: [f32; 3] = [0.36, 0.13, 0.02];
const SKIN: [f32; 3] = [1.0, 0.5, 0.06];
const EMBERS: [f32; 3] = [0.16, 0.06, 0.02];
const CANDLE: [f32; 3] = [1.0, 0.86, 0.35];
const STALK: [f32; 3] = [0.28, 0.42, 0.12];

/// A jack-o'-lantern made at `b`, glowing in `pal`'s glow.
pub fn one(b: &Bulb, pal: &Palette, kit: &mut Kit) {
    let lit = b.lit();
    kit.figure(b.at, b.r, 0.0, false);
    let stalk = kit.felt((0.1, -0.86), (0.12, 0.22), color(STALK));
    kit.put_felt(stalk, Outline::Box, 0.3);
    let skin = toward(SKIN_DARK, SKIN, 0.35 + 0.65 * lit);
    let wide = b.lamp(kit, ((0.0, 0.06), (1.12, 0.8)), skin, pal.glow);
    kit.put_clay(wide, Outline::Box, 0.0);
    let tall = b.lamp(kit, ((0.0, 0.0), (0.62, 0.9)), skin, pal.glow);
    kit.put_clay(tall, Outline::Box, 0.0);
    let face = toward(EMBERS, CANDLE, lit);
    let eye = Outline::Star {
        points: 3,
        inner: 0.5,
    };
    for side in [-1.0f32, 1.0] {
        let e = kit.felt((side * 0.36, -0.12), (0.2, 0.2), face).height(0.4);
        kit.put_felt(e, eye, 0.0);
    }
    let grin = kit.felt((0.0, 0.4), (0.44, 0.11), face).height(0.4);
    kit.put_felt(grin, Outline::Box, 0.0);
}
