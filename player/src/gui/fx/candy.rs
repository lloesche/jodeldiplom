//! Halloween's coins: wrapped candy in the theme's colours ([`DRESS`], a
//! dress over the coins' motions: [`crate::gui::particles::Dress`]), each
//! tumbling as the coin would spin. Made in felt and clay
//! ([`crate::gui::fx::crafts`]): a sweet of clay in its colour, its wrapper
//! twisted shut either side in felt. Their stars and sparkles stay as they
//! are.

use std::f32::consts::FRAC_PI_2;

use super::crafts::{begin, color, toward, Kit};
use crate::gui::particles::{Dress, Sprite, Worn};
use crate::gui::stage::shapes::bits::Outline;

/// Wrapped candy, every coin a sweet.
pub static DRESS: Dress = Dress {
    name: "candy",
    looks: &[Worn {
        name: "sweet",
        share: 1.0,
        rgb: None,
        made: sweet,
    }],
};

/// A sweet at coin `p` (`half.x` its size), tumbling (half its spin): a
/// pill of clay in its colour, the wrapper's two felt twists either side,
/// a little paler.
fn sweet(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0 * 0.85, p.turn * 0.5);
    if !kit.shows() {
        return;
    }
    let wrapper = toward(p.rgb, [1.0; 3], 0.35);
    for side in [-1.0f32, 1.0] {
        let twist = kit.felt((side * 0.95, 0.0), (0.32, 0.42), wrapper);
        kit.put_felt(twist, Outline::Drop, -side * FRAC_PI_2);
    }
    let body = kit.clay((0.0, 0.0), (0.72, 0.5), color(p.rgb));
    kit.put_clay(body, Outline::Box, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::coins;
    use crate::gui::particles::{sprite, Look, Spray, QUADS};

    /// Coins in the candy's dress move as the coins do, every coin a sweet
    /// in its colour, their sparkles as they were.
    #[test]
    fn every_coin_is_a_sweet_where_the_coin_would_be() {
        let c = coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77);
        let o = Spray {
            dress: DRESS.code(),
            ..c
        };
        let mut sweets = 0;
        for k in 0..40 {
            let t = 10.0 + k as f32 * 0.05;
            for q in 0..QUADS {
                let (Some(a), Some(b)) = (sprite(&c, q, t), sprite(&o, q, t)) else {
                    continue;
                };
                assert_eq!((a.at, a.half, a.turn, a.rgb), (b.at, b.half, b.turn, b.rgb));
                match a.look {
                    Look::Gold | Look::Coin => {
                        assert_eq!(b.look, Look::Dressed(DRESS.code(), 0));
                        sweets += 1;
                    }
                    other => assert_eq!(b.look, other),
                }
            }
        }
        assert!(sweets > 100, "{sweets}");
    }
}
