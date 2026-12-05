//! Fall's coins, the harvest ([`DRESS`], a dress over the coins' motions:
//! [`crate::gui::particles::Dress`]): wherever a gold coin would fly (the
//! fountain, the rain, the flicks, a jackpot), an acorn, a chestnut or a
//! golden leaf, a third of each, tumbling as the coin would spin (its
//! `turn`). Made in felt and clay ([`crate::gui::fx::crafts`]): an acorn of
//! clay under a felt cap, a chestnut a drop of glossy clay with its pale
//! base, a leaf of felt in the coins' colour (Fall's golds and ambers), its
//! vein stitched down its middle ([`leaf`]). Their stars and sparkles stay
//! as they are.

use iced::Color;

use super::crafts::{begin, color, toward, Kit};
use crate::gui::particles::{Dress, Sprite, Worn};
use crate::gui::stage::shapes::bits::Outline;

/// An acorn's nut, its cap, a chestnut's mahogany and its scar (sRGB).
const NUT: [f32; 3] = [0.66, 0.42, 0.16];
const CAP: [f32; 3] = [0.36, 0.25, 0.13];
const CHESTNUT: [f32; 3] = [0.42, 0.2, 0.1];
const SCAR: [f32; 3] = [0.78, 0.64, 0.45];

/// Acorns, chestnuts and golden leaves, a third each.
pub static DRESS: Dress = Dress {
    name: "harvest",
    looks: &[
        Worn {
            name: "acorn",
            share: 0.34,
            rgb: None,
            made: acorn,
        },
        Worn {
            name: "chestnut",
            share: 0.33,
            rgb: None,
            made: chestnut,
        },
        Worn {
            name: "leaf",
            share: 0.33,
            rgb: None,
            made: golden_leaf,
        },
    ],
};

/// An acorn at coin `p` (`half.x` its size), tumbling: its nut of clay
/// under a felt cap and its stalk.
fn acorn(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, p.turn);
    if !kit.shows() {
        return;
    }
    let nut = kit.clay((0.0, 0.2), (0.6, 0.74), color(NUT));
    kit.put_clay(nut, Outline::Box, 0.0);
    let cap = kit.felt((0.0, -0.32), (0.74, 0.36), color(CAP));
    kit.put_felt(cap, Outline::Box, 0.0);
    let stalk = kit.felt((0.05, -0.78), (0.08, 0.16), color(CAP));
    kit.put_felt(stalk, Outline::Box, 0.12);
}

/// A chestnut at coin `p`, tumbling: a fat drop of glossy clay, its pale
/// scar across its base.
fn chestnut(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, p.turn);
    if !kit.shows() {
        return;
    }
    let nut = kit.clay((0.0, 0.0), (0.82, 0.95), color(CHESTNUT));
    kit.put_clay(nut, Outline::Drop, 0.0);
    let scar = kit.clay((0.0, 0.62), (0.5, 0.2), color(SCAR));
    kit.put_clay(scar, Outline::Box, 0.0);
}

/// A golden leaf at coin `p`, tumbling: a felt leaf in its colour.
fn golden_leaf(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0 * 1.15, p.turn);
    if !kit.shows() {
        return;
    }
    leaf(
        kit,
        color(p.rgb),
        toward(p.rgb, [0.25, 0.12, 0.04], 0.55),
        1.0,
    );
}

/// A leaf in the figure's frame (a unit long each way, its stalk down
/// `+y`, `across` of its width as it turns edge on): felt of `fill`,
/// its vein stitched down its middle in `thread`, its stalk of felt.
pub fn leaf(kit: &mut Kit, fill: Color, thread: Color, across: f32) {
    let stalk = kit.felt((0.0, 0.92), (0.05, 0.16), thread);
    kit.put_felt(stalk, Outline::Box, 0.0);
    let blade = kit
        .felt((0.0, 0.0), (0.46 * across.clamp(0.25, 1.0), 0.86), fill)
        .stitch(thread);
    kit.put_felt(blade, Outline::Leaf, 0.0);
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, Sprite, QUADS};

    /// Coins in the harvest's dress move as the coins do (where, how large,
    /// how much, how turned); each coin an acorn, a chestnut or a leaf,
    /// about a third each, its sparkles and stars as they were.
    #[test]
    fn the_harvest_moves_as_the_coins_a_third_of_each() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let mut each = [0usize; 3];
        for c in &coins {
            let h = Spray {
                dress: DRESS.code(),
                ..*c
            };
            assert_ne!(h.dress, 0);
            for k in 0..60 {
                let t = 10.0 + k as f32 * 0.05;
                for q in 0..QUADS {
                    let (a, b) = (sprite(c, q, t), sprite(&h, q, t));
                    assert_eq!(a.is_some(), b.is_some(), "{:?} {q} {t}", c.kind);
                    let (Some(a), Some(b)) = (a, b) else {
                        continue;
                    };
                    let moved = |p: &Sprite| (p.at, p.half, p.alpha, p.turn, p.rgb);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            each[usize::from(i)] += 1;
                        }
                        other => assert_eq!(other, a.look),
                    }
                }
            }
        }
        let all: usize = each.iter().sum();
        assert!(each.iter().all(|&n| 4 * n > all), "{each:?}");
    }
}
