//! Summer's coins: scallop shells in the theme's colours and starfish
//! among them ([`DRESS`], a dress over the coins' motions:
//! [`crate::gui::particles::Dress`]). Half the coins are a shell, half a
//! starfish in coral; each tumbles (a third of the coin's spin) and flips
//! as a coin would (narrowing as it turns edge on). Made in felt and clay
//! ([`crate::gui::fx::crafts`]): the shell a fan of clay, its hinge a bead;
//! the starfish a five-armed star of clay with paler clay beads along its
//! arms. Their stars and sparkles stay as they are.

use std::f32::consts::{PI, TAU};

use super::crafts::{begin, color, toward, Kit};
use crate::gui::particles::{Dress, Sprite, Worn};
use crate::gui::stage::shapes::bits::Outline;

/// The starfish's coral (sRGB).
pub const CORAL: [f32; 3] = [1.0, 0.5, 0.28];

/// Seashells in the coins' colour, half of them starfish in coral.
pub static DRESS: Dress = Dress {
    name: "shells",
    looks: &[
        Worn {
            name: "shell",
            share: 0.5,
            rgb: None,
            made: shell,
        },
        Worn {
            name: "starfish",
            share: 0.5,
            rgb: Some(CORAL),
            made: starfish,
        },
    ],
};

/// How wide a coin `p` turning edge on still is (a tenth at least).
fn width(p: &Sprite) -> f32 {
    (p.turn * 0.5).cos().abs().max(0.1)
}

/// A scallop shell at coin `p` (`half.x` its radius): a fan of clay in
/// its colour, its point the hinge, ribs of paler clay pressed into it
/// from the hinge out, two little ears of clay at it.
fn shell(p: &Sprite, kit: &mut Kit) {
    let w = 0.5 + 0.5 * width(p);
    let kit = begin(kit, p, p.half.0, p.turn * 0.33);
    if !kit.shows() {
        return;
    }
    let fan = kit.clay((0.0, -0.05), (0.98 * w, 0.92), color(p.rgb));
    kit.put_clay(fan, Outline::Drop, PI);
    let rib = toward(p.rgb, [1.0, 0.97, 0.9], 0.4);
    for k in 0..5 {
        let a = (k as f32 - 2.0) * 0.42 * w;
        let (s, c) = a.sin_cos();
        let ridge = kit
            .clay((s * 0.48, 0.85 - c * 0.48), (0.055, 0.4), rib)
            .height(0.35);
        kit.put_clay(ridge, Outline::Box, a);
    }
    let ears = kit.clay((0.0, 0.8), (0.36 * w, 0.13), toward(p.rgb, [0.0; 3], 0.15));
    kit.put_clay(ears, Outline::Box, 0.0);
}

/// A starfish at coin `p`: a five-armed star of clay in its colour, a
/// paler bead along each arm.
fn starfish(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0 * (0.6 + 0.4 * width(p)), p.turn * 0.33);
    if !kit.shows() {
        return;
    }
    let star = kit.clay((0.0, 0.0), (1.05, 1.05), color(p.rgb));
    let arms = Outline::Star {
        points: 5,
        inner: 0.42,
    };
    kit.put_clay(star, arms, 0.0);
    let pale = toward(p.rgb, [1.0, 0.95, 0.85], 0.55);
    for k in 0..5 {
        let a = k as f32 * TAU / 5.0;
        let bead = kit.clay((a.sin() * 0.5, -a.cos() * 0.5), (0.11, 0.11), pale);
        kit.put_clay(bead, Outline::Box, 0.0);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, QUADS};

    /// Coins in the shells' dress move as the coins do (where, how large,
    /// how much, how turned); each coin a shell in its colour or a starfish
    /// in coral, about half each, its sparkles and stars as they were.
    #[test]
    fn the_coins_are_shells_and_starfish_where_the_coins_would_be() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let (mut stars, mut shells) = (0, 0);
        for c in &coins {
            let o = Spray {
                dress: DRESS.code(),
                rgb: [1.0, 0.8, 0.64],
                ..*c
            };
            for k in 0..60 {
                let t = 10.0 + k as f32 * 0.05;
                for q in 0..QUADS {
                    let (a, b) = (sprite(c, q, t), sprite(&o, q, t));
                    assert_eq!(a.is_some(), b.is_some(), "{:?} {q} {t}", c.kind);
                    let (Some(a), Some(b)) = (a, b) else {
                        continue;
                    };
                    let moved = |p: &crate::gui::particles::Sprite| (p.at, p.half, p.alpha, p.turn);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            match DRESS.looks[usize::from(i)].name {
                                "starfish" => {
                                    assert_eq!(b.rgb, CORAL);
                                    stars += 1;
                                }
                                _ => shells += 1,
                            }
                        }
                        other => assert_eq!(other, a.look),
                    }
                    assert!(!matches!(b.look, Look::Gold | Look::Coin));
                }
            }
        }
        assert!(stars > 100 && shells > 100, "{stars} {shells}");
        assert!(stars < 2 * shells && shells < 2 * stars, "{stars} {shells}");
    }
}
