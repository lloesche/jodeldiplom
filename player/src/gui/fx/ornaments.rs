//! Winter's coins: glass ornaments in the theme's colours (silver and
//! red), snowflakes among them ([`DRESS`], a dress over the coins'
//! motions: [`crate::gui::particles::Dress`]). About one coin in four is a
//! snowflake, ice white, turning slowly; the rest a ball hanging from its
//! cap, swinging a little as the coin would spin. Made in felt and clay
//! ([`crate::gui::fx::crafts`]): the ball a bead of clay in the coin's
//! colour under a felt cap of gold, the snowflake a six-pointed star of
//! white felt. Their stars and sparkles stay as they are.

use super::crafts::{begin, color, toward, Kit};
use crate::gui::particles::{Dress, Sprite, Worn};
use crate::gui::stage::shapes::bits::Outline;

/// The snowflakes' ice white (sRGB).
pub const ICE: [f32; 3] = [0.9, 0.96, 1.0];

/// The caps' gold (sRGB).
const CAP: [f32; 3] = [0.85, 0.68, 0.3];

/// Glass ornaments in the coins' colour, a quarter of them snowflakes.
pub static DRESS: Dress = Dress {
    name: "ornaments",
    looks: &[
        Worn {
            name: "ornament",
            share: 0.75,
            rgb: None,
            made: ornament,
        },
        Worn {
            name: "snowflake",
            share: 0.25,
            rgb: Some(ICE),
            made: snowflake,
        },
    ],
};

/// An ornament at coin `p` (`half.x` its radius, swinging as `turn` goes
/// round): a ball of clay in its colour, its felt cap over it.
fn ornament(p: &Sprite, kit: &mut Kit) {
    let swing = 0.3 * (p.turn * 0.5).sin();
    let kit = begin(kit, p, p.half.0, swing);
    if !kit.shows() {
        return;
    }
    let ball = kit.clay((0.0, 0.12), (0.88, 0.88), color(p.rgb));
    kit.put_clay(ball, Outline::Box, 0.0);
    let cap = kit.felt((0.0, -0.82), (0.26, 0.16), toward(CAP, p.rgb, 0.15));
    kit.put_felt(cap, Outline::Box, 0.0);
}

/// A snowflake at coin `p`, turning slowly with `turn`: a six-pointed
/// star of felt in its colour.
fn snowflake(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, p.turn * 0.3);
    if !kit.shows() {
        return;
    }
    let star = kit.felt((0.0, 0.0), (1.0, 1.0), color(p.rgb));
    let points = Outline::Star {
        points: 6,
        inner: 0.38,
    };
    kit.put_felt(star, points, 0.0);
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, QUADS};

    /// Coins in the ornaments' dress move as the coins do (where, how
    /// large, how much, how turned); each coin an ornament in its colour
    /// or a snowflake in ice, its sparkles and stars as they were; some of
    /// each.
    #[test]
    fn the_ornaments_move_as_the_coins_and_some_are_snowflakes() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let (mut flakes, mut balls) = (0, 0);
        for c in &coins {
            let o = Spray {
                dress: DRESS.code(),
                rgb: [0.86, 0.08, 0.1],
                ..*c
            };
            assert_ne!(o.dress, 0);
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
                                "snowflake" => {
                                    assert_eq!(b.rgb, ICE);
                                    flakes += 1;
                                }
                                _ => balls += 1,
                            }
                        }
                        other => assert_eq!(other, a.look),
                    }
                    assert!(!matches!(b.look, Look::Gold | Look::Coin));
                }
            }
        }
        assert!(flakes > 50 && balls > 3 * flakes / 2, "{flakes} {balls}");
    }
}
