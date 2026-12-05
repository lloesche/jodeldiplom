//! Spring's coins: pastel eggs and blossoms ([`DRESS`], a dress over the
//! coins' motions: [`crate::gui::particles::Dress`]). About half the coins
//! are eggs in the spray's pastel (the theme's coins' colours,
//! [`PASTELS`]), tumbling over as the coin would spin; the rest blossoms,
//! pinkish white, turning. Made in felt and clay
//! ([`crate::gui::fx::crafts`]): an egg of pastel clay; a blossom's five
//! petals of felt round a heart of yellow clay. Their stars and sparkles
//! stay as they are.

use super::crafts::{begin, color, Kit};
use crate::gui::particles::{Dress, Sprite, Worn};
use crate::gui::stage::palette::Rgb;
use crate::gui::stage::shapes::bits::Outline;

/// The pastels the coins come in (sRGB), a spray's one by its seed:
/// blossom pink, sky, mint, buttercup, lilac.
pub const PASTELS: [Rgb; 5] = [
    [1.0, 0.76, 0.86],
    [0.72, 0.88, 1.0],
    [0.76, 1.0, 0.8],
    [1.0, 0.94, 0.62],
    [0.86, 0.76, 1.0],
];

/// A blossom's pinkish white (sRGB).
pub const BLOSSOM: Rgb = [1.0, 0.86, 0.92];

/// A blossom's heart (sRGB).
const HEART: Rgb = [1.0, 0.8, 0.25];

/// Pastel eggs in the coins' colour, about half of them blossoms.
pub static DRESS: Dress = Dress {
    name: "eggs",
    looks: &[
        Worn {
            name: "egg",
            share: 0.55,
            rgb: None,
            made: egg,
        },
        Worn {
            name: "blossom",
            share: 0.45,
            rgb: Some(BLOSSOM),
            made: blossom,
        },
    ],
};

/// An egg at coin `p` (`half.x` its size), tumbling over (a third of its
/// spin), its width breathing as it rolls: pastel clay.
fn egg(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, p.turn * 0.35);
    if !kit.shows() {
        return;
    }
    let roll = 0.8 + 0.2 * p.turn.cos().abs();
    let shell = kit.clay((0.0, 0.0), (0.72 * roll, 0.95), color(p.rgb));
    kit.put_clay(shell, Outline::Box, 0.0);
}

/// A blossom at coin `p`, turning (half its spin): five felt petals in its
/// colour round a heart of clay.
pub fn blossom(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, p.turn * 0.5);
    if !kit.shows() {
        return;
    }
    petals(kit, color(p.rgb), 1.0);
    let heart = kit.clay((0.0, 0.0), (0.3, 0.3), color(HEART));
    kit.put_clay(heart, Outline::Box, 0.0);
}

/// Five felt petals of `fill` round the figure's middle, `open` (0 to 1)
/// of the way out: a flower's, a bud's opening.
pub fn petals(kit: &mut Kit, fill: iced::Color, open: f32) {
    for k in 0..5 {
        let a = k as f32 * std::f32::consts::TAU / 5.0;
        let out = 0.22 + 0.32 * open;
        let at = (a.sin() * out, -a.cos() * out);
        let petal = kit.felt(at, (0.3 + 0.08 * open, 0.25 + 0.3 * open), fill);
        kit.put_felt(petal, Outline::Drop, a + std::f32::consts::PI);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, Sprite, QUADS};

    /// Coins in the eggs' dress move as the coins do (where, how large, how
    /// much, how turned), every burst of them; each coin an egg in the
    /// spray's pastel or a blossom in its own white, its sparkles and stars
    /// as they were; some of each.
    #[test]
    fn the_coins_are_eggs_and_blossoms() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let (mut eggs, mut blossoms) = (0, 0);
        for c in &coins {
            let o = Spray {
                dress: DRESS.code(),
                rgb: PASTELS[1],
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
                    let moved = |p: &Sprite| (p.at, p.half, p.alpha, p.turn);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            match DRESS.looks[usize::from(i)].name {
                                "blossom" => {
                                    assert_eq!(b.rgb, BLOSSOM);
                                    blossoms += 1;
                                }
                                _ => eggs += 1,
                            }
                        }
                        other => assert_eq!(other, a.look),
                    }
                    assert!(!matches!(b.look, Look::Gold | Look::Coin));
                }
            }
        }
        assert!(eggs > 50 && blossoms > 50, "{eggs} {blossoms}");
    }
}
