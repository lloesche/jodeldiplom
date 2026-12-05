//! What a burst's coins are drawn as ([`Dress`], every one in
//! [`DRESSES`], a spray's by its line: [`super::Spray::dress`]), apart
//! from how they move (its [`super::Kind`]): a theme's coins are its dress
//! over the coins' motions ([`crate::theme::Coins`]). A dress takes each
//! quad drawn as a coin ([`Look::Gold`], [`Look::Coin`]) and draws it as
//! one of its own looks instead ([`Worn`], each with its drawing), picked
//! by the quad's own random number in their shares, in that look's colour
//! where it has one (else the coin's); every other quad (a sparkle, a
//! star) is as it moved. The first dress, [`PLAIN`], has no looks: the
//! coins as they move.
//!
//! A dress's looks are [`Look::Dressed`], each made in felt and clay on
//! the stage ([`Worn::made`], [`crate::gui::fx::crafts`]): a new dress is a
//! module of its own (its [`Dress`] and how each look is made) and its
//! line in [`DRESSES`], no more. Only the processor dresses a quad
//! ([`dress`]): the particles' pass never draws a coin.

use super::{Look, Make, Sprite};
use crate::gui::fx::{candy, eggs, harvest, ornaments, shells};
use crate::gui::sparks::rand;
use crate::gui::stage::palette::Rgb;

/// A look of a dress: its name, its share of the coins (a dress's shares
/// adding up to 1), its colour (none: the coin's) and how it is made in
/// felt and clay from the coin's quad.
#[derive(Debug)]
pub struct Worn {
    /// Its name.
    pub name: &'static str,
    /// Its share of the coins.
    pub share: f32,
    /// Its colour, if its own.
    pub rgb: Option<Rgb>,
    /// How it is made.
    pub made: Make,
}

/// A dress: its name and its looks.
#[derive(Debug)]
pub struct Dress {
    /// Its name.
    pub name: &'static str,
    /// Its looks.
    pub looks: &'static [Worn],
}

/// The coins as they move.
pub static PLAIN: Dress = Dress {
    name: "plain",
    looks: &[],
};

/// Every dress, by its code: a new dress is a line here.
pub static DRESSES: [&Dress; 6] = [
    &PLAIN,
    &ornaments::DRESS,
    &eggs::DRESS,
    &shells::DRESS,
    &harvest::DRESS,
    &candy::DRESS,
];

impl Dress {
    /// Its line in [`DRESSES`], as a spray says it ([`super::Spray::dress`]).
    ///
    /// # Panics
    ///
    /// If it is not in [`DRESSES`] (`every_theme_s_coins_are_a_dress_of_the_table`).
    pub fn code(&'static self) -> u8 {
        let at = DRESSES.iter().position(|d| std::ptr::eq(*d, self));
        at.expect("a dress in DRESSES") as u8
    }
}

/// The quad's random number that picks its look.
const PICK: u32 = 29;

/// Whether a quad drawn as `look` is a coin a dress draws otherwise.
fn is_coin(look: Look) -> bool {
    matches!(look, Look::Gold | Look::Coin)
}

/// `p`, quad `q` of a burst scattered by `seed`, in dress `d`: a coin as
/// one of the dress's looks (picked by the quad's random number in their
/// shares, the last taking what is left), in its colour if it has one;
/// anything else as it is.
pub fn dress(d: u8, p: Sprite, seed: u32, q: u32) -> Sprite {
    let looks = DRESSES[usize::from(d)].looks;
    if looks.is_empty() || !is_coin(p.look) {
        return p;
    }
    let u = rand(seed, q, PICK);
    let mut from = 0.0;
    let last = looks.len() - 1;
    for (i, w) in looks.iter().enumerate() {
        from += w.share;
        if u < from || i == last {
            return Sprite {
                look: Look::Dressed(d, i as u8),
                rgb: w.rgb.unwrap_or(p.rgb),
                ..p
            };
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every dress is its own line and its shares add up to 1; the plain
    /// one first, wearing nothing; a dress's code is its line; a coin in a
    /// dress is one of its looks, each made as it says
    /// ([`super::super::made`]); anything else as it is.
    #[test]
    fn every_dress_is_its_own_line() {
        assert!(DRESSES[0].looks.is_empty() && PLAIN.code() == 0);
        for (k, d) in DRESSES.iter().enumerate() {
            assert_eq!(usize::from(d.code()), k, "{}", d.name);
            if k > 0 {
                let total: f32 = d.looks.iter().map(|l| l.share).sum();
                assert!((total - 1.0).abs() < 1e-5, "{}: {total}", d.name);
            }
        }
        let coin = Sprite {
            at: (0.0, 0.0),
            half: (10.0, 10.0),
            alpha: 1.0,
            rgb: [1.0; 3],
            look: Look::Gold,
            turn: 0.0,
        };
        for d in 1..DRESSES.len() as u8 {
            let seen: std::collections::HashSet<u8> = (0..400)
                .filter_map(|q| match dress(d, coin, 7, q).look {
                    Look::Dressed(e, i) if e == d => Some(i),
                    _ => None,
                })
                .collect();
            assert_eq!(seen.len(), DRESSES[usize::from(d)].looks.len(), "{d}");
            let star = Sprite {
                look: Look::Sparkle,
                ..coin
            };
            assert_eq!(dress(d, star, 7, 3).look, Look::Sparkle);
        }
    }

    /// Every theme's coins wear a dress of the table.
    #[test]
    fn every_theme_s_coins_are_a_dress_of_the_table() {
        for t in crate::theme::THEMES {
            let d = t.coins.dress.code();
            assert!(
                std::ptr::eq(DRESSES[usize::from(d)], t.coins.dress),
                "{}",
                t.name
            );
        }
    }
}
