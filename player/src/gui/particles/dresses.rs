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
//! A dress's looks are [`Look::Dressed`], their codes after the lines of
//! [`super::LOOKS`] ([`look_code`]), drawn by their own functions in the
//! particles' one pipeline: a new dress is a module of its own (its
//! [`Dress`] and its drawings) and its line in [`DRESSES`], no more.
//!
//! [`dress`] is the shader's maths on the processor ([`wgsl`]: `dress_of`,
//! generated from the table, one branch a dress), held to it on the GPU
//! with the motions (`crate::gui::shader_check`, a probe a dress).

use super::{Look, Sprite, LOOKS};
use crate::gui::fx::{eggs, harvest, ornaments, shells};
use crate::gui::sparks::rand;
use crate::gui::stage::palette::Rgb;

/// A look of a dress: its name, its share of the coins (a dress's shares
/// adding up to 1) and its colour (none: the coin's); how far its quad
/// reaches each way from its middle (WGSL, from `half` and `turn`, as a
/// line of [`super::LOOKS`] says it), the function that draws it (called
/// with the pixel, its middle, `half`, its turn and its colour and how
/// much it shows) and that function's WGSL.
#[derive(Debug)]
pub struct Worn {
    /// Its name.
    pub name: &'static str,
    /// Its share of the coins.
    pub share: f32,
    /// Its colour, if its own.
    pub rgb: Option<Rgb>,
    /// How far its quad reaches.
    pub reach: &'static str,
    /// Its function's name.
    pub draw: &'static str,
    /// Its function.
    pub wgsl: &'static str,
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
pub static DRESSES: [&Dress; 5] = [
    &PLAIN,
    &ornaments::DRESS,
    &eggs::DRESS,
    &shells::DRESS,
    &harvest::DRESS,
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

/// The code of look `i` of dress `d` ([`Look::Dressed`]): after the
/// lines of [`super::LOOKS`], every dress's looks in turn.
pub fn look_code(d: u8, i: u8) -> u32 {
    let before: usize = DRESSES[..usize::from(d)]
        .iter()
        .map(|d| d.looks.len())
        .sum();
    (LOOKS.len() + before + usize::from(i)) as u32
}

/// Every dress's looks, with their codes and the names of their codes in
/// WGSL (`LOOK_` and the dress's name and the look's).
pub fn worn() -> impl Iterator<Item = (u32, String, &'static Worn)> {
    DRESSES.iter().enumerate().flat_map(|(d, dress)| {
        dress.looks.iter().enumerate().map(move |(i, w)| {
            let name = format!("LOOK_{}_{}", dress.name, w.name).to_uppercase();
            (look_code(d as u8, i as u8), name, w)
        })
    })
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

/// [`dress`] in WGSL: `dress_of(d, p, seed, q)`, a branch a dress (its
/// looks' shares and codes written in), for the particles' shader (which
/// gives it `r`, `Sp` and the looks' codes).
pub fn wgsl() -> String {
    let mut dresses = String::new();
    for (d, dress) in DRESSES.iter().enumerate().skip(1) {
        let mut picks = String::new();
        let mut from = 0.0f32;
        let last = dress.looks.len() - 1;
        for (i, w) in dress.looks.iter().enumerate() {
            from += w.share;
            let rgb = w.rgb.map_or(String::new(), |c| {
                format!(
                    "            o.rgb = vec3<f32>({:?}, {:?}, {:?});\n",
                    c[0], c[1], c[2]
                )
            });
            let code = look_code(d as u8, i as u8);
            let set = format!("            o.look = {code}u;\n{rgb}            return o;\n");
            if i == last {
                picks += &format!("        {{\n{set}        }}\n");
            } else {
                picks += &format!("        if u < {from:?} {{\n{set}        }}\n");
            }
        }
        dresses += &format!("    if d == {d}u {{\n{picks}    }}\n");
    }
    format!(
        "
// Quad `q` of a burst scattered by `seed`, as it moved (`p`), in dress
// `d`: a coin as one of its looks, picked by the quad's random number.
fn dress_of(d: u32, p: Sp, seed: u32, q: u32) -> Sp {{
    var o = p;
    if o.shows == 0u || (o.look != LOOK_GOLD && o.look != LOOK_COIN) {{
        return o;
    }}
    let u = r(seed, q, {PICK}u);
{dresses}    return o;
}}
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every dress is its own line and its shares add up to 1; the plain
    /// one first, wearing nothing; a dress's code is its line; its looks'
    /// codes follow the looks' lines, each its own, each drawn by its own
    /// function.
    #[test]
    fn every_dress_is_its_own_line() {
        assert!(DRESSES[0].looks.is_empty() && PLAIN.code() == 0);
        let mut codes = Vec::new();
        for (k, d) in DRESSES.iter().enumerate() {
            assert_eq!(usize::from(d.code()), k, "{}", d.name);
            if k > 0 {
                let total: f32 = d.looks.iter().map(|l| l.share).sum();
                assert!((total - 1.0).abs() < 1e-5, "{}: {total}", d.name);
            }
        }
        for (code, name, w) in worn() {
            assert!(w.wgsl.contains(&format!("fn {}(", w.draw)), "{name}");
            codes.push(code);
        }
        let want: Vec<u32> = (0..codes.len()).map(|i| (LOOKS.len() + i) as u32).collect();
        assert_eq!(codes, want);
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
