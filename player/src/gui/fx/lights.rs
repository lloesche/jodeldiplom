//! The marquee's bulbs as a string of Christmas lights
//! ([`crate::theme::BulbShape::Lights`], Winter's), made in felt and clay
//! ([`super::crafts`]): a felt wire (the palette's socket colour) round the
//! row through the lights ([`wire`]), each light a drop of clay hanging
//! from its felt cap (the palette's rim colour), the lights in turn red,
//! green, blue, amber and magenta ([`COLORS`], the string's own), lit and
//! dimmed by the chase as the bulbs are ([`super::bulbs`]): unlit a deep
//! shade of its colour, lit bright, glowing in its own colour from within
//! and round itself.

use super::bulbs::Bulb;
use super::crafts::{color, toward, Kit};
use super::marquee::{bulb_at, Row};
use crate::gui::stage::shapes::bits::Outline;
use crate::theme::Palette;

/// The lights' colours (sRGB), one after another round the row.
pub const COLORS: [[f32; 3]; 5] = [
    [1.0, 0.14, 0.12],
    [0.12, 0.9, 0.3],
    [0.22, 0.45, 1.0],
    [1.0, 0.68, 0.1],
    [0.95, 0.22, 0.8],
];

/// What fixes the wire's hands: this, salted by each stretch's number.
const SEEDS: u32 = 4500;

/// How thick the wire is, a share of a light's radius either way.
const THICK: f32 = 0.1;

/// A Christmas light made at `b` (its colour by its number), its cap in
/// `pal`'s rim colour.
pub fn one(b: &Bulb, pal: &Palette, kit: &mut Kit) {
    let base = COLORS[b.k.rem_euclid(COLORS.len() as i32) as usize];
    kit.figure(b.at, b.r, 0.0);
    let glass = toward(base.map(|c| c * 0.25), base, b.lit());
    let drop = b.lamp(kit, ((0.0, 0.18), (0.56, 0.92)), glass, base);
    kit.put_clay(drop, Outline::Drop, std::f32::consts::PI);
    let cap = kit.felt((0.0, -0.78), (0.3, 0.2), color(pal.rim));
    kit.put_felt(cap, Outline::Box, 0.0);
}

/// The wire round the row through every light, felt of `pal`'s socket
/// colour, laid from each light to the next.
pub fn wire(row: &Row, _: &dyn Fn(i32) -> f32, pal: &Palette, kit: &mut Kit) {
    let n = 2 * (row.gaps.0 + row.gaps.1);
    for k in 0..n {
        let (a, b) = (
            bulb_at(k, row.gaps, row.ring),
            bulb_at((k + 1) % n, row.gaps, row.ring),
        );
        kit.seed(SEEDS + k as u32);
        kit.strip((a, b), row.r * THICK, color(pal.socket));
    }
}
