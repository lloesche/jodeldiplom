//! The marquee's bulbs as a neon line ([`crate::theme::BulbShape::Neon`],
//! Summer's), made in felt and clay ([`super::crafts`]): each bulb a clay
//! LED on a dark felt board (the palette's socket), every other one in the
//! palette's other colour (its `on` and `glow` the first ones' pink, its
//! `rim` the others' teal), and a thin clay tube along the row between
//! them, each stretch the colour of the LED it starts from, lit as the
//! bulbs at its ends are (a little at least), so the chase runs along the
//! tube too ([`tubes`]). Lit, the clay glows from within and round itself;
//! unlit it is the palette's `off`, dull.

use super::bulbs::Bulb;
use super::crafts::{color, toward, Kit};
use super::marquee::{bulb_at, Row};
use crate::gui::stage::shapes::bits::Outline;
use crate::theme::Palette;

/// What fixes the tubes' hands: this, salted by each tube's number.
const SEEDS: u32 = 4700;

/// How lit a tube is at least.
const ROW_LIT: f32 = 0.25;

/// LED `k`'s colour and its glow: pink for the even ones, teal for the
/// odd.
fn colours(k: i32, pal: &Palette) -> ([f32; 3], [f32; 3]) {
    if k.rem_euclid(2) == 1 {
        (pal.rim, pal.rim)
    } else {
        (pal.on, pal.glow)
    }
}

/// A neon LED made at `b` (its colour by its number), on its board, in
/// `pal`'s colours.
pub fn one(b: &Bulb, pal: &Palette, kit: &mut Kit) {
    let (on, glow) = colours(b.k, pal);
    kit.figure(b.at, b.r, 0.0);
    let board = kit
        .felt((0.0, 0.0), (0.95, 0.95), color(pal.socket))
        .height(0.5);
    kit.put_felt(board, Outline::Box, 0.0);
    let led = b.lamp(
        kit,
        ((0.0, 0.0), (0.5, 0.5)),
        toward(pal.off, on, b.lit()),
        glow,
    );
    kit.put_clay(led, Outline::Box, 0.0);
}

/// The tube along the row: from each LED to the next a thin pill of clay
/// in the first one's colour, as lit as the brighter of the two, giving off
/// its light.
pub fn tubes(row: &Row, lit_at: &dyn Fn(i32) -> f32, pal: &Palette, kit: &mut Kit) {
    let n = 2 * (row.gaps.0 + row.gaps.1);
    for k in 0..n {
        let next = (k + 1) % n;
        let (a, b) = (
            bulb_at(k, row.gaps, row.ring),
            bulb_at(next, row.gaps, row.ring),
        );
        let lit = ROW_LIT + (1.0 - ROW_LIT) * lit_at(k).max(lit_at(next)).min(1.0);
        let (on, glow) = colours(k, pal);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dy);
        if len < row.r * 2.2 {
            continue;
        }
        kit.seed(SEEDS + k as u32);
        kit.figure(((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0), 1.0, dx.atan2(-dy));
        let tube = kit
            .clay(
                (0.0, 0.0),
                (row.r * 0.16, len / 2.0 - row.r * 1.05),
                toward(pal.off, on, lit),
            )
            .emit(0.75 * lit)
            .glow(iced::Color {
                a: 0.4 * lit,
                ..color(glow)
            });
        kit.put_clay(tube, Outline::Box, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::super::bulbs::made_for_tests::bulb;
    use super::*;
    use crate::gui::stage::gpu::Shape;

    /// An LED on its felt board, pink or teal by its place along the row,
    /// giving off its light lit and dull unlit; the tubes along the row
    /// thin clay, each its LED's colour, brighter where the bulbs by it are
    /// lit.
    #[test]
    fn a_neon_ring_is_lit_pink_and_teal_in_turn() {
        let pal = &crate::theme::SUMMER.bulbs;
        let led = |glowing: f32, k: i32| bulb(one, glowing, k, pal)[1];
        let (pink, teal, dark) = (led(1.0, 0), led(1.0, 1), led(0.0, 0));
        assert!(bulb(one, 1.0, 0, pal)[0].is(Shape::FeltBit) && pink.is(Shape::ClayBit));
        assert!(pink.color[0] > pink.color[1] && teal.color[1] > teal.color[0]);
        assert!(pink.strain[1] > 0.7 && dark.strain[1] == 0.0);
        let row = Row {
            ring: [0.0, 0.0, 400.0, 200.0],
            r: 20.0,
            gaps: (4, 2),
        };
        let tubes = |lits: [f32; 12]| {
            let mut out = Vec::new();
            tubes(
                &row,
                &|k| lits[k as usize],
                pal,
                &mut Kit::new(1.0, &mut out),
            );
            out
        };
        let (lit, dim) = (tubes([1.0; 12]), tubes([0.0; 12]));
        assert_eq!(lit.len(), 12);
        assert!(lit.iter().all(|t| t.is(Shape::ClayBit) && t.shape[2] < 5.0));
        assert!(lit[0].strain[1] > 2.0 * dim[0].strain[1], "{lit:?} {dim:?}");
        assert!(lit[0].color[0] > lit[0].color[1] && lit[1].color[1] > lit[1].color[0]);
    }
}
