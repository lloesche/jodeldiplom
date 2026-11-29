//! The marquee's bulbs as neon ([`crate::theme::BulbShape::Neon`],
//! Summer's): each bulb a ring of neon tube, every other one in the
//! palette's other colour (the palette's `on` and `glow` the first rings'
//! pink, its `rim` the others' teal), and a thin tube running along the row
//! between them, each stretch the colour of the ring it is nearest, lit
//! as the bulbs nearest it are, so the chase runs along the tube too
//! ([`row`]). A ring lit glows white-hot along its tube's middle and casts
//! its colour round it, the glow going out from the tube's surface (none
//! from its middle); unlit it is the palette's `off`, dull glass. Behind
//! each ring, a dark disc of the palette's `socket`, the board it is fixed
//! on, so the row reads on any cover.
//!
//! [`one`] and [`row`] are the bulbs' shader's maths for them on the
//! processor, held to it with the bulbs' ([`super::bulbs::REFERENCE`],
//! whose samples are in every theme's dress).

use super::bulbs::{BulbAt, Light, RowAt};
use super::helpers::mix3;
use super::marquee::REACH;
use crate::theme::Palette;

/// The ring's radius and its tube's half thickness, shares of a bulb's
/// radius.
const RING: f32 = 0.74;
const THICK: f32 = 0.13;
/// How much the board behind it covers, and its radius (a bulb's radii).
const BOARD: f32 = 0.55;
const BOARD_R: f32 = 1.12;
/// How strong the glow is, and how far from the tube (a bulb's radii) it
/// falls to a third.
const GLOW: f32 = 1.1;
const SPREAD: f32 = 0.55;
/// The tube along the row: its half thickness (a bulb's radii) and how lit
/// it is at least.
const ROW_THICK: f32 = 0.06;
const ROW_LIT: f32 = 0.25;

/// Ring `k`'s colour and its glow: pink for the even ones, teal for the
/// odd.
fn colours(k: i32, pal: &Palette) -> ([f32; 3], [f32; 3]) {
    if k.rem_euclid(2) == 1 {
        (pal.rim, pal.rim)
    } else {
        (pal.on, pal.glow)
    }
}

/// A neon ring drawn at `b` (its colour by its number), in `pal`'s.
pub fn one(b: &BulbAt, pal: &Palette) -> Light {
    let (q, r, glowing) = (b.q, b.r, b.glowing);
    let lit = glowing.min(1.0);
    let dd = q.0.hypot(q.1);
    let (on, glow) = colours(b.k, pal);
    let along = (dd - r * RING).abs();
    let d = along - r * THICK;
    let cover = (0.5 - d).clamp(0.0, 1.0);
    let x = along / (r * THICK);
    let core = (-(x * x).min(40.0)).exp();
    let col = mix3(pal.off, mix3(on, [1.0; 3], 0.75 * core * lit), lit);
    let board = (r * BOARD_R - dd + 0.5).clamp(0.0, 1.0) * BOARD;
    let back = board * (1.0 - cover);
    let over = [
        col[0] * cover + pal.socket[0] * back,
        col[1] * cover + pal.socket[1] * back,
        col[2] * cover + pal.socket[2] * back,
        cover + back,
    ];
    let y = d.max(0.0) / (r * SPREAD);
    let fade = (1.0 - dd / (r * REACH)).clamp(0.0, 1.0);
    let g = glowing * GLOW * (-(y * y).min(40.0)).exp() * fade * fade;
    Light {
        over,
        glow: glow.map(|c| c * g),
    }
}

/// The tube along the row under a pixel at `w`: thin, in the colour of the
/// nearest ring, as lit as the bulbs nearest it (a little at least), its
/// middle white-hot when lit; premultiplied.
pub fn row(w: &RowAt, pal: &Palette) -> [f32; 4] {
    let cover = (w.r * ROW_THICK - w.d.abs() + 0.5).clamp(0.0, 1.0);
    let k = (w.along + 0.5).floor() as i32;
    let (on, _) = colours(k, pal);
    let lit = ROW_LIT + (1.0 - ROW_LIT) * w.lit.min(1.0);
    let x = w.d / (w.r * ROW_THICK);
    let core = (-(x * x).min(40.0)).exp();
    let col = mix3(pal.off, mix3(on, [1.0; 3], 0.6 * core * lit), lit);
    [col[0] * cover, col[1] * cover, col[2] * cover, cover]
}

/// [`one`] and [`row`] in WGSL (`neon_one`, `neon_row`), for the bulbs'
/// shader (which gives them `BulbAt`, `RowAt`, `BulbsLight` and
/// `BULBS_REACH`).
pub fn wgsl() -> String {
    format!(
        "
const NEON_RING: f32 = {RING:?};
const NEON_THICK: f32 = {THICK:?};
const NEON_BOARD: f32 = {BOARD:?};
const NEON_BOARD_R: f32 = {BOARD_R:?};
const NEON_GLOW: f32 = {GLOW:?};
const NEON_SPREAD: f32 = {SPREAD:?};
const NEON_ROW_THICK: f32 = {ROW_THICK:?};
const NEON_ROW_LIT: f32 = {ROW_LIT:?};
{SHADER}"
    )
}

const SHADER: &str = r"
// Ring `k`'s colour, and its glow's: pink for the even, teal for the odd.
fn neon_on(k: i32, pal: array<vec4<f32>, BULB_COLORS>) -> vec3<f32> {
    if ((k % 2) + 2) % 2 == 1 {
        return pal[4].rgb;
    }
    return pal[0].rgb;
}

fn neon_glow(k: i32, pal: array<vec4<f32>, BULB_COLORS>) -> vec3<f32> {
    if ((k % 2) + 2) % 2 == 1 {
        return pal[4].rgb;
    }
    return pal[1].rgb;
}

fn neon_one(b: BulbAt, pal: array<vec4<f32>, BULB_COLORS>) -> BulbsLight {
    var o: BulbsLight;
    let q = b.q;
    let r = b.r;
    let glowing = b.glowing;
    let lit = min(glowing, 1.0);
    let dd = length(q);
    let on = neon_on(b.k, pal);
    let along = abs(dd - r * NEON_RING);
    let d = along - r * NEON_THICK;
    let cover = clamp(0.5 - d, 0.0, 1.0);
    let x = along / (r * NEON_THICK);
    let core = exp(-min(x * x, 40.0));
    let col = mix(pal[2].rgb, mix(on, vec3<f32>(1.0), 0.75 * core * lit), lit);
    let board = clamp(r * NEON_BOARD_R - dd + 0.5, 0.0, 1.0) * NEON_BOARD;
    let back = board * (1.0 - cover);
    o.over = vec4<f32>(col * cover + pal[3].rgb * back, cover + back);
    let y = max(d, 0.0) / (r * NEON_SPREAD);
    let fade = clamp(1.0 - dd / (r * BULBS_REACH), 0.0, 1.0);
    o.glow = neon_glow(b.k, pal) * (glowing * NEON_GLOW * exp(-min(y * y, 40.0)) * fade * fade);
    return o;
}

fn neon_row(w: RowAt, pal: array<vec4<f32>, BULB_COLORS>) -> vec4<f32> {
    let cover = clamp(w.r * NEON_ROW_THICK - abs(w.d) + 0.5, 0.0, 1.0);
    let on = neon_on(i32(floor(w.along + 0.5)), pal);
    let lit = NEON_ROW_LIT + (1.0 - NEON_ROW_LIT) * min(w.lit, 1.0);
    let x = w.d / (w.r * NEON_ROW_THICK);
    let core = exp(-min(x * x, 40.0));
    let col = mix(pal[2].rgb, mix(on, vec3<f32>(1.0), 0.6 * core * lit), lit);
    return vec4<f32>(col * cover, cover);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    const PAL: &Palette = &crate::theme::SUMMER.bulbs;

    /// A ring: covered on its tube, only the board in its middle, lit pink
    /// or teal by its place along the row, white-hot along its tube's
    /// middle when lit; its glow gone by the bulbs' reach. The tube along
    /// the row: thin, its colour the nearest ring's, brighter where the
    /// bulbs by it are lit.
    #[test]
    fn a_neon_ring_is_lit_pink_and_teal_in_turn() {
        let r = 20.0;
        let at = |q: (f32, f32), glowing: f32, k: i32| one(&BulbAt { q, r, glowing, k }, PAL);
        let on_tube = (r * RING, 0.0);
        let (pink, teal) = (at(on_tube, 1.0, 0), at(on_tube, 1.0, 1));
        assert!(pink.over[3] > 0.99 && teal.over[3] > 0.99);
        assert!(pink.glow[0] > pink.glow[1] && teal.glow[1] > teal.glow[0]);
        assert!(
            pink.over[0] > 0.9 && pink.over[1] > 0.8,
            "white-hot: {pink:?}"
        );
        let middle = at((0.0, 0.0), 1.0, 0);
        assert!((middle.over[3] - BOARD).abs() < 1e-4, "{middle:?}");
        let dark = at(on_tube, 0.0, 0);
        assert!(dark.over[0] < pink.over[0] * 0.5, "{dark:?}");
        assert_eq!(at((r * REACH, 0.0), 1.7, 0).glow, [0.0; 3]);
        let tube = |d: f32, along: f32, lit: f32| row(&RowAt { d, along, lit, r }, PAL);
        assert!(tube(0.0, 2.1, 1.0)[3] > 0.99 && tube(r * 0.5, 2.1, 1.0)[3] == 0.0);
        let (lit, dim) = (tube(r * 0.08, 2.1, 1.0), tube(r * 0.08, 2.1, 0.0));
        assert!(lit[0] + lit[2] > 2.0 * (dim[0] + dim[2]), "{lit:?} {dim:?}");
        let teal = tube(r * 0.08, 3.2, 1.0);
        assert!(teal[1] > teal[0] && lit[0] > lit[1], "{teal:?} {lit:?}");
    }
}
