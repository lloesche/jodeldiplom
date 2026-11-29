//! Fall's marquee bulbs, amber paper lanterns
//! ([`crate::theme::BulbShape::Lantern`], in each bulb's socket): a round
//! paper lantern ribbed across, darker to its sides as a ball is, its
//! paper the palette's unlit colour going to its lit one as the chase
//! lights it, glowing round the candle in it ([`paper`]), under a cap
//! with its ring and over a little base, bronze between the socket's
//! colour and its rim's ([`frame`]).
//!
//! [`one`] is the bulbs' shader's maths for it on the processor
//! (`lantern_one`, [`wgsl`]), held to it with the bulbs'
//! ([`super::bulbs::REFERENCE`], whose samples are in every theme's
//! dress).

use super::bulbs::{capped, socketed, spec, BulbAt, Light};
use super::helpers::mix3;
use crate::theme::Palette;

/// The candle's light through the paper (sRGB).
const CANDLE: [f32; 3] = [1.0, 0.9, 0.55];

/// A lantern's paper of radius `r` at `q` from its middle, its candle
/// `lit` (0 to 1), in `pal`'s unlit and lit colours.
fn paper(q: (f32, f32), r: f32, lit: f32, pal: &Palette) -> [f32; 3] {
    let u = (q.0 / r, q.1 / r);
    let ribs = 0.82 + 0.18 * (u.1 * 15.0).cos();
    let round = 1.0 - 0.45 * u.0 * u.0;
    let core = (-(u.0 * u.0 + (u.1 - 0.1) * (u.1 - 0.1)) / 0.22)
        .max(-40.0)
        .exp();
    let k = ribs * round;
    let col = mix3(pal.off, pal.on, 0.25 + 0.75 * lit).map(|c| c * k);
    mix3(col, CANDLE, core * 0.7 * lit)
}

/// How much of a lantern's frame (radius `r`) covers `q` from its middle:
/// its cap and the ring over it, and its base.
fn frame(q: (f32, f32), r: f32) -> f32 {
    use jodel_looks::math::{round_box, v2};
    let u = v2(q.0 / r, q.1 / r);
    let cap = round_box(u - v2(0.0, -1.0), v2(0.42, 0.1), 0.04);
    let base = round_box(u - v2(0.0, 1.0), v2(0.3, 0.08), 0.04);
    let ring = ((u - v2(0.0, -1.22)).length() - 0.1).abs() - 0.03;
    let d = cap.min(base).min(ring);
    (0.5 - d * r).clamp(0.0, 1.0)
}

/// A lantern drawn at `b`, in `pal`'s socket and glow, its cap and base
/// over it.
pub fn one(b: &BulbAt, pal: &Palette) -> Light {
    let (q, r, glowing) = (b.q, b.r, b.glowing);
    let sp = spec(q, r) * 0.3;
    let col = paper(q, r, glowing.min(1.0), pal).map(|c| c + sp);
    let bronze = mix3(pal.socket, pal.rim, 0.5);
    capped(socketed(q, r, glowing, pal, col), frame(q, r), bronze)
}

/// [`one`] in WGSL (`lantern_one`), for the bulbs' shader (which gives it
/// `BulbAt`, `BulbsLight`, `bulbs_spec`, `bulbs_socketed`, `bulbs_capped`
/// and `round_box`).
pub fn wgsl() -> String {
    format!(
        "
const LANTERN_CANDLE: vec3<f32> = vec3<f32>({:?}, {:?}, {:?});
{SHADER}",
        CANDLE[0], CANDLE[1], CANDLE[2]
    )
}

const SHADER: &str = r"
fn lantern_paper(q: vec2<f32>, r: f32, lit: f32, pal: array<vec4<f32>, BULB_COLORS>) -> vec3<f32> {
    let u = q / r;
    let ribs = 0.82 + 0.18 * cos(u.y * 15.0);
    let round = 1.0 - 0.45 * u.x * u.x;
    let core = exp(max(-(u.x * u.x + (u.y - 0.1) * (u.y - 0.1)) / 0.22, -40.0));
    let col = mix(pal[2].rgb, pal[0].rgb, 0.25 + 0.75 * lit) * (ribs * round);
    return mix(col, LANTERN_CANDLE, core * 0.7 * lit);
}

fn lantern_frame(q: vec2<f32>, r: f32) -> f32 {
    let u = q / r;
    let cap = round_box(u - vec2<f32>(0.0, -1.0), vec2<f32>(0.42, 0.1), 0.04);
    let base = round_box(u - vec2<f32>(0.0, 1.0), vec2<f32>(0.3, 0.08), 0.04);
    let ring = abs(length(u - vec2<f32>(0.0, -1.22)) - 0.1) - 0.03;
    let d = min(min(cap, base), ring);
    return clamp(0.5 - d * r, 0.0, 1.0);
}

fn lantern_one(b: BulbAt, pal: array<vec4<f32>, BULB_COLORS>) -> BulbsLight {
    let q = b.q;
    let r = b.r;
    let col = lantern_paper(q, r, min(b.glowing, 1.0), pal) + vec3<f32>(bulbs_spec(q, r) * 0.3);
    let bronze = mix(pal[3].rgb, pal[4].rgb, 0.5);
    return bulbs_capped(bulbs_socketed(q, r, b.glowing, pal, col), lantern_frame(q, r), bronze);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    /// A lantern glows warmer and brighter lit than unlit, brightest round
    /// its candle; its frame only at its top and bottom.
    #[test]
    fn a_lantern_glows_amber_round_its_candle() {
        let (r, pal) = (20.0, &crate::theme::FALL.bulbs);
        let (on, off) = (
            paper((0.0, 2.0), r, 1.0, pal),
            paper((0.0, 2.0), r, 0.0, pal),
        );
        assert!(on[0] > off[0] && on[1] > off[1], "{on:?} {off:?}");
        assert!(on[0] >= on[1] && on[1] > on[2], "amber: {on:?}");
        let side = paper((17.0, 2.0), r, 1.0, pal);
        assert!(side[1] < on[1], "{side:?}");
        assert_eq!(frame((0.0, 0.0), r), 0.0);
        assert!(frame((0.0, -20.0), r) > 0.9 && frame((0.0, 20.0), r) > 0.9);
    }
}
