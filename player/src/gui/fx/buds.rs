//! The marquee's bulbs as flower buds ([`crate::theme::BulbShape::Bud`],
//! Spring's), opening as they are lit: unlit, a bud is closed, a tight
//! pointed bud in the palette's unlit colour held in sepals (the
//! palette's rim), two leaves under it (its socket's colour); lit (the
//! chase's light, [`BulbAt::glowing`]), it opens out into a five-petalled
//! flower in the palette's lit colour, paler to
//! its heart, its yellow heart showing; between, half open. It glows
//! softly in the palette's glow, less than a bulb, so the flower reads.
//!
//! [`one`] is the bulbs' shader's maths for it on the processor
//! (`buds_one`), held to it with the bulbs' ([`super::bulbs::REFERENCE`],
//! whose samples are in every theme's dress).

use super::bulbs::{BulbAt, Light};
use super::helpers::{mix3, smoothstep};
use super::marquee::REACH;
use crate::theme::Palette;
use jodel_looks::math::sat;

/// The flower's heart (sRGB).
const HEART: [f32; 3] = [1.0, 0.84, 0.3];
/// How strong a bud's glow is (a bulb's is 1.3).
const GLOW: f32 = 0.55;

/// `p` turned by `a` radians.
fn turned(p: (f32, f32), a: f32) -> (f32, f32) {
    let (s, c) = a.sin_cos();
    (c * p.0 + s * p.1, -s * p.0 + c * p.1)
}

/// An ellipse's distance at `p` (radii `ab`), roughly.
fn oval(p: (f32, f32), ab: (f32, f32)) -> f32 {
    ((p.0 / ab.0).hypot(p.1 / ab.1) - 1.0) * ab.0.min(ab.1)
}

/// A bud drawn at `b`, opening as it is lit, in `pal`'s lit and unlit
/// colours, glowing softly in its glow.
pub fn one(b: &BulbAt, pal: &Palette) -> Light {
    let (q, r, glowing) = (b.q, b.r, b.glowing);
    let lit = sat(glowing);
    let open = smoothstep(0.15, 0.9, lit);
    let u = (q.0 / r, q.1 / r);
    // Two leaves under it, out to each side.
    let side = if u.0 < 0.0 { -1.0 } else { 1.0 };
    let leaf_q = turned((u.0 - side * 0.55, u.1 - 0.62), side * 0.55);
    let leaf = oval(leaf_q, (0.42, 0.17));
    let leaf_a = sat(0.5 - leaf * r);
    let rib = 1.0 - 0.25 * (1.0 - smoothstep(0.0, 0.04, leaf_q.1.abs()));
    // The petals: a closed bud, pointed at its top, opening out into five.
    let closed = oval((u.0, u.1 + 0.08), (0.42, 0.62 - 0.1 * u.1.min(0.0)));
    let rho = u.0.hypot(u.1 + 0.05);
    let th = if rho > 1e-4 {
        (u.1 + 0.05).atan2(u.0)
    } else {
        0.0
    } + std::f32::consts::FRAC_PI_2;
    let lobe = 0.5 + 0.5 * (5.0 * th).cos();
    let flower = rho - (0.5 + 0.45 * lobe.sqrt());
    let petals = closed + (flower - closed) * open;
    let petal_a = sat(0.5 - petals * r);
    let pale = 0.55 * (1.0 - smoothstep(0.1, 0.6, rho)) * open;
    let shade = 0.82 + 0.25 * (-u.0 * 0.4 - u.1 * 0.6);
    let col = mix3(pal.off, mix3(pal.on, [1.0; 3], pale), lit).map(|c| c * shade);
    let sepals = (1.0 - open) * smoothstep(0.0, 0.3, u.1);
    let col = mix3(col, pal.rim, sepals);
    let heart = (1.0 - smoothstep(0.13, 0.19, rho)) * open;
    let col = mix3(col, HEART, heart);
    let col = col.map(|c| c * (1.0 - 0.35 * smoothstep(-1.6, 0.0, petals * r)));
    let leaf_col = pal.socket.map(|c| c * rib);
    let under = leaf_a * (1.0 - petal_a);
    let over = [
        col[0] * petal_a + leaf_col[0] * under,
        col[1] * petal_a + leaf_col[1] * under,
        col[2] * petal_a + leaf_col[2] * under,
        petal_a + under,
    ];
    let dd = q.0.hypot(q.1);
    let x = (dd - r * 0.5).max(0.0) / (r * 1.3);
    let fade = (1.0 - dd / (r * REACH)).clamp(0.0, 1.0);
    let g = glowing * GLOW * (-x * x).exp() * fade * fade;
    Light {
        over,
        glow: pal.glow.map(|c| c * g),
    }
}

/// [`one`] in WGSL (`buds_one`), for the bulbs' shader (which gives it
/// `BulbAt`, `BulbsLight` and `BULBS_REACH`).
pub fn wgsl() -> String {
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    format!(
        "
const BUDS_HEART: vec3<f32> = {};
const BUDS_GLOW: f32 = {GLOW:?};
{SHADER}",
        v3(HEART)
    )
}

const SHADER: &str = r"
fn buds_turned(p: vec2<f32>, a: f32) -> vec2<f32> {
    let s = sin(a);
    let c = cos(a);
    return vec2<f32>(c * p.x + s * p.y, -s * p.x + c * p.y);
}

fn buds_oval(p: vec2<f32>, ab: vec2<f32>) -> f32 {
    return (length(p / ab) - 1.0) * min(ab.x, ab.y);
}

fn buds_one(b: BulbAt, pal: array<vec4<f32>, BULB_COLORS>) -> BulbsLight {
    var o: BulbsLight;
    let q = b.q;
    let r = b.r;
    let glowing = b.glowing;
    let lit = clamp(glowing, 0.0, 1.0);
    let open = smoothstep(0.15, 0.9, lit);
    let u = q / r;
    var side = 1.0;
    if u.x < 0.0 {
        side = -1.0;
    }
    let leaf_q = buds_turned(vec2<f32>(u.x - side * 0.55, u.y - 0.62), side * 0.55);
    let leaf = buds_oval(leaf_q, vec2<f32>(0.42, 0.17));
    let leaf_a = clamp(0.5 - leaf * r, 0.0, 1.0);
    let rib = 1.0 - 0.25 * (1.0 - smoothstep(0.0, 0.04, abs(leaf_q.y)));
    let closed = buds_oval(vec2<f32>(u.x, u.y + 0.08), vec2<f32>(0.42, 0.62 - 0.1 * min(u.y, 0.0)));
    let rho = length(vec2<f32>(u.x, u.y + 0.05));
    var th = 1.5707964;
    if rho > 1e-4 {
        th = atan2(u.y + 0.05, u.x) + 1.5707964;
    }
    let lobe = 0.5 + 0.5 * cos(5.0 * th);
    let flower = rho - (0.5 + 0.45 * sqrt(lobe));
    let petals = closed + (flower - closed) * open;
    let petal_a = clamp(0.5 - petals * r, 0.0, 1.0);
    let pale = 0.55 * (1.0 - smoothstep(0.1, 0.6, rho)) * open;
    let shade = 0.82 + 0.25 * (-u.x * 0.4 - u.y * 0.6);
    var col = mix(pal[2].rgb, mix(pal[0].rgb, vec3<f32>(1.0), pale), lit) * shade;
    let sepals = (1.0 - open) * smoothstep(0.0, 0.3, u.y);
    col = mix(col, pal[4].rgb, sepals);
    let heart = (1.0 - smoothstep(0.13, 0.19, rho)) * open;
    col = mix(col, BUDS_HEART, heart);
    col = col * (1.0 - 0.35 * smoothstep(-1.6, 0.0, petals * r));
    let leaf_col = pal[3].rgb * rib;
    let under = leaf_a * (1.0 - petal_a);
    o.over = vec4<f32>(col * petal_a + leaf_col * under, petal_a + under);
    let dd = length(q);
    let x = max(dd - r * 0.5, 0.0) / (r * 1.3);
    let fade = clamp(1.0 - dd / (r * BULBS_REACH), 0.0, 1.0);
    o.glow = pal[1].rgb * (glowing * BUDS_GLOW * exp(-x * x) * fade * fade);
    return o;
}
";

#[cfg(test)]
mod tests {
    use super::*;

    const PAL: Palette = Palette {
        on: [1.0, 0.7, 0.85],
        glow: [1.0, 0.8, 0.6],
        off: [0.5, 0.35, 0.45],
        socket: [0.36, 0.66, 0.3],
        rim: [0.44, 0.74, 0.34],
    };

    fn at(q: (f32, f32), glowing: f32) -> [f32; 4] {
        let b = BulbAt {
            q,
            r: 20.0,
            glowing,
            k: 0,
        };
        one(&b, &PAL).over
    }

    /// How much of a bulb's disc (radius 20) the bud's petals cover at
    /// `lit`, counted on a grid.
    fn spread(lit: f32) -> usize {
        let mut n = 0;
        for i in -30..=30 {
            for j in -30..=10 {
                let c = at((i as f32, j as f32), lit);
                let green = c[1] > c[0] * 1.2;
                n += usize::from(c[3] > 0.5 && !green);
            }
        }
        n
    }

    /// Closed unlit, open lit: the petals spread wider, its heart yellow;
    /// leaves either way; every value within bounds.
    #[test]
    fn a_bud_opens_when_lit() {
        let (closed, open) = (spread(0.0), spread(1.0));
        assert!(open > closed * 3 / 2, "{closed} {open}");
        let heart = at((0.0, -1.0), 1.0);
        assert!(heart[0] > 0.8 && heart[2] < 0.5, "{heart:?}");
        let leaf = at((11.0, 12.4), 0.0);
        assert!(leaf[3] > 0.9 && leaf[1] > leaf[0], "{leaf:?}");
        for k in 0..2000 {
            let f = k as f32;
            let q = (
                (f * 0.613).fract() * 60.0 - 30.0,
                (f * 0.377).fract() * 60.0 - 30.0,
            );
            let c = at(q, (f * 0.291).fract() * 1.5);
            assert!(
                c.iter().all(|v| v.is_finite() && (0.0..=1.2).contains(v)),
                "{c:?}"
            );
            assert!(c[3] <= 1.0 + 1e-6);
        }
    }
}
