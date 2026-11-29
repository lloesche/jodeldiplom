//! The marquee's bulbs as a string of Christmas lights
//! ([`crate::theme::BulbShape::Lights`], Winter's): each light a glass
//! drop hanging from a cap (the palette's rim colour), wider at its
//! shoulder and narrowing to a rounded point, the lights in turn red,
//! green, blue, amber and magenta ([`COLORS`], the string's own), lit and
//! dimmed by the chase as the bulbs are ([`super::bulbs`]); unlit, a deep
//! shade of its colour; lit, bright, its heart the palette's lit colour,
//! a highlight on its shoulder, and glowing in its own colour from its
//! glass outwards (none at its middle beyond its glass's own light). The
//! wire (the palette's socket colour) runs round the row through the
//! lights, drawn under them ([`row`]). The palette's glow and unlit
//! colours are not the lights': each light glows in its own.
//!
//! [`one`] and [`row`] are the bulbs' shader's maths for them on the
//! processor, held to it with the bulbs' ([`super::bulbs::REFERENCE`],
//! whose samples are in every theme's dress).

use super::bulbs::{BulbAt, Light, RowAt};
use super::helpers::{mix3, smoothstep};
use super::marquee::REACH;
use crate::theme::Palette;
use jodel_looks::math::{round_box, v2};

/// The lights' colours (sRGB), one after another round the row.
pub const COLORS: [[f32; 3]; 5] = [
    [1.0, 0.14, 0.12],
    [0.12, 0.9, 0.3],
    [0.22, 0.45, 1.0],
    [1.0, 0.68, 0.1],
    [0.95, 0.22, 0.8],
];
/// How strong a light's glow is, and how far it reaches from the glass
/// (its fall to 1/e, a share of the radius).
const GLOW: f32 = 1.0;
const GLOW_REACH: f32 = 0.85;
/// How thick the wire is, a share of a light's radius either way.
const THICK: f32 = 0.08;

/// How far `u` (a light's radius its unit, from its middle) is from the
/// light's glass, in radii: a drop, its shoulder a little below the cap,
/// narrowing to its point.
fn glass(u: (f32, f32)) -> f32 {
    let y = u.1 - 0.15;
    let narrow = 1.0 - 0.45 * ((y + 0.2) / 1.1).clamp(0.0, 1.0);
    let half = 0.58 * narrow;
    ((u.0 / half).hypot(y / 0.92) - 1.0) * half.min(0.92)
}

/// A Christmas light drawn at `b` (its colour by its number), its cap and
/// heart in `pal`'s.
pub fn one(b: &BulbAt, pal: &Palette) -> Light {
    let (q, r, glowing, k) = (b.q, b.r, b.glowing, b.k);
    let lit = glowing.min(1.0);
    let base = COLORS[k.rem_euclid(COLORS.len() as i32) as usize];
    let u = (q.0 / r, q.1 / r);
    let sd = glass(u) * r;
    let cover = (0.5 - sd).clamp(0.0, 1.0);
    let heart = (-(u.0 * u.0 + (u.1 - 0.25) * (u.1 - 0.25)) / 0.18)
        .max(-40.0)
        .exp();
    let (hx, hy) = (u.0 + 0.22, u.1 + 0.05);
    let spec = (-(hx * hx + hy * hy) / 0.012).max(-40.0).exp() * 0.5;
    let on = mix3(base, pal.on, heart * 0.7 * lit);
    let col = mix3(base.map(|c| c * 0.22), on, lit).map(|c| c + spec);
    let cap_d = round_box(v2(u.0, u.1 + 0.88), v2(0.3, 0.2), 0.06) * r;
    let cap = (0.5 - cap_d).clamp(0.0, 1.0);
    let cap_col = pal
        .rim
        .map(|c| c * (1.2 - 0.4 * smoothstep(-0.2, 0.1, u.0)));
    let over = [
        cap_col[0] * cap + col[0] * cover * (1.0 - cap),
        cap_col[1] * cap + col[1] * cover * (1.0 - cap),
        cap_col[2] * cap + col[2] * cover * (1.0 - cap),
        cap + cover * (1.0 - cap),
    ];
    let dd = q.0.hypot(q.1);
    let x = sd.max(0.0) / (r * GLOW_REACH);
    let fade = (1.0 - dd / (r * REACH)).clamp(0.0, 1.0);
    let g = glowing * GLOW * (-x * x).exp() * fade * fade;
    Light {
        over,
        glow: base.map(|c| c * g),
    }
}

/// The wire under a pixel at `w` along the row, in `pal`'s socket colour:
/// premultiplied.
pub fn row(w: &RowAt, pal: &Palette) -> [f32; 4] {
    let on = (w.r * THICK - w.d.abs() + 0.5).clamp(0.0, 1.0);
    [
        pal.socket[0] * on,
        pal.socket[1] * on,
        pal.socket[2] * on,
        on,
    ]
}

/// [`one`] and [`row`] in WGSL (`lights_one`, `lights_row`), for the
/// bulbs' shader (which gives them `BulbAt`, `RowAt`, `BulbsLight`,
/// `round_box` and `BULBS_REACH`).
pub fn wgsl() -> String {
    let rgb = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let colors: Vec<String> = COLORS.iter().map(|&c| rgb(c)).collect();
    format!(
        "
const LIGHTS_N: i32 = {n};
const LIGHTS_COLORS = array<vec3<f32>, {n}>({colors});
const LIGHTS_GLOW: f32 = {GLOW:?};
const LIGHTS_GLOW_REACH: f32 = {GLOW_REACH:?};
const LIGHTS_THICK: f32 = {THICK:?};
{SHADER}",
        n = COLORS.len(),
        colors = colors.join(", "),
    )
}

const SHADER: &str = r"
fn lights_glass(u: vec2<f32>) -> f32 {
    let y = u.y - 0.15;
    let narrow = 1.0 - 0.45 * clamp((y + 0.2) / 1.1, 0.0, 1.0);
    let half = 0.58 * narrow;
    return (length(vec2<f32>(u.x / half, y / 0.92)) - 1.0) * min(half, 0.92);
}

fn lights_one(b: BulbAt, pal: array<vec4<f32>, BULB_COLORS>) -> BulbsLight {
    var o: BulbsLight;
    let q = b.q;
    let r = b.r;
    let glowing = b.glowing;
    let k = b.k;
    let lit = min(glowing, 1.0);
    var colors = LIGHTS_COLORS;
    let base = colors[((k % LIGHTS_N) + LIGHTS_N) % LIGHTS_N];
    let u = q / r;
    let sd = lights_glass(u) * r;
    let cover = clamp(0.5 - sd, 0.0, 1.0);
    let hu = u - vec2<f32>(0.0, 0.25);
    let heart = exp(max(-dot(hu, hu) / 0.18, -40.0));
    let h = u + vec2<f32>(0.22, 0.05);
    let spec = exp(max(-dot(h, h) / 0.012, -40.0)) * 0.5;
    let on = mix(base, pal[0].rgb, heart * 0.7 * lit);
    let col = mix(base * 0.22, on, lit) + vec3<f32>(spec);
    let cap_d = round_box(u + vec2<f32>(0.0, 0.88), vec2<f32>(0.3, 0.2), 0.06) * r;
    let cap = clamp(0.5 - cap_d, 0.0, 1.0);
    let cap_col = pal[4].rgb * (1.2 - 0.4 * smoothstep(-0.2, 0.1, u.x));
    o.over = vec4<f32>(cap_col * cap + col * cover * (1.0 - cap), cap + cover * (1.0 - cap));
    let dd = length(q);
    let x = max(sd, 0.0) / (r * LIGHTS_GLOW_REACH);
    let fade = clamp(1.0 - dd / (r * BULBS_REACH), 0.0, 1.0);
    o.glow = base * (glowing * LIGHTS_GLOW * exp(-x * x) * fade * fade);
    return o;
}

fn lights_row(w: RowAt, pal: array<vec4<f32>, BULB_COLORS>) -> vec4<f32> {
    let on = clamp(w.r * LIGHTS_THICK - abs(w.d) + 0.5, 0.0, 1.0);
    return vec4<f32>(pal[3].rgb * on, on);
}
";
