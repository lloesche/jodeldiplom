//! The marquee's bulbs as jack-o'-lanterns ([`crate::theme::BulbShape::Jack`],
//! Halloween's): each a pumpkin in the bulb's socket, its skin ribbed and
//! darker to its rim, its face carved (two eyes and a nose, triangles
//! pointing up, and a grin) glowing as its candle burns with the chase,
//! a short stalk leaning out of its top.
//!
//! [`one`] is the bulbs' shader's maths for it on the processor (`jack_one`),
//! held to it with the bulbs' ([`super::bulbs::REFERENCE`], whose samples
//! are in every theme's dress).

use super::bulbs::{socketed, spec, BulbAt, Light};
use super::helpers::{mix3, smoothstep};
use crate::theme::Palette;
use jodel_looks::math::{round_box, v2};

/// A jack-o'-lantern's skin, its candle lit and out, unlit and lit, and
/// its stalk.
const SKIN_DARK: [f32; 3] = [0.36, 0.13, 0.02];
const SKIN: [f32; 3] = [1.0, 0.5, 0.06];
const EMBERS: [f32; 3] = [0.12, 0.04, 0.0];
const CANDLE: [f32; 3] = [1.0, 0.92, 0.5];
const STALK: [f32; 3] = [0.28, 0.42, 0.12];

/// A jack-o'-lantern of radius `r` at `q` from its middle, its candle
/// `lit` (0 to 1): its skin and its face carved, glowing as its candle
/// burns.
pub fn face(q: (f32, f32), r: f32, lit: f32) -> [f32; 3] {
    let u = (q.0 / r, q.1 / r);
    let rib = 0.5 + 0.5 * (u.0 * 5.5).cos();
    let shade = (0.72 + 0.28 * rib) * (1.0 - 0.35 * smoothstep(0.3, 1.0, u.0.hypot(u.1)));
    let skin = mix3(SKIN_DARK, SKIN, 0.35 + 0.65 * lit).map(|c| c * shade);
    let tri = |cx: f32, cy: f32, k: f32| {
        let (x, y) = (u.0 - cx, u.1 - cy);
        y.max(0.866 * x.abs() - 0.5 * y) - k
    };
    let grin = ((u.0.hypot(u.1 + 0.55) - 0.85).abs() - 0.12).max(u.0.abs() - 0.6);
    let face = (tri(-0.36, -0.18, 0.1).min(tri(0.36, -0.18, 0.1)))
        .min(tri(0.0, 0.08, 0.055))
        .min(grin);
    let carved = (0.5 - face * r).clamp(0.0, 1.0);
    mix3(skin, mix3(EMBERS, CANDLE, lit), carved)
}

/// How much of a jack-o'-lantern's stalk (radius `r`) covers `q` from its
/// middle: a short stub leaning out of its top.
fn stalk(q: (f32, f32), r: f32) -> f32 {
    let (at, half) = (v2(q.0 / r - 0.06, q.1 / r + 1.18), v2(0.1, 0.17));
    let d = round_box(at, half, 0.05);
    (0.5 - d * r).clamp(0.0, 1.0)
}

/// A jack-o'-lantern drawn at `b`, in `pal`'s socket and glow, its stalk
/// over it.
pub fn one(b: &BulbAt, pal: &Palette) -> Light {
    let (q, r, glowing) = (b.q, b.r, b.glowing);
    let lit = glowing.min(1.0);
    let sp = spec(q, r) * 0.6;
    let col = face(q, r, lit).map(|c| c + sp);
    let Light { over, glow } = socketed(q, r, glowing, pal, col);
    let st = stalk(q, r);
    Light {
        over: [
            STALK[0] * st + over[0] * (1.0 - st),
            STALK[1] * st + over[1] * (1.0 - st),
            STALK[2] * st + over[2] * (1.0 - st),
            st + over[3] * (1.0 - st),
        ],
        glow,
    }
}

/// [`one`] in WGSL (`jack_one`), for the bulbs' shader (which gives it
/// `BulbAt`, `BulbsLight`, `bulbs_spec`, `bulbs_socketed` and
/// `round_box`).
pub fn wgsl() -> String {
    let colors = [SKIN_DARK, SKIN, EMBERS, CANDLE, STALK]
        .map(|c| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]))
        .join(", ");
    format!("\nconst JACK_COLORS = array<vec3<f32>, 5>({colors});\n{SHADER}")
}

const SHADER: &str = r"
fn jack_tri(u: vec2<f32>, c: vec2<f32>, k: f32) -> f32 {
    let v = u - c;
    return max(v.y, 0.866 * abs(v.x) - 0.5 * v.y) - k;
}

fn jack_face(q: vec2<f32>, r: f32, lit: f32) -> vec3<f32> {
    let u = q / r;
    let rib = 0.5 + 0.5 * cos(u.x * 5.5);
    let shade = (0.72 + 0.28 * rib) * (1.0 - 0.35 * smoothstep(0.3, 1.0, length(u)));
    let skin = mix(JACK_COLORS[0], JACK_COLORS[1], 0.35 + 0.65 * lit) * shade;
    let grin = max(abs(length(vec2<f32>(u.x, u.y + 0.55)) - 0.85) - 0.12, abs(u.x) - 0.6);
    let face = min(
        min(min(jack_tri(u, vec2<f32>(-0.36, -0.18), 0.1), jack_tri(u, vec2<f32>(0.36, -0.18), 0.1)), jack_tri(u, vec2<f32>(0.0, 0.08), 0.055)),
        grin,
    );
    let carved = clamp(0.5 - face * r, 0.0, 1.0);
    return mix(skin, mix(JACK_COLORS[2], JACK_COLORS[3], lit), carved);
}

fn jack_stalk(q: vec2<f32>, r: f32) -> f32 {
    let d = round_box(q / r - vec2<f32>(0.06, -1.18), vec2<f32>(0.1, 0.17), 0.05);
    return clamp(0.5 - d * r, 0.0, 1.0);
}

fn jack_one(b: BulbAt, pal: array<vec4<f32>, BULB_COLORS>) -> BulbsLight {
    var o: BulbsLight;
    let q = b.q;
    let r = b.r;
    let glowing = b.glowing;
    let lit = min(glowing, 1.0);
    let col = jack_face(q, r, lit) + vec3<f32>(bulbs_spec(q, r) * 0.6);
    let s = bulbs_socketed(q, r, glowing, pal, col);
    let st = jack_stalk(q, r);
    o.over = vec4<f32>(JACK_COLORS[4] * st + s.over.rgb * (1.0 - st), st + s.over.a * (1.0 - st));
    o.glow = s.glow;
    return o;
}
";
