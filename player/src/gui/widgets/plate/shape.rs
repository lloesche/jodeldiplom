//! The processor's twins of the plates' shapes and material maths
//! (`shape.wgsl`, the menus' and the stage's alike): each of its functions
//! but the value noise (only the clay's mottle reads it, a colour), that
//! the shader checks hold the GPU's to, in both pipelines' shaders
//! ([`crate::gui::shader_check`]).

use super::{HARMONICS, THREAD_HALF, THREAD_SOFT};

/// How far `p` (from the middle) is outside a box of half size `half` with
/// corners `r` (negative inside).
pub fn round_box(p: [f32; 2], half: [f32; 2], r: f32) -> f32 {
    let q = [p[0].abs() - half[0] + r, p[1].abs() - half[1] + r];
    (q[0].max(0.0)).hypot(q[1].max(0.0)) + q[0].max(q[1]).min(0.0) - r
}

fn hash_u(x: u32) -> u32 {
    let v = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

/// Four numbers in 0..1 for cell `c` and key `k`.
pub fn h4(c: [i32; 2], k: u32) -> [f32; 4] {
    let a = hash_u(
        ((c[0] as u32).wrapping_mul(73_856_093))
            ^ ((c[1] as u32).wrapping_mul(19_349_663))
            ^ k.wrapping_mul(83_492_791),
    );
    let b = hash_u(a);
    let d = hash_u(b);
    let e = hash_u(d);
    [a, b, d, e].map(|v| (v >> 8) as f32 / 16_777_216.0)
}

/// The angle of `(x, y)`, as atan2 has it, and 0 for the zero vector.
pub fn angle(y: f32, x: f32) -> f32 {
    let zero = y.abs() + x.abs() < 1e-12;
    y.atan2(if zero { 1.0 } else { x })
}

/// Where along a rounded box's outline `q` lies (arc length from the top
/// left of its top edge, clockwise), and the outline's length.
pub fn perimeter(q: [f32; 2], hh: [f32; 2], r: f32) -> [f32; 2] {
    let a = [(hh[0] - r).max(0.0), (hh[1] - r).max(0.0)];
    let (lt, ls, arc) = (2.0 * a[0], 2.0 * a[1], std::f32::consts::FRAC_PI_2 * r);
    let total = 2.0 * lt + 2.0 * ls + 4.0 * arc;
    let s = if q[0] > a[0] && q[1] < -a[1] {
        let v = [q[0] - a[0], q[1] + a[1]];
        lt + angle(v[0], -v[1]) * r
    } else if q[0] > a[0] && q[1] > a[1] {
        let v = [q[0] - a[0], q[1] - a[1]];
        lt + arc + ls + angle(v[1], v[0]) * r
    } else if q[0] < -a[0] && q[1] > a[1] {
        let v = [q[0] + a[0], q[1] - a[1]];
        2.0 * lt + 2.0 * arc + ls + angle(-v[0], v[1]) * r
    } else if q[0] < -a[0] && q[1] < -a[1] {
        let v = [q[0] + a[0], q[1] + a[1]];
        2.0 * lt + 3.0 * arc + 2.0 * ls + angle(-v[1], -v[0]) * r
    } else {
        let (dx, dy) = (hh[0] - q[0].abs(), hh[1] - q[1].abs());
        if dy <= dx {
            if q[1] < 0.0 {
                q[0] + a[0]
            } else {
                2.0 * arc + lt + ls + (a[0] - q[0])
            }
        } else if q[0] > 0.0 {
            lt + arc + (q[1] + a[1])
        } else {
            2.0 * lt + 3.0 * arc + ls + (a[1] - q[1])
        }
    };
    [s, total]
}

/// How far a hand-shaped outline lies out at `rel` (over the half size).
pub fn wobble(rel: [f32; 2], seed: u32, amount: f32) -> f32 {
    let th = angle(rel[1], rel[0]);
    let ph = h4([seed as i32, 3], 1).map(|v| v * std::f32::consts::TAU);
    ((2.0 * th + ph[0]).sin() * HARMONICS[0]
        + (3.0 * th + ph[1]).sin() * HARMONICS[1]
        + (5.0 * th + ph[2]).sin() * HARMONICS[2])
        * amount
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The body's height (0 to 1) `inside` its edge: a bevel, or a rolled edge.
pub fn profile(inside: f32, bevel: f32, roll: f32) -> f32 {
    if roll > 0.0 {
        let tr = inside / roll;
        let tc = tr.clamp(0.0, 1.0);
        return (1.0 - (1.0 - tc) * (1.0 - tc)).sqrt() * (1.0 - 0.3 * smoothstep(1.0, 2.6, tr));
    }
    let t = (inside / bevel.max(1e-3)).clamp(0.0, 1.0);
    (1.0 - (1.0 - t) * (1.0 - t)).sqrt()
}

/// A thumb's dent at `rel` on a body of half size `half`.
pub fn dent(rel: [f32; 2], half: [f32; 2], r4: [f32; 4], scale: f32) -> f32 {
    let side = if r4[0] > 0.5 { 1.0 } else { -1.0 };
    let at = [
        side * (half[0] - half[1] * 0.9).max(half[0] * 0.45),
        (r4[1] - 0.5) * half[1] * 0.4,
    ];
    let ang = r4[2] * std::f32::consts::PI;
    let v = [rel[0] - at[0], rel[1] - at[1]];
    let (s, c) = ang.sin_cos();
    let rot = [v[0] * c + v[1] * s, -v[0] * s + v[1] * c];
    let e = (rot[0] / (7.0 * scale)).hypot(rot[1] / (5.0 * scale));
    let bowl = (1.0 - e * e).max(0.0);
    bowl * bowl
}

/// The line a piece's stitches run along: half its size and its corners,
/// for a piece of half size `half`, corners `r` (no more than its half
/// size), its stitches `inset` in from its edge.
pub fn stitch_line(half: [f32; 2], r: f32, inset: f32) -> ([f32; 2], f32) {
    let r = r.min(half[0]).min(half[1]);
    (
        [(half[0] - inset).max(1.0), (half[1] - inset).max(1.0)],
        (r - inset).max(1.0),
    )
}

/// A running stitch at `rel`: (thread, raised, hole, twist).
pub fn stitch(rel: [f32; 2], hh: [f32; 2], rr: f32, wob: f32, scale: f32) -> [f32; 4] {
    let din = round_box(rel, hh, rr) + wob;
    let per = perimeter(rel, hh, rr);
    let n = (per[1] / (7.0 * scale)).round().max(1.0);
    let period = per[1] / n;
    let dash = period * 0.58;
    let w = THREAD_HALF * scale;
    let t = per[0] / period;
    let along = (t - t.floor() - 0.5) * period;
    let cap = (along.abs() - (dash * 0.5 - w)).max(0.0).hypot(din) - w;
    let raised = (-cap / w).clamp(0.0, 1.0);
    let thread = (THREAD_SOFT - cap).clamp(0.0, 1.0);
    let hole = (1.0 - smoothstep(0.0, 1.2 * scale, (along.abs() - dash * 0.5).hypot(din)))
        * (1.0 - thread);
    let twist = 0.85 + 0.15 * ((along + din) * 2.2 / scale).sin();
    [thread, raised, hole, twist]
}

/// The light on a surface of normal `n`: (how bright, the sheen).
pub fn light(n: [f32; 3], spec: f32, shin: f32) -> [f32; 2] {
    let norm = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|c| c / l)
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let l = norm([-0.42, -0.62, 0.66]);
    let k = 0.42 + 0.58 * (dot(n, l) / l[2]).clamp(0.0, 1.6);
    let hv = norm([l[0], l[1], l[2] + 1.0]);
    [k, dot(n, hv).max(1e-4).powf(shin) * spec]
}

/// The light a surface lit as `lit` gives off from within (`emit`):
/// its colour `albedo` shining through, brightest on its `dome`.
pub fn lamp(lit: [f32; 3], albedo: [f32; 3], emit: f32, dome: f32) -> [f32; 3] {
    let e = emit.clamp(0.0, 1.0);
    let k = 0.75 + 0.6 * dome.clamp(0.0, 1.0);
    [0, 1, 2].map(|i| lit[i] + (albedo[i] * k - lit[i]) * e)
}

/// The shader's `plate_body`: how far `rel` lies outside a piece's
/// outline, how high it stands there (no swatch), and its wobble. Its
/// arguments are the shader's, one for one.
#[allow(clippy::too_many_arguments)]
pub fn body(
    rel: [f32; 2],
    half: [f32; 2],
    r: f32,
    seed: u32,
    hand: [f32; 4],
    height: f32,
    felt: bool,
    scale: f32,
) -> [f32; 3] {
    let wob = if hand[0] > 0.0 {
        wobble(
            [rel[0] / half[0].max(1.0), rel[1] / half[1].max(1.0)],
            seed,
            hand[0],
        )
    } else {
        0.0
    };
    let d = round_box(rel, half, r) + wob;
    let mut bevel = if felt {
        5.0 * scale
    } else {
        (half[0].min(half[1]) * 0.95).min(14.0 * scale)
    };
    if height < 0.0 {
        bevel = half[0].min(half[1]).min(4.0 * scale);
    }
    let mut h = height * profile(-d, bevel, hand[1]);
    if hand[2] > 0.0 {
        h -= hand[2] * dent(rel, half, h4([seed as i32, 11], 2), scale);
    }
    [d, h, wob]
}

/// The shader's `plate_fuzzy`: felt's cover and its stray fibre.
pub fn fuzzy(d: f32, fibre_h: f32, fibre: f32, fuzz: f32, scale: f32) -> [f32; 2] {
    let dd = d - (fibre_h - 0.45) * 1.6 * scale * fuzz;
    let cover = (0.5 - dd).clamp(0.0, 1.0);
    let reach = (2.2 * scale * fuzz).max(1e-3);
    let past = if dd >= 0.0 { 1.0 } else { 0.0 };
    let stray = fibre * (1.0 - smoothstep(0.0, reach, d)) * past * 0.85 * fuzz;
    [cover, stray]
}

/// The shader's `plate_cast`: how dark the shade a piece casts is at `rel`.
/// Its arguments are the shader's, one for one.
#[allow(clippy::too_many_arguments)]
pub fn cast(
    rel: [f32; 2],
    half: [f32; 2],
    r: f32,
    blur: f32,
    drop: f32,
    lift: f32,
    dark: f32,
    scale: f32,
) -> f32 {
    let b = blur.max(0.5);
    let soft = 1.0 - smoothstep(-b, b, round_box([rel[0], rel[1] - drop], half, r));
    let d2 = round_box([rel[0], rel[1] - drop * 0.25], half, r);
    let tight = (1.0 - smoothstep(-0.5 * scale, 2.0 * scale, d2))
        * (lift.max(0.0) / (2.0 * scale)).clamp(0.0, 1.0);
    (soft * dark + tight * 0.35 * (dark * 2.0).min(1.0)).clamp(0.0, 0.9)
}

/// The shader's `plate_glowing`: how much of a glow lies at `d`.
pub fn glowing(d: f32, cover: f32, scale: f32) -> f32 {
    (1.0 - smoothstep(0.0, 10.0 * scale, d.max(0.0))) * (1.0 - cover) * 0.6
}

/// The shader's `plate_shine`: a surface's colour in the warm light.
pub fn shine(albedo: [f32; 3], n: [f32; 3], spec: f32, shin: f32, sheen: f32) -> [f32; 3] {
    let lit = light(n, spec, shin);
    let warm = [1.0, 0.95, 0.86];
    let rim = sheen * (1.0 - n[2]) * 0.6;
    [0, 1, 2].map(|i| albedo[i] * lit[0] * warm[i] + lit[1] * warm[i] + albedo[i] * rim)
}

/// The shader's `plate_encode`: linear light as sRGB.
pub fn encode(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| {
        if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.max(1e-6).powf(1.0 / 2.4) - 0.055
        }
    })
}
