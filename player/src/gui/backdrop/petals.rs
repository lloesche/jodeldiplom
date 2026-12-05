//! Spring's shader over the backdrop ([`super::theme_shader`]): blossom
//! petals drifting down on a light breeze in three layers (the far ones
//! smaller, slower and paler, drawn here; the nearer ones larger, felt
//! petals on the stage: [`felt`]), each petal turning slowly and tumbling
//! over as it falls (squashed as it turns edge on, a notch at its tip,
//! deeper at its root), and pollen motes floating in two
//! layers of their own, twinkling, a little brighter on the beat and more
//! on a bar's first (as sure as the beat grid is). The highlights bloom:
//! a petal turned full to the light glows softly round itself, each mote
//! has a soft halo, and a soft morning glow lies in the top left corner.
//! Under it all a light pastel lift: the picture taken a little towards a
//! pale blossom pink, its shadows lifted.
//!
//! Each layer is a grid of cells moving with the breeze, a petal or a mote
//! in some of them, each wholly inside its cell (its glow gone before the
//! cell's edge), so a pixel looks at one cell a layer.
//!
//! [`shade`] is the shader's maths on the processor ([`wgsl`]:
//! `theme_shade`), held to it on the GPU ([`SHADER`]'s samples).

use std::f32::consts::TAU;

use super::theme_shader::{Sample, Shader};
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::fx::Music;
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::{cell, hash2, mix3, sat, smoothstep};

/// A layer of petals: its cells' size (a share of the height), how fast
/// the breeze takes it (heights a second, across and down), how much of a
/// petal covers, and how far it is (0 near, 1 far: paler).
#[derive(Clone, Copy, Debug)]
struct Layer {
    cell: f32,
    wind: (f32, f32),
    cover: f32,
    far: f32,
}

/// The petals' layers, far to near (drawn in that order).
const PETALS: [Layer; 3] = [
    Layer {
        cell: 0.075,
        wind: (0.028, 0.02),
        cover: 0.55,
        far: 1.0,
    },
    Layer {
        cell: 0.11,
        wind: (0.042, 0.03),
        cover: 0.72,
        far: 0.5,
    },
    Layer {
        cell: 0.16,
        wind: (0.06, 0.044),
        cover: 0.86,
        far: 0.0,
    },
];

/// The pollen's layers: their cells' size and how fast they drift (the
/// first rising a little).
const POLLEN: [(f32, (f32, f32)); 2] = [(0.045, (0.012, -0.008)), (0.065, (0.02, 0.004))];

/// How many of the petals' layers are drawn here (the far ones, soft and
/// pale): the nearer ones are felt on the stage ([`felt`]).
const SHADED: usize = 1;

/// What fixes the hands of its felt: this, salted by each piece's cell (the
/// hand only: any number is a hand).
const SEEDS: u32 = 6500;

/// How many of the cells hold a petal, and a mote.
const PETAL_SHARE: f32 = 0.22;
const MOTE_SHARE: f32 = 0.14;
/// A petal's length (half of it) at most, a share of its cell.
const PETAL_SIZE: f32 = 0.17;
/// How far a petal or a mote sits off its cell's middle, and sways, at
/// most (shares of its cell).
const OFF: f32 = 0.15;
const SWAY: f32 = 0.07;
/// The colours (sRGB): a blossom's pink, a petal's cream white, the lift,
/// the pollen and the morning glow.
const PINK: [f32; 3] = [1.0, 0.72, 0.84];
const CREAM: [f32; 3] = [1.0, 0.9, 0.94];
const LIFT_RGB: [f32; 3] = [1.0, 0.92, 0.95];
const POLLEN_RGB: [f32; 3] = [1.0, 0.93, 0.6];
const SUN_RGB: [f32; 3] = [1.0, 0.94, 0.82];
/// How much of the picture the lift covers.
const LIFT: f32 = 0.1;
/// How bright a petal's glow is, turned full to the light; a mote's core
/// and halo; the morning glow.
const PETAL_BLOOM: f32 = 0.16;
const MOTE_CORE: f32 = 0.7;
const MOTE_HALO: f32 = 0.22;
const SUN: f32 = 0.09;
/// A mote's radius (a share of the height) and its halo's (of its radius).
const MOTE: f32 = 0.0013;
const HALO: f32 = 5.0;
/// How much brighter the motes are on a beat's pulse and a bar's first's.
const ON_BEAT: f32 = 0.35;
const ON_ONE: f32 = 0.7;

/// `exp(-x)` for `x` of 0 or more, held short of a huge argument (Metal's
/// fast maths).
fn fall(x: f32) -> f32 {
    (-x.min(40.0)).exp()
}

/// A number 0 to 1 for cell `c` of layer `layer`, the `j`th.
fn rnd(c: (i32, i32), layer: u32, j: u32) -> f32 {
    hash2(c.0, c.1, layer * 16 + j)
}

/// Where pixel `px` is in its cell of a grid `size` pixels moved by
/// `shift`: the cell, and the pixel from its middle.
fn in_cell(px: (f32, f32), shift: (f32, f32), size: f32) -> ((i32, i32), (f32, f32)) {
    let p = (px.0 - shift.0, px.1 - shift.1);
    let (fx, fy) = ((p.0 / size).floor(), (p.1 / size).floor());
    let q = (p.0 - (fx + 0.5) * size, p.1 - (fy + 0.5) * size);
    ((cell(fx), cell(fy)), q)
}

/// How much of a cell's glow is left at `q` from its middle (cell `size`):
/// all of it inside, gone at its edge.
fn edged(q: (f32, f32), size: f32) -> f32 {
    sat((0.5 * size - q.0.abs().max(q.1.abs())) / (0.1 * size))
}

/// The petal of layer `k` at `px` (height `h`) at `time`: its colour, how
/// much of it covers, and its glow (light); in a cell without one, nothing
/// (all of it 0: it composes to nothing).
fn petal(px: (f32, f32), h: f32, time: f32, k: usize) -> ([f32; 3], f32, [f32; 3]) {
    let l = PETALS[k];
    let size = l.cell * h;
    let shift = (l.wind.0 * h * time, l.wind.1 * h * time);
    let (c, q) = in_cell(px, shift, size);
    let r = |j: u32| rnd(c, k as u32, j);
    if r(0) >= PETAL_SHARE {
        return ([0.0; 3], 0.0, [0.0; 3]);
    }
    let sway = SWAY * size * (time * (0.5 + 0.6 * r(3)) + r(6) * TAU).sin();
    let at = (
        q.0 - (r(1) - 0.5) * 2.0 * OFF * size - sway,
        q.1 - (r(2) - 0.5) * 2.0 * OFF * size,
    );
    let len = PETAL_SIZE * size * (0.75 + 0.25 * r(3));
    let a = r(4) * TAU + (r(4) - 0.5) * 1.6 * time;
    let (sa, ca) = a.sin_cos();
    let (x, y) = (ca * at.0 + sa * at.1, -sa * at.0 + ca * at.1);
    let turn = time * (0.6 + r(5)) + r(1) * TAU + r(2);
    let tumble = 0.3 + 0.7 * turn.cos().abs();
    let (u, v) = (x / len, y / (len * tumble));
    let oval = (u * u + (v / 0.6) * (v / 0.6)).sqrt() - 1.0;
    let notch = 0.3 - ((u - 1.05) * (u - 1.05) + v * v).sqrt();
    let d = (oval * 0.6).max(notch) * len * tumble;
    let cover = sat(0.5 - d) * l.cover;
    let root = 0.86 + 0.14 * smoothstep(-1.0, 0.0, u);
    let tone = (0.8 + 0.22 * tumble) * root;
    let col = mix3(PINK, CREAM, r(6)).map(|v| v * tone);
    let col = mix3(col, LIFT_RGB, 0.35 * l.far);
    let lit = tumble * tumble * tumble * tumble;
    let glow = PETAL_BLOOM * lit * fall(d.max(0.0) / (0.4 * len)) * edged(q, size);
    (col, cover, col.map(|v| v * glow))
}

/// The motes of pollen at `px` (height `h`) at `time`, `lift` brighter:
/// their light.
fn pollen(px: (f32, f32), h: f32, time: f32, lift: f32) -> [f32; 3] {
    let mut light = [0.0f32; 3];
    for (k, (share, wind)) in POLLEN.into_iter().enumerate() {
        let size = share * h;
        let shift = (wind.0 * h * time, wind.1 * h * time);
        let (c, q) = in_cell(px, shift, size);
        let r = |j: u32| rnd(c, 8 + k as u32, j);
        if r(0) >= MOTE_SHARE {
            continue;
        }
        let wander = (
            SWAY * size * (time * (0.7 + r(3)) + r(5) * TAU).sin(),
            SWAY * size * (time * (0.5 + r(4)) + r(6) * TAU).cos(),
        );
        let at = (
            q.0 - (r(1) - 0.5) * 2.0 * OFF * size - wander.0,
            q.1 - (r(2) - 0.5) * 2.0 * OFF * size - wander.1,
        );
        let radius = MOTE * h * (0.7 + 0.6 * r(3));
        let d = (at.0 * at.0 + at.1 * at.1).sqrt();
        let core = sat(radius + 0.5 - d);
        let sigma = radius * HALO;
        let halo = fall(d * d / (sigma * sigma)) * edged(q, size);
        let twinkle = 0.55 + 0.45 * (time * (1.5 + 2.0 * r(4)) + r(5) * TAU).sin();
        let k = (MOTE_CORE * core + MOTE_HALO * halo) * twinkle * lift;
        for (o, c) in light.iter_mut().zip(POLLEN_RGB) {
            *o += c * k;
        }
    }
    light
}

/// The petals, the pollen, the glow and the lift at pixel `px` of a target
/// `size` (pixels) at `time` seconds (the song's), with the music `m`:
/// premultiplied colour and cover, in the stage's colours.
pub fn shade(px: (f32, f32), size: (f32, f32), time: f32, m: &Music) -> [f32; 4] {
    let h = size.1.max(1.0);
    let mut rgb = LIFT_RGB.map(|c| c * LIFT);
    let mut cover = LIFT;
    let mut light = [0.0f32; 3];
    for k in 0..SHADED {
        let (col, a, glow) = petal(px, h, time, k);
        for i in 0..3 {
            rgb[i] = col[i] * a + rgb[i] * (1.0 - a);
            light[i] += glow[i];
        }
        cover = a + cover * (1.0 - a);
    }
    let motes = pollen(px, h, time, 1.0 + m.kick(ON_BEAT, ON_ONE));
    let sun = SUN * fall((px.0 * px.0 + px.1 * px.1).sqrt() / (0.55 * h));
    for i in 0..3 {
        rgb[i] += light[i] + motes[i] + SUN_RGB[i] * sun;
    }
    [rgb[0], rgb[1], rgb[2], cover]
}

/// [`shade`] in WGSL: `theme_shade`, the layers written in from [`PETALS`]
/// and [`POLLEN`].
pub fn wgsl() -> String {
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let layers: Vec<String> = PETALS
        .iter()
        .map(|l| {
            format!(
                "        vec4<f32>({:?}, {:?}, {:?}, {:?}), vec4<f32>({:?}, 0.0, 0.0, 0.0)",
                l.cell, l.wind.0, l.wind.1, l.cover, l.far
            )
        })
        .collect();
    let pollen: Vec<String> = POLLEN
        .iter()
        .map(|(s, w)| format!("        vec4<f32>({s:?}, {:?}, {:?}, 0.0)", w.0, w.1))
        .collect();
    format!(
        "
const PETALS_TAU: f32 = {TAU:?};
const PETALS_LAYERS: u32 = {SHADED}u;
const PETALS_POLLEN: u32 = {np}u;
const PETALS_SHARE: f32 = {PETAL_SHARE:?};
const PETALS_MOTE_SHARE: f32 = {MOTE_SHARE:?};
const PETALS_SIZE: f32 = {PETAL_SIZE:?};
const PETALS_OFF: f32 = {OFF:?};
const PETALS_SWAY: f32 = {SWAY:?};
const PETALS_PINK: vec3<f32> = {pink};
const PETALS_CREAM: vec3<f32> = {cream};
const PETALS_LIFT_RGB: vec3<f32> = {lift_rgb};
const PETALS_POLLEN_RGB: vec3<f32> = {pollen_rgb};
const PETALS_SUN_RGB: vec3<f32> = {sun_rgb};
const PETALS_LIFT: f32 = {LIFT:?};
const PETALS_BLOOM: f32 = {PETAL_BLOOM:?};
const PETALS_MOTE_CORE: f32 = {MOTE_CORE:?};
const PETALS_MOTE_HALO: f32 = {MOTE_HALO:?};
const PETALS_SUN: f32 = {SUN:?};
const PETALS_MOTE: f32 = {MOTE:?};
const PETALS_HALO: f32 = {HALO:?};
const PETALS_ON_BEAT: f32 = {ON_BEAT:?};
const PETALS_ON_ONE: f32 = {ON_ONE:?};
{body}
fn theme_shade(px: vec2<f32>, size: vec2<f32>, time: f32, m: Music) -> vec4<f32> {{
    var layers = array<vec4<f32>, {n2}u>(
{layers}
    );
    var motes = array<vec4<f32>, PETALS_POLLEN>(
{pollen}
    );
    let h = max(size.y, 1.0);
    var rgb = PETALS_LIFT_RGB * PETALS_LIFT;
    var cover = PETALS_LIFT;
    var light = vec3<f32>(0.0);
    for (var k = 0u; k < PETALS_LAYERS; k = k + 1u) {{
        let p = petals_petal(px, h, time, k, layers[2u * k], layers[2u * k + 1u].x);
        rgb = p.col * p.cover + rgb * (1.0 - p.cover);
        light = light + p.glow;
        cover = p.cover + cover * (1.0 - p.cover);
    }}
    let lift = 1.0 + m.tempo.y * (PETALS_ON_BEAT * m.beat.z + PETALS_ON_ONE * m.beat.w);
    var dust = vec3<f32>(0.0);
    for (var k = 0u; k < PETALS_POLLEN; k = k + 1u) {{
        dust = dust + petals_mote(px, h, time, lift, k, motes[k]);
    }}
    let sun = PETALS_SUN * petals_fall(length(px) / (0.55 * h));
    return vec4<f32>(rgb + light + dust + PETALS_SUN_RGB * sun, cover);
}}
",
        n2 = 2 * PETALS.len(),
        np = POLLEN.len(),
        pink = v3(PINK),
        cream = v3(CREAM),
        lift_rgb = v3(LIFT_RGB),
        pollen_rgb = v3(POLLEN_RGB),
        sun_rgb = v3(SUN_RGB),
        layers = layers.join(",\n"),
        pollen = pollen.join(",\n"),
        body = BODY,
    )
}

/// The WGSL of [`petal`], [`pollen`]'s motes and their helpers.
const BODY: &str = r"
fn petals_fall(x: f32) -> f32 {
    return exp(-min(x, 40.0));
}

fn petals_rnd(c: vec2<i32>, layer: u32, j: u32) -> f32 {
    return lk_hash2(c.x, c.y, layer * 16u + j);
}

fn petals_edged(q: vec2<f32>, size: f32) -> f32 {
    return clamp((0.5 * size - max(abs(q.x), abs(q.y))) / (0.1 * size), 0.0, 1.0);
}

// A petal: its colour, how much covers and its glow (all 0 where there
// is none).
struct PetalsPetal {
    col: vec3<f32>,
    cover: f32,
    glow: vec3<f32>,
};

fn petals_petal(px: vec2<f32>, h: f32, time: f32, k: u32, l: vec4<f32>, far: f32) -> PetalsPetal {
    var o: PetalsPetal;
    let size = l.x * h;
    let p = px - vec2<f32>(l.y, l.z) * h * time;
    let f = floor(p / size);
    let q = p - (f + vec2<f32>(0.5)) * size;
    let c = vec2<i32>(i32(f.x), i32(f.y));
    if petals_rnd(c, k, 0u) >= PETALS_SHARE {
        return o;
    }
    let r1 = petals_rnd(c, k, 1u);
    let r2 = petals_rnd(c, k, 2u);
    let r3 = petals_rnd(c, k, 3u);
    let r4 = petals_rnd(c, k, 4u);
    let r5 = petals_rnd(c, k, 5u);
    let r6 = petals_rnd(c, k, 6u);
    let sway = PETALS_SWAY * size * sin(time * (0.5 + 0.6 * r3) + r6 * PETALS_TAU);
    let at = vec2<f32>(
        q.x - (r1 - 0.5) * 2.0 * PETALS_OFF * size - sway,
        q.y - (r2 - 0.5) * 2.0 * PETALS_OFF * size,
    );
    let len = PETALS_SIZE * size * (0.75 + 0.25 * r3);
    let a = r4 * PETALS_TAU + (r4 - 0.5) * 1.6 * time;
    let sa = sin(a);
    let ca = cos(a);
    let x = ca * at.x + sa * at.y;
    let y = -sa * at.x + ca * at.y;
    let tumble = 0.3 + 0.7 * abs(cos(time * (0.6 + r5) + r1 * PETALS_TAU + r2));
    let u = x / len;
    let v = y / (len * tumble);
    let oval = sqrt(u * u + (v / 0.6) * (v / 0.6)) - 1.0;
    let notch = 0.3 - sqrt((u - 1.05) * (u - 1.05) + v * v);
    let d = max(oval * 0.6, notch) * len * tumble;
    let cover = clamp(0.5 - d, 0.0, 1.0) * l.w;
    let root = 0.86 + 0.14 * smoothstep(-1.0, 0.0, u);
    let tone = (0.8 + 0.22 * tumble) * root;
    var col = mix(PETALS_PINK, PETALS_CREAM, r6) * tone;
    col = mix(col, PETALS_LIFT_RGB, 0.35 * far);
    let lit = tumble * tumble * tumble * tumble;
    let glow = PETALS_BLOOM * lit * petals_fall(max(d, 0.0) / (0.4 * len)) * petals_edged(q, size);
    o.col = col;
    o.cover = cover;
    o.glow = col * glow;
    return o;
}

fn petals_mote(px: vec2<f32>, h: f32, time: f32, lift: f32, k: u32, l: vec4<f32>) -> vec3<f32> {
    let size = l.x * h;
    let p = px - vec2<f32>(l.y, l.z) * h * time;
    let f = floor(p / size);
    let q = p - (f + vec2<f32>(0.5)) * size;
    let c = vec2<i32>(i32(f.x), i32(f.y));
    let layer = 8u + k;
    if petals_rnd(c, layer, 0u) >= PETALS_MOTE_SHARE {
        return vec3<f32>(0.0);
    }
    let r1 = petals_rnd(c, layer, 1u);
    let r2 = petals_rnd(c, layer, 2u);
    let r3 = petals_rnd(c, layer, 3u);
    let r4 = petals_rnd(c, layer, 4u);
    let r5 = petals_rnd(c, layer, 5u);
    let r6 = petals_rnd(c, layer, 6u);
    let wander = vec2<f32>(
        PETALS_SWAY * size * sin(time * (0.7 + r3) + r5 * PETALS_TAU),
        PETALS_SWAY * size * cos(time * (0.5 + r4) + r6 * PETALS_TAU),
    );
    let at = vec2<f32>(
        q.x - (r1 - 0.5) * 2.0 * PETALS_OFF * size - wander.x,
        q.y - (r2 - 0.5) * 2.0 * PETALS_OFF * size - wander.y,
    );
    let radius = PETALS_MOTE * h * (0.7 + 0.6 * r3);
    let d = sqrt(at.x * at.x + at.y * at.y);
    let core = clamp(radius + 0.5 - d, 0.0, 1.0);
    let sigma = radius * PETALS_HALO;
    let halo = petals_fall(d * d / (sigma * sigma)) * petals_edged(q, size);
    let twinkle = 0.55 + 0.45 * sin(time * (1.5 + 2.0 * r4) + r5 * PETALS_TAU);
    return PETALS_POLLEN_RGB * ((PETALS_MOTE_CORE * core + PETALS_MOTE_HALO * halo) * twinkle * lift);
}
";

/// The petals at pixels all over targets of a few sizes, at times through
/// their drift, still and on a steady beat: the shader's `theme_shade` as
/// [`shade`].
fn samples() -> Vec<Sample> {
    let sizes = [(3024.0f32, 1964.0f32), (1512.0, 982.0), (800.0, 600.0)];
    (0..3000)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| jodel_looks::math::fract(f * m);
            let size = sizes[k % 3];
            let music = match k % 3 {
                0 => Music::NEUTRAL,
                _ => Music::steady(f64::from(fr(0.271)) * 16.0, 120.0, 4, 1.0, 0.0),
            };
            Sample {
                px: (fr(0.613) * size.0, fr(0.377) * size.1),
                size,
                time: fr(0.519) * 240.0,
                music,
            }
        })
        .collect()
}

/// Spring's petals.
pub static SHADER: Shader = Shader {
    name: "petals",
    wgsl,
    shade,
    samples,
    near: (2e-3, 2e-3),
};

/// The nearer layers' petals over a frame `size` (pixels) at `time`
/// seconds, made in felt ([`crate::gui::fx::crafts`]): each where its cell
/// holds one, drifting on the breeze as the far ones do, turning slowly
/// and tumbling (narrowing as it turns edge on), a felt petal, its round
/// end out and its point at its root, pink to cream.
pub fn felt(kit: &mut Kit, (w, h): (f32, f32), time: f32) {
    let h = h.max(1.0);
    for (k, l) in PETALS.iter().enumerate().skip(SHADED) {
        let size = l.cell * h;
        let shift = (l.wind.0 * h * time, l.wind.1 * h * time);
        let (i0, i1) = (
            (-shift.0 / size).floor() as i32 - 1,
            ((w - shift.0) / size).ceil() as i32,
        );
        let (j0, j1) = (
            (-shift.1 / size).floor() as i32 - 1,
            ((h - shift.1) / size).ceil() as i32,
        );
        for i in i0..=i1 {
            for j in j0..=j1 {
                let c = (cell(i as f32), cell(j as f32));
                let r = |n: u32| rnd(c, k as u32, n);
                if r(0) >= PETAL_SHARE {
                    continue;
                }
                let sway = SWAY * size * (time * (0.5 + 0.6 * r(3)) + r(6) * TAU).sin();
                let at = (
                    shift.0 + (i as f32 + 0.5) * size + (r(1) - 0.5) * 2.0 * OFF * size + sway,
                    shift.1 + (j as f32 + 0.5) * size + (r(2) - 0.5) * 2.0 * OFF * size,
                );
                let len = PETAL_SIZE * size * (0.75 + 0.25 * r(3));
                if at.0 < -len || at.0 > w + len || at.1 < -len || at.1 > h + len {
                    continue;
                }
                let a = r(4) * TAU + (r(4) - 0.5) * 1.6 * time;
                let turn = time * (0.6 + r(5)) + r(1) * TAU + r(2);
                let tumble = 0.3 + 0.7 * turn.cos().abs();
                let tone = 0.8 + 0.22 * tumble;
                let col = mix3(PINK, CREAM, r(6)).map(|v| v * tone);
                kit.figure(at, len, a + std::f32::consts::FRAC_PI_2)
                    .seed(SEEDS + (c.0 as u32 & 0xff) * 256 + (c.1 as u32 & 0xff));
                let petal = kit.felt((0.0, 0.0), (0.62 * tumble, 1.0), color(col));
                kit.put_felt(petal, Outline::Drop, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (f32, f32) = (3024.0, 1964.0);

    fn at(px: (f32, f32), t: f32) -> [f32; 4] {
        shade(px, SIZE, t, &Music::NEUTRAL)
    }

    /// Everywhere at least the lift (a pale pink over a little of the
    /// picture); petals cover more in some places; their light within bounds.
    #[test]
    fn a_pastel_lift_under_the_petals() {
        let (mut petals, mut bare) = (0, 0);
        for k in 0..4000 {
            let f = k as f32;
            let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
            let c = at(px, 7.0);
            assert!(c[3] >= LIFT - 1e-6 && c[3] <= 1.0, "{c:?}");
            assert!(c[..3].iter().all(|v| (0.0..2.5).contains(v)), "{c:?}");
            if c[3] > LIFT + 0.3 {
                petals += 1;
                assert!(c[0] >= c[2] * 0.9, "pink, not blue: {c:?}");
            } else if c[3] < LIFT + 1e-4 {
                bare += 1;
            }
        }
        assert!(petals > 10 && bare > 2000, "{petals} {bare}");
    }

    /// The petals drift: over a few seconds the covered pixels move, a
    /// sixtieth of a second on nearly the same.
    #[test]
    fn the_petals_drift_slowly() {
        let covered = |t: f32| -> Vec<bool> {
            (0..3000)
                .map(|k| {
                    let f = k as f32;
                    let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
                    at(px, t)[3] > LIFT + 0.2
                })
                .collect()
        };
        let (a, b, c) = (covered(5.0), covered(5.0 + 1.0 / 60.0), covered(9.0));
        let differ = |x: &[bool], y: &[bool]| x.iter().zip(y).filter(|(p, q)| p != q).count();
        assert!(differ(&a, &c) > 20, "{}", differ(&a, &c));
        assert!(differ(&a, &b) * 4 < differ(&a, &c), "slowly");
    }

    /// The pollen and the petals' glow are light: brighter than the lift
    /// alone somewhere bare, and the motes brighter on a bar's first beat.
    #[test]
    fn the_highlights_bloom_and_the_motes_kick() {
        let one = Music {
            downbeat: 1.0,
            beat: 1.0,
            sure: 1.0,
            ..Music::NEUTRAL
        };
        let (mut glowing, mut kicked) = (0, 0);
        for k in 0..20_000 {
            let f = k as f32;
            let px = (
                (f * 0.613).fract() * SIZE.0,
                (f * 0.377).fract() * SIZE.1 + 300.0,
            );
            let (still, beat) = (at(px, 3.0), shade(px, SIZE, 3.0, &one));
            assert!(beat[1] >= still[1] - 1e-6);
            if still[3] < LIFT + 1e-4 && still[1] > LIFT * LIFT_RGB[1] + 0.01 {
                glowing += 1;
            }
            kicked += usize::from(beat[1] > still[1] + 0.01);
        }
        assert!(glowing > 50 && kicked > 20, "{glowing} {kicked}");
    }

    /// Its samples reach the petals and the motes.
    #[test]
    fn its_samples_reach_the_petals() {
        let s = samples();
        let petals = (s.iter())
            .filter(|s| shade(s.px, s.size, s.time, &s.music)[3] > LIFT + 0.3)
            .count();
        assert!(petals > 15, "{petals}");
    }
}
