//! Fall's shader over the backdrop ([`super::theme_shader`]): autumn
//! leaves drifting down in three layers (far ones small, faint and slow,
//! drawn here; the nearer ones larger and few, felt leaves on the stage
//! with their veins stitched: [`felt`]), each tumbling as it falls (turning
//! round and flipping over, its paler back showing as it does), swaying in
//! a light wind; and a warm haze of a low sun in the lower right, drifting
//! a little and a little brighter on the beat, the leaves near it lit
//! through.
//!
//! Each layer is a grid of columns falling at their own pace, each cell of
//! a column holding a leaf or none (a hash of the cell): a pixel looks at
//! its own cell alone (a leaf, its sway and its turn stay within it), so
//! the whole of it is a few hashes a layer. The leaves cover what is under
//! them (premultiplied, their cover their layer's share); the haze is
//! light, added under them.
//!
//! [`shade`] is the shader's maths on the processor ([`wgsl`]:
//! `theme_shade`), held to it on the GPU ([`SHADER`]'s samples).

use super::theme_shader::{Sample, Shader};
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::fx::Music;
use jodel_looks::math::{fract, hash2, mix3, sat, smoothstep, v2, vnoise, TAU};

/// A leaf's outline in WGSL, `fall_leaf_outline(q)`: as [`leaf_shape`].
const LEAF_OUTLINE: &str = r"
fn fall_leaf_outline(q: vec2<f32>) -> vec2<f32> {
    let w = 0.42 * max(1.0 - q.x * q.x, 0.0) * (1.0 - 0.2 * q.x);
    let blade = max(abs(q.x) - 1.0, (abs(q.y) - w) * 1.3);
    let stalk = max(abs(q.x + 1.12) - 0.14, abs(q.y) - 0.035);
    return vec2<f32>(min(blade, stalk), abs(q.y));
}
";

/// A layer of leaves: its cells' size (a share of the height), how fast
/// its columns fall (cells a second, each column between half again and
/// less), how many of its cells hold a leaf, how much a leaf covers, how
/// much of the haze's colour it takes (the far ones hazier), how soft its
/// edges are (pixels a share of the height: the near ones out of focus),
/// and its seed.
#[derive(Clone, Copy, Debug)]
struct Layer {
    cell: f32,
    fall: f32,
    held: f32,
    cover: f32,
    hazed: f32,
    soft: f32,
    seed: u32,
}

/// The far layer, small, faint and slow, drawn here; the two nearer ones
/// are felt on the stage ([`FELT`], [`felt`]).
const LAYERS: [Layer; 1] = [Layer {
    cell: 0.09,
    fall: 0.32,
    held: 0.4,
    cover: 0.42,
    hazed: 0.45,
    soft: 0.0012,
    seed: 11,
}];

/// The nearer layers, nearer last: their leaves felt on the stage.
const FELT: [Layer; 2] = [
    Layer {
        cell: 0.16,
        fall: 0.3,
        held: 0.32,
        cover: 0.62,
        hazed: 0.2,
        soft: 0.0016,
        seed: 23,
    },
    Layer {
        cell: 0.3,
        fall: 0.26,
        held: 0.25,
        cover: 0.78,
        hazed: 0.0,
        soft: 0.0045,
        seed: 37,
    },
];

/// A leaf's half-length, a share of its cell; how far it sways either
/// way and how far off its cell's middle it may sit across and down
/// (shares of its cell): together never past its cell's edge.
const LEAF: f32 = 0.24;
const SWAY: f32 = 0.1;
const OFF_X: f32 = 0.12;
const OFF_Y: f32 = 0.22;
/// The wind: how far a layer drifts across a second, heights.
const WIND: f32 = 0.012;

/// The leaves' colours (sRGB): rust, gold, crimson, brown, orange.
const COLORS: [[f32; 3]; 5] = [
    [0.72, 0.27, 0.08],
    [0.9, 0.62, 0.14],
    [0.62, 0.12, 0.08],
    [0.46, 0.27, 0.1],
    [0.88, 0.45, 0.1],
];
/// A leaf's back: its colour this much of the way to a dry pale buff.
const BACK: f32 = 0.35;
const BUFF: [f32; 3] = [0.82, 0.68, 0.46];

/// The sun: where it is (shares of the width and the height), its haze's
/// colour (sRGB), how bright its glow is near it and far off, how far
/// each reaches (heights), and how much the drifting haze takes away
/// where it is thinnest.
const SUN: (f32, f32) = (0.84, 0.74);
const HAZE: [f32; 3] = [1.0, 0.62, 0.3];
const NEAR_GLOW: f32 = 0.13;
const FAR_GLOW: f32 = 0.05;
const NEAR_REACH: f32 = 0.32;
const FAR_REACH: f32 = 0.9;
const THIN: f32 = 0.35;
/// The light low over the bottom, warm, how bright.
const LOW_GLOW: f32 = 0.035;
/// How much a leaf near the sun is lit through.
const LIT_THROUGH: f32 = 0.35;
/// How much brighter the haze is on a beat's pulse and on a bar's
/// first's (at their height, the grid sure).
const ON_BEAT: f32 = 0.06;
const ON_ONE: f32 = 0.18;

/// A leaf's outline at `q` (in its half-lengths, its tip along `x`, its
/// stalk at `-x`): how far outside it (negative inside, about in
/// half-lengths), and how far from its midrib's line (for the vein); the
/// WGSL's `fall_leaf_outline` ([`LEAF_OUTLINE`]).
fn leaf_shape(q: (f32, f32)) -> (f32, f32) {
    let w = 0.42 * (1.0 - q.0 * q.0).max(0.0) * (1.0 - 0.2 * q.0);
    let blade = (q.0.abs() - 1.0).max((q.1.abs() - w) * 1.3);
    // The stalk: a short stub out of its base.
    let sx = (q.0 + 1.12).abs() - 0.14;
    let stalk = sx.max(q.1.abs() - 0.035);
    (blade.min(stalk), q.1.abs())
}

/// Layer `l`'s leaf over pixel `px` of a target `h` high at `time`, if
/// its cell holds one: its colour and how much it covers.
fn leaf(l: &Layer, px: (f32, f32), (w, h): (f32, f32), time: f32) -> Option<([f32; 3], f32)> {
    let cs = l.cell * h;
    let x = px.0 / cs + time * WIND / l.cell;
    let col = x.floor();
    let c = col as i32;
    let pace = 0.75 + 0.5 * hash2(c, 0, l.seed);
    let down = time * l.fall * pace + hash2(c, 1, l.seed);
    let y = px.1 / cs - down;
    let row = y.floor();
    let r = row as i32;
    let at = |k: u32| hash2(c, r, l.seed + k * 101);
    if at(0) >= l.held {
        return None;
    }
    let sway = SWAY * (time * (0.6 + 0.5 * at(1)) + at(2) * TAU).sin();
    let mid = (
        0.5 + OFF_X * (2.0 * at(3) - 1.0) + sway,
        0.5 + OFF_Y * (2.0 * at(4) - 1.0),
    );
    let (dx, dy) = ((x - col - mid.0) / LEAF, (y - row - mid.1) / LEAF);
    let spin = (0.08 + 0.2 * at(5)) * if at(6) < 0.5 { 1.0 } else { -1.0 };
    let angle = TAU * fract(time * spin + at(7));
    let (sa, ca) = (angle.sin(), angle.cos());
    let flip = (TAU * fract(time * (0.1 + 0.15 * at(8)) + at(9))).cos();
    let squash = flip.abs().max(0.3);
    let q = ((ca * dx + sa * dy) / squash, -sa * dx + ca * dy);
    let (d, vein) = leaf_shape(q);
    let soft = (l.soft * h).max(1.5);
    let edge = sat(0.5 - d * LEAF * cs / soft);
    if edge <= 0.0 {
        return None;
    }
    let base = COLORS[(at(10) * COLORS.len() as f32) as usize % COLORS.len()];
    let face = if flip < 0.0 {
        mix3(base, BUFF, BACK)
    } else {
        base
    };
    let lit = 0.8 + 0.2 * flip.abs();
    let rib = 1.0 - 0.3 * (1.0 - smoothstep(0.0, 0.05, vein)) * sat(1.0 - q.0.abs());
    let rim = 1.0 - 0.25 * smoothstep(-0.12, 0.0, d);
    let k = lit * rib * rim;
    let sun = sun_near(px, (w, h));
    let shown = [face[0] * k, face[1] * k, face[2] * k];
    let through = mix3(shown, HAZE, LIT_THROUGH * sun);
    Some((mix3(through, HAZE, l.hazed * 0.5), edge * l.cover))
}

/// The nearer layers' leaves over a frame `size` (pixels) at `time`
/// seconds, made in felt ([`crate::gui::fx::crafts`]): each where its cell
/// holds one, falling, swaying, turning round and flipping over as the far
/// ones do (its paler back showing as it flips; narrowing across as it
/// turns edge on, where the far ones shorten, so a felt leaf never reads as
/// a disc), a felt leaf, its vein
/// stitched down its middle ([`crate::gui::fx::harvest::leaf`]).
pub fn felt(kit: &mut Kit, (w, h): (f32, f32), time: f32) {
    let h = h.max(1.0);
    for l in &FELT {
        let cs = l.cell * h;
        let slide = time * WIND / l.cell;
        for col in (slide.floor() as i32 - 1)..=((w / cs + slide).ceil() as i32) {
            let c = col;
            let pace = 0.75 + 0.5 * hash2(c, 0, l.seed);
            let down = time * l.fall * pace + hash2(c, 1, l.seed);
            for row in (-down.floor() as i32 - 2)..=((h / cs - down).ceil() as i32 + 1) {
                let at = |k: u32| hash2(c, row, l.seed + k * 101);
                if at(0) >= l.held {
                    continue;
                }
                let sway = SWAY * (time * (0.6 + 0.5 * at(1)) + at(2) * TAU).sin();
                let mid = (
                    col as f32 + 0.5 + OFF_X * (2.0 * at(3) - 1.0) + sway - slide,
                    row as f32 + 0.5 + OFF_Y * (2.0 * at(4) - 1.0) + down,
                );
                let p = (mid.0 * cs, mid.1 * cs);
                let len = LEAF * cs * FELT_SIZE;
                if p.0 < -2.0 * len
                    || p.0 > w + 2.0 * len
                    || p.1 < -2.0 * len
                    || p.1 > h + 2.0 * len
                {
                    continue;
                }
                let spin = (0.08 + 0.2 * at(5)) * if at(6) < 0.5 { 1.0 } else { -1.0 };
                let angle = TAU * fract(time * spin + at(7));
                let flip = (TAU * fract(time * (0.1 + 0.15 * at(8)) + at(9))).cos();
                let base = COLORS[(at(10) * COLORS.len() as f32) as usize % COLORS.len()];
                let face = if flip < 0.0 {
                    mix3(base, BUFF, BACK)
                } else {
                    base
                };
                let face = mix3(
                    face.map(|v| v * (0.8 + 0.2 * flip.abs())),
                    HAZE,
                    l.hazed * 0.5,
                );
                let vein = mix3(face, [0.2, 0.08, 0.03], 0.55);
                kit.figure(p, len, angle + TAU / 4.0)
                    .seed(SEEDS + (c as u32 & 0xff) * 256 + (row as u32 & 0xff));
                crate::gui::fx::harvest::leaf(kit, color(face), color(vein), flip.abs().max(0.3));
            }
        }
    }
}

/// What fixes the hands of its felt: this, salted by each piece's cell (the
/// hand only: any number is a hand).
const SEEDS: u32 = 7000;

/// How large a felt leaf is, a share of the leaf the shader would draw in
/// its cell.
const FELT_SIZE: f32 = 0.8;

/// How near pixel `px` is to the sun (1 on it, fading over its near
/// glow's reach).
fn sun_near(px: (f32, f32), (w, h): (f32, f32)) -> f32 {
    let d = (px.0 - SUN.0 * w).hypot(px.1 - SUN.1 * h) / (NEAR_REACH * h);
    (-d * d).max(-40.0).exp()
}

/// The leaves and the haze at pixel `px` of a target `size` (pixels) at
/// `time` seconds (the song's), with the music `m`: premultiplied, in the
/// stage's colours (the haze light, under the leaves).
pub fn shade(px: (f32, f32), size: (f32, f32), time: f32, m: &Music) -> [f32; 4] {
    let (w, h) = (size.0.max(1.0), size.1.max(1.0));
    let near = sun_near(px, (w, h));
    let d = (px.0 - SUN.0 * w).hypot(px.1 - SUN.1 * h) / (FAR_REACH * h);
    let low = smoothstep(0.45, 1.0, px.1 / h);
    let n = vnoise(
        v2(
            px.0 / (h * 0.22) + time * 0.03,
            px.1 / (h * 0.18) - time * 0.01,
        ),
        5,
    );
    let lift = 1.0 + m.kick(ON_BEAT, ON_ONE);
    let glow = (NEAR_GLOW * near + FAR_GLOW * (-d).max(-40.0).exp() + LOW_GLOW * low)
        * (1.0 - THIN + THIN * n)
        * lift;
    let mut rgb = HAZE.map(|c| c * glow);
    let mut cover = 0.0f32;
    for l in &LAYERS {
        if let Some((c, a)) = leaf(l, px, (w, h), time) {
            for (o, v) in rgb.iter_mut().zip(c) {
                *o = v * a + *o * (1.0 - a);
            }
            cover = a + cover * (1.0 - a);
        }
    }
    [rgb[0], rgb[1], rgb[2], cover]
}

/// [`shade`] in WGSL: `theme_shade`, the layers and colours written in.
pub fn wgsl() -> String {
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let layers: Vec<String> = LAYERS
        .iter()
        .map(|l| {
            format!(
                "        LeafLayer(vec4<f32>({:?}, {:?}, {:?}, {:?}), vec4<f32>({:?}, {:?}, {}.0, 0.0))",
                l.cell, l.fall, l.held, l.cover, l.hazed, l.soft, l.seed
            )
        })
        .collect();
    let colors: Vec<String> = COLORS.iter().map(|c| v3(*c)).collect();
    format!(
        "
// A layer of leaves: its cells' size, how fast it falls, how many cells
// hold a leaf, how much a leaf covers; how hazy, how soft, its seed.
struct LeafLayer {{
    a: vec4<f32>,
    b: vec4<f32>,
}};

const LEAVES_LAYERS: u32 = {n}u;
const LEAVES_LEAF: f32 = {LEAF:?};
const LEAVES_SWAY: f32 = {SWAY:?};
const LEAVES_OFF_X: f32 = {OFF_X:?};
const LEAVES_OFF_Y: f32 = {OFF_Y:?};
const LEAVES_WIND: f32 = {WIND:?};
const LEAVES_BACK: f32 = {BACK:?};
const LEAVES_BUFF: vec3<f32> = {buff};
const LEAVES_SUN: vec2<f32> = vec2<f32>({:?}, {:?});
const LEAVES_HAZE: vec3<f32> = {haze};
const LEAVES_NEAR_GLOW: f32 = {NEAR_GLOW:?};
const LEAVES_FAR_GLOW: f32 = {FAR_GLOW:?};
const LEAVES_NEAR_REACH: f32 = {NEAR_REACH:?};
const LEAVES_FAR_REACH: f32 = {FAR_REACH:?};
const LEAVES_THIN: f32 = {THIN:?};
const LEAVES_LOW_GLOW: f32 = {LOW_GLOW:?};
const LEAVES_LIT_THROUGH: f32 = {LIT_THROUGH:?};
const LEAVES_ON_BEAT: f32 = {ON_BEAT:?};
const LEAVES_ON_ONE: f32 = {ON_ONE:?};
const LEAVES_COLORS: u32 = {k}u;

fn leaves_color(i: u32) -> vec3<f32> {{
    var colors = array<vec3<f32>, LEAVES_COLORS>({colors});
    return colors[i];
}}

{outline}
fn leaves_sun_near(px: vec2<f32>, w: f32, h: f32) -> f32 {{
    let d = length(px - LEAVES_SUN * vec2<f32>(w, h)) / (LEAVES_NEAR_REACH * h);
    return exp(max(-d * d, -40.0));
}}

// Layer `l`'s leaf over `px`: its colour, and how much it covers (0: none).
fn leaves_leaf(l: LeafLayer, px: vec2<f32>, w: f32, h: f32, time: f32) -> vec4<f32> {{
    let seed = u32(l.b.z);
    let cs = l.a.x * h;
    let x = px.x / cs + time * LEAVES_WIND / l.a.x;
    let col = floor(x);
    let c = i32(col);
    let pace = 0.75 + 0.5 * lk_hash2(c, 0, seed);
    let down = time * l.a.y * pace + lk_hash2(c, 1, seed);
    let y = px.y / cs - down;
    let row = floor(y);
    let r = i32(row);
    if lk_hash2(c, r, seed) >= l.a.z {{
        return vec4<f32>(0.0);
    }}
    let sway = LEAVES_SWAY * sin(time * (0.6 + 0.5 * lk_hash2(c, r, seed + 101u)) + lk_hash2(c, r, seed + 202u) * LK_TAU);
    let mid = vec2<f32>(
        0.5 + LEAVES_OFF_X * (2.0 * lk_hash2(c, r, seed + 303u) - 1.0) + sway,
        0.5 + LEAVES_OFF_Y * (2.0 * lk_hash2(c, r, seed + 404u) - 1.0),
    );
    let dx = (x - col - mid.x) / LEAVES_LEAF;
    let dy = (y - row - mid.y) / LEAVES_LEAF;
    var spin = 0.08 + 0.2 * lk_hash2(c, r, seed + 505u);
    if lk_hash2(c, r, seed + 606u) >= 0.5 {{
        spin = -spin;
    }}
    let angle = LK_TAU * fract(time * spin + lk_hash2(c, r, seed + 707u));
    let sa = sin(angle);
    let ca = cos(angle);
    let flip = cos(LK_TAU * fract(time * (0.1 + 0.15 * lk_hash2(c, r, seed + 808u)) + lk_hash2(c, r, seed + 909u)));
    let squash = max(abs(flip), 0.3);
    let q = vec2<f32>((ca * dx + sa * dy) / squash, -sa * dx + ca * dy);
    let s = fall_leaf_outline(q);
    let soft = max(l.b.y * h, 1.5);
    let edge = lk_sat(0.5 - s.x * LEAVES_LEAF * cs / soft);
    if edge <= 0.0 {{
        return vec4<f32>(0.0);
    }}
    let base = leaves_color(u32(lk_hash2(c, r, seed + 1010u) * f32(LEAVES_COLORS)) % LEAVES_COLORS);
    var face = base;
    if flip < 0.0 {{
        face = mix(base, LEAVES_BUFF, LEAVES_BACK);
    }}
    let lit = 0.8 + 0.2 * abs(flip);
    let rib = 1.0 - 0.3 * (1.0 - smoothstep(0.0, 0.05, s.y)) * lk_sat(1.0 - abs(q.x));
    let rim = 1.0 - 0.25 * smoothstep(-0.12, 0.0, s.x);
    let shown = face * (lit * rib * rim);
    let through = mix(shown, LEAVES_HAZE, LEAVES_LIT_THROUGH * leaves_sun_near(px, w, h));
    return vec4<f32>(mix(through, LEAVES_HAZE, l.b.x * 0.5), edge * l.a.w);
}}

fn theme_shade(px: vec2<f32>, size: vec2<f32>, time: f32, m: Music) -> vec4<f32> {{
    var layers = array<LeafLayer, LEAVES_LAYERS>(
{}
    );
    let w = max(size.x, 1.0);
    let h = max(size.y, 1.0);
    let near = leaves_sun_near(px, w, h);
    let d = length(px - LEAVES_SUN * vec2<f32>(w, h)) / (LEAVES_FAR_REACH * h);
    let low = smoothstep(0.45, 1.0, px.y / h);
    let n = lk_vnoise(vec2<f32>(px.x / (h * 0.22) + time * 0.03, px.y / (h * 0.18) - time * 0.01), 5u);
    let lift = 1.0 + m.tempo.y * (LEAVES_ON_BEAT * m.beat.z + LEAVES_ON_ONE * m.beat.w);
    let glow = (LEAVES_NEAR_GLOW * near + LEAVES_FAR_GLOW * exp(max(-d, -40.0)) + LEAVES_LOW_GLOW * low)
        * (1.0 - LEAVES_THIN + LEAVES_THIN * n) * lift;
    var rgb = LEAVES_HAZE * glow;
    var cover = 0.0;
    for (var i = 0u; i < LEAVES_LAYERS; i = i + 1u) {{
        let o = leaves_leaf(layers[i], px, w, h, time);
        if o.a > 0.0 {{
            rgb = o.rgb * o.a + rgb * (1.0 - o.a);
            cover = o.a + cover * (1.0 - o.a);
        }}
    }}
    return vec4<f32>(rgb, cover);
}}
",
        SUN.0,
        SUN.1,
        layers.join(",\n"),
        n = LAYERS.len(),
        k = COLORS.len(),
        buff = v3(BUFF),
        haze = v3(HAZE),
        colors = colors.join(", "),
        outline = LEAF_OUTLINE,
    )
}

/// The leaves and the haze at pixels all over targets of a few sizes, at
/// times through a song, still and on a steady beat, most of them on a
/// leaf: the shader's `theme_shade` as [`shade`].
fn samples() -> Vec<Sample> {
    let sizes = [(3024.0f32, 1964.0f32), (1512.0, 982.0), (800.0, 600.0)];
    (0..6000)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| fract(f * m);
            let size = sizes[k % 3];
            let time = fr(0.519) * 240.0;
            let music = match k % 3 {
                0 => Music::NEUTRAL,
                _ => Music::steady(f64::from(fr(0.271)) * 16.0, 120.0, 4, 1.0, 0.0),
            };
            Sample {
                px: (fr(0.613) * size.0 + 0.013, fr(0.377) * size.1 + 0.029),
                size,
                time,
                music,
            }
        })
        .collect()
}

/// Fall's leaves and haze.
pub static SHADER: Shader = Shader {
    name: "leaves",
    wgsl,
    shade,
    samples,
    // A leaf's edge moves with the song's time (its fall and its turn,
    // seconds into a song times a rate): where a GPU rounds that product
    // otherwise (a fused multiply-add), its edge is a few thousandths of a
    // pixel off, over an edge two or more pixels soft.
    near: (5e-3, 5e-3),
};

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (f32, f32) = (3024.0, 1964.0);

    fn at(px: (f32, f32), t: f32) -> [f32; 4] {
        shade(px, SIZE, t, &Music::NEUTRAL)
    }

    /// Pixels over the screen at `t`, a grid of `n` × `n`.
    fn grid(t: f32, n: usize) -> Vec<[f32; 4]> {
        (0..n * n)
            .map(|k| {
                let px = (
                    (k % n) as f32 / n as f32 * SIZE.0,
                    (k / n) as f32 / n as f32 * SIZE.1,
                );
                at(px, t)
            })
            .collect()
    }

    /// Leaves here and there, never most of the screen: some pixels
    /// covered, a few nearly whole, most clear; every value in bounds and
    /// premultiplied.
    #[test]
    fn leaves_are_scattered_over_the_screen() {
        let all = grid(12.0, 200);
        let covered = all.iter().filter(|c| c[3] > 0.05).count();
        assert!(covered > 100 && covered < all.len() / 4, "{covered}");
        assert!(all.iter().any(|c| c[3] > 0.35));
        for c in &all {
            assert!(
                c.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "{c:?}"
            );
            assert!(c[..3].iter().all(|v| *v <= c[3] + 0.3), "{c:?}");
        }
    }

    /// They fall: the leaves' cover down a column moves down over a
    /// second; and slowly, a sixtieth of a second on most pixels nearly as
    /// they were.
    #[test]
    fn the_leaves_drift_down_and_tumble() {
        let column = |x: f32, t: f32| -> Vec<f32> {
            (0..400).map(|k| at((x, k as f32 * 4.9), t)[3]).collect()
        };
        let mut moved = 0;
        for i in 0..20 {
            let x = 100.0 + i as f32 * 140.0;
            let (a, b) = (column(x, 30.0), column(x, 31.0));
            let centre = |c: &[f32]| {
                let total: f32 = c.iter().sum();
                (total > 1.0)
                    .then(|| c.iter().enumerate().map(|(k, v)| k as f32 * v).sum::<f32>() / total)
            };
            if let (Some(p), Some(q)) = (centre(&a), centre(&b)) {
                moved += usize::from(q > p + 1.0);
            }
        }
        assert!(moved >= 3, "{moved}");
        let (a, b) = (grid(20.0, 80), grid(20.0 + 1.0 / 60.0, 80));
        let close = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| (x[3] - y[3]).abs() < 0.1)
            .count();
        assert!(close * 10 > a.len() * 9, "{close}");
    }

    /// The low sun's haze is warm light, brightest near it in the lower
    /// right: there more than across the top on the left, red over blue.
    #[test]
    fn a_warm_haze_glows_round_the_low_sun() {
        let clear = |px: (f32, f32)| {
            (0..40)
                .map(|k| at(px, k as f32 * 7.3))
                .filter(|c| c[3] == 0.0)
                .map(|c| c[0])
                .fold(0.0f32, f32::max)
        };
        let sun = clear((SUN.0 * SIZE.0, SUN.1 * SIZE.1));
        let corner = clear((SIZE.0 * 0.05, SIZE.1 * 0.05));
        assert!(sun > 0.08 && sun > 3.0 * corner, "{sun} {corner}");
        let c = at((SUN.0 * SIZE.0, SUN.1 * SIZE.1 + 3.0), 0.0);
        if c[3] == 0.0 {
            assert!(c[0] > c[2] * 2.0, "{c:?}");
        }
    }

    /// A bar's first beat brightens the haze; with no music it is as it is.
    #[test]
    fn a_bar_s_first_beat_brightens_the_haze() {
        let one = Music {
            downbeat: 1.0,
            beat: 1.0,
            sure: 1.0,
            ..Music::NEUTRAL
        };
        let px = (SUN.0 * SIZE.0 - 40.0, SUN.1 * SIZE.1);
        let (still, kicked) = (at(px, 3.0), shade(px, SIZE, 3.0, &one));
        if still[3] == 0.0 {
            assert!(kicked[0] > still[0] * 1.1, "{still:?} {kicked:?}");
        }
    }

    /// Its samples reach the leaves: many of them on one.
    #[test]
    fn its_samples_reach_the_leaves() {
        let on = samples()
            .iter()
            .filter(|s| shade(s.px, s.size, s.time, &s.music)[3] > 0.05)
            .count();
        assert!(on > 60, "{on}");
    }
}
