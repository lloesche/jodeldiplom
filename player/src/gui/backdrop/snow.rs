//! Winter's shader over the backdrop ([`super::theme_shader`]): snow
//! falling in three layers and frost creeping in at the corners.
//!
//! The snow: each layer a lattice of cells drifting down and a little to
//! the left at its own pace, some cells holding a flake (by a hash of the
//! cell), placed in it, swaying to and fro on its own, a little apart in
//! size and brightness. The far layer's flakes are small, many and slow,
//! drawn here as specks of white light with a little cover (so they read
//! over a bright picture too), a little brighter on the beat and on a
//! bar's first (as sure as the beat grid is); a flake stays inside its
//! cell, so a pixel looks at one cell. The two near layers, larger, fewer
//! and faster, are felt pom-poms on the stage ([`felt`]).
//!
//! The frost: in from every corner, as far as a share of the height that
//! grows as the song goes (its progress), its edge ragged with value
//! noise and soft, feathery fronds in it running out from the corner (value
//! noise stretched along the way out), thicker towards the corner; pale
//! ice, covering.
//!
//! [`shade`] is the shader's maths on the processor ([`wgsl`]:
//! `theme_shade`), held to it on the GPU ([`SHADER`]'s samples).

use std::f32::consts::TAU;

use super::theme_shader::{Sample, Shader};
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::fx::Music;
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::{cell, hash2, smoothstep, v2, vnoise};

/// A layer of snow: its cells' size (a share of the height), how fast
/// they fall and drift left (heights a second), its flakes' radius (a
/// share of a cell) and how much of it is their soft edge, how bright
/// they are, how many cells hold one (0 to 1) and its hash's seed.
#[derive(Clone, Copy, Debug)]
struct Layer {
    cell: f32,
    fall: f32,
    drift: f32,
    size: f32,
    soft: f32,
    light: f32,
    many: f32,
    seed: u32,
}

/// The far layer, small, many and slow, drawn here as soft specks of
/// light; then the two near ones, made in felt ([`felt`]).
const LAYERS: [Layer; 1] = [Layer {
    cell: 0.035,
    fall: 0.05,
    drift: 0.012,
    size: 0.1,
    soft: 0.45,
    light: 0.45,
    many: 0.6,
    seed: 11,
}];

/// The near layers, nearer last: their flakes felt pom-poms on the stage.
const FELT: [Layer; 2] = [
    Layer {
        cell: 0.075,
        fall: 0.09,
        drift: 0.02,
        size: 0.12,
        soft: 0.65,
        light: 0.6,
        many: 0.45,
        seed: 23,
    },
    Layer {
        cell: 0.16,
        fall: 0.16,
        drift: 0.035,
        size: 0.15,
        soft: 0.95,
        light: 0.55,
        many: 0.35,
        seed: 37,
    },
];

/// What fixes the hands of its felt: this, salted by each piece's cell (the
/// hand only: any number is a hand).
const SEEDS: u32 = 6000;

/// How far a flake sits from its cell's middle at most (either way, a
/// share of the cell), and how far it sways: together with its radius
/// under half a cell, so it never reaches the cell's edge.
const SCATTER: f32 = 0.3;
const SWAY: f32 = 0.12;
const _: () = assert!(SCATTER / 2.0 + SWAY + 0.15 < 0.5);

/// The snow's colour (sRGB) and how much a flake covers at most.
const SNOW: [f32; 3] = [0.93, 0.96, 1.0];
const SNOW_COVER: f32 = 0.55;
/// How much brighter the flakes are on a beat's pulse and on a bar's
/// first's (at their height, the grid sure).
const ON_BEAT: f32 = 0.06;
const ON_ONE: f32 = 0.18;

/// The frost's colour (sRGB) and how much it covers at most; how far in
/// it reaches from a corner at the song's start and how much further by
/// its end (heights), how ragged its edge is (heights either way) and how
/// soft.
const FROST: [f32; 3] = [0.84, 0.92, 1.0];
const FROST_COVER: f32 = 0.6;
const FROST_FROM: f32 = 0.1;
const FROST_GROW: f32 = 0.12;
const RAGGED: f32 = 0.1;
const FROST_SOFT: f32 = 0.06;
/// The frost's noise: the edge's grain (heights); how many fronds run out
/// across a corner's quarter turn, and how long their grain is along the
/// way out (heights).
const EDGE_GRAIN: f32 = 0.045;
const FRONDS: f32 = 44.0;
const FROND_LEN: f32 = 0.05;

/// Layer `l`'s flake at pixel `px` of a target `h` high at `time`: how much
/// of it is there (0 to 1).
fn flake(px: (f32, f32), h: f32, time: f32, l: &Layer) -> f32 {
    let u = (px.0 / h + l.drift * time) / l.cell;
    let v = (px.1 / h - l.fall * time) / l.cell;
    let (i, j) = (u.floor(), v.floor());
    let (ci, cj) = (cell(i), cell(j));
    let hz = |k: u32| hash2(ci, cj, l.seed + k);
    if hz(0) >= l.many {
        return 0.0;
    }
    let sway = (time * (0.5 + 0.7 * hz(2)) + TAU * hz(3)).sin();
    let cx = 0.5 + (hz(1) - 0.5) * SCATTER + SWAY * sway;
    let cy = 0.5 + (hz(4) - 0.5) * SCATTER;
    let r = l.size * (0.55 + 0.45 * hz(5));
    let d = (u - i - cx).hypot(v - j - cy);
    (1.0 - smoothstep(r * (1.0 - l.soft), r, d)) * (0.7 + 0.3 * hz(6))
}

/// The frost at pixel `px` of a target `(w, h)`, the song `progress` of the
/// way through: how much of it is there (0 to 1).
fn frost(px: (f32, f32), (w, h): (f32, f32), progress: f32) -> f32 {
    let dx = px.0.min(w - px.0) / h;
    let dy = px.1.min(h - px.1) / h;
    let d = dx.hypot(dy);
    let reach = FROST_FROM + FROST_GROW * progress.clamp(0.0, 1.0);
    if d > reach + RAGGED {
        return 0.0;
    }
    let grain = |g: f32| v2(px.0 / (h * g), px.1 / (h * g));
    let p = grain(EDGE_GRAIN);
    let n = 0.65 * vnoise(p, 51) + 0.35 * vnoise(p * 2.7 + v2(3.1, 1.7), 52);
    let edge = reach + (n - 0.5) * 2.0 * RAGGED;
    let body = 1.0 - smoothstep(edge - FROST_SOFT, edge, d);
    // The way out from the corner, a quarter turn across.
    let way = if d > 1e-4 { dy.atan2(dx) } else { 0.0 };
    let fronds = vnoise(v2(way * FRONDS, d / FROND_LEN), 53);
    let fine = vnoise(v2(way * FRONDS * 3.0, d / (FROND_LEN * 0.4)), 54);
    let feather = smoothstep(0.45, 0.85, fronds) * (0.6 + 0.4 * fine);
    let deep = 1.0 - smoothstep(edge - 0.12, edge, d);
    body * (0.25 + 0.3 * deep + 0.35 * feather)
}

/// The snow and the frost at pixel `px` of a target `size` (pixels) at
/// `time` seconds (the song's), with the music `m`: premultiplied, the
/// flakes' light added over their cover, in the stage's colours.
pub fn shade(px: (f32, f32), size: (f32, f32), time: f32, m: &Music) -> [f32; 4] {
    let (w, h) = (size.0.max(1.0), size.1.max(1.0));
    let mut snow = 0.0f32;
    for l in &LAYERS {
        snow += flake(px, h, time, l) * l.light;
    }
    let snow = snow.min(1.0);
    let lit = snow * (1.0 + m.kick(ON_BEAT, ON_ONE));
    let ice = frost(px, (w, h), m.progress) * FROST_COVER;
    let flakes = snow * SNOW_COVER;
    let under = ice * (1.0 - flakes);
    [
        SNOW[0] * lit + FROST[0] * under,
        SNOW[1] * lit + FROST[1] * under,
        SNOW[2] * lit + FROST[2] * under,
        flakes + under,
    ]
}

/// [`shade`] in WGSL: `theme_shade`, the layers written in from
/// [`LAYERS`].
pub fn wgsl() -> String {
    let layers: Vec<String> = LAYERS
        .iter()
        .map(|l| {
            format!(
                "        SnowLayer(vec4<f32>({:?}, {:?}, {:?}, {:?}), vec4<f32>({:?}, {:?}, {:?}, {:?}))",
                l.cell, l.fall, l.drift, l.size, l.soft, l.light, l.many, l.seed as f32
            )
        })
        .collect();
    let rgb = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    format!(
        "
// A layer of snow: its cells' size, how fast they fall and drift, its
// flakes' radius; how soft they are, how bright, how many cells hold one,
// its hash's seed.
struct SnowLayer {{
    a: vec4<f32>,
    b: vec4<f32>,
}};

const SNOW_LAYERS: u32 = {n}u;
const SNOW_TAU: f32 = {TAU:?};
const SNOW_SCATTER: f32 = {SCATTER:?};
const SNOW_SWAY: f32 = {SWAY:?};
const SNOW_RGB: vec3<f32> = {snow};
const SNOW_COVER: f32 = {SNOW_COVER:?};
const SNOW_ON_BEAT: f32 = {ON_BEAT:?};
const SNOW_ON_ONE: f32 = {ON_ONE:?};
const SNOW_FROST: vec3<f32> = {frost};
const SNOW_FROST_COVER: f32 = {FROST_COVER:?};
const SNOW_FROST_FROM: f32 = {FROST_FROM:?};
const SNOW_FROST_GROW: f32 = {FROST_GROW:?};
const SNOW_RAGGED: f32 = {RAGGED:?};
const SNOW_FROST_SOFT: f32 = {FROST_SOFT:?};
const SNOW_EDGE_GRAIN: f32 = {EDGE_GRAIN:?};
const SNOW_FRONDS: f32 = {FRONDS:?};
const SNOW_FROND_LEN: f32 = {FROND_LEN:?};

fn snow_flake(px: vec2<f32>, h: f32, time: f32, l: SnowLayer) -> f32 {{
    let u = (px.x / h + l.a.z * time) / l.a.x;
    let v = (px.y / h - l.a.y * time) / l.a.x;
    let i = floor(u);
    let j = floor(v);
    let ci = i32(i);
    let cj = i32(j);
    let seed = u32(l.b.w);
    if lk_hash2(ci, cj, seed) >= l.b.z {{
        return 0.0;
    }}
    let sway = sin(time * (0.5 + 0.7 * lk_hash2(ci, cj, seed + 2u)) + SNOW_TAU * lk_hash2(ci, cj, seed + 3u));
    let cx = 0.5 + (lk_hash2(ci, cj, seed + 1u) - 0.5) * SNOW_SCATTER + SNOW_SWAY * sway;
    let cy = 0.5 + (lk_hash2(ci, cj, seed + 4u) - 0.5) * SNOW_SCATTER;
    let r = l.a.w * (0.55 + 0.45 * lk_hash2(ci, cj, seed + 5u));
    let d = length(vec2<f32>(u - i - cx, v - j - cy));
    return (1.0 - smoothstep(r * (1.0 - l.b.x), r, d)) * (0.7 + 0.3 * lk_hash2(ci, cj, seed + 6u));
}}

fn snow_frost(px: vec2<f32>, size: vec2<f32>, progress: f32) -> f32 {{
    let w = size.x;
    let h = size.y;
    let dx = min(px.x, w - px.x) / h;
    let dy = min(px.y, h - px.y) / h;
    let d = length(vec2<f32>(dx, dy));
    let reach = SNOW_FROST_FROM + SNOW_FROST_GROW * clamp(progress, 0.0, 1.0);
    if d > reach + SNOW_RAGGED {{
        return 0.0;
    }}
    let p = px / vec2<f32>(h * SNOW_EDGE_GRAIN);
    let n = 0.65 * lk_vnoise(p, 51u) + 0.35 * lk_vnoise(p * 2.7 + vec2<f32>(3.1, 1.7), 52u);
    let edge = reach + (n - 0.5) * 2.0 * SNOW_RAGGED;
    let body = 1.0 - smoothstep(edge - SNOW_FROST_SOFT, edge, d);
    var way = 0.0;
    if d > 1e-4 {{
        way = atan2(dy, dx);
    }}
    let fronds = lk_vnoise(vec2<f32>(way * SNOW_FRONDS, d / SNOW_FROND_LEN), 53u);
    let fine = lk_vnoise(vec2<f32>(way * SNOW_FRONDS * 3.0, d / (SNOW_FROND_LEN * 0.4)), 54u);
    let feather = smoothstep(0.45, 0.85, fronds) * (0.6 + 0.4 * fine);
    let deep = 1.0 - smoothstep(edge - 0.12, edge, d);
    return body * (0.25 + 0.3 * deep + 0.35 * feather);
}}

fn theme_shade(px: vec2<f32>, size: vec2<f32>, time: f32, m: Music) -> vec4<f32> {{
    var layers = array<SnowLayer, SNOW_LAYERS>(
{layers}
    );
    let w = max(size.x, 1.0);
    let h = max(size.y, 1.0);
    var snow = 0.0;
    for (var k = 0u; k < SNOW_LAYERS; k = k + 1u) {{
        let l = layers[k];
        snow = snow + snow_flake(px, h, time, l) * l.b.y;
    }}
    snow = min(snow, 1.0);
    let lit = snow * (1.0 + m.tempo.y * (SNOW_ON_BEAT * m.beat.z + SNOW_ON_ONE * m.beat.w));
    let ice = snow_frost(px, vec2<f32>(w, h), m.tempo.w) * SNOW_FROST_COVER;
    let flakes = snow * SNOW_COVER;
    let under = ice * (1.0 - flakes);
    return vec4<f32>(SNOW_RGB * lit + SNOW_FROST * under, flakes + under);
}}
",
        layers = layers.join(",\n"),
        n = LAYERS.len(),
        snow = rgb(SNOW),
        frost = rgb(FROST),
    )
}

/// The snow at pixels all over targets of a few sizes, half of them near
/// the corners (where the frost is), at times through the song and at
/// every progress through it, still and on a steady beat: the shader's
/// `theme_shade` as [`shade`].
fn samples() -> Vec<Sample> {
    let sizes = [(3024.0f32, 1964.0f32), (1512.0, 982.0), (800.0, 600.0)];
    (0..3000)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| jodel_looks::math::fract(f * m);
            let size = sizes[k % 3];
            let time = fr(0.519) * 240.0;
            let music = match k % 3 {
                0 => Music::NEUTRAL,
                _ => Music::steady(f64::from(fr(0.271)) * 16.0, 120.0, 4, 1.0, 0.0),
            };
            let music = Music {
                progress: fr(0.433),
                ..music
            };
            let (x, y) = (fr(0.613), fr(0.377));
            let px = if k % 2 == 0 {
                // Near a corner: within a quarter of the height of one.
                let reach = 0.25 * size.1;
                let (cx, cy) = (k / 2 % 2 == 0, k / 4 % 2 == 0);
                (
                    if cx { x * reach } else { size.0 - x * reach },
                    if cy { y * reach } else { size.1 - y * reach },
                )
            } else {
                (x * size.0, y * size.1)
            };
            Sample {
                px,
                size,
                time,
                music,
            }
        })
        .collect()
}

/// Winter's snow and frost.
pub static SHADER: Shader = Shader {
    name: "snow",
    wgsl,
    shade,
    samples,
    near: (1e-3, 1e-3),
};

/// The near layers' flakes over a frame `size` (pixels) at `time`
/// seconds, made in felt ([`crate::gui::fx::crafts`]): each where its cell
/// holds one, as the far layer's are placed (drifting down and left at its
/// layer's pace, swaying), a pom-pom of white felt its solid part's size,
/// a little apart in tone.
pub fn felt(kit: &mut Kit, (w, h): (f32, f32), time: f32) {
    let h = h.max(1.0);
    for l in &FELT {
        let (u0, v0) = (l.drift * time / l.cell, -l.fall * time / l.cell);
        let (i0, i1) = (
            (u0 - 1.0).floor() as i32,
            (w / h / l.cell + u0 + 1.0).ceil() as i32,
        );
        let (j0, j1) = (
            (v0 - 1.0).floor() as i32,
            (1.0 / l.cell + v0 + 1.0).ceil() as i32,
        );
        for i in i0..=i1 {
            for j in j0..=j1 {
                let (ci, cj) = (cell(i as f32), cell(j as f32));
                let hz = |k: u32| hash2(ci, cj, l.seed + k);
                if hz(0) >= l.many {
                    continue;
                }
                let sway = (time * (0.5 + 0.7 * hz(2)) + TAU * hz(3)).sin();
                let cx = i as f32 + 0.5 + (hz(1) - 0.5) * SCATTER + SWAY * sway;
                let cy = j as f32 + 0.5 + (hz(4) - 0.5) * SCATTER;
                let at = (
                    (cx * l.cell - l.drift * time) * h,
                    (cy * l.cell + l.fall * time) * h,
                );
                let r = l.size * (0.55 + 0.45 * hz(5)) * (1.0 - 0.5 * l.soft) * l.cell * h;
                if at.0 < -r || at.0 > w + r || at.1 < -r || at.1 > h + r {
                    continue;
                }
                let tone = 0.85 + 0.15 * hz(6);
                kit.figure(at, r, 0.0)
                    .seed(SEEDS + (ci as u32 & 0xff) * 256 + (cj as u32 & 0xff));
                let pom = kit.felt((0.0, 0.0), (1.0, 1.0), color(SNOW.map(|c| c * tone)));
                kit.put_felt(pom, Outline::Box, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (f32, f32) = (3024.0, 1964.0);

    fn at(px: (f32, f32), t: f32, progress: f32) -> [f32; 4] {
        let m = Music {
            progress,
            ..Music::NEUTRAL
        };
        shade(px, SIZE, t, &m)
    }

    /// Over the middle of the picture only snow: soft light, covering a
    /// little at most, many flakes lit; at a corner the frost covers.
    #[test]
    fn the_snow_is_soft_light_and_the_frost_lies_in_the_corners() {
        let mut lit = 0;
        for k in 0..4000 {
            let f = k as f32;
            let px = (
                SIZE.0 * (0.3 + 0.4 * (f * 0.613).fract()),
                SIZE.1 * (0.3 + 0.4 * (f * 0.377).fract()),
            );
            let c = at(px, 7.0, 1.0);
            assert!(c[3] <= SNOW_COVER + 1e-6, "{px:?}: {c:?}");
            assert!(c[..3].iter().all(|v| (0.0..=1.3).contains(v)), "{c:?}");
            lit += usize::from(c[3] > 0.05);
        }
        assert!(lit > 20 && lit < 1500, "{lit}");
        for corner in [(4.0, 4.0), (SIZE.0 - 4.0, 4.0), (4.0, SIZE.1 - 4.0)] {
            let c = at(corner, 7.0, 0.0);
            assert!(c[3] > 0.25, "{corner:?}: {c:?}");
        }
    }

    /// The frost creeps in as the song goes: past its first reach it is
    /// nowhere at the start, and by the end over much of it.
    #[test]
    fn the_frost_creeps_in_as_the_song_goes() {
        let (mut start, mut end) = (0, 0);
        for k in 0..2000 {
            let f = k as f32;
            let d = SIZE.1 * (FROST_FROM + RAGGED + 0.005 + 0.06 * (f * 0.613).fract());
            let a = 0.15 + 1.25 * (f * 0.377).fract();
            let px = (d * a.cos(), d * a.sin());
            let frosted = |p: f32| frost(px, SIZE, p) > 0.05;
            start += usize::from(frosted(0.0));
            end += usize::from(frosted(1.0));
        }
        assert_eq!(start, 0);
        assert!(end > 200, "{end}");
    }

    /// The flakes fall and drift left: what a layer shows at a pixel it
    /// shows a moment on a fall's step further down and a drift's further
    /// left, give or take its sway.
    #[test]
    fn the_flakes_fall() {
        let (t, dt) = (5.0f32, 0.05f32);
        for l in &LAYERS {
            let mut seen = 0;
            for k in 0..3000 {
                let f = k as f32;
                let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
                let now = flake(px, SIZE.1, t, l);
                if now < 0.5 {
                    continue;
                }
                seen += 1;
                let to = (px.0 - l.drift * dt * SIZE.1, px.1 + l.fall * dt * SIZE.1);
                let best = (-32..=32)
                    .map(|dx| flake((to.0 + dx as f32 * 0.25, to.1), SIZE.1, t + dt, l))
                    .fold(0.0f32, f32::max);
                assert!(best > now - 0.15, "{l:?} {px:?}: {now} then {best}");
            }
            assert!(seen > 3, "{l:?}: {seen}");
        }
        // The near flakes (felt) are the biggest.
        let r = |l: &Layer| l.cell * l.size;
        assert!(r(&FELT[1]) > 2.0 * r(&FELT[0]) && r(&FELT[0]) > r(&LAYERS[0]));
    }

    /// The near layers' felt flakes fall as the far ones are placed: over
    /// the frame, each a felt pom-pom, moving down from one moment to the
    /// next.
    #[test]
    fn the_near_flakes_are_felt_falling() {
        use crate::gui::stage::gpu::Shape;
        let made = |t: f32| {
            let mut out = Vec::new();
            felt(&mut Kit::new(2.0, &mut out), SIZE, t);
            out
        };
        let (a, b) = (made(5.0), made(5.1));
        assert!(a.len() > 30, "{}", a.len());
        assert!(a.iter().all(|i| i.is(Shape::FeltBit)));
        let low = |v: &[crate::gui::stage::gpu::Instance]| {
            v.iter().map(|i| i.shape[1]).sum::<f32>() / v.len() as f32
        };
        assert_ne!(low(&a), low(&b));
    }

    /// A bar's first beat brightens the flakes; the frost stays as it is.
    #[test]
    fn a_bar_s_first_beat_brightens_the_flakes() {
        let one = Music {
            downbeat: 1.0,
            beat: 1.0,
            sure: 1.0,
            ..Music::NEUTRAL
        };
        let mut brighter = 0;
        for k in 0..4000 {
            let f = k as f32;
            let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
            let (still, kicked) = (at(px, 3.0, 0.0), shade(px, SIZE, 3.0, &one));
            assert!(kicked[0] >= still[0] && kicked[3] == still[3]);
            brighter += usize::from(kicked[0] > still[0] + 0.02);
        }
        assert!(brighter > 20, "{brighter}");
    }

    /// Its samples reach the flakes and the frost: many show.
    #[test]
    fn its_samples_reach_the_snow_and_the_frost() {
        let shown = samples()
            .iter()
            .filter(|s| shade(s.px, s.size, s.time, &s.music)[3] > 0.05)
            .count();
        assert!(shown > 400, "{shown}");
    }
}
