//! Summer's shader over the backdrop ([`super::theme_shader`]): the
//! orange-teal "Miami" look's teal corners, the sun flaring in the top
//! right corner and the heat shimmering along the bottom.
//!
//! - **The corners:** a light shade of teal in from the corners, darker
//!   teal away from the sun, warmer near it and low down; the middle of
//!   the picture left as it is (the theme's warm [`crate::theme::Grade`]
//!   makes the story's scenes more orange, their contrast kept).
//! - **The sun:** its disc of warm clay in the corner (on the stage,
//!   [`felt`]), a halo round it near
//!   and far, two sets of soft rays turning slowly the opposite ways, and
//!   three ghosts of the lens's flare (orange, teal and pink rings of
//!   light) on the line from it through the picture's middle; a little
//!   brighter on the beat and more on a bar's first (as sure as the beat
//!   grid is).
//! - **The heat:** along the bottom fifth, bands of air wavering side to
//!   side and rising (two-dimensional value noise, bent by a wave), each a
//!   little lighter or darker in turn, in a warm haze.
//!
//! [`shade`] is the shader's maths on the processor ([`wgsl`]:
//! `theme_shade`), held to it on the GPU ([`SHADER`]'s samples).

use super::theme_shader::{Sample, Shader};
use crate::gui::fx::crafts::{color, Kit};
use crate::gui::fx::Music;
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::{fract, mix3, sat, smoothstep, v2, vnoise};

/// Where the sun is: shares of the width and the height.
const SUN: (f32, f32) = (0.86, 0.1);
/// The sun's disc's radius, a share of the height.
const DISC: f32 = 0.055;
/// What fixes the sun's clay's hand.
const SEED: u32 = 8100;

/// The sun's clay, warm yellow, and its light (sRGB).
const CLAY: [f32; 3] = [1.0, 0.84, 0.32];
const LIGHT: [f32; 3] = [1.0, 0.78, 0.5];
/// How bright the halo is near the sun, and how far (heights) it falls to
/// a third; the same of its far halo.
const HALO: f32 = 0.45;
const NEAR: f32 = 0.11;
const FAR_LIGHT: f32 = 0.14;
const FAR: f32 = 0.5;
/// The rays: how many in the first set and the second, how bright, and how
/// far (heights) they fall to a third.
const RAYS: f32 = 14.0;
const RAYS_TOO: f32 = 9.0;
const RAY_LIGHT: f32 = 0.16;
const RAY_REACH: f32 = 0.35;
/// The flare's ghosts: how far along the line from the sun through the
/// middle (1: the middle), their radius (a share of the height) and
/// colour (sRGB); and how bright they are.
const GHOSTS: [(f32, f32, [f32; 3]); 3] = [
    (0.7, 0.05, [1.0, 0.45, 0.32]),
    (1.2, 0.09, [0.2, 0.85, 0.82]),
    (1.65, 0.035, [1.0, 0.4, 0.72]),
];
const GHOST_LIGHT: f32 = 0.07;
/// The corners' teal and orange (sRGB), and how much of them the picture
/// takes in its corners (none in its middle).
const TEAL: [f32; 3] = [0.0, 0.36, 0.44];
const ORANGE: [f32; 3] = [1.0, 0.55, 0.22];
const VIGNETTE: f32 = 0.15;
/// Where the heat starts down the picture (a share of the height), how
/// much lighter and darker its bands make it, and its haze.
const HEAT_FROM: f32 = 0.76;
const HEAT_LIGHT: f32 = 0.08;
const HEAT_DARK: f32 = 0.07;
const HAZE: f32 = 0.06;
/// How much brighter the sun is on a beat's pulse and on a bar's first's
/// (at their height, the grid sure).
const ON_BEAT: f32 = 0.06;
const ON_ONE: f32 = 0.18;

/// A glow `d` (at least 0) from its source, falling to a third by `w`
/// (its exponent held, as Metal's fast maths needs).
fn glow(d: f32, w: f32) -> f32 {
    (-(d / w).min(40.0)).exp()
}

/// Summer's light and grade at pixel `px` of a target `size` (pixels) at
/// `time` seconds (the song's), with the music `m`: premultiplied colour
/// and cover, in the stage's colours.
pub fn shade(px: (f32, f32), size: (f32, f32), time: f32, m: &Music) -> [f32; 4] {
    let (w, h) = (size.0.max(1.0), size.1.max(1.0));
    let (sx, sy) = (SUN.0 * w, SUN.1 * h);
    let (dx, dy) = ((px.0 - sx) / h, (px.1 - sy) / h);
    let d = (dx * dx + dy * dy).sqrt();
    let v = px.1 / h;
    // The corners.
    let warm = sat(1.0 - d / 1.1);
    let toward = sat(warm * 0.9 + 0.45 * smoothstep(0.55, 1.0, v));
    let (ex, ey) = (px.0 / w - 0.5, v - 0.5);
    let corner = smoothstep(0.3, 0.75, (ex * ex + ey * ey).sqrt());
    let tint = mix3(
        mix3(TEAL, ORANGE, toward),
        TEAL.map(|c| c * 0.3),
        corner * 0.6,
    );
    let a = VIGNETTE * corner;
    let c = [tint[0] * a, tint[1] * a, tint[2] * a, a];
    // The heat.
    let zone = smoothstep(HEAT_FROM, 1.0, v);
    let wave = (px.1 / (h * 0.011) - fract(time * 0.5) * std::f32::consts::TAU).sin();
    let at = v2(
        px.0 / (h * 0.03) + wave * 0.8,
        px.1 / (h * 0.016) + time * 1.4,
    );
    let ripple = vnoise(at, 5) * 2.0 - 1.0;
    let dark = zone * HEAT_DARK * (-ripple).max(0.0);
    let haze = zone * HAZE;
    // Under a layer of the haze's orange and the dark bands' black.
    let k = dark + haze;
    let c: [f32; 4] = std::array::from_fn(|i| match i {
        3 => k + c[3] * (1.0 - k),
        _ => ORANGE[i] * haze + c[i] * (1.0 - k),
    });
    let heat = zone * HEAT_LIGHT * ripple.max(0.0);
    // The sun.
    let lift = 1.0 + m.kick(ON_BEAT, ON_ONE);
    let halo = HALO * glow(d, NEAR) + FAR_LIGHT * glow(d, FAR);
    let angle = dy.atan2(dx);
    let r1 = 0.5 + 0.5 * (RAYS * angle + time * 0.12).cos();
    let r2 = 0.5 + 0.5 * (RAYS_TOO * angle - time * 0.07).cos();
    let (r1, r2) = (r1 * r1, r2 * r2);
    let (r1, r2) = (r1 * r1, r2 * r2 * r2);
    let rays = RAY_LIGHT
        * (r1 * r1 + 0.6 * r2)
        * glow(d, RAY_REACH)
        * smoothstep(DISC * 0.5, DISC * 1.6, d);
    let mut light: [f32; 3] =
        std::array::from_fn(|i| LIGHT[i] * (halo + rays) * lift + LIGHT[i] * heat);
    let axis = ((0.5 * w - sx) / h, (0.5 * h - sy) / h);
    for (along, radius, rgb) in GHOSTS {
        let (gx, gy) = (dx - axis.0 * along, dy - axis.1 * along);
        let g = (gx * gx + gy * gy).sqrt() / radius;
        let ring = (1.0 - smoothstep(0.8, 1.0, g)) * (0.45 + 0.55 * smoothstep(0.4, 0.95, g));
        for (l, c) in light.iter_mut().zip(rgb) {
            *l += c * ring * GHOST_LIGHT * lift;
        }
    }
    [c[0] + light[0], c[1] + light[1], c[2] + light[2], c[3]]
}

/// [`shade`] in WGSL: `theme_shade`, the ghosts written in from
/// [`GHOSTS`].
pub fn wgsl() -> String {
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let ghosts: Vec<String> = GHOSTS
        .iter()
        .map(|&(along, radius, rgb)| {
            format!(
                "        SummerGhost(vec2<f32>({along:?}, {radius:?}), {})",
                v3(rgb)
            )
        })
        .collect();
    format!(
        "
// A ghost of the lens's flare: how far along the line from the sun through
// the middle, its radius; its colour.
struct SummerGhost {{
    at: vec2<f32>,
    rgb: vec3<f32>,
}};

const SUMMER_SUN: vec2<f32> = vec2<f32>({:?}, {:?});
const SUMMER_DISC: f32 = {DISC:?};
const SUMMER_LIGHT: vec3<f32> = {};
const SUMMER_HALO: f32 = {HALO:?};
const SUMMER_NEAR: f32 = {NEAR:?};
const SUMMER_FAR_LIGHT: f32 = {FAR_LIGHT:?};
const SUMMER_FAR: f32 = {FAR:?};
const SUMMER_RAYS: f32 = {RAYS:?};
const SUMMER_RAYS_TOO: f32 = {RAYS_TOO:?};
const SUMMER_RAY_LIGHT: f32 = {RAY_LIGHT:?};
const SUMMER_RAY_REACH: f32 = {RAY_REACH:?};
const SUMMER_GHOSTS: u32 = {n}u;
const SUMMER_GHOST_LIGHT: f32 = {GHOST_LIGHT:?};
const SUMMER_TEAL: vec3<f32> = {};
const SUMMER_ORANGE: vec3<f32> = {};
const SUMMER_VIGNETTE: f32 = {VIGNETTE:?};
const SUMMER_HEAT_FROM: f32 = {HEAT_FROM:?};
const SUMMER_HEAT_LIGHT: f32 = {HEAT_LIGHT:?};
const SUMMER_HEAT_DARK: f32 = {HEAT_DARK:?};
const SUMMER_HAZE: f32 = {HAZE:?};
const SUMMER_ON_BEAT: f32 = {ON_BEAT:?};
const SUMMER_ON_ONE: f32 = {ON_ONE:?};

fn summer_glow(d: f32, w: f32) -> f32 {{
    return exp(-min(d / w, 40.0));
}}

fn theme_shade(px: vec2<f32>, size: vec2<f32>, time: f32, m: Music) -> vec4<f32> {{
    var ghosts = array<SummerGhost, SUMMER_GHOSTS>(
{}
    );
    let w = max(size.x, 1.0);
    let h = max(size.y, 1.0);
    let sun = SUMMER_SUN * vec2<f32>(w, h);
    let q = (px - sun) / h;
    let d = sqrt(q.x * q.x + q.y * q.y);
    let v = px.y / h;
    // The corners.
    let warm = clamp(1.0 - d / 1.1, 0.0, 1.0);
    let toward = clamp(warm * 0.9 + 0.45 * smoothstep(0.55, 1.0, v), 0.0, 1.0);
    let e = vec2<f32>(px.x / w - 0.5, v - 0.5);
    let corner = smoothstep(0.3, 0.75, sqrt(e.x * e.x + e.y * e.y));
    let tint = mix(mix(SUMMER_TEAL, SUMMER_ORANGE, toward), SUMMER_TEAL * 0.3, corner * 0.6);
    let a = SUMMER_VIGNETTE * corner;
    var c = vec4<f32>(tint * a, a);
    // The heat.
    let zone = smoothstep(SUMMER_HEAT_FROM, 1.0, v);
    let wave = sin(px.y / (h * 0.011) - fract(time * 0.5) * 6.2831855);
    let at = vec2<f32>(px.x / (h * 0.03) + wave * 0.8, px.y / (h * 0.016) + time * 1.4);
    let ripple = lk_vnoise(at, 5u) * 2.0 - 1.0;
    let dark = zone * SUMMER_HEAT_DARK * max(-ripple, 0.0);
    let haze = zone * SUMMER_HAZE;
    // Under a layer of the haze's orange and the dark bands' black.
    let k = dark + haze;
    c = vec4<f32>(SUMMER_ORANGE * haze + c.rgb * (1.0 - k), k + c.a * (1.0 - k));
    let heat = zone * SUMMER_HEAT_LIGHT * max(ripple, 0.0);
    // The sun.
    let lift = 1.0 + m.tempo.y * (SUMMER_ON_BEAT * m.beat.z + SUMMER_ON_ONE * m.beat.w);
    let halo = SUMMER_HALO * summer_glow(d, SUMMER_NEAR) + SUMMER_FAR_LIGHT * summer_glow(d, SUMMER_FAR);
    let angle = atan2(q.y, q.x);
    var r1 = 0.5 + 0.5 * cos(SUMMER_RAYS * angle + time * 0.12);
    var r2 = 0.5 + 0.5 * cos(SUMMER_RAYS_TOO * angle - time * 0.07);
    r1 = r1 * r1;
    r2 = r2 * r2;
    r1 = r1 * r1;
    r2 = r2 * r2 * r2;
    let rays = SUMMER_RAY_LIGHT
        * (r1 * r1 + 0.6 * r2)
        * summer_glow(d, SUMMER_RAY_REACH)
        * smoothstep(SUMMER_DISC * 0.5, SUMMER_DISC * 1.6, d);
    var light = SUMMER_LIGHT * (halo + rays) * lift + SUMMER_LIGHT * heat;
    let axis = (vec2<f32>(0.5 * w, 0.5 * h) - sun) / h;
    for (var i = 0u; i < SUMMER_GHOSTS; i = i + 1u) {{
        let ghost = ghosts[i];
        let gq = q - axis * ghost.at.x;
        let g = sqrt(gq.x * gq.x + gq.y * gq.y) / ghost.at.y;
        let ring = (1.0 - smoothstep(0.8, 1.0, g)) * (0.45 + 0.55 * smoothstep(0.4, 0.95, g));
        light = light + ghost.rgb * (ring * SUMMER_GHOST_LIGHT * lift);
    }}
    return vec4<f32>(c.rgb + light, c.a);
}}
",
        SUN.0,
        SUN.1,
        v3(LIGHT),
        v3(TEAL),
        v3(ORANGE),
        ghosts.join(",\n"),
        n = GHOSTS.len(),
    )
}

/// Pixels all over targets of a few sizes (a share of them near the sun,
/// another in the heat), at times through a song, still and on a steady
/// beat: the shader's `theme_shade` as [`shade`].
fn samples() -> Vec<Sample> {
    let sizes = [(3024.0f32, 1964.0f32), (1512.0, 982.0), (800.0, 600.0)];
    (0..3000)
        .map(|k| {
            let f = k as f32;
            let fr = |m: f32| fract(f * m);
            let size = sizes[k % 3];
            let time = fr(0.519) * 240.0;
            let music = match k % 3 {
                0 => Music::NEUTRAL,
                _ => Music::steady(f64::from(fr(0.271)) * 16.0, 120.0, 4, 1.0, 0.0),
            };
            let (x, y) = match k % 4 {
                // Round the sun.
                1 => (
                    SUN.0 * size.0 + (fr(0.613) - 0.5) * size.1 * 0.4 + 0.013,
                    SUN.1 * size.1 + (fr(0.377) - 0.3) * size.1 * 0.4 + 0.029,
                ),
                // In the heat.
                2 => (fr(0.613) * size.0, (0.75 + 0.25 * fr(0.377)) * size.1),
                _ => (fr(0.613) * size.0, fr(0.377) * size.1),
            };
            Sample {
                px: (x, y),
                size,
                time,
                music,
            }
        })
        .collect()
}

/// Summer's sun, heat and grade.
pub static SHADER: Shader = Shader {
    name: "summer sun",
    wgsl,
    shade,
    samples,
    near: (2e-3, 2e-3),
};

/// The sun's disc over a frame `size` (pixels), made in clay
/// ([`crate::gui::fx::crafts`]): a disc of warm yellow clay in the corner,
/// glowing from within and round itself; its halo, rays and flare stay
/// light ([`shade`]).
pub fn felt(kit: &mut Kit, (w, h): (f32, f32), _: f32) {
    let r = DISC * h;
    kit.figure((SUN.0 * w, SUN.1 * h), r, 0.0).seed(SEED);
    let sun = color(CLAY);
    let disc = kit
        .clay((0.0, 0.0), (1.0, 1.0), sun)
        .emit(0.55)
        .glow(iced::Color {
            a: 0.85,
            ..color(LIGHT)
        });
    kit.put_clay(disc, Outline::Box, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (f32, f32) = (3024.0, 1964.0);

    fn at(px: (f32, f32), t: f32) -> [f32; 4] {
        shade(px, SIZE, t, &Music::NEUTRAL)
    }

    fn sum(c: [f32; 4]) -> f32 {
        c[0] + c[1] + c[2]
    }

    /// The sun flares in the top right corner: round its disc (clay on the
    /// stage, [`felt`]) the light is bright, far brighter than in the top
    /// left; the picture covered only towards its corners and in the heat,
    /// never much, its middle not at all (no veil over the whole of it).
    #[test]
    fn the_sun_flares_in_the_top_right_corner() {
        let sun = at((SUN.0 * SIZE.0, SUN.1 * SIZE.1), 3.0);
        assert!(sun[0] > 0.6 && sun[1] > 0.45, "{sun:?}");
        let left = at((SIZE.0 * 0.1, SIZE.1 * 0.1), 3.0);
        assert!(sum(sun) > 4.0 * sum(left), "{sun:?} {left:?}");
        for k in 0..2000 {
            let f = k as f32;
            let px = (fract(f * 0.613) * SIZE.0, fract(f * 0.377) * SIZE.1);
            let c = at(px, f * 0.1);
            assert!(c.iter().all(|v| v.is_finite() && *v >= 0.0), "{px:?} {c:?}");
            assert!((0.0..0.3).contains(&c[3]), "{px:?} {c:?}");
        }
        let middle = at((SIZE.0 * 0.5, SIZE.1 * 0.45), 3.0);
        assert_eq!(middle[3], 0.0, "{middle:?}");
    }

    /// The corners are teal away from the sun, and warm low down: bluer
    /// than red at the top left, redder than blue at the bottom.
    #[test]
    fn the_corners_are_teal_above_and_warm_low_down() {
        let top = at((SIZE.0 * 0.03, SIZE.1 * 0.04), 0.0);
        assert!(top[2] > top[0] * 2.0 && top[3] > 0.05, "{top:?}");
        let low = at((SIZE.0 * 0.5, SIZE.1 * 0.97), 0.0);
        assert!(low[0] > low[2] * 1.5, "{low:?}");
    }

    /// The heat shimmers along the bottom: a moment on, its light changes
    /// far more there than higher up the picture.
    #[test]
    fn the_heat_shimmers_along_the_bottom() {
        let change = |y: f32| -> f32 {
            (0..300)
                .map(|k| {
                    let px = (k as f32 * 10.0 + 3.0, y);
                    (sum(at(px, 7.0)) - sum(at(px, 7.1))).abs()
                })
                .sum()
        };
        let (low, middle) = (change(SIZE.1 * 0.96), change(SIZE.1 * 0.5));
        assert!(low > 10.0 * middle && low > 1.0, "{low} {middle}");
    }

    /// A bar's first beat brightens the sun; with no music it is as it is.
    #[test]
    fn a_bar_s_first_beat_brightens_the_sun() {
        let one = Music {
            downbeat: 1.0,
            beat: 1.0,
            sure: 1.0,
            ..Music::NEUTRAL
        };
        let px = (SUN.0 * SIZE.0 - 150.0, SUN.1 * SIZE.1 + 90.0);
        let (still, kicked) = (at(px, 5.0), shade(px, SIZE, 5.0, &one));
        assert!(sum(kicked) > sum(still) * 1.1, "{still:?} {kicked:?}");
    }

    /// Its samples reach the sun's light and the heat: many bright, many
    /// low down.
    #[test]
    fn its_samples_reach_the_sun_and_the_heat() {
        let s = samples();
        let lit = s
            .iter()
            .filter(|s| sum(shade(s.px, s.size, s.time, &s.music)) > 0.5)
            .count();
        let hot = s.iter().filter(|s| s.px.1 > 0.8 * s.size.1).count();
        assert!(lit > 200 && hot > 400, "{lit} {hot}");
    }
}
