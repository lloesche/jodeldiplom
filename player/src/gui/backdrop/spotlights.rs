//! Classic's shader over the backdrop ([`super::theme_shader`]): stage
//! spotlights hung above the top edge, their beams of light slowly
//! sweeping to and fro over the picture, each a cone widening as it goes
//! down and fading with its length, a little hotter in its middle, a
//! faint haze drifting in the beams (two-dimensional value noise, shared
//! by all of them), each beam a lamp's own warm or cool white, and all of
//! them a little brighter on the beat and more on a bar's first (as sure
//! as the beat grid is). Light alone: added to the picture, covering
//! nothing.
//!
//! [`shade`] is the shader's maths on the processor ([`wgsl`]:
//! `theme_shade`), held to it on the GPU ([`SHADER`]'s samples).

use super::theme_shader::{Sample, Shader};
use crate::gui::fx::Music;
use jodel_looks::math::{smoothstep, v2, vnoise};

/// A spotlight: where it hangs across the top (a share of the width),
/// the way it points at rest (radians from straight down, to the right
/// positive), how far it sweeps either way (radians), how fast (radians a
/// second of its sweep's phase) and from where in its sweep, and its
/// light's colour (sRGB).
#[derive(Clone, Copy, Debug)]
struct Lamp {
    x: f32,
    rest: f32,
    sweep: f32,
    rate: f32,
    phase: f32,
    rgb: [f32; 3],
}

/// The spotlights, left to right: the outer two leaning in, the inner two
/// out a little, each sweeping at its own slow pace.
const LAMPS: [Lamp; 4] = [
    Lamp {
        x: 0.12,
        rest: 0.32,
        sweep: 0.3,
        rate: 0.23,
        phase: 0.0,
        rgb: [1.0, 0.9, 0.72],
    },
    Lamp {
        x: 0.38,
        rest: -0.1,
        sweep: 0.36,
        rate: 0.17,
        phase: 2.1,
        rgb: [0.85, 0.9, 1.0],
    },
    Lamp {
        x: 0.63,
        rest: 0.12,
        sweep: 0.34,
        rate: 0.2,
        phase: 4.0,
        rgb: [1.0, 0.86, 0.8],
    },
    Lamp {
        x: 0.89,
        rest: -0.3,
        sweep: 0.3,
        rate: 0.26,
        phase: 1.2,
        rgb: [1.0, 0.94, 0.8],
    },
];

/// How far above the top edge the lamps hang, a share of the height.
const ABOVE: f32 = 0.1;
/// How wide a beam opens: its half-width a share of how far along it is.
const OPEN: f32 = 0.09;
/// How much of a beam's half-width is its soft edge.
const SOFT: f32 = 0.55;
/// How bright a beam is at its lamp, and how long it takes to fade to half
/// (heights).
const LIGHT: f32 = 0.12;
const HALF: f32 = 0.9;
/// How much hotter a beam's middle is than its edges.
const CORE: f32 = 0.6;
/// How much of a beam the haze takes away where it is thinnest.
const HAZE: f32 = 0.55;
/// How much brighter the beams are on a beat's pulse and on a bar's
/// first's (at their height, the grid sure).
const ON_BEAT: f32 = 0.08;
const ON_ONE: f32 = 0.25;

/// The spotlights at pixel `px` of a target `size` (pixels) at `time`
/// seconds (the song's), with the music `m`: their light, premultiplied
/// (cover 0), in the stage's colours.
pub fn shade(px: (f32, f32), size: (f32, f32), time: f32, m: &Music) -> [f32; 4] {
    let (w, h) = (size.0.max(1.0), size.1.max(1.0));
    let at = v2(
        px.0 / (h * 0.16) + time * 0.07,
        px.1 / (h * 0.11) - time * 0.05,
    );
    let n = vnoise(at, 0);
    let haze = 1.0 - HAZE + HAZE * n;
    let lift = 1.0 + m.kick(ON_BEAT, ON_ONE);
    let mut rgb = [0.0f32; 3];
    for lamp in LAMPS {
        let angle = lamp.rest + lamp.sweep * (time * lamp.rate + lamp.phase).sin();
        let (dx, dy) = (angle.sin(), angle.cos());
        let (qx, qy) = (px.0 - lamp.x * w, px.1 + ABOVE * h);
        let along = qx * dx + qy * dy;
        if along <= 0.0 {
            continue;
        }
        let across = (qx * dy - qy * dx).abs() / (along * OPEN);
        let cone = 1.0 - smoothstep(1.0 - SOFT, 1.0, across);
        let core = 1.0 - CORE + CORE * (1.0 - across).max(0.0);
        let fade = 1.0 / (1.0 + along / (HALF * h));
        let k = cone * core * fade * LIGHT * haze * lift;
        for (c, l) in rgb.iter_mut().zip(lamp.rgb) {
            *c += l * k;
        }
    }
    [rgb[0], rgb[1], rgb[2], 0.0]
}

/// [`shade`] in WGSL: `theme_shade`, the lamps written in from [`LAMPS`].
pub fn wgsl() -> String {
    let lamps: Vec<String> = LAMPS
        .iter()
        .map(|l| {
            format!(
                "        Lamp(vec4<f32>({:?}, {:?}, {:?}, {:?}), vec4<f32>({:?}, {:?}, {:?}, {:?}))",
                l.x, l.rest, l.sweep, l.rate, l.phase, l.rgb[0], l.rgb[1], l.rgb[2]
            )
        })
        .collect();
    format!(
        "
// A spotlight: where it hangs (a share of the width), the way it points at
// rest, how far and how fast it sweeps; from where in its sweep, its
// colour.
struct Lamp {{
    at: vec4<f32>,
    light: vec4<f32>,
}};

const SPOT_LAMPS: u32 = {n}u;
const SPOT_ABOVE: f32 = {ABOVE:?};
const SPOT_OPEN: f32 = {OPEN:?};
const SPOT_SOFT: f32 = {SOFT:?};
const SPOT_LIGHT: f32 = {LIGHT:?};
const SPOT_HALF: f32 = {HALF:?};
const SPOT_CORE: f32 = {CORE:?};
const SPOT_HAZE: f32 = {HAZE:?};
const SPOT_ON_BEAT: f32 = {ON_BEAT:?};
const SPOT_ON_ONE: f32 = {ON_ONE:?};

fn theme_shade(px: vec2<f32>, size: vec2<f32>, time: f32, m: Music) -> vec4<f32> {{
    var lamps = array<Lamp, SPOT_LAMPS>(
{}
    );
    let w = max(size.x, 1.0);
    let h = max(size.y, 1.0);
    let at = vec2<f32>(px.x / (h * 0.16) + time * 0.07, px.y / (h * 0.11) - time * 0.05);
    let n = lk_vnoise(at, 0u);
    let haze = 1.0 - SPOT_HAZE + SPOT_HAZE * n;
    let lift = 1.0 + m.tempo.y * (SPOT_ON_BEAT * m.beat.z + SPOT_ON_ONE * m.beat.w);
    var rgb = vec3<f32>(0.0);
    for (var i = 0u; i < SPOT_LAMPS; i = i + 1u) {{
        let lamp = lamps[i];
        let angle = lamp.at.y + lamp.at.z * sin(time * lamp.at.w + lamp.light.x);
        let d = vec2<f32>(sin(angle), cos(angle));
        let q = vec2<f32>(px.x - lamp.at.x * w, px.y + SPOT_ABOVE * h);
        let along = q.x * d.x + q.y * d.y;
        if along <= 0.0 {{
            continue;
        }}
        let across = abs(q.x * d.y - q.y * d.x) / (along * SPOT_OPEN);
        let cone = 1.0 - smoothstep(1.0 - SPOT_SOFT, 1.0, across);
        let core = 1.0 - SPOT_CORE + SPOT_CORE * max(1.0 - across, 0.0);
        let fade = 1.0 / (1.0 + along / (SPOT_HALF * h));
        rgb = rgb + lamp.light.yzw * (cone * core * fade * SPOT_LIGHT * haze * lift);
    }}
    return vec4<f32>(rgb, 0.0);
}}
",
        lamps.join(",\n"),
        n = LAMPS.len(),
    )
}

/// The spotlights at pixels all over targets of a few sizes, at times
/// through their sweeps, still and on a steady beat: the shader's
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
            Sample {
                px: (fr(0.613) * size.0, fr(0.377) * size.1),
                size,
                time,
                music,
            }
        })
        .collect()
}

/// Classic's spotlights.
pub static SHADER: Shader = Shader {
    name: "spotlights",
    wgsl,
    shade,
    samples,
    near: (1e-3, 1e-3),
    felt: None,
};

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (f32, f32) = (3024.0, 1964.0);

    fn at(px: (f32, f32), t: f32) -> [f32; 4] {
        shade(px, SIZE, t, &Music::NEUTRAL)
    }

    /// Light alone, faint (never more than a third of white added), and
    /// somewhere along the top a beam: the brightest across the top far
    /// brighter than the dimmest.
    #[test]
    fn the_beams_are_faint_light_from_above() {
        let (mut most, mut least) = (0.0f32, f32::MAX);
        for k in 0..600 {
            let px = (k as f32 * 5.04, 40.0);
            let c = at(px, 3.0);
            assert_eq!(c[3], 0.0);
            assert!(c[..3].iter().all(|v| (0.0..0.34).contains(v)), "{c:?}");
            most = most.max(c[0]);
            least = least.min(c[0]);
        }
        assert!(most > 0.05 && least < 0.2 * most, "{most} {least}");
    }

    /// They sweep: over half a minute a pixel lit at one moment is dark at
    /// another, and the beams' light moves across.
    #[test]
    fn the_beams_sweep_slowly() {
        let px = (SIZE.0 * 0.4, SIZE.1 * 0.6);
        let seen: Vec<f32> = (0..60).map(|k| at(px, k as f32 * 0.5)[0]).collect();
        let (lo, hi) = seen
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), v| (a.min(*v), b.max(*v)));
        assert!(hi > 0.025 && lo < 0.3 * hi, "{lo} {hi}");
        // Slowly: a sixtieth of a second on, nearly the same.
        for k in 0..200 {
            let p = (k as f32 * 15.0, SIZE.1 * 0.5);
            let (a, b) = (at(p, 7.0)[0], at(p, 7.0 + 1.0 / 60.0)[0]);
            assert!((a - b).abs() < 0.01, "{p:?}: {a} {b}");
        }
    }

    /// A bar's first beat brightens them; with no music they are as they
    /// are.
    #[test]
    fn a_bar_s_first_beat_brightens_them() {
        let one = Music {
            downbeat: 1.0,
            beat: 1.0,
            sure: 1.0,
            ..Music::NEUTRAL
        };
        let mut lit = 0;
        for k in 0..400 {
            let p = (k as f32 * 7.5, SIZE.1 * 0.3);
            let (still, kicked) = (at(p, 5.0), shade(p, SIZE, 5.0, &one));
            assert!(kicked[0] >= still[0]);
            lit += usize::from(kicked[0] > still[0] * 1.2);
        }
        assert!(lit > 20, "{lit}");
    }

    /// Its samples reach where the beams are: many lit.
    #[test]
    fn its_samples_reach_the_beams() {
        let lit = samples()
            .iter()
            .filter(|s| shade(s.px, s.size, s.time, &s.music)[0] > 0.02)
            .count();
        assert!(lit > 400, "{lit}");
    }
}
