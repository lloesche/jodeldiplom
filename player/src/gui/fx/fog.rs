//! Fog creeping in at the screen's edges: felt fog along the bottom under a
//! clay moon, made in felt and clay ([`super::crafts`], behind the stage's
//! HUD: [`puffs`]), two rows of felt clouds drifting sideways and bobbing,
//! the moon glowing high to the right, and now and then
//! a pair of eyes of glowing clay opening between them, their pupils
//! peering in, blinking, and closing again; and a screen pass over the
//! finished frame, a cold haze drifting sideways and rising slowly, deepest
//! at the bottom, shallower up the sides and along the top, its inner edge
//! ragged in wisps, over a cold darkening towards the edges (the grade's
//! vignette, dusk purple). It breathes with the bass and swells on a bar's
//! first beat (as sure as the beat grid is).
//!
//! It keeps what the singer reads as the fire does
//! ([`super::edge_fire`]): only a little of it inside the lyric band
//! ([`KEEP`]'s `in_band`), nothing in the score's corner, the badge, the
//! meter or the lane's felt ([`Clear`]: the haze never washes its words
//! out), each edge feathered.
//!
//! A theme holds it throughout ([`crate::theme::Theme::always`]); no row
//! lists it. [`fog`] is the shader's reference ([`wgsl`]: `fx_fog`), held
//! to it on the GPU ([`REFERENCE`]). It is drawn only in strips along the
//! edges, as far in as it reaches ([`deepest`]), and everything past it in
//! them returns at once.
//!
//! Its look ([`Spec::params`], `p`): `x` how much it breathes and swells
//! with the music (1 as made, 0 not at all), `y` how fast it drifts (1 as
//! made), `z` how much its eyes show (1 as made, 0 none).

use jodel_rhythm::stems::Stem;

use super::crafts::{color, Kit};
use super::helpers::{lattice, sat, smoothstep, speed, vnoise};
use super::screen_pass::{draw_strips, Edges, KeepClear};
use super::{At, Clear, Fx, Layer, Live, Music, Out, Reference, Slot, Spec};
use crate::gui::stage::shapes::bits::Outline;
use crate::gui::stage::shapes::made;

/// The fog: a strip along an edge (`quad`), the lyric band's top and
/// bottom in `shape[0..2]`, what it keeps clear as [`Clear::on`] puts it,
/// `params[1]` its strength (its look the shaders' `looks`).
pub const FOG: f32 = Fx::Fog.kind(0);

/// Fog at the screen's edges.
pub const SPEC: Spec = Spec {
    name: "fog",
    ident: "fog",
    at: &[Layer::Under, Layer::Screen],
    draw,
    kinds: &["fog"],
    wgsl: Some(wgsl),
    params: [1.0, 1.0, 1.0, 0.0],
    reference: Some(REFERENCE),
    // The screen's edges: they keep still as it shakes.
    still: true,
    ..Spec::NONE
};

fn draw(at: &At, live: &Live, _: &mut Slot, out: &mut Out) {
    let grow = swell(&live.music, live.look);
    if let &At::Under { area, .. } = at {
        let size = super::far_corner(area);
        let mut kit = Kit::new(made::unit(area.3), out.shapes);
        let felt = live.theme.ui.raised;
        puffs(
            &mut kit,
            (size, felt),
            live.clock as f32,
            (live.strength, live.look, grow),
        );
        return;
    }
    draw_strips(FOG, EDGES, (at, live, out), |h| deepest(h, grow));
}

/// The felt fog along the bottom of a frame `size` at `time`, of felt from
/// `felt` (the theme's raised felt, lightened), `strength` strong, `p`
/// its look, `grow` times as deep as with no music ([`swell`]): the moon, a row of felt clouds behind (larger, darker),
/// the eyes peering out between the rows now and then, a row in front;
/// nothing at no strength.
pub fn puffs(
    kit: &mut Kit,
    (size, felt): ((f32, f32), iced::Color),
    time: f32,
    (strength, p, grow): (f32, [f32; 4], f32),
) {
    if strength <= 0.0 {
        return;
    }
    let s = strength.min(1.0);
    let h = size.1;
    let t = time * speed(p);
    kit.alpha(s);
    // The moon over the night the fog is in, high to the right.
    kit.figure((MOON.0 * size.0, MOON.1 * h), MOON_R * h, 0.0, false)
        .seed(5100);
    let pale = color(MOON_RGB);
    let moon = kit
        .clay((0.0, 0.0), (1.0, 1.0), pale)
        .emit(0.5)
        .glow(iced::Color { a: 0.7, ..pale });
    kit.put_clay(moon, Outline::Box, 0.0);
    let (back, front) = (
        crate::gui::look::lit(felt, BACK),
        crate::gui::look::lit(felt, FRONT),
    );
    for (row, (fill, big, drift, rise)) in [(back, 1.25, 0.012, 0.72), (front, 1.0, -0.02, 0.3)]
        .into_iter()
        .enumerate()
    {
        if row == 1 {
            eyes(kit, size, t, sat(p[2]) * s, grow);
            kit.alpha(s);
        }
        let gap = h * PUFF_GAP * big;
        let n = (size.0 / gap).ceil() as i32 + 2;
        let slide = (t * drift * h).rem_euclid(gap);
        for i in 0..n {
            let k = i as f32;
            let seed = lattice(k, 41.0 + row as f32);
            let r = h * PUFF * big * (0.8 + 0.4 * seed) * grow;
            let bob = h * 0.006 * (t * 0.7 + seed * 6.3).sin();
            let x = (k - 1.0 + 0.35 * (lattice(k, 43.0 + row as f32) - 0.5)) * gap + slide;
            let y = h - r * (rise + 0.25 * (lattice(k, 47.0 + row as f32) - 0.5)) + bob;
            kit.figure((x, y), r, 0.0, false)
                .seed(5200 + i as u32 + 97 * row as u32);
            let cloud = kit.felt((0.0, 0.0), (1.0, 0.82), fill);
            kit.put_felt(cloud, Outline::Box, 0.0);
        }
    }
}

/// The eyes opening in the fog along the bottom of a frame `size` at `t`
/// (the look's own time), `shows` how much of them shows, the fog
/// `grow` times as deep: a pair now and then in a cell along the bottom,
/// staying a while (fading in and out), blinking; each a bead of glowing
/// clay, its pupil a slit of dark felt peering in towards the other.
fn eyes(kit: &mut Kit, size: (f32, f32), t: f32, shows: f32, grow: f32) {
    if shows <= 0.0 {
        return;
    }
    let h = size.1;
    let c = h * EYE_CELL;
    let deep = deepest(h, grow);
    for column in 0..(size.0 / c).ceil() as i32 {
        let column = column as f32;
        let stay = t / EYE_STAY + lattice(column, 3.0);
        let epoch = stay.floor();
        let r = lattice(column, epoch);
        if r <= 0.82 {
            continue;
        }
        let phase = stay - epoch;
        let er = h * EYE;
        let ex = (column + 0.5) * c;
        let ey = size.1 - deep * (0.3 + 0.35 * lattice(column + 11.0, epoch));
        let blink = ((t * BLINK + r * 13.0).fract() - 0.5).abs();
        let open = smoothstep(0.0, 0.04, blink).max(0.05);
        let fade = smoothstep(0.0, 0.15, phase) * (1.0 - smoothstep(0.8, 1.0, phase));
        kit.alpha(fade * shows);
        for side in [-1.0f32, 1.0] {
            kit.figure((ex + side * er * APART, ey), er, 0.0, false)
                .seed(5400 + column as u32 * 2 + u32::from(side > 0.0));
            let glow = color(EYE_GLOW);
            let eye = kit
                .clay((0.0, 0.0), (1.0, 1.3 * open), glow)
                .emit(0.85)
                .glow(iced::Color { a: 0.8, ..glow });
            kit.put_clay(eye, Outline::Box, 0.0);
            let pupil = kit
                .felt((-side * 0.3, 0.0), (0.3, 0.85 * open), color(PUPIL))
                .height(-1.0);
            kit.put_felt(pupil, Outline::Box, 0.0);
        }
    }
}

/// Where the moon is (shares of the width and the height), its radius (a
/// share of the height) and its clay's colour (sRGB).
const MOON: (f32, f32) = (0.74, 0.11);
const MOON_R: f32 = 0.05;
const MOON_RGB: [f32; 3] = [0.96, 0.94, 0.78];
/// How much lighter than the theme's raised felt the clouds are, behind and
/// in front; how far apart they are and how large, shares of the frame's
/// height (the front row's).
const BACK: f32 = 0.06;
const FRONT: f32 = 0.18;
const PUFF_GAP: f32 = 0.085;
const PUFF: f32 = 0.06;

/// How deep the fog is (pixels) at the bottom of a frame `h` high, `grow`
/// times as deep as with no music ([`swell`]): how deep its strips are
/// ([`Edges::strips`]).
pub fn deepest(h: f32, grow: f32) -> f32 {
    h * HIGH * grow
}

/// How deep the fog is at the bottom, a share of the frame's height (with
/// no music).
const HIGH: f32 = 0.18;
/// How deep up the sides and along the top, a share of the bottom's.
const EDGES: Edges = Edges {
    side: 0.65,
    top: 0.35,
};
/// How much deeper it is with the bass at its loudest, and on a beat and a
/// bar's first beat (their pulses at their height, the grid sure).
const BREATH: f32 = 0.3;
const PULSE: f32 = 0.05;
const SURGE: f32 = 0.15;
/// How much of it covers the frame at most, and how much the cold
/// darkening under it does, at the edge.
const THICK: f32 = 0.5;
const DARK: f32 = 0.62;
/// How it keeps what the singer reads: thinning a share of the frame's
/// height round the lyric band and what is kept clear, as much as this of
/// it showing in the band at most.
const KEEP: KeepClear = KeepClear {
    feather: 0.06,
    in_band: 0.3,
};
/// The haze's colour, and the darkening's (sRGB).
const HAZE: [f32; 3] = [0.7, 0.85, 0.8];
const COLD: [f32; 3] = [0.05, 0.0, 0.09];
/// The eyes: their cells along the bottom (a share of the height), how
/// long a pair stays (seconds), how large an eye is (a share of the
/// height), their glow and their pupils (sRGB); how often a pair blinks
/// (a second).
const EYE_CELL: f32 = 0.11;
const EYE_STAY: f32 = 3.5;
const EYE: f32 = 0.011;
const EYE_GLOW: [f32; 3] = [0.85, 1.0, 0.4];
const PUPIL: [f32; 3] = [0.06, 0.1, 0.0];
const BLINK: f32 = 0.35;
/// How far apart an eye is from the pair's middle, in eye sizes.
const APART: f32 = 1.4;

/// How many times as deep the music `m` makes the fog (1 with no music),
/// `p` its look (`x` how much).
pub fn swell(m: &Music, p: [f32; 4]) -> f32 {
    let bass = m.stems[Stem::Bass as usize];
    1.0 + p[0].max(0.0) * (BREATH * bass + m.kick(PULSE, SURGE))
}

/// The fog at pixel `px` of a frame `size` (pixels) at `time` (seconds),
/// `strength` 0 (none) to 1 (as thick as it gets), `band` the lyric band's
/// top and bottom (none where the bottom is not below the top), what it
/// keeps `clear` (each box none where it is not wider than nothing), `p`
/// its look, with the music `m`: premultiplied colour and coverage, in the
/// stage's colours (an sRGB frame takes them through its `out_rgb`).
pub fn fog(
    px: (f32, f32),
    size: (f32, f32),
    time: f32,
    (strength, band): (f32, (f32, f32)),
    clear: &Clear,
    p: [f32; 4],
    m: &Music,
) -> [f32; 4] {
    if strength <= 0.0 {
        return [0.0; 4];
    }
    let s = strength.min(1.0);
    let h = size.1;
    let kept = KEEP.keep(px, h, band, clear);
    let deep = deepest(h, swell(m, p));
    // How far in, a share of its depth at the nearest edge.
    let u = EDGES.depth(px, size, deep);
    if u >= 1.0 {
        return [0.0; 4];
    }
    let t = time * speed(p);
    let n = 0.6 * vnoise(px.0 / (h * 0.2) + t * 0.12, px.1 / (h * 0.14) - t * 0.04)
        + 0.4
            * vnoise(
                px.0 / (h * 0.08) - t * 0.2 + 17.0,
                px.1 / (h * 0.06) + t * 0.05 + 5.0,
            );
    // Its inner edge ragged in wisps; thicker where the noise is.
    let density = (1.0 - smoothstep(0.1, 0.95, u + (n - 0.5) * 0.7)) * (0.5 + 0.5 * n);
    let haze = density * THICK * s;
    let vignette = 1.0 - smoothstep(0.0, 1.0, u);
    let dark = vignette * vignette * DARK * s;
    let rgb = [0, 1, 2].map(|i| HAZE[i] * haze + COLD[i] * dark * (1.0 - haze));
    let a = haze + dark * (1.0 - haze);
    let keep = kept.keep;
    [
        rgb[0].min(1.0) * keep,
        rgb[1].min(1.0) * keep,
        rgb[2].min(1.0) * keep,
        a * keep,
    ]
}

/// [`fog`] in WGSL: `fx_fog` and its helpers (each named `fog_...`), and
/// its strips drawn with it (`fog_shape`: its colours the stage's, as the
/// frame takes them through `out_rgb`).
pub fn wgsl() -> String {
    let v = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let (side, top, feather, in_band) = (EDGES.side, EDGES.top, KEEP.feather, KEEP.in_band);
    format!(
        "const FOG_HIGH: f32 = {HIGH:?};\nconst FOG_SIDE: f32 = {side:?};\nconst FOG_TOP: f32 = {top:?};\nconst FOG_BREATH: f32 = {BREATH:?};\nconst FOG_PULSE: f32 = {PULSE:?};\nconst FOG_SURGE: f32 = {SURGE:?};\nconst FOG_THICK: f32 = {THICK:?};\nconst FOG_DARK: f32 = {DARK:?};\nconst FOG_IN_BAND: f32 = {in_band:?};\nconst FOG_FEATHER: f32 = {feather:?};\nconst FOG_HAZE: vec3<f32> = {};\nconst FOG_COLD: vec3<f32> = {};\n{SHADER}",
        v(HAZE),
        v(COLD)
    )
}

const SHADER: &str = r"
fn fog_shape(o: Out, p: vec2<f32>, k: u32) -> vec4<f32> {
    let c = fx_fog(p, screen.size, screen.time, vec3<f32>(o.params.y, o.shape.xy), mat4x4<f32>(o.color2, o.color, o.uv, o.strain), looks[FX_FOG], music);
    return vec4<f32>(out_rgb(c.rgb), c.a);
}

fn fog_swell(m: Music, p: vec4<f32>) -> f32 {
    let kick = m.tempo.y * (FOG_PULSE * m.beat.z + FOG_SURGE * m.beat.w);
    return 1.0 + max(p.x, 0.0) * (FOG_BREATH * m.stems[STEM_BASS] + kick);
}

fn fx_fog(px: vec2<f32>, size: vec2<f32>, time: f32, sb: vec3<f32>, clear: mat4x4<f32>, p: vec4<f32>, m: Music) -> vec4<f32> {
    let strength = sb.x;
    let band = sb.yz;
    if strength <= 0.0 {
        return vec4<f32>(0.0);
    }
    let s = min(strength, 1.0);
    let h = size.y;
    let kept = fx_keep_clear(px, h, band, clear, FOG_FEATHER, FOG_IN_BAND);
    let deep = h * FOG_HIGH * fog_swell(m, p);
    let u = fx_edge_depth(px, size, deep, FOG_SIDE, FOG_TOP);
    if u >= 1.0 {
        return vec4<f32>(0.0);
    }
    let t = time * fx_speed(p);
    let n = 0.6 * vnoise(px.x / (h * 0.2) + t * 0.12, px.y / (h * 0.14) - t * 0.04)
        + 0.4 * vnoise(px.x / (h * 0.08) - t * 0.2 + 17.0, px.y / (h * 0.06) + t * 0.05 + 5.0);
    let density = (1.0 - smoothstep(0.1, 0.95, u + (n - 0.5) * 0.7)) * (0.5 + 0.5 * n);
    let haze = density * FOG_THICK * s;
    let vignette = 1.0 - smoothstep(0.0, 1.0, u);
    let dark = vignette * vignette * FOG_DARK * s;
    let rgb = FOG_HAZE * haze + FOG_COLD * dark * (1.0 - haze);
    let a = haze + dark * (1.0 - haze);
    let keep = kept.y;
    return vec4<f32>(min(rgb, vec3<f32>(1.0)) * keep, a * keep);
}
";

/// The fog at pixels near every edge, in and round the lyric band and
/// what is kept clear (the score's corner, the badge and the meter: each
/// none in a few), at strengths, times, looks and music (still, swelling
/// on a bar's first beat, the bass loud): the shader's `fx_fog` as
/// [`fog`].
pub const REFERENCE: Reference = Reference {
    samples: || {
        let size = (3024.0f32, 1964.0f32);
        let band = (1330.0, 1650.0);
        let score = [2500.0, 0.0, 3024.0, 160.0];
        let badge = [300.0, 40.0, 1000.0, 150.0];
        let meter = [1100.0, 30.0, 1900.0, 160.0];
        (0..3000)
            .flat_map(|k| {
                let f = k as f32;
                let fr = |m: f32| jodel_looks::math::fract(f * m);
                // Most within a fifth of an edge, many near the bottom
                // (where the eyes are).
                let (x, y) = match k % 5 {
                    0 => (fr(0.613) * size.0, size.1 - fr(0.377) * 450.0),
                    1 => (fr(0.613) * 450.0, fr(0.377) * size.1),
                    2 => (size.0 - fr(0.613) * 450.0, fr(0.377) * size.1),
                    3 => (fr(0.613) * size.0, size.1 - fr(0.377) * 250.0),
                    _ => (fr(0.613) * size.0, fr(0.377) * size.1),
                };
                let strength = [0.0, 0.3, 0.6, 1.0, 1.4][(k / 5) % 5];
                let music = match k % 3 {
                    0 => Music::NEUTRAL,
                    1 => Music::steady(f64::from(fr(0.519)) * 8.0, 120.0, 4, 1.0, 0.0),
                    _ => Music {
                        stems: [fr(0.347), fr(0.123), fr(0.456), fr(0.789)],
                        ..Music::steady(f64::from(fr(0.519)) * 8.0, 96.0, 4, f64::from(fr(0.831)), 0.0)
                    },
                };
                let ins = [
                    [x, y, fr(0.291) * 60.0, strength],
                    [size.0, size.1, band.0, band.1],
                    [fr(0.733) * 1.5, 0.5 + fr(0.417), fr(0.157) * 1.5, 0.0],
                    if k % 7 == 0 { [0.0; 4] } else { score },
                ];
                let badge = if k % 11 == 0 { [0.0; 4] } else { badge };
                let meter = if k % 13 == 0 { [0.0; 4] } else { meter };
                let lane = if k % 3 == 0 { [0.0; 4] } else { super::edge_fire::LANE };
                ins.into_iter().chain(music.uniform()).chain([badge, meter, lane])
            })
            .collect()
    },
    ins: 12,
    outs: 1,
    body: "
    let a = ins[i * 12u];
    let b = ins[i * 12u + 1u];
    let m = Music(ins[i * 12u + 4u], ins[i * 12u + 5u], ins[i * 12u + 6u], ins[i * 12u + 7u], ins[i * 12u + 8u]);
    let clear = mat4x4<f32>(ins[i * 12u + 3u], ins[i * 12u + 9u], ins[i * 12u + 10u], ins[i * 12u + 11u]);
    outs[i] = fx_fog(a.xy, b.xy, a.z, vec3<f32>(a.w, b.zw), clear, ins[i * 12u + 2u], m);",
    cpu: |s| {
        let px = (s[0][0], s[0][1]);
        let size = (s[1][0], s[1][1]);
        let band = (s[1][2], s[1][3]);
        let m = Music::from_uniform(&[s[4], s[5], s[6], s[7], s[8]]);
        let clear = Clear {
            score: s[3],
            badge: s[9],
            meter: s[10],
            lane: s[11],
        };
        vec![fog(px, size, s[0][2], (s[0][3], band), &clear, s[2], &m)]
    },
    near: (4e-3, 0.0),
    shows: |o| o[0][3] > 0.05,
    least: 500,
};

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (f32, f32) = (3024.0, 1964.0);
    const BAND: (f32, f32) = (1330.0, 1650.0);
    const SCORE: [f32; 4] = [2500.0, 0.0, 3024.0, 160.0];
    const CLEAR: Clear = Clear {
        score: SCORE,
        badge: [300.0, 40.0, 1000.0, 150.0],
        meter: [1100.0, 30.0, 1900.0, 160.0],
        lane: super::super::edge_fire::LANE,
    };
    const LOOK: [f32; 4] = SPEC.params;

    fn at(px: (f32, f32), t: f32) -> [f32; 4] {
        fog(px, SIZE, t, (1.0, BAND), &CLEAR, LOOK, &Music::NEUTRAL)
    }

    /// Strength none: nothing anywhere, exactly.
    #[test]
    fn at_no_strength_there_is_none() {
        for k in 0..2000 {
            let f = k as f32;
            let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
            let none = fog(px, SIZE, f, (0.0, BAND), &CLEAR, LOOK, &Music::NEUTRAL);
            assert_eq!(none, [0.0; 4]);
        }
    }

    /// It lies along the edges, thickest at the bottom, and leaves the
    /// middle alone; every value within bounds, premultiplied.
    #[test]
    fn it_lies_at_the_edges_and_leaves_the_middle_alone() {
        let mean = |pts: &mut dyn Iterator<Item = (f32, f32)>| {
            let v: Vec<f32> = pts.map(|p| at(p, 3.0)[3]).collect();
            v.iter().sum::<f32>() / v.len() as f32
        };
        let bottom = mean(&mut (0..200).map(|k| (400.0 + k as f32 * 4.0, SIZE.1 - 20.0)));
        let side = mean(&mut (0..200).map(|k| (15.0, 300.0 + k as f32 * 4.0)));
        let middle = mean(&mut (0..200).map(|k| (900.0 + k as f32 * 4.0, 900.0)));
        assert!(bottom > 0.3 && side > 0.2, "{bottom} {side}");
        assert_eq!(middle, 0.0);
        for k in 0..20_000 {
            let f = k as f32;
            let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
            let c = at(px, f * 0.01);
            assert!((0.0..=1.0).contains(&c[3]), "{c:?}");
            assert!(c[..3].iter().all(|&v| (0.0..=1.0).contains(&v)), "{c:?}");
        }
    }

    /// What the singer reads is kept: the score's corner wholly clear,
    /// the lyric band at most a little.
    #[test]
    fn what_the_singer_reads_is_kept_clear() {
        for k in 0..400 {
            let f = k as f32;
            let corner = (
                2600.0 + (f * 0.37).fract() * 400.0,
                (f * 0.61).fract() * 150.0,
            );
            assert_eq!(at(corner, f * 0.1)[3], 0.0, "{corner:?}");
            let band = (
                (f * 0.37).fract() * 300.0,
                1400.0 + (f * 0.61).fract() * 200.0,
            );
            assert!(at(band, f * 0.1)[3] <= KEEP.in_band + 1e-4, "{band:?}");
        }
    }

    /// The strips hold all of it at its deepest, none over another.
    #[test]
    fn the_strips_hold_it_all() {
        let loud = Music {
            stems: [1.0; 4],
            ..Music::steady(8.0, 120.0, 4, 1.0, 0.0)
        };
        let grow = swell(&loud, LOOK);
        assert!(grow > 1.3, "{grow}");
        let strips = EDGES.strips((0.0, 0.0, SIZE.0, SIZE.1), deepest(SIZE.1, grow));
        for k in 0..20_000 {
            let f = k as f32;
            let px = ((f * 0.613).fract() * SIZE.0, (f * 0.377).fract() * SIZE.1);
            let c = fog(px, SIZE, f * 0.01, (1.0, BAND), &Clear::NONE, LOOK, &loud);
            let inside = |s: &[f32; 4]| px.0 >= s[0] && px.0 < s[2] && px.1 >= s[1] && px.1 < s[3];
            if c[3] > 0.0 {
                assert!(strips.iter().any(inside), "{px:?}");
            }
        }
    }

    /// The felt fog along the bottom over some seconds: felt clouds in two
    /// rows, all low (none above the bottom fifth); eyes of glowing clay
    /// opening in it now and then, each a glowing bead with its felt pupil;
    /// none with the eyes turned off; nothing at no strength.
    #[test]
    fn felt_fog_lies_low_and_eyes_open_in_it_now_and_then() {
        use crate::gui::stage::gpu::Shape;
        let made = |t: f32, s: f32, p: [f32; 4]| {
            let mut out = Vec::new();
            let mut kit = Kit::new(2.0, &mut out);
            puffs(
                &mut kit,
                (SIZE, crate::theme::HALLOWEEN.ui.raised),
                t,
                (s, p, 1.0),
            );
            out
        };
        let (mut eyes, mut clouds) = (0, 0);
        for t in 0..40 {
            let bits = made(t as f32 * 0.5, 1.0, LOOK);
            // The moon first, high up.
            assert!(bits[0].is(Shape::ClayBit) && bits[0].shape[1] < SIZE.1 * 0.2);
            for i in &bits[1..] {
                assert!(i.shape[1] > SIZE.1 * 0.8, "{:?}", i.shape);
                if i.is(Shape::ClayBit) {
                    assert!(i.strain[1] > 0.5, "an eye glows");
                    eyes += 1;
                } else {
                    clouds += 1;
                }
            }
            let shut = made(t as f32 * 0.5, 1.0, [LOOK[0], LOOK[1], 0.0, 0.0]);
            assert!(shut[1..].iter().all(|i| i.is(Shape::FeltBit)));
            assert!(made(t as f32 * 0.5, 0.0, LOOK).is_empty());
        }
        assert!(eyes > 10 && clouds > 40 * 20, "{eyes} {clouds}");
    }
}
