//! The angels and the ghosts a flight brings down ([`super::flight`]):
//! each angel drifting down the screen, swaying, its wings beating, star
//! dust trailing ([`crate::gui::particles::Kind::Angels`], one record a
//! flight, worked out in the particles' vertex shader and on the
//! processor, each angel made in felt and clay behind the stage or in
//! front of it, angel by angel, as [`super::flight::Flights`] has every
//! flight's figures: [`made_angel`]); each ghost the same, a little felt
//! ghost wailing "ooh", its hem bobbing (`Kind::Ghosts`, [`made_ghost`]).
//!
//! [`angel`] is the shader's maths on the processor ([`wgsl`]), held to it
//! on the GPU (`crate::gui::shader_check`).

use std::f32::consts::FRAC_PI_2;

use iced::Color;

use super::crafts::{begin, color, toward, Kit};
use super::flight::Figure;
use crate::gui::particles::{FigureOf, Look, Spray, Sprite};
use crate::gui::shine::hue;
use crate::gui::sparks::{rand, TAU};
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::mix3;

/// How long a flight of angels (or ghosts) takes to come down, in seconds.
pub const ANGELS_LIFE: f32 = 6.0;
/// The angels in a flight (its first quads; the rest are their dust).
pub const ANGELS: u32 = 5;
/// The latest an angel comes in after its flight comes, in seconds; each
/// takes the rest of the flight's life to come down.
const COMING: f32 = 1.4;
/// The angels' warm white glow (sRGB).
pub const GLOW: [f32; 3] = [1.0, 0.95, 0.8];
/// The ghosts' pale mint glow (sRGB).
pub const GHOST: [f32; 3] = [0.78, 1.0, 0.88];

/// When angel `k` of flight `s` comes in (seconds from the flight's
/// start): it is on the screen from then for [`ANGELS_LIFE`] less
/// [`COMING`].
fn coming(s: &Spray, k: u32) -> f32 {
    rand(s.seed, k, 0) * COMING
}

/// The figure a quad of a flight of angels (or ghosts) is of: its angel
/// with its dust.
pub const FIGURE_OF: FigureOf = (|q| Some(q % ANGELS), "q % ANGELS");

/// The angels (or ghosts) of flight `s` as its figures: each on the screen
/// from when it comes in until it is down, any of them allowed in front
/// of the stage ([`super::flight::Flights`]).
pub fn figures(s: &Spray) -> Vec<Figure> {
    (0..ANGELS)
        .map(|k| Figure {
            on: (coming(s, k), coming(s, k) + ANGELS_LIFE - COMING),
            front: true,
        })
        .collect()
}
/// Quad `q` of a flight of ghosts `s`, `age` seconds on: as an angel's
/// ([`angel`]), each a ghost.
pub fn ghost(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    angel(s, q, age).map(|sp| match sp.look {
        Look::Angel => Sprite {
            look: Look::Ghost,
            ..sp
        },
        _ => sp,
    })
}

/// [`ghost`] in WGSL (with [`angel`]'s, [`wgsl`]).
pub fn ghost_wgsl() -> String {
    GHOST_MOTION.to_owned()
}

const GHOST_MOTION: &str = r"
fn ghost(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o = angel(at, rgb, size, seed, q, age);
    if o.look == LOOK_ANGEL {
        o.look = LOOK_GHOST;
    }
    return o;
}
";

/// Quad `q` of a flight of angels `s`, `age` seconds on: the first
/// [`ANGELS`] each an angel (coming in at its own time, drifting down and
/// swaying, its wings beating: `turn` their phase), the others dust off
/// them (falling slower, twinkling).
pub fn angel(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    let k = q % ANGELS;
    let a = |j: u32| rand(s.seed, k, j);
    // Its angel's way: in at its time, down over the screen.
    let delay = coming(s, k);
    let t = (age - delay) / (ANGELS_LIFE - COMING);
    if !(0.0..1.0).contains(&t) {
        return None;
    }
    let x0 = s.at.0 + (a(1) * 2.0 - 1.0) * s.band();
    let fall = s.screen_height() * (0.45 + 0.35 * a(2));
    let sway = s.size * (0.6 + 0.6 * a(3));
    let ax = x0 + sway * (age * (0.9 + 0.5 * a(4)) + a(5) * TAU).sin();
    let ay = s.at.1 + fall * t + s.size * 0.4 * (age * 1.7 + a(6) * TAU).sin() * 0.3;
    let fade = (t * 6.0).min(1.0) * ((1.0 - t) * 3.0).min(1.0);
    if q < ANGELS {
        return Some(Sprite {
            at: (ax, ay),
            half: (s.size * 0.5, s.size * 0.5),
            alpha: fade,
            rgb: s.rgb,
            look: Look::Angel,
            turn: age * (7.0 + 2.0 * a(7)),
        });
    }
    // Dust: left behind along its way, drifting down, fading.
    let born = r(0) * 0.9;
    let d = (age - delay - born * (ANGELS_LIFE - COMING)).max(0.0);
    let life = 0.9 + 0.8 * r(1);
    if d <= 0.0 || d >= life {
        return None;
    }
    let tb = born;
    let bx =
        x0 + sway * ((delay + tb * (ANGELS_LIFE - COMING)) * (0.9 + 0.5 * a(4)) + a(5) * TAU).sin();
    let by = s.at.1 + fall * tb + s.size * 0.4;
    let u = d / life;
    let ray = s.size * (0.08 + 0.08 * r(2)) * (1.0 - 0.5 * u);
    Some(Sprite {
        at: (bx + (r(3) - 0.5) * s.size * 0.8, by + s.size * 0.5 * d),
        half: (ray, ray),
        alpha: (1.0 - u) * (0.6 + 0.4 * (d * 20.0 + r(4) * TAU).sin()) * fade.max(0.3),
        rgb: mix3(s.rgb, hue(r(5)), 0.25),
        look: Look::Sparkle,
        turn: r(6) * TAU,
    })
}

/// [`angel`] in WGSL: for the particles' shader (which gives it `r`,
/// `hue`, `Sp` and the looks' numbers).
pub fn wgsl() -> String {
    format!("\nconst ANGELS_LIFE: f32 = {ANGELS_LIFE:?};\nconst ANGELS: u32 = {ANGELS}u;\nconst ANGELS_COMING: f32 = {COMING:?};\n{MOTION}")
}

const MOTION: &str = r"
fn angel(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    let k = q % ANGELS;
    let delay = r(seed, k, 0u) * ANGELS_COMING;
    let t = (age - delay) / (ANGELS_LIFE - ANGELS_COMING);
    if t < 0.0 || t >= 1.0 {
        return o;
    }
    let x0 = at.x + (r(seed, k, 1u) * 2.0 - 1.0) * at.z;
    let fall = at.w * (0.45 + 0.35 * r(seed, k, 2u));
    let sway = size * (0.6 + 0.6 * r(seed, k, 3u));
    let ax = x0 + sway * sin(age * (0.9 + 0.5 * r(seed, k, 4u)) + r(seed, k, 5u) * TAU);
    let ay = at.y + fall * t + size * 0.4 * sin(age * 1.7 + r(seed, k, 6u) * TAU) * 0.3;
    let fade = min(t * 6.0, 1.0) * min((1.0 - t) * 3.0, 1.0);
    if q < ANGELS {
        o.at = vec2<f32>(ax, ay);
        o.half = vec2<f32>(size * 0.5);
        o.alpha = fade;
        o.rgb = rgb;
        o.look = LOOK_ANGEL;
        o.turn = age * (7.0 + 2.0 * r(seed, k, 7u));
        o.shows = 1u;
        return o;
    }
    let born = r(seed, q, 0u) * 0.9;
    let d = max(age - delay - born * (ANGELS_LIFE - ANGELS_COMING), 0.0);
    let life = 0.9 + 0.8 * r(seed, q, 1u);
    if d <= 0.0 || d >= life {
        return o;
    }
    let bx = x0 + sway * sin((delay + born * (ANGELS_LIFE - ANGELS_COMING)) * (0.9 + 0.5 * r(seed, k, 4u)) + r(seed, k, 5u) * TAU);
    let by = at.y + fall * born + size * 0.4;
    let u = d / life;
    let ray = size * (0.08 + 0.08 * r(seed, q, 2u)) * (1.0 - 0.5 * u);
    o.at = vec2<f32>(bx + (r(seed, q, 3u) - 0.5) * size * 0.8, by + size * 0.5 * d);
    o.half = vec2<f32>(ray);
    o.alpha = (1.0 - u) * (0.6 + 0.4 * sin(d * 20.0 + r(seed, q, 4u) * TAU)) * max(fade, 0.3);
    o.rgb = mix(rgb, hue(r(seed, q, 5u)), 0.25);
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 6u) * TAU;
    o.shows = 1u;
    return o;
}

";

/// An angel at quad `p` (`half.x` its size, `turn` its wings' phase),
/// made in felt and clay ([`super::crafts`]): two felt wings off its
/// shoulders, lifting and falling as they beat, a felt robe in its colour
/// toward white, a head of clay and a halo of gold clay glowing over it.
pub fn made_angel(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, 0.0);
    if !kit.shows() {
        return;
    }
    let beat = 0.45 + 0.35 * p.turn.sin();
    let wing = toward(p.rgb, [0.92, 0.94, 1.0], 0.6);
    for side in [-1.0f32, 1.0] {
        let w = kit
            .felt((side * 0.36, -0.08), (0.17, 0.4), wing)
            .stitch(toward(p.rgb, [0.7, 0.72, 0.8], 0.7))
            .inset(1.2);
        kit.put_felt(w, Outline::Leaf, side * (FRAC_PI_2 - beat));
    }
    let robe = kit.felt((0.0, 0.22), (0.36, 0.46), toward(p.rgb, [1.0; 3], 0.7));
    kit.put_felt(robe, Outline::Drop, 0.0);
    let head = kit.clay((0.0, -0.36), (0.17, 0.17), color(SKIN));
    kit.put_clay(head, Outline::Box, 0.0);
    let gold = color(HALO);
    let halo = kit
        .clay((0.0, -0.64), (0.24, 0.065), gold)
        .emit(0.6)
        .glow(Color { a: 0.7, ..gold });
    kit.put_clay(halo, Outline::Box, 0.0);
}

/// A little ghost at quad `p` (`half.x` its size, `turn` its hem's phase),
/// made in felt ([`super::crafts`]): a body of felt in its colour toward
/// white, three felt bobbles along its hem bobbing in turn, its eyes and
/// its mouth wailing "ooh" sunk into it in dark felt.
pub fn made_ghost(p: &Sprite, kit: &mut Kit) {
    let kit = begin(kit, p, p.half.0, 0.0);
    if !kit.shows() {
        return;
    }
    let sheet = toward(p.rgb, [1.0; 3], 0.65);
    for k in 0..3 {
        let x = (k as f32 - 1.0) * 0.3;
        let bob = 0.04 * (p.turn * 0.6 + k as f32 * 2.1).sin();
        let hem = kit.felt((x, 0.56 + bob), (0.17, 0.17), sheet);
        kit.put_felt(hem, Outline::Box, 0.0);
    }
    let body = kit.felt((0.0, 0.05), (0.45, 0.55), sheet);
    kit.put_felt(body, Outline::Box, 0.0);
    let dark = color(FACE);
    for side in [-1.0f32, 1.0] {
        let eye = kit
            .felt((side * 0.16, -0.12), (0.075, 0.09), dark)
            .height(-1.0);
        kit.put_felt(eye, Outline::Box, 0.0);
    }
    let mouth = kit.felt((0.0, 0.12), (0.075, 0.11), dark).height(-1.0);
    kit.put_felt(mouth, Outline::Box, 0.0);
}

/// An angel's head, its halo's gold and a ghost's face (sRGB).
const SKIN: [f32; 3] = [1.0, 0.82, 0.68];
const HALO: [f32; 3] = [1.0, 0.8, 0.32];
const FACE: [f32; 3] = [0.12, 0.1, 0.16];
