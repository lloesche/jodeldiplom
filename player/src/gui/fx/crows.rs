//! Crows, the flight Fall sends over while the singing is at the top
//! ([`crate::theme::Flight::Crows`], [`super::flight`]): each flight
//! [`CROWS`] crows crossing the screen, all the one way, each at its own
//! height, pace and time, bobbing a little; each flaps its wings a while
//! (a beat a third of a second or so), then glides on them held up in a
//! shallow V, then flaps again.
//!
//! Each crow is a figure of its flight ([`FIGURE_OF`], [`figures`]),
//! drawn behind the stage or in front of it as
//! [`super::flight::Flights`] decides (any crow may be in front, the shared
//! rule keeping it to a third of the figures).
//!
//! A flight is one burst of one record ([`crate::gui::particles::Kind::Crows`],
//! [`crows`]), worked out in the particles' vertex shader, its quads drawn
//! in their order: first each crow, made in felt and clay (its head, its
//! body and its fan of a tail, its two wings in black felt, a beak and a
//! glint of an eye in clay: [`made`]); then the sun's glow round each,
//! outside it, light ([`DRAW_CROW_GLOW`]). A crow's `half.x` is
//! negative where it flies to the left (it is drawn turned round), and its
//! `turn` is where its wings are (1 up, -1 down).
//!
//! [`crows`] is the shader's maths on the processor ([`wgsl`]), held to it
//! on the GPU (`crate::gui::shader_check`).

use super::crafts::{color, Kit};
use super::flight::Figure;
use crate::gui::particles::{FigureOf, Look, Spray, Sprite};
use crate::gui::sparks::{rand, TAU};
use crate::gui::stage::shapes::bits::Outline;
use jodel_looks::math::{fract, smoothstep};

/// The crows in a flight (its first quads their bodies, the next their
/// glows).
pub const CROWS: u32 = 4;
/// The latest a crow sets off after the flight comes, and how long the
/// quickest and the slowest take across, in seconds.
const LATEST: f32 = 1.5;
const QUICKEST: f32 = 4.0;
const SLOWEST: f32 = 5.0;
/// How long a flight of crows lasts, in seconds: the last across.
pub const CROW_LIFE: f32 = LATEST + SLOWEST;
/// Where the wings are held while gliding (1 up, -1 down).
const GLIDE: f32 = 0.3;
/// How long a crow flaps and glides in turn (the shortest), and the share
/// of it spent flapping.
const CYCLE: f32 = 1.9;
const FLAPPING: f32 = 0.6;
/// The low sun's glow round a crow (sRGB): warm amber.
pub const GLOW: [f32; 3] = [1.0, 0.62, 0.26];

/// When crow `k` of flight `s` sets off and how long it takes across,
/// seconds.
fn way(s: &Spray, k: u32) -> (f32, f32) {
    let a = |j: u32| rand(s.seed, k, j);
    (a(0) * LATEST, QUICKEST + (SLOWEST - QUICKEST) * a(1))
}

/// The figure a quad of a flight of crows is of: its crow (its body or its
/// glow); the rest none's.
pub const FIGURE_OF: FigureOf = (
    |q| (q < 2 * CROWS).then_some(q % CROWS),
    "select(REST, q % CROWS, q < 2u * CROWS)",
);

/// The crows of flight `s` as its figures: each on the screen from when
/// it sets off until it is across, any of them allowed in front of the
/// stage ([`super::flight::Flights`]).
pub fn figures(s: &Spray) -> Vec<Figure> {
    (0..CROWS)
        .map(|k| {
            let (from, across) = way(s, k);
            Figure {
                on: (from, from + across),
                front: true,
                hangs: None,
            }
        })
        .collect()
}

/// Quad `q` of a flight of crows `s`, `age` seconds on: the first
/// [`CROWS`] each a crow (where it is, turned the way it flies, its wings
/// where they are, fading in and out at the screen's sides), the next as
/// many the glow round each; none else, nor before a crow sets off or once
/// it is across.
pub fn crows(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    if q >= 2 * CROWS {
        return None;
    }
    let (k, look) = if q < CROWS {
        (q, Look::Crow)
    } else {
        (q - CROWS, Look::CrowGlow)
    };
    let a = |j: u32| rand(s.seed, k, j);
    let dir = if rand(s.seed, 0, 9) < 0.5 { 1.0 } else { -1.0 };
    let (from, across) = way(s, k);
    let t = (age - from) / across;
    if !(0.0..1.0).contains(&t) {
        return None;
    }
    let width = 2.0 * s.at.0;
    let run = width + 2.0 * s.size;
    let x = if dir > 0.0 {
        -s.size + run * t
    } else {
        width + s.size - run * t
    };
    let bob = s.size * 0.12 * (age * 2.1 + a(2) * TAU).sin();
    let y = s.at.1 + s.size + s.screen_height() * (0.04 + 0.42 * a(3)) + bob;
    let cycle = CYCLE + 0.5 * a(4);
    let u = fract(age / cycle + a(5));
    let flapping = smoothstep(0.0, 0.08, u) * (1.0 - smoothstep(FLAPPING - 0.08, FLAPPING, u));
    let flap = (TAU * (2.8 + 0.6 * a(6)) * age + a(7) * TAU).sin();
    let half = s.size * 0.55;
    Some(Sprite {
        at: (x, y),
        half: (half * dir, half),
        alpha: (t * 12.0).min(1.0) * ((1.0 - t) * 12.0).min(1.0),
        rgb: s.rgb,
        look,
        turn: GLIDE + (flap - GLIDE) * flapping,
    })
}

/// [`crows`] in WGSL: for the particles' shader (which gives it `r`, `Sp`
/// and the looks' numbers).
pub fn wgsl() -> String {
    format!(
        "
const CROWS: u32 = {CROWS}u;
const CROW_LATEST: f32 = {LATEST:?};
const CROW_QUICKEST: f32 = {QUICKEST:?};
const CROW_SLOWEST: f32 = {SLOWEST:?};
const CROW_GLIDE: f32 = {GLIDE:?};
const CROW_CYCLE: f32 = {CYCLE:?};
const CROW_FLAPPING: f32 = {FLAPPING:?};
{MOTION}"
    )
}

const MOTION: &str = r"
fn crows(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    if q >= 2u * CROWS {
        return o;
    }
    var k = q;
    var look = LOOK_CROW;
    if q >= CROWS {
        k = q - CROWS;
        look = LOOK_CROWGLOW;
    }
    var dir = -1.0;
    if r(seed, 0u, 9u) < 0.5 {
        dir = 1.0;
    }
    let t = (age - r(seed, k, 0u) * CROW_LATEST) / (CROW_QUICKEST + (CROW_SLOWEST - CROW_QUICKEST) * r(seed, k, 1u));
    if t < 0.0 || t >= 1.0 {
        return o;
    }
    let width = 2.0 * at.x;
    let run = width + 2.0 * size;
    var x = width + size - run * t;
    if dir > 0.0 {
        x = -size + run * t;
    }
    let bob = size * 0.12 * sin(age * 2.1 + r(seed, k, 2u) * TAU);
    let y = at.y + size + at.w * (0.04 + 0.42 * r(seed, k, 3u)) + bob;
    let cycle = CROW_CYCLE + 0.5 * r(seed, k, 4u);
    let u = fract(age / cycle + r(seed, k, 5u));
    let flapping = smoothstep(0.0, 0.08, u) * (1.0 - smoothstep(CROW_FLAPPING - 0.08, CROW_FLAPPING, u));
    let flap = sin(TAU * (2.8 + 0.6 * r(seed, k, 6u)) * age + r(seed, k, 7u) * TAU);
    let half = size * 0.55;
    o.at = vec2<f32>(x, y);
    o.half = vec2<f32>(half * dir, half);
    o.alpha = min(t * 12.0, 1.0) * min((1.0 - t) * 12.0, 1.0);
    o.rgb = rgb;
    o.look = look;
    o.turn = CROW_GLIDE + (flap - CROW_GLIDE) * flapping;
    o.shows = 1u;
    return o;
}
";

/// A crow at quad `p` (`half.x` its size, negative flying left: turned
/// round; `turn` where its wings are, 1 up, -1 down), made in felt and clay
/// ([`super::crafts`]): its far wing, a fat drop of a body, its fan of a
/// tail and its head in black felt, its near wing over them, a beak and a
/// glint of an eye in clay.
pub fn made(p: &Sprite, kit: &mut Kit) {
    let s = p.half.0.abs().max(1.0);
    let up = p.turn * 1.45;
    let Some(kit) = kit.sprite(p, s, 0.0) else {
        return;
    };
    kit.mirrored(p.half.0 < 0.0);
    // A wing off the shoulder at `shoulder`, out along `out`, `wide` across.
    let wing = |kit: &mut Kit, shoulder: (f32, f32), out: (f32, f32), wide: f32, fill| {
        let len = out.0.hypot(out.1).max(1e-3);
        let at = (shoulder.0 + out.0 * 0.5, shoulder.1 + out.1 * 0.5);
        let blade = kit.felt(at, (wide, len * 0.5 + 0.04), fill);
        kit.put_felt(blade, Outline::Leaf, (-out.0).atan2(out.1));
    };
    let far = (
        -0.4 * (up * 0.85 + 0.15).cos() - 0.08,
        -(up * 0.85 + 0.15).sin(),
    );
    wing(
        kit,
        (-0.01, -0.1),
        (far.0 * 0.75, far.1 * 0.75),
        0.13,
        color(FAR),
    );
    let tail = kit.felt((-0.52, 0.08), (0.11, 0.22), color(BLACK));
    kit.put_felt(tail, Outline::Leaf, -1.45);
    let body = kit.felt((0.0, 0.02), (0.21, 0.46), color(BLACK));
    kit.put_felt(body, Outline::Drop, (-0.99f32).atan2(-0.12));
    let head = kit.felt((0.42, -0.1), (0.15, 0.15), color(BLACK));
    kit.put_felt(head, Outline::Box, 0.0);
    let beak = kit.clay((0.6, -0.08), (0.05, 0.12), color(BEAK));
    kit.put_clay(beak, Outline::Drop, std::f32::consts::FRAC_PI_2);
    let eye = kit.clay((0.47, -0.13), (0.032, 0.032), color(EYE));
    kit.put_clay(eye, Outline::Box, 0.0);
    let near = (-0.35 * up.cos() - 0.12, -up.sin());
    wing(
        kit,
        (0.04, -0.08),
        (near.0 * 0.95, near.1 * 0.95),
        0.16,
        color(BLACK),
    );
}

/// A crow's felt, its far wing in shade, its beak and its eye (sRGB).
const BLACK: [f32; 3] = [0.07, 0.07, 0.09];
const FAR: [f32; 3] = [0.04, 0.04, 0.05];
const BEAK: [f32; 3] = [0.3, 0.27, 0.24];
const EYE: [f32; 3] = [0.85, 0.66, 0.3];

/// How a crow's glow is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]).
pub const DRAW_CROW_GLOW: &str = r"
// The low sun's glow round a crow: warm light fading out from round its
// body and wings, none over it; light.
fn draw_crowglow(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(abs(half.x), 1.0);
    let l = (p - c) / s;
    let d = length(l / vec2<f32>(0.7, 0.42 + 0.25 * abs(turn))) - 1.0;
    let outside = smoothstep(-0.15, 0.1, d);
    let glow = exp(max(-max(d, 0.0) * 5.0, -40.0)) * 0.15 * outside;
    return vec4<f32>(out_rgb(look.rgb) * (glow * look.a), 0.0);
}
";
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::particles::{sprite, QUADS};

    fn probe(seed: u32) -> Spray {
        let crows = crate::theme::Flight::Crows;
        super::super::flight::flight(crows, (1600.0, 675.0), 90.0, 10.0, seed)
    }

    /// Each crow crosses the screen, all of a flight the one way, from
    /// off one side to off the other, at its own height in the upper part
    /// of the screen, for as long as its figure says; turned the way it
    /// flies; its glow where its body is, a quad after it.
    #[test]
    fn the_crows_cross_the_screen_one_way() {
        for seed in [4245, 77, 1234] {
            let s = probe(seed);

            let lives = figures(&s);
            let mut ways = Vec::new();
            for k in 0..CROWS {
                let seen: Vec<(f32, Sprite)> = (0..650)
                    .map(|i| 10.0 + i as f32 * 0.01)
                    .filter_map(|t| sprite(&s, k, t).map(|c| (t, c)))
                    .collect();
                assert!(seen.len() > 300, "{seed} {k}: {}", seen.len());
                // On the screen as its figure says.
                let on = lives[k as usize].on;
                assert!((seen[0].0 - 10.0 - on.0).abs() < 0.011, "{on:?}");
                assert!(
                    (seen[seen.len() - 1].0 - 10.0 - on.1).abs() < 0.011,
                    "{on:?}"
                );
                assert_eq!((FIGURE_OF.0)(k), Some(k));
                assert_eq!((FIGURE_OF.0)(CROWS + k), Some(k));
                let (first, last) = (seen[0].1, seen[seen.len() - 1].1);
                let way = (last.at.0 - first.at.0).signum();
                assert!((last.at.0 - first.at.0).abs() > 1600.0, "across");
                assert!(first.at.0 < 0.0 || first.at.0 > 1600.0, "{first:?}");
                assert_eq!(first.half.0.signum(), way, "turned the way it flies");
                ways.push(way);
                for (_, c) in &seen {
                    assert!(c.at.1 > 0.0 && c.at.1 < 675.0, "{c:?}");
                    assert_eq!(c.look, Look::Crow);
                }
                let (t, mid) = seen[seen.len() / 2];
                let g = sprite(&s, CROWS + k, t).expect("its glow");
                assert_eq!((g.look, g.at, g.turn), (Look::CrowGlow, mid.at, mid.turn));
            }
            assert!(ways.iter().all(|w| *w == ways[0]), "{ways:?}");
            assert!((2 * CROWS..QUADS).all(|q| sprite(&s, q, 13.0).is_none()));
            assert_eq!((FIGURE_OF.0)(2 * CROWS), None);
        }
    }

    /// The wings flap a while (up and down, quickly), then hold still,
    /// gliding, held a little up, then flap again.
    #[test]
    fn the_wings_flap_then_glide() {
        let s = probe(4245);
        for k in 0..CROWS {
            let wings: Vec<f32> = (0..500)
                .filter_map(|i| sprite(&s, k, 10.0 + i as f32 * 0.01))
                .map(|c| c.turn)
                .collect();
            let (lo, hi) = wings
                .iter()
                .fold((9.0f32, -9.0f32), |(a, b), w| (a.min(*w), b.max(*w)));
            assert!(hi > 0.8 && lo < -0.8, "flapping: {lo} {hi}");
            let still = wings
                .windows(30)
                .any(|w| w.iter().all(|v| (v - GLIDE).abs() < 1e-3));
            assert!(still, "gliding, wings held");
        }
    }
}
