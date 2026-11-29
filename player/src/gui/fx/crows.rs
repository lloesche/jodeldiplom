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
//! in their order: first each crow, a black silhouette (its head and beak,
//! its fan of a tail, its two wings fingered at their tips, a glint of an
//! eye), a warm rim along its edges where the low sun catches it
//! ([`DRAW_CROW`]): it reads over any picture; then the sun's glow round
//! each, outside it alone, light ([`DRAW_CROW_GLOW`]). A crow's `half.x` is
//! negative where it flies to the left (it is drawn turned round), and its
//! `turn` is where its wings are (1 up, -1 down).
//!
//! [`crows`] is the shader's maths on the processor ([`wgsl`]), held to it
//! on the GPU (`crate::gui::shader_check`).

use super::flight::Figure;
use crate::gui::particles::{FigureOf, Look, Spray, Sprite};
use crate::gui::sparks::{rand, TAU};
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

/// How a crow is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]), with what its glow shares
/// ([`DRAW_CROW_GLOW`]): `crow_at`.
pub const DRAW_CROW: &str = r"
// How far a tapered blade from `a` to `b` is from `p`, `wa` thick at `a`
// and `wb` at `b`, bowed `bow` to its left along the way, its last third
// fingered (`fingers`: how deep); and how far along it `p` is.
fn crow_blade(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, wa: f32, wb: f32, bow: f32, fingers: f32) -> vec2<f32> {
    let ba = b - a;
    let len = max(length(ba), 1e-4);
    let d = ba / len;
    let n = vec2<f32>(-d.y, d.x);
    let pa = p - a;
    let t = clamp(dot(pa, d) / len, 0.0, 1.0);
    let across = dot(pa, n) - bow * sin(t * 3.1415927);
    let along = dot(pa, d) - t * len;
    let notch = fingers * smoothstep(0.7, 0.85, t) * (0.5 + 0.5 * cos(t * 32.0));
    let w = mix(wa, wb, t) * (1.0 - notch);
    return vec2<f32>(length(vec2<f32>(along, across)) - w, t);
}

// A crow at `l` (in its half-size, facing `+x`), its wings at `wings` (1
// up, -1 down): how far outside its silhouette (negative inside, about in
// half-sizes).
fn crow_at(l: vec2<f32>, wings: f32) -> f32 {
    // The body: a stout ellipse leaning a little down to the tail.
    let b = vec2<f32>(l.x * 0.99 + l.y * 0.12, -l.x * 0.12 + l.y * 0.99);
    let body = (length(b / vec2<f32>(0.42, 0.2)) - 1.0) * 0.2;
    let head = length(l - vec2<f32>(0.43, -0.1)) - 0.15;
    let beak = crow_blade(l, vec2<f32>(0.52, -0.1), vec2<f32>(0.8, -0.04), 0.06, 0.01, 0.0, 0.0).x;
    // The tail: a fan widening out behind.
    let tt = clamp((-l.x - 0.3) / 0.38, 0.0, 1.0);
    let tail = max(max(-l.x - 0.7, 0.28 + l.x), abs(l.y - 0.06 - 0.03 * tt) - (0.05 + 0.12 * tt));
    // The wings, broad off the shoulder, fingered at their tips: the near
    // one, and the far one a little behind, shorter.
    let s = vec2<f32>(0.04, -0.08);
    let up = wings * 1.45;
    let near = vec2<f32>(-0.35 * cos(up) - 0.12, -sin(up)) * 0.95;
    let far = vec2<f32>(-0.4 * cos(up * 0.85 + 0.15) - 0.08, -sin(up * 0.85 + 0.15)) * 0.75;
    let wing = crow_blade(l, s, s + near, 0.21, 0.07, 0.07 * sign(wings + 0.01), 0.3).x;
    let o = s + vec2<f32>(-0.05, -0.02);
    let back = crow_blade(l, o, o + far, 0.17, 0.06, 0.06, 0.3).x;
    return min(min(min(body, head), min(beak, tail)), min(wing, back));
}

// A crow (`half.x` negative: flying left, drawn turned round; `turn` its
// wings): its black silhouette, a blue-black sheen up its back, an eye's
// glint, and a rim of the low sun's light (`look.rgb`) along its edges;
// over.
fn draw_crow(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(abs(half.x), 1.0);
    var l = (p - c) / s;
    if half.x < 0.0 {
        l = vec2<f32>(-l.x, l.y);
    }
    let d = crow_at(l, turn);
    let cover = clamp(0.5 - d * s, 0.0, 1.0) * look.a;
    if cover <= 0.0 {
        return vec4<f32>(0.0);
    }
    let sheen = (1.0 - smoothstep(-0.25, 0.1, l.y)) * 0.08;
    var col = vec3<f32>(0.02, 0.02, 0.03) + vec3<f32>(0.5, 0.55, 0.8) * sheen;
    let rim = (1.0 - smoothstep(0.0, 0.06, -d)) * (1.0 - smoothstep(-0.3, 0.2, l.y));
    col = mix(col, look.rgb * 0.75, rim * 0.6);
    let eye = 1.0 - smoothstep(0.018, 0.035, length(l - vec2<f32>(0.5, -0.13)));
    col = mix(col, vec3<f32>(0.75, 0.6, 0.35), eye * 0.8);
    return vec4<f32>(out_rgb(col) * cover, cover);
}
";

/// How a crow's glow is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]; its silhouette [`DRAW_CROW`]'s).
pub const DRAW_CROW_GLOW: &str = r"
// The low sun's glow round a crow (as `draw_crow` turned and its wings
// placed): warm light fading out from its edge, none over it; light.
fn draw_crowglow(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(abs(half.x), 1.0);
    var l = (p - c) / s;
    if half.x < 0.0 {
        l = vec2<f32>(-l.x, l.y);
    }
    let d = crow_at(l, turn);
    let outside = clamp(d * s + 0.5, 0.0, 1.0);
    let glow = exp(max(-max(d, 0.0) * 14.0, -40.0)) * 0.15 * outside;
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
