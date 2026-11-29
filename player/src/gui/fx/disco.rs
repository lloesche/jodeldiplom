//! Disco balls, the flight Classic lets down while the singing is at the
//! top ([`crate::theme::Flight::DiscoBalls`], [`super::flight`]): each
//! flight [`BALLS`] mirror balls let down on their wires from above the
//! screen, each to its own depth, swaying a little and spinning as they
//! hang, pulled up again at the end. Each ball is a figure of the flight
//! ([`LIGHT_FIGURE_OF`], [`BODY_FIGURE_OF`], [`figures`]), drawn behind the stage or in
//! front of it as [`super::flight::Flights`] decides; only the first may be
//! in front: it hangs high, over the lane's top words, the last let down
//! and the first pulled up (`hang`), the others anywhere from high to
//! low. The spots of light are no ball's: always behind.
//!
//! A flight is two bursts of one record each, worked out in the particles'
//! vertex shader, drawn in this order. Its bodies ([`crate::gui::particles::Kind::DiscoBodies`],
//! [`bodies`], the flight's body: [`super::flight::Row::body`]): each ball a sphere of square
//! mirrors, lit from above on the left, dark seams between them
//! ([`DRAW_BALL`]), on a thin wire up past the screen's top ([`DRAW_WIRE`]):
//! a mirror ball over any picture, a bright one too; and the spots of light
//! its mirrors cast across the screen, wandering as it turns. Its light
//! ([`crate::gui::particles::Kind::DiscoBalls`], [`disco`]): the facets catching the light as each
//! ball turns, twinkling ([`DRAW_GLINT`]), and the [`RAYS`] thin rays each
//! ball throws, each from a facet on its surface out the way that facet
//! faces, turning with it, flashing as the facets pass ([`DRAW_BEAM`]).
//!
//! [`disco`] and [`bodies`] are the shader's maths on the processor
//! ([`wgsl`]), held to it on the GPU (`crate::gui::shader_check`).

use super::flight::Figure;
use crate::gui::particles::{FigureOf, Look, Spray, Sprite, QUADS};
use crate::gui::shine::hue;
use crate::gui::sparks::{rand, TAU};
use jodel_looks::math::mix3;

/// How long a flight of disco balls lasts, in seconds.
pub const DISCO_LIFE: f32 = 6.0;
/// The balls in a flight (the first quads of each of its bursts: then the
/// light's rays, the bodies' wires and spots).
pub const BALLS: u32 = 3;
/// The rays each ball throws.
pub const RAYS: u32 = 9;
/// The latest a ball starts down after the flight comes, and how long it
/// takes to come down and to go up again, in seconds.
const LATEST: f32 = 0.8;
const LOWER: f32 = 0.9;
/// The mirror's silver (sRGB).
pub const SILVER: [f32; 3] = [0.88, 0.9, 1.0];
/// A wire's dark grey (sRGB).
const WIRE: [f32; 3] = [0.22, 0.22, 0.25];

/// The light's first ray; the bodies' first spot.
const FIRST_RAY: u32 = BALLS;
const FIRST_SPOT: u32 = 2 * BALLS;

const _: () = assert!(FIRST_RAY + BALLS * RAYS <= QUADS && FIRST_SPOT < QUADS);

/// `x` (0 to 1) eased out: fast first, slowing to a stop.
fn ease(x: f32) -> f32 {
    let e = 1.0 - x.clamp(0.0, 1.0);
    1.0 - e * e * e
}

/// When ball `k` of flight `s` starts down and when it is up again
/// (seconds from the flight's start), and how deep it hangs (a share of
/// the screen's height it falls through): the first, the one that may be
/// in front of the stage, the last let down and the first pulled up,
/// hanging high (over the lane's top words); the others each at its own
/// time, anywhere from high to low.
fn hang(s: &Spray, k: u32) -> (f32, f32, f32) {
    let a = |j: u32| rand(s.seed, k, j);
    if k == 0 {
        return (LATEST, DISCO_LIFE - LATEST, 0.32 + 0.06 * a(2));
    }
    let come = a(0) * LATEST * 0.75;
    (come, come + DISCO_LIFE - LATEST, 0.12 + 0.3 * a(2))
}

/// The balls of flight `s` as its figures: each on the screen from when
/// it starts down until it is up again, the first alone allowed in front.
pub fn figures(s: &Spray) -> Vec<Figure> {
    (0..BALLS)
        .map(|k| {
            let (come, go, _) = hang(s, k);
            Figure {
                on: (come, go),
                front: k == 0,
            }
        })
        .collect()
}

/// The figure a quad of the light is of: a glint, or a ray, is its ball's.
pub const LIGHT_FIGURE_OF: FigureOf = (
    |q| {
        if q < FIRST_RAY {
            Some(q)
        } else {
            (q < FIRST_RAY + BALLS * RAYS).then(|| (q - FIRST_RAY) / RAYS)
        }
    },
    "disco_light_figure(q)",
);

/// The figure a quad of the bodies is of: a ball's mirrors, or its wire,
/// are its; the spots are none's.
pub const BODY_FIGURE_OF: FigureOf = (
    |q| (q < FIRST_SPOT).then_some(q % BALLS),
    "disco_body_figure(q)",
);

/// Ball `k` of flight `s` `age` seconds on: where it is, how far down it is
/// let (0 above the screen, 1 at its depth) and its spin (radians); none
/// before it starts down or after it is up again.
fn ball(s: &Spray, k: u32, age: f32) -> Option<((f32, f32), f32, f32)> {
    let a = |j: u32| rand(s.seed, k, j);
    let (come, go, deep) = hang(s, k);
    let t = age - come;
    let hang = go - come;
    if !(0.0..hang).contains(&t) {
        return None;
    }
    let down = ease(t / LOWER).min(ease((hang - t) / LOWER));
    let x0 = s.at.0 + (a(1) * 2.0 - 1.0) * s.band();
    let depth = s.screen_height() * deep + s.size;
    let x = x0 + s.size * 0.15 * (age * 1.3 + a(3) * TAU).sin();
    let y = s.at.1 + depth * down;
    Some(((x, y), down, age * (2.2 + 0.8 * a(4))))
}

/// Ball `k` of flight `s`, `age` seconds on, drawn as `look`.
fn ball_sprite(s: &Spray, k: u32, age: f32, look: Look) -> Option<Sprite> {
    let (at, _, spin) = ball(s, k, age)?;
    Some(Sprite {
        at,
        half: (s.size * 0.5, s.size * 0.5),
        alpha: 1.0,
        rgb: s.rgb,
        look,
        turn: spin,
    })
}

/// Quad `q` of a flight of disco balls' light `s`, `age` seconds on: the
/// first [`BALLS`] each a ball's glints, then the rays each ball throws,
/// none but while their ball is down. A ray starts on its ball's surface
/// (the facet facing its way) and goes out from it, as long and as bright
/// as its own, thin, fading along it; the fan of them turns with the ball,
/// each flashing as the facets pass.
pub fn disco(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    if q < FIRST_RAY {
        return ball_sprite(s, q, age, Look::DiscoGlint);
    }
    if q >= FIRST_RAY + BALLS * RAYS {
        return None;
    }
    let k = (q - FIRST_RAY) / RAYS;
    let j = (q - FIRST_RAY) % RAYS;
    let (at, down, spin) = ball(s, k, age)?;
    let angle = (j as f32 + 0.7 * r(0)) * TAU / RAYS as f32 + spin * 0.5;
    let (dx, dy) = (angle.cos(), angle.sin());
    let rim = s.size * 0.48;
    let half = s.size * (0.65 + 1.1 * r(1));
    let flash = 0.5 + 0.5 * (spin * 3.0 + r(2) * TAU).sin();
    Some(Sprite {
        at: (at.0 + dx * (rim + half), at.1 + dy * (rim + half)),
        half: (half, s.size * (0.045 + 0.05 * r(3))),
        alpha: down * (0.22 + 0.33 * r(4)) * (0.35 + 0.65 * flash * flash),
        rgb: mix3([1.0; 3], hue(r(5)), 0.55),
        look: Look::Beam,
        turn: angle,
    })
}

/// Quad `q` of a flight of disco balls' bodies `s`, `age` seconds on: the
/// first [`BALLS`] each a ball's mirrors, the next each its wire, from the
/// ball's top straight up past the screen's; then the spots of light the
/// balls' mirrors cast across the screen (each a while, wandering as its
/// ball turns, twinkling).
pub fn bodies(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    if q < BALLS {
        return ball_sprite(s, q, age, Look::DiscoBall);
    }
    if q >= FIRST_SPOT {
        return spot(s, q, age);
    }
    let (at, _, _) = ball(s, q - BALLS, age)?;
    let top = at.1 - s.size * 0.45;
    let half = (top + 2.0) * 0.5;
    if half <= 0.0 {
        return None;
    }
    Some(Sprite {
        at: (at.0, top - half),
        half: (half, 1.0),
        alpha: 1.0,
        rgb: WIRE,
        look: Look::Wire,
        turn: -TAU / 4.0,
    })
}

/// Spot `q` of flight `s`, `age` seconds on, cast by ball `q % BALLS`: a
/// while somewhere across the screen while its ball hangs, wandering the
/// way it turns.
fn spot(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    let k = q % BALLS;
    let start = hang(s, k).0 + LOWER;
    let born = start + r(0) * (DISCO_LIFE - LATEST - 2.0 * LOWER - 1.0);
    let life = 0.5 + 0.6 * r(1);
    let d = age - born;
    if d <= 0.0 || d >= life {
        return None;
    }
    let u = d / life;
    let drift = (2.2 + 0.8 * rand(s.seed, k, 4)) * s.size * 0.25;
    let ray = s.size * (0.1 + 0.1 * r(4));
    Some(Sprite {
        at: (
            s.at.0 + (r(2) * 2.0 - 1.0) * s.band() * 1.05 + drift * d,
            r(3) * s.screen_height() * 1.2,
        ),
        half: (ray, ray),
        alpha: (u * TAU / 2.0).sin() * (0.6 + 0.4 * (d * 18.0 + r(5) * TAU).sin()),
        rgb: mix3([1.0; 3], hue(r(6)), 0.35),
        look: Look::Sparkle,
        turn: r(7) * TAU + d,
    })
}

/// [`disco`] and [`bodies`] in WGSL: for the particles' shader (which gives
/// them `r`, `hue`, `Sp` and the looks' numbers).
pub fn wgsl() -> String {
    format!(
        "
const DISCO_LIFE: f32 = {DISCO_LIFE:?};
const DISCO_BALLS: u32 = {BALLS}u;
const DISCO_RAYS: u32 = {RAYS}u;
const DISCO_LATEST: f32 = {LATEST:?};
const DISCO_LOWER: f32 = {LOWER:?};
const DISCO_FIRST_RAY: u32 = {FIRST_RAY}u;
const DISCO_FIRST_SPOT: u32 = {FIRST_SPOT}u;
const DISCO_WIRE: vec3<f32> = vec3<f32>({:?}, {:?}, {:?});
{MOTION}",
        WIRE[0], WIRE[1], WIRE[2]
    )
}

const MOTION: &str = r"
fn disco_ease(x: f32) -> f32 {
    let e = 1.0 - clamp(x, 0.0, 1.0);
    return 1.0 - e * e * e;
}

// When ball `k` starts down and is up again, how deep it hangs (`hang`).
fn disco_hang(seed: u32, k: u32) -> vec3<f32> {
    if k == 0u {
        return vec3<f32>(DISCO_LATEST, DISCO_LIFE - DISCO_LATEST, 0.32 + 0.06 * r(seed, k, 2u));
    }
    let come = r(seed, k, 0u) * DISCO_LATEST * 0.75;
    return vec3<f32>(come, come + DISCO_LIFE - DISCO_LATEST, 0.12 + 0.3 * r(seed, k, 2u));
}

// The ball a quad of the light is of (REST: none's).
fn disco_light_figure(q: u32) -> u32 {
    if q < DISCO_FIRST_RAY {
        return q;
    }
    if q < DISCO_FIRST_RAY + DISCO_BALLS * DISCO_RAYS {
        return (q - DISCO_FIRST_RAY) / DISCO_RAYS;
    }
    return REST;
}

// The ball a quad of the bodies is of (REST: none's, the spots).
fn disco_body_figure(q: u32) -> u32 {
    if q < DISCO_FIRST_SPOT {
        return q % DISCO_BALLS;
    }
    return REST;
}

// Ball `k`: where it is, how far down it is let, its spin; `z` 0 where it
// does not show.
fn disco_ball(at: vec4<f32>, size: f32, seed: u32, k: u32, age: f32) -> vec4<f32> {
    let h = disco_hang(seed, k);
    let t = age - h.x;
    let hang = h.y - h.x;
    if t < 0.0 || t >= hang {
        return vec4<f32>(0.0);
    }
    let down = min(disco_ease(t / DISCO_LOWER), disco_ease((hang - t) / DISCO_LOWER));
    let x0 = at.x + (r(seed, k, 1u) * 2.0 - 1.0) * at.z;
    let depth = at.w * h.z + size;
    let x = x0 + size * 0.15 * sin(age * 1.3 + r(seed, k, 3u) * TAU);
    let y = at.y + depth * down;
    return vec4<f32>(x, y, max(down, 1e-6), age * (2.2 + 0.8 * r(seed, k, 4u)));
}

// Ball `k` drawn as `look`.
fn disco_ball_sprite(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, k: u32, age: f32, look: u32) -> Sp {
    var o: Sp;
    let b = disco_ball(at, size, seed, k, age);
    if b.z <= 0.0 {
        return o;
    }
    o.at = b.xy;
    o.half = vec2<f32>(size * 0.5);
    o.alpha = 1.0;
    o.rgb = rgb;
    o.look = look;
    o.turn = b.w;
    o.shows = 1u;
    return o;
}

fn disco(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    if q < DISCO_FIRST_RAY {
        return disco_ball_sprite(at, rgb, size, seed, q, age, LOOK_DISCOGLINT);
    }
    if q >= DISCO_FIRST_RAY + DISCO_BALLS * DISCO_RAYS {
        return o;
    }
    let k = (q - DISCO_FIRST_RAY) / DISCO_RAYS;
    let j = (q - DISCO_FIRST_RAY) % DISCO_RAYS;
    let b = disco_ball(at, size, seed, k, age);
    if b.z <= 0.0 {
        return o;
    }
    let angle = (f32(j) + 0.7 * r(seed, q, 0u)) * TAU / f32(DISCO_RAYS) + b.w * 0.5;
    let d = vec2<f32>(cos(angle), sin(angle));
    let rim = size * 0.48;
    let half = size * (0.65 + 1.1 * r(seed, q, 1u));
    let flash = 0.5 + 0.5 * sin(b.w * 3.0 + r(seed, q, 2u) * TAU);
    o.at = b.xy + d * (rim + half);
    o.half = vec2<f32>(half, size * (0.045 + 0.05 * r(seed, q, 3u)));
    o.alpha = b.z * (0.22 + 0.33 * r(seed, q, 4u)) * (0.35 + 0.65 * flash * flash);
    o.rgb = mix(vec3<f32>(1.0), hue(r(seed, q, 5u)), 0.55);
    o.look = LOOK_BEAM;
    o.turn = angle;
    o.shows = 1u;
    return o;
}

fn disco_spot(at: vec4<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    let k = q % DISCO_BALLS;
    let start = disco_hang(seed, k).x + DISCO_LOWER;
    let born = start + r(seed, q, 0u) * (DISCO_LIFE - DISCO_LATEST - 2.0 * DISCO_LOWER - 1.0);
    let life = 0.5 + 0.6 * r(seed, q, 1u);
    let d = age - born;
    if d <= 0.0 || d >= life {
        return o;
    }
    let u = d / life;
    let drift = (2.2 + 0.8 * r(seed, k, 4u)) * size * 0.25;
    let ray = size * (0.1 + 0.1 * r(seed, q, 4u));
    o.at = vec2<f32>(
        at.x + (r(seed, q, 2u) * 2.0 - 1.0) * at.z * 1.05 + drift * d,
        r(seed, q, 3u) * at.w * 1.2,
    );
    o.half = vec2<f32>(ray);
    o.alpha = sin(u * TAU / 2.0) * (0.6 + 0.4 * sin(d * 18.0 + r(seed, q, 5u) * TAU));
    o.rgb = mix(vec3<f32>(1.0), hue(r(seed, q, 6u)), 0.35);
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 7u) * TAU + d;
    o.shows = 1u;
    return o;
}

fn disco_bodies(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    if q < DISCO_BALLS {
        return disco_ball_sprite(at, rgb, size, seed, q, age, LOOK_DISCOBALL);
    }
    if q >= DISCO_FIRST_SPOT {
        return disco_spot(at, size, seed, q, age);
    }
    let b = disco_ball(at, size, seed, q - DISCO_BALLS, age);
    if b.z <= 0.0 {
        return o;
    }
    let top = b.y - size * 0.45;
    let half = (top + 2.0) * 0.5;
    if half <= 0.0 {
        return o;
    }
    o.at = vec2<f32>(b.x, top - half);
    o.half = vec2<f32>(half, 1.0);
    o.alpha = 1.0;
    o.rgb = DISCO_WIRE;
    o.look = LOOK_WIRE;
    o.turn = -TAU / 4.0;
    o.shows = 1u;
    return o;
}
";

/// How a disco ball's mirrors are drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]), with what its glints share
/// ([`DRAW_GLINT`]): `disco_facet`.
pub const DRAW_BALL: &str = r"
// Where pixel `l` (from the middle, in radii) of a ball spun by `turn` is
// on its mirrors: the sphere's nearness to the eye (0 at its rim), the
// facet's number (0 to 1, the same over a facet), how far into its facet
// it is from the seams (0 on a seam, 1 at its middle) and how lit it is
// from above on the left.
fn disco_facet(l: vec2<f32>, turn: f32) -> vec4<f32> {
    let z = sqrt(max(1.0 - dot(l, l), 0.0));
    let lon = atan2(l.x, max(z, 1e-4)) + turn;
    let lat = asin(clamp(l.y, -1.0, 1.0));
    let cu = lon * 24.0 / TAU;
    let cv = lat * 14.0 / (TAU / 2.0);
    let fu = fract(cu);
    let fv = fract(cv);
    let inner = min(min(fu, 1.0 - fu) * 2.0 * (0.35 + 0.65 * z), min(fv, 1.0 - fv) * 2.0);
    let tile = noise(u32(i32(floor(cu)) + 4096) * 131u + u32(i32(floor(cv)) + 16));
    let n = vec3<f32>(l.x, l.y, z);
    let lit = max(dot(n, normalize(vec3<f32>(-0.45, -0.6, 0.65))), 0.0);
    return vec4<f32>(z, tile, inner, lit);
}

// A mirror ball (`turn` its spin): its square mirrors in rows over the
// sphere, each a silver as it catches the room, lit from above on the
// left and darker towards the rim, dark seams between them; over what is
// under it.
fn draw_discoball(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let l = (p - c) / s;
    let edge = length(l);
    let cover = clamp((1.0 - edge) * s + 0.5, 0.0, 1.0) * look.a;
    if cover <= 0.0 {
        return vec4<f32>(0.0);
    }
    let f = disco_facet(l, turn);
    let seam = smoothstep(0.08, 0.22, f.z);
    let mirror = look.rgb * (0.18 + 0.5 * f.w + 0.3 * f.y) * (0.45 + 0.55 * f.x);
    let tint = mix(mirror, mirror * hue(f.y), 0.12);
    let col = mix(vec3<f32>(0.05, 0.05, 0.07), tint, seam);
    return vec4<f32>(out_rgb(col) * cover, cover);
}
";

/// How a disco ball's glints are drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]; its facets [`DRAW_BALL`]'s).
pub const DRAW_GLINT: &str = r"
// A disco ball's glints (`turn` its spin): a few of its mirrors at a time
// catching the light as they turn past, bright, a star of light on the
// brightest; light.
fn draw_discoglint(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let l = (p - c) / s;
    if dot(l, l) >= 1.0 {
        return vec4<f32>(0.0);
    }
    let f = disco_facet(l, turn);
    let g = fract(f.y * 7.0 + turn * 0.35);
    let g2 = g * g;
    let g8 = g2 * g2 * g2 * g2;
    let seam = smoothstep(0.15, 0.35, f.z);
    let glint = g8 * seam * (0.3 + 0.7 * f.w) * f.x * 2.2;
    return vec4<f32>(out_rgb(look.rgb) * (glint * look.a), 0.0);
}
";

/// How a ray of light is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]): along `turn` from its start (the
/// middle less `half.x` that way) to its end, as wide as `half.y` there;
/// light.
pub const DRAW_BEAM: &str = r"
// A ray of light: from its start (its quad's middle less `half.x` along
// `turn`) out to its end, a slim cone widening to `half.y`, coming up
// over its first tenth and fading out along it, soft at its sides; light.
fn draw_beam(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let d = vec2<f32>(cos(turn), sin(turn));
    let q = p - c;
    let along = (dot(q, d) + half.x) / max(2.0 * half.x, 1.0);
    if along <= 0.0 || along >= 1.0 {
        return vec4<f32>(0.0);
    }
    let across = abs(q.x * d.y - q.y * d.x);
    let wide = max(half.y * (0.3 + 0.7 * along), 0.8);
    let side = 1.0 - smoothstep(0.3, 1.0, across / wide);
    let fade = (1.0 - along) * (1.0 - along) * clamp(along * 10.0, 0.0, 1.0);
    return vec4<f32>(out_rgb(look.rgb) * (side * fade * look.a), 0.0);
}
";

/// How a wire is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]): a straight line along `turn`,
/// `half.x` each way from its middle, `half.y` thick each way; over what is
/// under it.
pub const DRAW_WIRE: &str = r"
// A wire: a straight line along `turn`, its ends and sides antialiased;
// over what is under it.
fn draw_wire(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let d = vec2<f32>(cos(turn), sin(turn));
    let q = p - c;
    let along = abs(dot(q, d)) - half.x;
    let across = abs(q.x * d.y - q.y * d.x) - half.y;
    let cover = clamp(0.5 - max(along, across), 0.0, 1.0) * look.a;
    return vec4<f32>(out_rgb(look.rgb) * cover, cover);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::particles::{sprite, Kind};

    /// The bodies' burst of flight `s`, as its row draws it.
    fn body_of(s: &Spray) -> Spray {
        let row = crate::gui::fx::flight::Row::of(crate::theme::Flight::DiscoBalls);
        assert_eq!(row.body, Some(Kind::DiscoBodies));
        Spray {
            kind: Kind::DiscoBodies,
            ..*s
        }
    }

    fn probe() -> Spray {
        let disco = crate::theme::Flight::DiscoBalls;
        super::super::flight::flight(disco, (1600.0, 675.0), 90.0, 10.0, 4244)
    }

    /// Each ball comes down from above the screen, hangs spinning, and is
    /// pulled up again: above at its start and end, down for most of the
    /// flight, turned on as it hangs; its body where its glints are, its
    /// wire up from its top to past the screen's.
    #[test]
    fn the_balls_come_down_spin_and_go_up_again() {
        let s = probe();
        let body = body_of(&s);
        for k in 0..BALLS {
            let at = |t: f32| sprite(&s, k, 10.0 + t);
            let mid = at(DISCO_LIFE * 0.5).expect("down at the middle");
            assert_eq!(mid.look, Look::DiscoGlint);
            assert!(mid.at.1 - mid.half.1 > 0.0, "wholly on the screen: {mid:?}");
            let later = at(DISCO_LIFE * 0.5 + 0.5).unwrap();
            assert!(later.turn > mid.turn, "spinning");
            if let Some(first) = at(0.85) {
                assert!(first.at.1 < mid.at.1, "on its way down");
            }
            assert!(at(DISCO_LIFE - 0.05).is_none_or(|b| b.at.1 < mid.at.1));
            let t = 10.0 + DISCO_LIFE * 0.5;
            let ball = sprite(&body, k, t).expect("its body");
            assert_eq!(
                (ball.look, ball.at, ball.turn),
                (Look::DiscoBall, mid.at, mid.turn)
            );
            let wire = sprite(&body, BALLS + k, t).expect("its wire");
            assert_eq!(wire.look, Look::Wire);
            assert!((wire.at.0 - mid.at.0).abs() < 1e-3);
            assert!(wire.at.1 - wire.half.0 <= -1.0, "{wire:?}");
            assert!(wire.at.1 + wire.half.0 >= mid.at.1 - mid.half.1, "{wire:?}");
        }
    }

    /// The ball that may be in front hangs high (over the lane's top
    /// words, not across its middle), the last let down and the first
    /// pulled up: on the screen only while the others are; the others
    /// hang anywhere from high to low.
    #[test]
    fn the_ball_that_may_be_in_front_hangs_high_inside_the_others_time() {
        for seed in [7, 4244, 0xBEEF, 991_771] {
            let s = Spray { seed, ..probe() };
            let (come, go, deep) = hang(&s, 0);
            assert!((0.3..0.4).contains(&deep), "{deep}");
            for k in 1..BALLS {
                let (c, g, _) = hang(&s, k);
                assert!(c <= come && g >= go, "{seed} {k}");
            }
            let fronts: Vec<bool> = figures(&s).iter().map(|f| f.front).collect();
            assert_eq!(fronts, [true, false, false]);
        }
    }
    /// The rays start on their ball's surface, not in its middle, and go
    /// out from it: many a ball, thin, of lengths and brightness of their
    /// own, all round it, turning with it; spots are cast across the screen
    /// while the balls hang.
    #[test]
    fn the_rays_leave_the_surface_and_turn_and_the_spots_spread() {
        let s = probe();
        let t = 10.0 + DISCO_LIFE * 0.5;
        for k in 0..BALLS {
            let b = sprite(&s, k, t).unwrap();
            let rays: Vec<Sprite> = (0..RAYS)
                .map(|j| sprite(&s, FIRST_RAY + k * RAYS + j, t).expect("a ray"))
                .collect();
            for ray in &rays {
                assert_eq!(ray.look, Look::Beam);
                let (dx, dy) = (ray.turn.cos(), ray.turn.sin());
                let start = (ray.at.0 - dx * ray.half.0, ray.at.1 - dy * ray.half.0);
                let from = (start.0 - b.at.0).hypot(start.1 - b.at.1);
                assert!(
                    (from - b.half.0).abs() < 0.05 * b.half.0,
                    "on the rim: {from}"
                );
                // Outward: its middle further out the way it points.
                let out = (ray.at.0 - b.at.0) * dx + (ray.at.1 - b.at.1) * dy;
                assert!(out > from, "{ray:?}");
                assert!(ray.half.1 < 0.1 * s.size, "thin: {ray:?}");
                assert!(ray.alpha > 0.0 && ray.alpha <= 0.55, "{ray:?}");
            }
            let spread = |f: &dyn Fn(&Sprite) -> f32| {
                let v: Vec<f32> = rays.iter().map(f).collect();
                v.iter().copied().fold(f32::MIN, f32::max)
                    - v.iter().copied().fold(f32::MAX, f32::min)
            };
            assert!(
                spread(&|r| r.half.0) > 0.25 * s.size,
                "lengths of their own"
            );
            assert!(spread(&|r| r.alpha) > 0.05, "brightness of their own");
            // All round: no half of the turn without a ray.
            let mut turns: Vec<f32> = rays.iter().map(|r| r.turn.rem_euclid(TAU)).collect();
            turns.sort_by(f32::total_cmp);
            let gaps = turns.windows(2).map(|w| w[1] - w[0]);
            let widest = gaps.fold(turns[0] + TAU - turns[RAYS as usize - 1], f32::max);
            assert!(widest < TAU / 4.0, "{turns:?}");
            for q in FIRST_RAY + k * RAYS..FIRST_RAY + (k + 1) * RAYS {
                let on = sprite(&s, q, t + 0.4).unwrap();
                let was = sprite(&s, q, t).unwrap();
                assert!((on.turn - was.turn).abs() > 0.1, "turning");
            }
        }
        let body = body_of(&s);
        let xs: Vec<f32> = (0..40)
            .flat_map(|k| {
                let t = 10.0 + 1.0 + k as f32 * 0.08;
                (FIRST_SPOT..QUADS)
                    .filter_map(move |q| sprite(&body, q, t))
                    .map(|p| p.at.0)
            })
            .collect();
        assert!(xs.len() > 30, "{}", xs.len());
        let (lo, hi) = xs
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
        assert!(hi - lo > 700.0, "{lo} {hi}");
    }
}
