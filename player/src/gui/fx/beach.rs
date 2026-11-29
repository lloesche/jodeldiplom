//! Beach balls, the flight Summer sends in while the singing is at the top
//! ([`crate::theme::Flight::BeachBalls`], [`super::flight`]): each flight
//! [`BALLS`] striped beach balls dropped in from above the screen, each a
//! moment after the last, bouncing along to its own floor (each bounce
//! [`KEEP`] as fast as the one before, [`BOUNCES`] of them, then rolling),
//! squashing as it lands and springing back, spinning as it rolls along
//! (its stripes turning with it), fading out at the end.
//!
//! Each ball, with what it throws, is a figure of the flight ([`figures`],
//! [`LIGHT_FIGURE_OF`], [`BODY_FIGURE_OF`]), drawn behind the stage or in
//! front of it as [`super::flight::Flights`] decides: only the first may be
//! in front, and it bounces high, its floor over the lane's top words (not
//! across its middle); the others bounce from the middle of the screen down.
//!
//! A flight is two bursts of one record each, worked out in the particles'
//! vertex shader, its bodies drawn first. Its bodies
//! ([`crate::gui::particles::Kind::BeachBodies`], [`bodies`], the flight's
//! body: [`super::flight::Row::body`]), over what is under them: each ball
//! six gores round its pole (its own colour, sun-yellow and turquoise,
//! white between), white caps at its poles, the pole tipped towards the
//! eye so the stripes are seen to turn as it rolls, lit from the top left
//! with a highlight, a dark rim so it reads on any picture ([`DRAW_BALL`]).
//! Its light ([`crate::gui::particles::Kind::BeachBalls`], [`beach`], into
//! the light that blooms: [`crate::gui::bloom`]): the sun's warm light off
//! each ball, starting at its surface and going out, strongest on its
//! sunny side, nothing over the ball itself ([`DRAW_GLOW`]), and a spray
//! of sparkles kicked up where it lands, as hard as it landed.
//!
//! [`beach`] and [`bodies`] are the shader's maths on the processor
//! ([`wgsl`]), held to it on the GPU (`crate::gui::shader_check`).

use super::flight::Figure;
use crate::gui::particles::{FigureOf, Look, Spray, Sprite};
use crate::gui::sparks::{rand, TAU, WHITE};
use jodel_looks::math::mix3;

/// How long a flight of beach balls lasts, in seconds.
pub const BEACH_LIFE: f32 = 6.5;
/// The balls in a flight (the first quads of each of its bursts: then the
/// light's sparkles).
pub const BALLS: u32 = 3;
/// The sparkles a ball kicks up as it lands.
pub const SPARKS: u32 = 5;
/// The latest a ball comes after the flight does, and how long its first
/// fall takes, in seconds.
const LATEST: f32 = 1.1;
const FALL: f32 = 0.8;
/// How fast a ball leaves the floor, a share of how fast it hit it.
pub const KEEP: f32 = 0.7;
/// How many times a ball bounces before it rolls.
pub const BOUNCES: u32 = 6;
/// How much a ball squashes landing as fast as it first falls (its height
/// lost), and for how long either side of the moment it lands (seconds).
const SQUASH: f32 = 0.24;
const CONTACT: f32 = 0.07;
/// Where the balls' floors are (their bottoms there), shares of the
/// screen's height: the first's from `HIGH` to `HIGH + HIGH_SPREAD`, over the
/// lane's top words; the others' from `LOW` on.
const HIGH: f32 = 0.36;
const HIGH_SPREAD: f32 = 0.04;
const LOW: f32 = 0.55;
const LOW_SPREAD: f32 = 0.4;
/// How long the balls take to fade out at the flight's end, and how long a
/// landing's sparkles last, in seconds.
const FADE: f32 = 0.5;
const SPARK_LIFE: f32 = 0.4;
/// How much of the sun's light comes off a ball.
const SHINE: f32 = 0.5;
/// The sun's warm light (sRGB): the flight's glow.
pub const SUN: [f32; 3] = [1.0, 0.85, 0.55];
/// The balls' own colours (sRGB), one a ball: coral red, hot pink, orange.
const KEYS: [[f32; 3]; 3] = [[1.0, 0.3, 0.25], [1.0, 0.32, 0.68], [1.0, 0.55, 0.1]];
/// Every ball's other two colours: sun-yellow and turquoise.
const YELLOW: [f32; 3] = [1.0, 0.86, 0.2];
const TEAL: [f32; 3] = [0.1, 0.78, 0.8];

/// The light's first sparkle.
const FIRST_SPARK: u32 = BALLS;
const _: () = assert!(FIRST_SPARK + BALLS * SPARKS <= crate::gui::particles::QUADS);

/// A ball at a moment: its middle and half its size (squashed), its turn,
/// how much it shows, its radius; how long since it last landed (very long:
/// not yet) and how hard (a share of its first fall's speed), where across
/// it landed, and its floor.
#[derive(Clone, Copy, Debug)]
struct Ball {
    at: (f32, f32),
    half: (f32, f32),
    turn: f32,
    alpha: f32,
    r: f32,
    since: f32,
    hit: f32,
    hit_x: f32,
    floor: f32,
}

/// When ball `k` of flight `s` is dropped in, seconds from the flight's
/// start: the first, which may be in front, last, at [`LATEST`] (so it
/// comes in while the others are on the screen, a third of them), the
/// others before it.
fn come(s: &Spray, k: u32) -> f32 {
    if k == 0 {
        LATEST
    } else {
        rand(s.seed, k, 0) * LATEST * 0.75
    }
}

/// Where ball `k`'s floor is, a share of the screen's height, by its random
/// number `u`: the first's high (over the lane's top words: it alone may
/// be in front of the stage), the others' anywhere from the middle down.
fn floor_share(k: u32, u: f32) -> f32 {
    if k == 0 {
        HIGH + HIGH_SPREAD * u
    } else {
        LOW + LOW_SPREAD * u
    }
}

/// How much a ball is squashed `t` seconds from landing (either side).
fn contact(t: f32) -> f32 {
    let k = (1.0 - t / CONTACT).max(0.0);
    k * k
}

/// Ball `k` of flight `s` `age` seconds on: dropped in from above the
/// screen at its own moment ([`come`]), across from where it comes in at
/// its own pace either way, falling to its floor in [`FALL`], bouncing
/// off it [`BOUNCES`] times then rolling; none before it comes or after the
/// flight.
fn ball(s: &Spray, k: u32, age: f32) -> Option<Ball> {
    let a = |j: u32| rand(s.seed, k, j);
    let t = age - come(s, k);
    if t < 0.0 || age >= BEACH_LIFE {
        return None;
    }
    let r = s.size * (0.42 + 0.1 * a(1));
    let floor = s.screen_height() * floor_share(k, a(2));
    let y0 = s.at.1 - r;
    let g = 2.0 * (floor - r - y0) / (FALL * FALL);
    let v = g * FALL;
    // Where it is up and down, how long since it landed and how hard, how
    // long until it lands next and how hard.
    let (mut y, mut since, mut hit, mut until, mut next) =
        (y0 + 0.5 * g * t * t, 1e3, 0.0, FALL - t, 1.0);
    if t >= FALL {
        let (mut start, mut out) = (FALL, v * KEEP);
        (y, since, hit, until, next) = (floor - r, t - FALL, 1.0, 1e3, 0.0);
        for _ in 0..BOUNCES {
            let d = 2.0 * out / g;
            if t < start + d {
                let u = t - start;
                y = floor - r - out * u + 0.5 * g * u * u;
                (since, hit, until, next) = (u, out / (KEEP * v), d - u, out / v);
                break;
            }
            start += d;
            (since, hit) = (t - start, out / v);
            out *= KEEP;
        }
    }
    let squash = SQUASH * (hit * contact(since)).max(next * contact(until));
    let dir = if a(3) < 0.5 { -1.0 } else { 1.0 };
    let x0 = s.at.0 + (a(4) * 2.0 - 1.0) * s.band() * 0.8;
    let vx = dir * s.size * (0.9 + 0.8 * a(5));
    let x = x0 + vx * t;
    Some(Ball {
        at: (x, y + r * squash),
        half: (r * (1.0 + 0.7 * squash), r * (1.0 - squash)),
        turn: a(6) * TAU + vx * t / r,
        alpha: ((BEACH_LIFE - age) / FADE).min(1.0),
        r,
        since,
        hit,
        hit_x: x - vx * since.min(t),
        floor,
    })
}

/// Quad `q` of a flight of beach balls' light `s`, `age` seconds on: the
/// first [`BALLS`] each the sun's light off a ball, then [`SPARKS`] a ball
/// kicked up where it last landed (none once they are over, or where it
/// landed softly).
pub fn beach(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    if q < FIRST_SPARK {
        let b = ball(s, q, age)?;
        return Some(Sprite {
            at: b.at,
            half: b.half,
            alpha: b.alpha * SHINE,
            rgb: s.rgb,
            look: Look::BeachGlow,
            turn: 0.0,
        });
    }
    if q >= FIRST_SPARK + BALLS * SPARKS {
        return None;
    }
    let b = ball(s, (q - FIRST_SPARK) / SPARKS, age)?;
    if b.since >= SPARK_LIFE || b.hit < 0.15 {
        return None;
    }
    let r = |j: u32| rand(s.seed, q, j);
    let u = b.since / SPARK_LIFE;
    let angle = -TAU / 4.0 + (r(0) - 0.5) * 2.6;
    let out = 1.0 - (1.0 - u) * (1.0 - u);
    let reach = b.r * (0.4 + 0.9 * r(1)) * out;
    let ray = b.r * (0.16 + 0.1 * r(2)) * (1.0 - 0.5 * u);
    Some(Sprite {
        at: (b.hit_x + angle.cos() * reach, b.floor + angle.sin() * reach),
        half: (ray, ray),
        alpha: (1.0 - u) * (1.0 - u) * b.hit.min(1.0) * b.alpha,
        rgb: mix3(WHITE, SUN, 0.5),
        look: Look::Sparkle,
        turn: r(3) * TAU + b.since * 4.0,
    })
}

/// Quad `q` of a flight of beach balls' bodies `s`, `age` seconds on: the
/// first [`BALLS`] each a ball, in its own colour; none else.
pub fn bodies(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    if q >= BALLS {
        return None;
    }
    let b = ball(s, q, age)?;
    Some(Sprite {
        at: b.at,
        half: b.half,
        alpha: b.alpha,
        rgb: KEYS[q as usize % KEYS.len()],
        look: Look::BeachBall,
        turn: b.turn,
    })
}

/// The balls of flight `s` as its figures: each on the screen from when it
/// is dropped in to the flight's end, the first alone allowed in front (it
/// bounces high, over the lane's top words).
pub fn figures(s: &Spray) -> Vec<Figure> {
    (0..BALLS)
        .map(|k| Figure {
            on: (come(s, k), BEACH_LIFE),
            front: k == 0,
        })
        .collect()
}

/// The figure a quad of the light is of: a ball's glow, or a sparkle it
/// kicks up, is its ball's.
pub const LIGHT_FIGURE_OF: FigureOf = (
    |q| {
        if q < FIRST_SPARK {
            Some(q)
        } else {
            (q < FIRST_SPARK + BALLS * SPARKS).then(|| (q - FIRST_SPARK) / SPARKS)
        }
    },
    "beach_light_figure(q)",
);

/// The figure a quad of the bodies is of: a ball is its own.
pub const BODY_FIGURE_OF: FigureOf = (|q| (q < BALLS).then_some(q), "beach_body_figure(q)");
/// [`beach`] and [`bodies`] in WGSL: for the particles' shader (which gives
/// them `r`, `Sp` and the looks' numbers).
pub fn wgsl() -> String {
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    format!(
        "
const BEACH_LIFE: f32 = {BEACH_LIFE:?};
const BEACH_BALLS: u32 = {BALLS}u;
const BEACH_SPARKS: u32 = {SPARKS}u;
const BEACH_LATEST: f32 = {LATEST:?};
const BEACH_FALL: f32 = {FALL:?};
const BEACH_KEEP: f32 = {KEEP:?};
const BEACH_BOUNCES: u32 = {BOUNCES}u;
const BEACH_SQUASH: f32 = {SQUASH:?};
const BEACH_CONTACT: f32 = {CONTACT:?};
const BEACH_FADE: f32 = {FADE:?};
const BEACH_SPARK_LIFE: f32 = {SPARK_LIFE:?};
const BEACH_HIGH: f32 = {HIGH:?};
const BEACH_HIGH_SPREAD: f32 = {HIGH_SPREAD:?};
const BEACH_LOW: f32 = {LOW:?};
const BEACH_LOW_SPREAD: f32 = {LOW_SPREAD:?};
const BEACH_SHINE: f32 = {SHINE:?};
const BEACH_SUN: vec3<f32> = {};
const BEACH_KEYS_N: u32 = {keys_n}u;
const BEACH_KEYS = array<vec3<f32>, BEACH_KEYS_N>({keys});
const BEACH_YELLOW: vec3<f32> = {};
const BEACH_TEAL: vec3<f32> = {};
{MOTION}",
        v3(SUN),
        v3(YELLOW),
        v3(TEAL),
        keys_n = KEYS.len(),
        keys = KEYS.map(v3).join(", "),
    )
}

const MOTION: &str = r"
// The ball a quad of the light is of (REST: none's).
fn beach_light_figure(q: u32) -> u32 {
    if q < BEACH_BALLS {
        return q;
    }
    if q < BEACH_BALLS + BEACH_BALLS * BEACH_SPARKS {
        return (q - BEACH_BALLS) / BEACH_SPARKS;
    }
    return REST;
}

// The ball a quad of the bodies is of (REST: none's).
fn beach_body_figure(q: u32) -> u32 {
    if q < BEACH_BALLS {
        return q;
    }
    return REST;
}

// A ball at a moment (`beach::Ball`); nothing where `shows` is 0.
struct BeachBall {
    at: vec2<f32>,
    half: vec2<f32>,
    turn: f32,
    alpha: f32,
    r: f32,
    since: f32,
    hit: f32,
    hit_x: f32,
    floor_y: f32,
    shows: u32,
};

fn beach_contact(t: f32) -> f32 {
    let k = max(1.0 - t / BEACH_CONTACT, 0.0);
    return k * k;
}

fn beach_ball(at: vec4<f32>, size: f32, seed: u32, k: u32, age: f32) -> BeachBall {
    var b: BeachBall;
    var t = age - r(seed, k, 0u) * BEACH_LATEST * 0.75;
    if k == 0u {
        t = age - BEACH_LATEST;
    }
    if t < 0.0 || age >= BEACH_LIFE {
        return b;
    }
    let rad = size * (0.42 + 0.1 * r(seed, k, 1u));
    var floor_y = at.w * (BEACH_LOW + BEACH_LOW_SPREAD * r(seed, k, 2u));
    if k == 0u {
        floor_y = at.w * (BEACH_HIGH + BEACH_HIGH_SPREAD * r(seed, k, 2u));
    }
    let y0 = at.y - rad;
    let g = 2.0 * (floor_y - rad - y0) / (BEACH_FALL * BEACH_FALL);
    let v = g * BEACH_FALL;
    var y = y0 + 0.5 * g * t * t;
    var since = 1e3;
    var hit = 0.0;
    var until = BEACH_FALL - t;
    var next = 1.0;
    if t >= BEACH_FALL {
        var start = BEACH_FALL;
        var out = v * BEACH_KEEP;
        y = floor_y - rad;
        since = t - BEACH_FALL;
        hit = 1.0;
        until = 1e3;
        next = 0.0;
        var n = 0u;
        while n < BEACH_BOUNCES {
            let d = 2.0 * out / g;
            if t < start + d {
                let u = t - start;
                y = floor_y - rad - out * u + 0.5 * g * u * u;
                since = u;
                hit = out / (BEACH_KEEP * v);
                until = d - u;
                next = out / v;
                break;
            }
            start = start + d;
            since = t - start;
            hit = out / v;
            out = out * BEACH_KEEP;
            n = n + 1u;
        }
    }
    let squash = BEACH_SQUASH * max(hit * beach_contact(since), next * beach_contact(until));
    var dir = 1.0;
    if r(seed, k, 3u) < 0.5 {
        dir = -1.0;
    }
    let x0 = at.x + (r(seed, k, 4u) * 2.0 - 1.0) * at.z * 0.8;
    let vx = dir * size * (0.9 + 0.8 * r(seed, k, 5u));
    let x = x0 + vx * t;
    b.at = vec2<f32>(x, y + rad * squash);
    b.half = vec2<f32>(rad * (1.0 + 0.7 * squash), rad * (1.0 - squash));
    b.turn = r(seed, k, 6u) * TAU + vx * t / rad;
    b.alpha = min((BEACH_LIFE - age) / BEACH_FADE, 1.0);
    b.r = rad;
    b.since = since;
    b.hit = hit;
    b.hit_x = x - vx * min(since, t);
    b.floor_y = floor_y;
    b.shows = 1u;
    return b;
}

fn beach(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    if q < BEACH_BALLS {
        let b = beach_ball(at, size, seed, q, age);
        if b.shows == 0u {
            return o;
        }
        o.at = b.at;
        o.half = b.half;
        o.alpha = b.alpha * BEACH_SHINE;
        o.rgb = rgb;
        o.look = LOOK_BEACHGLOW;
        o.turn = 0.0;
        o.shows = 1u;
        return o;
    }
    if q >= BEACH_BALLS + BEACH_BALLS * BEACH_SPARKS {
        return o;
    }
    let b = beach_ball(at, size, seed, (q - BEACH_BALLS) / BEACH_SPARKS, age);
    if b.shows == 0u || b.since >= BEACH_SPARK_LIFE || b.hit < 0.15 {
        return o;
    }
    let u = b.since / BEACH_SPARK_LIFE;
    let angle = -TAU / 4.0 + (r(seed, q, 0u) - 0.5) * 2.6;
    let out = 1.0 - (1.0 - u) * (1.0 - u);
    let reach = b.r * (0.4 + 0.9 * r(seed, q, 1u)) * out;
    let ray = b.r * (0.16 + 0.1 * r(seed, q, 2u)) * (1.0 - 0.5 * u);
    o.at = vec2<f32>(b.hit_x + cos(angle) * reach, b.floor_y + sin(angle) * reach);
    o.half = vec2<f32>(ray);
    o.alpha = (1.0 - u) * (1.0 - u) * min(b.hit, 1.0) * b.alpha;
    o.rgb = mix(vec3<f32>(1.0), BEACH_SUN, 0.5);
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 3u) * TAU + b.since * 4.0;
    o.shows = 1u;
    return o;
}

fn beach_bodies(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    if q >= BEACH_BALLS {
        return o;
    }
    let b = beach_ball(at, size, seed, q, age);
    if b.shows == 0u {
        return o;
    }
    var keys = BEACH_KEYS;
    o.at = b.at;
    o.half = b.half;
    o.alpha = b.alpha;
    o.rgb = keys[q % BEACH_KEYS_N];
    o.look = LOOK_BEACHBALL;
    o.turn = b.turn;
    o.shows = 1u;
    return o;
}
";

/// How a beach ball is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]): `half` its half size (squashed),
/// `turn` how far it has rolled, `look.rgb` its own colour.
pub const DRAW_BALL: &str = r"
// A beach ball rolled by `turn`: six gores round its pole (its own colour,
// sun-yellow, turquoise, white between them), white caps at its poles and a
// button in its own colour on the near one, the pole tipped towards the
// eye so the stripes turn as it rolls; lit from the top left, a highlight,
// seams a little darker, a dark rim so it reads on any picture; over what
// is under it.
fn draw_beachball(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let hm = max(half, vec2<f32>(1.0));
    let l = (p - c) / hm;
    let e = length(l);
    let s = min(hm.x, hm.y);
    let dc = (e - 1.0) * s;
    let cover = clamp(0.5 - dc, 0.0, 1.0) * look.a;
    if cover <= 0.0 {
        return vec4<f32>(0.0);
    }
    let n = vec3<f32>(l, sqrt(max(1.0 - dot(l, l), 0.0)));
    let ct = cos(turn);
    let st = sin(turn);
    let m = vec3<f32>(ct * n.x + st * n.y, ct * n.y - st * n.x, n.z);
    let pole = dot(m, vec3<f32>(0.0, -0.8, 0.6));
    let u = dot(m, vec3<f32>(0.0, 0.6, 0.8));
    let g6 = (atan2(u, m.x) / TAU + 0.5) * 6.0;
    let gore = u32(clamp(floor(g6), 0.0, 5.0));
    let f = fract(g6);
    let around = sqrt(max(1.0 - pole * pole, 0.0));
    let seam = smoothstep(0.6, 1.6, min(f, 1.0 - f) * (TAU / 6.0) * around * s);
    let white = vec3<f32>(1.0, 0.98, 0.93);
    var col = white;
    if gore == 0u || gore == 3u {
        col = look.rgb;
    }
    if gore == 1u || gore == 4u {
        col = BEACH_YELLOW;
    }
    if gore == 2u || gore == 5u {
        col = BEACH_TEAL;
    }
    col = mix(col * 0.72, col, seam);
    col = mix(col, white, smoothstep(0.86, 0.89, abs(pole)));
    col = mix(col, look.rgb, smoothstep(0.972, 0.978, pole));
    let sun = normalize(vec3<f32>(-0.45, -0.6, 0.66));
    let lit = 0.42 + 0.58 * max(dot(n, sun), 0.0);
    let hl = n - sun;
    let spec = exp(-min(dot(hl, hl) * 14.0, 40.0)) * 0.55;
    col = col * lit + vec3<f32>(spec);
    col = col * (1.0 - 0.4 * smoothstep(-2.2, 0.0, dc));
    return vec4<f32>(out_rgb(min(col, vec3<f32>(1.0))) * cover, cover);
}
";

/// How the sun's light off a beach ball is drawn, in WGSL (its look's
/// line, [`crate::gui::particles::LOOKS`]): `half` the ball's half size.
pub const DRAW_GLOW: &str = r"
// The sun's warm light off a ball: radiating from its surface out, falling
// off a little over a quarter of its radius, strongest on its sunny top
// left, nothing over the ball itself; light.
fn draw_beachglow(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let hm = max(half, vec2<f32>(1.0));
    let l = (p - c) / hm;
    let e = length(l);
    let s = min(hm.x, hm.y);
    let d = (e - 1.0) * s;
    if d < -1.0 {
        return vec4<f32>(0.0);
    }
    let fall = exp(-min(max(d, 0.0) / max(s * 0.28, 1.0), 40.0));
    let side = 0.55 + 0.45 * clamp(dot(l / max(e, 1e-3), vec2<f32>(-0.6, -0.8)), -1.0, 1.0);
    let edge = clamp(d + 1.0, 0.0, 1.0);
    return vec4<f32>(out_rgb(look.rgb) * (fall * side * edge * look.a), 0.0);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::particles::{sprite, QUADS};

    fn probe() -> Spray {
        let beach = crate::theme::Flight::BeachBalls;
        super::super::flight::flight(beach, (1600.0, 675.0), 90.0, 10.0, 4244)
    }

    /// Each ball comes in from above the screen, falls to its floor and
    /// bounces, each bounce lower than the one before, never through its
    /// floor; it goes across one way all the while, spinning as it rolls;
    /// its body where its light is.
    #[test]
    fn the_balls_bounce_lower_each_time_and_roll_across() {
        let s = probe();
        let body = Spray {
            kind: crate::gui::particles::Kind::BeachBodies,
            ..s
        };
        for k in 0..BALLS {
            let at = |t: f32| sprite(&body, k, 10.0 + t);
            let first = (0..200)
                .find_map(|i| at(i as f32 * 0.01))
                .expect("it comes");
            assert!(
                first.at.1 + first.half.1 <= 1.0,
                "above the screen: {first:?}"
            );
            // Its height through the flight, and the tops of its bounces.
            let path: Vec<Sprite> = (0..600).filter_map(|i| at(i as f32 * 0.01)).collect();
            let floor = path.iter().map(|p| p.at.1 + p.half.1).fold(0.0, f32::max);
            let (lo, hi) = if k == 0 {
                (HIGH, HIGH + HIGH_SPREAD)
            } else {
                (LOW, LOW + LOW_SPREAD)
            };
            assert!(
                floor < 675.0 * hi + 1.0 && floor > 675.0 * lo - 1.0,
                "{k}: {floor}"
            );
            let tops: Vec<f32> = path
                .windows(3)
                .filter(|w| w[1].at.1 < w[0].at.1 && w[1].at.1 <= w[2].at.1)
                .map(|w| w[1].at.1)
                .collect();
            assert!(tops.len() >= 3, "{k}: bounces {tops:?}");
            assert!(
                tops.windows(2).all(|t| t[1] > t[0]),
                "{k}: lower each time {tops:?}"
            );
            // Across one way, turning.
            let dx: Vec<f32> = path.windows(2).map(|w| w[1].at.0 - w[0].at.0).collect();
            assert!(
                dx.iter().all(|d| *d > 0.0) || dx.iter().all(|d| *d < 0.0),
                "{k}"
            );
            assert!((path[100].turn - path[0].turn).abs() > 1.0, "{k}: rolling");
            let light = sprite(&s, k, 10.0 + 3.0).expect("its light");
            let ball = at(3.0).expect("its body");
            assert_eq!(
                (light.look, light.at, light.half),
                (Look::BeachGlow, ball.at, ball.half)
            );
            assert_eq!(ball.look, Look::BeachBall);
        }
        assert!((BALLS..QUADS).all(|q| sprite(&body, q, 10.0 + 3.0).is_none()));
        assert!((0..QUADS).all(|q| sprite(&s, q, 10.0 + BEACH_LIFE).is_none()));
    }

    /// The ball that may be in front bounces high, its floor over the
    /// lane's top words (not across its middle), the others from the
    /// middle down and behind; only the first is allowed in front.
    #[test]
    fn the_ball_that_may_be_in_front_bounces_high_over_the_top_words() {
        for seed in [7, 4244, 0xBEEF, 991_771] {
            let s = Spray { seed, ..probe() };
            let fronts: Vec<bool> = figures(&s).iter().map(|f| f.front).collect();
            assert_eq!(fronts, [true, false, false]);
            for k in 0..BALLS {
                let lowest = (0..650)
                    .filter_map(|i| ball(&s, k, i as f32 * 0.01))
                    .map(|b| b.at.1 + b.half.1)
                    .fold(0.0, f32::max);
                let share = lowest / s.screen_height();
                if k == 0 {
                    assert!(share <= HIGH + HIGH_SPREAD + 1e-3, "{seed}: {share}");
                } else {
                    assert!(share >= LOW - 1e-3, "{seed} {k}: {share}");
                }
            }
        }
    }
    /// The first flight of a run, alone in the sky, already has its first
    /// ball in front: it comes in last, while the other two are on the
    /// screen.
    #[test]
    fn the_first_flight_of_a_run_has_its_high_ball_in_front() {
        for seed in [7, 4244, 0xBEEF, 991_771] {
            let s = Spray { seed, ..probe() };
            let mut flights = super::super::flight::Flights::default();
            flights.add(s);
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(12.0, (&mut under, &mut front, &mut over));
            assert!(front.iter().all(|f| f.shows == 1), "{seed}: {front:?}");
            assert!(!front.is_empty(), "{seed}");
        }
    }
    /// A ball squashes as it lands, wider and lower, its bottom on its
    /// floor, and springs back round after.
    #[test]
    fn a_ball_squashes_as_it_lands() {
        let s = probe();
        let b = |t: f32| ball(&s, 0, t).expect("down");
        let landed = come(&s, 0) + FALL;
        let land = (0..400)
            .map(|i| landed - 0.5 + i as f32 * 0.0025)
            .filter(|&t| ball(&s, 0, t).is_some())
            .max_by(|&a, &c| {
                let (x, y) = (b(a), b(c));
                (x.half.0 / x.half.1).total_cmp(&(y.half.0 / y.half.1))
            })
            .unwrap();
        let at = b(land);
        assert!(at.half.0 > at.half.1 * 1.3, "{at:?}");
        assert!((at.at.1 + at.half.1 - at.floor).abs() < 2.0, "{at:?}");
        let up = b(land + 0.3);
        assert!((up.half.0 - up.half.1).abs() < 1e-3, "{up:?}");
    }

    /// Landing kicks sparkles up off its floor, as hard as it landed; none
    /// before the first landing.
    #[test]
    fn landing_kicks_up_sparkles() {
        let s = probe();
        let sparks = |t: f32| -> Vec<Sprite> {
            (FIRST_SPARK..QUADS)
                .filter_map(|q| sprite(&s, q, 10.0 + t))
                .collect()
        };
        assert!(sparks(0.3).is_empty(), "before it lands");
        let seen: Vec<Sprite> = (0..300).flat_map(|i| sparks(i as f32 * 0.01)).collect();
        assert!(seen.len() > 20, "{}", seen.len());
        assert!(seen
            .iter()
            .all(|p| p.look == Look::Sparkle && p.at.1 < 676.0));
    }
}
