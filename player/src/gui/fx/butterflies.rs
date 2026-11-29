//! Butterflies, the flight Spring brings while the singing is at the top
//! ([`crate::theme::Flight::Butterflies`], [`super::flight`]): each flight
//! [`BUTTERFLIES`] butterflies fluttering in from one side of the screen
//! or the other, each at its own moment, wandering across it on a path of
//! their own (drifting up and down in long swoops, bobbing with each beat
//! of their wings), their wings visibly beating (folding up and opening
//! out again a few times a second), a little pollen falling off them as
//! they go.
//!
//! A flight is one burst (`Kind::Butterflies`) worked out in the
//! particles' vertex shader, each butterfly with its pollen a figure of it
//! ([`FIGURE_OF`], [`figures`]), behind the stage or in front of it as
//! [`super::flight::Flights`] decides; only the first may be in front:
//! it is the last in and the first gone, and flies a high band over the
//! lane's top words, never across its middle or the lyrics (`path`). A
//! butterfly's quad is as wide as
//! its wings are open (its half width the half height times how open they
//! are) and turned as it banks ([`Look::Butterfly`], [`DRAW_BUTTERFLY`]):
//! solid, drawn over what is under it, two pairs of pastel wings, their
//! edges and veins darker, white spots near the tips, shaded as they fold,
//! a dark body and antennae; only a soft halo off the wings' edges is
//! light. The pollen is light ([`Look::Sparkle`]).
//!
//! [`butterfly`] is the shader's maths on the processor ([`wgsl`]), held
//! to it on the GPU (`crate::gui::shader_check`).

use super::flight::Figure;
use crate::gui::particles::{FigureOf, Look, Spray, Sprite};
use crate::gui::shine::hue;
use crate::gui::sparks::{rand, TAU};
use jodel_looks::math::mix3;

/// How long a flight of butterflies lasts, in seconds.
pub const BUTTERFLIES_LIFE: f32 = 6.0;
/// The butterflies in a flight (its first quads; the rest their pollen).
pub const BUTTERFLIES: u32 = 4;
/// The latest a butterfly comes in after the flight does, in seconds.
const LATEST: f32 = 1.0;
/// Their pale yellow (sRGB): the flight's glow, its pollen's colour.
pub const POLLEN: [f32; 3] = [1.0, 0.95, 0.62];
/// How high the first butterfly flies (a share of the height the flight
/// falls through, below its top and its size: as high as the disco ball
/// that may be in front hangs), and how far it swoops either way.
const HIGH: f32 = 0.3;
const HIGH_SWOOP: f32 = 0.03;
/// The pastel white their wings' hues are taken towards.
const PALE: [f32; 3] = [1.0, 0.97, 0.94];

/// When butterfly `k` of flight `s` comes in and when it has crossed
/// (seconds from the flight's start): the first, the one that may be in
/// front of the stage, the last in and the first gone; the others each in
/// at its own moment, crossing in the rest of the flight's life.
fn hang(s: &Spray, k: u32) -> (f32, f32) {
    if k == 0 {
        return (LATEST, BUTTERFLIES_LIFE - LATEST);
    }
    let come = rand(s.seed, k, 0) * LATEST * 0.75;
    (come, come + BUTTERFLIES_LIFE - LATEST)
}

/// The figure a quad of a flight of butterflies is of: its butterfly, with
/// its pollen.
pub const FIGURE_OF: FigureOf = (|q| Some(q % BUTTERFLIES), "q % BUTTERFLIES");

/// The butterflies of flight `s` as its figures: each on the screen from
/// when it comes in until it has crossed, the first alone allowed in front
/// of the stage ([`super::flight::Flights`]), flying a high band over the
/// lane's top words ([`path`]).
pub fn figures(s: &Spray) -> Vec<Figure> {
    (0..BUTTERFLIES)
        .map(|k| {
            let (come, go) = hang(s, k);
            Figure {
                on: (come, go),
                front: k == 0,
            }
        })
        .collect()
}

/// Where butterfly `k` of flight `s` is `t` seconds after it came in, its
/// way `span` seconds long: where it is (on its way from one side across),
/// its wings' beat (radians of it), how far along its way it is (0 to 1)
/// and which way it flies (1 right, -1 left). The first flies a high band
/// (as high as the disco ball that may be in front hangs: over the lane's
/// top words, a small swoop); the others swoop anywhere from high to low.
fn path(s: &Spray, k: u32, t: f32, span: f32) -> ((f32, f32), f32, f32, f32) {
    let a = |j: u32| rand(s.seed, k, j);
    let u = t / span;
    let side = if a(1) < 0.5 { -1.0 } else { 1.0 };
    let across = side * s.band() * (-1.15 + 2.3 * u);
    let wander = s.size * 1.2 * (t * (1.3 + 0.7 * a(3)) + a(4) * TAU).sin();
    let beat = t * TAU * (2.6 + 1.2 * a(8));
    let h = s.screen_height();
    let wave = (u * TAU * (0.7 + 0.6 * a(6)) + a(7) * TAU).sin();
    let bob = s.size * 0.12 * beat.sin();
    let y = if k == 0 {
        s.at.1 + s.size + h * (HIGH + HIGH_SWOOP * wave)
    } else {
        s.at.1 + h * (0.2 + 0.5 * a(5)) + h * 0.16 * wave
    };
    ((s.at.0 + across + wander, y + bob), beat, u, side)
}

/// Quad `q` of a flight of butterflies `s`, `age` seconds on: the first
/// [`BUTTERFLIES`] each a butterfly (in at its own moment, across the
/// screen, its wings beating: its half width as open as they are, turned
/// as it banks), the others pollen falling off them (drifting down,
/// twinkling, fading, in the flight's glow).
pub fn butterfly(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    let k = q % BUTTERFLIES;
    let a = |j: u32| rand(s.seed, k, j);
    let (come, go) = hang(s, k);
    let (t, span) = (age - come, go - come);
    if !(0.0..span).contains(&t) {
        return None;
    }
    if q < BUTTERFLIES {
        let (at, beat, u, side) = path(s, k, t, span);
        let open = 0.55 + 0.45 * beat.cos();
        let fade = (u * 10.0).min(1.0) * ((1.0 - u) * 10.0).min(1.0);
        return Some(Sprite {
            at,
            half: (s.size * 0.5 * open.max(0.12), s.size * 0.5),
            alpha: fade,
            rgb: mix3(PALE, hue(a(10)), 0.5),
            look: Look::Butterfly,
            turn: -side * 0.22 + 0.18 * (t * 1.1 + a(9) * TAU).sin(),
        });
    }
    // Pollen: off its butterfly where it was a while ago, drifting down.
    let born = r(0) * span;
    let d = t - born;
    let life = 0.8 + 0.6 * r(1);
    if d <= 0.0 || d >= life {
        return None;
    }
    let (from, _, _, _) = path(s, k, born, span);
    let v = d / life;
    let ray = s.size * (0.05 + 0.05 * r(2)) * (1.0 - 0.5 * v);
    Some(Sprite {
        at: (
            from.0 + (r(3) - 0.5) * s.size * 0.5,
            from.1 + s.size * (0.2 + 0.5 * d),
        ),
        half: (ray, ray),
        alpha: (1.0 - v) * (0.6 + 0.4 * (d * 20.0 + r(4) * TAU).sin()) * 0.8,
        rgb: s.rgb,
        look: Look::Sparkle,
        turn: r(5) * TAU,
    })
}

/// [`butterfly`] in WGSL: for the particles' shader (which gives it `r`,
/// `hue`, `Sp` and the looks' numbers).
pub fn wgsl() -> String {
    format!(
        "
const BUTTERFLIES_LIFE: f32 = {BUTTERFLIES_LIFE:?};
const BUTTERFLIES: u32 = {BUTTERFLIES}u;
const BUTTERFLIES_LATEST: f32 = {LATEST:?};
const BUTTERFLIES_HIGH: f32 = {HIGH:?};
const BUTTERFLIES_HIGH_SWOOP: f32 = {HIGH_SWOOP:?};
const BUTTERFLIES_PALE: vec3<f32> = vec3<f32>({:?}, {:?}, {:?});
{MOTION}",
        PALE[0], PALE[1], PALE[2]
    )
}

const MOTION: &str = r"
// When butterfly `k` comes in (`x`) and when it has crossed (`y`).
fn butterfly_hang(seed: u32, k: u32) -> vec2<f32> {
    if k == 0u {
        return vec2<f32>(BUTTERFLIES_LATEST, BUTTERFLIES_LIFE - BUTTERFLIES_LATEST);
    }
    let come = r(seed, k, 0u) * BUTTERFLIES_LATEST * 0.75;
    return vec2<f32>(come, come + BUTTERFLIES_LIFE - BUTTERFLIES_LATEST);
}

// Which way butterfly `k` flies: 1 right, -1 left.
fn butterfly_side(seed: u32, k: u32) -> f32 {
    if r(seed, k, 1u) < 0.5 {
        return -1.0;
    }
    return 1.0;
}

// Butterfly `k`, `t` seconds after it came in, its way `span` long: where
// it is (`xy`), its wings' beat (`z`) and how far along its way (`w`).
fn butterfly_path(at: vec4<f32>, size: f32, seed: u32, k: u32, t: f32, span: f32) -> vec4<f32> {
    let u = t / span;
    let across = butterfly_side(seed, k) * at.z * (-1.15 + 2.3 * u);
    let wander = size * 1.2 * sin(t * (1.3 + 0.7 * r(seed, k, 3u)) + r(seed, k, 4u) * TAU);
    let beat = t * TAU * (2.6 + 1.2 * r(seed, k, 8u));
    let wave = sin(u * TAU * (0.7 + 0.6 * r(seed, k, 6u)) + r(seed, k, 7u) * TAU);
    let bob = size * 0.12 * sin(beat);
    var y = at.y + at.w * (0.2 + 0.5 * r(seed, k, 5u)) + at.w * 0.16 * wave;
    if k == 0u {
        y = at.y + size + at.w * (BUTTERFLIES_HIGH + BUTTERFLIES_HIGH_SWOOP * wave);
    }
    return vec4<f32>(at.x + across + wander, y + bob, beat, u);
}

fn butterfly(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    let k = q % BUTTERFLIES;
    let hang = butterfly_hang(seed, k);
    let t = age - hang.x;
    let span = hang.y - hang.x;
    if t < 0.0 || t >= span {
        return o;
    }
    if q < BUTTERFLIES {
        let p = butterfly_path(at, size, seed, k, t, span);
        let open = 0.55 + 0.45 * cos(p.z);
        let fade = min(p.w * 10.0, 1.0) * min((1.0 - p.w) * 10.0, 1.0);
        o.at = p.xy;
        o.half = vec2<f32>(size * 0.5 * max(open, 0.12), size * 0.5);
        o.alpha = fade;
        o.rgb = mix(BUTTERFLIES_PALE, hue(r(seed, k, 10u)), 0.5);
        o.look = LOOK_BUTTERFLY;
        o.turn = -butterfly_side(seed, k) * 0.22 + 0.18 * sin(t * 1.1 + r(seed, k, 9u) * TAU);
        o.shows = 1u;
        return o;
    }
    let born = r(seed, q, 0u) * span;
    let d = t - born;
    let life = 0.8 + 0.6 * r(seed, q, 1u);
    if d <= 0.0 || d >= life {
        return o;
    }
    let was = butterfly_path(at, size, seed, k, born, span);
    let v = d / life;
    let ray = size * (0.05 + 0.05 * r(seed, q, 2u)) * (1.0 - 0.5 * v);
    o.at = vec2<f32>(was.x + (r(seed, q, 3u) - 0.5) * size * 0.5, was.y + size * (0.2 + 0.5 * d));
    o.half = vec2<f32>(ray);
    o.alpha = (1.0 - v) * (0.6 + 0.4 * sin(d * 20.0 + r(seed, q, 4u) * TAU)) * 0.8;
    o.rgb = rgb;
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 5u) * TAU;
    o.shows = 1u;
    return o;
}
";
/// How a butterfly is drawn, in WGSL (its look's line,
/// [`crate::gui::particles::LOOKS`]).
pub const DRAW_BUTTERFLY: &str = r"
// An ellipse's distance at `q` (radii `ab`), roughly, in the units of `q`.
fn butterfly_oval(q: vec2<f32>, ab: vec2<f32>) -> f32 {
    return (length(q / ab) - 1.0) * min(ab.x, ab.y);
}

// A butterfly seen from above, its head up, banked by `turn`: its wings
// as open as `half.x` of `half.y` (folding up narrows them), two pairs of
// them in its colour, each darker at its edge and along its veins, white
// spots by the forewings' tips, an eye on each hind wing, white dots along
// the edges, shaded as they fold away from the light; a dark body and two
// antennae, clubbed at their ends. Solid: premultiplied colour and cover,
// a soft halo off the wings' edges added as light.
fn draw_butterfly(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.y, 1.0);
    let open = clamp(half.x / s, 0.05, 1.0);
    let sn = sin(turn);
    let cs = cos(turn);
    let d0 = p - c;
    let l = vec2<f32>(cs * d0.x + sn * d0.y, -sn * d0.x + cs * d0.y) / s;
    // The wings, folded: across them as far out as they are open.
    let w = vec2<f32>(abs(l.x) / open, l.y);
    let fore_q = w - vec2<f32>(0.5, -0.26);
    let fa = -0.55;
    let fore = butterfly_oval(vec2<f32>(cos(fa) * fore_q.x + sin(fa) * fore_q.y, -sin(fa) * fore_q.x + cos(fa) * fore_q.y), vec2<f32>(0.5, 0.3));
    let hind = butterfly_oval(w - vec2<f32>(0.34, 0.28), vec2<f32>(0.33, 0.29));
    let wing = min(fore, hind) * open;
    let cover_w = clamp(0.5 - wing * s, 0.0, 1.0);
    let edge = smoothstep(-0.09, -0.02, wing);
    let vein = 0.5 + 0.5 * cos(atan2(w.y, max(w.x, 1e-3)) * 9.0);
    let spot = 1.0 - smoothstep(0.045, 0.07, length(w - vec2<f32>(0.78, -0.4)));
    let spot2 = 1.0 - smoothstep(0.03, 0.05, length(w - vec2<f32>(0.62, -0.5)));
    let shade = (0.6 + 0.4 * open) * (0.92 + 0.12 * (-l.y));
    // Deeper near the body, a ring of an eye on each hind wing, white dots
    // along the dark edge band.
    let root = 1.0 - smoothstep(0.05, 0.45, length(w));
    var col = look.rgb * shade * (1.0 - 0.12 * vein * smoothstep(0.1, 0.4, w.x));
    col = mix(col, look.rgb * look.rgb * 0.75, root * 0.6);
    let eye = length(w - vec2<f32>(0.42, 0.32));
    col = mix(col, look.rgb * 0.3, 1.0 - smoothstep(0.075, 0.095, abs(eye - 0.1)));
    col = mix(col, vec3<f32>(1.0, 0.92, 0.55), 1.0 - smoothstep(0.04, 0.06, eye));
    col = mix(col, look.rgb * 0.3, edge * 0.85);
    let dots = 1.0 - smoothstep(0.35, 0.45, abs(fract(atan2(w.y, max(w.x, 1e-3)) * 4.0) - 0.5) * 2.0);
    col = mix(col, vec3<f32>(1.0), edge * smoothstep(-0.06, -0.045, wing) * (1.0 - smoothstep(-0.03, -0.015, wing)) * dots * 0.8);
    col = mix(col, vec3<f32>(1.0), max(spot, spot2) * 0.85);
    // The body and the antennae.
    let body = (length(vec2<f32>(l.x / 0.07, (l.y - 0.02) / 0.42)) - 1.0) * 0.07;
    let head = length(l - vec2<f32>(0.0, -0.42)) - 0.07;
    let ax = abs(l.x);
    let along = clamp((-l.y - 0.45) / 0.3, 0.0, 1.0);
    let feeler = length(vec2<f32>(ax - along * 0.2, -l.y - 0.45 - along * 0.3)) - 0.015;
    let club = length(vec2<f32>(ax - 0.2, -l.y - 0.75)) - 0.035;
    let dark = min(min(body, head), min(feeler, club));
    let cover_b = clamp(0.5 - dark * s, 0.0, 1.0);
    let brown = vec3<f32>(0.16, 0.11, 0.1);
    let a = max(cover_w, cover_b) * look.a;
    let rgb = mix(col, brown, cover_b);
    // A soft halo off the wings' edges, light.
    let halo = 0.25 * exp(-min(max(wing, 0.0) / 0.07, 40.0)) * (1.0 - a);
    return vec4<f32>(out_rgb(rgb) * a + out_rgb(look.rgb) * (halo * look.a), a);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::particles::{sprite, Kind, QUADS};

    fn probe() -> Spray {
        let f = crate::theme::Flight::Butterflies;
        super::super::flight::flight(f, (1600.0, 675.0), 90.0, 10.0, 4245)
    }

    /// Each butterfly comes in from off one side and crosses the screen,
    /// wandering (going up and down on its way), its wings beating (their
    /// quad narrowing and widening a few times a second).
    #[test]
    fn the_butterflies_flutter_across_wandering() {
        let s = probe();
        assert_eq!(s.kind, Kind::Butterflies);
        for k in 0..BUTTERFLIES {
            let seen: Vec<Sprite> = (0..300)
                .filter_map(|i| sprite(&s, k, 10.0 + i as f32 * 0.02))
                .collect();
            assert!(seen.len() > 180, "{k}: {}", seen.len());
            assert!(seen.iter().all(|b| b.look == Look::Butterfly));
            let xs: Vec<f32> = seen.iter().map(|b| b.at.0).collect();
            let (first, last) = (xs[0], xs[xs.len() - 1]);
            assert!((last - first).abs() > 900.0, "{k}: across, {first} {last}");
            let ys: Vec<f32> = seen.iter().map(|b| b.at.1).collect();
            let ups = ys.windows(2).filter(|w| w[1] < w[0]).count();
            let downs = ys.windows(2).filter(|w| w[1] > w[0]).count();
            assert!(ups > 30 && downs > 30, "{k}: wandering, {ups} {downs}");
            let widths: Vec<f32> = seen.iter().map(|b| b.half.0 / b.half.1).collect();
            let (lo, hi) = widths
                .iter()
                .fold((9.0f32, 0.0f32), |(a, b), w| (a.min(*w), b.max(*w)));
            assert!(lo < 0.3 && hi > 0.95, "{k}: beating, {lo} {hi}");
            let beats = widths
                .windows(2)
                .filter(|w| w[0] < 0.5 && w[1] >= 0.5)
                .count();
            assert!(beats >= 8, "{k}: a few times a second, {beats}");
        }
    }

    /// The butterfly that may be in front flies high (as high as the disco
    /// ball that may be in front, never lower: over the lane's top words,
    /// not across its middle), the last in and the first gone: on the
    /// screen only while the others are; the others fly anywhere from high
    /// to low, behind.
    #[test]
    fn the_butterfly_that_may_be_in_front_flies_high_inside_the_others_time() {
        for seed in [7, 4245, 0xBEEF, 991_771] {
            let s = Spray { seed, ..probe() };
            let (come, go) = hang(&s, 0);
            for k in 1..BUTTERFLIES {
                let (c, g) = hang(&s, k);
                assert!(c <= come && g >= go, "{seed} {k}");
            }
            let fronts: Vec<bool> = figures(&s).iter().map(|f| f.front).collect();
            assert_eq!(fronts, [true, false, false, false]);
            // Its lowest no lower than the high disco ball's lowest bottom.
            let lowest = s.at.1 + s.screen_height() * 0.38 + s.size * 1.5;
            let mut seen = 0;
            for i in 0..400 {
                let Some(b) = sprite(&s, 0, 10.0 + i as f32 * 0.015) else {
                    continue;
                };
                assert!(b.at.1 + b.half.1 <= lowest, "{seed}: {b:?} {lowest}");
                assert!(b.at.1 - b.half.1 > s.at.1 + s.size, "on the screen: {b:?}");
                seen += 1;
            }
            assert!(seen > 200, "{seen}");
        }
    }

    /// Each butterfly with its pollen is a figure of the flight, on the
    /// screen while it crosses and gone after.
    #[test]
    fn each_butterfly_is_a_figure_with_its_pollen() {
        let s = probe();
        let figs = figures(&s);
        assert_eq!(figs.len(), BUTTERFLIES as usize);
        assert!((0..QUADS).all(|q| (FIGURE_OF.0)(q) == Some(q % BUTTERFLIES)));
        for (k, f) in figs.iter().enumerate() {
            let mid = 10.0 + (f.on.0 + f.on.1) / 2.0;
            assert!(sprite(&s, k as u32, mid).is_some(), "{k}");
            assert!(sprite(&s, k as u32, 10.0 + f.on.1 + 0.01).is_none(), "{k}");
        }
    }

    /// Pollen falls off them while they fly, pale yellow, a little at a
    /// time; nothing past the flight's life.
    #[test]
    fn pollen_falls_off_them() {
        let s = probe();
        let dust = (0..60)
            .flat_map(|i| {
                let t = 10.5 + i as f32 * 0.08;
                (BUTTERFLIES..QUADS).filter_map(move |q| sprite(&s, q, t))
            })
            .inspect(|p| assert_eq!(p.look, Look::Sparkle))
            .count();
        assert!(dust > 60, "{dust}");
        assert!((0..QUADS).all(|q| sprite(&s, q, 10.0 + BUTTERFLIES_LIFE).is_none()));
    }
}
