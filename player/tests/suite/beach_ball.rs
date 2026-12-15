//! Summer's beach ball as the stage draws it: an inflatable ball of six
//! clay gores in its six colours, none of the ground showing through it,
//! lit on its sunny upper left; turning about its pole as it rolls, its
//! clay's prints turning with it, its outline staying where it is.

use iced::{Point, Rectangle, Size};
use jodeldiplom::gui::fx::crafts::Kit;
use jodeldiplom::gui::particles::{self, Look, Sprite};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::gpu::StageFrame;
use jodeldiplom::gui::stage::shapes::bits::BALL_GORES;
use jodeldiplom::gui::stage::shapes::made;
use jodeldiplom::gui::widgets::plate::Felt;
use jodeldiplom::theme::{CLASSIC, SUMMER};

/// The frame's size, the ball's middle and its radius (pixels).
const SIZE: (u32, u32) = (320, 240);
const AT: (f32, f32) = (160.0, 120.0);
const R: f32 = 90.0;

/// The GPU to draw on (none: skipped, or failed where `JODEL_REQUIRE_GPU=1`
/// asks for one).
fn gpu() -> Option<Offscreen> {
    Offscreen::new(false)
        .inspect_err(|e| jodel_testkit::needs::no_gpu(e))
        .ok()
}

/// A ball rolled `turn` on Summer's ground felt, drawn: its pixels (sRGB,
/// 0xRRGGBB). Restores `CLASSIC` on drop so other tests in the binary keep
/// the default theme.
fn drawn(gpu: &mut Offscreen, turn: f32) -> Vec<u32> {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            jodeldiplom::gui::look::wear(&CLASSIC);
        }
    }
    let _restore = Restore;
    jodeldiplom::gui::look::wear(&SUMMER);
    let mut frame = StageFrame::bare(1.0, &SUMMER);
    let (w, h) = SIZE;
    let whole = Rectangle::new(Point::ORIGIN, Size::new(w as f32, h as f32));
    let ground = Felt::new(whole, 0.0, SUMMER.ui.ground).seed(7).piece();
    frame.instances.push(made::instance(&ground, 1.0));
    let ball = Sprite {
        at: AT,
        half: (R, R),
        alpha: 1.0,
        rgb: BALL_GORES[0],
        look: Look::BeachBall,
        turn,
    };
    let make = particles::made(Look::BeachBall).expect("a made look");
    make(&ball, Kit::new(1.0, &mut frame.instances).seed(3));
    gpu.set_backdrop(None, w, h);
    gpu.set_stage(Some(&frame), w, h);
    gpu.show_frame(w, h).expect("a frame")
}

/// Pixel `p`'s colour, 0 to 1 a channel.
fn rgb(p: u32) -> [f32; 3] {
    [p >> 16, p >> 8, p].map(|c| (c & 0xff) as f32 / 255.0)
}

/// Which of the gores' colours `c` is nearest, by its hue and how pale it
/// is (its brightest channel set to 1: the light and its shade aside).
fn gore_of(c: [f32; 3]) -> usize {
    let norm = |c: [f32; 3]| {
        let m = c[0].max(c[1]).max(c[2]).max(1e-3);
        c.map(|v| v / m)
    };
    let c = norm(c);
    let far = |g: [f32; 3]| {
        let g = norm(g);
        (0..3).map(|i| (c[i] - g[i]).powi(2)).sum::<f32>()
    };
    (0..6)
        .min_by(|&a, &b| far(BALL_GORES[a]).total_cmp(&far(BALL_GORES[b])))
        .unwrap()
}

/// Where the pixels inside the ball are, a little in from its rim.
fn inside() -> impl Iterator<Item = (usize, f32, f32)> {
    let (w, h) = SIZE;
    (0..(w * h) as usize).filter_map(move |n| {
        let (x, y) = ((n as u32 % w) as f32 + 0.5, (n as u32 / w) as f32 + 0.5);
        let (dx, dy) = ((x - AT.0) / R, (y - AT.1) / R);
        (dx * dx + dy * dy < 0.85).then_some((n, dx, dy))
    })
}

/// All six gores show, each a fair share of the ball (the far ones seen
/// edge on, narrower), none of the ground between them; its sunny upper
/// left brighter than its lower right.
#[test]
fn a_beach_ball_is_six_gores_of_clay_lit_from_the_upper_left() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let px = drawn(&mut gpu, 0.4);
    let mut share = [0usize; 6];
    let (mut lit, mut shaded) = ((0.0, 0), (0.0, 0));
    let ground = rgb(px[0]);
    for (n, dx, dy) in inside() {
        let c = rgb(px[n]);
        let off: f32 = (0..3).map(|i| (c[i] - ground[i]).abs()).sum();
        assert!(off > 0.15, "the ground at {dx} {dy}: {c:?}");
        share[gore_of(c)] += 1;
        let l = c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11;
        if dx < -0.25 && dy < -0.25 {
            lit = (lit.0 + l, lit.1 + 1);
        } else if dx > 0.25 && dy > 0.25 {
            shaded = (shaded.0 + l, shaded.1 + 1);
        }
    }
    let all: usize = share.iter().sum();
    assert!(
        share.iter().all(|&s| s * 40 > all),
        "every gore shows: {share:?}"
    );
    let (lit, shaded) = (lit.0 / lit.1 as f32, shaded.0 / shaded.1 as f32);
    assert!(lit > shaded + 0.03, "lit {lit} against {shaded}");
}

/// Rolled half a gore on, the gores have moved round inside it (much of
/// the ball another colour), its outline where it was.
#[test]
fn a_beach_ball_s_gores_turn_as_it_rolls() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let (a, b) = (drawn(&mut gpu, 0.4), drawn(&mut gpu, 0.4 + 0.52));
    let changed = inside()
        .filter(|&(n, ..)| gore_of(rgb(a[n])) != gore_of(rgb(b[n])))
        .count();
    let all = inside().count();
    assert!(changed * 3 > all, "{changed} of {all} turned");
    // Outside the ball and its shade, nothing moved.
    let (w, _) = SIZE;
    for (n, (p, q)) in a.iter().zip(&b).enumerate() {
        let (x, y) = ((n as u32 % w) as f32, (n as u32 / w) as f32);
        if (x - AT.0).hypot(y - AT.1) > R + 24.0 {
            assert_eq!(p, q, "({x}, {y})");
        }
    }
}

/// Where the ball's pole faces (`bits.rs`'s `BALL_POLE`), not yet of unit
/// length.
const POLE: [f32; 3] = [0.22, -0.5, 0.84];

/// Where the clay at `l` (from the ball's middle, in radii) is once the
/// ball has turned `by` more about its pole, in radii; none where that is
/// round the side, or by the valve's cap (its own relief).
fn carried(l: (f32, f32), by: f32) -> Option<(f32, f32)> {
    let dot = |a: [f32; 3], b: [f32; 3]| (0..3).map(|i| a[i] * b[i]).sum::<f32>();
    let unit = |a: [f32; 3]| a.map(|v| v / dot(a, a).sqrt());
    let w = unit(POLE);
    let u = unit([w[2], 0.0, -w[0]]);
    let v = [
        w[1] * u[2] - w[2] * u[1],
        w[2] * u[0] - w[0] * u[2],
        w[0] * u[1] - w[1] * u[0],
    ];
    let n = [l.0, l.1, (1.0 - l.0 * l.0 - l.1 * l.1).max(0.0).sqrt()];
    let (a, b, c) = (dot(n, u), dot(n, v), dot(n, w));
    if c.acos() < 0.35 {
        return None;
    }
    let (sin, cos) = by.sin_cos();
    let (a, b) = (cos * a - sin * b, sin * a + cos * b);
    let m: [f32; 3] = std::array::from_fn(|i| a * u[i] + b * v[i] + c * w[i]);
    (m[2] > 0.4).then_some((m[0], m[1]))
}

/// Each pixel's fine detail (the clay's prints): its brightness against
/// the mean round it, the gores' colours and the ball's shading aside.
fn detail(px: &[u32]) -> Vec<f32> {
    let (w, h) = (SIZE.0 as i32, SIZE.1 as i32);
    let lum: Vec<f32> = px
        .iter()
        .map(|&p| {
            let c = rgb(p);
            c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11
        })
        .collect();
    (0..w * h)
        .map(|n| {
            let (x, y) = (n % w, n / w);
            let (mut sum, mut k) = (0.0, 0.0);
            for j in (y - 3).max(0)..=(y + 3).min(h - 1) {
                for i in (x - 3).max(0)..=(x + 3).min(w - 1) {
                    sum += lum[(j * w + i) as usize];
                    k += 1.0;
                }
            }
            lum[n as usize] / (sum / k).max(1e-3) - 1.0
        })
        .collect()
}

/// Whether pixel `n` and those round it are all one gore (off its seams).
fn plain(px: &[u32], n: usize) -> bool {
    let (w, h) = (SIZE.0 as i32, SIZE.1 as i32);
    let (x, y) = (n as i32 % w, n as i32 / w);
    let g = gore_of(rgb(px[n]));
    (-4..=4).all(|j| {
        (-4..=4).all(|i| {
            let (x, y) = ((x + i).clamp(0, w - 1), (y + j).clamp(0, h - 1));
            gore_of(rgb(px[(y * w + x) as usize])) == g
        })
    })
}

/// How alike two lists of numbers go together (their correlation, -1 to 1).
fn correlation(pairs: &[(f32, f32)]) -> f32 {
    let k = pairs.len() as f32;
    let (ma, mb) = pairs
        .iter()
        .fold((0.0, 0.0), |(a, b), p| (a + p.0 / k, b + p.1 / k));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for &(a, b) in pairs {
        ab += (a - ma) * (b - mb);
        aa += (a - ma) * (a - ma);
        bb += (b - mb) * (b - mb);
    }
    ab / (aa * bb).sqrt().max(1e-12)
}

/// Rolled a little on, its clay's prints have turned with its gores about
/// its pole, its light staying where it is: each pixel's fine detail is
/// found where the turn took its clay (as its gore is), far more than
/// where it was.
#[test]
fn a_beach_ball_s_prints_turn_with_it() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let by = 0.35;
    let (a, b) = (drawn(&mut gpu, 0.4), drawn(&mut gpu, 0.4 + by));
    let (da, db) = (detail(&a), detail(&b));
    let (w, _) = SIZE;
    let (mut turned, mut still, mut same_gore) = (Vec::new(), Vec::new(), 0);
    for (n, dx, dy) in inside() {
        if dx * dx + dy * dy > 0.6 {
            continue;
        }
        let Some((x, y)) = carried((dx, dy), by) else {
            continue;
        };
        let (x, y) = ((AT.0 + R * x).floor(), (AT.1 + R * y).floor());
        let m = (y as u32 * w + x as u32) as usize;
        if !plain(&a, n) || !plain(&b, m) || !plain(&b, n) {
            continue;
        }
        same_gore += usize::from(gore_of(rgb(a[n])) == gore_of(rgb(b[m])));
        turned.push((da[n], db[m]));
        still.push((da[n], db[n]));
    }
    let all = turned.len();
    assert!(all > 3000, "{all} pixels to compare");
    assert!(
        same_gore * 100 > all * 98,
        "{same_gore} of {all} kept their gore"
    );
    let (t, s) = (correlation(&turned), correlation(&still));
    assert!(
        t > 0.5 && t > s + 0.3,
        "turned with it {t}, where it was {s}"
    );
}
