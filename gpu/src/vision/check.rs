//! What the networks are checked on and with: a generated scene (a figure
//! standing on a checkered floor under a sky), the measures an output is
//! held to its reference by, and the precision the checks run the networks
//! at.

use super::prep::Rgb;
use crate::Precision;

/// The precision the checks and examples run the networks at:
/// `JODEL_VISION_PRECISION=full` for f32 multiply-adds throughout (the
/// path a GPU without cooperative matrices takes), else fast.
pub fn precision() -> Precision {
    match std::env::var("JODEL_VISION_PRECISION").as_deref() {
        Ok("full") => Precision::Full,
        _ => Precision::Fast,
    }
}

/// What the generated scene ([`scene`]) shows at a point (`u`, `v`: a
/// share of its width and height from its top left corner).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Sky,
    /// The floor, its depth (in the scene's own units: it grows as the
    /// floor goes off to the horizon).
    Floor(f32),
    /// The figure standing on the floor in front.
    Figure,
}

/// Where the scene's horizon is, a share of its height from the top.
const HORIZON: f32 = 0.55;

/// The figure's body and head: their centres and half widths and heights.
const BODY: ((f32, f32), (f32, f32)) = ((0.5, 0.68), (0.16, 0.24));
const HEAD: ((f32, f32), (f32, f32)) = ((0.5, 0.36), (0.085, 0.085));

/// How far into an ellipse (`centre`, half sides `r`) a point is: under 1
/// inside.
fn into((u, v): (f32, f32), ((cu, cv), (ru, rv)): ((f32, f32), (f32, f32))) -> f32 {
    ((u - cu) / ru).powi(2) + ((v - cv) / rv).powi(2)
}

/// The floor's depth at the height `v` below the horizon.
fn floor_depth(v: f32) -> f32 {
    0.08 / (v - HORIZON + 0.01)
}

/// What the generated scene shows at (`u`, `v`).
pub fn part(u: f32, v: f32) -> Part {
    if into((u, v), BODY) < 1.0 || into((u, v), HEAD) < 1.0 {
        Part::Figure
    } else if v < HORIZON {
        Part::Sky
    } else {
        Part::Floor(floor_depth(v))
    }
}

/// A generated square scene of `side` pixels: a sky, a checkered floor
/// going off to the horizon, and a figure (a head on a body) in front
/// ([`part`] says which is where).
pub fn scene(side: usize) -> Rgb {
    let mut data = Vec::with_capacity(side * side * 3);
    for y in 0..side {
        for x in 0..side {
            let (u, v) = (
                (x as f32 + 0.5) / side as f32,
                (y as f32 + 0.5) / side as f32,
            );
            let mut rgb = if v < HORIZON {
                let t = v / HORIZON;
                [60.0 + 150.0 * t, 110.0 + 110.0 * t, 200.0 + 40.0 * t]
            } else {
                let d = floor_depth(v);
                let fx = (u - 0.5) * d * 6.0;
                let fz = d * 6.0;
                let check = ((fx.floor() + fz.floor()) as i64).rem_euclid(2) == 0;
                let fade = (1.0 / (1.0 + d)).clamp(0.2, 1.0);
                let base = if check { 200.0 } else { 70.0 };
                [
                    base * fade + 40.0,
                    base * fade + 30.0,
                    base * fade * 0.8 + 20.0,
                ]
            };
            // The figure: a body (an ellipse) and a head (a circle), lit
            // from the upper left.
            for (r, centre, colour) in [
                (into((u, v), BODY), BODY.0, [190.0, 50.0, 60.0]),
                (into((u, v), HEAD), HEAD.0, [230.0, 180.0, 140.0]),
            ] {
                if r < 1.0 {
                    let nz = (1.0 - r).sqrt();
                    let light = 0.35
                        + 0.65 * (nz * 0.8 + (centre.0 - u + centre.1 - v) * 1.5).clamp(0.0, 1.0);
                    rgb = colour.map(|c: f32| c * light);
                }
            }
            data.extend(rgb.map(|c| c.round().clamp(0.0, 255.0) as u8));
        }
    }
    Rgb::new(side, side, data)
}

/// The middle depths a network sees in four places of the generated
/// scene, from points seen at (`u`, `v`) at a depth: the figure, the sky
/// beside its head, the floor at the bottom and near the horizon (both
/// beside the figure).
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub figure: f32,
    pub sky: f32,
    pub near_floor: f32,
    pub far_floor: f32,
}

impl Seen {
    /// The middles of `points` (`u`, `v`, depth; those seen past the
    /// picture left out) in each place; `None` where a place has none.
    pub fn of(points: impl IntoIterator<Item = (f32, f32, f32)>) -> Option<Seen> {
        let mut places: [Vec<f32>; 4] = Default::default();
        for (u, v, d) in points {
            if !((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)) {
                continue;
            }
            let aside = (u - 0.5).abs() > 0.25;
            let at = match part(u, v) {
                Part::Figure => Some(0),
                Part::Sky if aside && v < 0.3 => Some(1),
                Part::Floor(_) if aside && v > 0.92 => Some(2),
                Part::Floor(_) if aside && v < 0.6 => Some(3),
                _ => None,
            };
            if let Some(at) = at {
                places[at].push(d);
            }
        }
        let [figure, sky, near_floor, far_floor] = places.map(|mut p| {
            p.sort_by(f32::total_cmp);
            p.get(p.len() / 2).copied()
        });
        Some(Seen {
            figure: figure?,
            sky: sky?,
            near_floor: near_floor?,
            far_floor: far_floor?,
        })
    }

    /// Whether they are in the scene's order: the figure and the floor at
    /// the bottom nearer than the floor near the horizon, the figure nearer
    /// than the sky. (Not the sky farther than the floor at the horizon: a
    /// flat gradient, UniDepth and InfiniSplat see it nearer.)
    pub fn ordered(&self) -> bool {
        self.figure < self.far_floor && self.near_floor < self.far_floor && self.figure < self.sky
    }
}

/// How an output compares with its reference.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    /// Pearson's correlation.
    pub correlation: f64,
    /// The largest and the mean absolute difference.
    pub max_abs: f64,
    pub mean_abs: f64,
    /// The same, over the reference's range (its 1st to 99th percentile).
    pub max_rel: f64,
    pub mean_rel: f64,
}

/// `ours` against `reference` (the same length).
pub fn stats(ours: &[f32], reference: &[f32]) -> Stats {
    assert_eq!(ours.len(), reference.len());
    let n = ours.len() as f64;
    let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let (ma, mb) = (mean(ours), mean(reference));
    let (mut sab, mut saa, mut sbb, mut max, mut sum) = (0.0, 0.0, 0.0, 0.0f64, 0.0);
    for (&a, &b) in ours.iter().zip(reference) {
        let (a, b) = (f64::from(a), f64::from(b));
        sab += (a - ma) * (b - mb);
        saa += (a - ma) * (a - ma);
        sbb += (b - mb) * (b - mb);
        max = max.max((a - b).abs());
        sum += (a - b).abs();
    }
    let mut sorted: Vec<f32> = reference.to_vec();
    sorted.sort_by(f32::total_cmp);
    let pick = |q: f64| f64::from(sorted[((sorted.len() - 1) as f64 * q) as usize]);
    let range = (pick(0.99) - pick(0.01)).max(1e-12);
    Stats {
        correlation: sab / (saa * sbb).sqrt().max(1e-30),
        max_abs: max,
        mean_abs: sum / n,
        max_rel: max / range,
        mean_rel: sum / n / range,
    }
}

/// `values` (`h × w`) averaged over blocks of `k × k` (the sides multiples
/// of `k`): a reference small enough to keep beside the tests.
pub fn pooled(values: &[f32], h: usize, w: usize, k: usize) -> Vec<f32> {
    let (ph, pw) = (h / k, w / k);
    let mut out = vec![0.0f32; ph * pw];
    for y in 0..ph * k {
        for x in 0..pw * k {
            out[(y / k) * pw + x / k] += values[y * w + x];
        }
    }
    let n = (k * k) as f32;
    out.iter_mut().for_each(|v| *v /= n);
    out
}
