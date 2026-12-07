//! What SHARP computes on the CPU around its networks: the picture resized
//! and its pyramid (the networks' input), the initial Gaussians from the
//! disparity (their depths, sizes and colours), the Gaussians composed from
//! those and the network's changes, and the Gaussians moved from the
//! network's normalised frame into the camera's.

use jodel_tensors::kernels::{par_chunks, threads};

use super::super::prep::Rgb;
use super::SIDE;

/// The Gaussians' grid's side (a Gaussian a 2 × 2 of the picture, two
/// layers of them).
pub const HALF: usize = SIDE / 2;
/// The Gaussians: two layers over the grid.
pub const COUNT: usize = 2 * HALF * HALF;
/// The changes' channels a grid point: the geometry's 3 and the texture's
/// 11, each for both layers (channel × 2 + layer), geometry first.
pub const DELTAS: usize = 28;

/// How SHARP takes disparities to depths, here and on the GPU (the feature
/// input's inverse depths, `stats.wgsl`'s `inverse_depth`): a disparity is
/// held to `DISPARITY_RANGE` before the disparity factor is divided by it;
/// the depths are scaled by one over the nearest plus `NEAREST_EPS`, and
/// held to `FARTHEST`.
pub(super) const DISPARITY_RANGE: (f32, f32) = (1e-4, 1e4);
pub(super) const NEAREST_EPS: f32 = 1e-6;
pub(super) const FARTHEST: f32 = 100.0;
/// The most a Gaussian's size may grow over its initial one.
const MOST_SCALE: f32 = 10.0;

/// `image` resized to 1536 × 1536 as PyTorch's bilinear interpolate with the
/// corners aligned does (its values over 255 first), three values in 0..1
/// a pixel.
pub fn resized(image: &Rgb) -> Vec<f32> {
    let (w, h) = (image.width, image.height);
    let taps = |n: usize| -> Vec<(usize, usize, f32, f32)> {
        let scale = (n - 1) as f32 / (SIDE - 1) as f32;
        (0..SIDE)
            .map(|o| {
                let real = scale * o as f32;
                let i = (real as usize).min(n - 1);
                let next = if i + 1 < n { i + 1 } else { i };
                let l1 = real - i as f32;
                (i, next, 1.0 - l1, l1)
            })
            .collect()
    };
    let (xs, ys) = (taps(w), taps(h));
    let at = |y: usize, x: usize, c: usize| f32::from(image.data[(y * w + x) * 3 + c]) / 255.0;
    let mut out = Vec::with_capacity(SIDE * SIDE * 3);
    for &(y0, y1, h0, h1) in &ys {
        for &(x0, x1, w0, w1) in &xs {
            for c in 0..3 {
                let top = w0 * at(y0, x0, c) + w1 * at(y0, x1, c);
                let bottom = w0 * at(y1, x0, c) + w1 * at(y1, x1, c);
                out.push(h0 * top + h1 * bottom);
            }
        }
    }
    out
}

/// `x` (`side × side` of three channels) shrunk by `k` (2 or 4) as
/// PyTorch's bilinear interpolate with that scale and the corners not
/// aligned: each output the mean of the two middle inputs of its `k × k`
/// along each axis.
pub(super) fn shrunk(x: &[f32], side: usize, k: usize) -> Vec<f32> {
    assert!(k == 2 || k == 4, "shrunk by 2 or 4, not {k}");
    let o = side / k;
    let first = k / 2 - 1;
    let half = 0.5f32;
    let mut out = Vec::with_capacity(o * o * 3);
    for y in 0..o {
        for xx in 0..o {
            for c in 0..3 {
                let at = |dy: usize, dx: usize| {
                    x[((k * y + first + dy) * side + k * xx + first + dx) * 3 + c]
                };
                let top = half * at(0, 0) + half * at(0, 1);
                let bottom = half * at(1, 0) + half * at(1, 1);
                out.push(half * top + half * bottom);
            }
        }
    }
    out
}

/// What the initialiser makes of the disparity: the two layers' base
/// disparities and sizes over the grid (layer-major), the picture's
/// colours there, and the scale that takes the network's normalised depths
/// back to the camera's.
#[derive(Clone, Debug, PartialEq)]
pub struct Initial {
    pub disparity: Vec<f32>,
    pub scales: Vec<f32>,
    /// Three a grid point (both layers start with the same).
    pub colours: Vec<f32>,
    pub global_scale: f32,
}

/// The initial Gaussians from `picture` (1536 × 1536 of three in 0..1) and
/// the network's two disparities a pixel (`disparity`, 1536 × 1536 × 2),
/// for the disparity factor `factor` (the focal length over the
/// picture's width).
pub fn initial(picture: &[f32], disparity: &[f32], factor: f32) -> Initial {
    assert_eq!(
        (picture.len(), disparity.len()),
        (SIDE * SIDE * 3, SIDE * SIDE * 2)
    );
    let (low, high) = DISPARITY_RANGE;
    let depth = |d: f32| factor / d.clamp(low, high);
    let nearest = disparity
        .iter()
        .map(|&d| depth(d))
        .fold(f32::INFINITY, f32::min);
    let depth_factor = 1.0 / (nearest + NEAREST_EPS);
    // The base disparity: the largest of each 2 × 2's (the nearest surface).
    let mut base = vec![0.0f32; COUNT];
    for layer in 0..2 {
        for y in 0..HALF {
            for x in 0..HALF {
                let mut most = f32::NEG_INFINITY;
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let d = disparity[((2 * y + dy) * SIDE + 2 * x + dx) * 2 + layer];
                    let rescaled = (depth(d) * depth_factor).min(FARTHEST);
                    most = most.max(1.0 / rescaled);
                }
                base[layer * HALF * HALF + y * HALF + x] = most;
            }
        }
    }
    // A Gaussian's initial size: its 2 × 2 pixels' width in normalised
    // device coordinates (2 / SIDE each) at unit disparity.
    let per_disparity = 4.0 / SIDE as f32;
    let scales = base.iter().map(|d| 1.0 / d * per_disparity).collect();
    let mut colours = Vec::with_capacity(HALF * HALF * 3);
    for y in 0..HALF {
        for x in 0..HALF {
            for c in 0..3 {
                let at = |dy: usize, dx: usize| picture[((2 * y + dy) * SIDE + 2 * x + dx) * 3 + c];
                colours.push((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4.0);
            }
        }
    }
    Initial {
        disparity: base,
        scales,
        colours,
        global_scale: 1.0 / depth_factor,
    }
}

/// Gaussians as the network leaves them (layer-major, the grid's rows top
/// to bottom): x and y in normalised device coordinates times the depth,
/// the depth (both scaled back by the initialiser's global scale), sizes,
/// quaternions (w, x, y, z; not of unit length), colours in linear light,
/// opacities.
#[derive(Clone, Debug, PartialEq)]
pub struct Ndc {
    pub means: Vec<[f32; 3]>,
    pub scales: Vec<[f32; 3]>,
    pub quaternions: Vec<[f32; 4]>,
    pub colours: Vec<[f32; 3]>,
    pub opacity: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn inverse_sigmoid(x: f32) -> f32 {
    (x / (1.0 - x)).ln()
}

/// PyTorch's softplus (linear past 20).
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// SHARP's inverse softplus, `x + ln(-expm1(-x))` (its argument at least
/// 1e-6).
fn inverse_softplus(x: f32) -> f32 {
    let x = x.max(1e-6);
    x + (-(-x).exp_m1()).ln()
}

/// sRGB to linear light, as SHARP's renderer takes colours.
fn linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The Gaussians composed from `initial` and the network's changes
/// (`deltas`, [`DELTAS`] a grid point).
pub fn ndc(initial: &Initial, deltas: &[f32]) -> Ndc {
    assert_eq!(deltas.len(), HALF * HALF * DELTAS);
    // The size's activation: MOST_SCALE · sigmoid(a·δ + b), 1 at δ = 0
    // (SHARP's scaled sigmoid with its least scale 0).
    let a = MOST_SCALE / (MOST_SCALE - 1.0);
    let b = inverse_sigmoid(1.0 / MOST_SCALE);
    let mut g = Ndc {
        means: Vec::with_capacity(COUNT),
        scales: Vec::with_capacity(COUNT),
        quaternions: Vec::with_capacity(COUNT),
        colours: Vec::with_capacity(COUNT),
        opacity: Vec::with_capacity(COUNT),
    };
    let gs = initial.global_scale;
    for layer in 0..2 {
        for y in 0..HALF {
            for x in 0..HALF {
                let pixel = y * HALF + x;
                let i = layer * HALF * HALF + pixel;
                let d = &deltas[pixel * DELTAS..(pixel + 1) * DELTAS];
                let geometry = |c: usize| d[c * 2 + layer];
                let texture = |c: usize| d[6 + c * 2 + layer];
                let ndc = |at: usize| 2.0 * (2 * at + 1) as f32 / SIDE as f32 - 1.0;
                let xx = ndc(x) + 0.001 * geometry(0);
                let yy = ndc(y) + 0.001 * geometry(1);
                let disparity = initial.disparity[i];
                let inverse_z = softplus(inverse_softplus(disparity) + 0.001 * geometry(2));
                let z = 1.0 / (inverse_z + 1e-3);
                g.means.push([gs * (z * xx), gs * (z * yy), gs * z]);
                let base = initial.scales[i] * disparity * z;
                g.scales.push(std::array::from_fn(|k| {
                    gs * (base * (MOST_SCALE * sigmoid(a * texture(k) + b)))
                }));
                g.quaternions
                    .push([1.0 + texture(3), texture(4), texture(5), texture(6)]);
                g.colours.push(std::array::from_fn(|k| {
                    let base = initial.colours[pixel * 3 + k].clamp(0.01, 0.99);
                    linear(sigmoid(inverse_sigmoid(base) + 0.1 * texture(7 + k)))
                }));
                g.opacity.push(sigmoid(texture(10)));
            }
        }
    }
    g
}

/// The eigenvalues of the symmetric `a`, largest first, and its unit
/// eigenvectors (the columns), by Jacobi's rotations.
fn eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        let diagonal = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if off <= 1e-32 * diagonal {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let (kp, kq) = (row[p], row[q]);
                row[p] = c * kp - s * kq;
                row[q] = s * kp + c * kq;
            }
            for k in 0..3 {
                let (pk, qk) = (a[p][k], a[q][k]);
                a[p][k] = c * pk - s * qk;
                a[q][k] = s * pk + c * qk;
            }
            for row in &mut v {
                let (kp, kq) = (row[p], row[q]);
                row[p] = c * kp - s * kq;
                row[q] = s * kp + c * kq;
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let values = order.map(|i| a[i][i]);
    let vectors = std::array::from_fn(|r| order.map(|i| v[r][i]));
    (values, vectors)
}

/// The rotation matrix's quaternion (w, x, y, z), w not negative.
fn quaternion(r: &[[f64; 3]; 3]) -> [f64; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            s / 4.0,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            s / 4.0,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            s / 4.0,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            s / 4.0,
        ]
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    q.map(|v| sign * v / n)
}

/// The rotation of the quaternion `q` (w, x, y, z; normalised first).
pub fn rotation(q: [f32; 4]) -> [[f64; 3]; 3] {
    let n = q.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| f64::from(v) / n.max(1e-300));
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// The covariance of a Gaussian of rotation `q` and standard deviations
/// `s`, its axes then scaled by `axes` (a diagonal transform).
pub fn covariance(q: [f32; 4], s: [f32; 3], axes: [f64; 3]) -> [[f64; 3]; 3] {
    let r = rotation(q);
    let s2 = s.map(|v| f64::from(v) * f64::from(v));
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            axes[i] * axes[j] * (0..3).map(|k| r[i][k] * s2[k] * r[j][k]).sum::<f64>()
        })
    })
}

/// A Gaussian of covariance `cov` as a rotation (w, x, y, z) and standard
/// deviations along its axes (largest first).
fn decompose(cov: [[f64; 3]; 3]) -> ([f32; 4], [f32; 3]) {
    let (values, mut v) = eigen(cov);
    let det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1])
        - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
        + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    if det < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }
    let q = quaternion(&v);
    (
        q.map(|x| x as f32),
        values.map(|x| x.max(0.0).sqrt() as f32),
    )
}

/// The axes' scales of the move from the network's frame into the
/// camera's for a `width × height` picture of focal length `focal`
/// (pixels): x and y in normalised device coordinates times the depth back
/// to the camera's x and y.
pub fn axes((width, height): (usize, usize), focal: f64) -> [f64; 3] {
    let side = SIDE as f64;
    let ndc = 2.0 / side;
    [
        1.0 / (ndc * focal * side / width as f64),
        1.0 / (ndc * focal * side / height as f64),
        1.0,
    ]
}

/// The camera-frame Gaussians of `g` for a `width × height` picture of
/// focal length `focal`: the means scaled, each covariance scaled and
/// taken apart again into a rotation and sizes (on the threads a network
/// beside playback takes).
pub fn unproject(g: Ndc, (width, height): (usize, usize), focal: f64) -> super::SharpGaussians {
    const CHUNK: usize = 16 * 1024;
    let axes = axes((width, height), focal);
    let mut taken = vec![([0.0f32; 4], [0.0f32; 3]); g.means.len()];
    par_chunks(&mut taken, CHUNK, threads(), |c, piece| {
        for (k, out) in piece.iter_mut().enumerate() {
            let i = c * CHUNK + k;
            *out = decompose(covariance(g.quaternions[i], g.scales[i], axes));
        }
    });
    let (rotations, scales) = taken.into_iter().unzip();
    let means = g
        .means
        .iter()
        .map(|m| [m[0] * axes[0] as f32, m[1] * axes[1] as f32, m[2]])
        .collect();
    super::SharpGaussians {
        width,
        height,
        fx: focal as f32,
        fy: focal as f32,
        cx: width as f32 / 2.0,
        cy: height as f32 / 2.0,
        means,
        opacity: g.opacity,
        scales,
        rotations,
        colours: g.colours,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_covariance_taken_apart_is_put_back_together() {
        let q = [0.9f32, 0.2, -0.3, 0.25];
        let s = [0.02f32, 0.5, 0.1];
        let axes = [0.7, 1.3, 1.0];
        let cov = covariance(q, s, axes);
        let (r, sizes) = decompose(cov);
        assert!(sizes[0] >= sizes[1] && sizes[1] >= sizes[2]);
        let back = covariance(r, sizes, [1.0; 3]);
        for i in 0..3 {
            for j in 0..3 {
                assert!((back[i][j] - cov[i][j]).abs() < 1e-6, "{back:?} {cov:?}");
            }
        }
        let n: f32 = r.iter().map(|v| v * v).sum();
        assert!((n - 1.0).abs() < 1e-6 && r[0] >= 0.0);
    }

    #[test]
    fn halving_averages_and_quartering_takes_the_middle_two() {
        let side = 8;
        let x: Vec<f32> = (0..side * side * 3).map(|i| (i / 3) as f32).collect();
        let half = shrunk(&x, side, 2);
        // Pixel (0, 0): the mean of 0, 1, 8, 9.
        assert_eq!(half[0], 4.5);
        let quarter = shrunk(&x, side, 4);
        // Pixel (0, 1): rows 1, 2 and columns 5, 6.
        assert_eq!(quarter[3], (13.0 + 14.0 + 21.0 + 22.0) / 4.0);
    }

    #[test]
    fn a_resized_picture_keeps_its_corners() {
        let image = Rgb::new(2, 2, vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
        let r = resized(&image);
        assert_eq!(&r[..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&r[(SIDE - 1) * 3..SIDE * 3], &[1.0, 0.0, 0.0]);
        let last = (SIDE * SIDE - 1) * 3;
        assert_eq!(&r[last..], &[0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_change_of_nothing_leaves_the_initial_gaussians() {
        let initial = Initial {
            disparity: vec![0.5; COUNT],
            scales: vec![0.01; COUNT],
            colours: vec![0.5; HALF * HALF * 3],
            global_scale: 2.0,
        };
        let g = ndc(&initial, &vec![0.0; HALF * HALF * DELTAS]);
        // Depth 1 / (0.5 + 0.001), times the global scale.
        assert!(
            (g.means[0][2] - 2.0 / 0.501).abs() < 1e-4,
            "{:?}",
            g.means[0]
        );
        assert_eq!(g.opacity[0], 0.5);
        assert_eq!(g.quaternions[0], [1.0, 0.0, 0.0, 0.0]);
        // The size: base · disparity · depth · 1, scaled.
        let want = 2.0 * 0.01 * 0.5 / 0.501;
        assert!((g.scales[0][0] - want).abs() < 1e-6, "{:?}", g.scales[0]);
        assert!((g.colours[0][0] - linear(0.5)).abs() < 1e-6);
    }
}
