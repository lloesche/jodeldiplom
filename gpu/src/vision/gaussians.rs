//! 3D Gaussians in a picture's camera, as the networks that make a whole
//! scene of them give them back (SHARP, InfiniSplat: [`CameraGaussians`]),
//! and the arithmetic of their shapes they share: a covariance from a
//! rotation and sizes, carried through a linear map, and taken apart
//! again.

use jodel_tensors::kernels::{par_chunks, threads};

/// Gaussians in a picture's camera: centres in its frame (x right, y
/// down, z forward), each one's sizes along its axes and their rotation,
/// colour and opacity.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraGaussians {
    /// The picture's width the camera is for (pixels).
    pub width: usize,
    /// The picture's height the camera is for (pixels).
    pub height: usize,
    /// The camera's horizontal focal length (pixels of that picture).
    pub fx: f32,
    /// The camera's vertical focal length (pixels).
    pub fy: f32,
    /// The principal point's x (pixels from the left edge).
    pub cx: f32,
    /// The principal point's y (pixels from the top edge).
    pub cy: f32,
    /// Centres in the camera's frame, in the network's units (about
    /// metres).
    pub means: Vec<[f32; 3]>,
    /// 0..1.
    pub opacity: Vec<f32>,
    /// Standard deviations along the Gaussian's axes, largest first.
    pub scales: Vec<[f32; 3]>,
    /// Unit quaternions (w, x, y, z), w not negative.
    pub rotations: Vec<[f32; 4]>,
    /// Linear light, 0..1.
    pub colours: Vec<[f32; 3]>,
}

impl CameraGaussians {
    /// Their camera, as the rest of the vision code takes one.
    pub fn camera(&self) -> super::camera::Camera {
        super::camera::Camera {
            fx: self.fx,
            fy: self.fy,
            cx: self.cx,
            cy: self.cy,
        }
    }
}

/// The logistic function.
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The logistic function's inverse.
pub(crate) fn inverse_sigmoid(x: f32) -> f32 {
    (x / (1.0 - x)).ln()
}

/// PyTorch's softplus (linear past 20).
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Softplus's inverse, `x + ln(-expm1(-x))` (its argument at least 1e-6).
pub(crate) fn inverse_softplus(x: f32) -> f32 {
    let x = x.max(1e-6);
    x + (-(-x).exp_m1()).ln()
}

/// sRGB to linear light.
pub(crate) fn linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// A 3 × 3 matrix, rows first.
pub type Matrix = [[f64; 3]; 3];

/// The rotation of the quaternion `q` (w, x, y, z; normalised first).
pub fn rotation(q: [f32; 4]) -> Matrix {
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
/// `s`, carried through the linear map `m` (`m · Σ · mᵀ`).
pub fn covariance(q: [f32; 4], s: [f32; 3], m: &Matrix) -> Matrix {
    let r = rotation(q);
    // m · r, each column scaled by its size.
    let a: Matrix = std::array::from_fn(|i| {
        std::array::from_fn(|k| (0..3).map(|j| m[i][j] * r[j][k]).sum::<f64>() * f64::from(s[k]))
    });
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * a[j][k]).sum()))
}

/// The diagonal matrix of `d`.
pub fn diagonal(d: [f64; 3]) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] } else { 0.0 }))
}

/// The eigenvalues of the symmetric `a`, largest first, and its unit
/// eigenvectors (the columns), by Jacobi's rotations.
fn eigen(mut a: Matrix) -> ([f64; 3], Matrix) {
    let mut v = diagonal([1.0; 3]);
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
fn quaternion(r: &Matrix) -> [f64; 4] {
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

/// A Gaussian of covariance `cov` as a rotation (w, x, y, z) and standard
/// deviations along its axes (largest first).
pub fn decompose(cov: Matrix) -> ([f32; 4], [f32; 3]) {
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

/// Each Gaussian of `rotations` (not of unit length) and sizes `scales`
/// carried through `m` and taken apart again into a rotation and sizes,
/// on the threads a network beside playback takes.
pub fn carried(
    rotations: &[[f32; 4]],
    scales: &[[f32; 3]],
    m: &Matrix,
) -> (Vec<[f32; 4]>, Vec<[f32; 3]>) {
    const CHUNK: usize = 16 * 1024;
    let mut taken = vec![([0.0f32; 4], [0.0f32; 3]); rotations.len()];
    par_chunks(&mut taken, CHUNK, threads(), |c, piece| {
        for (k, out) in piece.iter_mut().enumerate() {
            let i = c * CHUNK + k;
            *out = decompose(covariance(rotations[i], scales[i], m));
        }
    });
    taken.into_iter().unzip()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_covariance_taken_apart_is_put_back_together() {
        let q = [0.9f32, 0.2, -0.3, 0.25];
        let s = [0.02f32, 0.5, 0.1];
        let m = [[0.7, 0.0, 0.01], [0.0, 1.3, -0.02], [0.0, 0.0, 1.0]];
        let cov = covariance(q, s, &m);
        let (r, sizes) = decompose(cov);
        assert!(sizes[0] >= sizes[1] && sizes[1] >= sizes[2]);
        let back = covariance(r, sizes, &diagonal([1.0; 3]));
        for i in 0..3 {
            for j in 0..3 {
                assert!((back[i][j] - cov[i][j]).abs() < 1e-6, "{back:?} {cov:?}");
            }
        }
        let n: f32 = r.iter().map(|v| v * v).sum();
        assert!((n - 1.0).abs() < 1e-6 && r[0] >= 0.0);
    }

    #[test]
    fn carried_through_a_diagonal_the_sizes_scale() {
        let (r, s) = carried(
            &[[1.0, 0.0, 0.0, 0.0]],
            &[[0.1, 0.2, 0.3]],
            &diagonal([2.0, 1.0, 1.0]),
        );
        let mut sizes = s[0];
        sizes.sort_by(|a, b| b.total_cmp(a));
        assert!(
            (sizes[0] - 0.3).abs() < 1e-6 && (sizes[1] - 0.2).abs() < 1e-6,
            "{s:?} {r:?}"
        );
    }
}
