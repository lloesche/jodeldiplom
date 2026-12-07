//! What UniDepth computes on the CPU around its network: a camera's rays
//! and their real spherical harmonics.

use super::prep::resize_aa;

/// A pinhole camera in pixels: focal lengths and principal point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

/// Each pixel's ray of `camera` over `h × w` (through the pixel's centre),
/// unit length, as three values side by side.
pub fn rays(camera: &Camera, (h, w): (usize, usize)) -> Vec<f32> {
    let mut out = Vec::with_capacity(h * w * 3);
    for y in 0..h {
        for x in 0..w {
            let rx = (x as f32 + 0.5) / camera.fx - camera.cx / camera.fx;
            let ry = (y as f32 + 0.5) / camera.fy - camera.cy / camera.fy;
            out.extend(unit([rx, ry, 1.0]));
        }
    }
    out
}

/// `v` at unit length (PyTorch's `normalize`: at least 1e-12 divided by).
fn unit(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

/// The real spherical harmonics up to degree `DEGREE` of unit vectors.
pub const DEGREE: usize = 8;
/// Their count.
pub const HARMONICS: usize = (DEGREE + 1) * (DEGREE + 1);

/// The harmonics' factors: for each degree n and order m ≥ 0, the
/// polynomial in z that is the m-th derivative of the Legendre polynomial
/// P_n (its coefficients, lowest first) times the normalisation (√2 for
/// m > 0) and the Condon–Shortley sign.
struct Harmonics {
    terms: Vec<Vec<Vec<f64>>>,
}

impl Harmonics {
    fn new() -> Harmonics {
        // Legendre polynomials by Bonnet's recursion.
        let mut p: Vec<Vec<f64>> = vec![vec![1.0], vec![0.0, 1.0]];
        for n in 1..DEGREE {
            let mut next = vec![0.0; n + 2];
            for (i, &c) in p[n].iter().enumerate() {
                next[i + 1] += (2 * n + 1) as f64 * c / (n + 1) as f64;
            }
            for (i, &c) in p[n - 1].iter().enumerate() {
                next[i] -= n as f64 * c / (n + 1) as f64;
            }
            p.push(next);
        }
        let fact = |k: usize| (1..=k).map(|v| v as f64).product::<f64>();
        let terms = (0..=DEGREE)
            .map(|n| {
                let mut poly = p[n].clone();
                (0..=n)
                    .map(|m| {
                        if m > 0 {
                            poly = (1..poly.len()).map(|i| i as f64 * poly[i]).collect();
                        }
                        let k = ((2 * n + 1) as f64 / (4.0 * std::f64::consts::PI) * fact(n - m)
                            / fact(n + m))
                        .sqrt();
                        let factor = if m == 0 {
                            k
                        } else {
                            let sign = if m % 2 == 1 { -1.0 } else { 1.0 };
                            sign * k * std::f64::consts::SQRT_2
                        };
                        poly.iter().map(|c| c * factor).collect()
                    })
                    .collect()
            })
            .collect();
        Harmonics { terms }
    }

    /// The harmonics of the unit vector `v` into `out` (Y_n^m at
    /// n(n + 1) + m; the negative orders take the sine part of
    /// (x + iy)^|m|, the positive ones its cosine part).
    fn of(&self, v: [f32; 3], out: &mut [f32]) {
        let [x, y, z] = v.map(f64::from);
        // (x + iy)^m, m = 0..=DEGREE.
        let mut re = [1.0f64; DEGREE + 1];
        let mut im = [0.0f64; DEGREE + 1];
        for m in 1..=DEGREE {
            re[m] = re[m - 1] * x - im[m - 1] * y;
            im[m] = re[m - 1] * y + im[m - 1] * x;
        }
        for (n, orders) in self.terms.iter().enumerate() {
            for (m, poly) in orders.iter().enumerate() {
                let q = poly.iter().rev().fold(0.0, |acc, c| acc * z + c);
                out[n * (n + 1) + m] = (q * re[m]) as f32;
                if m > 0 {
                    out[n * (n + 1) - m] = (q * im[m]) as f32;
                }
            }
        }
    }
}

/// The rays `rays` (`h × w` of three) resized to `oh × ow` (antialiased),
/// at unit length again, and their [`HARMONICS`] harmonics each.
pub fn ray_harmonics(rays: &[f32], (h, w): (usize, usize), (oh, ow): (usize, usize)) -> Vec<f32> {
    let small = resize_aa(rays, 3, (h, w), (oh, ow));
    let harmonics = Harmonics::new();
    let mut out = vec![0.0f32; oh * ow * HARMONICS];
    for (v, o) in small
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<HARMONICS>().0.iter_mut())
    {
        harmonics.of(unit(*v), o);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonics_match_the_closed_forms() {
        let h = Harmonics::new();
        let v = unit([0.3, -0.5, 0.8]);
        let (x, y, z) = (v[0], v[1], v[2]);
        let mut out = vec![0.0f32; HARMONICS];
        h.of(v, &mut out);
        let closed = [
            0.282_094_8,
            -0.488_602_5 * y,
            0.488_602_5 * z,
            -0.488_602_5 * x,
            1.092_548_4 * x * y,
            -1.092_548_4 * y * z,
            0.946_174_7 * z * z - 0.315_391_57,
            -1.092_548_4 * x * z,
            0.546_274_2 * (x * x - y * y),
            -0.590_043_6 * y * (3.0 * x * x - y * y),
            2.890_611_4 * x * y * z,
            0.304_697_2 * y * (1.5 - 7.5 * z * z),
            1.243_921 * z * (1.5 * z * z - 0.5) - 0.497_568_44 * z,
            0.304_697_2 * x * (1.5 - 7.5 * z * z),
        ];
        for (i, c) in closed.iter().enumerate() {
            assert!((out[i] - c).abs() < 1e-5, "{i}: {} against {c}", out[i]);
        }
        // Degree 8 from the generated reference (x, y, z as above).
        for (i, r) in REFERENCE_8 {
            assert!((out[i] - r).abs() < 1e-4, "{i}: {} against {r}", out[i]);
        }
    }

    /// Some degree-7 and degree-8 harmonics of (0.3, -0.5, 0.8) normalised,
    /// from the generated closed forms the model was trained with.
    const REFERENCE_8: [(usize, f32); 9] = [
        (49, 0.013_937_84),
        (55, -0.386_083_8),
        (64, -0.009_771_621),
        (66, 0.019_700_69),
        (70, 0.084_907_78),
        (72, -0.067_527_12),
        (75, 0.540_603_7),
        (78, 0.194_539_3),
        (80, -0.004_005_631),
    ];
}
