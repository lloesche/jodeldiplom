//! What UniDepth computes on the CPU around its network: PyTorch's
//! antialiased bilinear resizing (its input, its rays, its outputs), a
//! camera's rays and their real spherical harmonics, and the sine
//! positions of its decoder's tokens.

/// A pinhole camera in pixels: focal lengths and principal point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

/// One output pixel's taps along a side: the first input pixel and the
/// weights from there.
struct Taps {
    first: usize,
    weights: Vec<f32>,
}

/// PyTorch's taps for resizing `n_in` to `n_out` (bilinear, the corners not
/// aligned, antialiased: the triangle widened by the scale when shrinking).
fn taps(n_in: usize, n_out: usize) -> Vec<Taps> {
    let scale = n_in as f32 / n_out as f32;
    let (support, inv) = if scale >= 1.0 {
        (scale, 1.0 / scale)
    } else {
        (1.0, 1.0)
    };
    (0..n_out)
        .map(|i| {
            let center = scale * (i as f32 + 0.5);
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let last = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
            let mut weights: Vec<f32> = (first..last)
                .map(|j| {
                    let x = (j as f32 - center + 0.5) * inv;
                    (1.0 - x.abs()).max(0.0)
                })
                .collect();
            let total: f32 = weights.iter().sum();
            if total != 0.0 {
                for w in &mut weights {
                    *w /= total;
                }
            }
            Taps { first, weights }
        })
        .collect()
}

/// `src` (`h × w` pixels of `c` channels side by side) resized to
/// `oh × ow` as PyTorch's `interpolate(mode="bilinear", antialias=True)`:
/// along rows first, then columns.
pub fn resize_aa(
    src: &[f32],
    c: usize,
    (h, w): (usize, usize),
    (oh, ow): (usize, usize),
) -> Vec<f32> {
    assert_eq!(src.len(), h * w * c);
    let tx = taps(w, ow);
    let mut wide = vec![0.0f32; h * ow * c];
    for y in 0..h {
        for (x, t) in tx.iter().enumerate() {
            for ch in 0..c {
                let mut sum = 0.0f32;
                for (j, wt) in t.weights.iter().enumerate() {
                    sum += wt * src[(y * w + t.first + j) * c + ch];
                }
                wide[(y * ow + x) * c + ch] = sum;
            }
        }
    }
    let ty = taps(h, oh);
    let mut out = vec![0.0f32; oh * ow * c];
    for (y, t) in ty.iter().enumerate() {
        for x in 0..ow {
            for ch in 0..c {
                let mut sum = 0.0f32;
                for (j, wt) in t.weights.iter().enumerate() {
                    sum += wt * wide[((t.first + j) * ow + x) * c + ch];
                }
                out[(y * ow + x) * c + ch] = sum;
            }
        }
    }
    out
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

/// DETR's sine positions of an `h × w` grid, `2 · half` channels a token:
/// the row's (its sines and cosines interleaved) and then the column's,
/// each position normalised to (0, 2π].
pub fn sine_positions((h, w): (usize, usize), half: usize) -> Vec<f32> {
    let tau = std::f32::consts::TAU;
    let dims: Vec<f32> = (0..half)
        .map(|i| 10000f32.powf((2 * (i / 2)) as f32 / half as f32))
        .collect();
    let line = |at: usize, n: usize| -> Vec<f32> {
        let e = (at + 1) as f32 / (n as f32 + 1e-6) * tau;
        dims.iter()
            .enumerate()
            .map(|(i, d)| {
                let v = e / d;
                if i % 2 == 0 {
                    v.sin()
                } else {
                    v.cos()
                }
            })
            .collect()
    };
    let mut out = Vec::with_capacity(h * w * 2 * half);
    for y in 0..h {
        let row = line(y, h);
        for x in 0..w {
            out.extend_from_slice(&row);
            out.extend(line(x, w));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizing_keeps_a_flat_picture_and_averages_when_shrinking() {
        let flat = vec![0.25f32; 6 * 8 * 2];
        for v in resize_aa(&flat, 2, (6, 8), (3, 5)) {
            assert!((v - 0.25).abs() < 1e-6);
        }
        // Halving: each output the mean of a triangle over four inputs
        // (weights 1, 3, 3, 1 over 8).
        let line: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let half = resize_aa(&line, 1, (1, 8), (1, 4));
        // The first: inputs 0..3 with weights 3/7, 3/7, 1/7 after the edge.
        assert!((half[1] - (1.0 + 3.0 * 2.0 + 3.0 * 3.0 + 4.0) / 8.0).abs() < 1e-5);
        assert!((half[0] - (3.0 * 0.0 + 3.0 * 1.0 + 2.0) / 7.0).abs() < 1e-5);
        // Growing: plain bilinear, the edges held.
        let grown = resize_aa(&[0.0, 1.0], 1, (1, 2), (1, 4));
        assert_eq!(grown, vec![0.0, 0.25, 0.75, 1.0]);
    }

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

    #[test]
    fn sine_positions_start_with_the_row() {
        let p = sine_positions((2, 3), 4);
        assert_eq!(p.len(), 2 * 3 * 8);
        let tau = std::f32::consts::TAU;
        // Token (1, 2): the row's first sine at 2/2·2π, the column's at 3/3·2π.
        let t = &p[(3 + 2) * 8..(3 + 3) * 8];
        assert!((t[0] - (2.0 / (2.0 + 1e-6) * tau).sin()).abs() < 1e-5);
        assert!((t[1] - (2.0 / (2.0 + 1e-6) * tau).cos()).abs() < 1e-5);
        assert!((t[4] - (3.0 / (3.0 + 1e-6) * tau).sin()).abs() < 1e-5);
        // The third pair's frequency: 10000^(2/4).
        assert!((t[6] - (3.0 / (3.0 + 1e-6) * tau / 100.0).sin()).abs() < 1e-5);
    }
}
