//! InfiniSplat's steps on the CPU around its networks, as its authors'
//! code takes them: the picture resized as PIL does and its camera scaled
//! with it, Depth Pro's input and its inverse depth back to a metric
//! depth, the points' initial Gaussians and their changes (in the
//! network's normalised depth), and the move into the camera's frame.

use super::super::gaussians::{
    carried, inverse_sigmoid, inverse_softplus, linear, sigmoid, softplus, CameraGaussians, Matrix,
};
use super::super::prep::Rgb;
use super::features::DELTAS;
use super::surface::{Intrinsics, Kind, Points};
use super::{HEIGHT, WIDTH};
use crate::vision::depth_pro::SIDE;
use jodel_tensors::kernels::{par_chunks, threads};

/// PIL's bilinear filter weights: its fixed point's fraction bits.
const PRECISION_BITS: u32 = 22;

/// PIL's bilinear resampling along one axis, `ins` values to `outs`: each
/// output's first input and its weights, in fixed point (the triangle
/// filter widened by the scale when shrinking, normalised, rounded).
fn pil_weights(ins: usize, outs: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = ins as f64 / outs as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    (0..outs)
        .map(|o| {
            let centre = (o as f64 + 0.5) * scale;
            let first = ((centre - support + 0.5) as isize).max(0) as usize;
            let end = ((centre + support + 0.5) as usize).min(ins);
            let raw: Vec<f64> = (first..end)
                .map(|i| {
                    let x = (i as f64 - centre + 0.5) / filter_scale;
                    (1.0 - x.abs()).max(0.0)
                })
                .collect();
            let total: f64 = raw.iter().sum();
            let one = f64::from(1u32 << PRECISION_BITS);
            let fixed = raw
                .iter()
                .map(|&w| {
                    let w = if total != 0.0 { w / total } else { w };
                    if w < 0.0 {
                        (-0.5 + w * one) as i32
                    } else {
                        (0.5 + w * one) as i32
                    }
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

/// One of PIL's passes: `lines` lines of `ins` values `step` apart (each
/// line's start `line_step` after the last's; three channels a value),
/// resampled by `weights` into `out` (likewise with `out_step`).
fn pil_pass(
    data: &[u8],
    (lines, line_step, step): (usize, usize, usize),
    weights: &[(usize, Vec<i32>)],
    (out_line_step, out_step): (usize, usize),
) -> Vec<u8> {
    let len = (lines - 1) * out_line_step + (weights.len() - 1) * out_step + 3;
    let mut out = vec![0u8; len];
    for line in 0..lines {
        for (o, (first, w)) in weights.iter().enumerate() {
            for c in 0..3 {
                let mut sum: i32 = 1 << (PRECISION_BITS - 1);
                for (k, &wk) in w.iter().enumerate() {
                    sum += i32::from(data[line * line_step + (first + k) * step + c]) * wk;
                }
                out[line * out_line_step + o * out_step + c] =
                    (sum >> PRECISION_BITS).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// `image` resized to `WIDTH × HEIGHT` as PIL's bilinear filter does it
/// (rows first, each pass rounded to bytes), then in 0..1.
pub fn resized(image: &Rgb) -> Vec<f32> {
    let (w, h) = (image.width, image.height);
    let across = pil_weights(w, WIDTH);
    let rows = pil_pass(&image.data, (h, w * 3, 3), &across, (WIDTH * 3, 3));
    let down = pil_weights(h, HEIGHT);
    let out = pil_pass(&rows, (WIDTH, 3, WIDTH * 3), &down, (3, WIDTH * 3));
    out.into_iter().map(|v| f32::from(v) / 255.0).collect()
}

/// The camera of a picture `width × height` with a horizontal field of
/// view of `fov_degrees` (square pixels, the principal point in the
/// middle), and the same camera scaled to `WIDTH × HEIGHT`.
pub fn cameras((width, height): (usize, usize), fov_degrees: f32) -> (Intrinsics, Intrinsics) {
    let f = 0.5 * width as f64 / (f64::from(fov_degrees).to_radians() / 2.0).tan();
    let original = Intrinsics {
        fx: f as f32,
        fy: f as f32,
        cx: (width as f32 - 1.0) / 2.0,
        cy: (height as f32 - 1.0) / 2.0,
    };
    let (sx, sy) = (WIDTH as f32 / width as f32, HEIGHT as f32 / height as f32);
    let scaled = Intrinsics {
        fx: original.fx * sx,
        fy: original.fy * sy,
        cx: original.cx * sx,
        cy: original.cy * sy,
    };
    (original, scaled)
}

/// Where output `o` of `outs` reads from `ins` in PyTorch's bilinear
/// interpolate with the corners not aligned: its two inputs and the
/// second's weight.
fn source(o: usize, ins: usize, outs: usize) -> (usize, usize, f32) {
    let scale = ins as f32 / outs as f32;
    let at = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
    let first = (at as usize).min(ins - 1);
    let second = (first + 1).min(ins - 1);
    (first, second, at - first as f32)
}

/// `rows` rows of `c` channels each `width` wide resized to `outs` rows
/// (the width kept), as PyTorch's bilinear interpolate with the corners
/// not aligned.
fn rows_resized(x: &[f32], (rows, width, c): (usize, usize, usize), outs: usize) -> Vec<f32> {
    let line = width * c;
    let mut out = Vec::with_capacity(outs * line);
    for o in 0..outs {
        let (a, b, t) = source(o, rows, outs);
        let (ra, rb) = (&x[a * line..(a + 1) * line], &x[b * line..(b + 1) * line]);
        out.extend(ra.iter().zip(rb).map(|(&u, &v)| (1.0 - t) * u + t * v));
    }
    out
}

/// Depth Pro's picture (`SIDE × SIDE × 3` in 0..1) of the picture
/// (`WIDTH × HEIGHT × 3`, as [`resized`] makes it).
pub fn depth_picture(picture: &[f32]) -> Vec<f32> {
    assert_eq!((WIDTH, picture.len()), (SIDE, HEIGHT * WIDTH * 3));
    rows_resized(picture, (HEIGHT, WIDTH, 3), SIDE)
}

/// The metric depth (`WIDTH × HEIGHT`) of Depth Pro's canonical inverse
/// depth (`SIDE × SIDE`) for the camera's horizontal focal length `fx`
/// (pixels of `WIDTH`): scaled by the width over it, back to the
/// picture's size, held to 200 at most.
pub fn depth(canonical: &[f32], fx: f32) -> Vec<f32> {
    assert_eq!(canonical.len(), SIDE * SIDE);
    let factor = WIDTH as f32 / fx;
    let inverse: Vec<f32> = canonical.iter().map(|&v| v * factor).collect();
    rows_resized(&inverse, (SIDE, SIDE, 1), HEIGHT)
        .into_iter()
        .map(|v| 1.0 / v.max(5e-3))
        .collect()
}

/// The decoder's numbers: the changes' factors, the sizes' range, the
/// starting opacity and the colours' and opacities' clamps, the
/// normalised depth's nearest and its largest.
const DELTA_XY: f32 = 0.001;
const DELTA_Z: f32 = 0.001;
const DELTA_COLOUR: f32 = 0.1;
const SCALE_MAX: f32 = 4.0;
const OPACITY: f32 = 0.5;
const CLAMP: (f32, f32) = (0.01, 0.99);
const NEAREST: f32 = 1.0;
const FARTHEST: f32 = 100.0;

/// Gaussians in normalised device coordinates (x, y in -1..1 over the
/// picture, times their depth): centres, sizes, rotations (not of unit
/// length), linear colours and opacities.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ndc {
    pub means: Vec<[f32; 3]>,
    pub scales: Vec<[f32; 3]>,
    pub quaternions: Vec<[f32; 4]>,
    pub colours: Vec<[f32; 3]>,
    pub opacity: Vec<f32>,
}

/// The Gaussians at `points` (their depths `depths` and colours `rgb`
/// sampled there) changed by the head's `deltas` (14 a point), seen by the
/// camera `k` (of `WIDTH × HEIGHT`): the depths normalised so the nearest
/// is 1, the Gaussians made there and scaled back.
pub fn ndc(points: &Points, (depths, rgb): (&[f32], &[f32]), deltas: &[f32], k: Intrinsics) -> Ndc {
    let n = points.len();
    assert_eq!(
        (depths.len(), rgb.len(), deltas.len()),
        (n, 3 * n, DELTAS * n)
    );
    let nearest = depths.iter().copied().fold(f32::INFINITY, f32::min);
    let factor = NEAREST / (nearest + 1e-6);
    let global = 1.0 / factor;
    let pixel = 2.0 / ((HEIGHT * WIDTH) as f64).sqrt() as f32;
    let metric = ((2.0 * k.fx / WIDTH as f32) * (2.0 * k.fy / HEIGHT as f32)).sqrt();
    // The sizes' activation: from 0 to 4 times the base, 1 at no change.
    let (a, b) = (
        SCALE_MAX / (SCALE_MAX - 1.0),
        inverse_sigmoid(1.0 / SCALE_MAX),
    );
    // A point's Gaussian: its centre, sizes, rotation, colour and opacity.
    type One = ([f32; 3], [f32; 3], [f32; 4], [f32; 3], f32);
    let one = |i: usize| -> One {
        let d = &deltas[i * DELTAS..(i + 1) * DELTAS];
        let depth = (depths[i] * factor).min(FARTHEST);
        let [y, x] = points.yx[i];
        let inverse = 1.0 / depth.max(1e-3);
        let base = match points.kind[i] {
            Kind::Vertex => depth * pixel,
            Kind::Face => points.area[i].max(1e-12).sqrt() * factor * metric,
        };
        let (xx, yy) = (x + DELTA_XY * d[0], y + DELTA_XY * d[1]);
        let predicted = softplus(inverse_softplus(inverse) + DELTA_Z * d[2]);
        let zz = 1.0 / (predicted + 1e-3);
        let base = base * inverse * (1.0 / predicted.max(1e-6));
        let size = |k: usize| base * (SCALE_MAX * sigmoid(a * d[3 + k] + b)) * global;
        let colour = |c: usize| {
            let start = rgb[3 * i + c].clamp(CLAMP.0, CLAMP.1);
            linear(sigmoid(inverse_sigmoid(start) + DELTA_COLOUR * d[10 + c]))
        };
        (
            [zz * xx * global, zz * yy * global, zz * global],
            [size(0), size(1), size(2)],
            [1.0 + d[6], d[7], d[8], d[9]],
            [colour(0), colour(1), colour(2)],
            sigmoid(inverse_sigmoid(OPACITY) + d[13]),
        )
    };
    // The points apart from each other, on every core.
    const CHUNK: usize = 16 * 1024;
    let mut all: Vec<One> = vec![Default::default(); n];
    par_chunks(&mut all, CHUNK, threads(), |c, piece| {
        for (k, g) in piece.iter_mut().enumerate() {
            *g = one(c * CHUNK + k);
        }
    });
    let mut out = Ndc::default();
    for (mean, scale, quaternion, colour, opacity) in all {
        out.means.push(mean);
        out.scales.push(scale);
        out.quaternions.push(quaternion);
        out.colours.push(colour);
        out.opacity.push(opacity);
    }
    out
}

/// The map from normalised device coordinates to the camera `k`'s frame
/// (of `WIDTH × HEIGHT`): the inverse of the pixels' scaling to -1..1
/// after the camera.
fn unprojection(k: Intrinsics) -> Matrix {
    let (w, h) = (WIDTH as f64, HEIGHT as f64);
    let (fx, fy) = (f64::from(k.fx), f64::from(k.fy));
    let (cx, cy) = (f64::from(k.cx), f64::from(k.cy));
    [
        [w / (2.0 * fx), 0.0, -(2.0 * cx / w - 1.0) * w / (2.0 * fx)],
        [0.0, h / (2.0 * fy), -(2.0 * cy / h - 1.0) * h / (2.0 * fy)],
        [0.0, 0.0, 1.0],
    ]
}

/// `g` in the frame of the camera `k` (of `WIDTH × HEIGHT`), told as the
/// camera `seen` of the picture (`width × height`) they were made of.
pub fn unproject(
    g: Ndc,
    k: Intrinsics,
    ((width, height), seen): ((usize, usize), Intrinsics),
) -> CameraGaussians {
    let m = unprojection(k);
    let means = g
        .means
        .iter()
        .map(|p| {
            std::array::from_fn(|r| (0..3).map(|c| m[r][c] * f64::from(p[c])).sum::<f64>() as f32)
        })
        .collect();
    let (rotations, scales) = carried(&g.quaternions, &g.scales, &m);
    CameraGaussians {
        width,
        height,
        fx: seen.fx,
        fy: seen.fy,
        cx: seen.cx,
        cy: seen.cy,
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
    fn pils_weights_sum_to_one_and_keep_a_flat_picture() {
        for (ins, outs) in [(1344, 1536), (768, 1152), (2000, 1536)] {
            let one = 1i64 << PRECISION_BITS;
            for (_, w) in pil_weights(ins, outs) {
                let sum: i64 = w.iter().map(|&v| i64::from(v)).sum();
                assert!((sum - one).abs() <= w.len() as i64, "{sum}");
            }
        }
        let image = Rgb::new(4, 3, vec![77; 4 * 3 * 3]);
        let r = resized(&image);
        assert_eq!(r.len(), WIDTH * HEIGHT * 3);
        assert!(r.iter().all(|&v| v == 77.0 / 255.0));
    }

    #[test]
    fn the_camera_scales_with_the_picture() {
        let (original, scaled) = cameras((1344, 768), 55.0);
        assert!((original.fx - 1290.9).abs() < 0.1, "{original:?}");
        assert_eq!(original.cx, 671.5);
        assert!((scaled.fx - original.fx * 1536.0 / 1344.0).abs() < 1e-3);
        assert!((scaled.fy - original.fx * 1.5).abs() < 1e-3);
    }

    #[test]
    fn a_depth_of_one_canonical_comes_back_as_its_focal_over_the_width() {
        let canonical = vec![0.5f32; SIDE * SIDE];
        let d = depth(&canonical, 768.0);
        assert_eq!(d.len(), WIDTH * HEIGHT);
        // Inverse depth 0.5 · 1536 / 768 = 1.
        assert!(d.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn no_change_leaves_a_vertex_where_the_depth_puts_it() {
        let points = Points {
            yx: vec![[0.0, 0.0], [0.5, -0.5]],
            kind: vec![Kind::Vertex, Kind::Face],
            area: vec![0.0, 0.04],
        };
        let k = cameras((1344, 768), 55.0).1;
        let g = ndc(&points, (&[2.0, 4.0], &[0.5; 6]), &[0.0; 2 * DELTAS], k);
        // The nearest depth is 1 once normalised; scaled back: 2.
        let z = 1.0 / (1.0 / 1.0 + 1e-3) * 2.0;
        assert!((g.means[0][2] - z).abs() < 1e-4, "{:?}", g.means[0]);
        assert_eq!(g.opacity, [0.5, 0.5]);
        assert_eq!(g.quaternions[1], [1.0, 0.0, 0.0, 0.0]);
        assert!((g.colours[0][0] - linear(0.5)).abs() < 1e-6);
        let cam = unproject(g, k, ((1344, 768), k));
        // The middle of the picture: straight ahead.
        assert!(
            cam.means[0][0].abs() < 2e-3 && cam.means[0][1].abs() < 2e-3,
            "{:?}",
            cam.means[0]
        );
    }
}
