//! A scene's Gaussians as the backdrop draws them ([`Cloud`]): made on the
//! story's thread from the Gaussians kept for its picture
//! ([`super::splats`]), each Gaussian's spread worked out once as the 3D
//! covariance the GPU projects, its colour as the GPU reads it
//! ([`colour`]), packed ([`GpuSplat`]); with what the camera needs to know
//! of the scene: where its middle depth is, how near it comes and the size
//! they were made to be drawn at.

use jodel_tensors::half::f32_to_f16;

use super::splats::Splats;

/// How many cells across and down a cloud's map of depths has.
pub const DEPTH_CELLS: usize = 16;

/// One Gaussian as the GPU reads it (`splats.wgsl`'s `Gauss`): its middle,
/// its covariance (xx, xy, xz, yy, yz, zz), how opaque, its colour as two
/// pairs of half floats (red and green, blue and nothing).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSplat {
    /// Its middle.
    pub mean: [f32; 3],
    /// Its covariance.
    pub cov: [f32; 6],
    /// How opaque.
    pub opacity: f32,
    /// Its colour.
    pub rgb: [u32; 2],
}

impl GpuSplat {
    /// A Gaussian at `mean` of covariance `cov`, `opacity`, colour `rgb`
    /// (sRGB's encoding, 0 to 1).
    pub fn new(mean: [f32; 3], cov: [f32; 6], opacity: f32, rgb: [f32; 3]) -> GpuSplat {
        GpuSplat {
            mean,
            cov,
            opacity,
            rgb: [halves(rgb[0], rgb[1]), halves(rgb[2], 0.0)],
        }
    }
}

/// A scene's Gaussians as the backdrop draws them.
#[derive(Clone, Default, PartialEq)]
pub struct Cloud {
    /// The focal lengths over the picture's width and height.
    pub focal: [f32; 2],
    /// The size they were made at (the picture's part of their grid, its
    /// pixels across and down: [`Splats::grid`]): what they are drawn at,
    /// near enough, so none leaves a gap.
    pub made_at: [u32; 2],
    /// The surface's middle depth.
    pub middle: f32,
    /// The surface's middle depth in each of [`DEPTH_CELLS`] by
    /// [`DEPTH_CELLS`] cells of the picture, row by row (0: none of it
    /// there): how far its subject is ([`Cloud::depth_about`]).
    pub depths: Vec<f32>,
    /// How near the surface comes (all but its nearest hundredth).
    pub near: f32,
    /// The Gaussians.
    pub splats: Vec<GpuSplat>,
    /// How far karaoke's camera may move in them, as measured and kept
    /// beside them ([`super::limits`]; none: not measured yet).
    pub limits: Option<crate::core::story_limits::Limits>,
}

impl Cloud {
    /// The middle depth of the surface about `at` (the picture's shares):
    /// of its cells within `reach` of it (a share of the picture), the
    /// middle of theirs; the whole surface's where none has any.
    pub fn depth_about(&self, at: [f32; 2], reach: f32) -> f32 {
        let n = DEPTH_CELLS as f32;
        let cells = |i: usize| {
            let lo = ((at[i] - reach) * n).floor().clamp(0.0, n - 1.0) as usize;
            let hi = ((at[i] + reach) * n).floor().clamp(0.0, n - 1.0) as usize;
            lo..=hi
        };
        let mut near: Vec<f32> = (cells(1).flat_map(|y| cells(0).map(move |x| (x, y))))
            .filter_map(|(x, y)| self.depths.get(y * DEPTH_CELLS + x).copied())
            .filter(|&d| d > 0.0)
            .collect();
        quantile(&mut near, 0.5, self.middle)
    }

    /// How far the surface goes: the farthest of its cells' middle depths
    /// (its middle where none has any).
    pub fn far(&self) -> f32 {
        (self.depths.iter().copied())
            .filter(|&d| d > 0.0)
            .fold(self.middle, f32::max)
    }
}

impl std::fmt::Debug for Cloud {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cloud")
            .field("made_at", &self.made_at)
            .field("middle", &self.middle)
            .field("near", &self.near)
            .field("splats", &self.splats.len())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

/// The colour of Gaussian `i` of `s` as the GPU draws it: sRGB's encoding,
/// 0 to 1, as the picture's.
pub fn colour(s: &Splats, i: usize) -> [f32; 3] {
    s.colours[i].map(|c| f32::from(c) / 255.0)
}

/// The covariance of a Gaussian spread `s` along its axes turned by the
/// unit quaternion `q` (w, x, y, z): xx, xy, xz, yy, yz, zz.
pub fn covariance(s: [f32; 3], q: [f32; 4]) -> [f32; 6] {
    let n = (q.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
    let [w, x, y, z] = q.map(|v| v / n);
    let r = [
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
    ];
    let m = |i: usize, j: usize| (0..3).map(|k| r[i][k] * s[k] * s[k] * r[j][k]).sum::<f32>();
    [m(0, 0), m(0, 1), m(0, 2), m(1, 1), m(1, 2), m(2, 2)]
}

/// Two floats as one word of half floats, `a` in the low half.
fn halves(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
}

/// The value of `q` at its share `k` (0 to 1) of the way up (`q`
/// reordered); `empty` where there is none.
fn quantile(q: &mut [f32], k: f32, empty: f32) -> f32 {
    if q.is_empty() {
        return empty;
    }
    let at = ((q.len() - 1) as f32 * k) as usize;
    *q.select_nth_unstable_by(at, f32::total_cmp).1
}

/// `s` as the backdrop draws it (none: no surface in front of the camera,
/// or its lists not all as long).
pub fn cloud(s: &Splats) -> Option<Cloud> {
    if !s.whole() {
        return None;
    }
    let n = s.means.len();
    let splats = (0..n)
        .map(|i| {
            let cov = covariance(s.scales[i], s.rotations[i]);
            GpuSplat::new(s.means[i], cov, s.opacity[i], colour(s, i))
        })
        .collect();
    let surface: Vec<[f32; 3]> = (s.means[..s.surface.min(n)].iter())
        .filter(|m| m.iter().all(|v| v.is_finite()) && m[2] > 0.01)
        .copied()
        .collect();
    if surface.is_empty() {
        return None;
    }
    let mut depths: Vec<f32> = surface.iter().map(|m| m[2]).collect();
    let middle = quantile(&mut depths, 0.5, 1.0);
    let near = quantile(&mut depths, 0.01, middle).min(middle);
    let focal = [s.focal_x, s.focal_y];
    let depths = depth_cells(&surface, focal);
    Some(Cloud {
        focal,
        made_at: [s.grid.0, s.grid.1],
        middle,
        depths,
        near,
        splats,
        limits: None,
    })
}

/// The middle depth of the `surface` (in the camera's space, its focal
/// lengths `focal` over the picture's sides) in each of [`DEPTH_CELLS`] by
/// [`DEPTH_CELLS`] cells of the picture, row by row (0: none there).
fn depth_cells(surface: &[[f32; 3]], focal: [f32; 2]) -> Vec<f32> {
    let mut cells = vec![Vec::new(); DEPTH_CELLS * DEPTH_CELLS];
    let n = DEPTH_CELLS as f32;
    for m in surface {
        let [x, y] = [0, 1].map(|i| ((0.5 + focal[i] * m[i] / m[2]) * n).floor());
        if (0.0..n).contains(&x) && (0.0..n).contains(&y) {
            cells[y as usize * DEPTH_CELLS + x as usize].push(m[2]);
        }
    }
    (cells.iter_mut()).map(|c| quantile(c, 0.5, 0.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turned_gaussian_s_covariance_turns_with_it() {
        // No turn: the spread squared down the diagonal.
        let c = covariance([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(c, [1.0, 0.0, 0.0, 4.0, 0.0, 9.0]);
        // A quarter turn about z swaps x and y.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let c = covariance([1.0, 2.0, 3.0], [h, 0.0, 0.0, h]);
        assert!((c[0] - 4.0).abs() < 1e-5 && (c[3] - 1.0).abs() < 1e-5 && c[1].abs() < 1e-5);
    }

    /// A surface on a grid a little wider than the picture at 4 m to 6 m:
    /// its middle depth and its nearest.
    #[test]
    fn a_cloud_knows_its_middle_and_its_nearest() {
        let (fx, fy) = (0.96, 1.68);
        let mut means = Vec::new();
        for j in 0..50 {
            for i in 0..80 {
                let (u, v) = (-0.1 + 1.2 * i as f32 / 79.0, -0.2 + 1.4 * j as f32 / 49.0);
                let z = 4.0 + 2.0 * i as f32 / 79.0;
                means.push([(u - 0.5) / fx * z, (v - 0.5) / fy * z, z]);
            }
        }
        let n = means.len();
        let s = Splats {
            picture: "p".into(),
            focal_x: fx,
            focal_y: fy,
            grid: (80, 50),
            surface: n,
            means,
            opacity: vec![0.5; n],
            scales: vec![[0.01; 3]; n],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]; n],
            colours: vec![[255, 0, 51]; n],
        };
        let c = cloud(&s).expect("a cloud");
        assert!((c.middle - 5.0).abs() < 0.05 && c.near < 4.1, "{c:?}");
        // Its depth about a place: the left of the picture nearer, the
        // right further, as the surface goes; with none mapped, its middle.
        let left = c.depth_about([0.1, 0.5], 0.05);
        let right = c.depth_about([0.9, 0.5], 0.05);
        assert!(
            (left - 4.4).abs() < 0.15 && (right - 5.6).abs() < 0.15,
            "{left} {right}"
        );
        let unmapped = Cloud {
            depths: Vec::new(),
            ..c.clone()
        };
        assert_eq!(unmapped.depth_about([0.1, 0.5], 0.05), c.middle);
        assert_eq!(colour(&s, 0), [1.0, 0.0, 0.2]);
        assert_eq!(c.splats.len(), n);
        assert_eq!(c.made_at, [80, 50]);
    }
}
