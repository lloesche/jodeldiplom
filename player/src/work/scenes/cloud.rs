//! A scene's Gaussians as the backdrop draws them ([`Cloud`]): made on the
//! story's thread from the Gaussians kept for its picture
//! ([`super::splats`]), each Gaussian's spread worked out once as the 3D
//! covariance the GPU projects, its colour as the GPU reads it
//! ([`colour`]), packed ([`GpuSplat`]); with what the camera needs to know
//! of the scene: where its middle depth is, how near it comes and how far
//! past the picture's edges the Gaussians reach.

use super::splats::Splats;

/// The size the Gaussians are made at (the picture's part of their grid):
/// what they are drawn at, near enough, so none leaves a gap.
pub const MADE_AT: (u32, u32) = (768, 448);
/// The share of the surface's Gaussians left out at each side when
/// measuring how far past the picture they reach: a stray few do not count.
const STRAY: f32 = 0.002;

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
    /// The size they are drawn at, near enough ([`MADE_AT`]).
    pub picture: (u32, u32),
    /// How far past the picture's edges the surface reaches, a share of
    /// the picture across and down (the less of the two sides).
    pub ring: [f32; 2],
    /// The focal lengths over the picture's width and height.
    pub focal: [f32; 2],
    /// The surface's middle depth: what the camera turns about.
    pub middle: f32,
    /// How near the surface comes (all but its nearest hundredth).
    pub near: f32,
    /// The Gaussians.
    pub splats: Vec<GpuSplat>,
}

impl std::fmt::Debug for Cloud {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cloud")
            .field("ring", &self.ring)
            .field("middle", &self.middle)
            .field("near", &self.near)
            .field("splats", &self.splats.len())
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
    u32::from(half_bits(a)) | (u32::from(half_bits(b)) << 16)
}

/// `v` as a half float's bits (rounded to the nearest, kept in range).
fn half_bits(v: f32) -> u16 {
    let v = v.clamp(-65504.0, 65504.0);
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        // Too small for a normal half: a subnormal, or nothing.
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = ((exp as u32) << 10 | (mant >> 13)) + ((mant >> 12) & 1);
    sign | rounded.min(0x7bff) as u16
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

/// `s` as the backdrop draws it (none: its lists not all as long, or no
/// surface in front of the camera).
pub fn cloud(s: &Splats) -> Option<Cloud> {
    let n = s.means.len();
    if [
        s.opacity.len(),
        s.scales.len(),
        s.rotations.len(),
        s.colours.len(),
    ]
    .iter()
    .any(|&l| l != n)
    {
        return None;
    }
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
    // How far past each edge the surface reaches, in the picture's shares.
    let ring = [0, 1].map(|i| {
        let mut shares: Vec<f32> = (surface.iter())
            .map(|m| focal[i] * m[i] / m[2] + 0.5)
            .collect();
        let low = quantile(&mut shares, STRAY, 0.5);
        let high = quantile(&mut shares, 1.0 - STRAY, 0.5);
        (-low).min(high - 1.0).max(0.0)
    });
    Some(Cloud {
        picture: MADE_AT,
        ring,
        focal,
        middle,
        near,
        splats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_round_to_the_nearest() {
        let back = |h: u16| {
            let m = f32::from(h & 0x3ff);
            let e = i32::from((h >> 10) & 0x1f);
            if e == 0 {
                m * 2f32.powi(-24)
            } else {
                (1.0 + m / 1024.0) * 2f32.powi(e - 15)
            }
        };
        for v in [0.0f32, 1.0, 0.5, 0.25, 0.1, 0.999, 2.5, 1e-5, 60000.0] {
            let b = back(half_bits(v));
            assert!((b - v).abs() <= v.abs() / 1024.0 + 1e-7, "{v} {b}");
        }
        assert_eq!(half_bits(1.0), 0x3c00);
        assert_eq!(half_bits(-2.0), 0xc000);
    }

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
    /// its middle depth, its nearest, how far past the picture it reaches.
    #[test]
    fn a_cloud_knows_its_middle_its_nearest_and_its_reach() {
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
            surface: n,
            means,
            opacity: vec![0.5; n],
            scales: vec![[0.01; 3]; n],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]; n],
            colours: vec![[255, 0, 51]; n],
        };
        let c = cloud(&s).expect("a cloud");
        assert!((c.middle - 5.0).abs() < 0.05 && c.near < 4.1, "{c:?}");
        assert!(
            (c.ring[0] - 0.1).abs() < 0.01 && (c.ring[1] - 0.2).abs() < 0.01,
            "{c:?}"
        );
        assert_eq!(colour(&s, 0), [1.0, 0.0, 0.2]);
        assert_eq!(c.splats.len(), n);
    }
}
