//! Flash3D's surface made finer as it is read ([`finer`]): Flash3D makes a
//! Gaussian a pixel of its grid (448 rows), its colours its network's, so a
//! scene drawn at 1080p looks like a soft picture blown up. Each of the
//! surface's Gaussians (the first layer: what is seen) is split into
//! [`FACTOR`] × [`FACTOR`] small round ones on its own plane facing the
//! camera, each the colour of the picture itself where it lies, its depth
//! edges made a step ([`super::edges`]); the fill
//! behind (what the camera's moves bring into view, where the picture has
//! nothing) stays as Flash3D made it. Nothing kept changes: the file stays
//! Flash3D's, the finer surface is made each time the scene is read.

use image::RgbImage;

use super::splats::Splats;

/// How many small Gaussians across (and down) each of the surface's is
/// split into.
pub const FACTOR: usize = 2;

/// A small Gaussian's spread over the step between two of them: wide
/// enough that they leave no gap, narrow enough to keep the picture's
/// detail.
const SPREAD: f32 = 0.6;

/// How much more opaque a small Gaussian is than the one it comes from
/// (its opacity's complement raised to this): the large one's overlap with
/// its neighbours made the surface's cover, the small ones overlap less.
const COVER: f32 = 2.0;

/// `s` (Flash3D's, made on a grid of `s.grid`) with its surface split finer
/// and coloured from `picture` (the picture they were made from, at any
/// size); its grid as many times finer. The fill is kept as it is.
pub fn finer(s: &Splats, picture: &RgbImage) -> Splats {
    let surface = s.surface.min(s.means.len());
    let fine = FACTOR * FACTOR;
    let n = surface * fine + (s.means.len() - surface);
    let mut out = Splats {
        picture: s.picture.clone(),
        focal_x: s.focal_x,
        focal_y: s.focal_y,
        grid: (s.grid.0 * FACTOR as u32, s.grid.1 * FACTOR as u32),
        surface: 0,
        means: Vec::with_capacity(n),
        opacity: Vec::with_capacity(n),
        scales: Vec::with_capacity(n),
        rotations: Vec::with_capacity(n),
        colours: Vec::with_capacity(n),
    };
    // A grid pixel in the place's units (x/z, y/z).
    let step = [
        1.0 / (s.focal_x * s.grid.0 as f32),
        1.0 / (s.focal_y * s.grid.1 as f32),
    ];
    let f = FACTOR as f32;
    // Each at its depth with the edges made a step ([`super::edges`]), at
    // its place on the picture.
    let depths = super::edges::snapped(s);
    for (i, z) in depths.into_iter().enumerate() {
        let Some(z) = z else { continue };
        let m = s.means[i];
        if m[2].is_nan() || m[2] <= 0.0 {
            continue;
        }
        let place = [m[0] / m[2], m[1] / m[2]];
        let opacity = 1.0 - (1.0 - s.opacity[i].clamp(0.0, 1.0)).powf(COVER);
        // Round, its spread a share of the step between two at its depth.
        let spread = SPREAD * z * step[0].min(step[1]) / f;
        for b in 0..FACTOR {
            for a in 0..FACTOR {
                let at = [
                    place[0] + ((a as f32 + 0.5) / f - 0.5) * step[0],
                    place[1] + ((b as f32 + 0.5) / f - 0.5) * step[1],
                ];
                out.means.push([at[0] * z, at[1] * z, z]);
                out.opacity.push(opacity);
                out.scales.push([spread; 3]);
                out.rotations.push([1.0, 0.0, 0.0, 0.0]);
                out.colours.push(sample(
                    picture,
                    at[0] * s.focal_x + 0.5,
                    at[1] * s.focal_y + 0.5,
                ));
            }
        }
    }
    out.surface = out.means.len();
    for i in surface..s.means.len() {
        out.means.push(s.means[i]);
        out.opacity.push(s.opacity[i]);
        out.scales.push(s.scales[i]);
        out.rotations.push(s.rotations[i]);
        out.colours.push(s.colours[i]);
    }
    out
}

/// `picture`'s colour at (`u`, `v`), shares of its width and height (0 to
/// 1 across it; past its edges, its edge's), between its pixels' centres.
fn sample(picture: &RgbImage, u: f32, v: f32) -> [u8; 3] {
    let (w, h) = (picture.width().max(1), picture.height().max(1));
    let x = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let y = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |x, y| picture.get_pixel(x, y).0.map(f32::from);
    let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
    std::array::from_fn(|k| {
        let top = a[k] + (b[k] - a[k]) * fx;
        let bottom = c[k] + (d[k] - c[k]) * fx;
        (top + (bottom - top) * fy).round().clamp(0.0, 255.0) as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One surface Gaussian at the picture's middle, 2 m away, one fill
    /// behind it, on a 4 × 2 grid.
    fn one() -> Splats {
        Splats {
            picture: "abc".into(),
            focal_x: 1.0,
            focal_y: 2.0,
            grid: (4, 2),
            surface: 1,
            means: vec![[0.0, 0.0, 2.0], [0.0, 0.0, 3.0]],
            opacity: vec![0.5, 0.25],
            scales: vec![[0.1; 3], [0.2; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]; 2],
            colours: vec![[9, 9, 9], [7, 7, 7]],
        }
    }

    /// The surface's Gaussian is split into a square of small ones on its
    /// plane, a quarter of a grid pixel either side of its middle (their
    /// own grid's, twice as fine, centred on it), each the
    /// picture's colour where it lies, more opaque; the fill is kept as it
    /// is, and the grid made finer.
    #[test]
    fn the_surface_is_split_and_coloured_from_the_picture_the_fill_kept() {
        // Left half red, right half blue; top rows dark, bottom light.
        let picture = RgbImage::from_fn(8, 8, |x, y| {
            let light = if y < 4 { 0 } else { 100 };
            if x < 4 {
                image::Rgb([200, light, 0])
            } else {
                image::Rgb([0, light, 200])
            }
        });
        let f = finer(&one(), &picture);
        assert_eq!(f.surface, FACTOR * FACTOR);
        assert_eq!(f.count(), FACTOR * FACTOR + 1);
        assert_eq!(f.grid, (4 * FACTOR as u32, 2 * FACTOR as u32));
        // A grid pixel is 1/4 across and 1/4 down in the place's units at
        // these focal lengths; the small ones sit a quarter of it (1/16)
        // either side.
        let x: Vec<f32> = f.means[..4].iter().map(|m| m[0] / m[2]).collect();
        let y: Vec<f32> = f.means[..4].iter().map(|m| m[1] / m[2]).collect();
        assert_eq!(x, [-0.0625, 0.0625, -0.0625, 0.0625]);
        assert_eq!(y, [-0.0625, -0.0625, 0.0625, 0.0625]);
        assert!(f.means[..4].iter().all(|m| m[2] == 2.0), "on its plane");
        // Each from its own quarter of the picture.
        let reds: Vec<u8> = f.colours[..4].iter().map(|c| c[0]).collect();
        let blues: Vec<u8> = f.colours[..4].iter().map(|c| c[2]).collect();
        assert!(reds[0] > 150 && reds[2] > 150 && reds[1] < 50 && reds[3] < 50);
        assert!(blues[1] > 150 && blues[3] > 150);
        let light: Vec<u8> = f.colours[..4].iter().map(|c| c[1]).collect();
        assert!(light[0] < 50 && light[2] > 50, "{light:?}");
        assert!((f.opacity[0] - 0.75).abs() < 1e-6, "{}", f.opacity[0]);
        // Round, a share of the small ones' step at its depth: 0.6 × 2 m ×
        // 1/4 ÷ 2.
        assert!(
            f.scales[0].iter().all(|s| (s - 0.15).abs() < 1e-6),
            "{:?}",
            f.scales[0]
        );
        // The fill, as it was.
        assert_eq!(
            (f.means[4], f.opacity[4], f.colours[4]),
            ([0.0, 0.0, 3.0], 0.25, [7, 7, 7])
        );
    }
}
