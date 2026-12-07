//! A picture as 3D Gaussians: UniDepth's depth and then Flash3D, on the
//! picture fitted to Flash3D's grid ([`Shot`]: the picture resized to
//! [`SIZE`], its edge pixels repeated [`PAD`] wide around it, seen as a
//! shot of a field of view it is told).

use super::camera::Camera;
use super::flash3d::{self, Gaussians, GpuFlash3d};
use super::prep::{self, Rgb};
use super::GpuUniDepth;

/// The picture's size on the grid (twice Flash3D's training size), and the
/// ring around it: the sizes measured to give the sharpest Gaussians
/// without dark wedges at the borders when the camera turns.
pub const SIZE: (usize, usize) = (768, 448);
/// The ring's width in pixels.
pub const PAD: usize = 64;

/// A picture on Flash3D's grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    /// The grid's width, the ring included.
    pub width: usize,
    /// Its height.
    pub height: usize,
    /// Its pixels, three channels in 0..=1, rows top to bottom.
    pub pixels: Vec<f32>,
    /// The camera in the grid's pixels.
    pub camera: Camera,
    /// The focal lengths as parts of the picture's width and height (the
    /// same at any size it is drawn at).
    pub focal: (f32, f32),
}

/// `image` on the grid, seen as a shot `fov_degrees` wide (the principal
/// point at its centre; its focal lengths as parts of its own width and
/// height, so a picture a little wider or narrower than [`SIZE`] keeps
/// its look).
pub fn shot(image: &Rgb, fov_degrees: f32) -> Shot {
    let (w, h) = SIZE;
    let resized = if w > image.width || h > image.height {
        prep::cubic(image, w, h)
    } else {
        prep::area(image, w, h)
    };
    let (gw, gh) = (w + 2 * PAD, h + 2 * PAD);
    let mut pixels = Vec::with_capacity(gw * gh * 3);
    for y in 0..gh {
        let sy = y.saturating_sub(PAD).min(h - 1);
        for x in 0..gw {
            let sx = x.saturating_sub(PAD).min(w - 1);
            let at = (sy * w + sx) * 3;
            pixels.extend(
                resized.data[at..at + 3]
                    .iter()
                    .map(|&v| f32::from(v) / 255.0),
            );
        }
    }
    let focal_x = 0.5 / (fov_degrees.to_radians() / 2.0).tan();
    let focal_y = focal_x * image.width as f32 / image.height as f32;
    Shot {
        width: gw,
        height: gh,
        pixels,
        camera: Camera {
            fx: focal_x * w as f32,
            fy: focal_y * h as f32,
            cx: gw as f32 / 2.0,
            cy: gh as f32 / 2.0,
        },
        focal: (focal_x, focal_y),
    }
}

/// The Gaussians of `shot`: its depth by `unidepth`, then `flash3d`; each
/// network's working buffers let go once it has run.
pub fn gaussians(
    unidepth: &GpuUniDepth,
    flash3d: &GpuFlash3d,
    shot: &Shot,
) -> Result<Gaussians, String> {
    let size = (shot.height, shot.width);
    let depth = unidepth.depth(&shot.pixels, size, &shot.camera);
    unidepth.release();
    let depth = depth?;
    let input = flash3d::input(&shot.pixels, &depth);
    let raw = flash3d.raw(&input, (shot.width, shot.height), flash3d::Reading::Decoded);
    flash3d.release();
    Ok(flash3d::gaussians(
        &raw?,
        &depth,
        (shot.width, shot.height),
        &shot.camera,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shot_repeats_the_edges_and_centres_the_camera() {
        // Left half black, right half white, 1344 × 768 as the scenes are.
        let (w, h) = (1344, 768);
        let data = (0..w * h)
            .flat_map(|i| [if i % w < w / 2 { 0 } else { 255 }; 3])
            .collect();
        let s = shot(&Rgb::new(w, h, data), 55.0);
        assert_eq!((s.width, s.height), (896, 576));
        assert_eq!(s.pixels.len(), 896 * 576 * 3);
        assert_eq!((s.camera.cx, s.camera.cy), (448.0, 288.0));
        // The ring: the corners repeat the picture's corners.
        assert_eq!(s.pixels[0], 0.0);
        assert_eq!(s.pixels[(896 - 1) * 3], 1.0);
        // The fixture's camera: 737.657 and 753.025.
        assert!((s.camera.fx - 737.657).abs() < 0.01, "{}", s.camera.fx);
        assert!((s.camera.fy - 753.025).abs() < 0.01, "{}", s.camera.fy);
        assert!((s.focal.0 - 0.960_48).abs() < 1e-4);
    }
}
