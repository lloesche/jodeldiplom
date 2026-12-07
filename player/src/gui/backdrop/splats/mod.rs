//! A story scene drawn from its Gaussians ([`crate::work::scenes::cloud`])
//! instead of as a flat picture: a real camera in the scene, the picture's
//! own at the start, moved as the 2.5D picture's camera moves
//! ([`super::scenes::camera`]) and swaying slowly sideways on the song's
//! clock ([`super::scenes::sway`]).
//!
//! The Ken Burns' push is part a dolly towards the scene's middle depth,
//! part a zoom ([`DOLLY`]); its pan moves what the camera frames. The sway
//! turns the camera about the middle depth, so the middle stays put and
//! the near and far move against each other. The beat's push, the kick
//! drum's thump and a cut's punch zoom the final picture as they always
//! did. The window never sees past the Gaussians: those past the picture's
//! edges (made from the ring of its edge pixels repeated) cover the frame
//! at the sway's fullest, else the camera zooms in until they do
//! ([`cover`]); where they still leave a hole, the picture shows.
//!
//! [`shot`] works out a frame's camera ([`SplatCamera`]), [`gpu`] draws the
//! Gaussians with it into a texture of their own, near the picture's own
//! resolution, which the scenes' shader reads as it reads the picture
//! (`scenes.wgsl`'s `fs_splats`: the picture itself under where the
//! Gaussians leave a hole).

pub mod gpu;
pub mod sort;

use super::scenes::{Camera, MARGIN, PARALLAX, SWAY_MOST_DEGREES};
use crate::work::scenes::cloud::Cloud;

/// The sway at its fullest either way, radians.
pub const SWAY: f32 = SWAY_MOST_DEGREES * std::f32::consts::PI / 180.0;
/// The share of the Ken Burns' push made by moving the camera in (the
/// rest by zooming).
pub const DOLLY: f32 = 0.5;
/// How far inside the ring's outer edge the frame stays at the least, a
/// share of the picture: its last Gaussians are half there.
pub const COVER_ROOM: f32 = 0.02;

/// A frame's camera as the Gaussians' shaders read it (`splats.wgsl`'s
/// `View`): the turn from the scene to the camera, a row each, the move
/// after it in the fourth; the focal lengths and middle in the texture's
/// pixels; the texture's size (the count of Gaussians filled in as they
/// are drawn).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SplatCamera {
    /// The turn's rows, each with its part of the move.
    pub rows: [[f32; 4]; 3],
    /// The focal lengths, then the middle, pixels.
    pub k: [f32; 4],
    /// The texture's width and height, the count, unused.
    pub size: [u32; 4],
}

/// A frame of a scene drawn from its Gaussians: their camera, the zoom the
/// picture under them is read at (the 2.5D one's, as the Gaussians frame
/// it), and how much larger than their texture the window shows it (1 and
/// up: the beat's push, the thump, the punch).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    /// The Gaussians' camera.
    pub camera: SplatCamera,
    /// The zoom the picture under them is read at.
    pub zoom: f32,
    /// How much larger than their texture the window shows it.
    pub enlarge: f32,
}

/// The sway's turn at `at` seconds into the song, radians: the 2.5D
/// picture's sway ([`super::scenes::sway`]) as the camera's yaw.
pub fn sway(at: f64) -> f32 {
    super::scenes::sway(at)[0] / PARALLAX * SWAY
}

/// The scene to camera turn of a camera moved `dolly` in towards the
/// point `middle` ahead and swayed by `yaw` about it (to its right for a
/// positive one); and where the camera is.
fn pose(yaw: f32, middle: f32, dolly: f32) -> ([[f32; 3]; 3], [f32; 3]) {
    let (s, c) = yaw.sin_cos();
    let rows = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]];
    let r = middle - dolly;
    (rows, [r * s, 0.0, middle - r * c])
}

/// Whether the camera of `cloud`, swayed to either side at its fullest and
/// its frame `centre` (the picture's shares) seeing `extent` of the
/// picture at `zoom`, sees only what the Gaussians cover: every corner of
/// its frame, at the surface's nearest and far away, inside the ring (less
/// [`COVER_ROOM`]).
pub fn covers(cloud: &Cloud, centre: [f32; 2], extent: [f32; 2], zoom: f32) -> bool {
    let reach = [0, 1].map(|i| (0.5 + cloud.ring[i] - COVER_ROOM) / cloud.focal[i]);
    let tan =
        |i: usize, side: f32| (centre[i] + side * extent[i] / (2.0 * zoom) - 0.5) / cloud.focal[i];
    for yaw in [-SWAY, SWAY] {
        let (rows, at) = pose(yaw, cloud.middle, 0.0);
        for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let (tx, ty) = (tan(0, sx), tan(1, sy));
            // The ray through the corner, in the scene (the turn's rows are
            // the camera's axes).
            let dir = [0, 1, 2].map(|k| rows[0][k] * tx + rows[1][k] * ty + rows[2][k]);
            if dir[2] <= 1e-3 {
                return false;
            }
            let far = [dir[0] / dir[2], dir[1] / dir[2]];
            let s = (cloud.near - at[2]) / dir[2];
            let near = [
                (at[0] + s * dir[0]) / cloud.near,
                (at[1] + s * dir[1]) / cloud.near,
            ];
            for p in [far, near] {
                if p[0].abs() > reach[0] || p[1].abs() > reach[1] {
                    return false;
                }
            }
        }
    }
    true
}

/// The least zoom of at least `zoom` at which the camera of `cloud`
/// framing `centre` and `extent` [`covers`] (worked out to a hundred
/// thousandth, so it moves smoothly with the frame).
pub fn cover(cloud: &Cloud, centre: [f32; 2], extent: [f32; 2], zoom: f32) -> f32 {
    if covers(cloud, centre, extent, zoom) {
        return zoom;
    }
    let (mut lo, mut hi) = (zoom, zoom * 4.0);
    if !covers(cloud, centre, extent, hi) {
        return hi;
    }
    while hi - lo > 1e-5 {
        let mid = 0.5 * (lo + hi);
        if covers(cloud, centre, extent, mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// The texture the Gaussians of `cloud` are drawn into for a window seeing
/// `extent` of the picture at zoom 1: the picture's own resolution over
/// what the window sees at the least zoom ([`MARGIN`]).
pub fn texture_size(cloud: &Cloud, extent: [f32; 2]) -> (u32, u32) {
    let side = |i: usize, px: u32| ((px as f32 * extent[i] / MARGIN).round() as u32).max(16);
    (side(0, cloud.picture.0), side(1, cloud.picture.1))
}

/// The frame of `cloud` at `at` seconds into the song, the 2.5D camera at
/// `cam`, the window seeing `extent` of the picture at zoom 1.
pub fn shot(cloud: &Cloud, cam: &Camera, extent: [f32; 2], at: f64) -> Shot {
    let push = (cam.base - MARGIN).max(0.0);
    let zoom = MARGIN + (1.0 - DOLLY) * push;
    // The dolly makes the middle depth as much larger as the zoom left
    // out; the frame's middle moves out from the picture's with it, so the
    // middle depth is framed as the 2.5D camera frames it.
    let grow = cam.base / zoom;
    let dolly = cloud.middle * (1.0 - 1.0 / grow);
    let centre = [0, 1].map(|i| 0.5 + (cam.centre[i] - 0.5) * grow);
    let zoom = cover(cloud, centre, extent, zoom);
    let base = zoom * grow;
    let (rows, eye) = pose(sway(at), cloud.middle, dolly);
    let size = texture_size(cloud, extent);
    let px = [size.0 as f32, size.1 as f32];
    let mut k = [0.0; 4];
    for i in 0..2 {
        let scale = px[i] * zoom / extent[i];
        let low = centre[i] - extent[i] / (2.0 * zoom);
        k[i] = cloud.focal[i] * scale;
        k[2 + i] = (0.5 - low) * scale;
    }
    let row = |r: usize| {
        let t = -(rows[r][0] * eye[0] + rows[r][1] * eye[1] + rows[r][2] * eye[2]);
        [rows[r][0], rows[r][1], rows[r][2], t]
    };
    let total = cam.zoom + base - cam.base;
    Shot {
        camera: SplatCamera {
            rows: [row(0), row(1), row(2)],
            k,
            size: [size.0, size.1, 0, 0],
        },
        zoom: total,
        enlarge: total / base,
    }
}

#[cfg(test)]
mod tests;
