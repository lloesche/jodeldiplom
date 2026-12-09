//! The scene's camera as the window sees it ([`SceneCamera`]): a frame's
//! Gaussians' camera ([`SplatCamera`], into their texture) and how the
//! window shows that texture, together. What is placed in the scene (a
//! light behind a person, a ball landing on the ground) is drawn through
//! it, so it lands on the very pixel where the Gaussians show that point
//! of the scene; the lyrics, the lane and the rest of the stage stay where
//! they are on the window.
//!
//! The window shows the texture whole, about its middle, enlarged by a
//! cut's punch and what of the beat the camera's move in leaves
//! ([`Shot::enlarge`]):
//! `scenes.wgsl`'s `fs_splats` reads the texture at
//! `(uv - 0.5) * shown + 0.5` for the window's `uv` (`shown` the share of
//! the texture the window shows, one over the enlargement). The backdrop's
//! texture covers the window whatever its own resolution, so a share of it
//! is the same share of the window.
//!
//! A frame's camera reaches the stage and its effects with the frame
//! ([`crate::gui::stage::Song::scene`], [`crate::gui::stage_view::StageView::scene_camera`]).

use super::{Shot, SplatCamera};

/// The nearest a point is seen, metres ahead of the camera: as near as the
/// Gaussians are drawn (`project.wgsl`'s `NEAREST`).
pub const NEAREST: f32 = 0.01;

/// A frame's camera in the scene as the window shows it: the Gaussians'
/// camera, the share of their texture the window shows, the window's size
/// in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneCamera {
    camera: SplatCamera,
    shown: f32,
    window: [f32; 2],
}

/// A point of the scene as the window shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projected {
    /// Where on the window, its pixels (the top left corner of the window
    /// at 0, 0; a pixel's middle half a pixel in).
    pub at: [f32; 2],
    /// How many of the window's pixels a metre across is there.
    pub scale: f32,
    /// How far ahead of the camera, metres along its view.
    pub depth: f32,
}

impl SceneCamera {
    /// The Gaussians' `camera` whose texture the window shows `shown` of
    /// (one over the enlargement), for a `window` of pixels.
    pub fn new(camera: SplatCamera, shown: f32, window: (u32, u32)) -> SceneCamera {
        SceneCamera {
            camera,
            shown: shown.max(1e-6),
            window: [window.0.max(1) as f32, window.1.max(1) as f32],
        }
    }

    /// A frame's `shot`, for a `window` of pixels.
    pub fn of_shot(shot: &Shot, window: (u32, u32)) -> SceneCamera {
        SceneCamera::new(shot.camera, 1.0 / shot.enlarge.max(1e-6), window)
    }

    /// The Gaussians' camera.
    pub fn camera(&self) -> &SplatCamera {
        &self.camera
    }

    /// The window's size, pixels.
    pub fn window(&self) -> [f32; 2] {
        self.window
    }

    /// The Gaussians' texture's size, its pixels.
    pub fn texture(&self) -> [f32; 2] {
        [
            self.camera.size[0].max(1) as f32,
            self.camera.size[1].max(1) as f32,
        ]
    }

    /// Where the window shows the point `texel` of the Gaussians' texture
    /// (its pixels), the window's pixels.
    pub fn to_window(&self, texel: [f32; 2]) -> [f32; 2] {
        let t = self.texture();
        [0, 1].map(|i| ((texel[i] / t[i] - 0.5) / self.shown + 0.5) * self.window[i])
    }

    /// The point of the Gaussians' texture (its pixels) the window shows
    /// at `at` (the window's pixels).
    pub fn to_texture(&self, at: [f32; 2]) -> [f32; 2] {
        let t = self.texture();
        [0, 1].map(|i| ((at[i] / self.window[i] - 0.5) * self.shown + 0.5) * t[i])
    }

    /// The scene's point `p` in the camera: across, down, ahead.
    fn in_camera(&self, p: [f32; 3]) -> [f32; 3] {
        let r = &self.camera.rows;
        [0, 1, 2].map(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + r[i][3])
    }

    /// Where the window shows the scene's point `p`, how large a metre is
    /// there and how far ahead it is; none behind the camera (or nearer
    /// than [`NEAREST`]). A point may land off the window.
    pub fn project(&self, p: [f32; 3]) -> Option<Projected> {
        let q = self.in_camera(p);
        if q[2] <= NEAREST {
            return None;
        }
        let k = &self.camera.k;
        let texel = [k[0] * q[0] / q[2] + k[2], k[1] * q[1] / q[2] + k[3]];
        let t = self.texture();
        // The window's pixels to a texel, each way, times the texels to a
        // metre there: the two alike but for the texture's rounding.
        let per = [0, 1].map(|i| self.window[i] / (t[i] * self.shown) * k[i] / q[2]);
        Some(Projected {
            at: self.to_window(texel),
            scale: 0.5 * (per[0] + per[1]),
            depth: q[2],
        })
    }

    /// The scene's point the window shows at `at` (its pixels) that is
    /// `depth` metres ahead of the camera.
    pub fn unproject(&self, at: [f32; 2], depth: f32) -> [f32; 3] {
        let texel = self.to_texture(at);
        let k = &self.camera.k;
        let q = [
            (texel[0] - k[2]) / k[0] * depth,
            (texel[1] - k[3]) / k[1] * depth,
            depth,
        ];
        // Back from the camera: its turn's rows are its axes in the scene.
        let r = &self.camera.rows;
        let d = [0, 1, 2].map(|i| q[i] - r[i][3]);
        [0, 1, 2].map(|c| r[0][c] * d[0] + r[1][c] * d[1] + r[2][c] * d[2])
    }

    /// Where the camera is in the scene.
    pub fn eye(&self) -> [f32; 3] {
        let r = &self.camera.rows;
        [0, 1, 2].map(|c| -(r[0][c] * r[0][3] + r[1][c] * r[1][3] + r[2][c] * r[2][3]))
    }
}
