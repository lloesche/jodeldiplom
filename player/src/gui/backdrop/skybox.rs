//! The Story tab's try of a scene's move ([`crate::core::story_tab::Move`]),
//! the game's never touched by it: the scene's 3D Ken Burns played over and
//! over in the viewer at a zoom and a strength of its own, with no plan
//! keeping the frame inside the Gaussians (the whole turn, never cut back,
//! the zoom as set). Where they leave a hole (past the frame's edge, behind
//! the near), either the picture shows as it is under them, as the game's
//! does, or, with the backdrop on, a sky: the picture blurred heavily
//! (`scenes.wgsl`'s `sky_blur`, [`BLUR`]), enlarged past the frame
//! ([`ENLARGE`]) and set infinitely far away, so the camera's move in and
//! across never moves it and only its turn does, as it turns the far
//! ([`sky`]). Karaoke's backdrop fills its scenes' holes with the same sky
//! (`super::scenes::Showing`).

use std::sync::Arc;

use super::glide::QUICKEST;
use super::scenes::{camera, fitted, way, SceneLook, SplatFrame, Way, MARGIN, TEMPO};
use super::splats::{shot, subject_depth, Orbit, Plan, SplatCamera, ARC, TURN_FASTEST};
use crate::core::story_tab::Move;
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::Ready;

/// How far across the sky's blur reaches, a share of the picture's width.
pub const BLUR: f32 = 0.08;
/// How many taps the sky's blur reads.
pub const TAPS: i32 = 24;
/// How open a pixel's Gaussians leave it before its sky is read (what
/// shows of the sky through less adds under a 512th of its colour): the
/// blur's taps are read only in the holes, never under a whole surface.
pub const FROM: f32 = 1.0 / 512.0;
/// How much larger than the picture the sky is.
pub const ENLARGE: f32 = 1.15;
/// The shortest a scene's move is played over, seconds.
pub const SHORTEST: f64 = 4.0;

/// `way` with its look's travel `k` times as far, about its middle.
pub fn stronger(way: Way, k: f32) -> Way {
    let middle = [0, 1].map(|i| (way.look[0][i] + way.look[1][i]) / 2.0);
    Way {
        look: (way.look).map(|end| [0, 1].map(|i| middle[i] + (end[i] - middle[i]) * k)),
        ..way
    }
}

/// How scene `index`, its `subjects`, played over `long` seconds, is drawn
/// from `cloud` as `moving` has it: its way (its travel times the
/// strength) and its plan, the whole of the game's turn for so long a
/// scene at the game's own speed times the strength, the zoom as set (at
/// the Ken Burns' least, [`MARGIN`]).
pub fn plan(
    cloud: &Arc<Cloud>,
    (index, long): (usize, f64),
    subjects: &[[f32; 2]],
    moving: Move,
) -> (Plan, Way) {
    let way = stronger(way(index, subjects, 1.0), moving.strength);
    let middle = way.subjects.map(|s| subject_depth(cloud, s));
    let beats = long as f32 * TEMPO.0 / 60.0;
    let arc = ARC.min(TURN_FASTEST / QUICKEST * beats) * moving.strength;
    let plan = Plan {
        cloud: Arc::clone(cloud),
        orbit: Orbit {
            middle,
            turn: [arc * way.turn[0], -arc * way.turn[1]],
        },
        share: 1.0,
        cover: moving.zoom / MARGIN,
        dolly: 1.0,
    };
    (plan, way)
}

/// The sky as the window sees it through `camera` (the Gaussians' of a
/// picture whose focal lengths are `focal`), the window showing `shown` of
/// their texture: the middle of the picture infinitely far away where the
/// window's middle looks, and the share of the picture the window sees
/// there, made smaller by [`ENLARGE`] (`SceneLook::sky`).
pub fn sky(camera: &SplatCamera, focal: [f32; 2], shown: f32) -> [f32; 4] {
    let size = [camera.size[0] as f32, camera.size[1] as f32];
    let k = camera.k;
    let ray = [
        (size[0] / 2.0 - k[2]) / k[0].max(1e-6),
        (size[1] / 2.0 - k[3]) / k[1].max(1e-6),
        1.0,
    ];
    // The ray in the scene: the turn's rows are the camera's axes.
    let dir = [0, 1, 2].map(|c| (0..3).map(|r| camera.rows[r][c] * ray[r]).sum::<f32>());
    let z = dir[2].max(1e-3);
    let centre = [0, 1].map(|i| 0.5 + focal[i] * dir[i] / z);
    let seen = [0, 1].map(|i| focal[i] * size[i] * shown / k[i].max(1e-6) / ENLARGE);
    [centre[0], centre[1], seen[0], seen[1]]
}

/// Scene `index` (`scene`) drawn from `cloud` `e` of the way through its
/// move (0 to 1) in a `window` of pixels as `moving` has it, the holes in
/// magenta where `holes`: the picture's numbers and the Gaussians' frame.
pub fn drawn(
    (scene, index): (&Ready, usize),
    cloud: &Arc<Cloud>,
    (e, window): (f32, (u32, u32)),
    (moving, holes): (Move, bool),
) -> (SceneLook, SplatFrame) {
    let extent = fitted(scene, window);
    let long = (scene.span.1 - scene.span.0).max(SHORTEST);
    let (plan, way) = plan(cloud, (index, long), &scene.subjects, moving);
    let cam = camera(
        (index, e, 60.0),
        (0.0, 0.0, moving.strength),
        (&way, extent),
    );
    let shot = shot(&plan, &cam, (extent, window), e);
    let [tint, curve] = crate::theme::Grade::default().uniform();
    let picture = SceneLook {
        view: [extent[0], extent[1], cam.centre[0], cam.centre[1]],
        cam: [shot.zoom, 0.0, 0.0, 0.0],
        tint,
        curve: [curve[0], curve[1], 0.0, 0.0],
        splat: [0.0; 4],
        sky: [0.0; 4],
    };
    let shown = 1.0 / shot.enlarge;
    let splats = SplatFrame {
        cloud: Arc::clone(cloud),
        camera: shot.camera,
        look: SceneLook {
            splat: [shown, if holes { 1.0 } else { 0.0 }, 0.0, 0.0],
            sky: sky(&shot.camera, cloud.focal, shown),
            ..picture
        },
    };
    (picture, splats)
}

/// How far through its move scene `scene` is `t` seconds after it began
/// to play: from 0 to 1 over its span (no shorter than [`SHORTEST`]),
/// over and over.
pub fn through(scene: &Ready, t: f32) -> f32 {
    let long = (scene.span.1 - scene.span.0).max(SHORTEST) as f32;
    (t / long).rem_euclid(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The picture's own camera framing the whole picture sees, at the
    /// window's middle, the sky's middle, and the whole sky made smaller
    /// by its enlargement; turned, the sky's middle moves across as far
    /// as the far does (the turn's tangent at the picture's focal length).
    #[test]
    fn the_sky_is_the_picture_far_away() {
        let cloud = Cloud {
            focal: [0.8, 1.2],
            middle: 2.0,
            near: 1.0,
            made_at: [512, 512],
            ..Cloud::default()
        };
        let window = (512, 512);
        let still = super::super::splats::free_shot(
            &cloud,
            super::super::splats::Free::default(),
            ([1.0; 2], window),
        );
        let s = sky(&still, cloud.focal, 1.0);
        assert!(
            (s[0] - 0.5).abs() < 1e-4 && (s[1] - 0.5).abs() < 1e-4,
            "{s:?}"
        );
        assert!((s[2] - 1.0 / ENLARGE).abs() < 1e-3, "{s:?}");
        let turned = super::super::splats::free_shot(
            &cloud,
            super::super::splats::Free {
                yaw: 0.1,
                ..Default::default()
            },
            ([1.0; 2], window),
        );
        let t = sky(&turned, cloud.focal, 1.0);
        assert!(
            ((t[0] - 0.5).abs() - 0.8 * 0.1f32.tan()).abs() < 1e-3,
            "{t:?}"
        );
        assert!((t[1] - 0.5).abs() < 1e-4, "{t:?}");
    }

    /// The move's strength takes its look that much farther about its
    /// middle.
    #[test]
    fn a_stronger_way_looks_farther() {
        let w = way(0, &[[0.3, 0.5], [0.7, 0.5]], 1.0);
        let s = stronger(w, 2.0);
        let span = |w: &Way| w.look[1][0] - w.look[0][0];
        assert!((span(&s) - 2.0 * span(&w)).abs() < 1e-6);
    }
}
