//! A story scene drawn from its Gaussians ([`crate::work::scenes::cloud`]):
//! a real camera in the scene, the picture's own at the start, moved as
//! the Ken Burns' camera on the picture moves
//! ([`super::scenes::camera`]), swaying slowly sideways on the song's
//! clock ([`super::scenes::sway`]) and swung to the music in a shallow U
//! as a hand swings it ([`super::swing`]: [`SWING`] across, sinking
//! [`DIP`] at either end), each scene as much of it as its Gaussians
//! cover ([`SWING_SHARES`]).
//!
//! The Ken Burns' push is part a dolly towards the scene's middle depth,
//! part a zoom ([`DOLLY`]), the dolly never more than a little of the way
//! to the nearest surface ([`NEAR_DOLLY`]); its pan moves what the camera
//! frames. The sway and the swing turn the camera about the subject's
//! depth ([`subject_depth`]), so the subject stays put and the near and
//! far move against each other. The beat's
//! push, the kick drum's thump and a cut's punch zoom the final picture as
//! they always did.
//!
//! The window never sees past the Gaussians, which stop at the picture's
//! edges: they cover the frame at the sway's fullest. Whether they do is
//! worked out once a scene ([`plan`]), over its whole Ken Burns: where
//! they do not, the camera is zoomed in by the least that makes them, the
//! same all through the scene; where that would be more than
//! [`COVER_MOST`], the scene cannot be drawn (the loading screen shows
//! through it, [`super::loading`]).
//!
//! [`shot`] works out a frame's camera ([`SplatCamera`]); [`gpu`] draws the
//! Gaussians with it into a texture of their own, at up to twice the
//! resolution they were made at ([`SHARPEST`]) and no more than the
//! window shows, which the scenes' shader reads as it reads the picture
//! (`scenes.wgsl`'s `fs_splats`: the picture itself under where the
//! Gaussians leave a hole), with the depth of the surface they show beside
//! it ([`gpu::SplatStage::depth_view`], read at a few points on the
//! processor by [`depth`]). [`view::SceneCamera`] is the frame's camera as
//! the window sees it, the texture's enlargement and all: what is placed in
//! the scene is drawn through it.

pub mod depth;
pub mod gpu;
pub mod sort;
pub mod view;

use std::sync::Arc;

use super::scenes::{camera, Camera, MARGIN, SWAY_MOST_DEGREES};
use crate::work::scenes::cloud::Cloud;

/// The sway at its fullest either way, radians.
pub const SWAY: f32 = SWAY_MOST_DEGREES * std::f32::consts::PI / 180.0;
/// The swing to the music ([`super::swing`]) at its fullest either way,
/// radians of turn about the middle depth.
pub const SWING: f32 = 3.5 * std::f32::consts::PI / 180.0;
/// How far the camera sinks over the swing at either end, radians of tip
/// (looking up at the middle): a shallow U, as the hand draws it.
pub const DIP: f32 = 0.9 * std::f32::consts::PI / 180.0;
/// How many steps through a scene's Ken Burns its plan looks at.
pub const PLAN_STEPS: u32 = 40;
/// The shares of the swing a scene is planned with, the most first: the
/// most whose frames its Gaussians cover zoomed in no more than
/// [`SWING_COVER`]; the last however far (up to [`COVER_MOST`]).
pub const SWING_SHARES: [f32; 3] = [1.0, 0.5, 0.0];
/// The most a scene is zoomed in to make room for its swing: past it the
/// swing is cut back, a calmer scene better than one seen up close.
pub const SWING_COVER: f32 = 1.3;
/// How far about the scene's subject its depth is looked for, a share of
/// the picture ([`Cloud::depth_about`]).
pub const SUBJECT_REACH: f32 = 0.1;
/// The share of the Ken Burns' push made by moving the camera in (the
/// rest by zooming).
pub const DOLLY: f32 = 0.5;
/// The most the camera moves in, a share of the way to the nearest
/// surface: that grows by a ninth at the most.
pub const NEAR_DOLLY: f32 = 0.1;
/// How far inside the Gaussians' outer edge the frame stays at the least,
/// a share of the picture: their last ones are half there.
pub const COVER_ROOM: f32 = 0.02;
/// The most a scene is zoomed in to keep the frame inside its Gaussians;
/// past it the scene cannot be drawn. They stop at the picture's edge, so
/// the sway needs some: never this much but for Gaussians made wrong.
pub const COVER_MOST: f32 = 4.0;
/// The most the Gaussians' texture is enlarged over the resolution they
/// were made at.
pub const SHARPEST: f32 = 2.0;
/// What every Gaussian is widened by at the resolution they were made at,
/// pixels squared: none is thinner than about a pixel there, so the
/// surface shows no gaps. Scaled with the texture's resolution.
pub const LOW_PASS: f32 = 0.3;
/// How long before its cut the next scene's Gaussians are read.
pub const CLOUD_AHEAD: f64 = 8.0;

/// A frame's camera as the Gaussians' shaders read it (`splats.wgsl`'s
/// `View`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SplatCamera {
    /// The turn from the scene to the camera, a row each, the move after
    /// it in the fourth.
    pub rows: [[f32; 4]; 3],
    /// The focal lengths, then the middle, the texture's pixels.
    pub k: [f32; 4],
    /// The texture's width and height; the count of Gaussians (filled in
    /// as they are drawn); unused.
    pub size: [u32; 4],
    /// What every Gaussian is widened by ([`LOW_PASS`] at the texture's
    /// resolution); unused.
    pub widen: [f32; 4],
}

/// How a scene is drawn from its Gaussians, decided as it starts: them,
/// and how much the camera zooms in to keep inside them (1 or more).
#[derive(Clone, Debug)]
pub struct Plan {
    /// The Gaussians.
    pub cloud: Arc<Cloud>,
    /// The depth the camera turns about ([`subject_depth`]).
    pub middle: f32,
    /// The zoom in for their cover.
    pub cover: f32,
    /// The share of the swing it swings ([`SWING_SHARES`]).
    pub swing: f32,
}

/// A frame of a scene drawn from its Gaussians: their camera, the zoom the
/// picture under them is read at (as the Gaussians frame it), and how much
/// larger than their texture the window shows it (1 and up: the beat's
/// push, the thump, the punch).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    /// The Gaussians' camera.
    pub camera: SplatCamera,
    /// The zoom the picture under them is read at.
    pub zoom: f32,
    /// How much larger than their texture the window shows it.
    pub enlarge: f32,
}

/// The sway's turn at `at` seconds into the song, radians: its share
/// ([`super::scenes::sway`]) of the fullest, [`SWAY`].
pub fn sway_yaw(at: f64) -> f32 {
    super::scenes::sway(at) * SWAY
}

/// The scene to camera turn of a camera moved `dolly` in towards the
/// point `middle` ahead and turned `yaw` and tipped `pitch` about it (to
/// its right, from above, for positive ones); and where the camera is.
fn pose(yaw: f32, pitch: f32, middle: f32, dolly: f32) -> ([[f32; 3]; 3], [f32; 3]) {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    // The tip after the turn; each row a camera axis in the scene.
    let rows = [
        [cy, 0.0, sy],
        [sp * sy, cp, -sp * cy],
        [-cp * sy, sp, cp * cy],
    ];
    let r = middle - dolly;
    let eye = [0, 1, 2].map(|k| [0.0, 0.0, middle][k] - r * rows[2][k]);
    (rows, eye)
}

/// The camera's turn and tip at `at` seconds into the song, the swing
/// where it is in its U (`swing`: across, up) and `share` of it planned:
/// the slow sway and the swing turning it, the swing tipping it.
pub fn turn(at: f64, swing: [f32; 2], share: f32) -> (f32, f32) {
    (
        sway_yaw(at) + share * SWING * swing[0],
        -share * DIP * swing[1],
    )
}

/// How the Gaussians' camera frames what the Ken Burns' camera at `cam`
/// does on the picture:
/// its zoom, how far it moves in, and the middle of its frame (shares of
/// the picture as the move enlarges it about its middle).
#[derive(Clone, Copy, Debug)]
struct Framing {
    zoom: f32,
    dolly: f32,
    centre: [f32; 2],
}

/// The Gaussians' framing of `cloud` for the Ken Burns' camera `cam`: the
/// move in makes the middle depth as much larger as the zoom leaves out,
/// and the frame's middle moves out with it, so the middle depth is framed
/// as that camera frames the picture.
fn framing((cloud, middle): (&Cloud, f32), cam: &Camera) -> Framing {
    let push = (cam.base - MARGIN).max(0.0);
    let wanted = cam.base / (MARGIN + (1.0 - DOLLY) * push);
    let dolly = (middle * (1.0 - 1.0 / wanted)).min(NEAR_DOLLY * cloud.near);
    let grow = middle / (middle - dolly);
    Framing {
        zoom: cam.base / grow,
        dolly,
        centre: [0, 1].map(|i| 0.5 + (cam.centre[i] - 0.5) * grow),
    }
}

/// Whether the camera of `cloud` moved `dolly` in, swayed and swung
/// (`share` of the swing) to either side at their fullest, tipped or not,
/// its frame `centre` (the picture's shares) seeing `extent` of the
/// picture at `zoom`, sees only what the Gaussians cover: every corner of
/// its frame, at the surface's nearest and far away, inside them (less
/// [`COVER_ROOM`]).
pub fn covers(
    (cloud, middle): (&Cloud, f32),
    (centre, extent): ([f32; 2], [f32; 2]),
    (zoom, dolly): (f32, f32),
    share: f32,
) -> bool {
    let reach = [0, 1].map(|i| (0.5 - COVER_ROOM) / cloud.focal[i]);
    let tan =
        |i: usize, side: f32| (centre[i] + side * extent[i] / (2.0 * zoom) - 0.5) / cloud.focal[i];
    let most = SWAY + share * SWING;
    let turns = [-most, most]
        .into_iter()
        .flat_map(|y| [(y, 0.0), (y, -share * DIP)]);
    for (yaw, pitch) in turns {
        let (rows, at) = pose(yaw, pitch, middle, dolly);
        for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let (tx, ty) = (tan(0, sx), tan(1, sy));
            // The ray through the corner, in the scene (the turn's rows are
            // the camera's axes).
            let dir = [0, 1, 2].map(|k| rows[0][k] * tx + rows[1][k] * ty + rows[2][k]);
            if dir[2] <= 1e-3 || cloud.near <= at[2] {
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

/// The least zoom in (1 or more, to a hundred thousandth) at which the
/// camera of `cloud` [`covers`] at `framing`, `share` of the swing; none
/// past `most`.
fn cover(
    cloud: (&Cloud, f32),
    framing: &Framing,
    extent: [f32; 2],
    (most, share): (f32, f32),
) -> Option<f32> {
    let fits = |k: f32| {
        covers(
            cloud,
            (framing.centre, extent),
            (framing.zoom * k, framing.dolly),
            share,
        )
    };
    if fits(1.0) {
        return Some(1.0);
    }
    if !fits(most) {
        return None;
    }
    let (mut lo, mut hi) = (1.0, most);
    while hi - lo > 1e-5 {
        let mid = 0.5 * (lo + hi);
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

/// How scene `index` of `cloud` is drawn from it at the camera's `speed`,
/// its subject at `focus`, the window seeing `extent` of the picture at
/// zoom 1: the most zoom in its frames need for the Gaussians to cover
/// them, all through its Ken Burns; none where any needs more than
/// [`COVER_MOST`] (it cannot be drawn). The beat is left out: it only
/// zooms in further, which only covers more.
pub fn plan(
    cloud: &Arc<Cloud>,
    (index, speed): (usize, f32),
    (focus, extent): ([f32; 2], [f32; 2]),
) -> Option<Plan> {
    let middle = subject_depth(cloud, focus);
    let planned = |share: f32| {
        let mut most = 1.0f32;
        for step in 0..=PLAN_STEPS {
            let e = step as f32 / PLAN_STEPS as f32;
            // Long after the cut, no beat: the Ken Burns alone.
            let cam = camera((index, e, 60.0), (0.0, 0.0, speed), (focus, extent));
            most = most.max(cover(
                (cloud, middle),
                &framing((cloud, middle), &cam),
                extent,
                (COVER_MOST, share),
            )?);
        }
        Some(Plan {
            cloud: Arc::clone(cloud),
            middle,
            cover: most,
            swing: share,
        })
    };
    let last = SWING_SHARES.len() - 1;
    (SWING_SHARES.into_iter().enumerate())
        .find_map(|(i, share)| planned(share).filter(|p| i == last || p.cover <= SWING_COVER))
}

/// The depth of `cloud`'s subject at `focus` (the picture's shares): what
/// the camera turns about, so the subject stays put and the near and far
/// move against it. Never further than the surface's middle nor nearer
/// than its nearest: a far sky never swings the foreground wide.
pub fn subject_depth(cloud: &Cloud, focus: [f32; 2]) -> f32 {
    (cloud.depth_about(focus, SUBJECT_REACH))
        .min(cloud.middle)
        .max(cloud.near)
}

/// The texture Gaussians made at `made_at` ([`Cloud::made_at`]) are drawn
/// into for a `window` of pixels seeing `extent` of the picture at zoom 1,
/// and its resolution against theirs: what the window sees at the least
/// zoom ([`MARGIN`]) at the window's resolution, but no more than
/// [`SHARPEST`] times theirs (and no less than a quarter of it).
pub fn texture_size(extent: [f32; 2], window: (u32, u32), made_at: [u32; 2]) -> ((u32, u32), f32) {
    let made = made_at.map(|v| v.max(1) as f32);
    let share = [0, 1].map(|i| made[i] * extent[i] / MARGIN);
    let scale = (window.0 as f32 / share[0])
        .min(window.1 as f32 / share[1])
        .clamp(0.25, SHARPEST);
    let side = |i: usize| ((share[i] * scale).round() as u32).max(16);
    ((side(0), side(1)), scale)
}

/// The frame of `plan` at `at` seconds into the song, the swing where it
/// is in its U (`swing`: across, up), the Ken Burns' camera at `cam`, the window
/// of `window` pixels seeing `extent` of the picture at zoom 1.
pub fn shot(
    plan: &Plan,
    cam: &Camera,
    (extent, window): ([f32; 2], (u32, u32)),
    (at, swing): (f64, [f32; 2]),
) -> Shot {
    let cloud = &plan.cloud;
    let framing = framing((cloud, plan.middle), cam);
    let zoom = framing.zoom * plan.cover;
    let base = cam.base * plan.cover;
    let (yaw, pitch) = turn(at, swing, plan.swing);
    let pose = pose(yaw, pitch, plan.middle, framing.dolly);
    let total = cam.zoom + base - cam.base;
    Shot {
        camera: lens(cloud, pose, (zoom, framing.centre), (extent, window)),
        zoom: total,
        enlarge: (total / base).max(1.0),
    }
}

/// `cloud`'s camera at `(rows, eye)` (the scene to camera turn, where it
/// is) drawing into its texture for a window of `window` pixels that sees
/// `extent` of the picture at zoom 1, here at `zoom` about `centre` (the
/// picture's shares).
fn lens(
    cloud: &Cloud,
    (rows, eye): ([[f32; 3]; 3], [f32; 3]),
    (zoom, centre): (f32, [f32; 2]),
    (extent, window): ([f32; 2], (u32, u32)),
) -> SplatCamera {
    let (size, scale) = texture_size(extent, window, cloud.made_at);
    let px = [size.0 as f32, size.1 as f32];
    let mut k = [0.0; 4];
    for i in 0..2 {
        let per = px[i] * zoom / extent[i];
        let low = centre[i] - extent[i] / (2.0 * zoom);
        k[i] = cloud.focal[i] * per;
        k[2 + i] = (0.5 - low) * per;
    }
    let row = |r: usize| {
        let t = -(rows[r][0] * eye[0] + rows[r][1] * eye[1] + rows[r][2] * eye[2]);
        [rows[r][0], rows[r][1], rows[r][2], t]
    };
    SplatCamera {
        rows: [row(0), row(1), row(2)],
        k,
        size: [size.0, size.1, 0, 0],
        widen: [LOW_PASS * scale.max(1.0).powi(2), 0.0, 0.0, 0.0],
    }
}

/// A camera moved by hand (the Story tab's viewer): turned `yaw` and
/// tipped `pitch` (radians: to its right, from above) about the point at
/// the middle depth ahead, `dolly` in (a share of the way there), moved
/// across so the scene moves `pan` on screen (shares of the picture at the
/// middle depth).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Free {
    /// The turn, radians.
    pub yaw: f32,
    /// The tip, radians.
    pub pitch: f32,
    /// The move across, shares of the picture.
    pub pan: [f32; 2],
    /// The move in, a share of the way to the middle depth.
    pub dolly: f32,
}

/// How the picture shows to a camera moved by hand ([`Free::flat`]): at
/// what zoom about which middle (its shares) it is read, as the picture's
/// shader reads it (`SceneLook`'s `cam` and `view`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flat {
    /// The zoom.
    pub zoom: f32,
    /// The middle seen.
    pub centre: [f32; 2],
}

impl Free {
    /// The picture as the scene's middle depth shows to this camera, so
    /// the two stay one there: moved in `dolly` of the way, what is there
    /// is enlarged by 1 / (1 − `dolly`), about the window's middle; moved
    /// across, it moves `pan` with it. The turn and the tip are left out
    /// (a flat picture cannot turn): it stays as it is under them.
    pub fn flat(&self) -> Flat {
        Flat {
            zoom: 1.0 / (1.0 - self.dolly).max(1e-3),
            centre: [0.5 - self.pan[0], 0.5 - self.pan[1]],
        }
    }
}

/// `cloud`'s camera at `free`, the window of `window` pixels seeing
/// `extent` of the picture: at rest the picture's own camera framing the
/// picture as it fills the window (zoom 1, nothing moved).
pub fn free_shot(
    cloud: &Cloud,
    free: Free,
    (extent, window): ([f32; 2], (u32, u32)),
) -> SplatCamera {
    let (rows, mut eye) = pose(
        free.yaw,
        free.pitch,
        cloud.middle,
        cloud.middle * free.dolly,
    );
    for i in 0..2 {
        let across = free.pan[i] * cloud.middle / cloud.focal[i].max(1e-6);
        for (k, e) in eye.iter_mut().enumerate() {
            *e -= across * rows[i][k];
        }
    }
    lens(cloud, (rows, eye), (1.0, [0.5; 2]), (extent, window))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_view;
