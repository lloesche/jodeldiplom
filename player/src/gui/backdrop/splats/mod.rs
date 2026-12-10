//! A story scene drawn from its Gaussians ([`crate::work::scenes::cloud`]):
//! a real camera in the scene, the picture's own in the middle of its
//! move, making one slow move through each scene, a 3D Ken Burns: the Ken
//! Burns' camera on the picture pushing in or out and looking from one
//! subject to the next ([`super::scenes::camera`], [`super::scenes::Way`])
//! while the camera turns about the subjects' depth ([`subject_depth`]),
//! one way all through the scene ([`ARC`] at the most, never faster than
//! [`TURN_FASTEST`], so a short scene turns less rather than faster),
//! paced by the beat ([`super::glide`]). Each scene makes as much of the
//! turn as its Gaussians cover ([`plan`]).
//!
//! The Ken Burns' push is part a dolly towards the depth turned about,
//! part a zoom ([`DOLLY`]), the dolly never more than a little of the way
//! to the nearest surface ([`NEAR_DOLLY`]); its look moves what the camera
//! frames. The turn keeps what is at the subjects' depth put while the
//! near and far move against each other; with two subjects at different
//! depths, the depth turned about goes from the first's to the next's.
//! The beat's push and the kick drum's thump move the camera in on from
//! there ([`Camera::beat`]): what is at the depth turned about grows as the
//! picture would, the near more and the far less, so every kick shows the
//! scene's depth; never more than [`BEAT_NEAR`] of the way on to the
//! nearest surface, the rest of it zoomed. A cut's punch zooms the final
//! picture. [`parallax`] tells how much of the depth a move shows.
//!
//! The window never sees past the Gaussians, which stop at the picture's
//! edges. Whether they do is worked out once a scene ([`plan`]), over its
//! whole move: where they do not, the turn is made smaller, as much as it
//! takes for them to cover it zoomed in no more than [`MOVE_COVER`]; where
//! even the camera not turning needs more, the camera is zoomed in by the
//! least that makes them, the same all through the scene; where that would
//! be more than [`COVER_MOST`], the scene cannot be drawn (the loading
//! screen shows through it, [`super::loading`]).
//!
//! That is where a scene's limits were not measured. Where they were
//! ([`crate::work::scenes::limits`], as its story was prepared: how far
//! the camera may turn, tip, move across, up or down and in from the
//! picture's own camera before the frame shows too much of what the
//! Gaussians get wrong), the scene is
//! framed as the Story tab's drag view framed it, never zoomed in for
//! cover (what the window sees past them is the picture far away,
//! [`super::skybox`]), and the move is held within them each way instead
//! ([`plan`], [`within`]): as much of the push made by moving in as stays
//! within its most in, the rest zoomed, then as much of the turn as keeps
//! the turn, the tip and the move across it makes within theirs, the beat
//! at its most included. The move's way and pace stay as they are.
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
pub mod quality;
pub mod sort;
pub mod view;

use std::sync::Arc;

use super::glide::QUICKEST;
use super::pulse::{GROW_MOST, THUMP_MOST};
use super::scenes::{camera, overrun, way, Camera, ARC_DEGREES, MARGIN, TEMPO};
use crate::core::story_limits::{Axis, Limits};
use crate::core::story_tab::Orbit as HandOrbit;
use crate::work::scenes::cloud::Cloud;

/// The most the camera turns over a scene, radians end to end
/// ([`ARC_DEGREES`]).
pub const ARC: f32 = ARC_DEGREES * std::f32::consts::PI / 180.0;
/// The fastest the camera turns, radians a beat, where a glide is
/// quickest ([`QUICKEST`]): half the turn the beat once swung it by (3.5°
/// in four beats).
pub const TURN_FASTEST: f32 = 0.5 * 3.5 * std::f32::consts::PI / 180.0 / 4.0;
/// How many steps through a scene's move its plan looks at.
pub const PLAN_STEPS: u32 = 40;
/// How many times the plan halves the room it looks for the turn's share
/// in.
pub const PLAN_HALVINGS: u32 = 14;
/// The most a scene is zoomed in to make room for its turn: past it the
/// turn is made smaller, a calmer scene better than one seen up close.
pub const MOVE_COVER: f32 = 1.3;
/// How far about each of the scene's subjects its depth is looked for, a
/// share of the picture ([`Cloud::depth_about`]).
pub const SUBJECT_REACH: f32 = 0.1;
/// The share of the Ken Burns' push made by moving the camera in (the
/// rest by zooming).
pub const DOLLY: f32 = 0.5;
/// The most the camera moves in, a share of the way to the nearest
/// surface: that grows by a ninth at the most.
pub const NEAR_DOLLY: f32 = 0.1;
/// The most the beat moves the camera in on from the Ken Burns', a share
/// of the way on to the nearest surface: that grows by a twelfth at the
/// most with a kick.
pub const BEAT_NEAR: f32 = 0.08;
/// How far inside the Gaussians' outer edge the frame stays at the least,
/// a share of the picture: their last ones are half there.
pub const COVER_ROOM: f32 = 0.02;
/// The most a scene is zoomed in to keep the frame inside its Gaussians;
/// past it the scene cannot be drawn. They stop at the picture's edge, so
/// the Ken Burns' look needs some: never this much but for Gaussians made
/// wrong.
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
    /// resolution); whether the draw measures slivers (1, else 0:
    /// [`quality`], off in the game's frames); the least spread a sliver is
    /// measured against ([`LOW_PASS`] at the texture's own resolution);
    /// unused.
    pub widen: [f32; 4],
}

/// The camera's turn over a scene's move: the depths it turns about at
/// the move's start and end, and its turn over the whole move (radians:
/// to its right, from above), half before the middle and half after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    /// The depths turned about at the start and the end.
    pub middle: [f32; 2],
    /// The turn over the whole move.
    pub turn: [f32; 2],
}

impl Orbit {
    /// The camera's turn, tip and the depth it turns about `e` of the way
    /// through the move (0 to 1; on at the same rate past either end): the
    /// picture's own camera in the middle.
    pub fn at(&self, e: f32) -> (f32, f32, f32) {
        let from_middle = e - 0.5;
        let middle = self.middle[0] + (self.middle[1] - self.middle[0]) * e.clamp(0.0, 1.0);
        (
            self.turn[0] * from_middle,
            self.turn[1] * from_middle,
            middle,
        )
    }
}

/// How a scene is drawn from its Gaussians, decided as it starts: them,
/// the camera's turn over its move (as much of it as they cover), and how
/// much the camera zooms in to keep inside them (1 or more).
#[derive(Clone, Debug)]
pub struct Plan {
    /// The Gaussians.
    pub cloud: Arc<Cloud>,
    /// The camera's turn.
    pub orbit: Orbit,
    /// The share of its whole turn the scene makes (0 to 1).
    pub share: f32,
    /// The zoom in for their cover.
    pub cover: f32,
    /// The share of the Ken Burns' and the beat's push made by moving the
    /// camera in, of what [`DOLLY`] and [`BEAT_NEAR`] have it make (1: all;
    /// less where the scene's limits hold it, the zoom making the rest).
    pub dolly: f32,
}

/// A frame of a scene drawn from its Gaussians: their camera, the zoom the
/// picture under them is read at (as the Gaussians frame it), and how much
/// larger than their texture the window shows it (1 and up: the punch, and
/// what of the beat the camera's move in leaves, [`BEAT_NEAR`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    /// The Gaussians' camera.
    pub camera: SplatCamera,
    /// The zoom the picture under them is read at.
    pub zoom: f32,
    /// How much larger than their texture the window shows it.
    pub enlarge: f32,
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

/// How the Gaussians' camera frames what the Ken Burns' camera at `cam`
/// does on the picture:
/// its zoom, how far it moves in, how much the beat's part of that grows
/// the middle depth, and the middle of its frame (shares of the picture as
/// the moves enlarge it about its middle).
#[derive(Clone, Copy, Debug)]
struct Framing {
    zoom: f32,
    dolly: f32,
    beat: f32,
    centre: [f32; 2],
}

/// The Gaussians' framing of `cloud` for the Ken Burns' camera `cam`: the
/// move in makes the middle depth as much larger as the zoom leaves out,
/// then the beat's ([`Camera::beat`]) as much larger again as the beat
/// zooms (no further than [`BEAT_NEAR`] has it), and the frame's middle
/// moves out with them, so the middle depth is framed as that camera
/// frames the picture.
fn framing((cloud, middle): (&Cloud, f32), cam: &Camera) -> Framing {
    framing_by((cloud, middle), cam, 1.0)
}

/// [`framing`] with kept of its moves in made by moving in (0 to 1), the
/// zoom making the rest ([`Plan::dolly`]).
fn framing_by((cloud, middle): (&Cloud, f32), cam: &Camera, kept: f32) -> Framing {
    let push = (cam.base - MARGIN).max(0.0);
    let wanted = cam.base / (MARGIN + (1.0 - DOLLY) * push);
    let dolly = kept * (middle * (1.0 - 1.0 / wanted)).min(NEAR_DOLLY * cloud.near);
    let grow = middle / (middle - dolly);
    let ahead = middle - dolly;
    let on =
        kept * (ahead * cam.beat / (cam.base + cam.beat)).min(BEAT_NEAR * (cloud.near - dolly));
    let beat = ahead / (ahead - on);
    Framing {
        zoom: cam.base / grow,
        dolly: dolly + on,
        beat,
        centre: [0, 1].map(|i| 0.5 + (cam.centre[i] - 0.5) * grow * beat),
    }
}

/// Whether the camera of `cloud` moved `dolly` in towards `middle` and
/// turned and tipped `(yaw, pitch)` about it, its frame `centre` (the
/// picture's shares) seeing `extent` of the picture at `zoom`, sees only
/// what the Gaussians cover: every corner of its frame, at the surface's
/// nearest and far away, inside them (less [`COVER_ROOM`]).
pub fn covers(
    (cloud, middle): (&Cloud, f32),
    (centre, extent): ([f32; 2], [f32; 2]),
    (zoom, dolly): (f32, f32),
    (yaw, pitch): (f32, f32),
) -> bool {
    let reach = [0, 1].map(|i| (0.5 - COVER_ROOM) / cloud.focal[i]);
    let tan =
        |i: usize, side: f32| (centre[i] + side * extent[i] / (2.0 * zoom) - 0.5) / cloud.focal[i];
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
    true
}

/// A step of a scene's move as its plan looks at it: how far through the
/// move it is, and the Ken Burns' camera there.
struct Step {
    e: f32,
    cam: Camera,
}

/// The least zoom in (1 or more, to a hundred thousandth) at which the
/// camera of `cloud` [`covers`] at every one of `steps` turned as `orbit`
/// has it, the window seeing `extent` of the picture at zoom 1; none past
/// `most`.
fn cover(cloud: &Cloud, steps: &[Step], orbit: &Orbit, extent: [f32; 2], most: f32) -> Option<f32> {
    let mut need = 1.0f32;
    for step in steps {
        let (yaw, pitch, middle) = orbit.at(step.e);
        let framing = framing((cloud, middle), &step.cam);
        let fits = |k: f32| {
            covers(
                (cloud, middle),
                (framing.centre, extent),
                (framing.zoom * k, framing.dolly),
                (yaw, pitch),
            )
        };
        if fits(need) {
            continue;
        }
        if !fits(most) {
            return None;
        }
        let (mut lo, mut hi) = (need, most);
        while hi - lo > 1e-5 {
            let mid = 0.5 * (lo + hi);
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        need = hi;
    }
    Some(need)
}

/// How scene `index` of `cloud`, shown `long` seconds, is drawn from it at
/// the camera's `speed`, its `subjects` (the largest first), the window
/// seeing `extent` of the picture at zoom 1. Its whole turn is [`ARC`], or
/// less where the scene is short (never faster than [`TURN_FASTEST`]),
/// the way its look goes ([`super::scenes::way`]); it makes the most share
/// of it (to [`PLAN_HALVINGS`] halvings) whose frames, all through its
/// move and a little past either end ([`overrun`]), its Gaussians cover
/// zoomed in no more than [`MOVE_COVER`]; where none does, it does not
/// turn, zoomed in as far as that takes. None where that is more than
/// [`COVER_MOST`] (it cannot be drawn). Each step is looked at with the
/// beat at its most too ([`super::scenes::BEAT_MOST`]): the camera moved
/// in as far as it ever is, its frame's middle moved out with it. Where
/// the scene's limits were measured ([`Cloud::limits`]), held within them
/// instead ([`limited`]).
pub fn plan(
    cloud: &Arc<Cloud>,
    (index, speed, long): (usize, f32, f64),
    (subjects, extent): (&[[f32; 2]], [f32; 2]),
) -> Option<Plan> {
    let way = way(index, subjects, speed);
    let middle = way.subjects.map(|s| subject_depth(cloud, s));
    let beats = long as f32 * speed * TEMPO.0 / 60.0;
    let arc = ARC.min(TURN_FASTEST / QUICKEST * beats);
    let room = overrun(long);
    let steps: Vec<Step> = (0..=PLAN_STEPS)
        .flat_map(|k| {
            let e = -room + (1.0 + 2.0 * room) * k as f32 / PLAN_STEPS as f32;
            // Long after the cut: the Ken Burns alone, and the beat at its
            // most on top.
            [(0.0, 0.0), (GROW_MOST, THUMP_MOST)].map(|(kick, thump)| {
                let cam = camera((index, e, 60.0), (kick, thump, speed), (&way, extent));
                Step { e, cam }
            })
        })
        .collect();
    let orbit = |share: f32| Orbit {
        middle,
        turn: [arc * share * way.turn[0], -arc * share * way.turn[1]],
    };
    if let Some(limits) = &cloud.limits {
        return Some(limited(cloud, limits, &steps, &orbit));
    }
    let fits = |share: f32| cover(cloud, &steps, &orbit(share), extent, MOVE_COVER).is_some();
    let share = if fits(1.0) {
        1.0
    } else if !fits(0.0) {
        0.0
    } else {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..PLAN_HALVINGS {
            let mid = 0.5 * (lo + hi);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let orbit = orbit(share);
    Some(Plan {
        cloud: Arc::clone(cloud),
        cover: cover(cloud, &steps, &orbit, extent, COVER_MOST)?,
        orbit,
        share,
        dolly: 1.0,
    })
}

/// How a scene whose Gaussians' `limits` were measured is drawn, its move
/// looked at in `steps` and turned as `orbit` has it for each share: framed
/// as the Story tab's drag view framed it as they were judged, never zoomed
/// in to keep the frame inside the Gaussians (their holes show the picture
/// far away, [`super::skybox`]); its camera held within the limits each
/// way of each move ([`within`], [`LIMIT_ROOM`] of them) all through the
/// move, the beat at its most included. First the share of the push made
/// by moving in ([`Plan::dolly`]: the most, to [`PLAN_HALVINGS`] halvings,
/// whose move in stays within its most with the camera not turning), then
/// the most share of the turn with it (its tip, and the move across that
/// turning about the subjects' depth rather than the middle one makes).
fn limited(
    cloud: &Arc<Cloud>,
    limits: &Limits,
    steps: &[Step],
    orbit: &dyn Fn(f32) -> Orbit,
) -> Plan {
    let fits = |share: f32, kept: f32| {
        let orbit = orbit(share);
        steps.iter().all(|step| {
            let (yaw, pitch, middle) = orbit.at(step.e);
            let framing = framing_by((cloud, middle), &step.cam, kept);
            let seen = orbit_of(cloud, pose(yaw, pitch, middle, framing.dolly));
            within(limits, &seen, LIMIT_ROOM)
        })
    };
    let most = |fits: &dyn Fn(f32) -> bool| {
        if fits(1.0) {
            return 1.0;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..PLAN_HALVINGS {
            let mid = 0.5 * (lo + hi);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let dolly = most(&|kept| fits(0.0, kept));
    let share = most(&|share| fits(share, dolly));
    Plan {
        cloud: Arc::clone(cloud),
        orbit: orbit(share),
        share,
        cover: 1.0,
        dolly,
    }
}

/// How far within a scene's limits karaoke's camera keeps, a share of
/// each: the plan looks at its move in steps, and between two the camera
/// may go a little further than at either.
pub const LIMIT_ROOM: f32 = 0.98;

/// Whether `o` is within `room` of `limits` each way of each move (to a
/// millionth: the picture's own camera is within any).
pub fn within(limits: &Limits, o: &HandOrbit, room: f32) -> bool {
    Axis::ALL.into_iter().all(|a| {
        let (lo, hi) = limits.of(a);
        let v = a.of(o);
        v >= lo * room - 1e-6 && v <= hi * room + 1e-6
    })
}

/// Where the camera at `(rows, eye)` (the scene to camera turn, where it
/// is) is as the Story tab's camera moved by hand would be there
/// ([`free_shot`], [`crate::core::story_tab::Orbit`]'s units): the same turn
/// and tip, then the move in towards the middle depth and across that
/// bring it there. Turning about a nearer depth than the middle is turning
/// about the middle and moving across.
pub fn orbit_of(cloud: &Cloud, (rows, eye): ([[f32; 3]; 3], [f32; 3])) -> HandOrbit {
    let m = cloud.middle.max(1e-6);
    let v = [eye[0], eye[1], eye[2] - cloud.middle];
    let dot = |r: [f32; 3]| r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
    HandOrbit {
        yaw: rows[0][2].atan2(rows[0][0]).to_degrees(),
        pitch: rows[2][1].clamp(-1.0, 1.0).asin().to_degrees(),
        pan: [0, 1].map(|i| -dot(rows[i]) * cloud.focal[i] / m),
        dolly: 1.0 + dot(rows[2]) / m,
    }
}

/// [`orbit_of`] of the camera `camera` draws with.
pub fn orbit_of_camera(cloud: &Cloud, camera: &SplatCamera) -> HandOrbit {
    let r = camera.rows;
    let rows = [0, 1, 2].map(|i| [r[i][0], r[i][1], r[i][2]]);
    let eye = [0, 1, 2].map(|k| -(0..3).map(|i| r[i][k] * r[i][3]).sum::<f32>());
    orbit_of(cloud, (rows, eye))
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

/// The frame of `plan` `e` of the way through its move
/// ([`super::scenes::progress`]), the Ken Burns' camera at `cam` (as far
/// through), the window of `window` pixels seeing `extent` of the picture
/// at zoom 1.
pub fn shot(plan: &Plan, cam: &Camera, (extent, window): ([f32; 2], (u32, u32)), e: f32) -> Shot {
    let cloud = &plan.cloud;
    let (yaw, pitch, middle) = plan.orbit.at(e);
    let framing = framing_by((cloud, middle), cam, plan.dolly);
    let zoom = framing.zoom * plan.cover;
    let pose = pose(yaw, pitch, middle, framing.dolly);
    // What the beat and the punch add, a growth over the Ken Burns'.
    let grows = cam.zoom / cam.base;
    Shot {
        camera: lens(cloud, pose, (zoom, framing.centre), (extent, window)),
        zoom: cam.base * plan.cover * grows,
        enlarge: (grows / framing.beat).max(1.0),
    }
}

/// How much of the scene's depth a change of its camera shows: how far,
/// from one frame to the other, the far moves against the subject and
/// against the nearest, shares of the window's width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Parallax {
    /// The far against the subject (the background sliding behind it).
    pub behind: f32,
    /// The far against the nearest.
    pub across: f32,
}

/// The [`Parallax`] from the frame of `plan` at `from` to the one at `to`
/// (each the Ken Burns' camera there and how far through the move), the
/// window of `window` pixels seeing `extent` of the picture at zoom 1: of
/// points on the picture's own camera's line of sight through its point
/// `at` (its shares), at the depth turned about at the move's start, at
/// the surface's farthest ([`Cloud::far`]) and at its nearest. The move's
/// is from its start to its end through the picture's middle; a kick's,
/// from before it to its height, off the middle (straight ahead the camera
/// moving in moves nothing across). A point behind either camera counts as
/// not moved.
pub fn parallax(
    plan: &Plan,
    [from, to]: [(&Camera, f32); 2],
    (extent, window): ([f32; 2], (u32, u32)),
    at: [f32; 2],
) -> Parallax {
    let cloud = &plan.cloud;
    let views = [from, to].map(|(cam, e)| {
        let shot = shot(plan, cam, (extent, window), e);
        view::SceneCamera::of_shot(&shot, window)
    });
    let width = window.0.max(1) as f32;
    let moved = |z: f32| {
        let p = [0, 1].map(|i| (at[i] - 0.5) / cloud.focal[i] * z);
        let seen = views
            .each_ref()
            .map(|v| v.project([p[0], p[1], z]).map(|q| q.at));
        match seen {
            [Some(a), Some(b)] => [b[0] - a[0], b[1] - a[1]],
            _ => [0.0; 2],
        }
    };
    let [subject, far, near] = [plan.orbit.middle[0], cloud.far(), cloud.near].map(moved);
    let against = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) / width;
    Parallax {
        behind: against(far, subject),
        across: against(far, near),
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
mod tests_limits;
#[cfg(test)]
mod tests_quality;
#[cfg(test)]
mod tests_view;
