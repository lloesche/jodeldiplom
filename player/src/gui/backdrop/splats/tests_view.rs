//! The scene's camera as the window sees it ([`super::view`]) and the
//! Gaussians' depth ([`super::gpu`], [`super::depth`]): on the processor,
//! a point projected and back; through the whole backdrop on the GPU, a
//! few coloured blobs in front of a wall, each landing where the camera
//! says, at the depth it says, hiding the wall behind it.

use std::sync::Arc;

use super::view::SceneCamera;
use super::*;
use crate::gui::backdrop::scenes::{camera, way, Camera};
use crate::work::scenes::cloud::GpuSplat;

/// A cloud like a real scene's: its middle 5 m ahead, its nearest 3 m, a
/// 768 × 448 picture, seen 55 degrees across.
fn scene_like(splats: Vec<GpuSplat>) -> Cloud {
    let fx = 0.5 / (27.5f32.to_radians()).tan();
    Cloud {
        focal: [fx, fx * 768.0 / 448.0],
        middle: 5.0,
        near: 3.0,
        made_at: [768, 448],
        splats,
        ..Cloud::default()
    }
}

/// A 1440p window.
const WINDOW: (u32, u32) = (2560, 1440);

/// The frames looked at: seconds into the song (two scenes of 20 s), the
/// beat's push and the kick drum's thump. Near either end of a scene's
/// move and between, the beat and the thump moving the camera in or not,
/// and just after a cut, its punch enlarging the texture.
const POSES: [(f64, f32, f32); 5] = [
    (2.0, 0.06, 0.02),
    (37.0, 0.0, 0.0),
    (9.0, 0.03, 0.0),
    (16.0, 0.0, 0.03),
    (20.02, 0.0, 0.0),
];

/// The Ken Burns' camera of scene `index` `e` through its move, `since`
/// seconds after its cut, the beat's push `kick`, the kick drum's
/// `thump`, its subject at (0.6, 0.4).
fn ken_burns(
    (index, e, since): (usize, f32, f32),
    (kick, thump): (f32, f32),
    extent: [f32; 2],
) -> Camera {
    let way = way(index, &[[0.6, 0.4]], 1.0);
    camera((index, e, since), (kick, thump, 1.0), (&way, extent))
}

/// Through a scene's move at each of [`POSES`] (scene 0 before 20 s, 1
/// after), `cloud` planned at `extent`: each frame's shot.
fn shots(plan: &Plan, extent: [f32; 2]) -> Vec<(Shot, Camera)> {
    POSES
        .iter()
        .map(|&(at, kick, thump)| {
            let index = usize::from(at >= 20.0);
            let since = (at % 20.0) as f32;
            let e = since / 20.0;
            let cam = ken_burns((index, e, since), (kick, thump), extent);
            (shot(plan, &cam, (extent, WINDOW), e), cam)
        })
        .collect()
}

/// A point projected lands back on itself unprojected at its depth, and a
/// window's point unprojected projects back onto it; a metre across the
/// view there is as many pixels as the projection says; behind the camera
/// nothing is seen.
#[test]
fn a_point_projected_unprojects_back_onto_itself() {
    let extent = [1.0, 0.964];
    let cloud = Arc::new(scene_like(Vec::new()));
    let plan = plan(&cloud, (0, 1.0, 20.0), (&[[0.6, 0.4]], extent)).expect("planned");
    let mut enlarged = false;
    for (shot, _) in shots(&plan, extent) {
        enlarged |= shot.enlarge > 1.01;
        let view = SceneCamera::of_shot(&shot, WINDOW);
        for p in [
            [0.0, 0.0, 5.0],
            [-1.2, 0.4, 3.1],
            [0.9, -0.6, 8.0],
            [2.0, 1.0, 20.0],
        ] {
            let seen = view.project(p).expect("ahead");
            let back = view.unproject(seen.at, seen.depth);
            for i in 0..3 {
                assert!((back[i] - p[i]).abs() < 1e-4 * p[2], "{p:?}: {back:?}");
            }
            // A centimetre along the camera's own across.
            let across = view.camera().rows[0];
            let q = [0, 1, 2].map(|k| p[k] + 0.01 * across[k]);
            let moved = view.project(q).expect("ahead").at[0] - seen.at[0];
            assert!(
                (moved - 0.01 * seen.scale).abs() < 0.01 * seen.scale * 0.01,
                "{p:?}: {moved} {}",
                seen.scale
            );
        }
        for at in [[0.0, 0.0], [1280.5, 720.5], [2559.0, 100.0]] {
            let p = view.unproject(at, 4.0);
            let seen = view.project(p).expect("ahead");
            assert!((seen.at[0] - at[0]).abs() < 1e-2 && (seen.at[1] - at[1]).abs() < 1e-2);
            assert!((seen.depth - 4.0).abs() < 1e-4);
        }
        // Behind the camera: nothing.
        let eye = view.eye();
        let ahead = view.camera().rows[2];
        let behind = [0, 1, 2].map(|k| eye[k] - ahead[k]);
        assert!(view.project(behind).is_none());
        let from = view.unproject([640.0, 360.0], 0.0);
        assert!(
            (0..3).all(|i| (from[i] - eye[i]).abs() < 1e-4),
            "{from:?} {eye:?}"
        );
    }
    assert!(enlarged, "the punch enlarges some");
}

/// Unturned (in the middle of the move), a point of the middle depth shows
/// on the window where the picture's point it is in front of shows: the
/// picture read at the frame's whole zoom (the beat's and all) about the
/// Ken Burns' middle
/// (as `the_camera_frames_the_middle_depth_as_the_picture_s_camera_frames_the_picture`
/// has it in the texture, here enlarged onto the window).
#[test]
fn the_middle_depth_shows_on_the_window_where_the_picture_does() {
    let extent = [1.0, 0.964];
    let cloud = Arc::new(scene_like(Vec::new()));
    let plan = plan(&cloud, (0, 1.0, 20.0), (&[[0.6, 0.4]], extent)).expect("planned");
    for (index, e, kick) in [(0, 0.0, 0.0), (1, 0.3, 0.05), (2, 0.8, 0.1), (3, 1.0, 0.0)] {
        let cam = ken_burns((index, e, 5.0), (kick, 0.0), extent);
        let shot = shot(&plan, &cam, (extent, WINDOW), 0.5);
        let view = SceneCamera::of_shot(&shot, WINDOW);
        let window = [WINDOW.0 as f32, WINDOW.1 as f32];
        for share in [[0.3, 0.4], [0.5, 0.5], [0.62, 0.55]] {
            let middle = plan.orbit.middle[0];
            let p = [0, 1].map(|i| (share[i] - 0.5) / cloud.focal[i] * middle);
            let seen = view.project([p[0], p[1], middle]).expect("ahead");
            for i in 0..2 {
                let want = ((share[i] - cam.centre[i]) * shot.zoom / extent[i] + 0.5) * window[i];
                assert!(
                    (seen.at[i] - want).abs() < 0.05,
                    "{index} {e} {share:?}: {:?} {want}",
                    seen.at
                );
            }
            // Ahead by the middle depth, less the little the camera moved
            // in, the beat's move on from there with it.
            let moved_in = middle - seen.depth;
            let most = (NEAR_DOLLY + BEAT_NEAR) * cloud.near;
            assert!((-1e-4..=most + 1e-4).contains(&moved_in), "{moved_in}");
        }
    }
}

/// A blob of the glue test: its middle as a share of the picture and its
/// depth, its colour.
type Blob = ([f32; 3], [f32; 3]);

/// The blobs in front of the wall: green, blue, magenta and cyan, each its
/// own depth, none over another.
const BLOBS: [Blob; 4] = [
    ([0.3, 0.35, 3.0], [0.0, 1.0, 0.0]),
    ([0.7, 0.38, 3.6], [0.0, 0.0, 1.0]),
    ([0.38, 0.68, 4.2], [1.0, 0.0, 1.0]),
    ([0.64, 0.64, 3.3], [0.0, 1.0, 1.0]),
];
/// How far the wall is, metres.
const WALL: f32 = 5.0;
/// Each blob's spread, metres.
const SPREAD: f32 = 0.06;

/// The blobs ([`BLOBS`]) in front of an orange wall at [`WALL`] reaching
/// well past the picture's edges, as a cloud: and each blob's middle in
/// the scene.
fn blobs_and_wall() -> (Arc<Cloud>, Vec<[f32; 3]>) {
    let base = scene_like(Vec::new());
    let f = base.focal;
    let at = |u: f32, v: f32, z: f32| [(u - 0.5) / f[0] * z, (v - 0.5) / f[1] * z, z];
    let (cols, rows) = (120, 80);
    let mut splats: Vec<GpuSplat> = (0..cols * rows)
        .map(|i| {
            let u = -0.15 + 1.3 * (i % cols) as f32 / (cols - 1) as f32;
            let v = -0.15 + 1.3 * (i / cols) as f32 / (rows - 1) as f32;
            let s = 0.05f32 * 0.05;
            let flat = 0.01f32 * 0.01;
            GpuSplat::new(
                at(u, v, WALL),
                [s, 0.0, 0.0, s, 0.0, flat],
                0.99,
                [1.0, 0.5, 0.0],
            )
        })
        .collect();
    let s = SPREAD * SPREAD;
    let middles: Vec<[f32; 3]> = BLOBS.iter().map(|(p, _)| at(p[0], p[1], p[2])).collect();
    for (m, (_, colour)) in middles.iter().zip(BLOBS) {
        splats.push(GpuSplat::new(*m, [s, 0.0, 0.0, s, 0.0, s], 1.0, colour));
    }
    (Arc::new(Cloud { splats, ..base }), middles)
}

/// A story of two grey scenes of 20 s each, the first maker's Gaussians
/// none read yet.
fn grey_story() -> Arc<crate::work::scenes::Story> {
    use crate::work::scenes::clouds::Clouds;
    use crate::work::scenes::splats::Maker;
    use crate::work::scenes::{Ready, Story};
    let size = (192u32, 112u32);
    let scene = |k: usize| Ready {
        span: (k as f64 * 20.0, k as f64 * 20.0 + 20.0),
        size,
        picture: vec![[40u8, 40, 40, 255]; (size.0 * size.1) as usize].concat(),
        shape_size: (size.0 / 2, size.1 / 2),
        shape: vec![[128u8, 0, 0, 255]; (size.0 * size.1 / 4) as usize].concat(),
        subjects: vec![[0.5, 0.5]],
        palette: Vec::new(),
    };
    let hashes: Vec<String> = (0..2).map(|k| format!("s{k}")).collect();
    let story = Story::new(&hashes, (0..2).map(scene).collect());
    Arc::new(story.with_clouds(Clouds::of(Maker::ALL[0], Vec::new())))
}

/// An `R32Float` texture read back, row by row.
fn read_depth(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<f32> {
    let (w, h) = (t.width(), t.height());
    let row = (w * 4).div_ceil(256) * 256;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &out,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(h),
            },
        },
        t.size(),
    );
    queue.submit([encoder.finish()]);
    let slice = out.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("mapped"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU done");
    let bytes = slice.get_mapped_range().expect("mapped").to_vec();
    (0..w * h)
        .map(|i| {
            let at = ((i / w) * row + (i % w) * 4) as usize;
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        })
        .collect()
}

/// Which blob's colour (its place in [`BLOBS`]) a window's pixel shows,
/// the wall's orange (4), or neither (a mix at an edge): by which channels
/// are high and which low, the shade and the grade leaving that.
fn colour_of(p: u32) -> Option<usize> {
    let [r, g, b] = [(p >> 16) & 255, (p >> 8) & 255, p & 255];
    let (hi, lo) = (|c: u32| c >= 150, |c: u32| c <= 70);
    let kinds = [
        lo(r) && hi(g) && lo(b),
        lo(r) && lo(g) && hi(b),
        hi(r) && lo(g) && hi(b),
        lo(r) && hi(g) && hi(b),
        hi(r) && lo(b),
    ];
    kinds.iter().position(|&k| k)
}

/// The glue: blobs in front of a wall drawn through the whole backdrop as
/// the window draws it, at frames across the scenes' moves, the camera
/// moved in by the Ken Burns and the texture enlarged by the beat. Each
/// blob's middle, projected by the frame's [`SceneCamera`], lands within a
/// pixel of the middle of the blob's colour on the window; the depth there
/// reads the blob's depth; a point of the wall straight behind it projects
/// onto the same pixel, farther, and reads the blob's depth too (the wall
/// hidden); a point of the wall clear of the blobs reads the wall's. The
/// depths read back at those points are the texture's own.
///
/// The depth is within 5 cm: a blob's middle covers 99 % of its pixel, so
/// the wall behind (at most 2 m further) weighs in by 1 % of that and less
/// as the pixel is a little off the middle, and the half floats the sum is
/// made in round by a few millimetres more.
#[test]
fn what_is_placed_in_the_scene_lands_where_the_gaussians_show_it() {
    use crate::gui::backdrop::scenes::Showing;
    use crate::gui::backdrop::{music, pulse, BackdropFrame, Cue, Visualiser};
    let Some(mut gpu) = super::super::tests_viewer::offscreen() else {
        return;
    };
    let (cloud, middles) = blobs_and_wall();
    let story = grey_story();
    let clouds = (story.clouds(crate::work::scenes::splats::Maker::ALL[0])).expect("the maker's");
    let showing = Showing::new(Arc::clone(&story), None);
    let window = (480u32, 270u32);
    let size = [window.0 as f32, window.1 as f32];
    let base = Visualiser::default().step(&Cue::default(), window, 1.0 / 60.0);
    let mut enlarged = false;
    for (at, kick, thump) in POSES {
        // The beat at its strongest where the pose has one.
        let strong = if kick + thump > 0.0 { 1.0 } else { 0.0 };
        let felt = music::Felt {
            tier: strong,
            flare: strong,
            beat: pulse::Beat {
                beat: strong,
                downbeat: strong,
                thump: strong,
            },
            ..music::Felt::default()
        };
        // The scene's Gaussians read as it shows (one scene's at a time).
        clouds.put(usize::from(at >= 20.0), Some(Arc::clone(&cloud)));
        let scene = showing.frame(at, &felt, window, crate::theme::Grade::NONE);
        let frame = BackdropFrame {
            scene,
            ..base.clone()
        };
        // Under the loading screen there is none.
        let covered = BackdropFrame {
            cover: 1.0,
            ..frame.clone()
        };
        assert!(covered.scene_camera(window).is_none());
        let view = frame
            .scene_camera(window)
            .expect("drawn from its Gaussians");
        let shown_share = frame
            .scene
            .as_ref()
            .expect("a scene")
            .splats
            .as_ref()
            .expect("planned");
        enlarged |= shown_share.look.splat[0] < 0.99;
        gpu.set_backdrop(Some(&frame), window.0, window.1);
        let shown = gpu.show_frame(window.0, window.1).expect("a frame");
        let depth = {
            let ((device, queue), pass) = gpu.backdrop();
            assert!(pass.scene_depth().is_some());
            let t = pass.splats().depth_texture().expect("drawn");
            assert_eq!([t.width() as f32, t.height() as f32], view.texture());
            read_depth(device, queue, t)
        };
        let tex = view.texture();
        let depth_at = |p: [f32; 2]| {
            let t = view.to_texture(p);
            let x = (t[0].max(0.0) as usize).min(tex[0] as usize - 1);
            let y = (t[1].max(0.0) as usize).min(tex[1] as usize - 1);
            depth[y * tex[0] as usize + x]
        };
        let mut asked = Vec::new();
        for (k, m) in middles.iter().enumerate() {
            let seen = view.project(*m).expect("ahead");
            // The middle of the blob's colour on the window, near where the
            // camera says.
            let (mut sum, mut n) = ([0.0f32; 2], 0.0f32);
            for y in (seen.at[1] as i32 - 40).max(0)..(seen.at[1] as i32 + 40).min(window.1 as i32)
            {
                for x in
                    (seen.at[0] as i32 - 40).max(0)..(seen.at[0] as i32 + 40).min(window.0 as i32)
                {
                    if colour_of(shown[(y as u32 * window.0 + x as u32) as usize]) == Some(k) {
                        sum = [sum[0] + x as f32 + 0.5, sum[1] + y as f32 + 0.5];
                        n += 1.0;
                    }
                }
            }
            assert!(n > 20.0, "{at} blob {k}: {n} pixels at {:?}", seen.at);
            let middle = [sum[0] / n, sum[1] / n];
            assert!(
                (middle[0] - seen.at[0]).abs() < 1.0 && (middle[1] - seen.at[1]).abs() < 1.0,
                "{at} blob {k}: shown at {middle:?}, projected to {:?}",
                seen.at
            );
            let d = depth_at(seen.at);
            assert!(
                (d - seen.depth).abs() < 0.05,
                "{at} blob {k}: {d} {}",
                seen.depth
            );
            // The wall straight behind it: on the same pixel, farther, hidden.
            let eye = view.eye();
            let ray = [0, 1, 2].map(|i| m[i] - eye[i]);
            let s = (WALL - eye[2]) / ray[2];
            let wall = [0, 1, 2].map(|i| eye[i] + s * ray[i]);
            let behind = view.project(wall).expect("ahead");
            assert!(
                (behind.at[0] - seen.at[0]).abs() < 1e-2
                    && (behind.at[1] - seen.at[1]).abs() < 1e-2
            );
            assert!(behind.depth > seen.depth + 0.5);
            assert!(
                (depth_at(behind.at) - seen.depth).abs() < 0.05,
                "{at} blob {k} hides the wall"
            );
            asked.push(seen.at);
        }
        // The wall well clear of the blobs: its own depth. (Within a few
        // spreads of a blob its faint fringe, too faint to see, still pulls
        // the depth a little nearer: the depth is weighed by how much each
        // shows.)
        for (u, v) in [(0.5, 0.5), (0.2, 0.8), (0.9, 0.12)] {
            let at_window = [u * size[0], v * size[1]];
            let p = view.unproject(at_window, 1.0);
            let eye = view.eye();
            let ray = [0, 1, 2].map(|i| p[i] - eye[i]);
            let wall = [0, 1, 2].map(|i| eye[i] + (WALL - eye[2]) / ray[2] * ray[i]);
            let seen = view.project(wall).expect("ahead");
            assert_eq!(
                colour_of(shown[(at_window[1] as u32 * window.0 + at_window[0] as u32) as usize]),
                Some(4)
            );
            let d = depth_at(seen.at);
            assert!(
                (d - seen.depth).abs() < 0.05,
                "{at} wall at {u} {v}: {d} {}",
                seen.depth
            );
            asked.push(seen.at);
        }
        // Read back at those points: the texture's own depths.
        gpu.probe_depths(Some(&view), &asked);
        let back = gpu.depths().expect("read back");
        assert_eq!(back.at, asked);
        let want: Vec<f32> = asked.iter().map(|&p| depth_at(p)).collect();
        assert_eq!(back.depth, want, "{at}");
    }
    assert!(enlarged, "the punch enlarges some frames");
    // No scene: nothing read.
    gpu.probe_depths(None, &[[10.0, 10.0]]);
    assert!(gpu.depths().is_none());
}
