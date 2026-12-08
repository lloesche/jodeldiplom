//! The Gaussians' camera and their drawing: the camera framing the middle
//! depth as the Ken Burns' camera frames the picture, its sway and its cover;
//! on the GPU, a few Gaussians drawn as the reference's maths draws them,
//! and the depth sort sorting.

use std::sync::Arc;

use super::gpu::SplatStage;
use super::sort::Sorter;
use super::*;
use crate::gui::backdrop::scenes::camera;
use crate::work::scenes::cloud::{covariance, GpuSplat};
use crate::work::scenes::clouds::Clouds;
use crate::work::scenes::splats::Maker;

/// A device on the GPU (none: skipped, or failed where `JODEL_REQUIRE_GPU=1`
/// asks for one).
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    jodel_testkit::gpu::gpu()
}

/// A cloud like a real scene's: its middle 5 m ahead, its nearest 2.5 m,
/// a 768 × 448 picture, seen 55 degrees across.
fn scene_like(splats: Vec<GpuSplat>) -> Cloud {
    let fx = 0.5 / (27.5f32.to_radians()).tan();
    Cloud {
        focal: [fx, fx * 768.0 / 448.0],
        middle: 5.0,
        near: 2.5,
        made_at: [768, 448],
        splats,
        ..Cloud::default()
    }
}

/// Where the camera sees the scene's point `p`, its texture's pixels.
fn seen(camera: &SplatCamera, p: [f32; 3]) -> [f32; 2] {
    let r = camera.rows;
    let q = [0, 1, 2].map(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + r[i][3]);
    [
        camera.k[0] * q[0] / q[2] + camera.k[2],
        camera.k[1] * q[1] / q[2] + camera.k[3],
    ]
}

/// `cloud` planned as scene 0 at the camera's own speed, its subject in
/// the middle.
fn planned(cloud: Cloud, extent: [f32; 2]) -> Option<Plan> {
    plan(&Arc::new(cloud), (0, 1.0), ([0.5; 2], extent))
}

/// A 1440p window.
const WINDOW: (u32, u32) = (2560, 1440);

#[test]
fn the_camera_frames_the_middle_depth_as_the_picture_s_camera_frames_the_picture() {
    let extent = [1.0, 0.964];
    let plan = planned(scene_like(Vec::new()), extent).expect("planned");
    assert!(
        plan.cover > 1.0 && plan.cover <= COVER_MOST,
        "covered, swung, by zooming in: {}",
        plan.cover
    );
    let cloud = &plan.cloud;
    for (index, e) in [(0, 0.0), (1, 0.3), (2, 0.8), (3, 1.0)] {
        let cam = camera((index, e, 5.0), (0.0, 0.0, 1.0), ([0.6, 0.4], extent));
        // Unswayed (on the sway's zero), a point of the middle depth shows
        // where the Ken Burns' camera shows the picture's point it is in front
        // of.
        let shot = shot(&plan, &cam, (extent, WINDOW), (0.0, [0.0; 2]));
        let size = [shot.camera.size[0] as f32, shot.camera.size[1] as f32];
        for share in [[0.3, 0.4], [0.5, 0.5], [0.62, 0.55]] {
            let p = [0, 1].map(|i| (share[i] - 0.5) / cloud.focal[i] * cloud.middle);
            let at = seen(&shot.camera, [p[0], p[1], cloud.middle]);
            for i in 0..2 {
                // Zoomed in by the cover, about the frame's middle.
                let want = (share[i] - cam.centre[i]) * cam.base * plan.cover / extent[i] + 0.5;
                let got = at[i] / size[i];
                assert!(
                    (got - want).abs() < 1e-3,
                    "{index} {e} {share:?}: {got} {want}"
                );
            }
        }
        // The beat, the thump and the punch only enlarge it.
        let base = cam.base * plan.cover;
        assert!(shot.enlarge >= 1.0 && (shot.zoom / shot.enlarge - base).abs() < 1e-4);
    }
}

#[test]
fn the_camera_sways_about_the_middle_depth_once_in_forty_seconds() {
    assert_eq!(sway_yaw(0.0), 0.0);
    assert!((sway_yaw(10.0) - SWAY).abs() < 1e-6 && (sway_yaw(30.0) + SWAY).abs() < 1e-6);
    assert!((sway_yaw(50.0) - sway_yaw(10.0)).abs() < 1e-6);
    let extent = [1.0, 0.964];
    let plan = planned(scene_like(Vec::new()), extent).expect("planned");
    let cam = camera((0, 0.5, 5.0), (0.0, 0.0, 1.0), ([0.5, 0.5], extent));
    let still = shot(&plan, &cam, (extent, WINDOW), (0.0, [0.0; 2])).camera;
    let swayed = shot(&plan, &cam, (extent, WINDOW), (10.0, [0.0; 2])).camera;
    // The middle depth's middle stays put, the near moves one way, the far
    // the other, each a few pixels.
    let mid = [0.0, 0.0, plan.cloud.middle];
    let (a, b) = (seen(&still, mid), seen(&swayed, mid));
    assert!((a[0] - b[0]).abs() < 1e-3, "{a:?} {b:?}");
    let near = seen(&swayed, [0.0, 0.0, 2.5])[0] - seen(&still, [0.0, 0.0, 2.5])[0];
    let far = seen(&swayed, [0.0, 0.0, 20.0])[0] - seen(&still, [0.0, 0.0, 20.0])[0];
    assert!(
        near * far < 0.0 && near.abs() > 2.0 && far.abs() > 2.0,
        "{near} {far}"
    );
}

/// Swung to one end, the camera turns about the middle depth by the
/// swing's fullest more than the sway alone, and sinks to look up at
/// it: the middle stays put, the far moves against the near across, and
/// the far shows lower than the near (seen from below).
#[test]
fn the_swing_turns_and_tips_the_camera_about_the_middle_depth() {
    let extent = [1.0, 0.964];
    let plan = planned(scene_like(Vec::new()), extent).expect("planned");
    assert_eq!(plan.swing, 1.0, "room for all of it");
    assert_eq!(turn(0.0, [1.0, 1.0], 1.0), (SWING, -DIP));
    assert_eq!(turn(0.0, [1.0, 1.0], 0.5), (SWING / 2.0, -DIP / 2.0));
    let cam = camera((0, 0.5, 5.0), (0.0, 0.0, 1.0), ([0.5, 0.5], extent));
    let still = shot(&plan, &cam, (extent, WINDOW), (0.0, [0.0; 2])).camera;
    let swung = shot(&plan, &cam, (extent, WINDOW), (0.0, [1.0, 1.0])).camera;
    let mid = [0.0, 0.0, plan.cloud.middle];
    let (a, b) = (seen(&still, mid), seen(&swung, mid));
    assert!(
        (a[0] - b[0]).abs() < 1e-2 && (a[1] - b[1]).abs() < 1e-2,
        "{a:?} {b:?}"
    );
    let moved = |p: [f32; 3]| {
        let (s, w) = (seen(&still, p), seen(&swung, p));
        [w[0] - s[0], w[1] - s[1]]
    };
    let (near, far) = (moved([0.0, 0.0, 2.5]), moved([0.0, 0.0, 20.0]));
    assert!(
        near[0] * far[0] < 0.0 && near[0].abs() > 10.0,
        "{near:?} {far:?}"
    );
    assert!(far[1] > 0.0 && near[1] < 0.0, "{near:?} {far:?}");
}

/// Every frame of a planned scene, its camera as drawn (moved in, swayed
/// either way), sees only what the Gaussians cover; the zoom in for it is
/// the same all through the scene; a scene whose Gaussians cannot cover it
/// within [`COVER_MOST`] is not drawn from them.
#[test]
fn the_frame_never_sees_past_the_gaussians() {
    let extent = [1.0, 0.964];
    let (mut zoomed, mut shares) = (Vec::new(), Vec::new());
    for near in [2.5, 1.0, 0.6] {
        let cloud = Arc::new(Cloud {
            near,
            ..scene_like(Vec::new())
        });
        for index in 0..6 {
            let focus = [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]][index % 3];
            let Some(plan) = plan(&cloud, (index, 1.3), (focus, extent)) else {
                continue;
            };
            zoomed.push(plan.cover);
            for step in 0..=40 {
                let e = step as f32 / 40.0;
                let cam = camera((index, e, 60.0), (0.0, 0.0, 1.3), (focus, extent));
                let f = framing((&cloud, plan.middle), &cam);
                let zoom = f.zoom * plan.cover * 1.0001;
                assert!(
                    covers(
                        (&cloud, plan.middle),
                        (f.centre, extent),
                        (zoom, f.dolly),
                        plan.swing
                    ),
                    "{near} {index} {e}"
                );
            }
            shares.push((near, plan.swing));
        }
    }
    // A far foreground swings all of it; a nearer less.
    assert!(
        shares.iter().any(|s| s.1 == 1.0) && shares.iter().any(|s| s.1 < 1.0),
        "{shares:?}"
    );
    assert!(
        zoomed.iter().all(|&z| (1.0..=COVER_MOST).contains(&z))
            && zoomed.iter().any(|&z| z != zoomed[0]),
        "{zoomed:?}"
    );
    // The zoom in covers it while the sway turns little in front of it,
    // not where a foreground is near.
    let at = |near| Cloud {
        near,
        ..scene_like(Vec::new())
    };
    let far = planned(at(5.0), extent).expect("covered by zooming in");
    assert!(far.cover > 1.0 && far.cover <= COVER_MOST, "{}", far.cover);
    assert!(
        planned(at(0.3), extent).is_none(),
        "no room past the picture"
    );
}

/// A foreground far nearer than the middle depth grows by no more than a
/// ninth as the camera moves in; the zoom makes up the rest of the push.
#[test]
fn the_camera_moves_in_only_a_little_towards_a_near_foreground() {
    let extent = [1.0, 0.964];
    let cloud = Cloud {
        near: 0.5,
        middle: 10.0,
        ..scene_like(Vec::new())
    };
    for e in [0.0, 0.5, 1.0] {
        let cam = camera((0, e, 60.0), (0.0, 0.0, 1.3), ([0.5; 2], extent));
        let f = framing((&cloud, cloud.middle), &cam);
        let grows = cloud.near / (cloud.near - f.dolly);
        assert!((1.0..=1.112).contains(&grows), "{e}: {grows}");
        // The middle depth framed as the Ken Burns' camera frames the picture.
        let middle = f.zoom * cloud.middle / (cloud.middle - f.dolly);
        assert!(
            (middle - cam.base).abs() < 1e-4,
            "{e}: {middle} {}",
            cam.base
        );
    }
}

/// The texture: the window's share of the picture, at most twice the
/// Gaussians' own resolution.
#[test]
fn the_texture_is_as_sharp_as_the_window_up_to_twice_the_gaussians() {
    let extent = [1.0, 0.964];
    let (big, k) = texture_size(extent, WINDOW, [768, 448]);
    assert_eq!(k, SHARPEST);
    assert!(big.0 > 1300 && big.0 < 1400, "{big:?}");
    let (small, k) = texture_size(extent, (640, 360), [768, 448]);
    assert!(k < 1.0 && small.0 <= 640, "{small:?} {k}");
}

/// `t` (its size `size`, half floats) read back: its pixels, four floats
/// each.
fn read(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<[f32; 4]> {
    let (w, h) = (t.width(), t.height());
    let row = (w * 8).div_ceil(256) * 256;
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
    let bytes = map(device, &out);
    (0..w * h)
        .map(|i| {
            let at = ((i / w) * row + (i % w) * 8) as usize;
            [0, 1, 2, 3].map(|c| {
                let k = at + c * 2;
                half(u16::from_le_bytes([bytes[k], bytes[k + 1]]))
            })
        })
        .collect()
}

/// `buffer`'s bytes, once the GPU is done.
fn map(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("mapped"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU done");
    let bytes = slice.get_mapped_range().expect("mapped").to_vec();
    buffer.unmap();
    bytes
}

/// A half float's value.
fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let m = f32::from(h & 0x3ff);
    let e = i32::from((h >> 10) & 0x1f);
    sign * if e == 0 {
        m * 2f32.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}

/// `cloud` sent over whole into `stage`, drawn by `camera`, read back.
fn draw_into(
    gpu: &(wgpu::Device, wgpu::Queue),
    stage: &mut SplatStage,
    cloud: &Arc<Cloud>,
    camera: &SplatCamera,
) -> Vec<[f32; 4]> {
    let (device, queue) = (&gpu.0, &gpu.1);
    let mut scene = stage.hold(device, None, cloud).expect("held");
    while !scene.ready() {
        scene.send(queue);
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    stage.render((device, queue), &mut encoder, &scene, camera);
    queue.submit([encoder.finish()]);
    read(device, queue, stage.texture().expect("drawn"))
}

/// `cloud` drawn by `camera` and read back.
fn drawn(gpu: &(wgpu::Device, wgpu::Queue), cloud: Cloud, camera: &SplatCamera) -> Vec<[f32; 4]> {
    let mut stage = SplatStage::new(&gpu.0, &gpu.1);
    draw_into(gpu, &mut stage, &Arc::new(cloud), camera)
}

/// The camera at the origin looking along +z into a texture of `size`,
/// its focal length `f` pixels, its middle the texture's, widening each
/// Gaussian by `widen`.
fn straight(size: (u32, u32), f: [f32; 2], widen: f32) -> SplatCamera {
    SplatCamera {
        rows: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        k: [f[0], f[1], size.0 as f32 / 2.0, size.1 as f32 / 2.0],
        size: [size.0, size.1, 0, 0],
        widen: [widen, 0.0, 0.0, 0.0],
    }
}
/// A Gaussian for [`reference`]: its middle, covariance, opacity, colour.
type Gauss = ([f32; 3], [f32; 6], f32, [f32; 3]);

/// The reference's maths on the processor: the camera at the origin, the
/// Gaussians `g` (middle, spread, opacity, colour) drawn nearest first
/// into each pixel of `size`.
fn reference(g: &[Gauss], size: (u32, u32), f: f32) -> Vec<[f32; 4]> {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let (cx, cy) = (w / 2.0, h / 2.0);
    let mut order: Vec<usize> = (0..g.len()).collect();
    order.sort_by(|&a, &b| g[a].0[2].total_cmp(&g[b].0[2]));
    let proj: Vec<_> = (order.iter())
        .map(|&i| {
            let (m, s, o, c) = g[i];
            let z = m[2];
            let j = [
                [f / z, 0.0, -f * m[0] / (z * z)],
                [0.0, f / z, -f * m[1] / (z * z)],
            ];
            let sm = [[s[0], s[1], s[2]], [s[1], s[3], s[4]], [s[2], s[4], s[5]]];
            let js = |r: usize, col: usize| (0..3).map(|k| j[r][k] * sm[k][col]).sum::<f32>();
            let q = |a: usize, b: usize| (0..3).map(|k| js(a, k) * j[b][k]).sum::<f32>();
            let (a, b, cc) = (q(0, 0) + 0.3, q(0, 1), q(1, 1) + 0.3);
            let det = a * cc - b * b;
            let centre = [f * m[0] / z + cx, f * m[1] / z + cy];
            (centre, [cc / det, -b / det, a / det], o, c)
        })
        .collect();
    (0..size.0 * size.1)
        .map(|i| {
            let p = [(i % size.0) as f32 + 0.5, (i / size.0) as f32 + 0.5];
            let (mut col, mut t) = ([0.0f32; 3], 1.0f32);
            for (centre, conic, o, c) in &proj {
                let d = [p[0] - centre[0], p[1] - centre[1]];
                let power = -0.5 * (conic[0] * d[0] * d[0] + conic[2] * d[1] * d[1])
                    - conic[1] * d[0] * d[1];
                let alpha = (o * power.exp()).min(0.99);
                if power > 0.0 || alpha < 1.0 / 255.0 {
                    continue;
                }
                for k in 0..3 {
                    col[k] += t * alpha * c[k];
                }
                t *= 1.0 - alpha;
            }
            [col[0], col[1], col[2], 1.0 - t]
        })
        .collect()
}

/// Once drawn, the stage lets its texture and what it worked in go when
/// cleared, and the scenes' shader reads its clear texel again.
#[test]
fn the_stage_lets_everything_go_when_cleared() {
    let Some(gpu) = device() else {
        return;
    };
    let cloud = Arc::new(scene_like(vec![GpuSplat::new(
        [0.0, 0.0, 5.0],
        [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
        0.9,
        [1.0, 0.5, 0.0],
    )]));
    let mut stage = SplatStage::new(&gpu.0, &gpu.1);
    draw_into(
        &gpu,
        &mut stage,
        &cloud,
        &straight((64, 32), [60.0, 60.0], LOW_PASS),
    );
    assert!(stage.texture().is_some() && stage.works());
    let generation = stage.generation();
    stage.clear();
    assert!(stage.texture().is_none() && !stage.works());
    assert_ne!(stage.generation(), generation);
}

/// A few Gaussians drawn on the GPU as the reference's maths draws them:
/// a red one in front of a blue one overlapping it, a green one stretched
/// and turned, one faint one, one behind the camera (not drawn): each pixel
/// within a few thousandths (half floats), the red's middle red over a
/// little blue, the corners empty.
#[test]
fn a_few_gaussians_draw_as_the_reference_draws_them() {
    let Some(gpu) = device() else {
        return;
    };
    let size = (64, 48);
    let f = 60.0;
    let turned = [0.924, 0.0, 0.0, 0.383];
    let g = vec![
        (
            [0.0, 0.0, 2.0],
            covariance([0.06; 3], [1.0, 0.0, 0.0, 0.0]),
            0.8,
            [1.0, 0.0, 0.0],
        ),
        (
            [0.1, 0.05, 3.0],
            covariance([0.15; 3], [1.0, 0.0, 0.0, 0.0]),
            0.9,
            [0.0, 0.0, 1.0],
        ),
        (
            [-0.4, 0.2, 2.5],
            covariance([0.2, 0.03, 0.05], turned),
            0.7,
            [0.1, 0.9, 0.2],
        ),
        (
            [0.3, -0.25, 2.2],
            covariance([0.04; 3], [1.0, 0.0, 0.0, 0.0]),
            0.02,
            [1.0, 1.0, 1.0],
        ),
    ];
    let mut splats: Vec<GpuSplat> = (g.iter())
        .map(|&(m, c, o, rgb)| GpuSplat::new(m, c, o, rgb))
        .collect();
    splats.push(GpuSplat::new(
        [0.0, 0.0, -1.0],
        [0.1, 0.0, 0.0, 0.1, 0.0, 0.1],
        1.0,
        [1.0; 3],
    ));
    let got = drawn(&gpu, scene_like(splats), &straight(size, [f, f], LOW_PASS));
    let want = reference(&g, size, f);
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        for c in 0..4 {
            worst = worst.max((a[c] - b[c]).abs());
        }
    }
    assert!(worst < 4e-3, "off by {worst}");
    let middle = got[(24 * 64 + 32) as usize];
    assert!(
        middle[0] > 0.6 && middle[2] > 0.02 && middle[2] < 0.3 && middle[1] < 0.01,
        "{middle:?}"
    );
    assert_eq!(got[0], [0.0; 4]);
    assert_eq!(got[got.len() - 1], [0.0; 4]);
}

/// A small random number generator for the tests.
fn rng(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 16) as u32
}

/// The depth sort on the GPU against a stable sort on the processor: keys
/// with many alike (their order kept) and some with high bits the sort
/// leaves alone, a count not a whole number of blocks.
#[test]
fn the_depth_sort_sorts_stably() {
    let Some((device, queue)) = device() else {
        return;
    };
    let sorter = Sorter::new(&device);
    for (n, spread) in [
        (100_003u32, 5000u32),
        (4096, 1 << 24),
        (1, 7),
        (300_000, 1 << 24),
    ] {
        let mut seed = 0x1234_5678_9abc_def0 ^ u64::from(n);
        let pairs: Vec<[u32; 2]> = (0..n)
            .map(|i| {
                [
                    (rng(&mut seed) % spread) | (rng(&mut seed) & 0xff00_0000),
                    i,
                ]
            })
            .collect();
        let sorting = sorter.sorting(&device, n);
        queue.write_buffer(sorting.start(), 0, bytemuck::cast_slice(&pairs));
        let mut encoder = device.create_command_encoder(&Default::default());
        sorter.sort(&queue, &mut encoder, &sorting, n);
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(n) * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(sorting.sorted(), 0, &out, 0, u64::from(n) * 8);
        queue.submit([encoder.finish()]);
        let got: Vec<[u32; 2]> = bytemuck::cast_slice(&map(&device, &out)).to_vec();
        let mut want = pairs.clone();
        want.sort_by_key(|p| p[0] & 0xff_ffff);
        assert!(got == want, "{n} pairs not sorted as they should be");
    }
}

/// A cloud as large as SHARP's (some 1.2 M Gaussians) on a grid of its
/// own (1536 × 800): drawn by the picture's camera at its grid, every
/// pixel covered in its colour; then a 1440p window's frames through a
/// scene planned within [`COVER_MOST`], moving and swaying, every pixel of
/// the texture covered too. The texture follows the cloud's own grid.
#[test]
fn a_sharp_sized_cloud_on_its_own_grid_draws_whole() {
    let Some(gpu) = device() else {
        return;
    };
    let (w, h) = (1536u32, 800u32);
    let fx = 0.5 / (27.5f32.to_radians()).tan();
    let fy = fx * w as f32 / h as f32;
    let z = 5.0;
    // A pixel of the grid in metres, at the depth; each Gaussian a little
    // wider than its pixel, flat.
    let s2 = (0.7 * z / (fx * w as f32)).powi(2);
    let splats: Vec<GpuSplat> = (0..w * h)
        .map(|i| {
            let u = ((i % w) as f32 + 0.5) / w as f32;
            let v = ((i / w) as f32 + 0.5) / h as f32;
            let m = [(u - 0.5) / fx * z, (v - 0.5) / fy * z, z];
            GpuSplat::new(m, [s2, 0.0, 0.0, s2, 0.0, s2 * 0.01], 0.95, [1.0, 0.5, 0.0])
        })
        .collect();
    assert!(splats.len() > 1_200_000);
    let cloud = Arc::new(Cloud {
        focal: [fx, fy],
        middle: z,
        near: z,
        made_at: [w, h],
        splats,
        ..Cloud::default()
    });
    let mut stage = SplatStage::new(&gpu.0, &gpu.1);
    let camera = straight((w, h), [fx * w as f32, fy * h as f32], LOW_PASS);
    let got = draw_into(&gpu, &mut stage, &cloud, &camera);
    assert_eq!(got.len(), (w * h) as usize);
    let holes = got.iter().filter(|p| p[3] < 0.5).count();
    assert_eq!(holes, 0, "at its grid");
    let middle = got[(h / 2 * w + w / 2) as usize];
    assert!(
        middle[0] > 0.9 && (middle[1] - 0.5).abs() < 0.05 && middle[2] < 0.01,
        "{middle:?}"
    );
    // A 1440p window's frames, the camera moving and swaying.
    let fill = crate::gui::backdrop::scenes::look::fill(
        (WINDOW.0 as f32, WINDOW.1 as f32),
        (w as f32, h as f32),
    );
    let extent = [fill[0], fill[1]];
    let planned = plan(&cloud, (0, 1.0), ([0.5; 2], extent)).expect("covered");
    assert!((1.0..=COVER_MOST).contains(&planned.cover));
    for k in [0u32, 7, 13, 20] {
        let cam = camera_at(k, extent);
        let swing = [[1.0, 1.0], [-1.0, 1.0], [0.0, 0.0], [0.6, 0.36]][k as usize % 4];
        let shot = shot(
            &planned,
            &cam,
            (extent, WINDOW),
            (f64::from(k) * 2.0, swing),
        );
        let got = draw_into(&gpu, &mut stage, &cloud, &shot.camera);
        let size = texture_size(extent, WINDOW, cloud.made_at).0;
        assert_eq!(got.len(), (size.0 * size.1) as usize);
        let holes = got.iter().filter(|p| p[3] < 0.5).count();
        assert_eq!(holes, 0, "frame {k}: {size:?}");
    }
}

/// The Ken Burns' camera `k` twentieths through scene 0, its subject in the
/// middle.
fn camera_at(k: u32, extent: [f32; 2]) -> crate::gui::backdrop::scenes::Camera {
    camera(
        (0, k as f32 / 20.0, 1.0),
        (0.0, 0.0, 1.0),
        ([0.5; 2], extent),
    )
}

/// The scene showing's Gaussians are asked for until they are read (a
/// start, a cut to a scene not read ahead), however long that takes; once
/// read (or read as none kept), the next scene's, from
/// [`CLOUD_AHEAD`] before its cut.
#[test]
fn the_scene_showing_s_gaussians_are_asked_for_then_the_next_s() {
    use crate::gui::backdrop::scenes::Showing;
    use crate::work::scenes::{Ready, Story};
    let size = (16u32, 16u32);
    let scene = |k: usize| Ready {
        span: (k as f64 * 20.0, k as f64 * 20.0 + 20.0),
        size,
        picture: vec![0; (size.0 * size.1 * 4) as usize],
        shape_size: (8, 8),
        shape: vec![0; 8 * 8 * 4],
        focus: [0.5, 0.5],
        palette: Vec::new(),
    };
    let hashes: Vec<String> = ["a", "b", "c"].map(String::from).into();
    let story = Story::new(&hashes, (0..3).map(scene).collect());
    let story = Arc::new(story.with_clouds(Clouds::of(Maker::ALL[0], Vec::new())));
    let showing = Showing::new(Arc::clone(&story), None);
    let felt = crate::gui::backdrop::music::Felt::default();
    let clouds = story.clouds(Maker::ALL[0]).unwrap();
    // Each moment, the scene whose Gaussians are asked for then, and the
    // scene whose Gaussians are read just after it (none: none kept).
    let moments = [
        (0.0, Some(0), None),
        (2.9, Some(0), Some((0, true))),
        (5.0, None, None),
        (12.5, Some(1), Some((1, true))),
        (19.9, Some(1), None),
        (20.0, None, None),
        (35.0, Some(2), None),
        (40.0, Some(2), None),
        (59.0, Some(2), Some((2, false))),
        (59.5, None, None),
    ];
    for (at, wanted, read) in moments {
        showing.frame(at, &felt, (64, 36), crate::theme::Grade::NONE);
        assert_eq!(clouds.wanted(), wanted, "{at}");
        if let Some((index, kept)) = read {
            clouds.put(index, kept.then(|| Arc::new(scene_like(Vec::new()))));
        }
    }
}

/// The backdrop changed over in the middle of a scene: the scene planned
/// again at once from the Gaussians asked for (read as after a seek, the
/// others let go); each frame says what it is drawn from and what it waits
/// for while it is not.
#[test]
fn the_backdrop_changes_over_between_its_sources_at_once() {
    use crate::core::karaoke::Backdrop;
    use crate::gui::backdrop::scenes::{Showing, Wait};
    use crate::work::scenes::{Ready, Story};
    let size = (16u32, 16u32);
    let scene = |k: usize| Ready {
        span: (k as f64 * 20.0, k as f64 * 20.0 + 20.0),
        size,
        picture: vec![0; (size.0 * size.1 * 4) as usize],
        shape_size: (8, 8),
        shape: vec![0; 8 * 8 * 4],
        focus: [0.5, 0.5],
        palette: Vec::new(),
    };
    let hashes: Vec<String> = ["a", "b"].map(String::from).into();
    let story = Story::new(&hashes, (0..2).map(scene).collect())
        .with_clouds(Clouds::of(Maker::InfiniSplat, Vec::new()))
        .with_clouds(Clouds::of(Maker::Sharp, Vec::new()));
    let story = Arc::new(story);
    let (infini, sharp) = (
        story.clouds(Maker::InfiniSplat).expect("InfiniSplat's"),
        story.clouds(Maker::Sharp).expect("SHARP's"),
    );
    let showing = Showing::new(Arc::clone(&story), None);
    let felt = crate::gui::backdrop::music::Felt::default();
    let at = |from, t| {
        let f = (showing.frame_from(from, t, &felt, ((64, 36), crate::theme::Grade::NONE)))
            .expect("a scene");
        assert!(!f.as_picture);
        (f.splats.is_some(), f.source, f.waits)
    };
    let (infinisplat, sharp_s) = (Backdrop(Maker::InfiniSplat), Backdrop(Maker::Sharp));
    // InfiniSplat's, none read yet: not drawn while they are looked for.
    let (drawn, _, waits) = at(infinisplat, 0.0);
    assert!(!drawn && waits == Some(Wait::Reading));
    assert_eq!((infini.wanted(), sharp.wanted()), (Some(0), None));
    infini.put(0, Some(Arc::new(scene_like(Vec::new()))));
    let (drawn, source, waits) = at(infinisplat, 1.0);
    assert!(drawn && waits.is_none());
    assert_eq!(source.asked, infinisplat);
    assert!(
        source
            .cover
            .is_some_and(|c| (1.0..=COVER_MOST).contains(&c)),
        "{source:?}"
    );
    // SHARP's asked for: planned again at once, InfiniSplat's let go.
    let (drawn, _, waits) = at(sharp_s, 2.0);
    assert!(!drawn && waits == Some(Wait::Reading));
    assert_eq!((infini.wanted(), sharp.wanted()), (None, Some(0)));
    // SHARP's, on their own grid.
    sharp.put(0, Some(Arc::new(bare_cloud())));
    let (drawn, source, waits) = at(sharp_s, 2.5);
    assert!(drawn && waits.is_none());
    let cover = source.cover.expect("planned");
    assert!(cover > 1.0 && cover <= COVER_MOST, "{cover}");
    // InfiniSplat's again, read over again (let go meanwhile), read as
    // none kept: said so at once, nothing more looked for till the next
    // scene's are read ahead of its cut.
    let (drawn, _, waits) = at(infinisplat, 3.0);
    assert!(!drawn && waits == Some(Wait::Reading));
    assert_eq!((infini.wanted(), sharp.wanted()), (Some(0), None));
    infini.put(0, None);
    let (drawn, source, waits) = at(infinisplat, 3.5);
    assert!(!drawn && waits == Some(Wait::NoneMade) && source.cover.is_none());
    assert_eq!(infini.wanted(), None, "nothing to look for");
    let (_, _, waits) = at(infinisplat, 12.5);
    assert_eq!(waits, Some(Wait::NoneMade));
    assert_eq!(infini.wanted(), Some(1), "the next scene's read ahead");
    // The next scene cut to, none read by then: looked for as long as it
    // takes (the loading screen shows meanwhile), drawn once they come.
    let (drawn, _, waits) = at(infinisplat, 20.0);
    assert!(!drawn && waits == Some(Wait::Reading));
    let (drawn, _, waits) = at(infinisplat, 30.0);
    assert!(!drawn && waits == Some(Wait::Reading));
    assert_eq!(infini.wanted(), Some(1));
    infini.put(1, Some(Arc::new(scene_like(Vec::new()))));
    let (drawn, _, waits) = at(infinisplat, 30.5);
    assert!(drawn && waits.is_none());
}

/// SHARP's kind of cloud, on its own grid.
fn bare_cloud() -> Cloud {
    Cloud {
        made_at: [1536, 1024],
        ..scene_like(Vec::new())
    }
}

/// Gaussians all over the frame, orange, at one depth: they cover any
/// frame the backdrop plans.
fn orange_cloud() -> Arc<Cloud> {
    use crate::work::scenes::splats::Splats;
    let (fx, fy) = (0.96, 1.68);
    let (cols, rows) = (120, 80);
    let means: Vec<[f32; 3]> = (0..cols * rows)
        .map(|i| {
            let u = -0.15 + 1.3 * (i % cols) as f32 / (cols - 1) as f32;
            let v = -0.15 + 1.3 * (i / cols) as f32 / (rows - 1) as f32;
            [(u - 0.5) / fx * 5.0, (v - 0.5) / fy * 5.0, 5.0]
        })
        .collect();
    let n = means.len();
    let splats = Splats {
        picture: "p".into(),
        focal_x: fx,
        focal_y: fy,
        surface: n,
        grid: (768, 448),
        means,
        opacity: vec![0.99; n],
        scales: vec![[0.05, 0.05, 0.01]; n],
        rotations: vec![[1.0, 0.0, 0.0, 0.0]; n],
        colours: vec![[255, 128, 0]; n],
    };
    Arc::new(crate::work::scenes::cloud::cloud(&splats).expect("a cloud"))
}

/// A story of `n` grey scenes of 20 s each, the first maker's Gaussians
/// none read yet.
fn grey_story(n: usize) -> Arc<crate::work::scenes::Story> {
    use crate::work::scenes::{Ready, Story};
    let size = (192u32, 112u32);
    let scene = |k: usize| Ready {
        span: (k as f64 * 20.0, k as f64 * 20.0 + 20.0),
        size,
        picture: vec![[40u8, 40, 40, 255]; (size.0 * size.1) as usize].concat(),
        shape_size: (size.0 / 2, size.1 / 2),
        shape: vec![[128u8, 0, 0, 255]; (size.0 * size.1 / 4) as usize].concat(),
        focus: [0.5, 0.5],
        palette: Vec::new(),
    };
    let hashes: Vec<String> = (0..n).map(|k| format!("s{k}")).collect();
    let story = Story::new(&hashes, (0..n).map(scene).collect());
    Arc::new(story.with_clouds(Clouds::of(Maker::ALL[0], Vec::new())))
}

/// Karaoke mode's loading screen on the GPU, as the window draws it: the
/// song's cover (blue) for a second though the scene's Gaussians (orange)
/// are there from the first frame, then the scene fading in over half a
/// second (the two mixed), then the scene alone.
#[test]
fn the_loading_screen_fades_from_the_cover_into_the_scene_on_the_gpu() {
    use crate::gui::backdrop::scenes::Showing;
    use crate::gui::backdrop::{Cue, Shows, Visualiser};
    let Some(mut gpu) = super::super::tests_viewer::offscreen() else {
        return;
    };
    let story = grey_story(1);
    (story.clouds(Maker::ALL[0]).unwrap()).put(0, Some(orange_cloud()));
    let showing = Arc::new(Showing::new(Arc::clone(&story), None));
    let blue = crate::work::art::Art {
        id: 3,
        image: Arc::new(image::RgbImage::from_pixel(
            64,
            64,
            image::Rgb([40, 40, 220]),
        )),
    };
    let window = (256u32, 144u32);
    let middle = (window.1 / 2 * window.0 + window.0 / 2) as usize;
    let mut v = Visualiser::default();
    let mut seen = Vec::new();
    for k in 0..120 {
        let cue = Cue {
            shows: Shows::Story(Some(Arc::clone(&showing)), Some(blue.clone())),
            at: 5.0 + f64::from(k) / 60.0,
            drawn: gpu.scene_drawn(),
            ..Cue::default()
        };
        let frame = v.step(&cue, window, 1.0 / 60.0);
        gpu.set_backdrop(Some(&frame), window.0, window.1);
        let p = gpu.show_frame(window.0, window.1).expect("a frame")[middle];
        seen.push(([(p >> 16) & 255, (p >> 8) & 255, p & 255], frame.cover));
    }
    assert!(
        gpu.scene_drawn().is_some_and(|d| d.from_gaussians),
        "drawn from its Gaussians"
    );
    // The cover, a second and no less.
    let cover = |[r, _, b]: [u32; 3]| b > 2 * r && b > 80;
    let orange = |[r, g, b]: [u32; 3]| r >= 235 && (90..=150).contains(&g) && b <= 12;
    assert!(
        seen[..59].iter().all(|(p, c)| cover(*p) && *c == 1.0),
        "{seen:?}"
    );
    // Then the two mixed, the cover's share falling.
    let fading: Vec<_> = seen.iter().filter(|(_, c)| *c > 0.0 && *c < 1.0).collect();
    assert!((25..=31).contains(&fading.len()), "{seen:?}");
    let mixed = fading[fading.len() / 2].0;
    assert!(
        !cover(mixed) && !orange(mixed) && mixed[0] > 60,
        "{mixed:?}"
    );
    // Then the scene alone.
    assert!(
        seen[100..].iter().all(|(p, c)| orange(*p) && *c == 0.0),
        "{seen:?}"
    );
}
/// Through the whole backdrop, as the window draws it: Gaussians read ahead
/// of a scene's cut show from the cut on (orange, over a grey picture), all
/// over the window at every point of the scene, the sway at both ends and
/// the beat at its most; a scene whose Gaussians are not read yet is not
/// drawn at all (the ground shows, never its picture), and shows them
/// from the frame they are read on, however late into it.
#[test]
fn a_scene_with_gaussians_shows_them_and_one_without_the_ground() {
    use crate::gui::backdrop::scenes::Showing;
    use crate::gui::backdrop::{music, pulse, BackdropFrame, Cue, Visualiser};
    let Some(mut gpu) = super::super::tests_viewer::offscreen() else {
        return;
    };
    let cloud = orange_cloud();
    let story = grey_story(4);
    let showing = Showing::new(Arc::clone(&story), None);
    let felt = music::Felt {
        tier: 1.0,
        flare: 1.0,
        beat: pulse::Beat {
            beat: 1.0,
            downbeat: 1.0,
            thump: 1.0,
        },
        ..music::Felt::default()
    };
    let window = (256u32, 144u32);
    let base = Visualiser::default().step(&Cue::default(), window, 1.0 / 60.0);
    // The ground alone, as a frame without a scene shows it.
    gpu.set_backdrop(Some(&base), window.0, window.1);
    let ground = gpu.show_frame(window.0, window.1).expect("a frame");
    // Each moment, whether it shows the Gaussians, the scene whose
    // Gaussians it asks for (the next, near its cut; the one showing, while
    // it has none read), and the scene whose Gaussians are read just after
    // it: scene 0's just after the start, scene 1's ahead of its cut,
    // scene 2's late while it shows, scene 3's ahead of its cut.
    let moments = [
        (0.0, false, Some(0), Some(0)),
        (1.0, true, None, None),
        (10.0, true, None, None),
        (15.0, true, Some(1), Some(1)),
        (18.0, true, Some(1), None),
        (20.0, true, None, None),
        (30.0, true, None, None),
        (39.9, true, Some(2), None),
        (40.0, false, Some(2), None),
        (45.0, false, Some(2), Some(2)),
        (50.0, true, None, None),
        (55.0, true, Some(3), Some(3)),
        (58.0, true, Some(3), None),
        (60.0, true, None, None),
        (70.0, true, None, None),
    ];
    for (at, orange, wanted, read) in moments {
        let scene = showing.frame(at, &felt, window, crate::theme::Grade::NONE);
        assert_eq!(
            scene.as_ref().and_then(|s| s.splats.as_ref()).is_some(),
            orange,
            "{at}"
        );
        assert_eq!(
            story.clouds(Maker::ALL[0]).unwrap().wanted(),
            wanted,
            "{at}"
        );
        let frame = BackdropFrame {
            scene,
            ..base.clone()
        };
        gpu.set_backdrop(Some(&frame), window.0, window.1);
        let shown = gpu.show_frame(window.0, window.1).expect("a frame");
        for (i, &p) in shown.iter().enumerate() {
            let [r, g, b] = [(p >> 16) & 255, (p >> 8) & 255, p & 255];
            let (x, y) = (i as u32 % window.0, i as u32 / window.0);
            let corner = (x < 40 || x >= window.0 - 40) && (y < 30 || y >= window.1 - 30);
            if orange {
                // Orange (the corners' shade a little darker).
                let least = if corner { 190 } else { 235 };
                assert!(
                    r >= least && (90..=150).contains(&g) && b <= 12,
                    "{at}: {x} {y}: {r} {g} {b}"
                );
            } else {
                // The ground (its dithering a step either way).
                let q = ground[i];
                let [gr, gg, gb] = [(q >> 16) & 255, (q >> 8) & 255, q & 255];
                assert!(
                    r.abs_diff(gr) <= 2 && g.abs_diff(gg) <= 2 && b.abs_diff(gb) <= 2,
                    "{at}: {x} {y}: {r} {g} {b}, the ground {gr} {gg} {gb}"
                );
            }
        }
        if let Some(index) = read {
            story
                .clouds(Maker::ALL[0])
                .unwrap()
                .put(index, Some(Arc::clone(&cloud)));
        }
    }
}

/// The Story tab's camera at rest is the picture's own, the picture filling
/// the window: the scene's point under each share of the picture lands
/// where the window shows that share. Turned or tipped, the middle depth's
/// point ahead stays in the middle (it is what the camera turns about);
/// tipped from above, what lies beyond the middle comes up; moved across, the middle
/// moves by the share asked.
#[test]
fn the_free_camera_at_rest_is_the_pictures_own() {
    let cloud = scene_like(Vec::new());
    let extent = [1.0, 0.8];
    let rest = free_shot(&cloud, Free::default(), (extent, WINDOW));
    let px = [rest.size[0] as f32, rest.size[1] as f32];
    // The point at the middle depth under share (u, v) of the picture.
    let under = |u: f32, v: f32| {
        let z = cloud.middle;
        [
            (u - 0.5) * z / cloud.focal[0],
            (v - 0.5) * z / cloud.focal[1],
            z,
        ]
    };
    for (u, v) in [(0.5, 0.5), (0.2, 0.3), (0.9, 0.75)] {
        let at = seen(&rest, under(u, v));
        let want = [
            (u - (0.5 - extent[0] / 2.0)) * px[0] / extent[0],
            (v - (0.5 - extent[1] / 2.0)) * px[1] / extent[1],
        ];
        for i in 0..2 {
            assert!((at[i] - want[i]).abs() < 0.01, "{u} {v}: {at:?} {want:?}");
        }
    }
    let middle = under(0.5, 0.5);
    for (yaw, pitch) in [(0.3, 0.0), (-0.2, 0.15), (0.0, -0.3)] {
        let free = Free {
            yaw,
            pitch,
            ..Free::default()
        };
        let at = seen(&free_shot(&cloud, free, (extent, WINDOW)), middle);
        assert!((at[0] - px[0] / 2.0).abs() < 0.01 && (at[1] - px[1] / 2.0).abs() < 0.01);
    }
    // From above (up is -y), a point beyond the middle shows higher up.
    let beyond = [0.0, 0.0, 2.0 * cloud.middle];
    let above = Free {
        pitch: 0.3,
        ..Free::default()
    };
    let tipped = seen(&free_shot(&cloud, above, (extent, WINDOW)), beyond);
    assert!(tipped[1] < seen(&rest, beyond)[1]);
    let moved = Free {
        pan: [0.1, -0.05],
        ..Free::default()
    };
    let at = seen(&free_shot(&cloud, moved, (extent, WINDOW)), middle);
    assert!((at[0] - (px[0] / 2.0 + 0.1 * px[0] / extent[0])).abs() < 0.01);
    assert!((at[1] - (px[1] / 2.0 - 0.05 * px[1] / extent[1])).abs() < 0.01);
}

/// Moved in and across (and out), the picture read as [`Free::flat`] has
/// it shows each point of the middle depth where the camera shows it:
/// the window's point the Gaussians' camera puts it at reads the picture
/// at that point's own share.
#[test]
fn the_picture_moves_in_and_across_with_the_free_camera_at_the_middle_depth() {
    use crate::gui::backdrop::scenes::look;
    let cloud = scene_like(Vec::new());
    let extent = [1.0, 1.0];
    for free in [
        Free::default(),
        Free {
            dolly: 0.3,
            ..Free::default()
        },
        Free {
            dolly: 0.8,
            pan: [-0.1, 0.04],
            ..Free::default()
        },
        Free {
            dolly: -1.5,
            pan: [0.05, -0.02],
            ..Free::default()
        },
    ] {
        let camera = free_shot(&cloud, free, (extent, WINDOW));
        let px = [camera.size[0] as f32, camera.size[1] as f32];
        let flat = free.flat();
        assert!((flat.zoom - 1.0 / (1.0 - free.dolly)).abs() < 1e-6);
        for (u, v) in [(0.5, 0.5), (0.2, 0.3), (0.9, 0.75)] {
            let z = cloud.middle;
            let point = [
                (u - 0.5) * z / cloud.focal[0],
                (v - 0.5) * z / cloud.focal[1],
                z,
            ];
            let at = seen(&camera, point);
            let read = look::view(
                [at[0] / px[0], at[1] / px[1]],
                extent,
                flat.centre,
                flat.zoom,
            );
            assert!(
                (read[0] - u).abs() < 1e-4 && (read[1] - v).abs() < 1e-4,
                "{free:?} {u} {v}: {read:?}"
            );
        }
    }
}

/// A scene whose surface is mostly far (a sky, 20 m) with its subject near
/// (5 m, the middle of the picture): the camera turns about the subject,
/// and its swing is cut back where room for it would zoom in past
/// [`SWING_COVER`].
#[test]
fn the_camera_turns_about_the_subject_and_never_zooms_far_for_its_swing() {
    use crate::work::scenes::cloud::DEPTH_CELLS;
    let n = DEPTH_CELLS;
    let depths = (0..n * n)
        .map(|i| {
            let (x, y) = (i % n, i / n);
            let subject = (n / 4..3 * n / 4).contains(&x) && y >= n / 3;
            if subject {
                5.0
            } else {
                20.0
            }
        })
        .collect();
    let cloud = Cloud {
        middle: 20.0,
        near: 4.0,
        depths,
        ..scene_like(Vec::new())
    };
    assert_eq!(subject_depth(&cloud, [0.5, 0.6]), 5.0);
    // Never further than the middle nor nearer than the nearest.
    assert_eq!(subject_depth(&cloud, [0.05, 0.05]), 20.0);
    let plan = planned(cloud, [1.0, 0.9]).expect("covered");
    assert!(plan.middle <= 20.0 && plan.middle >= 4.0, "{}", plan.middle);
    let last = *SWING_SHARES.last().expect("shares");
    assert!(plan.cover <= SWING_COVER || plan.swing == last, "{plan:?}");
}
