//! The Gaussians' camera and their drawing: the camera framing the middle
//! depth as the 2.5D camera frames the picture, its sway and its cover;
//! on the GPU, a few Gaussians drawn as the reference's maths draws them,
//! the depth sort sorting, and (where `JODEL_SPLAT_FIXTURE` names a
//! folder of a picture's Gaussians, `.npy` files as the research left
//! them) a real scene drawn back into its picture.

use std::sync::Arc;

use super::gpu::SplatStage;
use super::sort::Sorter;
use super::*;
use crate::gui::backdrop::scenes::camera;
use crate::work::scenes::cloud::{covariance, GpuSplat};
use crate::work::scenes::clouds::Clouds;

/// A device on the GPU (none: skipped, or failed where `JODEL_REQUIRE_GPU=1`
/// asks for one).
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let got = jodel_testkit::gpu::gpu();
    assert!(
        got.is_some() || std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
        "no GPU, and JODEL_REQUIRE_GPU=1 asks for one"
    );
    got
}

/// A cloud like a real scene's: its middle 5 m ahead, its nearest 2.5 m,
/// a 768 × 448 picture with a ring of 64 pixels, seen 55 degrees across.
fn scene_like(splats: Vec<GpuSplat>) -> Cloud {
    let fx = 0.5 / (27.5f32.to_radians()).tan();
    Cloud {
        ring: [64.0 / 768.0, 64.0 / 448.0],
        focal: [fx, fx * 768.0 / 448.0],
        middle: 5.0,
        near: 2.5,
        made_at: [768, 448],
        splats,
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
    assert_eq!(plan.cover, 1.0, "the ring covers it as it is");
    let cloud = &plan.cloud;
    for (index, e) in [(0, 0.0), (1, 0.3), (2, 0.8), (3, 1.0)] {
        let cam = camera((index, e, 5.0), (0.0, 0.0, 1.0), ([0.6, 0.4], extent));
        // Unswayed (on the sway's zero), a point of the middle depth shows
        // where the 2.5D camera shows the picture's point it is in front
        // of.
        let shot = shot(&plan, &cam, (extent, WINDOW), 0.0);
        let size = [shot.camera.size[0] as f32, shot.camera.size[1] as f32];
        for share in [[0.3, 0.4], [0.5, 0.5], [0.62, 0.55]] {
            let p = [0, 1].map(|i| (share[i] - 0.5) / cloud.focal[i] * cloud.middle);
            let at = seen(&shot.camera, [p[0], p[1], cloud.middle]);
            for i in 0..2 {
                let want = (share[i] - cam.centre[i]) * cam.base / extent[i] + 0.5;
                let got = at[i] / size[i];
                assert!(
                    (got - want).abs() < 1e-3,
                    "{index} {e} {share:?}: {got} {want}"
                );
            }
        }
        // The beat, the thump and the punch only enlarge it.
        assert!(shot.enlarge >= 1.0 && (shot.zoom / shot.enlarge - cam.base).abs() < 1e-4);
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
    let still = shot(&plan, &cam, (extent, WINDOW), 0.0).camera;
    let swayed = shot(&plan, &cam, (extent, WINDOW), 10.0).camera;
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

/// Every frame of a planned scene, its camera as drawn (moved in, swayed
/// either way), sees only what the Gaussians cover; the zoom in for it is
/// the same all through the scene; a scene whose Gaussians reach too
/// little past the picture to cover it within [`COVER_MOST`] is drawn as
/// its picture.
#[test]
fn the_frame_never_sees_past_the_gaussians() {
    let extent = [1.0, 0.964];
    let mut zoomed = Vec::new();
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
                let f = framing(&cloud, &cam);
                let zoom = f.zoom * plan.cover * 1.0001;
                assert!(
                    covers(&cloud, f.centre, extent, zoom, f.dolly),
                    "{near} {index} {e}"
                );
            }
        }
    }
    assert!(
        zoomed.contains(&1.0) && zoomed.iter().any(|&z| z > 1.0),
        "{zoomed:?}"
    );
    // No ring past the picture: the zoom in alone covers it while the
    // sway turns little in front of it, not where a foreground is near.
    let bare = |near| Cloud {
        ring: [0.0; 2],
        near,
        ..scene_like(Vec::new())
    };
    let far = planned(bare(5.0), extent).expect("covered by zooming in");
    assert!(far.cover > 1.0 && far.cover <= COVER_MOST, "{}", far.cover);
    assert!(
        planned(bare(0.3), extent).is_none(),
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
        let f = framing(&cloud, &cam);
        let grows = cloud.near / (cloud.near - f.dolly);
        assert!((1.0..=1.112).contains(&grows), "{e}: {grows}");
        // The middle depth framed as the 2.5D camera frames the picture.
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
/// own (1536 × 800, not Flash3D's), no ring past the picture: drawn by the
/// picture's camera at its grid, every pixel covered in its colour; then a
/// 1440p window's frames through a scene planned with SHARP's limit
/// ([`Maker::cover_most`]), moving and swaying, every pixel of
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
        ring: [0.0; 2],
        focal: [fx, fy],
        middle: z,
        near: z,
        made_at: [w, h],
        splats,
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
    let planned = plan_within(
        &cloud,
        (0, 1.0),
        ([0.5; 2], extent),
        Maker::Sharp.cover_most(),
    )
    .expect("covered within SHARP's limit");
    assert!((1.0..=Maker::Sharp.cover_most()).contains(&planned.cover));
    for k in [0u32, 7, 13, 20] {
        let cam = camera_at(k, extent);
        let shot = shot(&planned, &cam, (extent, WINDOW), f64::from(k) * 2.0);
        let got = draw_into(&gpu, &mut stage, &cloud, &shot.camera);
        let size = texture_size(extent, WINDOW, cloud.made_at).0;
        assert_eq!(got.len(), (size.0 * size.1) as usize);
        let holes = got.iter().filter(|p| p[3] < 0.5).count();
        assert_eq!(holes, 0, "frame {k}: {size:?}");
    }
}

/// The 2.5D camera `k` twentieths through scene 0, its subject in the
/// middle.
fn camera_at(k: u32, extent: [f32; 2]) -> crate::gui::backdrop::scenes::Camera {
    camera(
        (0, k as f32 / 20.0, 1.0),
        (0.0, 0.0, 1.0),
        ([0.5; 2], extent),
    )
}

/// A `.npy` file of floats: its numbers.
fn npy(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "{}", path.display());
    let (len, at) = if bytes[6] == 1 {
        (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10)
    } else {
        let l = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        (l as usize, 12)
    };
    let header = String::from_utf8_lossy(&bytes[at..at + len]);
    assert!(header.contains("'<f4'"), "{}: {header}", path.display());
    bytemuck::pod_collect_to_vec(&bytes[at + len..])
}

/// The colour of a Gaussian at `m` of spherical harmonics `sh` (the
/// constant term, then degree 1, each red, green, blue) as the camera at
/// the origin sees it, in bytes.
fn baked(m: [f32; 3], sh: &[f32]) -> [u8; 3] {
    const C0: f32 = 0.282_094_8;
    const C1: f32 = 0.488_602_5;
    let n = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-12);
    let (x, y, z) = (m[0] / n, m[1] / n, m[2] / n);
    [0, 1, 2].map(|k| {
        let v = C0 * sh[k] - C1 * y * sh[3 + k] + C1 * z * sh[6 + k] - C1 * x * sh[9 + k] + 0.5;
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    })
}

/// The research's Gaussians of a picture in `dir`, their colours baked
/// for the picture's camera, and the picture (its ring left out) as
/// floats 0 to 1, red, green, blue a pixel.
fn fixture(dir: &std::path::Path) -> (crate::work::scenes::splats::Splats, Vec<[f32; 3]>) {
    let read = |name: &str| npy(&dir.join(format!("{name}.npy")));
    let (w, h, pad) = (896u32, 576u32, 64u32);
    let k = read("01_K_src");
    let three = |v: Vec<f32>| v.chunks(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>();
    let sh = read("11_sh_coeffs_rgb");
    let means = three(read("11_means"));
    let colours = (means.iter().zip(sh.chunks(12)))
        .map(|(m, c)| baked(*m, c))
        .collect();
    let splats = crate::work::scenes::splats::Splats {
        picture: "fixture".into(),
        focal_x: k[0] / (w - 2 * pad) as f32,
        focal_y: k[5] / (h - 2 * pad) as f32,
        surface: (w * h) as usize,
        grid: (w - 2 * pad, h - 2 * pad),
        means,
        opacity: read("11_opacity"),
        scales: three(read("11_scales")),
        rotations: (read("11_rotation_wxyz").chunks(4))
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect(),
        colours,
    };
    let rgb = read("00_input_rgb_padded");
    let plane = (w * h) as usize;
    let picture = (0..(w - 2 * pad) * (h - 2 * pad))
        .map(|i| {
            let (x, y) = (i % (w - 2 * pad) + pad, i / (w - 2 * pad) + pad);
            let at = (y * w + x) as usize;
            [rgb[at], rgb[plane + at], rgb[2 * plane + at]]
        })
        .collect();
    (splats, picture)
}
/// The peak signal-to-noise ratio of `got` against `picture`, in dB.
fn psnr(got: &[[f32; 4]], picture: &[[f32; 3]]) -> f32 {
    assert_eq!(got.len(), picture.len());
    let mse = (got.iter().zip(picture))
        .map(|(g, p)| {
            (0..3)
                .map(|c| (g[c].clamp(0.0, 1.0) - p[c]).powi(2))
                .sum::<f32>()
        })
        .sum::<f32>()
        / (3 * picture.len()) as f32;
    -10.0 * mse.log10()
}

/// A real scene's Gaussians drawn by the picture's own camera come back as
/// the picture: at the size they were made at, over 30 dB against what
/// they were made from (the research's renderer: 31.1); at the full
/// picture's size, widened as the backdrop widens them there, measured
/// against the full picture. Then a 1080p and a 1440p window's frames,
/// each moving the camera, so each projected, sorted and drawn, timed
/// (printed). Only where `JODEL_SPLAT_FIXTURE` names the folder.
#[test]
fn a_real_scene_draws_back_into_its_picture() {
    let Some(dir) = std::env::var_os("JODEL_SPLAT_FIXTURE") else {
        eprintln!("JODEL_SPLAT_FIXTURE not set: skipped");
        return;
    };
    let Some(gpu) = device() else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let (splats, picture) = fixture(dir);
    let cloud = Arc::new(crate::work::scenes::cloud::cloud(&splats).expect("a cloud"));
    eprintln!("{cloud:?}");
    let mut stage = SplatStage::new(&gpu.0, &gpu.1);
    let focal = |size: (u32, u32)| {
        [
            size.0 as f32 * cloud.focal[0],
            size.1 as f32 * cloud.focal[1],
        ]
    };
    let size = (cloud.made_at[0], cloud.made_at[1]);
    let got = draw_into(
        &gpu,
        &mut stage,
        &cloud,
        &straight(size, focal(size), LOW_PASS),
    );
    let holes = got.iter().filter(|p| p[3] < 0.5).count();
    let made_at = psnr(&got, &picture);
    eprintln!("at {size:?}: PSNR {made_at:.2} dB, {holes} holes");
    assert!(made_at > 30.0, "PSNR {made_at:.2} dB");
    // The full picture, as the research found it next to the folder.
    let meta = std::fs::read_to_string(dir.join("meta.json")).expect("meta.json");
    let file = meta
        .split("\"scene_file\"")
        .nth(1)
        .and_then(|s| s.split('"').nth(1))
        .expect("the scene's file");
    let full = image::open(dir.parent().expect("a parent").join(file))
        .expect("the full picture")
        .to_rgb8();
    let big = full.dimensions();
    let scale = big.0 as f32 / size.0 as f32;
    let full: Vec<[f32; 3]> = full
        .pixels()
        .map(|p| p.0.map(|c| f32::from(c) / 255.0))
        .collect();
    let widen = LOW_PASS * scale * scale;
    let got = draw_into(&gpu, &mut stage, &cloud, &straight(big, focal(big), widen));
    let holes = got.iter().filter(|p| p[3] < 0.5).count();
    let sharp = psnr(&got, &full);
    eprintln!("at {big:?}: PSNR {sharp:.2} dB against the full picture, {holes} holes");
    assert!(holes == 0, "{holes} holes at the full size");
    assert!(sharp > 25.0, "PSNR {sharp:.2} dB");
    // A window's frames, swaying and pushing in, timed.
    let (device, queue) = (&gpu.0, &gpu.1);
    let mut scene = stage.hold(device, None, &cloud).expect("held");
    while !scene.ready() {
        scene.send(queue);
    }
    for window in [(1920u32, 1080u32), (2560, 1440)] {
        let fill = crate::gui::backdrop::scenes::look::fill(
            (window.0 as f32, window.1 as f32),
            (1344.0, 768.0),
        );
        let extent = [fill[0], fill[1]];
        let plan = plan(&cloud, (0, 1.0), ([0.5; 2], extent)).expect("planned");
        let frames = 60;
        let mut each = 0.0;
        // The first frame (the pipelines' first use) left out.
        for k in 0..=frames {
            let cam = camera(
                (0, k as f32 / frames as f32, 1.0),
                (0.0, 0.0, 1.0),
                ([0.5; 2], extent),
            );
            let shot = shot(&plan, &cam, (extent, window), f64::from(k) * 0.5);
            let start = std::time::Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            stage.render((device, queue), &mut encoder, &scene, &shot.camera);
            queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the GPU done");
            if k > 0 {
                each += start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
            }
        }
        eprintln!(
            "{window:?}: {} Gaussians into {:?}: {each:.2} ms a frame (submitted and waited on)",
            cloud.splats.len(),
            texture_size(extent, window, cloud.made_at).0
        );
    }
}

/// The next scene's Gaussians are asked for, from a little before its cut;
/// the scene showing's only where none were read by its first frame, for
/// [`LATE`](crate::gui::backdrop::scenes::LATE) seconds of the song.
#[test]
fn the_next_scene_s_gaussians_are_asked_for_or_a_late_one_s() {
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
    let story = Arc::new(story.with_clouds(Clouds::of_maker(Maker::ALL[0], Vec::new())));
    let showing = Showing::new(Arc::clone(&story), None);
    let felt = crate::gui::backdrop::music::Felt::default();
    for (at, wanted) in [
        (0.0, Some(0)),
        (2.9, Some(0)),
        (11.0, None),
        (12.5, Some(1)),
        (19.9, Some(1)),
        (20.0, Some(1)),
        (35.0, Some(2)),
        (45.0, Some(2)),
        (59.0, None),
    ] {
        showing.frame(at, &felt, (64, 36), crate::theme::Grade::NONE);
        assert_eq!(
            story.clouds(Maker::ALL[0]).unwrap().wanted(),
            wanted,
            "{at}"
        );
    }
}
/// The backdrop changed over in the middle of a scene: the
/// scene planned again at once from the Gaussians asked for (read within
/// [`LATE`](crate::gui::backdrop::scenes::LATE) as after a seek; the others
/// let go), or drawn as its picture; each frame says what it is drawn from
/// and why it falls back.
#[test]
fn the_backdrop_changes_over_between_its_sources_at_once() {
    use crate::core::karaoke::Backdrop;
    use crate::gui::backdrop::scenes::{Fallback, Showing};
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
        .with_clouds(Clouds::of(Vec::new()))
        .with_clouds(Clouds::of_maker(Maker::Sharp, Vec::new()));
    let story = Arc::new(story);
    let (flash, sharp) = (
        story.clouds(Maker::Flash3d).expect("Flash3D's"),
        story.clouds(Maker::Sharp).expect("SHARP's"),
    );
    let showing = Showing::new(Arc::clone(&story), None);
    let felt = crate::gui::backdrop::music::Felt::default();
    let at = |from, t| {
        let f = (showing.frame_from(from, t, &felt, ((64, 36), crate::theme::Grade::NONE)))
            .expect("a scene");
        (f.splats.is_some(), f.source)
    };
    let (flash3d, sharp_s) = (
        Backdrop::Gaussians(Maker::Flash3d),
        Backdrop::Gaussians(Maker::Sharp),
    );
    // Flash3D's, none read yet: its picture while they are looked for.
    let (drawn, source) = at(flash3d, 0.0);
    assert!(!drawn && source.fallback == Some(Fallback::Reading));
    assert_eq!((flash.wanted(), sharp.wanted()), (Some(0), None));
    flash.put(0, Some(Arc::new(scene_like(Vec::new()))));
    let (drawn, source) = at(flash3d, 1.0);
    assert!(drawn && source.fallback.is_none());
    assert_eq!((source.asked, source.cover), (flash3d, Some(1.0)));
    // SHARP's asked for: planned again at once, Flash3D's let go.
    let (drawn, source) = at(sharp_s, 2.0);
    assert!(!drawn && source.fallback == Some(Fallback::Reading));
    assert_eq!((flash.wanted(), sharp.wanted()), (None, Some(0)));
    // SHARP's have no ring past the picture: zoomed in further to cover.
    sharp.put(0, Some(Arc::new(bare_cloud())));
    let (drawn, source) = at(sharp_s, 2.5);
    assert!(drawn && source.fallback.is_none());
    let cover = source.cover.expect("planned");
    assert!(cover > 1.0 && cover <= Maker::Sharp.cover_most(), "{cover}");
    // The picture: nothing asked for.
    let (drawn, source) = at(Backdrop::Picture, 3.0);
    assert!(!drawn && source.fallback.is_none());
    assert_eq!((flash.wanted(), sharp.wanted()), (None, None));
    // SHARP's again, read over again (let go meanwhile): looked for past
    // LATE, until the next scene's are read ahead of its cut, and drawn
    // once they come.
    let late = crate::gui::backdrop::scenes::LATE;
    let (drawn, _) = at(sharp_s, 4.0);
    assert!(!drawn);
    let (drawn, source) = at(sharp_s, 4.0 + late + 1.0);
    assert!(!drawn && source.fallback == Some(Fallback::Reading));
    assert_eq!(sharp.wanted(), Some(0));
    sharp.put(0, Some(Arc::new(bare_cloud())));
    let (drawn, source) = at(sharp_s, 9.0);
    assert!(drawn && source.fallback.is_none());
    // Flash3D's again, read as none kept: said so at once, the look ended
    // (the next scene's read ahead in time), and still said once let go.
    let (_, source) = at(flash3d, 9.5);
    assert_eq!(source.fallback, Some(Fallback::Reading));
    flash.put(0, None);
    let (drawn, source) = at(flash3d, 10.0);
    assert!(!drawn && source.fallback == Some(Fallback::NoneMade));
    assert_eq!(flash.wanted(), None, "nothing to look for");
    let (_, source) = at(flash3d, 12.5);
    assert_eq!(source.fallback, Some(Fallback::NoneMade));
    assert_eq!(flash.wanted(), Some(1), "the next scene's read ahead");
    // The next scene cut to, none read within LATE: read too late, and
    // still said so once its read is let go.
    let (_, source) = at(flash3d, 20.0);
    assert_eq!(source.fallback, Some(Fallback::Reading));
    let (drawn, source) = at(flash3d, 20.0 + late + 0.1);
    assert!(!drawn && source.fallback == Some(Fallback::ReadLate));
    let (_, source) = at(flash3d, 30.0);
    assert_eq!(source.fallback, Some(Fallback::ReadLate));
    // A switch with none read until the read ahead: read too late.
    let (_, source) = at(sharp_s, 31.0);
    assert_eq!(source.fallback, Some(Fallback::Reading));
    let (_, source) = at(sharp_s, 32.5);
    assert_eq!(source.fallback, Some(Fallback::ReadLate));
}
/// SHARP's kind of cloud: no ring past the picture, on its own grid.
fn bare_cloud() -> Cloud {
    Cloud {
        ring: [0.0; 2],
        made_at: [1536, 1024],
        ..scene_like(Vec::new())
    }
}

/// Through the whole backdrop, as the window draws it: Gaussians read ahead
/// of a scene's cut show from the cut on (orange, over a grey picture), all
/// over the window at every point of the scene, the sway at both ends and
/// the beat at its most; a scene without shows its picture as before; the
/// first scene's, read just after it started, show from then on; Gaussians
/// read later than [`LATE`](crate::gui::backdrop::scenes::LATE) into their
/// scene wait for its next cut (here none: it stays its picture).
#[test]
fn a_scene_with_gaussians_shows_them_and_one_without_its_picture() {
    use crate::gui::backdrop::scenes::Showing;
    use crate::gui::backdrop::{music, pulse, BackdropFrame, Cue, Visualiser};
    use crate::work::scenes::{splats::Splats, Ready, Story};
    let Ok(mut gpu) = crate::gui::present::Offscreen::new(false) else {
        assert!(
            std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
            "no GPU, and JODEL_REQUIRE_GPU=1 asks for one"
        );
        return;
    };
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
    let cloud = Arc::new(crate::work::scenes::cloud::cloud(&splats).expect("a cloud"));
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
    let hashes: Vec<String> = ["a", "b", "c", "d"].map(String::from).into();
    let story = Story::new(&hashes, (0..4).map(scene).collect());
    let story = Arc::new(story.with_clouds(Clouds::of_maker(Maker::ALL[0], Vec::new())));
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
    // Each moment, whether it shows the Gaussians, the scene whose
    // Gaussians it asks for (the next, near its cut; the one showing, just
    // after it started without them), and the scene whose Gaussians are
    // read just after it: scene 0's just after the start, scene 1's ahead
    // of its cut, scene 2's late while it shows, scene 3's ahead of its cut.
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
        (45.0, false, None, Some(2)),
        (50.0, false, None, None),
        (55.0, false, Some(3), Some(3)),
        (58.0, false, Some(3), None),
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
                let off = if corner { 8 } else { 3 };
                assert!(
                    r.abs_diff(40) <= off && g.abs_diff(40) <= off && b.abs_diff(40) <= off,
                    "{at}: {x} {y}: {r} {g} {b}"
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
