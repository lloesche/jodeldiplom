//! The Gaussians' camera and their drawing: the camera framing the middle
//! depth as the Ken Burns' camera frames the picture, its turn through a
//! scene and its cover;
//! on the GPU, a few Gaussians drawn as the reference's maths draws them,
//! and the depth sort sorting.

use std::sync::Arc;

use super::gpu::SplatStage;
use super::sort::Sorter;
use super::*;
use crate::gui::backdrop::glide::QUICKEST;
use crate::gui::backdrop::pulse::{GROW_MOST, THUMP_MOST};
use crate::gui::backdrop::scenes::{camera, way, Camera};
use crate::work::scenes::cloud::{covariance, GpuSplat};
use crate::work::scenes::clouds::Clouds;
use crate::work::scenes::splats::Maker;

/// A device on the GPU (none: skipped, or failed where `JODEL_REQUIRE_GPU=1`
/// asks for one).
fn device() -> Option<jodel_testkit::gpu::Gpu> {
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

/// `cloud` planned as scene 0, shown 20 s, at the camera's own speed, its
/// subject in the middle.
fn planned(cloud: Cloud, extent: [f32; 2]) -> Option<Plan> {
    plan(&Arc::new(cloud), (0, 1.0, 20.0), (&[[0.5; 2]], extent))
}

/// Scene `index`'s Ken Burns' camera `e` through its move at `speed`, its
/// one subject at `focus`, no beat, `since` seconds after its cut.
fn ken_burns(
    (index, e, since): (usize, f32, f32),
    (focus, speed): ([f32; 2], f32),
    extent: [f32; 2],
) -> Camera {
    let way = way(index, &[focus], speed);
    camera((index, e, since), (0.0, 0.0, speed), (&way, extent))
}

/// A 1440p window.
const WINDOW: (u32, u32) = (2560, 1440);

#[test]
fn the_camera_frames_the_middle_depth_as_the_picture_s_camera_frames_the_picture() {
    let extent = [1.0, 0.964];
    let plan = planned(scene_like(Vec::new()), extent).expect("planned");
    assert!(
        plan.cover > 1.0 && plan.cover <= COVER_MOST,
        "covered, turned, by zooming in: {}",
        plan.cover
    );
    let cloud = &plan.cloud;
    for (index, e) in [(0, 0.0), (1, 0.3), (2, 0.8), (3, 1.0)] {
        let cam = ken_burns((index, e, 5.0), ([0.6, 0.4], 1.0), extent);
        // Unturned (in the middle of the move), a point of the middle depth
        // shows where the Ken Burns' camera shows the picture's point it is
        // in front of.
        let shot = shot(&plan, &cam, (extent, WINDOW), 0.5);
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

/// Over its move the camera turns about the subject's depth, all of
/// [`ARC`] where there is room (less up or down), one way, the picture's own camera in the
/// middle: the subject's depth stays put, the near moves one way and the
/// far the other, each some pixels.
#[test]
fn the_camera_turns_about_the_subject_s_depth_one_way() {
    let extent = [1.0, 0.964];
    let plan = planned(scene_like(Vec::new()), extent).expect("planned");
    assert_eq!(plan.share, 1.0, "room for all of it");
    let way = way(0, &[[0.5; 2]], 1.0).turn;
    let turn = plan.orbit.turn[0].hypot(plan.orbit.turn[1]);
    assert!((turn - ARC * way[0].hypot(way[1])).abs() < 1e-5, "{turn}");
    assert_eq!(plan.orbit.at(0.5).0, 0.0);
    let cam = ken_burns((0, 0.5, 5.0), ([0.5; 2], 1.0), extent);
    let at = |e: f32| shot(&plan, &cam, (extent, WINDOW), e).camera;
    let (start, end) = (at(0.0), at(1.0));
    let mid = [0.0, 0.0, plan.orbit.middle[0]];
    let (a, b) = (seen(&start, mid), seen(&end, mid));
    assert!(
        (a[0] - b[0]).abs() < 1e-2 && (a[1] - b[1]).abs() < 1e-2,
        "{a:?} {b:?}"
    );
    let moved = |p: [f32; 3]| {
        let (s, e) = (seen(&start, p), seen(&end, p));
        [e[0] - s[0], e[1] - s[1]]
    };
    let (near, far) = (moved([0.0, 0.0, 2.5]), moved([0.0, 0.0, 20.0]));
    assert!(
        near[0] * far[0] < 0.0 && near[0].abs() > 5.0 && far[0].abs() > 5.0,
        "{near:?} {far:?}"
    );
}

/// The camera's yaw at each of `times` (the song's seconds, played at 60
/// frames a second) through scene 0 of `plan` shown over `span`, its one
/// subject in the middle, the grid at `bpm` counting `beats` at a time.
fn yaws(
    plan: &Plan,
    (span, bpm): ((f64, f64), f32),
    times: &[f64],
    beats: &dyn Fn(f64) -> f64,
) -> Vec<f32> {
    use crate::gui::backdrop::glide::Glide;
    use crate::gui::backdrop::scenes::progress;
    use crate::gui::fx::Music;
    let extent = [1.0, 0.964];
    let mut glide = Glide::default();
    (times.iter())
        .map(|&at| {
            let music = Music {
                beats: beats(at) as f32,
                tempo: bpm,
                sure: 0.9,
                ..Music::NEUTRAL
            };
            let pace = glide.step(&music, at, 1.0 / 60.0);
            let e = progress(span, pace.time(at, span));
            let cam = ken_burns((0, e, 5.0), ([0.5; 2], 1.0), extent);
            let r = shot(plan, &cam, (extent, WINDOW), e).camera.rows[0];
            r[2].atan2(r[0])
        })
        .collect()
}

/// Played through a short scene at 60 frames a second, its grid sure,
/// steady or jumpy (each beat 8 % late or early in turn, a beat missed,
/// then found twice): the camera turns one way all through it, never
/// stopping or turning back, a short scene less than a long one rather
/// than faster, never faster than [`TURN_FASTEST`] at the song's tempo,
/// as smoothly under the jumpy grid as under the steady one. A seek back
/// into the scene eases the camera over on the spring: no frame moves it
/// more than a tenth of the way, the first hardly at all.
#[test]
fn the_camera_turns_one_way_never_faster_than_its_most_and_never_jerks() {
    let extent = [1.0, 0.964];
    let (span, bpm) = ((0.0, 5.0), 110.0);
    let cloud = Arc::new(scene_like(Vec::new()));
    let plan = plan(&cloud, (0, 1.0, span.1), (&[[0.5; 2]], extent)).expect("planned");
    let beats = span.1 as f32 * bpm / 60.0;
    let way = way(0, &[[0.5; 2]], 1.0).turn;
    let turn = plan.orbit.turn[0].hypot(plan.orbit.turn[1]) / way[0].hypot(way[1]);
    assert!(
        turn < ARC && (turn - TURN_FASTEST / QUICKEST * beats).abs() < 1e-5,
        "{turn}"
    );
    let times: Vec<f64> = (0..300).map(|k| f64::from(k) / 60.0).collect();
    let steady = yaws(&plan, (span, bpm), &times, &|t| t * f64::from(bpm) / 60.0);
    let jumpy = yaws(&plan, (span, bpm), &times, &|t| {
        let b = t * f64::from(bpm) / 60.0;
        let uneven = if b.floor() as i64 % 2 == 0 {
            0.08
        } else {
            -0.08
        };
        b + uneven + if (1.5..3.0).contains(&t) { -1.0 } else { 0.0 }
    });
    let fastest = TURN_FASTEST * bpm / 60.0;
    let way = plan.orbit.turn[0].signum();
    let mut shakes = [0.0f32; 2];
    for (k, yaws) in [&steady, &jumpy].into_iter().enumerate() {
        let steps: Vec<f32> = yaws.windows(2).map(|w| w[1] - w[0]).collect();
        for (i, s) in steps.iter().enumerate() {
            assert!(s * way > 0.0, "{k} {i}: one way, never stopping: {s}");
            assert!(
                s.abs() * 60.0 <= fastest * 1.05,
                "{k} {i}: {}",
                s.abs() * 60.0
            );
        }
        shakes[k] = (steps.windows(2))
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max);
    }
    assert!(shakes[1] < 1.3 * shakes[0] + 1e-7, "{shakes:?}");
    // Played to 4 s, then sought back to 1 s.
    let sought: Vec<f64> = (0..240)
        .chain(60..150)
        .map(|k| f64::from(k) / 60.0)
        .collect();
    let eased = yaws(&plan, (span, bpm), &sought, &|t| t * f64::from(bpm) / 60.0);
    let jump = (steady[239] - steady[60]).abs();
    assert!(jump > 0.01, "{jump}");
    let after = &eased[239..];
    for w in after.windows(2) {
        assert!((w[1] - w[0]).abs() < 0.1 * jump, "{w:?} {jump}");
    }
    assert!((after[1] - after[0]).abs() < 0.03 * jump);
    // Landed where the song is.
    assert!((eased.last().unwrap() - steady[149]).abs() < 0.02 * jump);
}

/// Every frame of a planned scene, its camera as drawn (moved in, turned
/// all through its move and a little past its ends, moved in further by
/// the beat up to its most), sees only what the Gaussians cover; the zoom
/// in for it is the same all through the scene;
/// a scene whose Gaussians cannot cover it within [`COVER_MOST`] is not
/// drawn from them.
#[test]
fn the_frame_never_sees_past_the_gaussians() {
    let extent = [1.0, 0.964];
    let (mut zoomed, mut shares) = (Vec::new(), Vec::new());
    let long = 20.0;
    let room = crate::gui::backdrop::scenes::overrun(long);
    for near in [2.5, 1.0, 0.6] {
        let cloud = Arc::new(Cloud {
            near,
            ..scene_like(Vec::new())
        });
        for index in 0..6 {
            let focus = [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]][index % 3];
            let Some(plan) = plan(&cloud, (index, 1.3, long), (&[focus], extent)) else {
                continue;
            };
            zoomed.push(plan.cover);
            let way = way(index, &[focus], 1.3);
            for step in 0..=80 {
                let e = -room + (1.0 + 2.0 * room) * step as f32 / 80.0;
                // No beat, some, all of it, and past it (held to it).
                for k in [0.0, 0.3, 0.7, 1.0, 3.0] {
                    let beat = (k * GROW_MOST, k * THUMP_MOST);
                    let cam = camera((index, e, 60.0), (beat.0, beat.1, 1.3), (&way, extent));
                    let (yaw, pitch, middle) = plan.orbit.at(e);
                    let f = framing((&cloud, middle), &cam);
                    let zoom = f.zoom * plan.cover * 1.0001;
                    assert!(
                        covers(
                            (&cloud, middle),
                            (f.centre, extent),
                            (zoom, f.dolly),
                            (yaw, pitch)
                        ),
                        "{near} {index} {e} {k}"
                    );
                }
            }
            shares.push((near, plan.share));
        }
    }
    // A far foreground turns all of it; a nearer less.
    assert!(
        shares.iter().any(|s| s.1 == 1.0) && shares.iter().any(|s| s.1 < 1.0),
        "{shares:?}"
    );
    assert!(
        zoomed.iter().all(|&z| (1.0..=COVER_MOST).contains(&z))
            && zoomed.iter().any(|&z| z != zoomed[0]),
        "{zoomed:?}"
    );
    // All at one depth: the whole turn, zoomed in little if at all.
    let far = Cloud {
        near: 5.0,
        ..scene_like(Vec::new())
    };
    let far = planned(far, extent).expect("covered by zooming in");
    assert!(far.share == 1.0 && far.cover <= MOVE_COVER, "{far:?}");
    // A window seeing five times the picture at zoom 1: no room in them.
    assert!(
        planned(scene_like(Vec::new()), [5.0, 5.0]).is_none(),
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
        let cam = ken_burns((0, e, 60.0), ([0.5; 2], 1.3), extent);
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
    let Some(gpu) = device() else {
        return;
    };
    let (device, queue) = &*gpu;
    let sorter = Sorter::new(device);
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
        let sorting = sorter.sorting(device, n);
        queue.write_buffer(sorting.start(), 0, bytemuck::cast_slice(&pairs));
        let mut encoder = device.create_command_encoder(&Default::default());
        sorter.sort(queue, &mut encoder, &sorting, n);
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(n) * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(sorting.sorted(), 0, &out, 0, u64::from(n) * 8);
        queue.submit([encoder.finish()]);
        let got: Vec<[u32; 2]> = bytemuck::cast_slice(&map(device, &out)).to_vec();
        let mut want = pairs.clone();
        want.sort_by_key(|p| p[0] & 0xff_ffff);
        assert!(got == want, "{n} pairs not sorted as they should be");
    }
}

/// A cloud as large as SHARP's (some 1.2 M Gaussians) on a grid of its
/// own (1536 × 800): drawn by the picture's camera at its grid, every
/// pixel covered in its colour; then a 1440p window's frames through a
/// scene planned within [`COVER_MOST`], moving and turning, every pixel of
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
    // A 1440p window's frames, the camera moving and turning.
    let fill = crate::gui::backdrop::scenes::look::fill(
        (WINDOW.0 as f32, WINDOW.1 as f32),
        (w as f32, h as f32),
    );
    let extent = [fill[0], fill[1]];
    let planned = plan(&cloud, (0, 1.0, 20.0), (&[[0.5; 2]], extent)).expect("covered");
    assert!((1.0..=COVER_MOST).contains(&planned.cover));
    for k in [0u32, 7, 13, 20] {
        let cam = camera_at(k, extent);
        let shot = shot(&planned, &cam, (extent, WINDOW), k as f32 / 20.0);
        let got = draw_into(&gpu, &mut stage, &cloud, &shot.camera);
        let size = texture_size(extent, WINDOW, cloud.made_at).0;
        assert_eq!(got.len(), (size.0 * size.1) as usize);
        let holes = got.iter().filter(|p| p[3] < 0.5).count();
        assert_eq!(holes, 0, "frame {k}: {size:?}");
    }
}

/// The Ken Burns' camera `k` twentieths through scene 0, its subject in the
/// middle.
fn camera_at(k: u32, extent: [f32; 2]) -> Camera {
    ken_burns((0, k as f32 / 20.0, 1.0), ([0.5; 2], 1.0), extent)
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
        subjects: vec![[0.5, 0.5]],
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
        subjects: vec![[0.5, 0.5]],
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
        subjects: vec![[0.5, 0.5]],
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
/// over the window at every point of the scene, its move at both ends and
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

/// The depths of a scene's surface on its depth map: `far` but where
/// `near_at` says (by its cell's column and row), `near` there.
fn depths(near: f32, far: f32, near_at: impl Fn(usize, usize) -> bool) -> Vec<f32> {
    use crate::work::scenes::cloud::DEPTH_CELLS;
    let n = DEPTH_CELLS;
    (0..n * n)
        .map(|i| if near_at(i % n, i / n) { near } else { far })
        .collect()
}

/// A scene whose surface is mostly far (a sky, 20 m) with its subject near
/// (5 m, the middle of the picture): the camera turns about the subject,
/// and its turn is made smaller, by as little as it takes (not in steps),
/// where room for all of it would zoom in past [`MOVE_COVER`]; where even
/// the camera not turning needs more, it does not turn, zoomed in by the
/// least that covers.
#[test]
fn the_camera_turns_about_the_subject_and_never_zooms_far_for_its_turn() {
    use crate::work::scenes::cloud::DEPTH_CELLS;
    let n = DEPTH_CELLS;
    let sky = |near: f32| Cloud {
        middle: 20.0,
        near,
        depths: depths(5.0, 20.0, |x, y| {
            (n / 4..3 * n / 4).contains(&x) && y >= n / 3
        }),
        ..scene_like(Vec::new())
    };
    let cloud = sky(4.0);
    assert_eq!(subject_depth(&cloud, [0.5, 0.6]), 5.0);
    // Never further than the middle nor nearer than the nearest.
    assert_eq!(subject_depth(&cloud, [0.05, 0.05]), 20.0);
    let mut seen = Vec::new();
    for near in [4.0, 3.0, 2.0, 1.0, 0.5, 0.3] {
        let plan = planned(sky(near), [1.0, 0.9]).expect("covered");
        assert!(plan.orbit.middle.iter().all(|m| (near..=20.0).contains(m)));
        assert!(
            plan.cover <= MOVE_COVER + 1e-4 || plan.share == 0.0,
            "{near}: {plan:?}"
        );
        if plan.share > 0.0 && plan.share < 1.0 {
            // Made smaller only as far as it takes: the cover at its most.
            assert!(plan.cover > MOVE_COVER - 0.01, "{near}: {plan:?}");
        }
        seen.push((plan.share, plan.cover));
    }
    // All of it where there is room; nearer, less and less.
    assert_eq!(seen[0].0, 1.0, "{seen:?}");
    assert!(seen.windows(2).all(|w| w[1].0 <= w[0].0), "{seen:?}");
    assert!(seen.iter().any(|s| s.0 > 0.0 && s.0 < 0.5), "{seen:?}");
    // A window seeing more than the picture at zoom 1 (as none does): even
    // the camera standing needs more, so it stands, zoomed in by the least.
    let still = planned(sky(4.0), [1.6, 1.6]).expect("covered");
    assert!(
        still.share == 0.0 && still.cover > MOVE_COVER && still.cover <= COVER_MOST,
        "{still:?}"
    );
}

/// With two subjects at different depths (one 5 m away on the left, one
/// 10 m away on the right), the camera turns about the first's depth at
/// the start of the move and the next's at its end, towards the next.
#[test]
fn between_two_subjects_the_camera_turns_about_each_in_turn() {
    use crate::work::scenes::cloud::DEPTH_CELLS;
    let n = DEPTH_CELLS;
    let cloud = Arc::new(Cloud {
        middle: 10.0,
        near: 4.0,
        depths: depths(5.0, 10.0, |x, _| x < n / 2),
        ..scene_like(Vec::new())
    });
    let subjects = [[0.25, 0.5], [0.75, 0.5]];
    for index in 0..4 {
        let way = way(index, &subjects, 1.0);
        let plan = plan(&cloud, (index, 1.0, 20.0), (&subjects, [1.0, 0.9])).expect("planned");
        let first = if way.subjects[0][0] < 0.5 { 5.0 } else { 10.0 };
        assert_eq!(plan.orbit.middle, [first, 15.0 - first], "{index}");
        assert!(plan.orbit.turn[0] * (way.subjects[1][0] - way.subjects[0][0]) > 0.0);
    }
}

/// The least the far slides against the subject over a whole move, a
/// share of the window's width: at the median scene (about 30 s) a third
/// of a per cent a second, a drift that reads as motion against a still
/// subject once the beat no longer moves the whole frame; twice the old
/// 5° turn's.
const MOVE_SHOWS: f32 = 0.12;
/// The least a bar's first kick at the lowest tier moves the near against
/// the far a third of the window's width off its middle, a share of the
/// width: half a per cent within the thump's rise, where a flat zoom moved
/// them alike.
const KICK_SHOWS: f32 = 0.005;

/// A scene like a real one with its depth: a subject 5 m away in the
/// middle of the picture, a far 20 m behind it, the nearest 2.5 m.
fn deep() -> Cloud {
    use crate::work::scenes::cloud::DEPTH_CELLS;
    let n = DEPTH_CELLS;
    Cloud {
        middle: 5.0,
        near: 2.5,
        depths: depths(5.0, 20.0, |x, y| {
            (n / 4..3 * n / 4).contains(&x) && (n / 4..3 * n / 4).contains(&y)
        }),
        ..scene_like(Vec::new())
    }
}

/// The move shows the scene's depth: over a whole scene the far slides at
/// least [`MOVE_SHOWS`] of the window's width against the subject where
/// it turns across (and more against the nearest); a kick moves the near against the far at
/// least [`KICK_SHOWS`], the far hardly at all, the subject between.
#[test]
fn the_move_and_the_kick_show_the_scene_s_depth() {
    let extent = [1.0, 0.9];
    let window = (1600, 900);
    for index in 0..4 {
        let way = way(index, &[[0.5; 2]], 1.0);
        let plan =
            plan(&Arc::new(deep()), (index, 1.0, 30.0), (&[[0.5; 2]], extent)).expect("planned");
        assert_eq!(plan.share, 1.0, "{index}: room for all of it");
        let cam = |e: f32, (kick, thump): (f32, f32)| {
            camera((index, e, 60.0), (kick, thump, 1.0), (&way, extent))
        };
        let [start, end] = [0.0, 1.0].map(|e| cam(e, (0.0, 0.0)));
        let moved = parallax(
            &plan,
            [(&start, 0.0), (&end, 1.0)],
            (extent, window),
            [0.5; 2],
        );
        // A move mostly up or down turns less ([`super::super::scenes::UPRIGHT`]).
        let whole = way.turn[0].hypot(way.turn[1]);
        assert!(
            moved.behind >= MOVE_SHOWS * whole && moved.across > moved.behind,
            "{index}: {moved:?} {whole}"
        );
        // A bar's first's kick at its height, the lowest tier's.
        use crate::gui::backdrop::pulse::{BEAT, DOWNBEAT, THUMP};
        let calm = cam(0.5, (0.0, 0.0));
        let kick = cam(0.5, (BEAT + DOWNBEAT, THUMP));
        let off = [
            calm.centre[0] + extent[0] / (3.0 * calm.base),
            calm.centre[1],
        ];
        let kicked = parallax(&plan, [(&calm, 0.5), (&kick, 0.5)], (extent, window), off);
        assert!(
            kicked.across >= KICK_SHOWS && kicked.behind > 0.3 * kicked.across,
            "{index}: {kicked:?}"
        );
    }
}

/// The beat moves the camera in: what is at the depth turned about grows
/// as the picture does (the frame's whole zoom over the Ken Burns'), the
/// nearest surface by no more than [`BEAT_NEAR`] lets it however hard the
/// beat, the rest zoomed; the window never shows less than the texture.
#[test]
fn the_beat_moves_the_camera_in_no_further_than_the_near_lets_it() {
    let extent = [1.0, 0.9];
    for near in [2.5, 0.5] {
        let cloud = Arc::new(Cloud { near, ..deep() });
        let plan = plan(&cloud, (0, 1.0, 30.0), (&[[0.5; 2]], extent)).expect("planned");
        let way = way(0, &[[0.5; 2]], 1.0);
        let middle = plan.orbit.middle[0];
        let mut capped = false;
        for k in [0.0, 0.5, 1.0, 4.0] {
            let cam = camera(
                (0, 0.5, 60.0),
                (k * GROW_MOST, k * THUMP_MOST, 1.0),
                (&way, extent),
            );
            let calm = camera((0, 0.5, 60.0), (0.0, 0.0, 1.0), (&way, extent));
            let (f, still) = (
                framing((&cloud, middle), &cam),
                framing((&cloud, middle), &calm),
            );
            let on = f.dolly - still.dolly;
            let grows = (near - still.dolly) / (near - f.dolly);
            assert!(
                (0.0..=BEAT_NEAR * (near - still.dolly) + 1e-5).contains(&on),
                "{near} {k}: {on}"
            );
            assert!(
                grows <= 1.0 / (1.0 - BEAT_NEAR) + 1e-5,
                "{near} {k}: {grows}"
            );
            let s = shot(&plan, &cam, (extent, WINDOW), 0.5);
            let flat = shot(&plan, &calm, (extent, WINDOW), 0.5);
            // The subject's growth: the camera's move in, times the zoom.
            assert!(s.enlarge >= 1.0, "{near} {k}");
            let whole = f.beat * s.enlarge;
            assert!(
                (whole - cam.zoom / cam.base).abs() < 1e-4
                    && (s.zoom / flat.zoom - cam.zoom / cam.base).abs() < 1e-4,
                "{near} {k}: {whole} {}",
                cam.zoom / cam.base
            );
            capped |= s.enlarge > 1.001;
        }
        // A near foreground holds the move in back; a far one never.
        assert_eq!(capped, near < 1.0, "{near}");
    }
}
