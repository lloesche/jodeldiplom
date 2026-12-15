//! The quality measure on the GPU: a flat wall facing the camera scores
//! good, the same wall seen near edge on scores bad, slivers and all; the
//! game's frames never measure slivers.

use std::sync::Arc;

use super::gpu::SplatStage;
use super::quality::{self, Measurer};
use super::*;
use crate::core::story_tab::Orbit;
use crate::work::scenes::cloud::{covariance, GpuSplat};

/// A wall of flat discs across the picture's middle depth (5 m ahead),
/// much wider and taller than the frame, facing the camera: like a real
/// scene's surface, a 768 × 448 picture seen 55 degrees across.
fn wall() -> Arc<Cloud> {
    wall_of(270)
}

/// A wall as [`wall`], `across` discs each side of its middle.
fn wall_of(across: i32) -> Arc<Cloud> {
    let fx = 0.5 / (27.5f32.to_radians()).tan();
    let gap = 0.03;
    let mut splats = Vec::new();
    for j in -100..=100 {
        for i in -across..=across {
            let at = [i as f32 * gap, j as f32 * gap, 5.0];
            let cov = covariance([0.02, 0.02, 0.0005], [1.0, 0.0, 0.0, 0.0]);
            splats.push(GpuSplat::new(at, cov, 0.9, [0.6, 0.5, 0.4]));
        }
    }
    Arc::new(Cloud {
        focal: [fx, fx * 768.0 / 448.0],
        middle: 5.0,
        near: 5.0,
        made_at: [768, 448],
        splats,
        ..Cloud::default()
    })
}

/// The share of the pixels covered whole that slivers draw most of,
/// `sums` read back (half floats, four a texel).
fn slivered(sums: &[[f32; 4]]) -> f32 {
    let whole: Vec<&[f32; 4]> = sums.iter().filter(|s| s[3] > 0.9).collect();
    let slivers = whole.iter().filter(|s| s[1] > 0.5 * s[3]).count();
    slivers as f32 / whole.len().max(1) as f32
}

/// `texture`'s texels (four half floats each) read back.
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
    let slice = out.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("mapped"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU done");
    let bytes = slice.get_mapped_range().expect("mapped").to_vec();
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

/// The wall facing the camera: nearly nothing bad. Turned 80° about it,
/// seen near edge on: much of the frame bad, and most of the pixels it
/// still covers whole drawn by slivers (none facing it).
#[test]
fn a_wall_facing_scores_good_and_edge_on_bad() {
    let Some(held_gpu) = jodel_testkit::gpu::gpu() else {
        return;
    };
    let (device, queue) = &*held_gpu;
    let cloud = wall();
    let mut stage = SplatStage::new(device, queue);
    let mut scene = stage.hold(device, None, &cloud).expect("held");
    while !scene.ready() {
        scene.send(queue);
    }
    let mut measurer = Measurer::new(device, queue);
    let gpu = (device, queue);
    let subjects = [[0.5, 0.5]];
    let score = |m: &mut Measurer, yaw: f32| {
        let o = Orbit {
            yaw,
            ..Orbit::default()
        };
        m.score(gpu, (&scene, &cloud), &subjects, o)
    };
    let facing = score(&mut measurer, 0.0);
    let slanted = score(&mut measurer, 30.0);
    let edge_on = score(&mut measurer, 80.0);
    assert!(facing < 0.02, "facing: {facing}");
    assert!(slanted < 0.1, "at 30°: {slanted}");
    assert!(edge_on > 0.3, "edge on: {edge_on}");
    assert!(facing <= slanted && slanted < edge_on);

    // The slivers themselves, in the sums the measure reads.
    let sums = |yaw: f32| {
        let o = Orbit {
            yaw,
            ..Orbit::default()
        };
        let mut stage = SplatStage::new(device, queue);
        stage.fit(device, &scene);
        let mut encoder = device.create_command_encoder(&Default::default());
        stage.render(gpu, &mut encoder, &scene, &quality::camera(&cloud, o));
        queue.submit([encoder.finish()]);
        read(device, queue, stage.sums_texture().expect("drawn"))
    };
    let (flat, grazed) = (slivered(&sums(0.0)), slivered(&sums(80.0)));
    assert!(flat < 0.01, "facing: {flat}");
    assert!(grazed > 0.05, "edge on: {grazed}");
}

/// What the Story tab's viewer shows of its holes is what the measure
/// counts: a wall a little wider than the frame, turned so the frame runs
/// past its edge, drawn by the viewer's camera for that turn (a window of
/// another size, the whole picture) and by the measure's; how much of the
/// frame the holes show through (the magenta's share) is the same in both.
#[test]
fn the_viewer_and_the_measure_see_the_same_holes() {
    let Some(held_gpu) = jodel_testkit::gpu::gpu() else {
        return;
    };
    let (device, queue) = &*held_gpu;
    let cloud = wall_of(90);
    let mut stage = SplatStage::new(device, queue);
    let mut scene = stage.hold(device, None, &cloud).expect("held");
    while !scene.ready() {
        scene.send(queue);
    }
    let gpu = (device, queue);
    let o = Orbit {
        yaw: 20.0,
        pitch: -3.0,
        ..Orbit::default()
    };
    let shown = |t: &[[f32; 4]]| -> f32 {
        t.iter().map(|s| 1.0 - s[3].clamp(0.0, 1.0)).sum::<f32>() / t.len() as f32
    };
    let mut viewer = SplatStage::new(device, queue);
    viewer.fit(device, &scene);
    let mut encoder = device.create_command_encoder(&Default::default());
    let camera = free_shot(&cloud, quality::free_of(o), ([1.0; 2], (900, 525)));
    viewer.render(gpu, &mut encoder, &scene, &camera);
    queue.submit([encoder.finish()]);
    let seen = shown(&read(device, queue, viewer.texture().expect("drawn")));
    let mut measurer = Measurer::new(device, queue);
    let bad = measurer.score(gpu, (&scene, &cloud), &[], o);
    let [_, sums, _] = measurer.drawn().expect("drawn");
    let measured = shown(&read(device, queue, sums));
    assert!(seen > 0.05, "the turn shows holes: {seen}");
    assert!(
        (seen - measured).abs() < 0.02,
        "viewer {seen}, measure {measured}"
    );
    assert!(bad > 0.5 * measured, "the holes count: {bad} of {measured}");
}

/// The game's cameras never measure slivers (their sums' second channel
/// stays empty, so its frames cost nothing more); the measure's do.
#[test]
fn only_the_measure_s_cameras_measure_slivers() {
    let cloud = wall();
    let free = free_shot(&cloud, Free::default(), ([1.0; 2], (1280, 720)));
    assert_eq!(free.widen[1], 0.0);
    assert_eq!(quality::camera(&cloud, Orbit::default()).widen[1], 1.0);
    // At the resolution they were made at, the least spread is the
    // widening's.
    let at = quality::camera(&cloud, Orbit::default());
    assert!((at.widen[0] - LOW_PASS).abs() < 1e-3);
}
