//! The Gaussians' camera and their drawing: the camera framing the middle
//! depth as the 2.5D camera frames the picture, its sway and its cover;
//! on the GPU, a few Gaussians drawn as the reference's maths draws them,
//! the depth sort sorting, and (where `JODEL_SPLAT_FIXTURE` names a
//! folder of a picture's Gaussians, `.npy` files as the research left
//! them) a real scene drawn back into its picture.

use std::sync::Arc;

use super::gpu::{SplatPass, SplatScene};
use super::sort::Sorter;
use super::*;
use crate::gui::backdrop::scenes::camera;
use crate::work::scenes::cloud::{covariance, GpuSplat};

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
        picture: (768, 448),
        ring: [64.0 / 768.0, 64.0 / 448.0],
        focal: [fx, fx * 768.0 / 448.0],
        middle: 5.0,
        near: 2.5,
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

#[test]
fn the_camera_frames_the_middle_depth_as_the_picture_s_camera_frames_the_picture() {
    let cloud = scene_like(Vec::new());
    let extent = [1.0, 0.964];
    for (index, e) in [(0, 0.0), (1, 0.3), (2, 0.8), (3, 1.0)] {
        let cam = camera((index, e, 5.0), (0.0, 0.0, 1.0), ([0.6, 0.4], extent));
        // Unswayed (on the sway's zero), a point of the middle depth shows
        // where the 2.5D camera shows the picture's point it is in front
        // of.
        let shot = shot(&cloud, &cam, extent, 0.0);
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
    assert_eq!(sway(0.0), 0.0);
    assert!((sway(10.0) - SWAY).abs() < 1e-6 && (sway(30.0) + SWAY).abs() < 1e-6);
    assert!((sway(50.0) - sway(10.0)).abs() < 1e-6);
    let cloud = scene_like(Vec::new());
    let extent = [1.0, 0.964];
    let cam = camera((0, 0.5, 5.0), (0.0, 0.0, 1.0), ([0.5, 0.5], extent));
    let still = shot(&cloud, &cam, extent, 0.0).camera;
    let swayed = shot(&cloud, &cam, extent, 10.0).camera;
    // The middle depth's middle stays put, the near moves one way, the far
    // the other, each a few pixels.
    let mid = [0.0, 0.0, cloud.middle];
    let (a, b) = (seen(&still, mid), seen(&swayed, mid));
    assert!((a[0] - b[0]).abs() < 1e-3, "{a:?} {b:?}");
    let near = seen(&swayed, [0.0, 0.0, 2.5])[0] - seen(&still, [0.0, 0.0, 2.5])[0];
    let far = seen(&swayed, [0.0, 0.0, 20.0])[0] - seen(&still, [0.0, 0.0, 20.0])[0];
    assert!(
        near * far < 0.0 && near.abs() > 2.0 && far.abs() > 2.0,
        "{near} {far}"
    );
}

#[test]
fn the_frame_never_sees_past_the_ring() {
    let extent = [1.0, 0.964];
    for near in [2.5, 1.0] {
        let cloud = Cloud {
            near,
            ..scene_like(Vec::new())
        };
        for index in 0..6 {
            for step in 0..=10 {
                let e = step as f32 / 10.0;
                let cam = camera(
                    (index, e, 1.0),
                    (0.0, 0.0, 1.3),
                    ([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]][index % 3], extent),
                );
                let shot = shot(&cloud, &cam, extent, 0.0);
                // The zoom the frame was made at, from its focal length.
                let zoom =
                    shot.camera.k[0] / shot.camera.size[0] as f32 * extent[0] / cloud.focal[0];
                let middle = [0, 1].map(|i| {
                    let px = shot.camera.size[i] as f32;
                    0.5 + (px / 2.0 - shot.camera.k[2 + i]) / shot.camera.k[i] * cloud.focal[i]
                });
                assert!(
                    covers(&cloud, middle, extent, zoom * 1.0001),
                    "{near} {index} {e}"
                );
            }
        }
    }
    // A scene whose foreground comes very near is zoomed into further.
    let far = scene_like(Vec::new());
    let close = Cloud {
        near: 0.6,
        ..scene_like(Vec::new())
    };
    let wide = [1.0, 0.5];
    assert!(cover(&close, [0.5; 2], wide, MARGIN) > cover(&far, [0.5; 2], wide, MARGIN));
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

/// `cloud` drawn by `camera` and read back.
fn drawn(gpu: &(wgpu::Device, wgpu::Queue), cloud: Cloud, camera: &SplatCamera) -> Vec<[f32; 4]> {
    let (device, queue) = (&gpu.0, &gpu.1);
    let mut pass = SplatPass::new(device);
    let mut scene = SplatScene::new(device, Arc::new(cloud));
    while !scene.send(queue, 1 << 20) {}
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.render((device, queue), &mut encoder, &scene, camera);
    queue.submit([encoder.finish()]);
    read(device, queue, pass.texture().expect("drawn"))
}

/// The camera at the origin looking along +z into a texture of `size`,
/// its focal length `f` pixels, its middle the texture's.
fn straight(size: (u32, u32), f: [f32; 2]) -> SplatCamera {
    SplatCamera {
        rows: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        k: [f[0], f[1], size.0 as f32 / 2.0, size.1 as f32 / 2.0],
        size: [size.0, size.1, 0, 0],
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
    let got = drawn(&gpu, scene_like(splats), &straight(size, [f, f]));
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
/// A real scene's Gaussians drawn by the picture's own camera at its own
/// size come back as the picture: PSNR over 30 dB (the research's
/// renderer: 31.1). And a 1440p window's frames, each projected, sorted
/// and drawn, timed (printed). Only where `JODEL_SPLAT_FIXTURE` names the
/// folder.
#[test]
fn a_real_scene_draws_back_into_its_picture() {
    let Some(dir) = std::env::var_os("JODEL_SPLAT_FIXTURE") else {
        eprintln!("JODEL_SPLAT_FIXTURE not set: skipped");
        return;
    };
    let Some(gpu) = device() else {
        return;
    };
    let (splats, picture) = fixture(std::path::Path::new(&dir));
    let cloud = crate::work::scenes::cloud::cloud(&splats).expect("a cloud");
    eprintln!("{cloud:?}");
    let size = cloud.picture;
    let f = [
        size.0 as f32 * cloud.focal[0],
        size.1 as f32 * cloud.focal[1],
    ];
    let (device, queue) = (&gpu.0, &gpu.1);
    let mut pass = SplatPass::new(device);
    let cloud = Arc::new(cloud);
    let mut scene = SplatScene::new(device, Arc::clone(&cloud));
    while !scene.send(queue, super::gpu::SHARE) {}
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.render((device, queue), &mut encoder, &scene, &straight(size, f));
    queue.submit([encoder.finish()]);
    let got = read(device, queue, pass.texture().expect("drawn"));
    let mse = (got.iter().zip(&picture))
        .map(|(g, p)| {
            (0..3)
                .map(|c| (g[c].clamp(0.0, 1.0) - p[c]).powi(2))
                .sum::<f32>()
        })
        .sum::<f32>()
        / (3 * picture.len()) as f32;
    let psnr = -10.0 * mse.log10();
    let holes = got.iter().filter(|p| p[3] < 0.5).count();
    eprintln!("PSNR {psnr:.2} dB, {holes} holes");
    assert!(psnr > 30.0, "PSNR {psnr:.2} dB");
    // A 1440p window's frames, swaying, timed.
    let extent = crate::gui::backdrop::scenes::look::fill((2560.0, 1440.0), (1344.0, 768.0));
    let extent = [extent[0], extent[1]];
    let frames = 60;
    let start = std::time::Instant::now();
    for k in 0..frames {
        let at = f64::from(k) * 0.5;
        let cam = camera(
            (0, k as f32 / frames as f32, 1.0),
            (0.0, 0.0, 1.0),
            ([0.5; 2], extent),
        );
        let shot = shot(&cloud, &cam, extent, at);
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.render((device, queue), &mut encoder, &scene, &shot.camera);
        queue.submit([encoder.finish()]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU done");
    }
    let each = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
    eprintln!(
        "{} Gaussians into {:?}: {each:.2} ms a frame (submitted and waited on)",
        cloud.splats.len(),
        texture_size(&cloud, extent)
    );
}

/// Through the whole backdrop, as the window draws it: a scene with
/// Gaussians shows them (orange, over a grey picture), all over the window
/// at every point of the scene, the sway at both ends and the beat at its
/// most; the next scene, without, shows its picture as before.
#[test]
fn a_scene_with_gaussians_shows_them_and_one_without_its_picture() {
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
        means,
        opacity: vec![0.99; n],
        scales: vec![[0.05, 0.05, 0.01]; n],
        rotations: vec![[1.0, 0.0, 0.0, 0.0]; n],
        colours: vec![[255, 128, 0]; n],
    };
    let cloud = Arc::new(crate::work::scenes::cloud::cloud(&splats).expect("a cloud"));
    let size = (192u32, 112u32);
    let scene = |k: usize, splats| Ready {
        span: (k as f64 * 40.0, k as f64 * 40.0 + 40.0),
        size,
        picture: vec![[40u8, 40, 40, 255]; (size.0 * size.1) as usize].concat(),
        shape_size: (size.0 / 2, size.1 / 2),
        shape: vec![[128u8, 0, 0, 255]; (size.0 * size.1 / 4) as usize].concat(),
        focus: [0.5, 0.5],
        palette: Vec::new(),
        splats,
    };
    let story = Story::new(
        &["a".into(), "b".into()],
        vec![scene(0, Some(cloud)), scene(1, None)],
    );
    let showing = crate::gui::backdrop::scenes::Showing::new(Arc::new(story), None);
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
    for at in [0.0, 10.0, 20.0, 30.0, 39.9, 50.0] {
        let scene = showing.frame(at, &felt, window, crate::theme::Grade::NONE);
        assert_eq!(scene.as_ref().and_then(|s| s.splats).is_some(), at < 40.0);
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
            if at < 40.0 {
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
    }
}
