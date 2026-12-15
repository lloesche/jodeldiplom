//! How good a real song's story scenes look as the Story tab's camera
//! moves, and how far it may move each way ([`Measurer`]): for each scene
//! of the song whose folder in the data folder is `SONG_FOLDER` (its
//! `scenes/`, only read) with Gaussians of the maker `--maker` (`sharp` by
//! default, or `infinisplat`), the frame's bad share at the picture's own
//! camera and turned and tipped a few ways, then the ten limits the Story
//! tab's Measure finds and how long that took. `--scenes 0,2` measures only
//! those; `--shot 1.9,-2.4,0` (turn in the game's units, tip in degrees,
//! move in; any number of them) draws those shots; `--dolly 0.2` finds the
//! limits moved in that far; --stills also draws each as the measure does, turned and tipped a
//! few ways, its bad pixels tinted orange, into OUT_DIR. The story's parts are made ready in `OUT_DIR` (nothing written
//! beside the song). --keep (on a copy of a song's folder: it writes
//! beside its pictures) measures each scene as story preparation does
//! instead ([`SplatPreviews::measure`], timed), keeps the limits, reads
//! them back as karaoke reads them and plays karaoke's move through the
//! scene at 60 frames a second, the beat at its most on every frame,
//! checking every frame's camera stays within them.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example scene_quality -- SONG_FOLDER OUT_DIR [--maker sharp|infinisplat] [--scenes 0,2] [--stills] [--shot TURN,TIP,IN]... [--dolly IN] [--keep]
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use image::{Rgb, RgbImage};
use jodeldiplom::core::story_limits::{Axis, THRESHOLD};
use jodeldiplom::core::story_tab::{Orbit, WIDEST};
use jodeldiplom::gui::backdrop::splats::gpu::{SplatScene, SplatStage};
use jodeldiplom::gui::backdrop::splats::quality::Measurer;
use jodeldiplom::store::song::{Songs, SCENES};
use jodeldiplom::work::scenes::cloud::{cloud as make_cloud, Cloud};
use jodeldiplom::work::scenes::splats::Maker;
use jodeldiplom::work::scenes::{picture_hash, prepare, SceneStore, Scenes};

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

/// `t`'s texels (`texel` bytes each) read back, row after row.
fn read(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture, texel: u32) -> Vec<Vec<u8>> {
    let (w, h) = (t.width(), t.height());
    let row = (w * texel).div_ceil(256) * 256;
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
            let at = ((i / w) * row + (i % w) * texel) as usize;
            bytes[at..at + texel as usize].to_vec()
        })
        .collect()
}

/// The scene drawn as the measure draws it at each of `shots` (turn and
/// tip, degrees), side by side, half size: above as drawn (over grey),
/// below its bad pixels tinted orange as the Story tab tints them; each
/// also whole beside `file`, the sheet to `file`.
fn write_stills(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    (measurer, subjects): (&mut Measurer, &[[f32; 2]]),
    (held, cloud): (&SplatScene, &Cloud),
    shots: &[(f32, f32, f32)],
    file: &std::path::Path,
) {
    let mut tiles = Vec::new();
    for &(yaw, pitch, dolly) in shots {
        let o = Orbit {
            yaw,
            pitch,
            pan: [0.0; 2],
            dolly,
        };
        let score = measurer.score((device, queue), (held, cloud), subjects, o);
        let [colour, sums, marks] = measurer.drawn().expect("drawn");
        let (w, h) = (colour.width(), colour.height());
        let colour = read(device, queue, colour, 8);
        let sums = read(device, queue, sums, 8);
        let marks = read(device, queue, marks, 4);
        let holes = (sums.iter())
            .filter(|s| half(u16::from_le_bytes([s[6], s[7]])) < 0.95)
            .count() as f32
            / sums.len() as f32;
        let mean = |k: usize| {
            marks.iter().map(|m| f32::from(m[k]) / 255.0).sum::<f32>() / marks.len() as f32
        };
        let marked = mean(0);
        let parts = format!(
            "hole {:.3} exposed+parallax {:.3} change {:.3}",
            mean(1),
            mean(2),
            mean(3)
        );
        let mut img = RgbImage::new(w, h * 2);
        for (i, (c, m)) in colour.iter().zip(&marks).enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            let c = [0, 1, 2, 3].map(|k| half(u16::from_le_bytes([c[2 * k], c[2 * k + 1]])));
            let shown = [0, 1, 2].map(|k| c[k] + (1.0 - c[3].clamp(0.0, 1.0)) * 0.3);
            let b = f32::from(m[0]) / 255.0;
            let tint = [1.0, 0.45, 0.0];
            let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
            img.put_pixel(x, y, Rgb(shown.map(byte)));
            let t = [0, 1, 2].map(|k| shown[k] + (tint[k] - shown[k]) * 0.8 * b);
            img.put_pixel(x, y + h, Rgb(t.map(byte)));
        }
        let stem = file.file_stem().unwrap_or_default().to_string_lossy();
        let one = file.with_file_name(format!("{stem}-{yaw:+}-{pitch:+}-{dolly:+}.png"));
        println!(
            "  {}: bad {score:.3} (unweighed {marked:.3}: {parts}), holes {holes:.3} of {w}x{h}",
            one.display()
        );
        write_png(&one, &img);
        tiles.push(image::imageops::resize(
            &img,
            w / 2,
            h,
            image::imageops::FilterType::Triangle,
        ));
    }
    let (tw, th) = tiles[0].dimensions();
    let mut sheet = RgbImage::new(tw * tiles.len() as u32, th);
    for (k, t) in tiles.iter().enumerate() {
        image::imageops::replace(&mut sheet, t, i64::from(tw * k as u32), 0);
    }
    write_png(file, &sheet);
}
/// `img` as a PNG at `file`.
fn write_png(file: &std::path::Path, img: &RgbImage) {
    let mut bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::Png)
        .expect("a PNG");
    durable::write_atomic(file, bytes.get_ref()).expect("written");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let folder = PathBuf::from(args.first().expect("SONG_FOLDER"));
    let out = PathBuf::from(args.get(1).expect("OUT_DIR"));
    let after = |flag: &str| args.iter().skip_while(|a| *a != flag).nth(1);
    let maker = after("--maker").map_or(Maker::ALL[0], |asked| {
        (Maker::ALL.into_iter())
            .find(|m| m.label().eq_ignore_ascii_case(asked))
            .unwrap_or_else(|| panic!("--maker: one of the makers' labels, not {asked}"))
    });
    let only: Option<Vec<usize>> = after("--scenes").map(|s| {
        (s.split(','))
            .map(|k| k.trim().parse().expect("a scene's number"))
            .collect()
    });
    let stills = args.iter().any(|a| a == "--stills");
    if args.iter().any(|a| a == "--keep") {
        return keep(&folder, &out, maker, only.as_deref());
    }
    let dolly: f32 = after("--dolly").map_or(0.0, |d| d.parse().expect("--dolly: a number"));
    // Shots asked for: turn (game units), tip (degrees), move in.
    let asked: Vec<(f32, f32, f32)> = (args.iter().enumerate())
        .filter(|(_, a)| *a == "--shot")
        .filter_map(|(k, _)| args.get(k + 1))
        .map(|s| {
            let v: Vec<f32> = (s.split(','))
                .map(|x| x.trim().parse().expect("a number"))
                .collect();
            (
                v[0] * WIDEST,
                v.get(1).copied().unwrap_or(0.0),
                v.get(2).copied().unwrap_or(0.0),
            )
        })
        .collect();
    std::fs::create_dir_all(&out).expect("the output folder");
    let scenes = Scenes::read(&folder.join(SCENES)).expect("the song's scenes");
    let store = SceneStore::new(Songs::open(&out));
    let story = prepare(&scenes, &store).expect("the scenes made ready");
    let held_gpu = jodel_testkit::gpu::gpu().expect("a GPU");
    let (device, queue) = &*held_gpu;
    let gpu = (device, queue);
    let mut stage = SplatStage::new(device, queue);
    let mut measurer = Measurer::new(device, queue);
    println!(
        "{}: {} scenes, {}'s Gaussians; a limit where the bad share rises {THRESHOLD} over the picture's own camera's (moved in {dolly:+.2} for every move but the move in)",
        folder.display(),
        scenes.scenes.len(),
        maker.label()
    );
    for (index, scene) in scenes.scenes.iter().enumerate() {
        if only.as_ref().is_some_and(|o| !o.contains(&index)) {
            continue;
        }
        let bytes = std::fs::read(&scene.picture).expect("the picture");
        let Some(cloud) = (maker.kept(&scene.picture, &picture_hash(&bytes)).as_ref())
            .and_then(make_cloud)
            .map(Arc::new)
        else {
            println!("scene {index}: no Gaussians kept");
            continue;
        };
        let subjects = &story.scenes[index].subjects;
        let Some(mut held) = stage.hold(device, None, &cloud) else {
            println!("scene {index}: the GPU refused its Gaussians");
            continue;
        };
        while !held.ready() {
            held.send(queue);
        }
        let mut score = |o: Orbit| measurer.score(gpu, (&held, &cloud), subjects, o);
        let rest = score(Orbit::default());
        let started = Instant::now();
        let at = |o: Orbit, s: &mut dyn FnMut(Orbit) -> f32| s(o) - rest;
        let turns: Vec<String> = [-10.0, -8.45, -5.0, -2.5, 2.5, 5.0, 8.45, 10.0]
            .into_iter()
            .map(|yaw| {
                let o = Orbit {
                    yaw,
                    ..Orbit::default()
                };
                format!("{:+.2}: {:+.3}", yaw / WIDEST, at(o, &mut score))
            })
            .collect();
        let one = started.elapsed().as_secs_f64() * 1000.0 / 8.0;
        println!(
            "scene {index}: {} Gaussians made at {:?}, subjects {subjects:.2?}; bad at rest {rest:.3}; rise by turn (units of {WIDEST} deg) {}; {one:.1} ms a measure",
            cloud.splats.len(),
            cloud.made_at,
            turns.join(", ")
        );
        if stills || !asked.is_empty() {
            let shots: Vec<(f32, f32, f32)> = if asked.is_empty() {
                [-8.45, -5.0, 0.0, 5.0, 8.45]
                    .into_iter()
                    .map(|yaw| (yaw, 0.0, 0.0))
                    .chain([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])
                    .collect()
            } else {
                asked.clone()
            };
            let file = out.join(format!(
                "{}-scene-{index}.png",
                maker.label().to_lowercase()
            ));
            write_stills(
                gpu,
                (&mut measurer, subjects),
                (&held, &cloud),
                &shots,
                &file,
            );
            println!("  stills: {}", file.display());
        }
        let (limits, took) = measurer.sweep(gpu, (&held, &cloud), subjects, dolly);
        let line: Vec<String> = (Axis::ALL.into_iter())
            .map(|a| {
                let (lo, hi) = limits.of(a);
                match a {
                    Axis::Turn => format!("turn {:+.2}/{:+.2}", lo / WIDEST, hi / WIDEST),
                    Axis::Tip => format!("tip {lo:+.1}/{hi:+.1} deg"),
                    Axis::Across => format!("across {lo:+.3}/{hi:+.3}"),
                    Axis::Upright => format!("up/down {lo:+.3}/{hi:+.3}"),
                    Axis::In => format!("in {lo:+.2}/{hi:+.2}"),
                }
            })
            .collect();
        println!(
            "  limits: {} (measured in {:.0} ms)",
            line.join("  "),
            took.as_secs_f64() * 1000.0
        );
    }
}

/// Each scene of the song in `folder` (a copy: written beside) with
/// `maker`'s Gaussians measured as story preparation measures them, kept,
/// read back as karaoke reads them, and karaoke's move checked against
/// them frame by frame (see the top).
fn keep(folder: &std::path::Path, out: &std::path::Path, maker: Maker, only: Option<&[usize]>) {
    use jodeldiplom::gui::backdrop::preview::SplatPreviews;
    use jodeldiplom::gui::backdrop::pulse::{GROW_MOST, THUMP_MOST};
    use jodeldiplom::gui::backdrop::scenes::{camera, progress, way};
    use jodeldiplom::gui::backdrop::splats::{orbit_of_camera, plan, shot, within};
    use jodeldiplom::work::scenes::limits::{self, Measuring};
    let scenes = Scenes::read(&folder.join(SCENES)).expect("the song's scenes");
    let store = SceneStore::new(Songs::open(out));
    let story = prepare(&scenes, &store).expect("the scenes made ready");
    let mut previews = SplatPreviews::default();
    let (mut took, mut measured) = (Vec::new(), 0usize);
    for (index, scene) in scenes.scenes.iter().enumerate() {
        if only.is_some_and(|o| !o.contains(&index)) {
            continue;
        }
        let hash = picture_hash(&std::fs::read(&scene.picture).expect("the picture"));
        let Some(splats) = maker.kept(&scene.picture, &hash) else {
            println!("scene {index}: no Gaussians kept");
            continue;
        };
        let subjects = &story.scenes[index].subjects;
        let what = Measuring {
            maker,
            splats: &splats,
            subjects,
        };
        let started = Instant::now();
        let l = previews.measure(&what).expect("measured");
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        limits::keep(maker, &scene.picture, &hash, &l).expect("kept");
        let back = limits::kept(maker, &scene.picture, &hash).expect("read back");
        assert_eq!(back, l, "read back the same");
        if measured > 0 {
            took.push(ms);
        }
        measured += 1;
        let cloud = Arc::new(Cloud {
            limits: Some(back),
            ..make_cloud(&splats).expect("a cloud")
        });
        let extent = [1.0, 0.964];
        let (long, speed) = (12.0, 1.0);
        let plan = plan(&cloud, (index, speed, long), (subjects, extent)).expect("planned");
        let way = way(index, subjects, speed);
        let mut frames = 0;
        let mut t = -2.0f64;
        while t < long + 2.0 {
            let e = progress((0.0, long), t);
            for (kick, thump) in [(0.0, 0.0), (GROW_MOST, THUMP_MOST)] {
                let cam = camera((index, e, t as f32), (kick, thump, speed), (&way, extent));
                let s = shot(&plan, &cam, (extent, (2560, 1440)), e);
                let o = orbit_of_camera(&cloud, &s.camera);
                assert!(
                    within(&back, &o, 1.0 + 1e-4),
                    "scene {index} at {t:.2}: {o:?}"
                );
                frames += 1;
            }
            t += 1.0 / 60.0;
        }
        println!(
            "scene {index}: measured in {ms:.0} ms: {}; karaoke turns {:.2} of its arc, dollies {:.2} of its push, zoom {:.2}; {frames} frames within",
            limits::said(&back),
            plan.share,
            plan.dolly,
            plan.cover
        );
    }
    took.sort_by(f64::total_cmp);
    if let (Some(lo), Some(hi)) = (took.first(), took.last()) {
        let mean = took.iter().sum::<f64>() / took.len() as f64;
        println!("measuring after the first: {lo:.0} to {hi:.0} ms, mean {mean:.0} ms a scene");
    }
}
