//! Stills of one story scene of a real song as Karaoke mode's backdrop
//! draws it, to see by eye how its Gaussians show: the scene `SCENE_INDEX`
//! of the song whose folder in the data folder is `SONG_FOLDER` (its
//! `scenes/` with the pictures, their parts and their Gaussians; only
//! read), made ready as the player makes it and drawn off screen through
//! the backdrop's own passes (the scene's shader and the Gaussians' stage,
//! the plain theme's grade and the vignette; no lyrics, no stage, no look),
//! at 1600 × 900 by default. The scene is cut on the song's bars and its
//! camera moves at the song's tempo where the song's beats are kept.
//!
//! Three moments of the scene's move, its 3D Ken Burns: at the scene's cut,
//! in its middle and just before its end, each labelled with the camera's
//! turn there (the picture's own camera in the middle); and the middle
//! again with a kick at its hardest, the camera moved in by the beat.
//! Each moment is drawn from the Gaussians and again as the picture alone
//! (as the Story tab's viewer shows it while they are read), each into
//! `OUT_DIR/<gaussians|picture>-<moment>.png`, all of them labelled on one
//! sheet, `OUT_DIR/sheet.png`.
//!
//! The scene's Gaussians are read and sent over ahead, as the player sends
//! the next scene's ahead of its cut (another scene of the story drawn
//! meanwhile), so the scene is drawn from them from its first frame even
//! where it is the song's first. It prints whether it was drawn from them
//! or as the picture (and why: none kept, none that cover the frame, or the
//! GPU refused them, from the trace written to `OUT_DIR/trace.txt`), how
//! many there are, and how long each frame took to draw and read back.
//! With each scene's plan it prints how much depth its move shows
//! ([`splats::parallax`]); `all` for `SCENE_INDEX` prints that for every
//! scene of the song and draws nothing (no GPU). `--move ZOOM,STRENGTH`
//! draws the Story tab's move instead ([`skybox`]) at its start, middle and
//! end, into `OUT_DIR/move-<moment>.png`. `--cost` prints the GPU's time for
//! each moment's frame with the sky filling the Gaussians' holes and
//! without it ([`skybox::sky`]), drawing nothing.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example scene_stills -- SONG_FOLDER SCENE_INDEX|all OUT_DIR [--size WxH] [--maker sharp|infinisplat] [--move ZOOM,STRENGTH] [--cost]
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ab_glyph::{Font as _, FontRef, PxScale, ScaleFont as _};
use image::{Rgb, RgbImage};
use jodeldiplom::core::karaoke::Backdrop;
use jodeldiplom::core::story_tab::Move;
use jodeldiplom::core::Rhythmed;
use jodeldiplom::gui::backdrop::music::{Felt, Song};
use jodeldiplom::gui::backdrop::pulse::{self, Beat};
use jodeldiplom::gui::backdrop::scenes::{camera, look, progress, way, SceneFrame, Showing};
use jodeldiplom::gui::backdrop::skybox;
use jodeldiplom::gui::backdrop::splats::{self, gpu::SHARE};
use jodeldiplom::gui::backdrop::{BackdropFrame, Cue, Visualiser};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::store::song::{Songs, SCENES};
use jodeldiplom::theme::Theme;
use jodeldiplom::work::scenes::cloud::{cloud as make_cloud, Cloud, GpuSplat};
use jodeldiplom::work::scenes::splats::Maker;
use jodeldiplom::work::scenes::{picture_hash, prepare, SceneStore, Scenes};

/// How long the scene's Gaussians may take to be read.
const READ_WAIT: Duration = Duration::from_secs(60);

/// A moment of the scene: its file name's part, its label, its song time,
/// the music felt then.
struct Moment {
    name: &'static str,
    label: String,
    at: f64,
    felt: Felt,
}

/// The song in `folder` as the backdrop hears it, from its beats kept
/// there (none where there are none that read).
fn song_of(folder: &Path) -> Option<Song> {
    let file = (std::fs::read_dir(folder).ok()?.filter_map(Result::ok))
        .map(|e| e.path())
        .find(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with("beats.") && name.ends_with(".txt")
        })?;
    let text = std::fs::read_to_string(file).ok()?;
    let key = text.lines().find_map(|l| l.strip_prefix("key "))?;
    let analysis = jodeldiplom::work::rhythm::from_text(key, &text)?;
    Some(Song::of(&Rhythmed::new(analysis, None)))
}

/// The scene's moments, its cut and end `shown`: its move's start, middle
/// and end, and its middle again with a kick at its hardest (a bar's first
/// at the top tier, a phrase landing), each labelled with how far through
/// its move it is and the camera's turn there (`turn`, degrees, from how
/// far through).
fn moments(shown: (f64, f64), turn: &dyn Fn(f32) -> f32) -> Vec<Moment> {
    let (start, end) = shown;
    let middle = (start + end) / 2.0;
    let kick = Felt {
        tier: 1.0,
        flare: 1.0,
        beat: Beat {
            beat: 1.0,
            downbeat: 1.0,
            thump: 1.0,
        },
        ..Felt::default()
    };
    [
        ("start", start, Felt::default()),
        ("middle", middle, Felt::default()),
        ("end", end - 0.05, Felt::default()),
        ("kick", middle, kick),
    ]
    .into_iter()
    .map(|(name, at, felt)| {
        let e = progress(shown, at);
        Moment {
            name,
            label: format!("move {name} ({e:.2}), turn {:+.2} deg, {at:.2} s", turn(e)),
            at,
            felt,
        }
    })
    .collect()
}
/// `pixels` (`0x00RRGGBB`, `w` × `h`) as an image.
fn image_of(pixels: &[u32], (w, h): (u32, u32)) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        let p = pixels[(y * w + x) as usize];
        Rgb([(p >> 16) as u8, (p >> 8) as u8, p as u8])
    })
}

/// `img` as a PNG at `file`.
fn write_png(file: &Path, img: &RgbImage) {
    let mut bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::Png)
        .expect("a PNG");
    durable::write_atomic(file, bytes.get_ref()).expect("written");
}

/// The mean of `img`'s levels, 0 to 255.
fn mean_level(img: &RgbImage) -> f64 {
    let sum: u64 = img.as_raw().iter().map(|&b| u64::from(b)).sum();
    sum as f64 / img.as_raw().len().max(1) as f64
}

/// The mean difference of `a`'s and `b`'s levels, 0 to 255.
fn mean_difference(a: &RgbImage, b: &RgbImage) -> f64 {
    let sum: u64 = (a.as_raw().iter().zip(b.as_raw()))
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / a.as_raw().len().max(1) as f64
}

/// `text` written in white into `img` at `(x, y)` (its top), `size`
/// pixels high.
fn write_text(img: &mut RgbImage, font: &FontRef<'_>, (x, y): (f32, f32), size: f32, text: &str) {
    let scaled = font.as_scaled(PxScale::from(size));
    let baseline = y + scaled.ascent();
    let mut pen = x;
    for c in text.chars() {
        let id = scaled.glyph_id(c);
        let glyph = id.with_scale_and_position(size, ab_glyph::point(pen, baseline));
        pen += scaled.h_advance(id);
        let Some(outline) = font.outline_glyph(glyph) else {
            continue;
        };
        let bounds = outline.px_bounds();
        outline.draw(|gx, gy, cover| {
            let px = bounds.min.x as i64 + i64::from(gx);
            let py = bounds.min.y as i64 + i64::from(gy);
            if px < 0 || py < 0 || px >= i64::from(img.width()) || py >= i64::from(img.height()) {
                return;
            }
            let p = img.get_pixel_mut(px as u32, py as u32);
            for v in &mut p.0 {
                *v = (f32::from(*v) * (1.0 - cover) + 255.0 * cover) as u8;
            }
        });
    }
}

/// The sheet: `title` over a row of each kind's stills (`rows`, each its
/// name and its stills with their labels), each a third of its size.
fn sheet(title: &str, rows: &[(&str, Vec<(String, RgbImage)>)]) -> RgbImage {
    let font = FontRef::try_from_slice(jodeldiplom::gui::fonts::FONT).expect("the font");
    let (w, h) = rows[0].1[0].1.dimensions();
    let (tw, th) = (w / 3, h / 3);
    let (gap, band, head) = (8u32, 26u32, 40u32);
    let cols = rows.iter().map(|r| r.1.len()).max().unwrap_or(1) as u32;
    let width = gap + cols * (tw + gap);
    let height = head + rows.len() as u32 * (band + th + gap);
    let mut out = RgbImage::from_pixel(width, height, Rgb([24, 24, 28]));
    write_text(&mut out, &font, (gap as f32, 10.0), 20.0, title);
    for (r, (kind, stills)) in rows.iter().enumerate() {
        let top = head + r as u32 * (band + th + gap);
        for (c, (label, still)) in stills.iter().enumerate() {
            let left = gap + c as u32 * (tw + gap);
            let small =
                image::imageops::resize(still, tw, th, image::imageops::FilterType::Triangle);
            image::imageops::replace(&mut out, &small, i64::from(left), i64::from(top + band));
            let text = format!("{kind}: {label}");
            write_text(
                &mut out,
                &font,
                (left as f32, top as f32 + 4.0),
                15.0,
                &text,
            );
        }
    }
    out
}

/// Why the scene was not drawn from its Gaussians: the trace's notes of the
/// scenes, where there are any.
fn refused(trace: &Path) -> String {
    let notes: Vec<String> = (std::fs::read_to_string(trace).unwrap_or_default().lines())
        .filter(|l| l.contains("scenes:"))
        .map(|l| {
            l.split_once("scenes:")
                .map_or(l, |(_, n)| n)
                .trim()
                .to_owned()
        })
        .collect();
    if notes.is_empty() {
        "not all of its Gaussians were sent over by its first frame".to_owned()
    } else {
        format!("the stage refused them: {}", notes.join("; "))
    }
}

/// Scene `index` of `showing` planned from its Gaussians `cloud` for a
/// `window` of pixels (none: they cannot cover it), with a line telling
/// its plan and the depth its move shows ([`splats::parallax`]).
fn planned(
    showing: &Showing,
    index: usize,
    cloud: &Arc<Cloud>,
    window: (u32, u32),
) -> Option<(splats::Plan, String)> {
    let scene = &showing.story.scenes[index];
    let shown = showing.shown[index];
    let fill = look::fill(
        (window.0 as f32, window.1 as f32),
        (scene.size.0 as f32, scene.size.1 as f32),
    );
    let extent = [fill[0], fill[1]];
    let speed = showing.speed;
    let p = splats::plan(
        cloud,
        (index, speed, shown.end - shown.start),
        (&scene.subjects, extent),
    )?;
    let way = way(index, &scene.subjects, speed);
    let cam = |e: f32, (kick, thump): (f32, f32)| {
        camera((index, e, 60.0), (kick, thump, speed), (&way, extent))
    };
    let [start, end] = [0.0, 1.0].map(|e| cam(e, (0.0, 0.0)));
    let seen = splats::parallax(&p, [(&start, 0.0), (&end, 1.0)], (extent, window), [0.5; 2]);
    // A bar's first's kick at its height in the middle of the move, the
    // lowest tier's, a third of the window's width off its middle.
    let calm = cam(0.5, (0.0, 0.0));
    let kick = cam(0.5, (pulse::BEAT + pulse::DOWNBEAT, pulse::THUMP));
    let off = [
        calm.centre[0] + extent[0] / (3.0 * calm.base),
        calm.centre[1],
    ];
    let kicked = splats::parallax(&p, [(&calm, 0.5), (&kick, 0.5)], (extent, window), off);
    let line = format!(
        "zoomed in {:.4}x for their cover, {:.3} of the move, turned {:.2} deg (yaw {:+.2}, tip {:+.2}) about {:.2} m to {:.2} m (their middle {:.2} m, nearest {:.2} m, farthest {:.2} m); the far moves {:.2} % of the width against the subject ({:.3} % a second), {:.2} % against the nearest; a kick: {:.2} % and {:.2} %; subjects at {:.2?}",
        p.cover,
        p.share,
        p.orbit.turn[0].hypot(p.orbit.turn[1]).to_degrees(),
        p.orbit.turn[0].to_degrees(),
        p.orbit.turn[1].to_degrees(),
        p.orbit.middle[0],
        p.orbit.middle[1],
        cloud.middle,
        cloud.near,
        cloud.far(),
        100.0 * seen.behind,
        100.0 * seen.behind / (shown.end - shown.start) as f32,
        100.0 * seen.across,
        100.0 * kicked.behind,
        100.0 * kicked.across,
        scene.subjects
    );
    Some((p, line))
}

/// Every scene of `showing` (its pictures `scenes`) planned from `maker`'s
/// Gaussians for a `window` of pixels, a line each.
fn survey(showing: &Showing, scenes: &Scenes, maker: Maker, window: (u32, u32)) {
    for (index, scene) in scenes.scenes.iter().enumerate() {
        let shown = showing.shown[index];
        let bytes = std::fs::read(&scene.picture).expect("the picture");
        let cloud = (maker.kept(&scene.picture, &picture_hash(&bytes)).as_ref())
            .and_then(make_cloud)
            .map(Arc::new);
        let line = match cloud {
            None => "no Gaussians kept".to_owned(),
            Some(cloud) => planned(showing, index, &cloud, window)
                .map_or("not covered".to_owned(), |(_, line)| line),
        };
        println!("scene {index:2}, {:5.1} s: {line}", shown.end - shown.start);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let folder = PathBuf::from(args.first().expect("SONG_FOLDER"));
    // `all`: every scene's plan, nothing drawn.
    let index = args.get(1).expect("SCENE_INDEX");
    let index: Option<usize> = (index != "all").then(|| index.parse().expect("a number or all"));
    let out = PathBuf::from(args.get(2).expect("OUT_DIR"));
    let after = |flag: &str| args.iter().skip_while(|a| *a != flag).nth(1);
    let (w, h): (u32, u32) = after("--size").map_or((1600, 900), |s| {
        let (w, h) = s.split_once('x').expect("WxH");
        (w.parse().expect("W"), h.parse().expect("H"))
    });
    // A maker by its label, case ignored (`sharp`, `infinisplat`).
    let maker = after("--maker").map_or(Maker::ALL[0], |asked| {
        (Maker::ALL.into_iter())
            .find(|m| m.label().eq_ignore_ascii_case(asked))
            .unwrap_or_else(|| panic!("--maker: one of the makers' labels, not {asked}"))
    });
    std::fs::create_dir_all(&out).expect("the output folder");
    // The GPU's refusals are noted in the trace only.
    let trace = out.join("trace.txt");
    std::env::set_var("JODELDIPLOM_TRACE", &trace);

    // The story as the player makes it ready (its parts read from beside
    // the pictures: the store's songs are only asked for a folder, never
    // here).
    let scenes = Scenes::read(&folder.join(SCENES)).expect("the song's scenes");
    let store = SceneStore::new(Songs::open(&out));
    let story = prepare(&scenes, &store).expect("the scenes made ready");
    let song = song_of(&folder);
    let showing = Showing::new(Arc::clone(&story), song.as_ref());
    let Some(index) = index else {
        survey(&showing, &scenes, maker, (w, h));
        return;
    };
    assert!(
        index < story.scenes.len(),
        "scene {index} of {}",
        story.scenes.len()
    );
    let shown = showing.shown[index];
    let scene = &story.scenes[index];
    let picture = &scenes.scenes[index].picture;
    println!(
        "{}: scene {index} of {}, {}, {}x{}, shown {:.2} to {:.2} s; {}",
        folder.display(),
        story.scenes.len(),
        picture.file_name().unwrap_or_default().to_string_lossy(),
        scene.size.0,
        scene.size.1,
        shown.start,
        shown.end,
        if song.is_some() {
            format!("cut on the song's bars, camera speed {:.2}", showing.speed)
        } else {
            "no beats kept: cut on its spans, the camera at its own speed".to_owned()
        }
    );

    // Its Gaussians, read on the story's thread as the backdrop asks for
    // them (and read here too, to tell why where there are none).
    let hash = picture_hash(&std::fs::read(picture).expect("the picture"));
    let kept = maker.kept(picture, &hash);
    let made = kept.as_ref().and_then(make_cloud);
    let mut why = match (&kept, &made) {
        (None, _) => Some("no Gaussians kept for its picture (of this version)".to_owned()),
        (Some(_), None) => Some("its Gaussians have no surface in front of the camera".to_owned()),
        _ => None,
    };
    let mut cloud = None;
    let clouds = story.clouds(maker).expect("its maker's, read");
    if why.is_none() {
        clouds.want(Some(index));
        let asked = Instant::now();
        while cloud.is_none() && asked.elapsed() < READ_WAIT {
            cloud = clouds.get(index);
            std::thread::sleep(Duration::from_millis(20));
        }
        if cloud.is_none() {
            why = Some(format!("its Gaussians not read in {READ_WAIT:?}"));
        }
    }

    let window = (w, h);
    let grade = Theme::PLAIN.grade;

    // The camera's whole turn over the move, degrees (none: not planned).
    let mut turned = 0.0f32;
    if let Some(cloud) = &cloud {
        match planned(&showing, index, cloud, window) {
            Some((p, line)) => {
                turned = p.orbit.turn[0].hypot(p.orbit.turn[1]).to_degrees();
                println!("planned: {line}");
            }
            None => {
                why = Some(format!(
                    "its Gaussians do not cover the frame within {}x zoom",
                    splats::COVER_MOST
                ));
            }
        }
    }
    let moments = moments((shown.start, shown.end), &|e| (e - 0.5) * turned);
    // Every moment's frame now: the scene's plan is made from the
    // Gaussians read by its first and kept while it shows.
    let frames: Vec<SceneFrame> = (moments.iter())
        .map(|m| {
            let from = Backdrop(maker);
            (showing.frame_from(from, m.at, &m.felt, (window, grade))).expect("the scene's frame")
        })
        .filter(|f| f.drawn.0 == index)
        .collect();
    assert_eq!(frames.len(), moments.len(), "every moment in the scene");

    let mut gpu = Offscreen::new(false).expect("a GPU");
    println!("drawn by {}, {w}x{h}", gpu.name);
    let base = Visualiser::default().step(&Cue::default(), window, 0.0);
    let with = |scene: SceneFrame| -> BackdropFrame {
        let mut frame = base.clone();
        frame.scene = Some(scene);
        frame
    };
    // Sent over ahead, as the next scene is ahead of its cut: another of
    // the story's scenes drawn while this one's textures and Gaussians go
    // over, a share a frame, all of them and a few frames more.
    let first = &frames[0];
    if let (Some(s), None) = (&first.splats, &why) {
        if story.scenes.len() < 2 {
            why = Some("the story has one scene: none to send it over behind".to_owned());
        } else {
            let other = if index + 1 < story.scenes.len() {
                index + 1
            } else {
                index - 1
            };
            let ahead = SceneFrame {
                story: Arc::clone(&first.story),
                drawn: (other, first.drawn.1),
                next: Some(index),
                splats: None,
                next_cloud: Some(Arc::clone(&s.cloud)),
                source: first.source,
                waits: None,
                as_picture: true,
            };
            let whole = std::mem::size_of::<GpuSplat>();
            let bytes = s.cloud.splats.len() * whole;
            let rounds = bytes.div_ceil(SHARE / whole * whole) + 3;
            for _ in 0..rounds {
                gpu.set_backdrop(Some(&with(ahead.clone())), w, h);
            }
        }
    }

    // `--cost`: the GPU's time for the backdrop of each moment, with the
    // sky filling the Gaussians' holes and without it, a frame a moment
    // and kind 60 times over.
    if args.iter().any(|a| a == "--cost") {
        drop(gpu);
        let mut timed = Offscreen::timed().expect("a GPU that times");
        for (m, frame) in moments.iter().zip(&frames) {
            for sky in [true, false] {
                let mut f = frame.clone();
                if let (false, Some(s)) = (sky, f.splats.as_mut()) {
                    s.look.sky = [0.0; 4];
                }
                let back = with(f);
                // Its Gaussians sent over first, a share a frame.
                for _ in 0..8 {
                    timed.set_backdrop(Some(&back), w, h);
                }
                for _ in 0..2000 {
                    if timed.scene_from_gaussians() {
                        break;
                    }
                    timed.set_backdrop(Some(&back), w, h);
                }
                timed.costs().expect("timed");
                for _ in 0..60 {
                    timed.time_frame(Some(&back), None, w, h).expect("a frame");
                }
                let mut totals: Vec<f64> = (timed.costs().expect("timed").iter())
                    .map(|steps| steps.iter().map(|(_, ms)| ms).sum())
                    .collect();
                totals.sort_by(f64::total_cmp);
                println!(
                    "  {:<10} sky {:<5}: frame median {:.3} ms, worst {:.3} ms ({})",
                    m.name,
                    sky,
                    totals[totals.len() / 2],
                    totals[totals.len() - 1],
                    if timed.scene_from_gaussians() {
                        "from Gaussians"
                    } else {
                        "as the picture"
                    }
                );
            }
        }
        return;
    }

    // `--move ZOOM,STRENGTH`: the Story tab's move instead, at its start,
    // middle and end.
    if let Some(asked) = after("--move") {
        let (zoom, strength) = asked.split_once(',').expect("--move ZOOM,STRENGTH");
        let (zoom, strength): (f32, f32) = (
            zoom.parse().expect("ZOOM"),
            strength.parse().expect("STRENGTH"),
        );
        let cloud = cloud.as_ref().expect("its Gaussians");
        for (name, e) in [("start", 0.0), ("middle", 0.5), ("end", 0.999)] {
            let moving = Move {
                playing: true,
                zoom,
                strength,
            };
            let (picture, splats) =
                skybox::drawn((scene, index), cloud, (e, window), (moving, false));
            let f = SceneFrame {
                drawn: (index, picture),
                splats: Some(splats),
                ..frames[0].clone()
            };
            gpu.set_backdrop(Some(&with(f)), w, h);
            let pixels = gpu.show_frame(w, h).expect("a frame");
            let file = out.join(format!("move-{name}.png"));
            write_png(&file, &image_of(&pixels, (w, h)));
            println!(
                "  move zoom {zoom:.2} x{strength:.2} {name}: {}, {}",
                if gpu.scene_from_gaussians() {
                    "from Gaussians"
                } else {
                    "as the picture"
                },
                file.display()
            );
        }
        return;
    }

    let mut rows: [(&str, Vec<(String, RgbImage)>); 2] =
        [("Gaussians", Vec::new()), ("picture", Vec::new())];
    let mut from_gaussians = None;
    let mut times = Vec::new();
    // Every moment from the Gaussians first, then every moment as the
    // picture: a frame without Gaussians lets the drawn cloud go, and the
    // next one with them would show the picture while it goes over again.
    let mut drawn: Vec<Vec<RgbImage>> = vec![Vec::new(); moments.len()];
    for kind in ["gaussians", "picture"] {
        for ((m, frame), drawn) in moments.iter().zip(&frames).zip(&mut drawn) {
            let f = match kind {
                "gaussians" => frame.clone(),
                _ => SceneFrame {
                    splats: None,
                    as_picture: true,
                    ..frame.clone()
                },
            };
            let started = Instant::now();
            gpu.set_backdrop(Some(&with(f)), w, h);
            let pixels = gpu.show_frame(w, h).expect("a frame");
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            let img = image_of(&pixels, (w, h));
            let file = out.join(format!("{kind}-{}.png", m.name));
            write_png(&file, &img);
            let from = gpu.scene_from_gaussians();
            if kind == "gaussians" {
                from_gaussians.get_or_insert(from);
                times.push(ms);
            }
            println!(
                "  {kind:<9} {:<10} at {:7.2} s: {}, {ms:6.1} ms drawn and read back, mean level {:.1}",
                m.name,
                m.at,
                if from { "from Gaussians" } else { "as the picture" },
                mean_level(&img)
            );
            drawn.push(img);
        }
    }
    for (m, mut drawn) in moments.iter().zip(drawn) {
        println!(
            "  {:<20} Gaussians against the picture: mean difference {:.2} levels",
            m.name,
            mean_difference(&drawn[0], &drawn[1])
        );
        let picture_img = drawn.pop().expect("the picture");
        let gaussians_img = drawn.pop().expect("the Gaussians");
        rows[0].1.push((m.label.clone(), gaussians_img));
        rows[1].1.push((m.label.clone(), picture_img));
    }

    let from = from_gaussians == Some(true);
    if !from && why.is_none() {
        why = Some(refused(&trace));
    }
    let drawn_from = match &why {
        _ if from => "drawn from its Gaussians".to_owned(),
        Some(why) => format!("drawn as the picture: {why}"),
        None => "drawn as the picture".to_owned(),
    };
    let first_ms = times.first().copied().unwrap_or(0.0);
    times.sort_by(f64::total_cmp);
    let median = times.get(times.len() / 2).copied().unwrap_or(0.0);
    println!("{drawn_from}");
    // As drawn: as read for the backdrop.
    let count = cloud.as_ref().map_or(0, |c| c.splats.len());
    println!("{count} Gaussians by {}", maker.label());
    println!(
        "render: {median:.1} ms a frame drawn and read back (median of {}; the first, its pipelines' first use, {first_ms:.1} ms)",
        times.len()
    );
    let name = folder.file_name().unwrap_or_default().to_string_lossy();
    let title = format!(
        "{name}  scene {index}  {count} Gaussians by {}  {drawn_from}",
        maker.label()
    );
    let sheet_file = out.join("sheet.png");
    write_png(&sheet_file, &sheet(&title, &rows));
    println!("sheet: {}", sheet_file.display());
}
