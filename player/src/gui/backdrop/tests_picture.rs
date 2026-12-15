//! The story's picture on the GPU as it reaches the screen (drawn alone,
//! as the Story tab's viewer draws it while a scene's Gaussians are read;
//! the game draws the same picture under its Gaussians, through the same
//! grade), measured against the picture itself: without a grade its colours as they are in
//! the file, its contrast and its colour kept; each theme's grade changing
//! its colour as the theme says, never lowering its contrast, its blacks
//! black, its shader over it too; and over whole scenes, the Ken Burns,
//! the beat and the thump at their most, never the picture's edge.
//!
//! `JODEL_SAVE_FRAMES` (a folder) keeps each theme's frame there as a PNG
//! for a person to look at.

use std::sync::Arc;

use super::scenes::{look, Showing};
use super::*;
use crate::theme::{Theme, CLASSIC, FALL, HALLOWEEN, SPRING, SUMMER, THEMES, WINTER};
use crate::work::scenes::{Ready, Story};

/// The window, and the picture as large: drawn texel for texel.
const SIZE: (u32, u32) = (256, 144);
/// Where in the song the scene is measured: a third of the way through.
const AT: f64 = 15.0;

/// A colourful picture of `SIZE`: blocks of 16 texels in deep black, white,
/// saturated primaries and secondaries, skin, sky, foliage and greys, a
/// smooth grey ramp along the bottom and a colour ramp above it.
fn picture() -> Vec<[u8; 3]> {
    const BLOCKS: [[u8; 3]; 16] = [
        [0, 0, 0],
        [255, 255, 255],
        [230, 20, 30],
        [20, 180, 40],
        [30, 60, 220],
        [250, 220, 30],
        [230, 40, 200],
        [30, 200, 220],
        [224, 172, 140],
        [120, 170, 230],
        [50, 110, 40],
        [128, 128, 128],
        [40, 40, 40],
        [200, 200, 200],
        [140, 60, 20],
        [10, 10, 30],
    ];
    let (w, h) = SIZE;
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if y >= h - 24 {
                let v = (x * 255 / (w - 1)) as u8;
                [v, v, v]
            } else if y >= h - 48 {
                let t = x as f32 / (w - 1) as f32;
                let hue = |o: f32| (0.5 + 0.5 * (std::f32::consts::TAU * (t + o)).cos()) * 255.0;
                [hue(0.0) as u8, hue(1.0 / 3.0) as u8, hue(2.0 / 3.0) as u8]
            } else {
                BLOCKS[((x / 16 + y / 16 * 3) % 16) as usize]
            }
        })
        .collect()
}

/// A story of one scene of `rgb` (`size`), from 0 s to 30 s; its palette
/// a dark grey.
fn story_of(rgb: &[[u8; 3]], size: (u32, u32)) -> Arc<Showing> {
    let (sw, sh) = (size.0 / 2, size.1 / 2);
    let scene = Ready {
        span: (0.0, 30.0),
        size,
        picture: rgb.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        shape_size: (sw, sh),
        shape: vec![128; (sw * sh * 4) as usize],
        subjects: vec![[0.5, 0.5]],
        palette: vec![Swatch {
            rgb: [60, 60, 64],
            share: 1.0,
        }],
    };
    let story = Story::new(&["p".into()], vec![scene]);
    Arc::new(Showing::new(Arc::new(story), None))
}

/// How a frame (or the picture as it would show) measures: its luma's
/// spread, its mean saturation, its mean red and blue, and its darkest
/// hundredth's luma (each of sRGB bytes, 0 to 255).
#[derive(Clone, Copy, Debug)]
struct Measure {
    contrast: f32,
    saturation: f32,
    red: f32,
    blue: f32,
    black: f32,
}

impl Measure {
    fn of(pixels: &[[f32; 3]]) -> Measure {
        let n = pixels.len() as f32;
        let mut lumas: Vec<f32> = pixels.iter().map(|p| look::luma(*p)).collect();
        let mean = lumas.iter().sum::<f32>() / n;
        let spread = (lumas.iter().map(|l| (l - mean).powi(2)).sum::<f32>() / n).sqrt();
        let saturation = pixels
            .iter()
            .map(|p| {
                let (most, least) = (p[0].max(p[1]).max(p[2]), p[0].min(p[1]).min(p[2]));
                if most > 0.5 {
                    (most - least) / most
                } else {
                    0.0
                }
            })
            .sum::<f32>()
            / n;
        lumas.sort_by(f32::total_cmp);
        Measure {
            contrast: spread,
            saturation,
            red: pixels.iter().map(|p| p[0]).sum::<f32>() / n,
            blue: pixels.iter().map(|p| p[2]).sum::<f32>() / n,
            black: lumas[lumas.len() / 100],
        }
    }
}

/// The picture `rgb` (`size`) as the frame of `look` shows it, without a
/// grade, its corners' shade and its dithering: each window
/// pixel's point of it read as the GPU reads it (in linear light, between
/// its four texels), in sRGB bytes.
fn as_seen(rgb: &[[u8; 3]], size: (u32, u32), seen: &scenes::SceneLook) -> Vec<[f32; 3]> {
    let (w, h) = (size.0 as usize, size.1 as usize);
    let lin: Vec<[f32; 3]> = (rgb.iter())
        .map(|p| p.map(|c| look::decode(f32::from(c) / 255.0)))
        .collect();
    let read = |u: f32, v: f32| -> [f32; 3] {
        let (fx, fy) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (ax, ay) = (fx - x0, fy - y0);
        let at = |x: f32, y: f32| {
            let (x, y) = (x.clamp(0.0, (w - 1) as f32), y.clamp(0.0, (h - 1) as f32));
            lin[y as usize * w + x as usize]
        };
        let (a, b, c, d) = (
            at(x0, y0),
            at(x0 + 1.0, y0),
            at(x0, y0 + 1.0),
            at(x0 + 1.0, y0 + 1.0),
        );
        [0, 1, 2].map(|i| {
            let top = a[i] + (b[i] - a[i]) * ax;
            let bottom = c[i] + (d[i] - c[i]) * ax;
            look::encode(top + (bottom - top) * ay) * 255.0
        })
    };
    let (ww, wh) = (SIZE.0 as usize, SIZE.1 as usize);
    (0..ww * wh)
        .map(|i| {
            let p = [
                ((i % ww) as f32 + 0.5) / ww as f32,
                ((i / ww) as f32 + 0.5) / wh as f32,
            ];
            let uv = look::view(
                p,
                [seen.view[0], seen.view[1]],
                [seen.view[2], seen.view[3]],
                seen.cam[0],
            );
            read(uv[0], uv[1])
        })
        .collect()
}

/// A frame's words as sRGB bytes.
fn bytes(frame: &[u32]) -> Vec<[f32; 3]> {
    (frame.iter())
        .map(|&p| [(p >> 16) & 255, (p >> 8) & 255, p & 255].map(|c| c as f32))
        .collect()
}

/// Whether a window pixel is in its middle half each way (the corners'
/// shade never there).
fn middle(i: usize) -> bool {
    let (w, h) = (SIZE.0 as usize, SIZE.1 as usize);
    let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
    (x - 0.5).abs() < 0.25 && (y - 0.5).abs() < 0.25
}

/// The frame of the scene at [`AT`] graded by `theme` (with its shader
/// over it, `dressed`), drawn by `gpu`; and the picture as it shows.
fn drawn(
    gpu: &mut crate::gui::present::Offscreen,
    theme: &Theme,
    dressed: bool,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let rgb = picture();
    let showing = story_of(&rgb, SIZE);
    let cue = Cue {
        shows: Shows::Story(Some(showing), None),
        at: AT,
        grade: theme.grade,
        shader: theme.shader.filter(|_| dressed),
        ..Cue::default()
    };
    let mut frame = Visualiser::default().step(&cue, SIZE, 1.0 / 60.0);
    // Its picture alone, the loading screen gone.
    let scene = frame.scene.as_mut().expect("a scene");
    scene.as_picture = true;
    let seen = scene.drawn.1;
    frame.cover = 0.0;
    gpu.set_backdrop(Some(&frame), SIZE.0, SIZE.1);
    let shown = bytes(&gpu.show_frame(SIZE.0, SIZE.1).expect("a frame"));
    (shown, as_seen(&rgb, SIZE, &seen))
}

/// `frame` kept as `<name>.png` in the folder `JODEL_SAVE_FRAMES` names, if
/// it names one.
fn keep(name: &str, frame: &[[f32; 3]]) {
    let Some(dir) = std::env::var_os("JODEL_SAVE_FRAMES") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    let image = image::RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
        image::Rgb(frame[(y * SIZE.0 + x) as usize].map(|c| c as u8))
    });
    let png = crate::work::picture::codec::png(|c| image.write_to(c, image::ImageFormat::Png));
    durable::write_atomic(&dir.join(format!("{name}.png")), &png).expect("the frame kept");
}

/// The picture on the screen, Classic (no grade) and every theme's grade,
/// into a frame that takes linear light and one that does not:
///
/// - **No grade:** in the window's middle half (no corners' shade there)
///   each channel on average within 3 of 255 of the picture as it is (the
///   dithering's half step either way and the filtering's rounding; a tone curve or a veil would be tens off), its
///   contrast and its colour at least 97 % of the picture's over the whole
///   window (corners included).
/// - **Winter:** contrast at least the picture's, less colour, bluer
///   against red. **Summer:** contrast at least the picture's, redder
///   against blue.
/// - **Every theme graded:** contrast at least the picture's (the faint
///   corners' shade included; Classic, not graded, as above), its darkest
///   hundredth no lighter than 6 of 255 (the picture's is 0); with its
///   shader over it (snow, petals, the sun, leaves, spotlights), its
///   darkest hundredth still so, and its contrast at least 95 % of the
///   picture's.
#[test]
fn the_picture_shows_as_it_is_and_each_theme_grades_it_with_its_contrast_kept() {
    let _gpu = jodel_testkit::gpu_turn();
    for srgb in [false, true] {
        let mut gpu = match crate::gui::present::Offscreen::new(srgb) {
            Ok(gpu) => gpu,
            Err(e) => {
                jodel_testkit::needs::no_gpu(e);
                return;
            }
        };
        let (shown, source) = drawn(&mut gpu, &CLASSIC, false);
        let off = |c: usize| {
            let (sum, n) = (0..shown.len())
                .filter(|&i| middle(i))
                .fold((0.0, 0), |(s, n), i| {
                    (s + (shown[i][c] - source[i][c]).abs(), n + 1)
                });
            sum / n as f32
        };
        let (src, classic) = (Measure::of(&source), Measure::of(&shown));
        let offs = [off(0), off(1), off(2)];
        eprintln!("srgb {srgb}: source {src:?}");
        eprintln!("srgb {srgb}: classic {classic:?}, off {offs:?}");
        assert!(offs.iter().all(|&o| o <= 3.0), "{offs:?}");
        assert!(
            classic.contrast >= 0.97 * src.contrast,
            "{classic:?} {src:?}"
        );
        assert!(
            classic.saturation >= 0.97 * src.saturation,
            "{classic:?} {src:?}"
        );
        assert!(classic.black <= 6.0, "{classic:?}");
        if !srgb {
            keep("classic", &shown);
        }
        for theme in THEMES {
            let (graded, _) = drawn(&mut gpu, theme, false);
            let m = Measure::of(&graded);
            eprintln!("srgb {srgb}: {} {m:?}", theme.name);
            let least = if theme.grade == crate::theme::Grade::NONE {
                0.97
            } else {
                1.0
            };
            assert!(
                m.contrast >= least * src.contrast,
                "{}: {m:?} {src:?}",
                theme.name
            );
            assert!(m.black <= 6.0, "{}: {m:?}", theme.name);
            let (dressed, _) = drawn(&mut gpu, theme, true);
            let d = Measure::of(&dressed);
            eprintln!("srgb {srgb}: {} dressed {d:?}", theme.name);
            assert!(d.black <= 6.0, "{}: {d:?}", theme.name);
            assert!(
                d.contrast >= 0.95 * src.contrast,
                "{}: {d:?} {src:?}",
                theme.name
            );
            if !srgb {
                keep(theme.name, &graded);
                keep(&format!("{}-dressed", theme.name), &dressed);
            }
        }
        let mut of = |t: &Theme| Measure::of(&drawn(&mut gpu, t, false).0);
        let (winter, summer) = (of(&WINTER), of(&SUMMER));
        assert!(winter.saturation < src.saturation, "{winter:?} {src:?}");
        assert!(
            winter.blue / winter.red > src.blue / src.red,
            "{winter:?} {src:?}"
        );
        assert!(
            summer.red / summer.blue > src.red / src.blue,
            "{summer:?} {src:?}"
        );
        let (fall, spring, halloween) = (of(&FALL), of(&SPRING), of(&HALLOWEEN));
        assert!(fall.red / fall.blue > src.red / src.blue, "{fall:?}");
        assert!(
            halloween.blue / halloween.red > winter.blue / winter.red,
            "{halloween:?}"
        );
        assert!(halloween.saturation < winter.saturation, "{halloween:?}");
        assert!(spring.contrast >= src.contrast, "{spring:?}");
    }
}

/// Over a whole scene of each of five (each its own way in or out and
/// across), the beat, the kick drum's thump and a phrase's flare at their
/// most at the top tier: no pixel of the window shows the picture's edge (a one-texel
/// frame of pure green round it), in a window as wide as the picture and
/// in one wider.
#[test]
fn the_picture_s_edge_never_shows() {
    let Some(mut gpu) = super::tests_viewer::offscreen() else {
        return;
    };
    let window = (512u32, 288u32);
    for size in [(512u32, 288u32), (384, 384)] {
        let (w, h) = size;
        let rgb: Vec<[u8; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                    [0, 255, 0]
                } else {
                    [(128 + (x * 7 + y * 3) % 100) as u8, 60, 140]
                }
            })
            .collect();
        let scenes: Vec<Ready> = (0..5)
            .map(|k| Ready {
                span: (k as f64 * 10.0, k as f64 * 10.0 + 10.0),
                size,
                picture: rgb.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
                shape_size: (w / 2, h / 2),
                shape: vec![128; (w / 2 * h / 2 * 4) as usize],
                subjects: [
                    vec![[0.0, 0.0]],
                    vec![[1.0, 1.0], [0.0, 0.0]],
                    vec![[0.5, 0.5]],
                    vec![[1.0, 0.0], [0.0, 1.0]],
                    vec![[0.0, 1.0]],
                ][k]
                    .clone(),
                palette: Vec::new(),
            })
            .collect();
        let hashes: Vec<String> = (0..5).map(|k| k.to_string()).collect();
        let showing = Showing::new(Arc::new(Story::new(&hashes, scenes)), None);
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
        let pulse = pulse::Pulse::of(felt.beat, felt.tier, felt.flare);
        assert_eq!(pulse.thump, pulse::THUMP_MOST, "the thump at its most");
        let mut v = Visualiser::default();
        let base = v.step(&Cue::default(), window, 1.0 / 60.0);
        for k in 0..5 {
            for step in 0..=20 {
                let at =
                    k as f64 * 10.0 + 10.0 * f64::from(step) / 20.0 - 1e-3 * f64::from(step == 20);
                let mut scene =
                    showing.frame(at.max(0.0), &felt, window, crate::theme::Grade::NONE);
                assert_eq!(scene.as_ref().map(|s| s.drawn.0), Some(k));
                if let Some(s) = &mut scene {
                    s.as_picture = true;
                }
                let frame = BackdropFrame {
                    scene,
                    ..base.clone()
                };
                gpu.set_backdrop(Some(&frame), window.0, window.1);
                let shown = gpu.show_frame(window.0, window.1).expect("a frame");
                let edge = shown.iter().position(|&p| {
                    let [r, g, b] = [(p >> 16) & 255, (p >> 8) & 255, p & 255];
                    g > 160 && r < 100 && b < 100
                });
                assert_eq!(edge, None, "{size:?} scene {k} at {at}");
            }
        }
    }
}
