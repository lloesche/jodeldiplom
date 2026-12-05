//! The word slam's edges on the GPU: the slammed word ("DIVA!") drawn as
//! the stage letters it, through its fall, squash, spring and rise, at
//! sub-pixel places, reads only its own texels of the atlas. The atlas
//! round it holds whatever was there before (text of an atlas started
//! again, a shelf's taller neighbour): drawn over an atlas whose texels
//! round the word are full of stripes, the word must look as it does over
//! an empty one, else lines show along its box's edges as it moves.
//! Skipped without a GPU, but where `JODEL_REQUIRE_GPU=1` asks for one.

use std::path::PathBuf;

use jodeldiplom::gui::big_text::Face;
use jodeldiplom::gui::fx::slam::{self, pose, SLAM};
use jodeldiplom::gui::fx::{Fx, Letters};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::gpu::{AtlasUpload, Instance, StageFrame, ATLAS};
use jodeldiplom::gui::stage::Stage;
use jodeldiplom::theme::CLASSIC;

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// Whether a GPU is asked for (the test fails without one).
fn required() -> bool {
    std::env::var_os("JODEL_REQUIRE_GPU").is_some_and(|v| v == "1")
}

/// The window's offscreen frames (none: skipped, or failed where a GPU is
/// required).
fn offscreen() -> Option<Offscreen> {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    match Offscreen::new(false) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            assert!(
                !required(),
                "no GPU ({e}), and JODEL_REQUIRE_GPU=1 asks for one"
            );
            eprintln!("no GPU: skipped");
            None
        }
    }
}

/// The frame's size.
const SIZE: (u32, u32) = (560, 240);
/// The word's size, pixels.
const PX: f32 = 64.0;
/// How much of the atlas the stripes fill (from its corner).
const FILLED: (u32, u32) = (1024, 512);

/// The atlas's texels from its corner as far as [`FILLED`]: stripes
/// (`full`) or nothing.
fn under(full: bool) -> AtlasUpload {
    let (w, h) = FILLED;
    let coverage = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if full && (x / 3 + y / 5) % 2 == 0 {
                255
            } else {
                0
            }
        })
        .collect();
    AtlasUpload {
        rect: (0, 0, w, h),
        coverage,
    }
}

/// The slammed word `u` seconds after it lands, its foot at `foot`: put
/// into a fresh stage's atlas beside another word (so it has neighbours on
/// every side but the top), over the atlas's texels round it as
/// [`under`] leaves them (`full`), its glow in the light too.
fn slammed(u: f32, foot: (f32, f32), full: bool) -> StageFrame {
    let mut stage = Stage::default();
    let mut frame = StageFrame::bare(0.0, &CLASSIC);
    let p = pose(u, 0.16).expect("showing");
    let letters = |text: &str, px: f32, at: (f32, f32)| Letters {
        text: text.to_owned(),
        face: Face::SHOUT,
        px,
        widest: 10_000.0,
        foot: at,
        scale: p.scale,
        margin: px * 0.1,
        shape: Instance {
            color: [1.0, 0.8, 0.3, 1.0],
            color2: [1.0, 0.7, 0.3, 1.0],
            params: [SLAM, p.alpha, p.shine, 0.0],
            strain: [0.16, 0.12, 0.05, 1.0],
            ..Instance::default()
        },
        glow: 0.6,
        burst: None,
    };
    // Another word first, its place left to the stripes (not drawn).
    stage.letter_into(
        &[letters("xx", 20.0, (-500.0, -500.0))],
        &mut StageFrame::default(),
    );
    frame.uploads.push(under(full));
    stage.letter_into(
        &[letters("DIVA!", PX, (foot.0, foot.1 - p.lift * PX))],
        &mut frame,
    );
    let uv = frame.top[0].uv;
    assert!(uv[0] > 2.0 && uv[2] < (FILLED.0 - 2) as f32 && uv[3] < (FILLED.1 - 2) as f32);
    assert!(FILLED.0 <= ATLAS && FILLED.1 <= ATLAS);
    frame.looks.0[Fx::Slam.index()] = slam::SPEC.params;
    frame
}

/// `frame` drawn and read back, as sRGB bytes.
fn shown(gpu: &mut Offscreen, frame: &StageFrame) -> Vec<[u8; 3]> {
    gpu.set_backdrop(None, SIZE.0, SIZE.1);
    gpu.set_stage(Some(frame), SIZE.0, SIZE.1);
    (gpu.show_frame(SIZE.0, SIZE.1).expect("a frame").iter())
        .map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
        .collect()
}

/// `pixels` written as `NAME.png` into the folder `JODEL_SLAM_DUMP` names,
/// where it names one (to look at what the test saw), brightened `gain`
/// times (the lines are faint).
fn dump(name: &str, pixels: &[[u8; 3]], gain: f32) {
    let Some(dir) = std::env::var_os("JODEL_SLAM_DUMP") else {
        return;
    };
    let mut img = image::RgbImage::new(SIZE.0, SIZE.1);
    for (i, p) in pixels.iter().enumerate() {
        let v = p.map(|c| (f32::from(c) * gain).min(255.0) as u8);
        img.put_pixel(i as u32 % SIZE.0, i as u32 / SIZE.0, image::Rgb(v));
    }
    let path = PathBuf::from(dir).join(format!("{name}.png"));
    let mut png = durable::AtomicFile::create(&path).expect("write the picture");
    img.write_to(&mut png, image::ImageFormat::Png)
        .expect("a PNG");
    png.commit().expect("write the picture");
}

/// Through its fall (large, growing solid), its squash and spring back,
/// at rest and risen as it fades, at quarter-pixel places: the word over
/// an atlas striped round it is the word over an empty one, pixel for
/// pixel (its outline's taps and its glow's never reach past its texels).
#[test]
fn the_slammed_word_reads_only_its_own_texels() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let mut worst = (0, String::new());
    for (k, u) in [-0.08, -0.02, 0.0, 0.03, 0.07, 0.12, 0.3, 1.0, 1.15]
        .into_iter()
        .enumerate()
    {
        for (dx, dy) in [(0.0, 0.0), (0.25, 0.5), (0.5, 0.25), (0.75, 0.75)] {
            let foot = (280.0 + dx, 170.0 + dy);
            let clean = shown(&mut gpu, &slammed(u, foot, false));
            let lit = clean.iter().filter(|p| p.iter().any(|&c| c > 12)).count();
            assert!(lit > 1000, "the word at {u}: {lit} pixels lit");
            let striped = shown(&mut gpu, &slammed(u, foot, true));
            let name = format!("{k}-u{u}-{dx}-{dy}");
            dump(&format!("{name}-clean"), &clean, 1.0);
            dump(&format!("{name}-striped"), &striped, 1.0);
            let diff: Vec<[u8; 3]> = clean
                .iter()
                .zip(&striped)
                .map(|(a, b)| [0, 1, 2].map(|c| a[c].abs_diff(b[c])))
                .collect();
            dump(&format!("{name}-diff"), &diff, 16.0);
            let off = diff.iter().filter(|d| d.iter().any(|&c| c > 1)).count();
            if off > worst.0 {
                worst = (off, name);
            }
        }
    }
    assert_eq!(
        worst.0, 0,
        "pixels changed by the atlas round the word, at {}",
        worst.1
    );
}
