//! Words of dough on each theme's felt, drawn by the stage's own GPU
//! passes as Karaoke mode draws them (`docs/felt-plan.md`, stage 1): for
//! every theme, three words in three of its pairs, each pushed six tenths
//! of the way (left) and sung through (right): a glide over two notes sung
//! well, a wiggle over four notes sung shakily with a Diva's sparkles, and
//! a long note ending in a bend with sparkles and a streak's confetti;
//! each labelled, its ink following the dough. Saved as
//! `OUT/dough-<theme>.png`; with `--sing`, the wiggle sung from nothing to
//! the end at 60 frames a second as `OUT/sing-<theme>-<frame>.png` (the
//! dough worked frame by frame, as the singing goes).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example dough_words -- OUT [--sing] [--theme NAME] [--scale S]
//! ```

use std::path::{Path, PathBuf};

use iced::{Color, Point, Rectangle, Size};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::gpu::StageFrame;
use jodeldiplom::gui::stage::shapes::dough::Make;
use jodeldiplom::gui::stage::shapes::made;
use jodeldiplom::gui::stage::shapes::snake::Snake;
use jodeldiplom::gui::stage::Stage;
use jodeldiplom::gui::widgets::plate::Felt;
use jodeldiplom::theme::{Theme, THEMES};

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// A word of the scene: its label, its notes (from, to across, how far
/// down; at scale 1, from the column's left), how well it is sung, its
/// sparkles and confetti.
struct Word {
    text: &'static str,
    notes: &'static [(f32, f32, f32)],
    quality: f32,
    sparkle: f32,
    confetti: f32,
}

const WORDS: [Word; 3] = [
    Word {
        text: "shine",
        notes: &[(0.0, 230.0, 40.0), (230.0, 470.0, 0.0)],
        quality: 0.95,
        sparkle: 0.0,
        confetti: 0.0,
    },
    Word {
        text: "yeah",
        notes: &[
            (0.0, 120.0, 30.0),
            (120.0, 230.0, -10.0),
            (230.0, 340.0, 25.0),
            (340.0, 470.0, -5.0),
        ],
        quality: 0.2,
        sparkle: 1.0,
        confetti: 0.0,
    },
    Word {
        text: "tonight",
        notes: &[(0.0, 380.0, 0.0), (380.0, 470.0, 45.0)],
        quality: 0.8,
        sparkle: 0.45,
        confetti: 0.6,
    },
];

/// The frame's size at scale 1.
const SIZE: (f32, f32) = (1280.0, 720.0);

fn main() {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(args.first().expect("OUT"));
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let scale: f32 = value("--scale").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let only = value("--theme");
    std::fs::create_dir_all(&out).expect("the output folder");
    let mut gpu = Offscreen::new(false).expect("a GPU");
    println!("on {}", gpu.name);
    let (w, h) = ((SIZE.0 * scale) as u32, (SIZE.1 * scale) as u32);
    for theme in THEMES.iter().copied() {
        if only.as_deref().is_some_and(|o| o != theme.name) {
            continue;
        }
        let mut stage = Stage::default();
        if flag("--sing") {
            for f in 0..=75 {
                let progress = (f as f32 / 60.0).min(1.0);
                let frame = scene(&mut stage, theme, scale, Some(progress), f as f32 / 60.0);
                save(
                    &mut gpu,
                    &frame,
                    (w, h),
                    &out.join(format!("sing-{}-{f:03}.png", theme.name)),
                );
            }
            continue;
        }
        let frame = scene(&mut stage, theme, scale, None, 0.0);
        let path = out.join(format!("dough-{}.png", theme.name));
        save(&mut gpu, &frame, (w, h), &path);
        println!("{}", path.display());
    }
}

/// The scene in `theme` at `scale`: every word pushed six tenths of the way
/// and sung through, or (`sing`) the wiggle alone sung that far.
fn scene(
    stage: &mut Stage,
    theme: &'static Theme,
    scale: f32,
    sing: Option<f32>,
    clock: f32,
) -> StageFrame {
    jodeldiplom::gui::look::wear(theme);
    let mut frame = StageFrame::bare(clock, theme);
    let unit = scale;
    let felt = theme.ui;
    let whole = Rectangle::new(Point::ORIGIN, Size::new(SIZE.0, SIZE.1));
    let ground = Felt::new(whole, 0.0, felt.ground).seed(7).piece();
    let panel = Rectangle::new(
        Point::new(24.0, 24.0),
        Size::new(SIZE.0 - 48.0, SIZE.1 - 48.0),
    );
    let lane = Felt::new(panel, 28.0, felt.panel)
        .height(0.9)
        .stitch(felt.stitch)
        .shade_in(Color::BLACK)
        .seed(8)
        .piece();
    frame.instances.push(made::instance(&ground, unit));
    frame.instances.push(made::instance(&lane, unit));
    let look = jodeldiplom::themes::dough::built_in(theme.name);
    let n = look.pairs.len();
    let r = 19.0 * scale;
    let mut snakes = Vec::new();
    let mut specs = Vec::new();
    for (row, word) in WORDS.iter().enumerate() {
        let y = (160.0 + 200.0 * row as f32) * scale;
        let columns: &[(f32, f32)] = match sing {
            Some(p) if row == 1 => &[(400.0, p)],
            Some(_) => &[],
            None => &[(90.0, 0.6), (690.0, 1.0)],
        };
        for &(x, progress) in columns {
            let notes: Vec<(f32, f32, f32)> = (word.notes.iter())
                .map(|&(a, b, d)| ((x + a) * scale, (x + b) * scale, y + d * scale))
                .collect();
            let left = notes[0].0;
            let right = notes[notes.len() - 1].1;
            snakes.push(Snake::through(&notes, (left, right), r));
            specs.push((row, progress, word));
        }
    }
    let words: Vec<(Make, &str, f32)> = (snakes.iter().zip(&specs))
        .enumerate()
        .map(|(k, (snake, &(row, progress, word)))| {
            let make = Make {
                key: (row as u64) << 8 | k as u64,
                snake,
                radius: snake.radius,
                pair: &look.pairs[(row * 3) % n],
                progress,
                quality: word.quality,
                seek: 0,
                seed: 31 + row as u32 * 17,
                look,
                sparkle: word.sparkle,
                confetti: word.confetti,
                glow: Color::TRANSPARENT,
                emit: 0.0,
                unit,
                press: 0.0,
                thumb: 0.0,
                lean: 0.0,
                label: None,
            };
            (make, word.text, 24.0 * scale)
        })
        .collect();
    stage.dough_words(&mut frame, &words);
    frame
}

/// `frame` drawn `size` and saved as a PNG at `path`.
fn save(gpu: &mut Offscreen, frame: &StageFrame, (w, h): (u32, u32), path: &Path) {
    gpu.set_backdrop(None, w, h);
    gpu.set_stage(Some(frame), w, h);
    let shown = gpu.show_frame(w, h).expect("a frame");
    let mut img = image::RgbImage::new(w, h);
    for (i, p) in shown.iter().enumerate() {
        img.put_pixel(
            i as u32 % w,
            i as u32 / w,
            image::Rgb([(p >> 16) as u8, (p >> 8) as u8, *p as u8]),
        );
    }
    let mut png = durable::AtomicFile::create(path).expect("write the PNG");
    img.write_to(&mut png, image::ImageFormat::Png)
        .expect("a PNG");
    png.commit().expect("write the PNG");
}
