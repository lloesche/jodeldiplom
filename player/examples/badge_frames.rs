//! The multiplier's badge over the playhead as the GPU draws it, at every
//! rung and a run of streaks, each a PNG cut round the badge (the stage
//! over the plain backdrop, the made-up song of `tests/common/sung.rs`):
//! `OUT_DIR/badge-WxH-STREAK.png`, and `…-0.png` the name alone (the
//! streak just lost, the badge fading as its rung). `--size WxH` as often
//! as wanted (3024 × 1964, 2560 × 1440 and 1280 × 720 by default).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example badge_frames -- OUT_DIR [--size WxH]...
//! ```

use std::path::Path;

use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::{Lane, Song, Stage, Tint};

#[path = "../tests/common/sung.rs"]
mod sung;
use sung::{picture_at, song, FPS, LENGTH};

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// The streaks drawn: each rung's first, a few between, the widest the
/// pill makes room for; 0 the name alone.
const STREAKS: [u32; 10] = [8, 9, 20, 40, 75, 103, 120, 188, 888, 0];
/// The frames each is held for before it is drawn (the pop settled).
const HOLD: u32 = 60;

fn main() {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = Path::new(&args[0]);
    let mut sizes: Vec<(u32, u32)> = (args.iter().enumerate())
        .filter(|(_, a)| *a == "--size")
        .filter_map(|(k, _)| args.get(k + 1)?.split_once('x'))
        .map(|(w, h)| (w.parse().expect("W"), h.parse().expect("H")))
        .collect();
    if sizes.is_empty() {
        sizes = vec![(3024, 1964), (2560, 1440), (1280, 720)];
    }
    let (lyrics, melody) = song();
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    for (w, h) in sizes {
        let mut gpu = Offscreen::new(false).expect("a GPU");
        gpu.set_plain_ground(w, h);
        let area = (0.0, 0.0, w as f32, h as f32);
        for streak in STREAKS {
            let mut singing = Singing::default();
            singing.prepare(
                Path::new("song"),
                &lyrics,
                &jodeldiplom::core::singing::melodic(&melody),
            );
            let mut stage = Stage::default();
            // The name alone: the widest streak held, then lost a frame
            // before the one drawn.
            let held = if streak == 0 { 103 } else { streak };
            for f in 0..=HOLD {
                singing.tally.streak = if f == HOLD { streak } else { held };
                let now = 2.0 + f64::from(f) / FPS;
                let picture = picture_at(&sung, now, &singing);
                let song = Song::new(&singing, sung.clone(), Some(LENGTH));
                let step = (now, 1.0 / FPS as f32);
                let frame = stage.scene((&song, true), &picture, area, step, &Tint::STAGE);
                // Every frame handed over: the atlas's new glyphs come
                // with the frame that made them.
                gpu.set_stage(frame.as_ref(), w, h);
            }
            let shown = gpu.show_frame(w, h).expect("a frame");
            // Cut round the badge: before the playhead, over the HUD's band.
            let lane = Lane::new(area, 0.0);
            let (top, bottom) = lane.hud(area);
            let x0 = (lane.head - 7.0 * lane.pill).max(0.0) as u32;
            let x1 = ((lane.head + 1.5 * lane.pill) as u32).min(w);
            let y0 = (top - 0.4 * lane.pill).max(0.0) as u32;
            let y1 = ((bottom + 0.4 * lane.pill) as u32).min(h);
            // Small windows' cuts blown up, whole pixels, to be looked at.
            let k = (760 / (x1 - x0)).max(1);
            let img = image::RgbImage::from_fn((x1 - x0) * k, (y1 - y0) * k, |x, y| {
                let p = shown[((y / k + y0) * w + x / k + x0) as usize];
                image::Rgb([(p >> 16) as u8, (p >> 8) as u8, p as u8])
            });
            let file = out.join(format!("badge-{w}x{h}-{streak}.png"));
            let mut png = durable::AtomicFile::create(&file).expect("a PNG file");
            img.write_to(&mut png, image::ImageFormat::Png)
                .expect("a PNG");
            png.commit().expect("written");
            println!("{}", file.display());
        }
    }
}
