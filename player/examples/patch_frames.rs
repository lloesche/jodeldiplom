//! The stage's stitched patches of felt as the GPU draws them, each a PNG
//! cut round its patch (the stage over the plain backdrop, the made-up
//! song of `tests/common/sung.rs`), at a run of what they hold:
//!
//! - `badge`: the multiplier's badge at every rung and a run of streaks,
//!   `OUT_DIR/badge-WxH-STREAK.png` (`…-0.png` the name alone: the streak
//!   just lost, the badge fading as its rung);
//! - `score`: the score's patch top right at a run of points (its rung
//!   under it at the last), `OUT_DIR/score-WxH-POINTS.png`;
//! - `count`: the count-in's round patch at each number, as it starts and
//!   halfway through its beat, and the cue after a break,
//!   `OUT_DIR/count-WxH-WHAT.png`.
//!
//! `--size WxH` as often as wanted (3024 × 1964, 2560 × 1440 and
//! 1280 × 720 by default).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example patch_frames -- badge|score|count OUT_DIR [--size WxH]...
//! ```

use std::path::Path;

use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::{score, Lane, Song, Stage, Tint};
use jodeldiplom::view::karaoke::{Cue, KaraokePicture, Score};

#[path = "../tests/common/sung.rs"]
mod sung;
use sung::{picture_at, song, FPS, LENGTH};

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// The badge's streaks drawn: each rung's first, a few between, the widest
/// the pill makes room for; 0 the name alone.
const STREAKS: [u32; 10] = [8, 9, 20, 40, 75, 103, 120, 188, 888, 0];
/// The score's points drawn (the last with its rung under it).
const POINTS: [u32; 6] = [0, 7, 1_234, 98_765, 4_567_890, 123_456_789];
/// The frames each is held for before it is drawn (the pop settled, the
/// counter at rest).
const HOLD: u32 = 60;

/// The picture a case makes of a frame's.
type Make = Box<dyn Fn(KaraokePicture) -> KaraokePicture>;

fn main() {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let piece = args[0].as_str();
    let out = Path::new(&args[1]);
    let mut sizes: Vec<(u32, u32)> = (args.iter().enumerate())
        .filter(|(_, a)| *a == "--size")
        .filter_map(|(k, _)| args.get(k + 1)?.split_once('x'))
        .map(|(w, h)| (w.parse().expect("W"), h.parse().expect("H")))
        .collect();
    if sizes.is_empty() {
        sizes = vec![(3024, 1964), (2560, 1440), (1280, 720)];
    }
    // Each case: its name, the streak held (and the one drawn), and the
    // picture made of the frame's.
    let cases: Vec<(String, (u32, u32), Make)> = match piece {
        "badge" => (STREAKS.iter())
            .map(|&s| {
                let held = if s == 0 { 103 } else { s };
                let same: Make = Box::new(|p| p);
                (s.to_string(), (held, s), same)
            })
            .collect(),
        "score" => (POINTS.iter().enumerate())
            .map(|(k, &points)| {
                let streak = if k + 1 == POINTS.len() { 103 } else { 0 };
                let shows: Make = Box::new(move |p| KaraokePicture {
                    score: Some(Score { points, streak }),
                    ..p
                });
                (points.to_string(), (streak, streak), shows)
            })
            .collect(),
        "count" => {
            let mut all: Vec<(u32, Make)> = Vec::new();
            let mut names = Vec::new();
            for n in [1usize, 2, 3, 4] {
                for through in [0.0, 0.5] {
                    names.push(format!("{n}-{:02}", (through * 10.0) as u32));
                    all.push((
                        0,
                        Box::new(move |p| KaraokePicture {
                            count: Some((n, through)),
                            lines: Vec::new(),
                            ..p
                        }),
                    ));
                }
                names.push(format!("cue{n}"));
                all.push((
                    0,
                    Box::new(move |p| KaraokePicture {
                        cue: Some(Cue {
                            number: n,
                            through: 0.0,
                            line: 1,
                        }),
                        lines: Vec::new(),
                        ..p
                    }),
                ));
            }
            (names.into_iter().zip(all))
                .map(|(name, (s, shows))| (name, (s, s), shows))
                .collect()
        }
        _ => panic!("badge, score or count"),
    };
    let (lyrics, melody) = song();
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    for (w, h) in sizes {
        let mut gpu = Offscreen::new(false).expect("a GPU");
        gpu.set_plain_ground(w, h);
        let area = (0.0, 0.0, w as f32, h as f32);
        for (name, (held, drawn), shows) in &cases {
            let mut singing = Singing::default();
            singing.prepare(
                Path::new("song"),
                &lyrics,
                &jodeldiplom::core::singing::melodic(&melody),
            );
            let mut stage = Stage::default();
            for f in 0..=HOLD {
                singing.tally.streak = if f == HOLD { *drawn } else { *held };
                let now = 2.0 + f64::from(f) / FPS;
                let picture = shows(picture_at(&sung, now, &singing));
                let song = Song::new(&singing, sung.clone(), Some(LENGTH));
                let step = (now, 1.0 / FPS as f32);
                let frame = stage.scene((&song, true), &picture, area, step, &Tint::STAGE);
                // Every frame handed over: the atlas's new glyphs come
                // with the frame that made them.
                gpu.set_stage(frame.as_ref(), w, h);
            }
            let shown = gpu.show_frame(w, h).expect("a frame");
            let lane = Lane::new(area, 0.0);
            let (top, bottom) = lane.hud(area);
            // Cut round the patch.
            let (x0, y0, x1, y1) = match piece {
                "badge" => (
                    lane.head - 7.0 * lane.pill,
                    top - 0.4 * lane.pill,
                    lane.head + 1.5 * lane.pill,
                    bottom + 0.4 * lane.pill,
                ),
                "score" => {
                    let c = score::corner(area);
                    (c[0] - 0.1 * area.2, c[1], c[2], c[3] + 0.3 * lane.pill)
                }
                _ => (0.0, lane.band.0, lane.head, lane.band.1),
            };
            let (x0, y0) = (x0.max(0.0) as u32, y0.max(0.0) as u32);
            let (x1, y1) = ((x1 as u32).min(w), (y1 as u32).min(h));
            // Small windows' cuts blown up, whole pixels, to be looked at.
            let k = (760 / (x1 - x0)).max(1);
            let img = image::RgbImage::from_fn((x1 - x0) * k, (y1 - y0) * k, |x, y| {
                let p = shown[((y / k + y0) * w + x / k + x0) as usize];
                image::Rgb([(p >> 16) as u8, (p >> 8) as u8, p as u8])
            });
            let file = out.join(format!("{piece}-{w}x{h}-{name}.png"));
            let mut png = durable::AtomicFile::create(&file).expect("a PNG file");
            img.write_to(&mut png, image::ImageFormat::Png)
                .expect("a PNG");
            png.commit().expect("written");
            println!("{}", file.display());
        }
    }
}
