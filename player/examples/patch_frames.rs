//! The stage's stitched patches of felt as the GPU draws them, each a PNG
//! cut round the box its piece keeps to (the stage over the plain
//! backdrop, the made-up song of `tests/common/sung.rs`), at every size
//! the stage's pieces are checked at ([`jodeldiplom::gui::stage::SIZES`]):
//!
//! - `badge`: the multiplier's badge at every rung and a run of streaks,
//!   `OUT_DIR/badge-WxH-STREAK.png` (`…-0.png` the name alone: the streak
//!   just lost, the badge fading as its rung);
//! - `score`: the score's patch top right at a run of points (its rung
//!   under it at the last), at rest, `OUT_DIR/score-WxH-POINTS.png`, and
//!   swollen mid-pop (rolling up to them from up to [`JUMP`] under, a tenth
//!   of a second in: glowing in full), `OUT_DIR/score-WxH-POINTS-swollen.png`;
//! - `count`: the count-in's round patch at each number, as it starts and
//!   halfway through its beat, and the cue after a break, before the
//!   singing, and on resuming after a pause well into the song (over the
//!   lane and its words: `resumeN`), `OUT_DIR/count-WxH-WHAT.png`.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example patch_frames -- badge|score|count OUT_DIR
//! ```

use std::path::Path;

use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::{score, Lane, Song, Stage, Tint, SIZES};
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
/// The score's jump to its points when drawn swollen (a big one: it swells
/// in full), and the frames after it the frame drawn is.
const JUMP: u32 = 100_000;
const SWELLING: u32 = 6;
/// The air left round a piece's box in its cut, a share of the window's
/// height (its shade, its fuzz, the disc past the badge's box).
const AIR: f32 = 0.03;

/// The picture a case makes of a frame's, before its hold is over or
/// after.
type Make = Box<dyn Fn(KaraokePicture, bool) -> KaraokePicture>;
/// The box (left, top, right, bottom) a piece keeps to in the window's
/// area, as the stage lays it out.
type Crop = fn(&mut Stage, (f32, f32, f32, f32)) -> [f32; 4];

/// What is drawn: its name, the streak held and the one drawn last, when
/// in the song it is drawn, how many frames after its hold it is drawn,
/// the picture made of the frame's, and the box it is cut round.
struct Case {
    name: String,
    streak: (u32, u32),
    at: f64,
    after: u32,
    make: Make,
    crop: Crop,
}

/// The badge's box at its widest.
fn badge_box(stage: &mut Stage, area: (f32, f32, f32, f32)) -> [f32; 4] {
    stage.badge_box(&Lane::new(area, 0.0), area)
}

/// The score's corner.
fn score_box(_: &mut Stage, area: (f32, f32, f32, f32)) -> [f32; 4] {
    score::corner(area)
}

/// Where the count-in stands: the lane behind the playhead.
fn count_box(_: &mut Stage, area: (f32, f32, f32, f32)) -> [f32; 4] {
    let lane = Lane::new(area, 0.0);
    [area.0, lane.band.0, lane.head, lane.band.1]
}

/// The cases of `piece`.
fn cases(piece: &str) -> Vec<Case> {
    match piece {
        "badge" => (STREAKS.iter())
            .map(|&s| Case {
                name: s.to_string(),
                streak: (if s == 0 { 103 } else { s }, s),
                at: 2.0,
                after: 0,
                make: Box::new(|p, _| p),
                crop: badge_box,
            })
            .collect(),
        "score" => (POINTS.iter().enumerate())
            .flat_map(|(k, &points)| {
                let streak = if k + 1 == POINTS.len() { 103 } else { 0 };
                [false, true].map(|swollen| {
                    let from = if swollen {
                        points.saturating_sub(JUMP)
                    } else {
                        points
                    };
                    let name = if swollen {
                        format!("{points}-swollen")
                    } else {
                        points.to_string()
                    };
                    Case {
                        name,
                        streak: (streak, streak),
                        at: 2.0,
                        after: if swollen { SWELLING } else { 0 },
                        make: Box::new(move |p, after| KaraokePicture {
                            score: Some(Score {
                                points: if after { points } else { from },
                                streak,
                            }),
                            ..p
                        }),
                        crop: score_box,
                    }
                })
            })
            .collect(),
        "count" => {
            let mut all: Vec<(String, Make)> = Vec::new();
            for n in [1usize, 2, 3, 4] {
                for through in [0.0, 0.5] {
                    let name = format!("{n}-{:02}", (through * 10.0) as u32);
                    all.push((
                        name,
                        Box::new(move |p, _| KaraokePicture {
                            count: Some((n, through)),
                            ..p
                        }),
                    ));
                }
                let cue = Cue {
                    number: n,
                    through: 0.0,
                    line: 1,
                };
                all.push((
                    format!("cue{n}"),
                    Box::new(move |p, _| KaraokePicture {
                        cue: Some(cue),
                        ..p
                    }),
                ));
            }
            let mut cases: Vec<Case> = (all.into_iter())
                .map(|(name, make)| Case {
                    name,
                    streak: (0, 0),
                    // Before the singing, as a count-in is.
                    at: -3.0,
                    after: 0,
                    make,
                    crop: count_box,
                })
                .collect();
            // Resuming after a pause, well into the song: the lane full of
            // words, the controls' bar still showing.
            for n in [1usize, 2, 3] {
                cases.push(Case {
                    name: format!("resume{n}"),
                    streak: (0, 0),
                    at: 12.0,
                    after: 0,
                    make: Box::new(move |p, _| KaraokePicture {
                        count: Some((n, 0.2)),
                        controls: Some(1.0),
                        ..p
                    }),
                    crop: count_box,
                });
            }
            cases
        }
        _ => panic!("badge, score or count"),
    }
}

fn main() {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let piece = args[0].as_str();
    let out = Path::new(&args[1]);
    let cases = cases(piece);
    let (lyrics, melody) = song();
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    for (w, h) in SIZES {
        let (w, h) = (w as u32, h as u32);
        let mut gpu = Offscreen::new(false).expect("a GPU");
        gpu.set_plain_ground(w, h);
        let area = (0.0, 0.0, w as f32, h as f32);
        for case in &cases {
            let mut singing = Singing::default();
            singing.prepare(
                Path::new("song"),
                &lyrics,
                &jodeldiplom::core::singing::melodic(&melody),
            );
            let mut stage = Stage::default();
            for f in 0..=HOLD + case.after {
                let (held, drawn) = case.streak;
                singing.tally.streak = if f >= HOLD { drawn } else { held };
                let now = case.at + f64::from(f) / FPS;
                let picture = (case.make)(picture_at(&sung, now, &singing), f >= HOLD);
                let song = Song::new(&singing, sung.clone(), Some(LENGTH));
                let step = (now, 1.0 / FPS as f32);
                let frame = stage.scene((&song, true), &picture, area, step, &Tint::STAGE);
                // Every frame handed over: the atlas's new glyphs come
                // with the frame that made them.
                gpu.set_stage(frame.as_ref(), w, h);
            }
            let shown = gpu.show_frame(w, h).expect("a frame");
            let air = AIR * area.3;
            let [x0, y0, x1, y1] = (case.crop)(&mut stage, area);
            let (x0, y0) = ((x0 - air).max(0.0) as u32, (y0 - air).max(0.0) as u32);
            let (x1, y1) = (((x1 + air) as u32).min(w), ((y1 + air) as u32).min(h));
            // Small windows' cuts blown up, whole pixels, to be looked at.
            let k = (760 / (x1 - x0)).max(1);
            let img = image::RgbImage::from_fn((x1 - x0) * k, (y1 - y0) * k, |x, y| {
                let p = shown[((y / k + y0) * w + x / k + x0) as usize];
                image::Rgb([(p >> 16) as u8, (p >> 8) as u8, p as u8])
            });
            let file = out.join(format!("{piece}-{w}x{h}-{}.png", case.name));
            let mut png = durable::AtomicFile::create(&file).expect("a PNG file");
            img.write_to(&mut png, image::ImageFormat::Png)
                .expect("a PNG");
            png.commit().expect("written");
            println!("{}", file.display());
        }
    }
}
