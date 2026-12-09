//! Frames of Karaoke mode's stage on the GPU, to look at its word bubbles
//! and its rescues: a made-up song of words on one pitch and words
//! snaking over several (a melisma), a word missed alone then rescued by
//! the next one's shot (on the lane, and once long gone off it; "SAVED!"
//! slammed down behind the playhead as it lands), a line
//! in Japanese, and a word held three seconds (its bubble pumping, then
//! bursting big as it ends); sung as the notes go (the words missed sung well
//! off), in Karaoke mode's own fonts (as the player embeds them), the
//! stage drawn offscreen at 60 a second and the frames asked for saved as
//! PNGs (`OUT` with the frame's time before `.png`). With `--diva` the second
//! line shines Diva instead of Amazing (its word slammed down, to set
//! beside the word saved).
//!
//! ```text
//! cargo run --release -p jodeldiplom --example snake_frames -- OUT.png [W H] [--wander] [--diva] [--at SECONDS ...]
//! ```

use std::path::Path;
use std::sync::Arc;

use jodeldiplom::core::shine::{Reference, Shone, Tier};
use jodeldiplom::core::singing::{Cue, Singing};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::{Song, Stage, Tint};
use jodeldiplom::view::karaoke::{timed_lines, KaraokePicture, Score};

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// A word: its text, when (from, to, seconds), its notes' pitches (an
/// even share of its time each, hundredths of a MIDI note), and whether
/// it is missed (sung well off).
type Word = (&'static str, (f64, f64), &'static [u16], bool);

/// The song's lines.
const LINES: [&[Word]; 6] = [
    &[
        ("Sun", (2.0, 2.6), &[6000], false),
        ("beautiful", (2.7, 4.5), &[6400, 6900, 6700, 6200], false),
        ("day", (4.6, 5.4), &[6400], false),
    ],
    &[
        ("la", (6.2, 6.8), &[6000], false),
        ("miss", (6.9, 7.5), &[6200], true),
        ("hey", (7.6, 8.3), &[6700], false),
        ("yeah", (8.4, 9.6), &[6700, 7200, 6900], false),
    ],
    &[
        ("so", (10.0, 10.6), &[6200], false),
        ("gone", (10.7, 11.5), &[6400], true),
    ],
    &[
        ("back", (15.0, 15.7), &[6000], false),
        ("again", (15.8, 16.8), &[6200, 6500], false),
    ],
    &[
        ("こんにちは", (17.5, 18.5), &[6400, 6700], false),
        ("世界", (18.6, 19.5), &[6200], false),
    ],
    &[
        ("Af", (20.0, 20.5), &[6400], false),
        ("ri", (20.6, 21.0), &[6200], false),
        ("caaa", (21.1, 24.1), &[6000], false),
    ],
];

/// The song's lyrics and melody.
fn song() -> (Arc<jodel_lyrics::Lyrics>, jodel_rhythm::waveform::Melody) {
    let n = 26 * 100;
    let mut m = jodel_rhythm::waveform::Melody {
        cents: vec![0; n],
        sure: vec![0; n],
    };
    let lines = LINES
        .iter()
        .map(|words| jodel_lyrics::Line {
            words: words
                .iter()
                .map(|&(text, (s, e), notes, _)| {
                    let each = (e - s) / notes.len() as f64;
                    for (k, &c) in notes.iter().enumerate() {
                        let from = ((s + each * k as f64) * 100.0) as usize;
                        let to = ((s + each * (k + 1) as f64) * 100.0) as usize;
                        for i in from..to {
                            m.cents[i] = c;
                            m.sure[i] = 255;
                        }
                    }
                    jodel_lyrics::Word {
                        start: Some(s),
                        end: Some(e),
                        confidence: 0.9,
                        ..jodel_lyrics::Word::new(text)
                    }
                })
                .collect(),
            ..jodel_lyrics::Line::default()
        })
        .collect();
    let lyrics = jodel_lyrics::Lyrics {
        lines,
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    };
    (Arc::new(lyrics), m)
}

/// Whether the singer misses the word sung at `t`.
fn missed(t: f64) -> bool {
    LINES
        .iter()
        .flat_map(|l| l.iter())
        .any(|&(_, (s, e), _, miss)| miss && (s..e).contains(&t))
}

/// The frames looked at when none are asked for: a word on one pitch, a
/// melisma's string pushed full, held full and bursting as it ends, a shot
/// onto a word missed on the lane ("SAVED!" as it lands), one off its
/// edge, a shout, the Japanese line, a word held three seconds pumping and
/// bursting big.
const LOOKS: [f64; 24] = [
    2.15, 2.85, 2.95, 3.6, 4.5, 4.55, 4.62, 7.95, 8.05, 8.15, 8.3, 8.42, 8.5, 10.3, 15.3, 15.72,
    15.8, 18.0, 21.3, 22.5, 23.6, 24.1, 24.15, 24.25,
];

fn main() {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().expect("OUT.png").clone();
    let (w, h) = match (
        args.get(1).and_then(|a| a.parse().ok()),
        args.get(2).and_then(|a| a.parse().ok()),
    ) {
        (Some(w), Some(h)) => (w, h),
        _ => (1600usize, 900usize),
    };
    let mut wanted: Vec<f64> = args
        .iter()
        .skip_while(|a| *a != "--at")
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    if wanted.is_empty() {
        wanted = LOOKS.to_vec();
    }
    let wanders = args.iter().any(|a| a == "--wander");
    let diva = args.iter().any(|a| a == "--diva");
    let (lyrics, melody) = song();
    let mut singing = Singing::default();
    singing.prepare(
        Path::new("song"),
        &lyrics,
        &jodeldiplom::core::singing::melodic(&melody),
    );
    // A reference to sing against: the meter shows, as in a game (the
    // Amazing shout).
    let phrases = vec![None; singing.notes.lines.len()];
    singing.set_reference(Some(Arc::new(Reference { phrases })));
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    let mut gpu = Offscreen::new(false).expect("a GPU");
    let mut stage = Stage::default();
    gpu.set_plain_ground(w as u32, h as u32);
    let last = wanted.iter().copied().fold(0.0, f64::max);
    let (mut heard, mut f, mut told) = (0usize, 0usize, 0usize);
    loop {
        let now = f as f64 / 60.0;
        if now > last + 1e-9 {
            break;
        }
        f += 1;
        // The singer on the notes (with `--wander`, wandering a semitone
        // and a half above and below them and back), the words missed a
        // fourth and more off.
        while (heard as f64) / 100.0 <= now {
            let t = heard as f64 / 100.0;
            let wander = if wanders {
                150.0 * (std::f64::consts::TAU * t / 1.7).sin()
            } else {
                0.0
            };
            let off = if missed(t) { 450.0 } else { wander };
            let c = singing.word_at(t).map(|(_, c)| (c + off) as f32);
            singing.hear(t, c);
            heard += 1;
            // The second line shines Amazing as it ends (its shout over
            // the meter), or Diva.
            if (t - 9.9).abs() < 1e-6 {
                singing.decided(t, second_line(diva));
            }
        }
        for m in &singing.happenings()[told..] {
            match m.cue {
                Cue::Shot { from, to, .. } => {
                    let lands = m.at + jodeldiplom::core::bubbles::FLIGHT;
                    println!("{:.2}: shot {from:?} -> {to:?}, lands {lands:.2}", m.at)
                }
                Cue::Pop(b) => {
                    // A word rescued: a shot to it before.
                    let to = (b.line, b.word);
                    let shot = |c: &Cue| matches!(c, Cue::Shot { to: t, .. } if *t == to);
                    let rescued = singing.happenings().iter().any(|m| shot(&m.cue));
                    let rescued = if rescued { " (rescued)" } else { "" };
                    println!("{:.2}: pop {to:?}{rescued}", m.at)
                }
                _ => {}
            }
        }
        told = singing.happenings().len();
        let picture = picture_at(&sung, now, &singing);
        let song = Song::new(&singing, sung.clone(), Some(26.0));
        let area = (0.0, 0.0, w as f32, h as f32);
        let frame = stage.scene(
            (&song, true),
            &picture,
            area,
            (now, 1.0 / 60.0),
            &Tint::STAGE,
        );
        gpu.set_stage(frame.as_ref(), w as u32, h as u32);
        if !wanted.iter().any(|&t| (t - now).abs() < 0.5 / 60.0) {
            continue;
        }
        let shown = gpu.show_frame(w as u32, h as u32).expect("a frame");
        let mut img = image::RgbImage::new(w as u32, h as u32);
        for (i, p) in shown.iter().enumerate() {
            img.put_pixel(
                (i % w) as u32,
                (i / w) as u32,
                image::Rgb([(p >> 16) as u8, (p >> 8) as u8, *p as u8]),
            );
        }
        let name = out.replace(".png", &format!("{now:05.2}.png"));
        let mut png = durable::AtomicFile::create(Path::new(&name)).unwrap();
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        png.commit().unwrap();
        println!(
            "{name}: score {}, streak {}, rescued {}",
            singing.tally.score, singing.tally.streak, singing.tally.rescued
        );
    }
}

/// The second line's shine: Amazing, or Diva.
fn second_line(diva: bool) -> Shone {
    Shone {
        line: 1,
        end: 9.6,
        value: 0.85,
        top: 0.9,
        tier: Some(Tier::named(if diva { "Diva" } else { "Amazing" })),
    }
}

fn picture_at(sung: &[&jodel_lyrics::Line], now: f64, singing: &Singing) -> KaraokePicture {
    KaraokePicture {
        bar: 5.0 / 24.0,
        reach: 0.0,
        lines: timed_lines(sung, now).unwrap_or_default(),
        count: None,
        cue: None,
        controls: None,
        next: None,
        before: Vec::new(),
        moved: 1.0,
        score: Some(Score {
            points: singing.tally.score,
            streak: singing.tally.streak,
        }),
        result: None,
    }
}
