//! The flights keep off the words, song-wide: a made-up song of a few
//! minutes (lines of short words and long held ones, high and low, sung
//! on their notes) sung at the top tier all through, so a flight comes
//! every while, its stage laid frame by frame at 60 a second as the
//! window lays it, in every theme (each its own flight). Over every frame,
//! from what the frame draws (each word's string where its middle line
//! is, as thick as its dough swells at most and cut where the lane's felt
//! ends; each figure in front of the stage by its quads as they move, but
//! the light it throws): never more than
//! [`jodeldiplom::gui::fx::flight::FRONT_MOST`] figures in front, a
//! figure that can be lifted (Classic's disco balls) never over a word,
//! and any other never over one word longer than
//! [`jodeldiplom::gui::fx::flight::clear::COVER_MOST`] at a stretch. Each
//! theme's longest stretch over one word is printed, in front and of
//! every figure (behind too: what the rule kept out of the way). No two of
//! Classic's disco balls, behind or in front, ever meet.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use jodeldiplom::core::shine::{Reference, Shone, Tier};
use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::fx::flight::{apart, clear, Row, FRONT_MOST, ROWS};
use jodeldiplom::gui::particles::{sprite, Kind, Look, Spray, MOTIONS, QUADS, REST};
use jodeldiplom::gui::stage::gpu::{Shape, StageFrame};
use jodeldiplom::gui::stage::shapes::dough::SWOLLEN;
use jodeldiplom::gui::stage::{Song, Stage, Tint};
use jodeldiplom::theme::Theme;

#[path = "common/sung.rs"]
mod sung;

/// Frames a second.
const FPS: f64 = 60.0;
/// The window.
const AREA: (f32, f32, f32, f32) = (0.0, 0.0, 1600.0, 900.0);

/// A made-up song `length` seconds long from `seed`: lines of three to
/// seven words, most short, some held long, a word now and then over two
/// notes, its pitches all over the lane; its lyrics and its melody.
fn song(length: f64, seed: u32) -> (Arc<jodel_lyrics::Lyrics>, jodel_rhythm::waveform::Melody) {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(s >> 8) / f64::from(1u32 << 24)
    };
    let n = (length * 100.0) as usize;
    let mut m = jodel_rhythm::waveform::Melody {
        cents: vec![0; n],
        sure: vec![0; n],
    };
    let mut lines = Vec::new();
    let mut at = 2.0;
    'song: loop {
        let mut words = Vec::new();
        for _ in 0..3 + (next() * 5.0) as usize {
            let long = if next() < 0.15 {
                1.5 + 2.5 * next()
            } else {
                0.25 + 0.8 * next()
            };
            let end = at + long;
            if end + 1.0 > length {
                break 'song;
            }
            let pitch = 5400.0 + 2400.0 * next();
            let bend = if next() < 0.2 { 300.0 * next() } else { 0.0 };
            for i in (at * 100.0) as usize..(end * 100.0) as usize {
                let half = (i as f64) / 100.0 > at + long / 2.0;
                m.cents[i] = (pitch + if half { bend } else { 0.0 }) as u16;
                m.sure[i] = 255;
            }
            words.push(jodel_lyrics::Word {
                start: Some(at),
                end: Some(end),
                confidence: 0.9,
                ..jodel_lyrics::Word::new(["la", "shine", "tonight", "oh", "away"][words.len() % 5])
            });
            at = end + 0.05 + 0.25 * next();
        }
        if !words.is_empty() {
            lines.push(jodel_lyrics::Line {
                words,
                ..jodel_lyrics::Line::default()
            });
        }
        at += 0.5 + 2.5 * next();
    }
    let lyrics = jodel_lyrics::Lyrics {
        lines,
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    };
    (Arc::new(lyrics), m)
}

/// The words' boxes as `frame` draws them: each string's middle line, as
/// far round as its dough swells at most, cut to its shape's quad (cut where
/// the lane's felt ends); by its key.
fn pills(frame: &StageFrame) -> Vec<(u64, [f32; 4])> {
    let mut out = Vec::new();
    for (k, piece) in frame.doughs.iter().enumerate() {
        let Some(shape) =
            (frame.instances.iter()).find(|i| i.is(Shape::Dough) && i.shape[0] as usize == k)
        else {
            continue;
        };
        let line = &frame.paths[piece.word.line()];
        let r = piece.word.radius() * SWOLLEN;
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in line {
            (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
        }
        let b = [
            (x0 - r).max(shape.quad[0]),
            y0 - r,
            (x1 + r).min(shape.quad[2]),
            y1 + r,
        ];
        if b[0] < b[2] {
            out.push((piece.key, b));
        }
    }
    out
}

/// A figure: its flight's start and seed, its number.
type Who = (u32, u32, u32);

/// The figures of the flights in `sprays` at `clock` with their boxes (each
/// quad's but the light it throws), and their flight's row.
fn figures(sprays: &[Spray], clock: f32) -> HashMap<Who, (&'static Row, Vec<[f32; 4]>)> {
    let mut out: HashMap<Who, (&'static Row, Vec<[f32; 4]>)> = HashMap::new();
    for s in sprays {
        let Some(row) = ROWS
            .iter()
            .find(|r| r.kind == s.kind || r.body == Some(s.kind))
        else {
            continue;
        };
        let (of, _) = MOTIONS[s.kind.code() as usize].figure_of.expect("figures");
        for q in 0..QUADS {
            let Some(p) = sprite(s, q, clock) else {
                continue;
            };
            let figure = of(q).unwrap_or(REST);
            if figure == REST || p.look.thrown() || p.alpha <= 0.0 {
                continue;
            }
            let b = clear::quad_box(p.at, p.half, p.turn);
            let who = (s.start.to_bits(), s.seed, figure);
            out.entry(who).or_insert((row, Vec::new())).1.push(b);
        }
    }
    out
}

/// The disco balls drawn at `clock` (`now` the frame's time) behind the
/// stage (`under`) and in front: no ball (its round, as wide as its quad)
/// meets another, nor the wire of another in its layer or in front of it
/// (a wire behind may pass behind a ball in front); each layer holds at
/// most its share of the window's width. How many were drawn, and how many
/// hung in the lower half of the lane.
fn balls_apart(under: &[Spray], front: &[Spray], clock: f32, now: f64) -> (usize, usize) {
    let (mut balls, mut wires) = (Vec::new(), Vec::new());
    for (sprays, ahead) in [(under, false), (front, true)] {
        let mut layer = 0;
        for s in sprays.iter().filter(|s| s.kind == Kind::DiscoBodies) {
            let (of, _) = MOTIONS[s.kind.code() as usize].figure_of.expect("figures");
            for q in 0..QUADS {
                let Some(p) = sprite(s, q, clock) else {
                    continue;
                };
                let who = (s.start.to_bits(), s.seed, of(q).unwrap_or(REST));
                match p.look {
                    Look::DiscoBall => {
                        let (x, y, h) = (p.at.0, p.at.1, p.half.0);
                        balls.push((who, ahead, [x - h, y - h, x + h, y + h]));
                        // One fading out counts for no layer.
                        layer += usize::from(p.alpha >= 1.0);
                    }
                    Look::Wire => {
                        let b = clear::quad_box(p.at, p.half, p.turn);
                        wires.push((who, ahead, b));
                    }
                    _ => {}
                }
            }
        }
        let most = apart::most(AREA.2);
        assert!(layer <= most, "{layer} balls in a layer at {now}");
    }
    for (i, (who, ahead, b)) in balls.iter().enumerate() {
        let others = balls[..i]
            .iter()
            .chain(wires.iter().filter(|w| w.1 || !ahead));
        for (other, _, o) in others {
            assert!(
                other == who || !clear::overlap(b, o),
                "disco ball {who:?} meets {other:?} at {now}: {b:?} {o:?}"
            );
        }
    }
    let lane = AREA.3 * 0.75;
    let low = balls.iter().filter(|(_, _, b)| b[1] + b[3] > lane).count();
    (balls.len(), low)
}
/// The longest stretches (frames) a figure was over one word, in front and
/// of all, how many frames a figure was in front, lifted, the most disco
/// balls drawn at once and how many ball-frames hung low in the lane.
#[derive(Default, Debug)]
struct Seen {
    front: u32,
    all: u32,
    shown: u32,
    lifted: u32,
    balls: usize,
    low: usize,
}

/// Each figure's stretch over each word: since which frame, the last.
type Stretches = HashMap<(Who, u64), (u32, u32)>;

/// Over frame `f`, the figures `of` over `pills`: each stretch kept in
/// `runs`, the longest returned.
fn stretch(
    runs: &mut Stretches,
    f: u32,
    of: &HashMap<Who, (&'static Row, Vec<[f32; 4]>)>,
    pills: &[(u64, [f32; 4])],
) -> u32 {
    let mut most = 0;
    for (who, (_, boxes)) in of {
        for (id, p) in pills {
            if !boxes.iter().any(|b| clear::overlap(b, p)) {
                continue;
            }
            let run = runs.entry((*who, *id)).or_insert((f, f));
            if run.1 + 1 < f {
                run.0 = f;
            }
            run.1 = f;
            most = most.max(run.1 - run.0 + 1);
        }
    }
    most
}

/// `theme`'s stage over a made-up song `length` seconds long, every frame
/// held to the rule; what was seen.
fn sing(theme: &'static Theme, length: f64) -> Seen {
    let (lyrics, melody) = song(length, 0x5EED ^ length as u32);
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    let mut singing = Singing::default();
    singing.prepare(
        Path::new("song"),
        &lyrics,
        &jodeldiplom::core::singing::melodic(&melody),
    );
    let phrases = vec![None; singing.notes.lines.len()];
    singing.set_reference(Some(Arc::new(Reference { phrases })));
    // Each line decided at the top as it ends.
    let ends: Vec<f64> = (lyrics.lines.iter())
        .map(|l| l.words.last().and_then(|w| w.end).unwrap_or(0.0))
        .collect();
    let mut stage = Stage::default();
    let (mut heard, mut decided) = (0usize, 0usize);
    let (mut runs_front, mut runs_all) = (Stretches::new(), Stretches::new());
    let mut seen = Seen::default();
    for f in 0..(length * FPS) as u32 {
        let now = f64::from(f) / FPS;
        while (heard as f64) / 100.0 <= now {
            let t = heard as f64 / 100.0;
            let c = singing.word_at(t).map(|(_, c)| c as f32);
            singing.hear(t, c);
            heard += 1;
        }
        while decided < ends.len() && ends[decided] <= now {
            let shone = Shone {
                line: decided,
                end: now,
                value: 1.0,
                top: 0.9,
                tier: Some(Tier::TOP),
            };
            singing.decided(now, shone);
            decided += 1;
        }
        singing.tally.streak = 200;
        let picture = sung::picture_at(&sung, now, &singing);
        let song = Song {
            theme,
            look: jodeldiplom::themes::dough::built_in(theme.name),
            ..Song::new(&singing, sung.clone(), Some(length))
        };
        let step = (now, (1.0 / FPS) as f32);
        let frame = stage.scene((&song, true), &picture, AREA, step, &Tint::STAGE);
        let frame = frame.expect("a stage");
        let clock = frame.clock;
        let pills = pills(&frame);
        let front = figures(&frame.sprays, clock);
        assert!(
            front.len() <= FRONT_MOST,
            "{}: {} in front at {now}",
            theme.name,
            front.len()
        );
        let (balls, low) = balls_apart(&frame.under_sprays, &frame.sprays, clock, now);
        (seen.balls, seen.low) = (seen.balls.max(balls), seen.low + low);
        let mut all = figures(&frame.under_sprays, clock);
        for (who, (row, boxes)) in &front {
            if MOTIONS[row.kind.code() as usize].lifts {
                for (id, p) in &pills {
                    assert!(
                        !boxes.iter().any(|b| clear::overlap(b, p)),
                        "{}: a lifted figure over word {id:x} at {now}: {boxes:?} {p:?}",
                        theme.name
                    );
                }
            }
            seen.shown += 1;
            all.entry(*who).or_insert((row, Vec::new())).1.extend(boxes);
        }
        seen.lifted += (frame.sprays.iter())
            .filter(|s| (0..3).any(|i| s.lift.of_figure(i) > 0.0))
            .count() as u32;
        seen.front = seen.front.max(stretch(&mut runs_front, f, &front, &pills));
        seen.all = seen.all.max(stretch(&mut runs_all, f, &all, &pills));
        let most = clear::COVER_MOST * FPS as f32 + 1e-3;
        assert!(
            seen.front as f32 <= most,
            "{}: a figure over a word {} frames at {now}",
            theme.name,
            seen.front
        );
    }
    eprintln!(
        "{}: longest over a word in front {:.3} s, of all figures {:.3} s; \
         figure-frames in front {}, frames lifting {}",
        theme.name,
        f64::from(seen.front) / FPS,
        f64::from(seen.all) / FPS,
        seen.shown,
        seen.lifted
    );
    seen
}

/// Classic over a song of three minutes: its disco balls in front never
/// over a word, lifted out of the way, never more than two in front; no two
/// balls ever meeting, a layer never holding more than its share of the
/// width, many at once, some low in the lane.
#[test]
fn the_disco_balls_keep_off_the_words_all_song() {
    let seen = sing(&jodeldiplom::theme::CLASSIC, 180.0);
    assert_eq!(seen.front, 0, "{seen:?}");
    assert!(seen.shown > 1000 && seen.lifted > 0, "{seen:?}");
    assert!(seen.balls >= 5 && seen.low > 1000, "{seen:?}");
}

/// Every other theme over a song of a minute: never more than two figures
/// in front, none over a word longer than the rule lets it; some in front.
#[test]
fn every_flight_crosses_the_words_only_briefly() {
    for theme in [
        &jodeldiplom::theme::WINTER,
        &jodeldiplom::theme::HALLOWEEN,
        &jodeldiplom::theme::SPRING,
        &jodeldiplom::theme::SUMMER,
        &jodeldiplom::theme::FALL,
    ] {
        let seen = sing(theme, 60.0);
        assert!(seen.shown > 100, "{}: {seen:?}", theme.name);
    }
}
