//! The stage's frames through a scripted singing (with its lane, and without
//! it: the lyrics set in the middle): every tier in turn, Good to Diva, the
//! streak lost, Diva again, a seek back (the scoring started over, and the
//! stage with it: nothing of the run before kept) and Diva once more, at 60
//! frames a second for half a minute, the streak climbing through every rung
//! of the multiplier and starting over, again and again. Every emitted
//! shape, path, dough record and burst is checked to be finite and every
//! expected tier effect must appear. The song is the one the GPU's timings
//! sing (`common/sung.rs`).

use std::path::Path;
use std::sync::Arc;

use jodeldiplom::core::shine::{Reference, Shone, Tier};
use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::stage::gpu::{Instance, Shape, StageFrame};
use jodeldiplom::gui::stage::{Song, Stage, Tint};

#[path = "common/sung.rs"]
mod sung;
use sung::{picture_at, song, FPS, LENGTH};

/// The frames: how many in all, and the one the song is sought back at
/// (by [`SEEK`] seconds).
const FRAMES: u32 = 1800;
const SOUGHT: u32 = 1320;
const SEEK: f64 = 10.0;

/// The phrases decided, by frame: every tier in turn from frame 120 to
/// 840, none, the top twice, then the second tier.
fn decisions() -> Vec<(u32, Option<Tier>)> {
    let last = (Tier::COUNT - 1).max(1) as u32;
    let mut all: Vec<(u32, Option<Tier>)> = (Tier::ALL.into_iter().zip(0..))
        .map(|(t, i)| (120 + 720 * i / last, Some(t)))
        .collect();
    all.extend([
        (1080, None),
        (1200, Some(Tier::TOP)),
        (1500, Some(Tier::TOP)),
        (1620, Some(Tier::ALL[1])),
    ]);
    all
}

/// Verifies every numeric field in `f` is finite (no NaN/Inf drawn).
fn check_finite(f: &StageFrame, frame_no: u32) {
    assert!(f.clock.is_finite(), "frame {frame_no}: clock {}", f.clock);
    let check_inst = |i: &Instance| {
        for v in [i.quad, i.color, i.color2, i.uv] {
            assert!(
                v.iter().all(|x| x.is_finite()),
                "frame {frame_no}: non-finite instance {v:?}"
            );
        }
        // `params[1]` intentionally uses +/-INFINITY as a split sentinel on text.
        for v in [i.shape, i.params, i.strain] {
            assert!(
                v.iter().all(|x| !x.is_nan()),
                "frame {frame_no}: NaN in instance {v:?}"
            );
        }
    };
    for i in (f.behind.iter().chain(&f.instances))
        .chain(&f.top)
        .chain(&f.lights)
        .chain(&f.screen)
    {
        check_inst(i);
    }
    for p in &f.paths {
        assert!(p.iter().all(|x| x.is_finite()), "frame {frame_no}: path");
    }
    for p in &f.doughs {
        let s = &p.stir;
        assert!(
            [s.length, s.quality, s.progress]
                .iter()
                .all(|x| x.is_finite()),
            "frame {frame_no}: dough stir"
        );
    }
    for s in (f.sprays.iter().chain(&f.light_sprays)).chain(&f.under_sprays) {
        assert!(
            [
                s.at.0, s.at.1, s.half.0, s.half.1, s.start, s.drift, s.size, s.rgb[0], s.rgb[1],
                s.rgb[2]
            ]
            .iter()
            .all(|x| x.is_finite()),
            "frame {frame_no}: spray"
        );
    }
}

/// Runs the scripted singing (with its `lane`, else the lyrics set in the
/// middle), checking every frame is finite and returning each shape's count
/// over all frames.
fn run_scripted(lane: bool) -> std::collections::BTreeMap<String, usize> {
    let (lyrics, melody) = song();
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    let mut singing = Singing::default();
    singing.prepare(
        Path::new("song"),
        &lyrics,
        &jodeldiplom::core::singing::melodic(&melody),
    );
    let phrases = vec![None; singing.notes.lines.len()];
    singing.set_reference(Some(Arc::new(Reference { phrases })));
    let mut stage = Stage::default();
    let mut counts = std::collections::BTreeMap::new();
    let mut heard = 0usize;
    let decided = decisions();
    // The streak climbing past the top's rung, then over again.
    let climb = Tier::TOP.spec().streak + 15;
    for f in 0..FRAMES {
        let mut now = f64::from(f) / FPS;
        if f >= SOUGHT {
            now -= SEEK;
            if f == SOUGHT {
                heard = (now * 100.0) as usize;
            }
        }
        while (heard as f64) / 100.0 <= now {
            let t = heard as f64 / 100.0;
            let c = singing.word_at(t).map(|(_, c)| c as f32);
            singing.hear(t, c);
            heard += 1;
        }
        if let Some(&(_, tier)) = decided.iter().find(|(at, _)| *at == f) {
            let shone = Shone {
                line: (f / 240) as usize,
                end: now,
                value: 1.0,
                top: 0.9,
                tier,
            };
            singing.decided(now, shone);
        }
        singing.tally.streak = (f / 12) % climb;
        let picture = picture_at(&sung, now, &singing);
        let song = Song::new(&singing, sung.clone(), Some(LENGTH));
        let area = (0.0, 0.0, 1600.0, 900.0);
        let step = (now, 1.0 / 60.0);
        let frame = stage.scene((&song, lane), &picture, area, step, &Tint::STAGE);
        let frame = frame.expect("a stage");
        check_finite(&frame, f);
        for i in frame
            .behind
            .iter()
            .chain(&frame.instances)
            .chain(&frame.top)
            .chain(&frame.lights)
            .chain(&frame.screen)
        {
            *counts
                .entry(Shape::name_of(i.params[0]).to_owned())
                .or_insert(0) += 1;
        }
        // The screen passes' bits of felt and clay are the bulbs'.
        let bits = (frame.screen.iter())
            .filter(|i| i.is(Shape::FeltBit) || i.is(Shape::ClayBit))
            .count();
        *counts.entry("bulbs".to_owned()).or_insert(0) += bits;
        for s in (frame.sprays.iter().chain(&frame.light_sprays)).chain(&frame.under_sprays) {
            *counts.entry(format!("{:?}", s.kind)).or_insert(0) += 1;
        }
    }
    counts
}

/// The scripted singing emits every tier's effect shapes cleanly (the
/// lane's glow, flames, bands, swirl, edge fire, bulbs, coins, word slam,
/// dough, felt and clay) with finite geometry across all frames and seek.
#[test]
fn the_stage_draws_the_same_frames() {
    let counts = run_scripted(true);
    for name in [
        "bands",
        "swirl",
        "glow",
        "blaze",
        "dough",
        "dough ink",
        "StepUp",
        "DiscoBalls",
        "Jackpot",
        "edge fire",
        "bulbs",
        "CoinFlick",
        "slam",
        "SlamDust",
        "felt",
        "clay",
    ] {
        assert!(
            counts.get(name).is_some_and(|&n| n > 0),
            "{name}: {counts:?}"
        );
    }
}

/// The same singing without the lane (the notes off): the lyrics set in
/// the middle and the score draw finite frames with text and felt shapes.
#[test]
fn the_lyrics_set_in_the_middle_draw_the_same_frames() {
    let counts = run_scripted(false);
    assert!(counts.get("text").is_some_and(|&n| n > 0), "{counts:?}");
    assert!(counts.get("felt").is_some_and(|&n| n > 0), "{counts:?}");
}
