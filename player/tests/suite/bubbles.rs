//! The word bubbles of Karaoke mode as the window draws them: each filling
//! with liquid as it is sung, a word counted swept full, held full to
//! its end, straining, then bursting whole (it overfills, tears, its liquid
//! splashing out, and is gone), in the lyrics the GPU's stage sets in the
//! middle (no lane: its liquid and its burst over
//! its bar), and on the stage's lane; the voice heard as it comes
//! or 264 ms late (the bubbles go by the singing's own time, so the sweep
//! and the burst are seen whole either way). A bubble only partly filled
//! never strains or bursts; one no longer full after a seek back shows
//! again. With `JODEL_FRAMES` set to a folder, the window's frames are
//! saved there as PNGs.

use crate::common;

use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::particles::{Kind, Spray};
use jodeldiplom::gui::stage::gpu::{Instance, Shape, StageFrame};
use jodeldiplom::gui::stage::shapes::made::role;
use jodeldiplom::gui::stage::{comet, crumbs, Song, Stage, BEAT};
use jodeldiplom::view::bubbles::{BURST, SWELL};
use jodeldiplom::view::karaoke::KaraokePicture;

/// When "la" of [`common::bubble_song`] bursts: as it ends (it counts at
/// 0.10 s, its 11th frame hit, a tenth of the 100 it has and one more;
/// swept full then, it is held full to its end).
const POPPED: f64 = 1.0;

/// How long "la" is sung for it to fill partly and never count (under the
/// tenth it asks).
const PARTLY: f64 = 0.06;

/// `pixels` (`0x00RRGGBB`, `w` wide) as a PNG at `name` in the folder
/// `JODEL_FRAMES` names, where it is set (to look at a frame).
fn save_frame(name: &str, pixels: &[u32], w: usize) {
    let Some(dir) = std::env::var_os("JODEL_FRAMES") else {
        return;
    };
    let h = pixels.len() / w;
    let mut img = image::RgbImage::new(w as u32, h as u32);
    for (i, p) in pixels.iter().enumerate() {
        let rgb = image::Rgb([(p >> 16) as u8, (p >> 8) as u8, *p as u8]);
        img.put_pixel((i % w) as u32, (i / w) as u32, rgb);
    }
    let mut png = durable::AtomicFile::create(&std::path::Path::new(&dir).join(name)).unwrap();
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    png.commit().unwrap();
}

/// The user's delay: how late the voice comes.
const LATE: f64 = 0.264;

/// `singing` of [`common::bubble_song`] heard up to `heard` seconds into
/// the song as heard, the voice coming `late`: its frames up to then less
/// that (from `next`, the first not yet heard); the next to hear.
fn hear_to(singing: &mut Singing, next: f64, heard: f64, late: f64) -> f64 {
    common::sing_bubbles(singing, next, heard - late);
    (((heard - late) * 100.0).floor() + 1.0).max(0.0) / 100.0
}

/// `singing` hears its frames from `from` to `to` seconds into the song
/// (going back to `from` first, as after a seek), sung on "la"'s note
/// before `until`, silent after.
fn hear_until(singing: &mut Singing, (from, to): (f64, f64), until: f64) {
    let mut i = (from * 100.0).round() as u32;
    while f64::from(i) / 100.0 <= to {
        let t = f64::from(i) / 100.0;
        singing.hear(t, (t < until - 1e-9).then_some(6000.0));
        i += 1;
    }
}

/// What a window with a GPU draws of `picture` at `w` × `h`, `heard`
/// seconds into the song: the stage with its lyrics set in the middle (no
/// lane), and of it the bubbles' liquid and their bursts.
struct Staged {
    frame: StageFrame,
    bubbles: Vec<Instance>,
    sprays: Vec<Spray>,
}

fn staged(picture: &KaraokePicture, (w, h): (usize, usize), heard: f64) -> Staged {
    let singing = Singing::default();
    let song = Song::new(&singing, Vec::new(), None);
    let area = (0.0, 0.0, w as f32, h as f32);
    let tint = &jodeldiplom::gui::stage::Tint::STAGE;
    let frame = Stage::default()
        .scene((&song, false), picture, area, (heard, 0.0), tint)
        .expect("the lyrics");
    let bubbles = (frame.instances.iter())
        .filter(|i| i.is(Shape::Liquid))
        .copied()
        .collect();
    let sprays = frame.sprays.clone();
    Staged {
        frame,
        bubbles,
        sprays,
    }
}

/// `picture` with its line being sung's bubbles undrawn (`notes`) or
/// none with liquid or bursting.
fn without(picture: &KaraokePicture, notes: bool) -> KaraokePicture {
    let mut p = picture.clone();
    for l in &mut p.lines {
        if notes {
            l.notes.clear();
        }
        l.liquid.clear();
    }
    p
}

/// The bars the stage draws under the line sung in `s`.
fn bars(s: &Staged) -> usize {
    (s.frame.instances.iter())
        .filter(|i| i.is(Shape::Pill))
        .count()
}

/// Whether the stage draws "la"'s bar under `picture`'s lyrics set in the
/// middle: one bar more than without it (and with nothing bursting).
fn la_bar(picture: &KaraokePicture) -> bool {
    let mut no_la = without(picture, false);
    no_la.lines[0].notes.remove(0);
    let size = (640, 360);
    bars(&staged(picture, size, 0.0)) > bars(&staged(&no_la, size, 0.0))
}

/// A stage of [`common::bubble_song`] at `now` (the voice `late`), made
/// afresh (its pills are as the bubbles are each frame).
fn stage_at(singing: &Singing, lyrics: &jodel_lyrics::Lyrics, now: f64, late: f64) -> StageFrame {
    let picture = common::bubble_picture(singing, lyrics, (now, late));
    let mut song = Song::new(singing, lyrics.lines.iter().collect(), Some(3.0));
    song.late = late;
    Stage::default().frame(&song, &picture, (0.0, 0.0, 800.0, 450.0), now, 1.0 / 60.0)
}

/// The words' strings on a stage, those overfilling (giving off light as
/// they swell), and the most any is sung (0 to 1).
fn word_pills(frame: &StageFrame) -> (usize, usize, f32) {
    let strings = (frame.instances.iter())
        .filter(|i| i.is(Shape::Dough))
        .count();
    let swelling = (frame.doughs.iter())
        .filter(|d| d.word.emit() > 0.15)
        .count();
    let sung = (frame.doughs.iter())
        .map(|d| d.word.progress())
        .fold(0.0, f32::max);
    (strings, swelling, sung)
}

/// The crumbs of a stage's words bursting (clay beads, felt chips).
fn crumbs(frame: &StageFrame) -> usize {
    frame
        .instances
        .iter()
        .filter(|i| crumbs::is_crumb(i))
        .count()
}
/// A word counted in the window's picture, the voice 264 ms late: the
/// bubble's bar fills (seen part way: the stage's lyrics set in the
/// middle, its liquid over the bar drawn empty); from its burst on it is
/// no longer drawn, its burst ([`jodeldiplom::gui::particles`]) for as long
/// as it lasts, nothing after.
#[test]
fn a_bubble_bursts_over_the_picture_and_is_gone_from_it() {
    let (mut singing, lyrics) = common::bubble_song();
    let (w, h) = (640usize, 360usize);
    let (mut heard, mut next, mut part_way) = (0.0, 0.0, false);
    let (mut seen, mut after, mut liquid) = (None, None, 0);
    while heard < POPPED + BURST + 0.15 + LATE {
        heard += 0.015;
        next = hear_to(&mut singing, next, heard, LATE);
        let picture = common::bubble_picture(&singing, &lyrics, (heard, LATE));
        let over = staged(&picture, (w, h), heard);
        {
            let line = &picture.lines[0];
            let filled: f32 = line.hits.iter().map(|h| h.1 - h.0).sum();
            part_way |= filled > 0.6 && filled < 1.9;
            match line.liquid.first() {
                Some(b) if !b.begun() => {
                    liquid += 1;
                    assert!(over.sprays.is_empty());
                    // Its liquid, with a GPU (once there is a pixel of it):
                    // as high as its level.
                    assert!(over.bubbles.len() <= 1);
                    if b.level > 0.1 {
                        assert_eq!(over.bubbles.len(), 1, "{}", b.level);
                    }
                    if let Some(l) = over.bubbles.first() {
                        let share = (l.uv[1] - l.uv[0]) / (2.0 * l.shape[2]);
                        assert!((share - b.level as f32).abs() < 1e-3);
                        assert_eq!(l.living(), b.level < 1.0);
                    }
                }
                Some(b) if b.bursting().is_some() && seen.is_none() => {
                    seen = Some(picture.clone());
                    // One burst, as the bubble's bar is: from its burst's
                    // start on the singing's clock.
                    assert_eq!(over.sprays.len(), 1);
                    assert_eq!(over.sprays[0].kind, Kind::Burst);
                    let start = f64::from(over.sprays[0].start);
                    assert!((start - POPPED).abs() < 0.011, "{start}");
                }
                Some(b) if b.bursting().is_none() && after.is_none() => {
                    assert!(over.sprays.is_empty() && over.bubbles.is_empty(), "over");
                    after = Some(picture.clone());
                }
                _ => {}
            }
        }
    }
    assert!(part_way, "the sweep seen part way");
    assert!(liquid > 5, "its liquid while it fills: {liquid}");
    for picture in [seen.expect("a burst"), after.expect("over")] {
        // Its bar not drawn: as with no bars at all but "lo"'s.
        let (a, b) = (
            staged(&picture, (w, h), 0.0),
            staged(&without(&picture, false), (w, h), 0.0),
        );
        let c = staged(&without(&picture, true), (w, h), 0.0);
        assert!(
            bars(&a) < bars(&b),
            "the bar gone: {} {}",
            bars(&a),
            bars(&b)
        );
        assert!(b.sprays.is_empty() && b.bubbles.is_empty());
        assert!(bars(&a) > 0 && bars(&c) == 0, "\"lo\"'s bar still drawn");
    }
}

/// A frame of the picture of [`common::bubble_song`] at `at` (the voice
/// as it comes) sung on "la" until `until`, for a window with a GPU: the
/// stage with its lyrics set in the middle.
fn picture_at(until: f64, at: f64, size: (usize, usize)) -> Staged {
    let (mut singing, lyrics) = common::bubble_song();
    hear_until(&mut singing, (0.0, at), until);
    let picture = common::bubble_picture(&singing, &lyrics, (at, 0.0));
    staged(&picture, size, at)
}

/// The bubble of the lyrics set in the middle, drawn by the GPU over its
/// bar (offscreen): partly filled (its liquid gold to its level over its
/// bar drawn empty, the bar as drawn past its front), straining just before
/// full (larger than its bar), overfilling (larger still), splashing and
/// after. Its liquid lights the frame where its instance says; each part of
/// its burst (its drops, its bits of skin, its sparkles) where the
/// processor's reference of the shader
/// ([`jodeldiplom::gui::particles::sprite`]) puts it; nothing far from
/// them changes, and after, nothing at all. Skipped (with a note) without
/// a GPU.
#[test]
fn the_gpu_draws_the_bubbles_over_the_picture() {
    use jodeldiplom::gui::particles::{sprite, Look, QUADS};
    use jodeldiplom::gui::present::Offscreen;
    let mut gpu = match Offscreen::new(false) {
        Ok(gpu) => gpu,
        Err(e) => {
            jodel_testkit::needs::no_gpu(e);
            return;
        }
    };
    let (w, h) = (800usize, 450usize);
    let lum = |p: u32| ((p >> 16) & 255) + ((p >> 8) & 255) + (p & 255);
    for (name, until, at) in [
        ("partial", PARTLY, 0.8),
        ("pressure", 0.15, POPPED - 0.012),
        ("bulge", 0.15, POPPED + SWELL * 0.6),
        ("splash", 0.15, POPPED + 0.29),
        ("after", 0.15, POPPED + BURST + 0.1),
    ] {
        let over = picture_at(until, at, (w, h));
        let bursting = matches!(name, "bulge" | "splash");
        let liquid = matches!(name, "partial" | "pressure" | "bulge");
        assert_eq!(over.sprays.len(), usize::from(bursting), "{name}");
        assert_eq!(over.bubbles.len(), usize::from(liquid), "{name}");
        let mut sprays = over.sprays.clone();
        if name == "splash" {
            // And two words scored, the second as the multiplier goes up.
            for (k, kind) in [(0, Kind::Scored), (1, Kind::StepUp)] {
                sprays.push(Spray {
                    at: (200.0 + 400.0 * k as f32, 330.0),
                    half: (0.0, 0.0),
                    start: (at - 0.2) as f32,
                    drift: -150.0,
                    size: 20.0,
                    seed: 41 + k,
                    rgb: [1.0, 0.72, 0.2],
                    kind,
                    ..Spray::PLAIN
                });
            }
        }
        // Over a black ground: the frame, and the same without the bubbles'
        // liquid and their bursts.
        let show = |gpu: &mut Offscreen, liquid: bool, sprays: &[Spray]| {
            let mut frame = over.frame.clone();
            frame.instances.retain(|i| liquid || !i.is(Shape::Liquid));
            frame.sprays = sprays.to_vec();
            gpu.set_stage(Some(&frame), w as u32, h as u32);
            gpu.show_frame(w as u32, h as u32).expect("a frame")
        };
        let lit = show(&mut gpu, true, &sprays);
        let plain = show(&mut gpu, false, &[]);
        save_frame(&format!("picture_{name}.png"), &lit, w);
        let mut near = vec![false; w * h];
        let mut mark = |(x, y): (f32, f32), reach: f32| {
            let (x, y, reach) = (x as usize, y as usize, reach as usize);
            for yy in y.saturating_sub(reach)..(y + reach).min(h) {
                for xx in x.saturating_sub(reach)..(x + reach).min(w) {
                    near[yy * w + xx] = true;
                }
            }
        };
        for b in &over.bubbles {
            mark((b.shape[0], b.shape[1]), b.shape[2] * 1.5 + 8.0);
            liquid_drawn(b, &lit, &plain, w, name);
        }
        let (mut sparkles, mut bits, mut drops) = (0, 0, 0);
        for s in &sprays {
            for q in 0..QUADS {
                let Some(sp) = sprite(s, q, at as f32) else {
                    continue;
                };
                mark(sp.at, sp.half.0.max(sp.half.1) * 2.5 + 6.0);
                let (x, y) = (sp.at.0.floor() as usize, sp.at.1.floor() as usize);
                let what = format!("{name}: {:?} {q} at {x},{y}", sp.look);
                let count = match sp.look {
                    Look::Sparkle
                    | Look::Note
                    | Look::Bit
                    | Look::Angel
                    | Look::Coin
                    | Look::Gold
                    | Look::Ghost
                    | Look::DiscoBall
                    | Look::DiscoGlint => &mut sparkles,
                    Look::Shard => &mut bits,
                    Look::Drop => &mut drops,
                    Look::Sheen
                    | Look::Puff
                    | Look::Beam
                    | Look::Wire
                    | Look::Butterfly
                    | Look::Dressed(..)
                    | Look::BeachBall
                    | Look::BeachGlow
                    | Look::Crow
                    | Look::CrowGlow => continue,
                };
                if sp.alpha > 0.3 {
                    *count += 1;
                    let i = y * w + x;
                    assert!(lum(lit[i]) > lum(plain[i]) + 60, "{what}");
                }
            }
        }
        match name {
            "bulge" => {
                // Overfilling: larger than its bar, all of it.
                let b = &over.bubbles[0];
                assert!(b.strained().popping.is_some());
                let x = (b.shape[0] + b.shape[2] * 1.12) as usize;
                let i = b.shape[1] as usize * w + x;
                assert!(lum(lit[i]) > lum(plain[i]) + 60, "bulging");
            }
            "splash" => {
                let found = format!("{sparkles} sparkles, {bits} bits, {drops} drops");
                assert!(sparkles >= 10 && bits >= 4 && drops >= 6, "{found}");
            }
            "after" => assert!(lit == plain, "nothing after"),
            _ => {}
        }
        let stray = (0..w * h)
            .filter(|&i| !near[i] && lum(lit[i]) > lum(plain[i]) + 8)
            .count();
        assert_eq!(stray, 0, "{name}: light only where the bubble is");
    }
}

/// A bubble's liquid `b` as the GPU drew it (`lit`, over `plain`, `w`
/// wide): gold well inside its level; not straining, the bar as painted
/// well past its front; straining, larger than its bar (its start out
/// past the bar's).
fn liquid_drawn(b: &Instance, lit: &[u32], plain: &[u32], w: usize, what: &str) {
    let (c, half, span) = (
        (b.shape[0], b.shape[1]),
        (b.shape[2], b.shape[3]),
        (b.uv[0], b.uv[1]),
    );
    let y = c.1.floor() as usize;
    let px = |x: f32| y * w + x.floor() as usize;
    let inside = px(span.0 + (span.1 - span.0) * 0.4);
    let rgb = |p: u32| ((p >> 16) & 255, (p >> 8) & 255, p & 255);
    let (r, g, bl) = rgb(lit[inside]);
    assert!(
        r > 180 && g > 120 && bl < g,
        "{what}: gold liquid {:?}",
        (r, g, bl)
    );
    let strain = b.strained();
    if strain.pressure > 0.3 || strain.popping.is_some() {
        let past = px(c.0 - half.0 - 1.0);
        assert!(lit[past] != plain[past], "{what}: bulging past its bar");
    } else {
        let amp = (half.1 * 0.35).max(1.0);
        let x = span.1 + amp * 2.2 + 3.0;
        if x < c.0 + half.0 - 1.0 {
            assert_eq!(lit[px(x)], plain[px(x)], "{what}: the bar past it");
        }
    }
}

/// The stage on the GPU, the voice 264 ms late: "la" sung too little to
/// count keeps its dough pushed in as far as sung, its string whole;
/// counted, its string (its word's one) is pushed full, swells as it
/// overfills, then is gone, its clay beads and felt chips flying (one
/// burst); after, only "lo"'s string. Skipped (with a note) without a GPU.
#[test]
fn the_stage_bursts_a_word_counted() {
    use jodeldiplom::gui::present::Offscreen;
    let mut gpu = match Offscreen::new(false) {
        Ok(gpu) => gpu,
        Err(e) => {
            jodel_testkit::needs::no_gpu(e);
            return;
        }
    };
    let (w, h) = (800u32, 450u32);
    let area = (0.0, 0.0, w as f32, h as f32);
    let mut frame_at = |until: f64, now: f64| {
        let (mut singing, lyrics) = common::bubble_song();
        let mut stage = Stage::default();
        let picture = common::bubble_picture(&singing, &lyrics, (now, LATE));
        // Frames at 60 a second up to now, as the window draws them.
        let (mut t, mut next, mut frame) = (0.0, 0.0, None);
        while t <= now + 1e-9 {
            if t - LATE >= next {
                hear_until(&mut singing, (next, t - LATE), until);
                next = ((t - LATE) * 100.0).floor() / 100.0 + 0.01;
            }
            let mut song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
            song.late = LATE;
            frame = Some(stage.frame(&song, &picture, area, t, 1.0 / 60.0));
            t += 1.0 / 60.0;
        }
        let mut frame = frame.expect("a frame");
        gpu.set_stage(Some(&frame), w, h);
        let shown = gpu.show_frame(w, h).expect("a frame");
        // A burst throws its crumbs all along the word, all at once.
        let thrown = crumbs(&frame);
        // The pixels its crumbs light.
        frame.instances.retain(|i| !crumbs::is_crumb(i));
        gpu.set_stage(Some(&frame), w, h);
        let bare = gpu.show_frame(w, h).expect("a frame");
        let lum = |p: u32| ((p >> 16) & 255) + ((p >> 8) & 255) + (p & 255);
        let lit = shown.iter().zip(&bare);
        let lit = lit.filter(|(a, b)| lum(**a) > lum(**b) + 60).count();
        (shown, word_pills(&frame), thrown, lit)
    };
    let popped = LATE + POPPED;
    let (partial, pills, thrown, _) = frame_at(PARTLY, LATE + 0.8);
    assert_eq!((pills.0, pills.1, thrown), (2, 0, 0), "partly");
    assert!(pills.2 > 0.02 && pills.2 < 0.2, "sung partly: {}", pills.2);
    let (strain, pills, thrown, _) = frame_at(0.15, popped - 0.012);
    assert_eq!((pills.0, pills.1, thrown), (2, 0, 0), "full");
    assert!(pills.2 > 0.95, "full: {}", pills.2);
    let (bulge, pills, thrown, _) = frame_at(0.15, popped + SWELL * 0.9);
    assert_eq!(
        (pills.0, pills.1, thrown),
        (2, 1, 0),
        "overfilling, not yet torn"
    );
    let (splash, pills, thrown, lit) = frame_at(0.15, popped + 0.29);
    assert_eq!((pills.0, pills.1), (1, 0), "splashing");
    assert!(thrown > 0, "its crumbs flying");
    assert!(lit > 400, "its beads and chips: {lit}");
    let (after, pills, thrown, _) = frame_at(0.15, popped + BURST + 0.1);
    assert_eq!((pills.0, pills.1, thrown), (1, 0, 0), "gone");
    let (calm, pills, thrown, lit) = frame_at(PARTLY, popped + 0.29);
    assert_eq!((pills.0, pills.1, thrown, lit), (2, 0, 0, 0), "no burst");
    save_frame("stage_partial.png", &partial, w as usize);
    save_frame("stage_pressure.png", &strain, w as usize);
    save_frame("stage_bulge.png", &bulge, w as usize);
    save_frame("stage_splash.png", &splash, w as usize);
    save_frame("stage_after.png", &after, w as usize);
    save_frame("stage_calm.png", &calm, w as usize);
    // Overfilling (before it tears: nothing thrown yet): the word larger
    // than held full, its pale clay covering more.
    let pale = |v: &[u32]| {
        (v.iter())
            .filter(|&&p| (p >> 16) & 255 > 140 && p & 255 > 140)
            .count()
    };
    let (b, s) = (pale(&bulge), pale(&strain));
    assert!(b > s + s / 10, "overfilling: {b} against {s}");
}

/// A bubble filled about 6 % (its note sung for 0.06 s of its second,
/// too little to count) is never full: after its time it is still drawn with its
/// liquid at its level, on every frontend, and nothing strains, overfills
/// or bursts.
#[test]
fn a_bubble_partly_filled_never_pops() {
    use jodeldiplom::core::bubbles;
    let (mut singing, lyrics) = common::bubble_song();
    hear_until(&mut singing, (0.0, 1.6), PARTLY);
    let b = bubbles::line(&singing, 0, f64::INFINITY);
    assert_eq!(b.words[0].full_at, None);
    let filled: f64 = b.words[0].spans.iter().map(|s| s.1 - s.0).sum();
    assert!((0.05..0.07).contains(&filled), "{filled}");
    for heard in [0.8, 1.1, 1.3] {
        // The picture: its bar painted, its liquid at its level for the
        // GPU, unstrained, no burst.
        let picture = common::bubble_picture(&singing, &lyrics, (heard, 0.0));
        let liquid = picture.lines[0].liquid.first().expect("its liquid");
        assert_eq!(
            (liquid.pops_at, liquid.begun(), liquid.pressure()),
            (None, false, 0.0)
        );
        assert!((liquid.level - PARTLY).abs() < 0.01, "{}", liquid.level);
        let over = staged(&picture, (640, 360), heard);
        assert!(over.sprays.is_empty() && over.bubbles.len() == 1);
        let strain = over.bubbles[0].strained();
        assert_eq!((strain.pressure, strain.popping), (0.0, None));
        assert!(la_bar(&picture), "{heard}: its bar painted");
        // The stage: both pills, "la"'s liquid in it, nothing straining or
        // bursting.
        let frame = stage_at(&singing, &lyrics, heard, 0.0);
        let (strings, swelling, sung) = word_pills(&frame);
        assert_eq!((strings, swelling), (2, 0), "{heard}");
        assert!(crumbs(&frame) == 0, "{heard}");
        // (Its pill ends a little before "lo" starts, so a little under
        // its fill's share once its round end is counted.)
        assert!(
            sung > 0.025 && sung < 0.2,
            "{heard}: its dough pushed in: {sung}"
        );
    }
}

/// A bubble burst, then sought back before what filled it and not sung
/// again: no longer full, it shows again as it is on every frontend (its
/// bar, its pill) and does not burst; sung again, it bursts again, as it
/// did.
#[test]
fn a_bubble_unpopped_by_a_seek_back_shows_again() {
    let (mut singing, lyrics) = common::bubble_song();
    // Just torn (it bursts as it ends), its last frame heard under a
    // second after its 10th (a seek back from there to then is taken back,
    // not started over).
    let now = POPPED + SWELL + 0.005;
    // How "la" shows at `now`: its liquid's level, whether the picture
    // paints its bar (and its bursts for the GPU), the stage's word pills
    // and bursts of bubbles, and when its burst started.
    let shows = |singing: &Singing| {
        let picture = common::bubble_picture(singing, &lyrics, (now, 0.0));
        let over = staged(&picture, (640, 360), now);
        let frame = stage_at(singing, &lyrics, now, 0.0);
        let thrown = crumbs(&frame);
        let liquid = picture.lines[0].liquid.first();
        (
            liquid.map(|b| (b.level * 100.0).round() as u32),
            la_bar(&picture),
            over.sprays.len(),
            word_pills(&frame).0,
            thrown,
            liquid.filter(|b| b.begun()).and_then(|b| b.pops_at),
        )
    };
    hear_until(&mut singing, (0.0, now), 0.15);
    let popped = shows(&singing);
    assert_eq!(popped.0, Some(100), "full");
    assert!(!popped.1, "its bar gone");
    assert_eq!(popped.3, 1, "its pill gone");
    // Back to 0.09 s, before it counted (9 frames hit, under the tenth
    // it asks), and silent on.
    hear_until(&mut singing, (0.09, now), 0.0);
    let back = shows(&singing);
    assert_eq!(back.0, Some(9), "its liquid as sung, 9 % of it");
    assert!(back.1, "its bar again");
    assert_eq!((back.2, back.3, back.4, back.5), (0, 2, 0, None));
    // Back again and sung as before: it bursts again, as it did.
    hear_until(&mut singing, (0.09, now), 0.15);
    assert_eq!(shows(&singing), popped);
}

/// The stage, the voice 264 ms late: the singer's arrow shows at the
/// playhead while they sing (by the singing's time, as the picture's dot),
/// its comet's tail of crumbs behind it, the bead keeping its size.
#[test]
fn the_arrow_shows_while_singing_however_late_the_voice() {
    let (mut singing, lyrics) = common::bubble_song();
    let mut stage = Stage::default();
    let area = (0.0, 0.0, 800.0, 450.0);
    let picture = common::bubble_picture(&singing, &lyrics, (0.0, LATE));
    let (mut t, mut next, mut shown) = (0.0, 0.0, Vec::new());
    let (mut head, mut most) = (None, 0);
    while t <= LATE + 0.4 {
        next = hear_to(&mut singing, next, t, LATE);
        let mut song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
        song.late = LATE;
        let frame = stage.frame(&song, &picture, area, t, 1.0 / 60.0);
        let arrow = frame.instances.iter().find(|i| singer(i));
        shown.push((t, arrow.is_some()));
        // Its tail's crumbs break off it without taking from it: each
        // smaller than the bead, the bead its full size however many
        // there are, as far as its beat on the note takes it (BEAT either
        // way: at most (1 + BEAT) / (1 - BEAT) of the size it first showed
        // at).
        let tail: Vec<&Instance> = (frame.instances.iter())
            .filter(|i| comet::is_crumb(i))
            .collect();
        if let Some(bead) = arrow {
            let full = bead.shape[2].max(bead.shape[3]);
            head = head.or(Some(full));
            let first = head.unwrap();
            let swing = (1.0 + BEAT) / (1.0 - BEAT) - 1.0;
            assert!(
                (full - first).abs() <= swing * first + 1e-3,
                "{full} {first}"
            );
            assert!(tail.iter().all(|c| c.shape[2].max(c.shape[3]) < full));
            most = most.max(tail.len());
        }
        t += 1.0 / 60.0;
    }
    assert!(most >= 6, "a tail of crumbs behind the singer: {most}");
    // "la" sung from the start for 0.15 s: the arrow from a frame or two
    // after that is heard, for as long as it is sung.
    let at = |from: f64, to: f64| shown.iter().filter(move |s| s.0 >= from && s.0 <= to);
    assert!(at(LATE + 0.04, LATE + 0.14).all(|s| s.1), "{shown:?}");
    assert!(at(LATE + 0.45, LATE + 0.5).all(|s| !s.1));
}

/// The least median contrast (OKLab distance) the tail's front keeps
/// with a word under it of the colour the tail used to be: its glow and
/// the pieces in it (no solid body), whatever the word's colour (measured 0.127 at 800 x 450;
/// 0.02 is about the least the eye tells).
const TAIL_CONTRAST: f32 = 0.08;

/// How far back of the bead the tail's front is measured (seconds of the
/// lane), how far either side of the path (a share of a pill), and how
/// far round the bead its own light is left out (a share of its radius).
const FRONT: f32 = 0.15;
const FRONT_ACROSS: f32 = 0.35;
const BEAD_LIGHT: f32 = 1.4;
/// sRGB (0 to 255 each) in OKLab.
fn oklab(p: u32) -> [f32; 3] {
    let lin = |c: u32| {
        let v = c as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let (r, g, b) = (lin((p >> 16) & 255), lin((p >> 8) & 255), lin(p & 255));
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// The singer on "la"'s note half a second, the GPU drawing the stage:
/// over a word of the colour the tail used to be (the bead's clay
/// lightened a fifth of the way to white) laid under it, the tail's front
/// (its glow and pieces, behind the bead's own light) stands out from the
/// word by [`TAIL_CONTRAST`] in OKLab (the median over its pixels).
/// Skipped (with a note) without a GPU.
#[test]
fn the_tail_stands_out_over_a_word_of_its_old_colour() {
    use jodeldiplom::gui::present::Offscreen;
    use jodeldiplom::gui::stage::shapes::made;
    use jodeldiplom::gui::stage::Lane;
    let mut gpu = match Offscreen::new(false) {
        Ok(gpu) => gpu,
        Err(e) => {
            jodel_testkit::needs::no_gpu(e);
            return;
        }
    };
    let (w, h) = (800usize, 450usize);
    let area = (0.0, 0.0, w as f32, h as f32);
    let (mut singing, lyrics) = common::bubble_song();
    let at = 0.5;
    hear_until(&mut singing, (0.0, at), 0.6);
    let mut stage = Stage::default();
    let mut frame = StageFrame::default();
    let picture = common::bubble_picture(&singing, &lyrics, (at, 0.0));
    let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
    for k in 0..=30 {
        frame = stage.frame(&song, &picture, area, at * f64::from(k) / 30.0, 1.0 / 60.0);
    }
    let lane = Lane::new(area, at);
    let bead = *frame
        .instances
        .iter()
        .find(|i| singer(i))
        .expect("the bead");
    let tail = |i: &Instance| comet::is_glow(i) || comet::is_crumb(i);
    let k = frame.instances.iter().position(tail).expect("a tail");
    // The word under it: clay of the old tail's colour over the front.
    let srgb = |c: f32| {
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };
    let lighter = |c: f32| srgb(c) + (1.0 - srgb(c)) * 0.2;
    let [r, g, b, _] = bead.color;
    let old = iced::Color::from_rgb(lighter(r), lighter(g), lighter(b));
    let (bx, by, br) = (bead.shape[0], bead.shape[1], bead.shape[2]);
    let (from, to) = (
        bx - br * BEAD_LIGHT - lane.moved(f64::from(FRONT)),
        bx - br * BEAD_LIGHT,
    );
    let across = FRONT_ACROSS * lane.pill;
    let unit = bead.strain[0];
    let half = ((to - from) / 2.0 + across, across * 1.5);
    let word = made::clay_at(((from + to) / 2.0, by), half, old, unit).piece();
    frame.instances.insert(k, made::instance(&word, unit));
    let mut bare = frame.clone();
    bare.instances.retain(|i| !tail(i));
    let mut show = |f: &StageFrame| {
        gpu.set_stage(Some(f), w as u32, h as u32);
        gpu.show_frame(w as u32, h as u32).expect("a frame")
    };
    let (with, without) = (show(&frame), show(&bare));
    save_frame("tail_over_word.png", &with, w);
    let mut contrast = Vec::new();
    for y in (by - across).max(0.0) as usize..((by + across) as usize).min(h) {
        for x in from.max(0.0) as usize..(to.max(0.0) as usize).min(w) {
            let (a, b) = (oklab(with[y * w + x]), oklab(without[y * w + x]));
            let d = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
            contrast.push(d.sqrt());
        }
    }
    assert!(contrast.len() > 50, "{}", contrast.len());
    contrast.sort_by(f32::total_cmp);
    let median = contrast[contrast.len() / 2];
    eprintln!(
        "tail contrast: median {median:.3} over {} pixels",
        contrast.len()
    );
    assert!(median >= TAIL_CONTRAST, "{median}");
}

/// A tail just begun (the singer a fifth of a second in) fades out at its
/// own oldest point: the GPU drawing its light alone, the column at its
/// box's back edge is dark, where a grown tail's fade would have left it
/// bright and cut off straight down the edge. Skipped (with a note)
/// without a GPU.
#[test]
fn a_young_tail_fades_out_at_its_start() {
    use jodeldiplom::gui::present::Offscreen;
    let mut gpu = match Offscreen::new(false) {
        Ok(gpu) => gpu,
        Err(e) => {
            jodel_testkit::needs::no_gpu(e);
            return;
        }
    };
    let (w, h) = (800usize, 450usize);
    let area = (0.0, 0.0, w as f32, h as f32);
    let (mut singing, lyrics) = common::bubble_song();
    let at = 0.2;
    hear_until(&mut singing, (0.0, at), 1.0);
    let mut stage = Stage::default();
    let mut frame = StageFrame::default();
    let picture = common::bubble_picture(&singing, &lyrics, (at, 0.0));
    let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
    for k in 0..=12 {
        frame = stage.frame(&song, &picture, area, at * f64::from(k) / 12.0, 1.0 / 60.0);
    }
    let fan = *frame
        .instances
        .iter()
        .find(|i| comet::is_glow(i))
        .expect("a tail");
    let mut lit = frame.clone();
    lit.instances = vec![fan];
    let mut bare = frame;
    bare.instances.clear();
    let mut show = |f: &StageFrame| {
        gpu.set_stage(Some(f), w as u32, h as u32);
        gpu.show_frame(w as u32, h as u32).expect("a frame")
    };
    let (with, without) = (show(&lit), show(&bare));
    save_frame("young_tail.png", &with, w);
    let sum = |p: u32| ((p >> 16) & 255) + ((p >> 8) & 255) + (p & 255);
    let light = |x: usize, y: usize| sum(with[y * w + x]) as f32 - sum(without[y * w + x]) as f32;
    let q = fan.quad;
    let rows = (q[1].max(0.0) as usize)..(q[3].min(h as f32) as usize);
    let column = |x: f32| -> f32 {
        let x = (x.round() as usize).min(w - 1);
        rows.clone().map(|y| light(x, y)).fold(0.0, f32::max)
    };
    // The lane runs left to right: the tail's oldest point is the box's left.
    let back = column(q[0] + 1.0);
    let inside = (q[0] as usize..q[2] as usize)
        .map(|x| column(x as f32))
        .fold(0.0, f32::max);
    assert!(inside > 30.0, "no tail drawn: {inside}");
    assert!(
        back <= 0.02 * inside,
        "the tail's start is cut off: {back} at its edge, {inside} inside"
    );
}

/// The singer on "la"'s note most of a second, the GPU drawing the tail's
/// light alone (its one quad) over the stage without it: light added
/// (nothing darker anywhere), brightest by the head and fading back, the
/// fan widening as it goes, and across it, half way back, streaks with
/// gaps between them. Skipped (with a note) without a GPU.
#[test]
fn the_tail_s_light_widens_fades_and_is_streaked() {
    use jodeldiplom::gui::present::Offscreen;
    use jodeldiplom::gui::stage::Lane;
    let mut gpu = match Offscreen::new(false) {
        Ok(gpu) => gpu,
        Err(e) => {
            jodel_testkit::needs::no_gpu(e);
            return;
        }
    };
    let (w, h) = (800usize, 450usize);
    let area = (0.0, 0.0, w as f32, h as f32);
    let (mut singing, lyrics) = common::bubble_song();
    let at = 0.95;
    hear_until(&mut singing, (0.0, at), 1.0);
    let mut stage = Stage::default();
    let mut frame = StageFrame::default();
    let picture = common::bubble_picture(&singing, &lyrics, (at, 0.0));
    let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
    for k in 0..=57 {
        frame = stage.frame(&song, &picture, area, at * f64::from(k) / 57.0, 1.0 / 60.0);
    }
    let lane = Lane::new(area, at);
    let by = arrow_y(&frame).expect("the bead");
    let fans: Vec<Instance> = (frame.instances.iter())
        .filter(|i| comet::is_glow(i))
        .copied()
        .collect();
    assert_eq!(fans.len(), 1, "one draw");
    let mut lit = frame.clone();
    lit.instances = fans;
    let mut bare = frame;
    bare.instances.clear();
    let mut show = |f: &StageFrame| {
        gpu.set_stage(Some(f), w as u32, h as u32);
        gpu.show_frame(w as u32, h as u32).expect("a frame")
    };
    let (with, without) = (show(&lit), show(&bare));
    let sum = |p: u32| ((p >> 16) & 255) + ((p >> 8) & 255) + (p & 255);
    let light = |x: usize, y: usize| sum(with[y * w + x]) as f32 - sum(without[y * w + x]) as f32;
    assert!(
        (0..w * h).all(|i| sum(with[i]) >= sum(without[i])),
        "added only"
    );
    // Down a column `s` of the way back: its brightest and how wide the
    // light is (rows above a fifth of that).
    let length = lane.moved(0.8);
    let column = |s: f32| -> Vec<f32> {
        let x = (lane.head - s * length).round() as usize;
        (0..h).map(|y| light(x, y)).collect()
    };
    let top = column(0.1).into_iter().fold(0.0, f32::max);
    assert!(top > 30.0, "{top}");
    let mut last = (f32::MAX, 0usize);
    for s in [0.1, 0.25, 0.4, 0.55, 0.7] {
        let c = column(s);
        let most = c.iter().copied().fold(0.0, f32::max);
        let wide = c.iter().filter(|&&v| v > 0.2 * most).count();
        assert!(
            most < last.0 && wide > last.1,
            "{s}: {most} {wide} {last:?}"
        );
        last = (most, wide);
    }
    // Half way back: across the warm fan, bright streaks with dimmer gaps
    // between (each gap below four fifths of the streaks either side).
    let c = column(0.45);
    let fan = lane.pill * (0.18 + 1.42 * 0.45);
    let rows = (by - fan) as usize..(by + fan) as usize;
    let profile: Vec<f32> = rows.map(|y| c[y]).collect();
    let peaks: Vec<usize> = (1..profile.len() - 1)
        .filter(|&i| profile[i] > profile[i - 1] && profile[i] >= profile[i + 1])
        .collect();
    let gaps = peaks
        .windows(2)
        .filter(|p| {
            let dip = profile[p[0]..p[1]].iter().copied().fold(f32::MAX, f32::min);
            dip < 0.8 * profile[p[0]].min(profile[p[1]])
        })
        .count();
    assert!(gaps >= 3, "{peaks:?} {profile:?}");
}

/// Whether `i` is the singer's bead of clay.
fn singer(i: &Instance) -> bool {
    i.is(Shape::Clay) && i.params[3] == role::SINGER as f32
}

/// Where the singer's bead is down the stage in `frame`, if it shows.
fn arrow_y(frame: &StageFrame) -> Option<f32> {
    let bead = frame.instances.iter().find(|i| singer(i))?;
    Some(bead.shape[1])
}

/// The demo key held, the voice's delay at its default (150 ms) for a
/// singer: the demo sings on the song's own time, so its arrow shows from
/// the first note's start and takes up the next note ("la" on C4, "lo" on
/// G4 from 1 s) as it reaches the playhead: most of the way there within
/// the arrow's glide (a tenth of a second and a little), never before it,
/// at 60 and 120 frames a second alike.
#[test]
fn the_demo_s_arrow_takes_up_each_note_as_it_reaches_the_playhead() {
    for fps in [60.0, 120.0] {
        let (singing, lyrics) = common::bubble_song();
        let mut karaoke = jodeldiplom::core::karaoke::KaraokeState {
            singing,
            ..Default::default()
        };
        assert_eq!(karaoke.lag.late, 0.15, "a singer's delay in force");
        karaoke.demo.hold();
        let mut stage = Stage::default();
        let area = (0.0, 0.0, 800.0, 450.0);
        let mut ys = Vec::new();
        let mut f = 0;
        loop {
            let t = f64::from(f) / fps;
            if t > 1.9 {
                break;
            }
            // As a frame does: the demo sung up to the singing's time now,
            // the stage drawn at the song's time with the delay in force.
            let to = karaoke.sung_clock(t);
            karaoke.demo.sing(&mut karaoke.singing, to);
            let late = karaoke.sung_late();
            let picture = common::bubble_picture(&karaoke.singing, &lyrics, (t, late));
            let mut song = Song::new(&karaoke.singing, lyrics.lines.iter().collect(), Some(3.0));
            (song.late, song.demo) = (late, true);
            let frame = stage.frame(&song, &picture, area, t, (1.0 / fps) as f32);
            ys.push((t, arrow_y(&frame)));
            f += 1;
        }
        let at = |s: f64| {
            let k = ys.iter().position(|&(t, _)| t >= s - 1e-9).unwrap();
            ys[k].1
        };
        assert!(at(2.0 / fps).is_some(), "{fps}: shown from the start");
        let (c4, g4) = (at(0.95).unwrap(), at(1.9).unwrap());
        assert!(c4 - g4 > 20.0, "{fps}: G4 above C4 ({c4} {g4})");
        let share = |s: f64| (c4 - at(s).unwrap()) / (c4 - g4);
        assert!(
            share(1.0) < 0.1,
            "{fps}: not before its note: {}",
            share(1.0)
        );
        assert!(share(1.12) > 0.9, "{fps}: on its note: {}", share(1.12));
    }
}

/// The stage sought back a little (under a second) past a word scored and
/// its bubble's burst, and on again: no burst shows twice in a frame, and
/// none comes again (no ghost of the word scored, its bubble bursting
/// once).
#[test]
fn a_seek_back_brings_no_ghost_bursts_on_the_stage() {
    let (mut singing, lyrics) = common::bubble_song();
    let mut stage = Stage::default();
    let area = (0.0, 0.0, 800.0, 450.0);
    let picture = common::bubble_picture(&singing, &lyrics, (0.0, 0.0));
    // On to 1.6 s ("la" scored at 1.3 s), back to 1.0 s, on to 2.2 s.
    let times = (0..=96).chain(60..=132).map(|f| f as f64 / 60.0);
    let (mut next, mut scored) = (0.0, Vec::new());
    let mut shown: Vec<(f64, bool)> = Vec::new();
    for t in times {
        if next > t + 0.02 {
            next = (t * 100.0).floor() / 100.0;
        }
        next = hear_to(&mut singing, next, t, 0.0);
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
        let frame = stage.frame(&song, &picture, area, t, 1.0 / 60.0);
        let keys: Vec<(u32, u32)> = frame
            .sprays
            .iter()
            .map(|s| (s.start.to_bits(), s.seed))
            .collect();
        let mut unique = keys.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), keys.len(), "twice in a frame at {t}");
        for s in &frame.sprays {
            if matches!(s.kind, Kind::Scored | Kind::StepUp) {
                let key = (s.start.to_bits(), s.seed);
                if !scored.contains(&key) {
                    scored.push(key);
                }
            }
        }
        shown.push((t, crumbs(&frame) > 0));
    }
    // The word's crumbs show at the same moments of the song each time it
    // is gone through, over one stretch of it: its bubble bursts once.
    for &(t, c) in &shown {
        for &(u, d) in &shown {
            if (t - u).abs() < 1e-9 {
                assert_eq!(c, d, "the same at {t}");
            }
        }
    }
    let mut by_time = shown.clone();
    by_time.sort_by(|a, b| a.0.total_cmp(&b.0));
    by_time.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9);
    let bursts = by_time.windows(2).filter(|w| !w[0].1 && w[1].1).count();
    assert_eq!(bursts, 1, "its bubble bursts once: {by_time:?}");
    assert_eq!(scored.len(), 1, "the word scored once: {scored:?}");
}
