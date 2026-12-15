//! The words' dough on the GPU (`docs/felt-plan.md`, stage 1): the rules
//! the kneading keeps (it mixes only at the front, a finished word has no
//! gradient along it, the leftovers follow the singing, every cell is
//! pushed and frozen, the push's front is where it is put), and the
//! strings as the stage draws them (nothing of the push ahead of its
//! front, the press leaning to the side the voice is off, a word mid-push
//! and sung through against their goldens, no seam across a bent string,
//! the clay's prints riding with the word as it moves, the label readable
//! at every step of the push), and what the dough
//! costs the GPU. Skipped without a GPU, but where `JODEL_REQUIRE_GPU=1`
//! asks for one.

use std::path::PathBuf;

use crate::offscreen;
use iced::Color;
use jodeldiplom::dough::colour::{self, Srgb};
use jodeldiplom::dough::push::{Stir, BAND, CAP, ZONE};
use jodeldiplom::dough::Pair;
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::gpu::knead::{Kneader, Worked, DYE_S, DYE_T};
use jodeldiplom::gui::stage::gpu::{Instance, Shape, StageFrame};
use jodeldiplom::gui::stage::shapes::dough::{Make, HALO_GROW};
use jodeldiplom::gui::stage::shapes::snake::Snake;
use jodeldiplom::gui::stage::Stage;
use jodeldiplom::theme::CLASSIC;

/// A device on the player's GPU holding this process's [`jodel_testkit::GpuTurn`]
/// (dropped after the device/queue), with `features` where it has them.
struct HeldDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    features: wgpu::Features,
    _turn: jodel_testkit::GpuTurn,
}

/// A device on the player's GPU (none: skipped, or failed where one is
/// required), with `features` where it has them.
fn device(features: wgpu::Features) -> Option<HeldDevice> {
    let turn = jodel_testkit::gpu_turn();
    let _setup = jodel_gpu::setting_up();
    let adapter = match jodel_gpu::chosen().adapter.clone() {
        Ok(adapter) => adapter,
        Err(e) => {
            drop(_setup);
            drop(turn);
            jodel_testkit::needs::no_gpu(e);
            return None;
        }
    };
    let features = adapter.features() & features;
    let limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("jodeldiplom dough test"),
        required_features: features,
        required_limits: limits,
        ..Default::default()
    }))
    .expect("a device");
    Some(HeldDevice {
        device,
        queue,
        features,
        _turn: turn,
    })
}

/// A word's strip stirred as `stir` (its key `key`) up to its progress,
/// read back.
fn stirred(
    gpu: (&wgpu::Device, &wgpu::Queue),
    kneader: &mut Kneader,
    (key, stir): (u64, Stir),
) -> (Worked, Vec<f32>) {
    let (worked, _) = kneader.work(gpu, &[(key, stir)]);
    let worked = worked[0].expect("a slot");
    let cells = kneader.read(gpu, &worked);
    assert_eq!(cells.len(), (DYE_S * DYE_T) as usize);
    (worked, cells)
}

/// The mean share of the pushed dough over the columns `from..to`.
fn mean(cells: &[f32], (from, to): (usize, usize)) -> f32 {
    let mut sum = 0.0;
    for j in 0..DYE_T as usize {
        for i in from..to {
            sum += cells[j * DYE_S as usize + i];
        }
    }
    sum / ((to - from) * DYE_T as usize) as f32
}

/// The column at `s` half widths along a strip `long` long.
fn column(s: f32, long: f32) -> usize {
    ((s / long * DYE_S as f32).floor().max(0.0) as usize).min(DYE_S as usize)
}

/// The dough mixes only at the front: ahead of the push's reach it is all
/// the old dough, never touched; behind the zone (the folds done) nothing
/// changes any more as the singing goes on; by the word's end the push has
/// been all along it, its last stretch as much as its first.
#[test]
fn the_dough_mixes_only_at_the_front() {
    let Some(held) = device(wgpu::Features::empty()) else {
        return;
    };
    let (device, queue) = (&held.device, &held.queue);
    let gpu = (device, queue);
    let mut kneader = Kneader::new(device);
    let stir = Stir {
        seed: 11,
        length: 24.0,
        quality: 0.5,
        progress: 0.5,
        seek: 0,
    };
    let (_, half) = stirred(gpu, &mut kneader, (1, stir));
    let sx = stir.source(stir.step() as f32 / stir.steps() as f32)[0];
    // Ahead of the push's reach (its kneading's edge, the yield's lobe
    // wavering): the old dough, never worked.
    let ahead = column(sx + 2.0 * 0.6 * ZONE, stir.strip());
    for j in 0..DYE_T as usize {
        for i in ahead..DYE_S as usize {
            assert_eq!(half[j * DYE_S as usize + i], 0.0, "cell {i}, {j}");
        }
    }
    // Behind the folds' reach: as it was, whatever is sung after.
    let behind = column(sx - 1.05 * ZONE - 0.2, stir.strip());
    assert!(behind > 100, "{behind}");
    let later = Stir {
        progress: 0.75,
        quality: 0.1,
        ..stir
    };
    let (_, on) = stirred(gpu, &mut kneader, (1, later));
    for j in 0..DYE_T as usize {
        for i in 0..behind {
            let k = j * DYE_S as usize + i;
            assert_eq!(on[k], half[k], "cell {i}, {j} changed behind the front");
        }
    }
    // Worked between: the pushed dough came in there.
    assert!(mean(&on, (behind, column(sx, stir.strip()))) > 0.5);
    // Sung through: the push all along it, to its end.
    let done = Stir {
        progress: 1.0,
        ..later
    };
    let (_, end) = stirred(gpu, &mut kneader, (1, done));
    let tenth = DYE_S as usize / 10;
    assert!(mean(&end, (DYE_S as usize - tenth, DYE_S as usize)) > 0.4);
    assert!(mean(&end, (0, tenth)) > 0.4);
}

/// A finished word has no gradient along it: its first third and its last
/// third hold as much of the pushed dough, as near as the eye can tell
/// (their mean colours a few hundredths apart in OKLab); and the singing
/// played frame by frame ends where the whole push run at once does.
#[test]
fn a_finished_word_has_no_gradient_along_it() {
    let Some(held) = device(wgpu::Features::empty()) else {
        return;
    };
    let (device, queue) = (&held.device, &held.queue);
    let gpu = (device, queue);
    let mut kneader = Kneader::new(device);
    let pair = (colour::hex(0xFFE805), colour::hex(0x039AC7));
    for (key, quality) in [(1, 1.0), (2, 0.0), (3, 0.5)] {
        let stir = Stir {
            seed: 5 + key as u32,
            length: 30.0,
            quality,
            progress: 1.0,
            seek: 0,
        };
        let (_, cells) = stirred(gpu, &mut kneader, (key, stir));
        let third = DYE_S as usize / 3;
        let (a, b) = (
            mean(&cells, (0, third)),
            mean(&cells, (2 * third, DYE_S as usize)),
        );
        let (ca, cb) = (
            colour::mix(pair.0, pair.1, a),
            colour::mix(pair.0, pair.1, b),
        );
        let apart = colour::delta_e(ca, cb);
        assert!(
            apart < 5.0,
            "quality {quality}: {a:.3} against {b:.3} ({apart:.1} apart)"
        );
        // Frame by frame, as the singing goes: the same strip.
        let mut live = Vec::new();
        for f in 1..=40 {
            let at = Stir {
                progress: f as f32 / 40.0,
                ..stir
            };
            live = stirred(gpu, &mut kneader, (100 + key, at)).1;
        }
        assert_eq!(live, cells, "quality {quality}: played otherwise than run");
    }
}

/// The leftovers follow the singing: a word sung well ends close to the
/// pushed dough, a shaky one keeps more of the old; both keep some (the
/// folds' streaks).
#[test]
fn the_leftovers_follow_the_singing() {
    let Some(held) = device(wgpu::Features::empty()) else {
        return;
    };
    let (device, queue) = (&held.device, &held.queue);
    let gpu = (device, queue);
    let mut kneader = Kneader::new(device);
    let mut shares = Vec::new();
    for (key, quality) in [(1, 1.0), (2, 0.0)] {
        let mut all = 0.0;
        for seed in 0..4 {
            let stir = Stir {
                seed: 40 + seed,
                length: 26.0,
                quality,
                progress: 1.0,
                seek: 0,
            };
            let (_, cells) = stirred(gpu, &mut kneader, (key * 10 + u64::from(seed), stir));
            all += mean(&cells, (0, DYE_S as usize)) / 4.0;
        }
        shares.push(all);
    }
    let (well, shaky) = (shares[0], shares[1]);
    assert!(well > 0.8 && well < 0.995, "sung well: {well}");
    assert!(shaky < well - 0.05, "shakily {shaky} against well {well}");
    assert!(shaky > 0.4, "shakily: {shaky}");
}

/// The push's front is where it is put ([`Stir::progress_at`]): pushed
/// frame by frame from before its strip's round start to past its round
/// end, sung well or shakily, none of the pushed dough lies more than
/// [`BAND`] past the front, and about half of it lies at the front itself
/// (its mix with the old).
#[test]
fn the_push_s_front_is_where_it_is_put() {
    let Some(held) = device(wgpu::Features::empty()) else {
        return;
    };
    let (device, queue) = (&held.device, &held.queue);
    let gpu = (device, queue);
    let mut kneader = Kneader::new(device);
    for (key, (seed, quality, length)) in [(3, 0.9, 40.0), (8, 0.2, 40.0), (12, 0.6, 20.0)]
        .into_iter()
        .enumerate()
    {
        let mut pushed_at = 0;
        let long = length + 2.0 * CAP;
        for f in 0..=90 {
            // From before the strip's round start to past its round end.
            let front = -CAP - 1.0 + (long + 2.0) * f as f32 / 90.0;
            let stir = Stir {
                seed,
                length,
                quality,
                progress: Stir::progress_at(length, front),
                seek: 0,
            };
            if stir.step() == 0 {
                // Not pushed yet: no strip.
                continue;
            }
            let (_, cells) = stirred(gpu, &mut kneader, (key as u64, stir));
            // The farthest pushed cell, along the word.
            let mut edge = f32::NEG_INFINITY;
            for i in 0..DYE_S as usize {
                let most = (0..DYE_T as usize)
                    .map(|j| cells[j * DYE_S as usize + i])
                    .fold(0.0f32, f32::max);
                if most > 0.0 {
                    edge = i as f32 / DYE_S as f32 * long - CAP;
                }
            }
            assert!(
                edge <= front + BAND,
                "seed {seed}: pushed at {edge:.2}, its front at {front:.2}"
            );
            let (a, b) = (
                column(front + CAP - 1.5, long),
                column(front + CAP - 0.5, long),
            );
            if front > 3.0 && front < length - 1.0 && mean(&cells, (a, b.max(a + 1))) > 0.3 {
                pushed_at += 1;
            }
        }
        assert!(pushed_at > 40, "seed {seed}: pushed short of the front");
    }
}

/// A word of the push tests: `snake` in `pair`, its front at `front` (half
/// widths along; none: not pushed), with sparkles and confetti as thick as
/// `mix_ins` says, pressed `thumb` hard leaning `lean`; drawn and read back.
fn pushed_word(
    gpu: &mut Offscreen,
    (snake, pair, key): (&Snake, &Pair, u64),
    front: Option<f32>,
    (mix_ins, thumb, lean): (f32, f32, f32),
) -> Vec<[u8; 3]> {
    let r = snake.radius;
    let length = snake.along(snake.points[snake.points.len() - 1].0) / r;
    let make = Make {
        key,
        snake,
        radius: r,
        pair,
        progress: front.map_or(0.0, |f| Stir::progress_at(length, f)),
        quality: 0.6,
        seek: 0,
        seed: 23,
        look: jodeldiplom::themes::dough::built_in("classic"),
        sparkle: mix_ins,
        confetti: mix_ins,
        glow: Color::TRANSPARENT,
        emit: 0.0,
        unit: 1.0,
        press: 0.0,
        thumb,
        lean,
        label: None,
    };
    let mut frame = StageFrame::bare(0.0, &CLASSIC);
    Stage::default().dough_words(&mut frame, &[(make, "", 22.0)]);
    shown(gpu, &frame)
}

/// Nothing of the push lies ahead of its front, as the stage draws it: a
/// word bent over three notes, pushed frame by frame to fronts from before
/// its round start to past its round end, with its sparkles and confetti
/// at their thickest and the voice pressing its hardest, leaning up, is
/// past [`BAND`] beyond its front (each pixel's place along it measured
/// from its start, its round ends' too) the same, pixel for pixel, as its
/// twin pushed alike in a pair whose
/// two doughs are one and with no bits. The two share their clay's shape
/// (the same swell, press and lean), so all that can differ is the pushed
/// dough's colour, a sparkle or a chip: past the band nothing may differ
/// but by a step of rounding. Behind the front they differ plainly (the
/// test sees the push at all).
#[test]
fn nothing_of_the_push_lies_ahead_of_its_front() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let pair = jodeldiplom::themes::dough::built_in("classic").pairs[6].clone();
    let plain = Pair {
        unsung: pair.unsung,
        pushed: pair.unsung,
        chips: Vec::new(),
    };
    let notes = [
        (60.0, 200.0, 70.0),
        (200.0, 330.0, 40.0),
        (330.0, 500.0, 72.0),
    ];
    let snake = Snake::through(&notes, (60.0, 500.0), 19.0);
    let r = snake.radius;
    let length = snake.along(snake.points[snake.points.len() - 1].0) / r;
    let mut paths = Vec::new();
    snake.put(&mut paths);
    // Where along the string each pixel near it lies (half widths).
    let along: Vec<Option<f32>> = (0..SIZE.0 * SIZE.1)
        .map(|k| {
            let p = ((k % SIZE.0) as f32 + 0.5, (k / SIZE.0) as f32 + 0.5);
            let n = jodeldiplom::gui::stage::shapes::snake::nearest(&paths, p, 2.0 * r);
            (n[0] < 1.6 * r).then_some(n[3] / r)
        })
        .collect();
    let (mut looked, mut seen, mut ends) = (0, 0, 0);
    for f in 0..=90 {
        // From before its round start to past its round end.
        let front = -CAP - 1.0 + (length + 2.0 * CAP + BAND + 2.0) * f as f32 / 90.0;
        let press = (1.0, 1.0, 1.0);
        let pixels = pushed_word(&mut gpu, (&snake, &pair, 1), Some(front), press);
        let twin = pushed_word(&mut gpu, (&snake, &plain, 2), Some(front), (0.0, 1.0, 1.0));
        if f % 30 == 15 {
            dump(&format!("front-{f}"), &pixels, SIZE);
        }
        for (k, a) in along.iter().enumerate() {
            let Some(a) = *a else { continue };
            let off = (0..3).map(|c| pixels[k][c].abs_diff(twin[k][c])).max();
            let off = off.unwrap_or(0);
            // Its place along the word as measured from its start, on its
            // round ends too (before 0, past its length).
            if a > front + BAND {
                assert!(
                    off <= 2,
                    "front {front:.2}: pixel {k} ({a:.2} along) {:?} against {:?}",
                    pixels[k],
                    twin[k]
                );
                looked += 1;
                ends += usize::from(a < 0.0 || a > length);
            } else if a < front - 2.0 && off > 60 {
                seen += 1;
            }
        }
    }
    assert!(looked > 100_000, "{looked}");
    assert!(ends > 10_000, "the round ends looked at: {ends}");
    assert!(seen > 50_000, "the push not seen behind its front: {seen}");
}

/// The press leans to the side the voice is off its note: on a straight
/// word pushed half way, pressed its hardest, the string's top edge over
/// the source stands higher leaning up (the voice above its note) than
/// not leaning, and lower leaning down; its bottom edge the other way.
/// Well behind the front, where the dough is finished, the lean changes
/// nothing.
#[test]
fn the_press_leans_to_the_side_the_voice_is_off() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let pair = jodeldiplom::themes::dough::built_in("classic").pairs[6].clone();
    let snake = Snake::through(&[(60.0, 500.0, 70.0)], (60.0, 500.0), 19.0);
    let r = snake.radius;
    let front = 12.0;
    // Over the source, where the press swells the string most.
    let x = (snake.points[0].0 + (front - jodeldiplom::dough::push::EDGE) * r) as u32;
    let mut edges = Vec::new();
    let mut shots = Vec::new();
    for (key, lean) in [(1, 1.0), (2, 0.0), (3, -1.0)] {
        let pixels = pushed_word(
            &mut gpu,
            (&snake, &pair, key),
            Some(front),
            (0.0, 1.0, lean),
        );
        dump(&format!("lean-{lean}"), &pixels, SIZE);
        // The string's top and bottom rows in column `x` (lit clay over
        // the dark ground, the shade under it left out).
        let lit = |y: u32| {
            let p = pixels[(y * SIZE.0 + x) as usize];
            u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) > 240
        };
        let top = (0..SIZE.1).find(|&y| lit(y)).expect("the string");
        let bottom = (0..SIZE.1).rev().find(|&y| lit(y)).expect("the string");
        edges.push((top, bottom));
        shots.push(pixels);
    }
    let [(up_top, up_bottom), (top, bottom), (down_top, down_bottom)] = edges[..] else {
        unreachable!()
    };
    assert!(
        up_top < top && top < down_top,
        "tops {up_top} {top} {down_top}"
    );
    assert!(
        up_bottom < bottom && bottom < down_bottom,
        "bottoms {up_bottom} {bottom} {down_bottom}"
    );
    // Behind the front: the finished dough as it was.
    let behind = (snake.points[0].0 + (front - 6.0) * r) as u32;
    for x in snake.points[0].0 as u32 + 4..behind {
        for y in 40..100 {
            let k = (y * SIZE.0 + x) as usize;
            for lean in [0, 2] {
                let off = (0..3)
                    .map(|c| shots[lean][k][c].abs_diff(shots[1][k][c]))
                    .max();
                assert!(off.unwrap_or(0) <= 2, "({x}, {y}) leaning {lean}");
            }
        }
    }
}

/// The press's lean has no step on a round end: a straight word pushed so
/// its source is at its left end, pressed its hardest leaning all the way
/// up and all the way down, has a left end whose outline moves a pixel at
/// most from one row to the next, through the end's axis too; and the end
/// leans, reaching further round on the side the voice is on.
#[test]
fn a_leaning_press_leaves_no_step_on_a_round_end() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let pair = jodeldiplom::themes::dough::built_in("classic").pairs[6].clone();
    let snake = Snake::through(&[(60.0, 500.0, 70.0)], (60.0, 500.0), 19.0);
    let r = snake.radius;
    let edge = jodeldiplom::dough::push::EDGE;
    for (key, lean) in [(1, 1.0), (2, -1.0)] {
        let pixels = pushed_word(&mut gpu, (&snake, &pair, key), Some(edge), (0.0, 1.0, lean));
        dump(&format!("end-{lean}"), &pixels, SIZE);
        let lit = |x: u32, y: u32| {
            let p = pixels[(y * SIZE.0 + x) as usize];
            u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) > 240
        };
        // The leftmost lit pixel of each row through the end's middle.
        let rows = (70 - (0.6 * r) as u32)..=(70 + (0.6 * r) as u32);
        let left: Vec<u32> = rows
            .map(|y| (0..SIZE.0).find(|&x| lit(x, y)).expect("the string"))
            .collect();
        for pair in left.windows(2) {
            assert!(pair[0].abs_diff(pair[1]) <= 1, "leaning {lean}: {left:?}");
        }
        // And it leans: the side the voice is on reaches further round.
        let (up, down) = (left[0], left[left.len() - 1]);
        let leans = if lean > 0.0 {
            up + 2 <= down
        } else {
            down + 2 <= up
        };
        assert!(
            leans,
            "leaning {lean}: top row from {up}, bottom row from {down}"
        );
    }
}

/// A word held on its note and sung on it, as the stage draws it: the
/// playhead pushes a wave of the new dough on ahead of the singer's bead.
/// Along the string's middle, the pushed colour fades to half well past
/// the bead's leading edge, the whole band where the two doughs mix lies
/// past it, and behind the bead the new dough has taken over; the
/// string's bulge is highest past the bead too.
#[test]
fn the_push_leads_the_singer_s_bead() {
    use jodeldiplom::core::singing::Singing;
    use jodeldiplom::gui::stage::{Lane, Song};
    use jodeldiplom::view::karaoke::KaraokePicture;
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let line = jodel_lyrics::Line {
        words: vec![jodel_lyrics::Word {
            start: Some(1.0),
            end: Some(5.0),
            confidence: 0.9,
            ..jodel_lyrics::Word::new("caaa")
        }],
        ..jodel_lyrics::Line::default()
    };
    let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
        lines: vec![line],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    });
    let mut melody = jodel_rhythm::waveform::Melody {
        cents: vec![0; 800],
        sure: vec![0; 800],
    };
    // Two notes (a line has two at least), the second a semitone up from
    // 3.5 s; looked at on the first.
    for i in 100..500 {
        melody.cents[i] = if i < 350 { 6000 } else { 6100 };
        melody.sure[i] = 255;
    }
    let mut singing = Singing::default();
    let notes = jodeldiplom::core::singing::melodic(&melody);
    singing.prepare(std::path::Path::new("a"), &lyrics, &notes);
    let picture = KaraokePicture {
        bar: 5.0 / 24.0,
        reach: 0.0,
        lines: Vec::new(),
        count: None,
        cue: None,
        controls: None,
        next: None,
        before: Vec::new(),
        moved: 1.0,
        score: None,
        result: None,
    };
    let (w, h) = (1600u32, 900u32);
    let area = (0.0, 0.0, w as f32, h as f32);
    let mut stage = Stage::default();
    let (mut heard, mut frame) = (0u32, None);
    let now = 2.5;
    for f in 30..=150 {
        let t = f64::from(f) / 60.0;
        while f64::from(heard) / 100.0 <= t {
            let at = f64::from(heard) / 100.0;
            singing.hear(at, singing.word_at(at).map(|(_, c)| c as f32));
            heard += 1;
        }
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(8.0));
        frame = Some(stage.frame(&song, &picture, area, t, 1.0 / 60.0));
    }
    let frame = frame.expect("a frame");
    let pair = Song::new(&singing, Vec::new(), None)
        .look
        .default_pair()
        .clone();
    gpu.set_stage(Some(&frame), w, h);
    let shown: Vec<[u8; 3]> = (gpu.show_frame(w, h).expect("a frame").iter())
        .map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
        .collect();
    dump("bead", &shown, (w, h));
    let lane = Lane::new(area, now);
    let r = lane.pill / 2.0;
    let bead = (frame.instances.iter())
        .find(|i| {
            i.is(Shape::Clay)
                && i.params[3] == jodeldiplom::gui::stage::shapes::made::role::SINGER as f32
        })
        .expect("the singer's bead");
    let (bx, by, br) = (bead.shape[0], bead.shape[1], bead.shape[2]);
    assert!((bx - lane.head).abs() < 1.0, "the bead at the playhead");
    let leading = bx + br;
    let pixel = |x: f32, y: f32| shown[(y.round() as u32 * w + x.round() as u32) as usize];
    // How far a pixel is from the old dough to the new (0 to 1).
    let (u, p) = (
        pair.unsung.map(|c| c * 255.0),
        pair.pushed.map(|c| c * 255.0),
    );
    let d = [p[0] - u[0], p[1] - u[1], p[2] - u[2]];
    let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let share = |c: [u8; 3]| {
        let v = [0, 1, 2].map(|i| f32::from(c[i]) - u[i]);
        (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / dd
    };
    // Each column's share along the middle of the string.
    let column = |x: f32| {
        let rows = -6..=6;
        let n = rows.clone().count() as f32;
        rows.map(|k| share(pixel(x, by + k as f32 * 0.05 * r)))
            .sum::<f32>()
            / n
    };
    let xs: Vec<f32> = (0..((14.0 * r) as u32))
        .map(|k| bx - 4.0 * r + k as f32)
        .collect();
    let shares: Vec<f32> = xs.iter().map(|&x| column(x)).collect();
    // Where the new dough fades to half, coming from far ahead.
    let half = (0..xs.len())
        .rev()
        .find(|&k| shares[k] >= 0.5)
        .expect("pushed dough");
    assert!(
        xs[half] - leading >= 1.0 * r,
        "half the new dough {:.1} px past the bead's edge (r {r:.1})",
        xs[half] - leading
    );
    // The band where the doughs mix, round where it fades to half.
    let mixing = |k: usize| (0.15..0.85).contains(&shares[k]);
    let mut from = half;
    while from > 0 && mixing(from - 1) {
        from -= 1;
    }
    assert!(
        xs[from] > leading,
        "the mixing starts {:.1} px from the bead's edge",
        xs[from] - leading
    );
    // Behind the bead: the new dough has taken over.
    let behind: Vec<f32> = (0..xs.len())
        .filter(|&k| xs[k] < bx - br - 2.0 && xs[k] > bx - br - 2.0 * r)
        .map(|k| shares[k])
        .collect();
    let behind = behind.iter().sum::<f32>() / behind.len() as f32;
    assert!(behind > 0.6, "behind the bead: {behind:.2}");
    // The string's top edge in each column: the first of four dough
    // coloured pixels down from above it.
    let doughy = |c: [u8; 3]| {
        let s = share(c);
        let (hi, lo) = (c.iter().max().unwrap(), c.iter().min().unwrap());
        (-0.3..1.3).contains(&s) && hi - lo > 60 && u32::from(*hi) > 150
    };
    let top = |x: f32| {
        let y0 = (by - 2.0 * r) as u32;
        (y0..by as u32)
            .find(|&y| (0..4).all(|k| doughy(pixel(x, (y + k) as f32))))
            .unwrap_or(by as u32)
    };
    // Clear of the playhead's peg (its clay standing over the string) and
    // short of the next note's bend.
    let peg = |x: f32| doughy(pixel(x, by - 1.8 * r));
    let tops: Vec<u32> = xs.iter().map(|&x| top(x)).collect();
    let best = |ahead: bool| {
        (0..xs.len())
            .filter(|&k| !peg(xs[k]) && xs[k] < bx + 6.0 * r && (xs[k] > leading) == ahead)
            .map(|k| tops[k])
            .min()
            .expect("columns")
    };
    // At least a pixel higher in front of the bead than anywhere at it or
    // behind it.
    let (ahead, behind) = (best(true), best(false));
    assert!(
        ahead < behind,
        "the string's top: {ahead} in front of the bead, {behind} at or behind it"
    );
}

/// The scene the render tests draw: one word over three notes in `pair`,
/// sung `progress` of the way, well, with or without its sparkles and
/// confetti and its label; on a plain dark ground.
fn scene(
    stage: &mut Stage,
    pair: &Pair,
    progress: f32,
    mix_ins: bool,
    label: bool,
) -> (StageFrame, Snake) {
    let notes = [
        (60.0, 200.0, 70.0),
        (200.0, 330.0, 40.0),
        (330.0, 500.0, 72.0),
    ];
    let snake = Snake::through(&notes, (60.0, 500.0), 19.0);
    let look = jodeldiplom::themes::dough::built_in("classic");
    let make = Make {
        key: 7,
        snake: &snake,
        radius: snake.radius,
        pair,
        progress,
        quality: 0.9,
        seek: 0,
        seed: 23,
        look,
        sparkle: if mix_ins { 0.7 } else { 0.0 },
        confetti: if mix_ins { 0.5 } else { 0.0 },
        glow: Color::TRANSPARENT,
        emit: 0.0,
        unit: 1.0,
        press: 0.0,
        thumb: 0.0,
        lean: 0.0,
        label: None,
    };
    let mut frame = StageFrame::bare(0.0, &CLASSIC);
    let text = if label { "tonight" } else { "" };
    stage.dough_words(&mut frame, &[(make, text, 22.0)]);
    (frame, snake)
}

/// The frame's size.
const SIZE: (u32, u32) = (560, 140);

/// `frame` drawn and read back, as sRGB bytes.
fn shown(gpu: &mut Offscreen, frame: &StageFrame) -> Vec<[u8; 3]> {
    gpu.set_backdrop(None, SIZE.0, SIZE.1);
    gpu.set_stage(Some(frame), SIZE.0, SIZE.1);
    (gpu.show_frame(SIZE.0, SIZE.1).expect("a frame").iter())
        .map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
        .collect()
}

/// `pixels` (`w` by `h`) written as `NAME.png` into the folder
/// `JODEL_DOUGH_DUMP` names, where it names one (to look at what a test
/// saw).
fn dump(name: &str, pixels: &[[u8; 3]], (w, h): (u32, u32)) {
    let Some(dir) = std::env::var_os("JODEL_DOUGH_DUMP") else {
        return;
    };
    let mut img = image::RgbImage::new(w, h);
    for (i, p) in pixels.iter().enumerate() {
        img.put_pixel(i as u32 % w, i as u32 / w, image::Rgb(*p));
    }
    let path = PathBuf::from(dir).join(format!("{name}.png"));
    let mut png = durable::AtomicFile::create(&path).expect("write the picture");
    img.write_to(&mut png, image::ImageFormat::Png)
        .expect("a PNG");
    png.commit().expect("write the picture");
}

/// A pixel as sRGB 0 to 1.
fn srgb(p: [u8; 3]) -> Srgb {
    p.map(|v| f32::from(v) / 255.0)
}

/// The golden of `name` (`tests/fixtures/dough/NAME.png`), written where
/// `JODEL_BLESS=1` says so.
fn golden(name: &str, pixels: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/dough")
        .join(format!("{name}.png"));
    if std::env::var_os("JODEL_BLESS").is_some_and(|v| v == "1") {
        let mut img = image::RgbImage::new(SIZE.0, SIZE.1);
        for (i, p) in pixels.iter().enumerate() {
            img.put_pixel(i as u32 % SIZE.0, i as u32 / SIZE.0, image::Rgb(*p));
        }
        let mut png = durable::AtomicFile::create(&path).expect("write the golden");
        img.write_to(&mut png, image::ImageFormat::Png)
            .expect("a PNG");
        png.commit().expect("write the golden");
    }
    let img = image::open(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (JODEL_BLESS=1 writes it)", path.display()))
        .to_rgb8();
    img.pixels().map(|p| p.0).collect()
}

/// How far `got` is from `want`: the mean difference of a channel (0 to
/// 255), and the share of pixels more than a fifth off in any channel.
fn apart(got: &[[u8; 3]], want: &[[u8; 3]]) -> (f32, f32) {
    let mut sum = 0u64;
    let mut far = 0usize;
    for (a, b) in got.iter().zip(want) {
        let d = (0..3).map(|c| a[c].abs_diff(b[c])).collect::<Vec<u8>>();
        sum += d.iter().map(|&v| u64::from(v)).sum::<u64>();
        far += usize::from(d.iter().any(|&v| v > 51));
    }
    (
        sum as f32 / (got.len() * 3) as f32,
        far as f32 / got.len() as f32,
    )
}

/// The colour along the string's middle line at `x` across.
fn on_line(pixels: &[[u8; 3]], snake: &Snake, x: f32) -> Srgb {
    let y = snake.y_at(x).round() as u32;
    srgb(pixels[(y * SIZE.0 + x as u32) as usize])
}

/// A word mid-push and sung through, as their goldens (near enough for
/// another GPU's rounding): mid-push the pushed dough behind the front,
/// the old ahead of it, and their green mix where they meet; sung
/// through, the pushed dough all along.
#[test]
fn a_word_mid_push_and_sung_through_are_their_goldens() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    // Classic's yellow into cerulean.
    let pair = jodeldiplom::themes::dough::built_in("classic").pairs[6].clone();
    assert_eq!(pair.pushed, colour::hex(0x039AC7));
    for (name, progress) in [("mid-push", 0.6), ("sung-through", 1.0)] {
        let mut stage = Stage::default();
        let (frame, snake) = scene(&mut stage, &pair, progress, true, true);
        let pixels = shown(&mut gpu, &frame);
        dump(name, &pixels, SIZE);
        let want = golden(name, &pixels);
        let (mean, far) = apart(&pixels, &want);
        assert!(
            mean < 3.0 && far < 0.02,
            "{name}: {mean:.2} on average, {far:.3} far off"
        );
        let blue = |c: Srgb| c[2] > c[0] + 0.2;
        let yellow = |c: Srgb| c[0] > c[2] + 0.3 && c[1] > c[2] + 0.3;
        if progress < 1.0 {
            assert!(blue(on_line(&pixels, &snake, 120.0)));
            assert!(yellow(on_line(&pixels, &snake, 470.0)));
            let green = (300..440).any(|x| {
                let c = on_line(&pixels, &snake, x as f32);
                c[1] > c[0] + 0.1 && c[1] > c[2] + 0.05
            });
            assert!(green, "no green where they meet");
        } else {
            // Clear of the folds' streak down its middle and of the bits.
            let (bare, _) = scene(&mut stage, &pair, progress, false, false);
            let plain = shown(&mut gpu, &bare);
            let off = |x: u32, dy: f32| {
                let y = (snake.y_at(x as f32) + dy).round() as u32;
                srgb(plain[(y * SIZE.0 + x) as usize])
            };
            let blues = (90..470)
                .step_by(10)
                .filter(|&x| blue(off(x, -7.0)) || blue(off(x, 7.0)));
            assert!(blues.count() >= 34, "not the pushed dough along it");
        }
    }
}

/// The largest step of light between neighbouring pixels well inside the
/// string of `notes` (clear of its rolled edge), one dough on both sides
/// of the push and no bits (only the clay's shape and light show), sung
/// through; and how many pixels it looked at.
fn steepest(gpu: &mut Offscreen, notes: &[(f32, f32, f32)], name: &str) -> (f32, usize) {
    let one = colour::hex(0xFEC899);
    let pair = Pair {
        unsung: one,
        pushed: one,
        chips: vec![colour::hex(0x039AC7)],
    };
    let snake = Snake::through(notes, (60.0, 500.0), 19.0);
    let look = jodeldiplom::themes::dough::built_in("classic");
    let make = Make {
        key: 3,
        snake: &snake,
        radius: snake.radius,
        pair: &pair,
        progress: 1.0,
        quality: 0.9,
        seek: 0,
        seed: 23,
        look,
        sparkle: 0.0,
        confetti: 0.0,
        glow: Color::TRANSPARENT,
        emit: 0.0,
        unit: 1.0,
        press: 0.0,
        thumb: 0.0,
        lean: 0.0,
        label: None,
    };
    let mut frame = StageFrame::bare(0.0, &CLASSIC);
    Stage::default().dough_words(&mut frame, &[(make, "", 22.0)]);
    let pixels = shown(gpu, &frame);
    dump(name, &pixels, SIZE);
    let lum = |x: u32, y: u32| colour::luminance(srgb(pixels[(y * SIZE.0 + x) as usize]));
    let (mut worst, mut inside) = (0.0f32, 0);
    for x in 80..480u32 {
        let mid = snake.y_at(x as f32);
        for dy in -6..=6 {
            let y = (mid + dy as f32).round() as u32;
            inside += 1;
            let here = lum(x, y);
            worst = worst
                .max((here - lum(x + 1, y)).abs())
                .max((here - lum(x, y + 1)).abs());
        }
    }
    (worst, inside)
}

/// No seam across a bent string: bent through three notes, no step of
/// light between two pixels inside it is much larger than the largest in
/// the same string lying straight (the clay's own prints and roll, its
/// light's slopes taken over pairs of pixels): where it bends, no facet,
/// no seam.
#[test]
fn a_bent_string_has_no_seam() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let bent = [
        (60.0, 200.0, 70.0),
        (200.0, 330.0, 40.0),
        (330.0, 500.0, 72.0),
    ];
    let straight = [(60.0, 500.0, 70.0)];
    let (b, n) = steepest(&mut gpu, &bent, "seam-bent");
    let (s, _) = steepest(&mut gpu, &straight, "seam-straight");
    assert!(n > 4000);
    assert!(
        b <= 1.3 * s + 0.02,
        "bent: a step of {b:.3}, straight: {s:.3}"
    );
}

/// The word the prints tests draw: bent over three notes, 40 to 230
/// across, mirrored for a lane running right to left (`rtl`: its first
/// point its rightmost).
fn ride_snake(rtl: bool) -> Snake {
    let notes = [
        (40.0, 110.0, 70.0),
        (110.0, 170.0, 40.0),
        (170.0, 230.0, 72.0),
    ];
    let mut snake = Snake::through(&notes, (40.0, 230.0), 19.0);
    if rtl {
        snake.points = (snake.points.iter().rev())
            .map(|&(x, y)| (270.0 - x, y))
            .collect();
    }
    snake
}

/// `snake` (its dough kneaded under `key`) drawn `radius` thick, one dough
/// on both sides of the push and no bits, so only the clay itself shows
/// (its prints, mottling and light), sung `progress` of the way.
fn ride_word(
    gpu: &mut Offscreen,
    (snake, key): (&Snake, u64),
    radius: f32,
    progress: f32,
) -> Vec<[u8; 3]> {
    let one = colour::hex(0xFEC899);
    let pair = Pair {
        unsung: one,
        pushed: one,
        chips: Vec::new(),
    };
    let make = Make {
        key,
        snake,
        radius,
        pair: &pair,
        progress,
        quality: 0.9,
        seek: 0,
        seed: 31,
        look: jodeldiplom::themes::dough::built_in("classic"),
        sparkle: 0.0,
        confetti: 0.0,
        glow: Color::TRANSPARENT,
        emit: 0.0,
        unit: 1.0,
        press: 0.0,
        thumb: 0.0,
        lean: 0.0,
        label: None,
    };
    let mut frame = StageFrame::bare(0.0, &CLASSIC);
    Stage::default().dough_words(&mut frame, &[(make, "", 22.0)]);
    shown(gpu, &frame)
}

/// How far apart pixels `pairs` of two pictures are: how many looked at,
/// how many more than 4 off in any channel, the worst, the mean.
fn ride_apart(pairs: impl Iterator<Item = ([u8; 3], [u8; 3])>) -> (usize, usize, u8, f32) {
    let (mut looked, mut off, mut far, mut sum) = (0usize, 0usize, 0u8, 0u64);
    for (a, b) in pairs {
        let d = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
        looked += 1;
        sum += u64::from(d);
        far = far.max(d);
        off += usize::from(d > 4);
    }
    (looked, off, far, sum as f32 / looked.max(1) as f32)
}

/// The prints ride with the word: one word, bent over three notes, drawn
/// where the lane has scrolled it (moved across, and down, as opening
/// Inspect drops the lane) is the same picture pixel for pixel relative to
/// itself wherever it is, on a lane running either way: its clay's prints
/// and mottling, its light, its round ends. Prints read at the frame's own
/// pixel stood still on the screen as every word slid under them.
///
/// Moved by even pixels only: the light's slopes (`dpdxFine`) are taken
/// over each 2 × 2 block of pixels, so a word moved by an odd pixel pairs
/// its pixels the other way and its light differs a little on its creases
/// and edges whatever its prints do.
#[test]
fn the_prints_ride_with_the_word() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    for rtl in [false, true] {
        let base = ride_snake(rtl);
        let key = 5 + u64::from(rtl);
        let draw = |gpu: &mut Offscreen, (dx, dy): (u32, u32)| {
            let mut snake = base.clone().moved(dx as f32);
            for p in &mut snake.points {
                p.1 += dy as f32;
            }
            ride_word(gpu, (&snake, key), snake.radius, 0.5)
        };
        // Its dough kneaded on the first frame, as the lane's first frame
        // of a word does; every frame after it draws the same dough.
        draw(&mut gpu, (0, 0));
        let home = draw(&mut gpu, (0, 0));
        dump(&format!("ride-{rtl}-0"), &home, SIZE);
        // The word's box, round ends, swell and shade with room to spare.
        let [x0, y0, x1, y1] = base.bounds();
        let reach = 2.0 * base.radius;
        let (x0, x1) = ((x0 - reach).max(0.0) as u32, (x1 + reach) as u32);
        let (y0, y1) = ((y0 - reach).max(0.0) as u32, (y1 + reach) as u32);
        for (k, shift) in [(1, (62, 0)), (2, (138, 0)), (3, (264, 10)), (4, (290, 18))] {
            assert!(
                shift.0 % 2 == 0 && shift.1 % 2 == 0,
                "{shift:?}: even pixels only"
            );
            let moved = draw(&mut gpu, shift);
            dump(&format!("ride-{rtl}-{k}"), &moved, SIZE);
            let pixels = (y0..y1.min(SIZE.1 - shift.1))
                .flat_map(|y| (x0..x1.min(SIZE.0 - shift.0)).map(move |x| (x, y)));
            let (looked, off, far, mean) = ride_apart(pixels.map(|(x, y)| {
                let b = ((y + shift.1) * SIZE.0 + x + shift.0) as usize;
                (home[(y * SIZE.0 + x) as usize], moved[b])
            }));
            assert!(looked > 20_000, "{looked}");
            assert!(
                off * 1000 <= looked && mean < 0.25,
                "{} moved by {shift:?}: {off} of {looked} pixels off by more than 4 \
                 (the worst {far}, {mean:.3} on average)",
                if rtl {
                    "right to left"
                } else {
                    "left to right"
                }
            );
        }
    }
}

/// The prints never slide or breathe along a word as its width pumps (a
/// word held in full swells, a missed one shrinks): kneaded at its radius,
/// then drawn 12 % thicker, the same snake shows the same prints along its
/// middle line, on its far half too (where prints read in half widths
/// along it slid furthest), within the flat top of its bevel. Sung only
/// at its start (its strip's length set by its first knead), so no fold
/// of the dough creases the far half.
#[test]
fn the_prints_hold_still_as_the_word_pumps() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    for rtl in [false, true] {
        let snake = ride_snake(rtl);
        let key = 7 + u64::from(rtl);
        let r = snake.radius;
        ride_word(&mut gpu, (&snake, key), r, 0.05);
        let still = ride_word(&mut gpu, (&snake, key), r, 0.05);
        let pumped = ride_word(&mut gpu, (&snake, key), 1.12 * r, 0.05);
        dump(&format!("pump-{rtl}"), &pumped, SIZE);
        // The far half from its first point, clear of its round end.
        let xs: Vec<u32> = if rtl {
            (40 + r as u32..135).collect()
        } else {
            (135..230 - r as u32).collect()
        };
        let rows = xs.iter().flat_map(|&x| {
            let mid = snake.y_at(x as f32).round() as i32;
            (-3..=3).map(move |dy| (x, (mid + dy) as u32))
        });
        let (looked, off, far, mean) = ride_apart(rows.map(|(x, y)| {
            let k = (y * SIZE.0 + x) as usize;
            (still[k], pumped[k])
        }));
        assert!(looked > 400, "{looked}");
        // A little of the light moves with the width (the rolled edge's
        // roll grows with it): a few pixels a few levels off, never the
        // prints' own steps (prints sliding a tenth along: a seventh of
        // the pixels off, 2.4 on average, up to 12).
        assert!(
            off * 100 <= 3 * looked && mean < 1.0 && far <= 8,
            "{}: {off} of {looked} pixels off by more than 4 (the worst {far}, {mean:.3} on average)",
            if rtl { "right to left" } else { "left to right" }
        );
    }
}
/// No seam along a round end: as the push nears and reaches a word's end,
/// each pixel of the end's cap shows the dough of the strip just inside the
/// end at the same height (the cap reads its dough at its own place across,
/// not off the strip's top or bottom edge, which split the cap along its
/// middle as it filled).
#[test]
fn a_round_end_fills_like_the_strip_before_it() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    // Classic's yellow into cerulean: the two doughs far apart.
    let pair = jodeldiplom::themes::dough::built_in("classic").pairs[6].clone();
    let snake = Snake::through(&[(60.0, 500.0, 70.0)], (60.0, 500.0), 19.0);
    let end = snake.points.last().expect("a point").0;
    let mid = snake.y_at(end - 1.0);
    let look = jodeldiplom::themes::dough::built_in("classic");
    for progress in [0.9, 0.95, 0.98, 1.0] {
        let make = Make {
            key: 5,
            snake: &snake,
            radius: snake.radius,
            pair: &pair,
            progress,
            quality: 0.9,
            seek: 0,
            seed: 23,
            look,
            sparkle: 0.0,
            confetti: 0.0,
            glow: Color::TRANSPARENT,
            emit: 0.0,
            unit: 1.0,
            press: 0.0,
            thumb: 0.0,
            lean: 0.0,
            label: None,
        };
        let mut frame = StageFrame::bare(0.0, &CLASSIC);
        Stage::default().dough_words(&mut frame, &[(make, "", 22.0)]);
        let pixels = shown(&mut gpu, &frame);
        dump(&format!("round-end-{progress}"), &pixels, SIZE);
        let at =
            |x: f32, y: f32| srgb(pixels[(y.round() as u32 * SIZE.0 + x.round() as u32) as usize]);
        for dy in [-9.0, -5.0, 5.0, 9.0] {
            let (cap, strip) = (at(end + 5.0, mid + dy), at(end - 5.0, mid + dy));
            let off = (0..3)
                .map(|c| (cap[c] - strip[c]).abs())
                .fold(0.0, f32::max);
            assert!(
                off < 0.15,
                "sung {progress}, {dy} across: the cap {cap:?}, the strip {strip:?}"
            );
        }
    }
}

/// How far each pixel of `pixels` is from the old dough to the new (0 to
/// 1, about): its colour between its twins' (`old`: the same word in the
/// old dough alone, `new`: in the new alone; the same clay and light).
fn share_of(pixels: &[[u8; 3]], old: &[[u8; 3]], new: &[[u8; 3]]) -> Vec<f32> {
    (0..pixels.len())
        .map(|k| {
            let f = |p: [u8; 3]| p.map(f32::from);
            let (p, a, b) = (f(pixels[k]), f(old[k]), f(new[k]));
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let v = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / dd.max(1.0)
        })
        .collect()
}

/// A word's round ends take the new dough only as the push reaches them,
/// from the line on: a straight word pushed in quarter half widths from
/// short of its end to past its round end's tip shows, at each step, none
/// of the new dough anywhere along it past [`BAND`] beyond the front (its
/// round end's tip too), and the new dough's share, over each quarter half
/// width along the word through its last stretch and its round end, falls
/// (or holds) from the push's front on toward the tip, never rising again
/// ahead of it. Each pixel's place along the word is measured from its
/// start, past the end along the end's axis. Sung through, the round end
/// has taken the new dough. The same at the round start, the push coming
/// from before it.
#[test]
fn a_round_end_takes_the_new_dough_only_from_the_line_on() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    // Classic's yellow into cerulean: the two doughs far apart.
    let pair = jodeldiplom::themes::dough::built_in("classic").pairs[6].clone();
    let one = |c: Srgb| Pair {
        unsung: c,
        pushed: c,
        chips: Vec::new(),
    };
    let (old, new) = (one(pair.unsung), one(pair.pushed));
    let snake = Snake::through(&[(60.0, 500.0, 70.0)], (60.0, 500.0), 19.0);
    let r = snake.radius;
    let length = snake.along(snake.points[snake.points.len() - 1].0) / r;
    let mut paths = Vec::new();
    snake.put(&mut paths);
    // Where along the word each pixel well inside it lies (half widths).
    let along: Vec<Option<f32>> = (0..SIZE.0 * SIZE.1)
        .map(|k| {
            let p = ((k % SIZE.0) as f32 + 0.5, (k / SIZE.0) as f32 + 0.5);
            let n = jodeldiplom::gui::stage::shapes::snake::nearest(&paths, p, 2.0 * r);
            (n[0] < 0.85 * r).then_some(n[3] / r)
        })
        .collect();
    const STEP: f32 = 0.25;
    // Each end: the fronts swept over it, and the stretch looked at.
    let ends = [
        (-CAP - 1.5, BAND + 1.0, -1.2, 3.0),
        (
            length - 3.0,
            length + 1.2 + BAND + 1.0,
            length - 4.0,
            length + 1.2,
        ),
    ];
    let mut tips = Vec::new();
    for (e, &(first, last, from, to)) in ends.iter().enumerate() {
        let bins = ((to - from) / STEP).ceil() as usize;
        let mut f = 0;
        loop {
            let front = first + STEP * f as f32;
            if front > last {
                break;
            }
            f += 1;
            let none = (0.0, 0.0, 0.0);
            let pixels = pushed_word(&mut gpu, (&snake, &pair, 1), Some(front), none);
            let lo = pushed_word(&mut gpu, (&snake, &old, 2), Some(front), none);
            let hi = pushed_word(&mut gpu, (&snake, &new, 3), Some(front), none);
            let share = share_of(&pixels, &lo, &hi);
            let (mut sum, mut n) = (vec![0.0f32; bins], vec![0usize; bins]);
            for (k, a) in along.iter().enumerate() {
                let Some(a) = *a else { continue };
                if a > front + BAND {
                    assert!(
                        share[k].abs() < 0.03,
                        "front {front:.2}: {a:.2} along has {:.2} of the new dough",
                        share[k]
                    );
                }
                if (from..to).contains(&a) {
                    let b = (((a - from) / STEP) as usize).min(bins - 1);
                    sum[b] += share[k];
                    n[b] += 1;
                }
            }
            let mean: Vec<f32> = (0..bins).map(|b| sum[b] / n[b].max(1) as f32).collect();
            // From the front on toward the tip: never more of the new dough
            // further on (but for the kneading's wisps).
            let at = |b: usize| from + STEP * b as f32;
            for b in 0..bins - 1 {
                if at(b) >= front - 0.5 && n[b] > 0 && n[b + 1] > 0 {
                    assert!(
                        mean[b + 1] <= mean[b] + 0.05,
                        "end {e}, front {front:.2}: {:.2} at {:.2} along, {:.2} at {:.2}",
                        mean[b],
                        at(b),
                        mean[b + 1],
                        at(b + 1)
                    );
                }
            }
            if front + STEP > last {
                dump(&format!("end-{e}-through"), &pixels, SIZE);
                // The round end, sung through.
                let cap: Vec<f32> = (0..bins)
                    .filter(|&b| n[b] > 0 && (at(b) < -0.25 || at(b) > length + 0.25))
                    .map(|b| mean[b])
                    .collect();
                tips.push(cap.iter().sum::<f32>() / cap.len().max(1) as f32);
            }
        }
    }
    for (e, tip) in tips.iter().enumerate() {
        assert!(*tip > 0.5, "end {e}: its round end, sung through: {tip:.2}");
    }
}

/// The label reads at every step of the push: each glyph, inked as a
/// whole by the dough under it, stands out by 3:1 at least (WCAG's large
/// text) from that dough (the glyph's box of it, as the frame shows it
/// without the label), or from what is round its letter (its halo in the
/// other ink); for a pair whose label must switch ink and for Classic's
/// and Fall's. The letter's pixels are found by drawing it without its
/// halo, and its halo without it.
#[test]
fn the_label_reads_at_every_step_of_the_push() {
    let Some(mut gpu) = offscreen() else {
        return;
    };
    let pairs = [
        jodeldiplom::themes::dough::built_in("halloween").pairs[0].clone(),
        jodeldiplom::themes::dough::built_in("classic").pairs[6].clone(),
        jodeldiplom::themes::dough::built_in("fall").pairs[0].clone(),
    ];
    let w = SIZE.0 as usize;
    let lum = |p: [u8; 3]| colour::luminance(srgb(p));
    let ratio = |a: f32, b: f32| (a.max(b) + 0.05) / (a.min(b) + 0.05);
    for pair in &pairs {
        for k in 0..=10 {
            let progress = k as f32 / 10.0;
            let mut stage = Stage::default();
            let (frame, _) = scene(&mut stage, pair, progress, false, true);
            let only = |keep: &dyn Fn(&Instance) -> bool| {
                let mut f = frame.clone();
                f.instances.retain(|i| !i.is(Shape::DoughInk) || keep(i));
                f
            };
            let with = shown(&mut gpu, &frame);
            let without = shown(&mut gpu, &only(&|_| false));
            let letters = shown(&mut gpu, &only(&|i| i.shape[3] == 1.0));
            let halos = shown(&mut gpu, &only(&|i| i.shape[3] == 0.0));
            if k == 6 {
                dump(&format!("label-{:?}", pair.pushed), &with, SIZE);
            }
            let diff = |a: [u8; 3], b: [u8; 3]| -> u32 {
                (0..3).map(|c| u32::from(a[c].abs_diff(b[c]))).sum()
            };
            let glyphs: Vec<[f32; 4]> = (frame.instances.iter())
                .filter(|i| i.is(Shape::DoughInk) && i.shape[3] == 1.0)
                .map(|i| i.quad)
                .collect();
            assert_eq!(glyphs.len(), "tonight".len());
            for quad in glyphs {
                // The letter's own box: the glyph's quad less the room
                // round it for its halo (unit 1), so a neighbour's letter
                // in another ink is not counted as this one's.
                let room = HALO_GROW.1 + 1.0;
                let quad = [
                    quad[0] + room,
                    quad[1] + room,
                    quad[2] - room,
                    quad[3] - room,
                ];
                let (mut changed, mut dough) = (Vec::new(), 0.0);
                let (x0, x1) = (quad[0].max(0.0) as usize, (quad[2] as usize).min(w - 1));
                let (y0, y1) = (
                    quad[1].max(0.0) as usize,
                    (quad[3] as usize).min(SIZE.1 as usize - 1),
                );
                let n = ((x1 - x0) * (y1 - y0)) as f32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let i = y * w + x;
                        dough += lum(without[i]) / n;
                        // Where the letter is: what it changes on the bare
                        // dough or on its halo, whichever is more.
                        let d = diff(letters[i], without[i]).max(diff(with[i], halos[i]));
                        changed.push((d, i));
                    }
                }
                // The letter's ink: the pixels its letter changes most.
                changed.sort_by_key(|c| std::cmp::Reverse(c.0));
                let core = &changed[..changed.len() / 8];
                let ink = core.iter().map(|c| lum(with[c.1])).sum::<f32>() / core.len() as f32;
                // What is round each of them (three pixels off, the most
                // unlike way of eight), the median over them: the halo, or
                // the dough where there is none.
                let mut round: Vec<f32> = (core.iter())
                    .map(|&(_, i)| {
                        let (x, y) = ((i % w) as i32, (i / w) as i32);
                        (0..8)
                            .map(|a| {
                                let ang = a as f32 * std::f32::consts::FRAC_PI_4;
                                let (dx, dy) =
                                    ((3.0 * ang.cos()).round(), (3.0 * ang.sin()).round());
                                let (px, py) = (x + dx as i32, y + dy as i32);
                                let p = (py.clamp(0, SIZE.1 as i32 - 1) as usize) * w
                                    + px.clamp(0, w as i32 - 1) as usize;
                                ratio(ink, lum(with[p]))
                            })
                            .fold(1.0, f32::max)
                    })
                    .collect();
                round.sort_by(f32::total_cmp);
                let halo = round[round.len() / 2];
                let reads = ratio(ink, dough).max(halo);
                assert!(
                    reads >= 3.0,
                    "{:?} at {progress}: {reads:.2} (ink {ink:.3}, dough {dough:.3}, halo {halo:.2}, glyph at {:.0})",
                    pair.pushed,
                    quad[0]
                );
            }
        }
    }
}
/// What the dough costs the GPU (`docs/felt-plan.md`'s budget): a word's
/// whole push worked at once under a millisecond (once a word: about 0.35
/// ms on an RTX 5080, 0.81 on an M4 Max), and the frame's
/// steps while three words are sung (two or three steps each) under five
/// hundredths of one. Timed by the GPU's own clock where it has one
/// (skipped where it has none, or draws in software).
#[test]
#[ignore = "GPU timing budget; run via make bench-checks"]
fn the_dough_keeps_its_budget() {
    let Some(held) = device(wgpu::Features::TIMESTAMP_QUERY) else {
        return;
    };
    let (device, queue, features) = (&held.device, &held.queue, held.features);
    if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("no timestamps: skipped");
        return;
    }
    let gpu = (device, queue);
    let period = f64::from(queue.get_timestamp_period());
    let set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("jodeldiplom dough cost"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut kneader = Kneader::new(device);
    let time = |kneader: &mut Kneader, words: &[(u64, Stir)]| -> f64 {
        let mut encoder = device.create_command_encoder(&Default::default());
        kneader.encode(
            gpu,
            words,
            &mut encoder,
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        );
        encoder.resolve_query_set(&set, 0..2, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &back, 0, 16);
        queue.submit([encoder.finish()]);
        let slice = back.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| ());
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU done");
        let ticks: Vec<u64> =
            bytemuck::cast_slice(&slice.get_mapped_range().expect("read")).to_vec();
        back.unmap();
        (ticks[1].saturating_sub(ticks[0])) as f64 * period / 1e6
    };
    let word = |key: u64, progress: f32| {
        (
            key,
            Stir {
                seed: key as u32,
                length: 24.0,
                quality: 0.7,
                progress,
                seek: 0,
            },
        )
    };
    // Warm: the pipelines made and the strips with them.
    time(&mut kneader, &[word(99, 1.0)]);
    let mut bakes: Vec<f64> = (0..5)
        .map(|k| time(&mut kneader, &[word(k, 1.0)]))
        .collect();
    bakes.sort_by(f64::total_cmp);
    let bake = bakes[2];
    // Three words sung at 60 frames a second, each 1.5 seconds long.
    let mut frames = Vec::new();
    for f in 1..=60 {
        let p = f as f32 / 90.0;
        frames.push(time(
            &mut kneader,
            &[
                word(10, p),
                word(11, (p - 0.2).max(0.0)),
                word(12, (p - 0.4).max(0.0)),
            ],
        ));
    }
    frames.sort_by(f64::total_cmp);
    let frame = frames[frames.len() / 2];
    let worst = frames[frames.len() * 9 / 10];
    println!(
        "a word's whole push: {bake:.3} ms; a frame's steps: {frame:.4} ms (90 %: {worst:.4})"
    );
    assert!(bake < 1.0, "a word's whole push: {bake:.3} ms");
    assert!(frame < 0.05, "a frame's steps: {frame:.4} ms");
}
