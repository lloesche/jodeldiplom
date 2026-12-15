//! The window's drawing path without a window: the covers in the places
//! the screens make for them, the lanes where the screens lay them out.

use crate::common;
use crate::headless;

use std::sync::Arc;
use std::time::Instant;

use headless::Headless;
use iced::advanced::image::{Handle, Id as ImageId};
use iced::Size;
use image::{Rgb, RgbaImage};
use jodeldiplom::core::timeview::TimeView;
use jodeldiplom::core::{Screen, Side, State};
use jodeldiplom::gui::lanes::{Lanes, Metrics, Offscreen as LaneOffscreen};
use jodeldiplom::gui::widgets::cover::Covers;
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::gui::{lane_spots, look, metrics, transition};
use jodeldiplom::icon::Style;
use jodeldiplom::theme::{CLASSIC, HALLOWEEN};
use jodeldiplom::work::art::{sample_cover, Art};

/// The window's ground in `state`'s theme, where the lanes stand.
fn bg(state: &State) -> Rgb<u8> {
    Rgb(look::bytes(state.theme().ui.ground))
}

/// `words` (`0x00RRGGBB`, `width` × `height`) as an image.
fn rgb_image(words: &[u32], width: u32, height: u32) -> image::RgbImage {
    let bytes = words
        .iter()
        .flat_map(|&w| jodeldiplom::gui::pixels::unpack(w))
        .collect();
    image::RgbImage::from_raw(width, height, bytes).expect("the picture's size")
}

/// Whether two colours are within `by` of each other in every channel.
fn near(a: &[u8], b: &[u8], by: u8) -> bool {
    a.iter().zip(b).all(|(p, q)| p.abs_diff(*q) <= by)
}

/// A window of `size` at scale 1 showing `state` with `art` as the cover,
/// a frame drawn.
fn window(state: State, art: Option<image::RgbImage>, size: Size) -> Gui {
    let mut gui = Gui::headless(common::window_player("gui-window", None));
    let event = |e| Message::Event(iced::Event::Window(e), iced::window::Id::unique());
    let _ = gui.update(event(iced::window::Event::Resized(size)));
    let _ = gui.update(event(iced::window::Event::Rescaled(1.0)));
    gui.show(state);
    gui.set_art(art);
    let _ = gui.update(Message::Frame(Instant::now()));
    gui
}

/// The covers go where the screens make room for them: on the main
/// screen at the top left of the right column's place for it, a card with
/// a note on it there without art; on Now playing in the middle of the
/// window; none on the settings.
#[test]
fn the_covers_go_where_the_screens_make_room_for_them() {
    let Some(_gpu) = common::gpu() else {
        return;
    };
    let size = Size::new(1280.0, 800.0);
    let Some(mut headless) = Headless::new() else {
        return;
    };
    let state = common::playing_state(160, 42);
    let place = metrics::main(size, Side::Browser).cover.expect("a cover");
    let side = place.width.min(place.height);
    let cover = sample_cover(side as u32);
    let middle = cover.get_pixel(side as u32 / 2, side as u32 / 2).0;
    let shot = |gui: &Gui, headless: &mut Headless| {
        headless.frame(gui, size);
        headless.settled(gui, size);
        headless.screenshot(1.0)
    };
    let at = |image: &RgbaImage, x: f32, y: f32| {
        let p = image.get_pixel(x as u32, y as u32).0;
        [p[0], p[1], p[2]]
    };
    let gui = window(state.clone(), Some(sample_cover(512)), size);
    let image = shot(&gui, &mut headless);
    let (cx, cy) = (place.x + side / 2.0, place.y + side / 2.0);
    assert!(
        near(&at(&image, cx, cy), &middle, 24),
        "the right column's cover"
    );
    // Without art: the card (raised felt, its fibres and its warm light
    // round its colour, so a patch of it on average), a note in its
    // middle.
    let gui = window(state.clone(), None, size);
    let image = shot(&gui, &mut headless);
    let card = look::bytes(state.theme().ui.raised);
    let (qx, qy) = (place.x + side / 4.0, place.y + side / 4.0);
    let mut sum = [0u32; 3];
    for dy in 0..9 {
        for dx in 0..9 {
            let p = at(&image, qx + dx as f32, qy + dy as f32);
            (0..3).for_each(|c| sum[c] += u32::from(p[c]));
        }
    }
    let mean = sum.map(|s| (s / 81) as u8);
    assert!(near(&mean, &card, 30), "the card: {mean:?} {card:?}");
    // Now playing: in the middle of the window.
    let mut now = state.clone();
    now.screen = Screen::NowPlaying;
    let gui = window(now, Some(sample_cover(512)), size);
    let image = shot(&gui, &mut headless);
    let big = sample_cover(800 - 2 * 24);
    let mid = big.get_pixel(big.width() / 2, big.height() / 2).0;
    assert!(
        near(&at(&image, 640.0, 400.0), &mid, 24),
        "Now playing's cover"
    );
    // The settings: none.
    let mut settings = state;
    settings.screen = Screen::Settings;
    let gui = window(settings, Some(sample_cover(512)), size);
    let image = shot(&gui, &mut headless);
    assert!(
        !near(&at(&image, cx, cy), &middle, 24),
        "no cover on the settings"
    );
}

/// A cover drawn in its place, at scale 1 and 2, in the first frame it
/// shows (a large image too, which iced would otherwise send to the GPU in
/// the background): the art fitted into its place at the pixels it shows
/// at, its corners rounded.
#[test]
fn a_cover_is_drawn_fitted_with_its_corners_rounded() {
    let Some(_gpu) = common::gpu() else {
        return;
    };
    let Some(mut headless) = Headless::new() else {
        return;
    };
    for scale in [1.0, 2.0] {
        let size = ((1280.0 * scale) as u32, (800.0 * scale) as u32);
        let art = Art {
            id: 7,
            image: Arc::new(sample_cover(256)),
        };
        let place = ((600.0 * scale) as u32, (500.0 * scale) as u32);
        let mut covers = Covers::default();
        covers.show(Some(&art), &[place], scale);
        let window = Size::new(size.0 as f32 / scale, size.1 as f32 / scale);
        headless.draw(covers.art(0).expect("art"), window, Instant::now());
        let shot = headless.screenshot(scale);
        let side = place.0.min(place.1) as usize;
        let cover = sample_cover(side as u32);
        let at = |dx: usize, dy: usize| shot.get_pixel(dx as u32, dy as u32).0;
        let want = |dx: usize, dy: usize| cover.get_pixel(dx as u32, dy as u32).0;
        let (mid, r) = (side / 2, (10.0 * scale) as usize);
        assert!(near(&at(mid, mid), &want(mid, mid), 24), "scale {scale}");
        // The corner is cut off; a radius in along the diagonal is cover.
        assert!(!near(&at(0, 0), &want(0, 0), 40), "scale {scale}");
        assert!(near(&at(r, r), &want(r, r), 24), "scale {scale}");
        assert!(!near(&at(side - 1, 0), &want(side - 1, 0), 40));
    }
}

/// A cover's art is scaled once for its art and size: the same art at
/// the same size keeps its image, another art or size is fitted anew, and
/// no art shows nothing.
#[test]
fn a_covers_art_is_kept_by_art_id_and_size() {
    let art = Art {
        id: 5,
        image: Arc::new(sample_cover(64)),
    };
    /// The image `art` shows with in a cover in a place of `place`.
    fn image(covers: &mut Covers, art: Option<&Art>, place: (u32, u32)) -> Option<ImageId> {
        covers.show(art, &[place], 1.0);
        covers.images().next().map(Handle::id)
    }
    let mut covers = Covers::default();
    let first = image(&mut covers, Some(&art), (200, 200));
    assert!(first.is_some());
    assert_eq!(image(&mut covers, Some(&art), (200, 200)), first);
    let other = Art {
        id: 6,
        image: art.image.clone(),
    };
    let anew = image(&mut covers, Some(&other), (200, 200));
    assert!(anew.is_some() && anew != first);
    let bigger = image(&mut covers, Some(&other), (240, 240));
    assert!(bigger.is_some() && bigger != anew);
    assert_eq!(image(&mut covers, None, (240, 240)), None);
    covers.show(Some(&art), &[], 1.0);
    assert_eq!(covers.images().count(), 0);
}

/// The Transition tab's lanes kept in tiles from frame to frame, painted
/// again only where their marks changed: a run of frames (the view
/// following the playhead by fractions of a pixel and by several, back
/// after a seek, held with the playhead going across it, the cursor and a
/// selection moving, a transition's curves shown, a zoom) shows at each
/// frame the lanes of that frame painted afresh, at scale 2.
#[test]
fn transition_frames_in_a_row_are_as_drawn_afresh() {
    let (width, height, scale) = (2400, 1500, 2.0f32);
    let mut lanes = Lanes::default();
    let steps = transition_steps(Size::new(1200.0, 750.0));
    let picture = |state: &State| {
        let mut l = Lanes::default();
        lanes_picture(&mut l, state, (width, height, scale))
    };
    for (name, state) in &steps {
        let got = lanes_picture(&mut lanes, state, (width, height, scale));
        let want = picture(state);
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "{name}: {differ} pixels differ");
    }
    // The words were there to be drawn: without them the lanes differ.
    let (_, first) = &steps[0];
    let mut bare = first.clone();
    bare.karaoke.lyrics.clear();
    let differ = picture(first)
        .iter()
        .zip(&picture(&bare))
        .filter(|(a, b)| a != b)
        .count();
    assert!(differ > 500, "the words: {differ} pixels");
}

/// The lanes `state` shows at what it says is heard, framed by `lanes` for
/// the GPU or (`keep`) as the processor's pictures, in a window of
/// `(width, height, scale)` pixels.
fn frame_lanes(
    lanes: &mut Lanes,
    state: &State,
    (width, height, scale): (u32, u32, f32),
    keep: bool,
) {
    let size = Size::new(width as f32 / scale, height as f32 / scale);
    let heard = state.heard();
    lanes.show(
        lane_spots(
            state,
            (size, scale),
            Metrics::at(scale),
            heard,
            (
                None,
                &jodeldiplom::gui::Panels::of(state, (size, scale), &[]),
            ),
        ),
        scale,
        keep,
        &state.theme().ui,
    );
    lanes.frame(heard);
}

/// The lanes of `state` at what it says is heard framed by `lanes` as the
/// processor makes them from their tiles in a window of `(width, height, scale)`:
/// their picture over the window's ground.
fn lanes_picture(lanes: &mut Lanes, state: &State, window: (u32, u32, f32)) -> Vec<u32> {
    frame_lanes(lanes, state, window, true);
    lanes.picture(window.0 as usize, window.1 as usize)
}

/// The Karaoke tab's voice lane on the GPU ([`Lanes`] through
/// [`LaneOffscreen`]): each frame read back is the lane painted afresh and
/// shown by the processor, as the song goes on, tiles coming in and the
/// word heard changing; also frames that move the lane alone, between
/// frames of the rest. Into a frame that takes the bytes as they are and
/// one that encodes them as sRGB. Skipped (with a note) without a GPU.
#[test]
fn the_karaoke_lane_scrolled_by_the_gpu_is_the_lane_painted() {
    for srgb in [false, true] {
        let Some(mut gpu) = lanes_gpu(srgb) else {
            return;
        };
        let mut lanes = Lanes::default();
        let (cols, rows) = LANES_CELLS;
        let mut state = common::transition_state(cols, rows);
        state.side = jodeldiplom::core::Side::Karaoke;
        common::sung_every(&mut state, 0.5);
        // In C major: the scale's lines across the lane, the notes on them.
        for r in state.rhythm.values_mut() {
            if let jodeldiplom::core::Rhythm::Ready(x) = r {
                let mut keyed = (**x).clone();
                let mut a = (*keyed.analysis).clone();
                a.key = Some(jodel_rhythm::key::Key::on(0, false));
                keyed.analysis = std::sync::Arc::new(a);
                *r = jodeldiplom::core::Rhythm::Ready(std::sync::Arc::new(keyed));
            }
        }
        for (i, &time) in [30.0, 30.4, 31.7, 36.0, 52.3, 52.31, 75.0]
            .iter()
            .enumerate()
        {
            let name = format!("frame {i}");
            same_through_gpu(&mut gpu, &mut lanes, &mut state, time, &name);
        }
    }
}

/// The Transition tab's lanes on the GPU (the playing track's bar numbers
/// and lanes following the playhead, the words on the voice's; the next
/// track's, the overviews): each frame read back is the lanes painted
/// afresh and shown by the processor, across bars (the cursor going
/// along), with a cue set and a transition's curves shown while it
/// follows. Into both kinds of frame; skipped without a GPU. The tiles of
/// the lanes gone are let go of.
#[test]
fn the_transition_lanes_scrolled_by_the_gpu_are_the_lanes_painted() {
    use jodeldiplom::core::keymap::Op;
    use jodeldiplom::core::{update, Action};
    for srgb in [false, true] {
        let Some(mut gpu) = lanes_gpu(srgb) else {
            return;
        };
        let mut lanes = Lanes::default();
        let (cols, rows) = LANES_CELLS;
        let mut state = common::transition_state(cols, rows);
        sung(&mut state);
        let mut step = |state: &mut State, time: f64, name: &str| {
            same_through_gpu(&mut gpu, &mut lanes, state, time, name);
        };
        for (i, &time) in [30.0, 30.2, 31.1, 33.9, 34.0, 41.5].iter().enumerate() {
            step(&mut state, time, &format!("following, {i}"));
        }
        update(&mut state, Action::Op(Op::Accept));
        step(&mut state, 42.0, "a cue set");
        update(&mut state, Action::Op(Op::TransitionPreset));
        step(&mut state, 42.3, "a transition's curves");
        step(&mut state, 47.0, "later");
        assert!(lanes.following(), "the playing track follows");
        assert!(gpu.held() >= 10, "{} lanes held", gpu.held());
        // The browser: no lanes, and none held once a frame went by.
        state.side = jodeldiplom::core::Side::Browser;
        let (width, height) = LANES_SIZE;
        frame_lanes(&mut lanes, &state, (width, height, 2.0), false);
        gpu.show(&lanes, width, height).unwrap();
        assert_eq!(gpu.held(), 0, "the lanes' tiles let go of");
    }
}

struct HeldLanes {
    gpu: LaneOffscreen,
    _turn: common::Turn,
}

impl std::ops::Deref for HeldLanes {
    type Target = LaneOffscreen;

    fn deref(&self) -> &Self::Target {
        &self.gpu
    }
}

impl std::ops::DerefMut for HeldLanes {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.gpu
    }
}

fn lanes_gpu(srgb: bool) -> Option<HeldLanes> {
    let turn = jodel_testkit::gpu_turn();
    match LaneOffscreen::new(srgb) {
        Ok(gpu) => Some(HeldLanes { gpu, _turn: turn }),
        Err(e) => {
            drop(turn);
            jodel_testkit::needs::no_gpu(e);
            None
        }
    }
}

/// The lanes' window, in pixels at scale 2.
const LANES_SIZE: (u32, u32) = (2411, 1507);

/// The old cells that window's state is fitted to (8 × 19 points each).
const LANES_CELLS: (u16, u16) = (150, 39);

/// `state` near `time` shown by `lanes` on the GPU, and by lanes made
/// afresh on the processor: the same pixels but at the cards' rounded
/// corners (blended apart). The lanes are moved alone first (frames
/// between frames of the rest), then to where those following the
/// playhead stand on a whole column; every frame goes over, as the
/// window's do.
fn same_through_gpu(
    gpu: &mut LaneOffscreen,
    lanes: &mut Lanes,
    state: &mut State,
    time: f64,
    name: &str,
) {
    let (width, height) = LANES_SIZE;
    let at = |state: &mut State, seconds: f64| {
        state.playing.position = seconds;
        state.drawn_heard = Some(seconds);
    };
    let mut heard = time;
    at(state, heard);
    let window = (width, height, 2.0);
    frame_lanes(lanes, state, window, false);
    for _ in 0..3 {
        lanes.frame(heard);
        gpu.show(lanes, width, height).unwrap();
        // Back to a whole column of the lanes that follow.
        let following = lanes.stands().iter().find(|s| s.1 > 0.0);
        heard -= following.map_or(0.0, |&(_, frac, px)| f64::from(frac) * px);
    }
    at(state, heard);
    frame_lanes(lanes, state, window, false);
    assert!(
        lanes.stands().iter().all(|s| s.1 == 0.0),
        "{name}: not on a whole column: {:?}",
        lanes.stands()
    );
    let got = gpu.show(lanes, width, height).unwrap();
    let want = lanes_picture(&mut Lanes::default(), state, window);
    let radius = (2.0 * jodeldiplom::gui::look::radius::PANEL).ceil() as usize;
    let corner = |x: usize, y: usize| {
        lanes.places().iter().any(|&(x0, y0, w, h)| {
            let near = |v: usize, from: usize, len: usize| {
                v >= from && v < from + len && (v < from + radius || v >= from + len - radius)
            };
            near(x, x0, w) && near(y, y0, h)
        })
    };
    let mut differ = 0;
    for (n, (a, b)) in got.iter().zip(&want).enumerate() {
        let (x, y) = (n % width as usize, n / width as usize);
        if a != b && !corner(x, y) {
            if differ < 5 {
                eprintln!("{name}: ({x}, {y}) {a:06x} against {b:06x}");
            }
            differ += 1;
        }
    }
    assert_eq!(
        differ, 0,
        "{name} at {heard:.3} s on {}: {differ} pixels differ",
        gpu.name
    );
}

/// The Transition tab for a run of frames: the view following the playhead by
/// fractions of a pixel and by several, back after a seek, held with the
/// playhead going across it, the cursor and a selection moving, a
/// transition's curves shown, a zoom.
fn transition_steps(size: Size) -> Vec<(String, State)> {
    use jodeldiplom::core::keymap::Op;
    use jodeldiplom::core::{update, Action};
    let cells = |points: f32, cell: f32| (points / cell) as u16;
    let mut state = common::transition_state(cells(size.width, 8.0), cells(size.height, 19.0));
    sung(&mut state);
    let at = |state: &mut State, seconds: f64| {
        state.playing.position = seconds;
        state.drawn_heard = Some(seconds);
    };
    let op = |state: &mut State, op: Op| {
        update(state, Action::Op(op));
    };
    let mut steps: Vec<(String, State)> = Vec::new();
    for i in 0..10 {
        at(&mut state, 30.0 + 0.003 * f64::from(i));
        steps.push((format!("following, {i} small steps"), state.clone()));
    }
    for i in 0..6 {
        at(&mut state, 30.1 + 0.37 * f64::from(i));
        steps.push((format!("following, {i} larger steps"), state.clone()));
    }
    at(&mut state, 12.0);
    steps.push(("back after a seek".into(), state.clone()));
    op(&mut state, Op::TransitionBarForward);
    steps.push(("the cursor moved: the view held".into(), state.clone()));
    for i in 0..6 {
        at(&mut state, 12.0 + 0.11 * f64::from(i));
        steps.push((format!("held, the playhead on {i}"), state.clone()));
    }
    op(&mut state, Op::TransitionSelectForward);
    op(&mut state, Op::TransitionSelectForward);
    steps.push(("a selection".into(), state.clone()));
    op(&mut state, Op::TransitionPreset);
    steps.push(("a transition's curves".into(), state.clone()));
    op(&mut state, Op::Follow);
    at(&mut state, 12.9);
    steps.push(("following again".into(), state.clone()));
    op(&mut state, Op::TransitionZoomOut);
    steps.push(("zoomed out".into(), state.clone()));
    at(&mut state, 13.4);
    steps.push(("zoomed out, later".into(), state.clone()));
    steps
}

/// Words timed on the playing and the next track, every 0.45 s from 5 s to
/// 60 s, every other one with its letters' times: on the voice's lane in
/// every Transition frame, the one heard changing as the playhead goes.
fn sung(state: &mut State) {
    use jodel_lyrics::{Line, Lyrics, Source, Timing, Word};
    use jodeldiplom::core::karaoke::SongLyrics;
    let texts = ["Mister", "rock", "and", "roll,", "take", "me", "home"];
    let words: Vec<Word> = (0..122)
        .map(|k| {
            let start = 5.0 + 0.45 * f64::from(k);
            let text = texts[k as usize % texts.len()];
            let n = text.chars().count();
            Word {
                start: Some(start),
                end: Some(start + 0.3),
                letters: if k % 2 == 0 {
                    (0..n)
                        .map(|i| (0.3 * (i * i) as f32) / (n * n) as f32)
                        .collect()
                } else {
                    Vec::new()
                },
                ..Word::new(text)
            }
        })
        .collect();
    let lyrics = Arc::new(Lyrics {
        lines: words
            .chunks(7)
            .map(|w| Line {
                words: w.to_vec(),
                ..Line::default()
            })
            .collect(),
        source: Source::Unknown,
        timing: Timing {
            detail: jodel_lyrics::Detail::Words,
            origin: jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:test", 2)),
            fit: None,
        },
    });
    for index in [1, 2] {
        let path = state.queue.paths[index].clone();
        state.karaoke.lyrics.insert(
            path,
            SongLyrics::Found {
                lyrics: Arc::clone(&lyrics),
                shown: Arc::clone(&lyrics),
                found: None,
            },
        );
    }
}

/// The lanes' cells at twice the scale are about twice as large.
#[test]
fn hidpi_doubles_the_cells() {
    let (a, b) = (Metrics::at(1.0).cell, Metrics::at(2.0).cell);
    assert!(b.0 >= 2 * a.0 - 1 && b.0 <= 2 * a.0 + 1, "{a:?} {b:?}");
    assert!(b.1 >= 2 * a.1 - 1 && b.1 <= 2 * a.1 + 1, "{a:?} {b:?}");
}

/// The icon file built into the window player is the one the code draws
/// (rewrite it with `cargo run -p jodeldiplom --example icon`), and is a
/// well-formed icon with every size.
#[test]
fn the_icon_file_matches_the_drawing() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/jodeldiplom.ico");
    let file = std::fs::read(&path).unwrap();
    assert!(
        file == jodeldiplom::icon::ico(),
        "assets/jodeldiplom.ico is stale: run cargo run -p jodeldiplom --example icon"
    );
    assert_eq!(&file[..4], &[0, 0, 1, 0]);
    let count = u16::from_le_bytes([file[4], file[5]]) as usize;
    assert_eq!(count, jodeldiplom::icon::ICO_SIZES.len());
    for (i, size) in jodeldiplom::icon::ICO_SIZES.iter().enumerate() {
        let entry = &file[6 + 16 * i..6 + 16 * (i + 1)];
        let side = if *size >= 256 { 0 } else { *size as u8 };
        assert_eq!((entry[0], entry[1]), (side, side));
        let bytes = u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
        let offset = u32::from_le_bytes(entry[12..16].try_into().unwrap()) as usize;
        assert!(offset + bytes <= file.len());
    }
    // Transparent corners, an opaque middle.
    let rgba = jodeldiplom::icon::rgba(Style::Windows, 32);
    assert_eq!(rgba[3], 0);
    assert_eq!(rgba[((16 * 32 + 16) * 4 + 3) as usize], 255);
}

/// The macOS icon file is the one the code draws, a well-formed `icns`
/// whose entries are PNGs of their sizes; the macOS style leaves Apple's
/// margin around the square (with a faint shadow under it).
#[test]
fn the_macos_icon_file_matches_the_drawing() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/jodeldiplom.icns");
    let file = std::fs::read(&path).unwrap();
    assert!(
        file == jodeldiplom::icon::icns(),
        "assets/jodeldiplom.icns is stale: run cargo run -p jodeldiplom --example icon"
    );
    assert_eq!(&file[..4], b"icns");
    assert_eq!(
        u32::from_be_bytes(file[4..8].try_into().unwrap()) as usize,
        file.len()
    );
    let mut at = 8;
    for (kind, size) in jodeldiplom::icon::ICNS_ENTRIES {
        assert_eq!(&file[at..at + 4], kind);
        let len = u32::from_be_bytes(file[at + 4..at + 8].try_into().unwrap()) as usize;
        let png = image::load_from_memory(&file[at + 8..at + len]).unwrap();
        assert_eq!((png.width(), png.height()), (size, size), "{kind:?}");
        at += len;
    }
    assert_eq!(at, file.len());
    let size = 128;
    let rgba = jodeldiplom::icon::rgba(Style::MacOs, size);
    let alpha = |x: u32, y: u32| rgba[((y * size + x) * 4 + 3) as usize];
    // The margin is clear at the top and the sides, the middle opaque.
    assert_eq!(alpha(size / 2, 2), 0);
    assert_eq!(alpha(2, size / 2), 0);
    assert_eq!(alpha(size / 2, size / 2), 255);
    // A little shadow below the square.
    let below = alpha(size / 2, size - 11);
    assert!(below > 0 && below < 128, "{below}");
}

/// The Transition tab as the window lays it out in a window of `size`
/// at a scale of 1 (its points the pixels).
fn transition_plan(state: &State, size: Size) -> transition::Plan {
    let room = transition::Room::of(state, size, 1.0).expect("the Transition tab");
    transition::plan(state, &room)
}

/// `rect`'s pixels at a scale of 1.
fn pixels_of(rect: iced::Rectangle) -> (u32, u32, u32, u32) {
    let px = |v: f32| v.round() as u32;
    (px(rect.x), px(rect.y), px(rect.width), px(rect.height))
}

/// A window of 1600 × 1000 at scale 1, and the Transition tab's state
/// fitted to it.
fn transition_window() -> (Size, State) {
    let size = Size::new(1600.0, 1000.0);
    (size, common::transition_state(200, 52))
}

/// The menus wear the theme in force: the window's felt ground, drawn
/// headless, is Halloween's in Halloween and Classic's in Classic.
#[test]
fn the_menus_wear_the_theme_in_force() {
    let Some(_gpu) = common::gpu() else {
        return;
    };
    let _theme = common::theme_guard();
    let size = Size::new(1280.0, 800.0);
    let Some(mut headless) = Headless::new() else {
        return;
    };
    let mut state = common::playing_state(160, 42);
    // Beside the cover's column, where only the ground shows.
    let (x, y) = (size.width - 4.0, size.height / 2.0);
    for theme in [&CLASSIC, &HALLOWEEN] {
        state.config.karaoke_theme = theme;
        let gui = window(state.clone(), None, size);
        headless.frame(&gui, size);
        let shot = headless.screenshot(1.0);
        // The felt's fibres apart, on the whole the dress's ground.
        let mut sum = [0u32; 3];
        for (dx, dy) in (0..4).flat_map(|dx| (0..32).map(move |dy| (dx, dy))) {
            let p = shot.get_pixel(x as u32 - dx, y as u32 + dy).0;
            for c in 0..3 {
                sum[c] += u32::from(p[c]);
            }
        }
        let p = sum.map(|s| (s / 128) as u8);
        // Its felt in a warm light: about its dress's ground, and nearer it
        // than the other theme's.
        let ground = look::bytes(theme.ui.ground);
        let other = look::bytes(if theme.name == CLASSIC.name {
            HALLOWEEN.ui.ground
        } else {
            CLASSIC.ui.ground
        });
        let far = |g: [u8; 3]| (0..3).map(|c| p[c].abs_diff(g[c]) as u32).sum::<u32>();
        assert!(
            near(&p, &ground, 12) && far(ground) < far(other),
            "{}: {p:?} against {ground:?}",
            theme.name
        );
    }
    assert_ne!(CLASSIC.ui.ground, HALLOWEEN.ui.ground);
}

/// What a canvas keeps between frames is drawn again in a theme changed
/// within one widget tree: the Mixer tab's faders (their scales) and the
/// main screen's spectrum (its grid), shown in Classic and then in
/// Halloween on the same window, are drawn there as a window that showed
/// Halloween from the start draws them, and not as they were.
#[test]
fn the_canvases_repaint_when_the_theme_changes() {
    let Some(_gpu) = common::gpu() else {
        return;
    };
    let _theme = common::theme_guard();
    let size = Size::new(1280.0, 800.0);
    for side in [Side::Mixer, Side::Browser] {
        let m = metrics::main(size, side);
        // The canvases' part of the window: the Mixer tab's faders (the
        // strips below their heads and above their buttons, whose words
        // say what the app is doing), or the spectrum over the bottom bar.
        let part = match side {
            Side::Mixer => iced::Rectangle {
                y: m.pane.y + 150.0,
                height: m.pane.height - 260.0,
                ..m.pane
            },
            _ => iced::Rectangle::new(
                iced::Point::new(
                    0.0,
                    size.height - metrics::EDGE - metrics::band(size.height) - m.spectrum,
                ),
                Size::new(size.width, m.spectrum),
            ),
        };
        let (x, y, w, h) = pixels_of(part);
        assert!(w > 100 && h > 100, "{side:?}: {part:?}");
        let pixels = move || (y..y + h).flat_map(move |yy| (x..x + w).map(move |xx| (xx, yy)));
        let differ = |a: &RgbaImage, b: &RgbaImage| {
            pixels()
                .filter(|&(xx, yy)| {
                    let (p, q) = (a.get_pixel(xx, yy).0, b.get_pixel(xx, yy).0);
                    p.iter().zip(q).any(|(&u, v)| u.abs_diff(v) > 1)
                })
                .count()
        };
        // Frames drawn until the part shows what it draws (the spectrum's
        // grid comes once the player has heard its rate; the felt's fibres
        // are not drawing), then settled: a part that has not drawn in 5 s
        // fails the test.
        let shot = |gui: &mut Gui, headless: &mut Headless, ground: [u8; 3]| {
            let until = Instant::now() + std::time::Duration::from_secs(5);
            loop {
                let _ = gui.update(Message::Frame(Instant::now()));
                headless.frame(gui, size);
                headless.settled(gui, size);
                let image = headless.screenshot(1.0);
                let drawn = pixels()
                    .filter(|&(xx, yy)| !near(&image.get_pixel(xx, yy).0[..3], &ground, 8))
                    .count();
                if drawn > 2_000 {
                    return image;
                }
                assert!(
                    Instant::now() < until,
                    "{side:?}: the canvases drew {drawn} pixels in 5 s"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        let ground = |t: &jodeldiplom::theme::Theme| look::bytes(t.ui.ground);
        let mut state = common::playing_state(160, 42);
        state.side = side;
        let Some(mut headless) = Headless::new() else {
            return;
        };
        let mut gui = window(state.clone(), None, size);
        let classic = shot(&mut gui, &mut headless, ground(&CLASSIC));
        state.config.karaoke_theme = &HALLOWEEN;
        gui.show(state.clone());
        let _ = gui.update(Message::Frame(Instant::now()));
        headless.frame(&gui, size);
        headless.settled(&gui, size);
        let switched = headless.screenshot(1.0);
        let fresh = shot(
            &mut window(state, None, size),
            &mut Headless::new().expect("a GPU, as before"),
            ground(&HALLOWEEN),
        );
        assert_eq!(differ(&switched, &fresh), 0, "{side:?}: as drawn afresh");
        assert!(
            differ(&switched, &classic) > 10_000,
            "{side:?}: still Classic"
        );
    }
}

/// The lanes wear the theme in force: in Halloween the playhead the
/// processor draws over them ([`Lanes::head`], the window's quad) is
/// Halloween's accent, as [`Lanes::picture`] has it, the cards its raised
/// felt; a theme changed paints them afresh.
#[test]
fn the_lanes_wear_the_theme_in_force() {
    let (size, mut state) = transition_window();
    state.drawn_heard = Some(30.0);
    let tab = transition_plan(&state, size);
    let (x, y, w, h) = pixels_of(tab.blocks[0].lanes[1].rect);
    let mut lanes = Lanes::default();
    for theme in [&CLASSIC, &HALLOWEEN, &CLASSIC] {
        state.config.karaoke_theme = theme;
        let picture = lanes_picture(&mut lanes, &state, (1600, 1000, 1.0));
        let image = rgb_image(&picture, 1600, 1000);
        let accent = look::bytes(theme.ui.accent);
        assert_eq!(lanes.head(), accent, "{}", theme.name);
        // The playhead: a column of the lane all in the accent.
        let head = (x..x + w).find(|&xx| (y..y + h).all(|yy| image.get_pixel(xx, yy).0 == accent));
        assert!(head.is_some(), "{}: no playhead in its accent", theme.name);
        let card = Rgb(look::bytes(theme.ui.raised));
        let on_card = (y..y + h)
            .flat_map(|yy| (x..x + w).map(move |xx| (xx, yy)))
            .filter(|&(xx, yy)| *image.get_pixel(xx, yy) == card)
            .count();
        assert!(
            on_card > 1000,
            "{}: {on_card} pixels of its card",
            theme.name
        );
        // The same as lanes painted afresh in it.
        let fresh = lanes_picture(&mut Lanes::default(), &state, (1600, 1000, 1.0));
        assert!(picture == fresh, "{}: not painted afresh", theme.name);
    }
}

/// The Transition tab's lanes are the window's, where the tab leaves room
/// for them: each painted there.
#[test]
fn the_transition_lanes_are_painted_in_pixels() {
    let (size, mut state) = transition_window();
    state.drawn_heard = Some(0.0);
    let picture = lanes_picture(&mut Lanes::default(), &state, (1600, 1000, 1.0));
    let image = rgb_image(&picture, 1600, 1000);
    let tab = transition_plan(&state, size);
    assert_eq!(tab.blocks.len(), 2);
    assert_eq!(metrics::main(size, Side::Transition).spectrum, 0.0);
    // The vocals of the playing track come in at 60 s: before, nothing is
    // painted in their lane but its card; the drums lane is busy.
    let card = Rgb(look::bytes(state.theme().ui.raised));
    let lane_pixels = |i: usize| {
        let (x, y, w, h) = pixels_of(tab.blocks[0].lanes[i].rect);
        let mut lit = 0;
        for yy in y + 10..y + h - 10 {
            for xx in x + 10..x + w - 10 {
                if *image.get_pixel(xx, yy) != card {
                    lit += 1;
                }
            }
        }
        lit
    };
    assert!(lane_pixels(1) > 1000, "drums {}", lane_pixels(1));
    // The vocals lane, from 0 s with the playhead at 0: bar lines only.
    assert!(
        lane_pixels(4) < lane_pixels(1) / 4,
        "vocals {}",
        lane_pixels(4)
    );
}

#[test]
fn the_bar_numbers_start_at_their_bars_to_the_pixel() {
    use jodeldiplom::core::lanes::{self, Block};
    use jodeldiplom::core::transition::viewport;
    let (size, mut state) = transition_window();
    // A view that starts between cells.
    state.transition.now.path = lanes::path(&state, Block::Now).cloned();
    state.transition.now.view = TimeView::held(10.123);
    state.drawn_heard = Some(0.0);
    let picture = lanes_picture(&mut Lanes::default(), &state, (1600, 1000, 1.0));
    let image = rgb_image(&picture, 1600, 1000);
    let ruler = transition_plan(&state, size).blocks[0].ruler.unwrap();
    let (x0, y0, w, h) = pixels_of(ruler);
    let (start, end) = viewport::window(&state, Block::Now, state.heard());
    let a = lanes::rhythmed(&state, Block::Now)
        .unwrap()
        .analysis
        .clone();
    let cw = Metrics::at(1.0).cell.0 as u32;
    // On the panel's ground.
    let ground = Rgb(look::bytes(state.theme().ui.panel));
    let ink = |x: u32| (y0..y0 + h).any(|y| *image.get_pixel(x, y) != ground);
    let mut checked = 0;
    for &d in &a.downbeats {
        let t = a.beats[d];
        if t <= start || t >= end {
            continue;
        }
        let x = x0 + ((t - start) / (end - start) * f64::from(w)).floor() as u32;
        if x + 2 * cw >= x0 + w {
            continue;
        }
        // Ink within its first cell, none in the few pixels before it.
        assert!((x..x + cw).any(ink), "bar at {t} s (x {x})");
        assert!(!(x - 3..x - 1).any(ink), "bar at {t} s (x {x}) starts late");
        checked += 1;
    }
    assert!(checked >= 8, "{checked}");
}

#[test]
fn after_a_track_change_the_next_block_is_blank_until_its_analysis_is_in() {
    use jodeldiplom::core::{update, Action};
    let (size, mut state) = transition_window();
    // The next track starts; the one after it is not analysed yet.
    let track = state.playing.track.clone().unwrap();
    update(
        &mut state,
        Action::Engine(jodel_playback::Event::TrackStarted(Box::new(
            jodel_playback::TrackStart {
                index: 2,
                head: 0,
                info: track.info.clone(),
                route: track.route.clone(),
                output: track.output,
                device: "DAC".into(),
                output_frame: 0,
                from_frame: 0,
            },
        ))),
    );
    state.drawn_heard = Some(0.0);
    let picture = lanes_picture(&mut Lanes::default(), &state, (1600, 1000, 1.0));
    let image = rgb_image(&picture, 1600, 1000);
    let tab = transition_plan(&state, size);
    assert_eq!(tab.blocks.len(), 2);
    for lane in &tab.blocks[1].lanes {
        let (x, y, w, h) = pixels_of(lane.rect);
        let lit = (y..y + h)
            .flat_map(|yy| (x..x + w).map(move |xx| (xx, yy)))
            .filter(|&(xx, yy)| *image.get_pixel(xx, yy) != bg(&state))
            .count();
        assert_eq!(lit, 0, "the next block's lanes show nothing yet");
    }
}

/// Karaoke mode's stage on the GPU: a word ahead of the playhead shows as
/// its string of unsung dough, one counted with the pushed dough along
/// it, the singer's bead at the playhead, over its ground (black,
/// without a backdrop). Skipped (with a note)
/// without a GPU.
#[test]
fn the_stage_draws_the_lane_over_its_ground() {
    use jodeldiplom::core::singing::Singing;
    use jodeldiplom::gui::stage::{Lane, Song, Stage};
    use jodeldiplom::view::karaoke::KaraokePicture;
    let Some(mut gpu) = common::offscreen(false) else {
        return;
    };
    // "la la", a second each, on C4 then G4.
    let word = |text: &str, s: f64| jodel_lyrics::Word {
        start: Some(s),
        end: Some(s + 1.0),
        confidence: 0.9,
        ..jodel_lyrics::Word::new(text)
    };
    let line = jodel_lyrics::Line {
        words: vec![word("la", 0.0), word("lo", 1.0)],
        ..jodel_lyrics::Line::default()
    };
    let lyrics = Arc::new(jodel_lyrics::Lyrics {
        lines: vec![line],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    });
    let mut melody = jodel_rhythm::waveform::Melody {
        cents: vec![0; 300],
        sure: vec![0; 300],
    };
    for i in 0..200 {
        melody.cents[i] = if i < 100 { 6000 } else { 6700 };
        melody.sure[i] = 255;
    }
    let mut singing = Singing::default();
    singing.prepare(
        std::path::Path::new("a"),
        &lyrics,
        &jodeldiplom::core::singing::melodic(&melody),
    );
    // Sung on the note for its first 0.2 s (it counts: "la" swept full),
    // then heard up to 0.5 s.
    for i in 0..=50 {
        singing.hear(f64::from(i) / 100.0, (i <= 20).then_some(6000.0));
    }
    let (w, h) = (800u32, 450u32);
    let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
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
    let now = 0.55;
    let area = (0.0, 0.0, w as f32, h as f32);
    let mut stage = Stage::default();
    let frame = stage.frame(&song, &picture, area, now, 1.0 / 60.0);
    gpu.set_stage(Some(&frame), w, h);
    let shown = gpu.show_frame(w, h).expect("a frame");
    let at = |x: f32, y: f32| shown[y as usize * w as usize + x as usize];
    let rgb = |c: u32| ((c >> 16) & 255, (c >> 8) & 255, c & 255);
    let lane = Lane::new(area, now);
    // Note `k`'s height on the lane (its section's scale).
    let height = |k: usize, cents: f64| singing.notes.lane_height(0, k, cents).expect("a note");
    // "lo" ahead: its string of the unsung dough, Classic's yellow.
    let (r, g, b) = rgb(at(lane.x(1.5), lane.y(height(1, 6700.0)) + 2.0));
    assert!(
        r > 180 && g > 150 && b < r - 40,
        "the string ahead: {r} {g} {b}"
    );
    // "la" counted: the pushed dough (lavender) along it.
    let (r, g, b) = rgb(at(lane.x(0.3), lane.y(height(0, 6000.0)) + 4.0));
    assert!(b > g + 15, "the push: {r} {g} {b}");
    // Nothing far above the lane.
    assert_eq!(at(w as f32 / 2.0, 2.0), 0);
}

/// Every way out of the player, in Karaoke mode's full screen too (the
/// quit key, Q and ctrl+c as `Op::Quit`; the close button and Alt+F4 as the
/// window's close request), ends through the one exit: the window is
/// hidden first and the app kept until it is, then the player ends.
#[test]
fn every_way_out_hides_the_window_first_in_karaoke_mode_too() {
    use jodeldiplom::core::keymap::Op;
    use jodeldiplom::core::Action;
    let routes = || {
        [
            ("the quit key", Message::Act(Action::Op(Op::Quit))),
            (
                "the close request",
                Message::Event(
                    iced::Event::Window(iced::window::Event::CloseRequested),
                    iced::window::Id::unique(),
                ),
            ),
        ]
    };
    for screen in [Screen::Main, Screen::Karaoke] {
        for (route, message) in routes() {
            let mut state = common::transition_state(200, 52);
            state.screen = screen.clone();
            let mut gui = window(state, None, Size::new(1280.0, 720.0));
            let _ = gui.update(Message::Frame(Instant::now()));
            let _ = gui.update(message);
            assert!(gui.leaving(), "{route} on {screen:?}: not leaving");
            assert!(
                gui.app().is_some(),
                "{route} on {screen:?}: ended before the window hid"
            );
            let _ = gui.update(Message::Hidden);
            assert!(
                gui.app().is_none(),
                "{route} on {screen:?}: not ended once hidden"
            );
        }
    }
}
