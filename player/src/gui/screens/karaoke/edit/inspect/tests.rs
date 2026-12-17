//! Inspect's tests: the transcripts' boxes, the gestures over the
//! waveform and the rows, the one time map, the room kept under them and
//! the guides at a pill held.

use super::*;
use crate::core::karaoke::SongLyrics;
use crate::core::{update, Screen};
use iced::mouse::ScrollDelta;
use iced::{mouse, Point};
use std::sync::{Arc, OnceLock};

/// Whether iced's headless renderer, which its simulator draws and lays
/// text out with, can be had on this machine's GPU (none: the test skips,
/// or fails where `JODEL_REQUIRE_GPU=1` asks for one).
fn simulated() -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    let found = *FOUND.get_or_init(|| {
        use iced_test::core::renderer::{self, Headless};
        let settings = crate::gui::iced_settings();
        let made = pollster::block_on(<iced::Renderer as Headless>::new(
            renderer::Settings {
                font: settings.font,
                text_size: settings.text_size,
                line_height: settings.line_height,
                metrics_hinting: settings.metrics_hinting,
            },
            std::env::var("ICED_TEST_BACKEND").ok().as_deref(),
        ));
        made.is_some()
    });
    if !found {
        jodel_testkit::needs::no_gpu("no headless renderer for iced's simulator");
    }
    found
}

#[test]
fn transcript_boxes_clip_at_the_viewport_and_hover_shows_the_whole_clip() {
    if !simulated() {
        return;
    }
    use edit::inspect::Mark;
    let mark = |start, end, s: &str| Mark {
        start,
        end,
        text: s.into(),
        strength: 1.,
    };
    let track = Track {
        kind: TrackKind::Windows,
        spectrum: None,
        marks: Arc::new(vec![
            mark(0., 3., "first observation across the left edge"),
            mark(1.5, 4.5, "second observation continuing off screen"),
        ]),
    };
    // 1 s to 2.5 s across 300 points.
    let lane = crate::gui::stage::SongMap {
        map: crate::gui::stage::LaneMap::steady(200.),
        head: 0.,
        dir: 1.,
    };
    let zoom = crate::gui::stage::Zoom {
        by: 1.,
        held: Some(1.),
    };
    let axis = Axis::of(&lane, zoom, 0.);
    let boxes: Vec<_> = clip_boxes(&track, &axis, (0., 300.)).collect();
    assert_eq!((boxes[0].0, boxes[0].1), (0., 100.));
    assert_eq!((boxes[1].0, boxes[1].1), (100., 200.));
    let layout = RowsShown {
        step: 24.,
        rows: vec![track],
        more: false,
        height: 24.,
    };
    let mut sim = iced_test::simulator::Simulator::with_size(
        crate::gui::iced_settings(),
        Size::new(600., 300.),
        transcripts(&layout, &axis, (0., 300.)),
    );
    for (x, tip) in [
        (50., "0.00–3.00 s\nfirst observation across the left edge"),
        (
            150.,
            "1.50–4.50 s\nsecond observation continuing off screen",
        ),
    ] {
        let position = Point::new(x, 12.);
        sim.point_at(position);
        sim.simulate([iced::Event::Mouse(mouse::Event::CursorMoved { position })]);
        sim.draw(&iced::Theme::Dark);
        assert!(sim.find(tip).is_ok(), "{tip}");
    }
}

/// Karaoke mode on one song, "hello" at 1 s, Edit Mode on and in.
fn editing() -> State {
    let mut s = State::new("/m".into(), Default::default());
    s.screen = Screen::Karaoke;
    s.queue.paths.push("/m/song.flac".into());
    let l = Arc::new(jodel_lyrics::Lyrics::parse(
        "[00:01.00]<00:01.00>hello<00:01.50>",
        jodel_lyrics::Source::Unknown,
    ));
    s.karaoke.lyrics.insert(
        s.queue.paths[0].clone(),
        SongLyrics::Found {
            lyrics: l.clone(),
            shown: l.clone(),
            found: Some(l),
        },
    );
    update(&mut s, Action::Op(Op::KaraokeEdit));
    update(&mut s, Action::Tick(edit::SLIDE_MS));
    s
}

/// Edit Mode's time map in a window of `size` for `s`, `heard` seconds in:
/// a song with nothing dense.
fn axis(s: &State, size: Size, heard: f64) -> Axis {
    axis_at(s, (size, 1.), heard)
}

/// Edit Mode's time map in a window of `size` points at `scale` pixels a
/// point for `s`, `heard` seconds in, in its points: a song with nothing
/// dense, its lane as the stage lays it in the window's pixels.
fn axis_at(s: &State, (size, scale): (Size, f32), heard: f64) -> Axis {
    let lane = crate::gui::stage::SongMap::usual((size.width * scale, size.height * scale));
    let zoom = edit::edit_mode(s).unwrap().inspector.lane_zoom();
    Axis::of(&lane, zoom, heard).in_units(scale)
}

/// Every Inspect row of `s`.
fn rows(s: &State) -> Vec<Track> {
    crate::view::karaoke::inspect::rows(s)
}

/// Where everything of `s` lies in a window of `size` at `scale`, by the
/// stage's lane laid there.
fn laid(s: &State, (size, scale): (Size, f32)) -> Panels {
    Panels::of(s, (size, scale), &rows(s))
}

/// The messages a press of `button` (or a turn of the wheel) at `(500, y)`
/// on Inspect's panel sends, in a window of `size` at `scale`.
fn sent(s: &State, (size, scale): (Size, f32), y: f32, event: mouse::Event) -> Vec<Message> {
    let panels = laid(s, (size, scale));
    let axis = axis_at(s, (size, scale), s.heard());
    let mut sim = iced_test::simulator::Simulator::with_size(
        crate::gui::iced_settings(),
        size,
        panel(s, (&panels, size.width), &rows(s), (axis, None)).unwrap(),
    );
    sim.point_at(Point::new(500., y));
    sim.simulate([iced::Event::Mouse(event)]);
    sim.into_messages().collect()
}

#[test]
fn wheel_targets_only_the_waveform_and_rows() {
    if !simulated() {
        return;
    }
    let mut s = editing();
    let size = Size::new(1280., 800.);
    let view = |s: &State| axis(s, size, 29.6).grid((100., 1000.));
    let initial = view(&s);
    let send = |s: &mut State, a| update(s, Action::KaraokeEdit(EditAct::Inspect(a)));
    send(&mut s, Act::Zoom(8.));
    let zoomed = axis(&s, size, 29.6);
    let focus = zoomed.focus();
    send(&mut s, Act::PanStart);
    // Dragged 200 points left: the time 200 points right of the head
    // held there.
    let to = zoomed.time(zoomed.head() + 200.);
    send(&mut s, Act::PanTo(to));
    send(&mut s, Act::PanEnd);
    let held = view(&s);
    assert!(((held.1 - held.0) * 2. - (initial.1 - initial.0)).abs() < 1e-6);
    assert!((edit::edit_mode(&s).unwrap().inspector.lane_zoom().focus(0.) - to).abs() < 1e-9);
    assert!(to > focus);
    send(&mut s, Act::Toggle);
    assert_eq!(held, view(&s));
    for scale in [1., 1.5] {
        let at = (size, scale);
        let p = laid(&s, at);
        let o = p.open.as_ref().expect("Inspect open");
        assert!(!o.shown.rows.is_empty());
        let (top, h) = p.wave;
        for (y, zooms, pans) in [
            (top + h / 2., true, true),
            (o.rows_y + 5., true, true),
            (o.tools_y + 5., false, false),
            (700., false, false),
        ] {
            let wheel = mouse::Event::WheelScrolled {
                delta: ScrollDelta::Pixels { x: 0., y: 10. },
            };
            let zoomed = sent(&s, at, y, wheel).into_iter().any(|m| {
                matches!(
                    m,
                    Message::Act(Action::KaraokeEdit(EditAct::Inspect(Act::Zoom(0.5))))
                )
            });
            assert_eq!(zoomed, zooms, "{scale}: y={y}");
            let right = mouse::Event::ButtonPressed(mouse::Button::Right);
            let panned = (sent(&s, at, y, right).into_iter())
                .any(|m| matches!(m, Message::Grab(Grab::EditPan { .. }, _)));
            assert_eq!(panned, pans, "{scale}: pan at y={y}");
            // A left press marks a stretch where the right one pans.
            let left = mouse::Event::ButtonPressed(mouse::Button::Left);
            let marks = (sent(&s, at, y, left).into_iter())
                .any(|m| matches!(m, Message::Grab(Grab::Stretch(_), _)));
            assert_eq!(marks, pans, "{scale}: mark at y={y}");
        }
    }
    send(&mut s, Act::Toggle);
    assert_eq!(held, view(&s));
    update(&mut s, Action::Op(Op::KaraokeEdit));
    assert!(!edit::on(&s));
    update(&mut s, Action::Op(Op::KaraokeEdit));
    assert_eq!(initial, view(&s));
}

/// Edit Mode on with its labels read (none), and Inspect open.
fn labelling() -> State {
    let mut s = editing();
    let read = edit::takes::Read {
        path: s.queue.paths[0].clone(),
        id: s.karaoke.take_serial,
        takes: Ok(vec![]),
        labels: Some(vec![]),
        detected: Err("none in a test".into()),
    };
    update(&mut s, Action::EditRead(Box::new(read)));
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    s
}

/// While Inspect is open the stage's lane starts under its panels and the
/// labels' palette, and stays put as rows come (the vocal tracks read
/// while a word may be held) and as labels are placed, however many rows
/// they take (their band is in the pill box); closed, it keeps the whole
/// window, as in Karaoke mode, the waveform and the palette over its
/// glass.
#[test]
fn the_lane_stays_under_the_panels_as_rows_and_labels_come() {
    use crate::core::karaoke::edit::labels::{LabelAct, Seen};
    // Tall enough for the spectrogram and a row more than were there.
    let size = Size::new(1280., 900.);
    let mut s = labelling();
    let open = reserved_usual(&s, size).unwrap();
    assert_eq!(
        open,
        laid(&s, (size, 1.)).bottom() + super::super::labels::PALETTE
    );
    let shown = |s: &State| laid(s, (size, 1.)).open.unwrap().shown.rows.len();
    let before = shown(&s);
    let id = edit::edit_mode(&s)
        .unwrap()
        .inspector
        .read
        .pending()
        .unwrap();
    let ev = edit::inspect::Evidence::of(crate::work::lyrics::tracks::VocalTracks {
        spectrum: crate::work::lyrics::tracks::Spectrum(vec![[0; 64]; 32]),
        ..Default::default()
    });
    let path = s.queue.paths[0].clone();
    update(&mut s, Action::InspectRead(path, id, Ok(Arc::new(ev))));
    assert!(shown(&s) > before);
    assert_eq!(reserved_usual(&s, size), Some(open));
    // Overlapping labels: six rows of them, the lane where it was.
    for k in 0..6 {
        let time = 1.0 + 0.1 * f64::from(k);
        let (kind, over) = (edit::labels::LabelKind::Breath, Some((time, time + 2.0)));
        update(&mut s, Action::LabelsSeen(Seen::Carry { kind, over }));
        update(&mut s, Action::KaraokeEdit(EditAct::Label(LabelAct::Place)));
    }
    let laid = edit::edit_mode(&s).unwrap().labels.laid().cloned();
    let rows = laid.map_or(0, |l| edit::labels::row_count(l.rows()));
    assert_eq!(rows, 6);
    assert_eq!(reserved_usual(&s, size), Some(open));
    // Inspect closed: the stage as Karaoke mode has it, the palette's
    // foot at the glass's top or over it (in a window tall enough for the
    // band, the waveform and the palette over the glass at all).
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    assert_eq!(reserved_usual(&s, size), None);
    for height in [1000., 1125., 1440., 2160.] {
        let area = (0., 0., 1280., height);
        let at = (Size::new(1280., height), 1.);
        let foot = Panels::of(&s, at, &[]).bottom() + super::super::labels::PALETTE;
        let glass = crate::gui::stage::Lane::new(area, 0.).glass(area).rect()[1];
        assert!(foot <= glass + 1e-3, "{height}: {foot} under {glass}");
    }
}
/// While a label is held, two guides lie down Inspect at its start and its
/// end by the one time map; none once it is let go of.
#[test]
fn guides_follow_the_pill_held() {
    use crate::core::karaoke::edit::labels::LabelAct;
    let size = Size::new(1280., 800.);
    let mut s = labelling();
    let drawn = |s: &State| {
        let e = edit::edit_mode(s).unwrap();
        guides(
            e,
            &axis(s, size, s.heard()),
            ((40., 100.), (140., 400.)),
            ((0., size.width), size.width),
        )
        .is_some()
    };
    assert!(!drawn(&s));
    let lane = |s: &mut State, a| update(s, Action::KaraokeEdit(EditAct::Label(a)));
    let heard = s.heard();
    let kind = edit::labels::LabelKind::Breath;
    let over = Some((heard, heard + 0.2));
    let carry = edit::labels::Seen::Carry { kind, over };
    update(&mut s, Action::LabelsSeen(carry));
    lane(&mut s, LabelAct::Place);
    let press = LabelAct::Press {
        time: heard + 0.2,
        label: 0,
        part: crate::core::lyric_edit::Part::End,
    };
    lane(&mut s, press);
    lane(&mut s, LabelAct::Drag(heard + 0.5));
    assert_eq!(
        edit::edit_mode(&s).unwrap().held_span(),
        Some((heard, heard + 0.5))
    );
    assert!(drawn(&s));
    update(&mut s, Action::KaraokeEdit(EditAct::Drop));
    assert!(!drawn(&s));
}
/// The first view after Inspect opens shows its rows' names: the widgets
/// ask the stage for this frame's rows (made then), as its lanes do, never
/// the rows of a frame before.
#[test]
fn the_first_view_after_opening_shows_the_rows() {
    if !simulated() {
        return;
    }
    let mut s = editing();
    let stage = crate::gui::stage_view::StageView::default();
    let size = Size::new(1280., 800.);
    let lane = crate::gui::stage::SongMap::usual((size.width, size.height));
    let zoom = edit::edit_mode(&s).unwrap().inspector.lane_zoom();
    stage.laid(lane, zoom, s.heard());
    drop(super::super::view(&s, (&stage, None), size));
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    let first = rows(&s).first().map(|r| name(r.kind)).expect("a row");
    let mut sim = iced_test::simulator::Simulator::with_size(
        crate::gui::iced_settings(),
        size,
        super::super::view(&s, (&stage, None), size),
    );
    sim.draw(&iced::Theme::Dark);
    assert!(sim.find(first.as_str()).is_ok(), "{first}");
}

/// Inspect's panels are pieces of the pill box's felt exactly as wide as
/// it as the stage laid it: their left and right its glass's, at every
/// size and scale, the stage laying the felt where they are and nowhere
/// while Inspect is closed. The waveform and the rows lie on them clear of
/// their stitches, the rows' felt under the waveform's and over the
/// labels' palette, ending where the controls and the rows ended before
/// they lay on felt; and each lane's grid puts every moment where the one
/// time map (the pill box's: the stage lays its pills by it) has it,
/// whatever its gutter.
#[test]
fn the_panels_share_the_pill_box_s_sides_and_its_time() {
    let mut s = labelling();
    let id = edit::edit_mode(&s)
        .unwrap()
        .inspector
        .read
        .pending()
        .unwrap();
    let ev = edit::inspect::Evidence::of(crate::work::lyrics::tracks::VocalTracks {
        spectrum: crate::work::lyrics::tracks::Spectrum(vec![[0; 64]; 32]),
        ..Default::default()
    });
    let path = s.queue.paths[0].clone();
    update(&mut s, Action::InspectRead(path, id, Ok(Arc::new(ev))));
    let all = rows(&s);
    assert!(!all.is_empty());
    for (w, h, scale) in [
        (1280., 800., 1.),
        (1280., 800., 1.25),
        (1280., 800., 1.5),
        (2000., 1125., 1.),
        (1920., 1080., 1.),
        (2560., 1440., 1.),
        (1512., 982., 2.),
        (1280., 720., 1.),
        (3024., 1964., 1.),
        (800., 500., 1.),
        (480., 300., 1.),
    ] {
        let size = Size::new(w, h);
        let at = (size, scale);
        let area = (0., 0., w * scale, h * scale);
        // The glass's sides as the stage lays it here: moving the lane down
        // under Inspect (Lane::lowered) moves none of it across.
        let glass = crate::gui::stage::Lane::new(area, 0.).glass(area).rect();
        let axis = axis_at(&s, at, 63.);
        let p = Panels::of(&s, at, &all);
        let o = p.open.as_ref().expect("Inspect open");
        let [wave, felt] = o.felt;
        assert_eq!(p.felt().map(|f| f.1), Some([wave, felt]));
        for piece in [wave, felt] {
            assert!(
                (piece.x * scale - glass[0]).abs() < 1e-2,
                "{w}×{h}: {piece:?}"
            );
            let right = (piece.x + piece.width) * scale;
            assert!((right - glass[2]).abs() < 1e-2, "{w}×{h}: {piece:?}");
        }
        // One after the other, none over the palette or the pill box, and
        // the lane no deeper than before the felt.
        assert!(wave.y + wave.height + GAP <= felt.y + 1e-3, "{w}×{h}");
        assert!(felt.y + felt.height <= p.bottom() + 1e-3, "{w}×{h}");
        let (top, high) = strip_place(h);
        let before = top + high + AIR;
        let lowest = h * crate::gui::stage::LOWEST_GLASS - super::super::labels::PALETTE;
        let room = (h * ROWS).min(lowest - before - TOOLS).max(LEAST_ROWS);
        assert!(p.bottom() <= before + TOOLS + room + 1e-3, "{w}×{h}");
        // What is on the felt clear of its stitches.
        let clear = o.cloth.stitched() / scale;
        let (left, right) = (felt.x, felt.x + felt.width);
        assert!(p.names >= left + clear, "{w}×{h}");
        assert!(p.lanes.1 <= right - clear, "{w}×{h}");
        // The controls on the rows' felt, clear of its stitches, however
        // short the window; Next rows only while rows show and more follow.
        let buttons = o.tools_y + TOOLS_AIR + look::height::SMALL_CONTROL;
        assert!(buttons <= felt.y + felt.height - clear + 1e-3, "{w}×{h}");
        assert!(!o.shown.more || !o.shown.rows.is_empty(), "{w}×{h}");
        if h <= 500. {
            assert!(o.shown.rows.is_empty() && !o.shown.more, "{w}×{h}");
        }
        let rows_end = o.rows_y + o.shown.height;
        assert!(rows_end <= felt.y + felt.height - clear + 1e-3, "{w}×{h}");
        assert!(o.tools_y + TOOLS_AIR >= felt.y + clear - 1e-3, "{w}×{h}");
        assert!(p.wave.0 >= wave.y + clear - 1e-3, "{w}×{h}");
        // The zoom readout inside the waveform's felt, clear of its
        // stitches, in the names' gutter left of the lane.
        let r = o.readout;
        assert!(r.height > 0. && r.width > 0., "{w}×{h}: {r:?}");
        assert!(r.x >= wave.x + clear - 1e-3, "{w}×{h}: {r:?}");
        assert!(r.x + r.width <= p.lanes.0 + 1e-3, "{w}×{h}: {r:?}");
        assert!(r.y >= wave.y + clear - 1e-3, "{w}×{h}: {r:?}");
        let r_end = r.y + r.height;
        assert!(
            r_end <= wave.y + wave.height - clear + 1e-3,
            "{w}×{h}: {r:?}"
        );
        assert!(r_end + 1e-3 < felt.y, "{w}×{h}: not on the rows' felt");
        assert!(
            p.wave.0 + p.wave.1 <= wave.y + wave.height - clear + 1e-3,
            "{w}×{h}"
        );
        // Every moment where the time map has it, in the rows and in the
        // waveform alike.
        let Some(spot) = spot(&s, (&p, scale), (63., Some(&axis)), None) else {
            assert!(o.shown.rows.is_empty(), "{w}×{h}");
            continue;
        };
        let Part::Inspect(plot) = &spot.part else {
            panic!("the rows' lane")
        };
        let (x, _, width, _) = spot.rect;
        let at = |(a, b): (f64, f64), (x, width): (f32, f32), t: f64| {
            x + ((t - a) / (b - a)) as f32 * width
        };
        let rows_lane = (x as f32 / scale, width as f32 / scale);
        let lanes = p.lanes;
        let wave_lane = (lanes.0, lanes.1 - lanes.0);
        assert!((rows_lane.0 - wave_lane.0).abs() < 1e-3, "{w}×{h}");
        assert!((rows_lane.1 - wave_lane.1).abs() < 1e-3, "{w}×{h}");
        for t in [61.5, 62.0, 63.0, 64.25, 66.0] {
            let x = axis.x(t);
            let rows_x = at((plot.span.0, plot.span.1), rows_lane, t);
            let wave_x = at(axis.grid(lanes), wave_lane, t);
            assert!((rows_x - x).abs() < 1e-2, "{w}×{h} {t}: {rows_x} {x}");
            assert!((wave_x - x).abs() < 1e-2, "{w}×{h} {t}: {wave_x} {x}");
        }
    }
    // Closed: no felt.
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    let size = Size::new(1280., 800.);
    assert!(Panels::of(&s, (size, 1.), &all).felt().is_none());
}

/// A left press on the waveform or a row takes what of the stretch marked
/// is under it: an edge (the arrows across showing there, its time as
/// marked kept to drag by), its inside (the open hand: carried), else off
/// it, where on an aligner's row the word there is taken as that row timed
/// it, and nothing elsewhere.
#[test]
fn a_press_takes_a_stretch_s_edge_its_inside_or_an_aligner_s_word() {
    use edit::inspect::Mark;
    use iced::mouse::Interaction;
    // 200 points a second, 0 s at 0.
    let lane = crate::gui::stage::SongMap {
        map: crate::gui::stage::LaneMap::steady(200.),
        head: 0.,
        dir: 1.,
    };
    let axis = Axis::of(&lane, crate::gui::stage::Zoom { by: 1., held: None }, 0.);
    let marks = Arc::new(vec![Mark::new(2.0, 2.5, "hey".into())]);
    let rows = vec![(100., 120., marks)];
    let grab = |mark, at| match stretch_press(&axis, (mark, &rows), None, at) {
        Grab::Stretch(g) => *g,
        _ => unreachable!(),
    };
    let x = |t: f64| axis.x(t);
    let g = grab(None, Point::new(x(2.2), 110.));
    assert_eq!(g.grip, Grip::Outside);
    assert_eq!(g.word, Some(((2.0, 2.5), "hey".to_owned())));
    assert_eq!(
        grab(None, Point::new(x(2.2), 130.)).word,
        None,
        "off the row"
    );
    let mark = Some((3.0, 4.0));
    let g = grab(mark, Point::new(x(3.0) + 3., 50.));
    assert_eq!((g.grip, g.edge), (Grip::Start, 3.0));
    let g = grab(mark, Point::new(x(4.0) - 4., 50.));
    assert_eq!((g.grip, g.edge), (Grip::End, 4.0));
    let g = grab(mark, Point::new(x(3.5), 110.));
    assert_eq!((g.grip, g.word), (Grip::Inside, None));
    let look = |at: f64| stretch_look(&axis, mark, Point::new(x(at), 50.));
    assert_eq!(look(3.01), Interaction::ResizingHorizontally);
    assert_eq!(look(3.5), Interaction::Grab);
    assert_eq!(look(5.0), Interaction::None);
}
