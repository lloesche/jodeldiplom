//! Inspect's tests: the transcripts' boxes, the gestures over the
//! waveform and the rows, the one time map, the room kept under them and
//! the guides at a pill held.

use super::*;
use crate::core::karaoke::SongLyrics;
use crate::core::{update, Screen};
use iced::mouse::ScrollDelta;
use iced::{mouse, Point};
use std::sync::Arc;

#[test]
fn transcript_boxes_clip_at_the_viewport_and_hover_shows_the_whole_clip() {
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
    let layout = Layout {
        top: 0.,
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
        let position = Point::new(LABEL + x, 12.);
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
    let lane = crate::gui::stage::SongMap::usual((size.width, size.height));
    Axis::of(
        &lane,
        edit::edit_mode(s).unwrap().inspector.lane_zoom(),
        heard,
    )
}

/// Every Inspect row of `s`.
fn rows(s: &State) -> Vec<Track> {
    crate::view::karaoke::inspect::rows(s)
}

/// Inspect's layout in a window of `size`.
fn laid(s: &State, size: Size) -> Layout {
    layout(s, size, &rows(s))
}

/// The messages a press of `button` (or a turn of the wheel) at `(500, y)`
/// on Inspect's panel sends.
fn sent(s: &State, size: Size, y: f32, event: mouse::Event) -> Vec<Message> {
    let mut sim = iced_test::simulator::Simulator::with_size(
        crate::gui::iced_settings(),
        size,
        panel(s, size, &rows(s), axis(s, size, s.heard())).unwrap(),
    );
    sim.point_at(Point::new(500., y));
    sim.simulate([iced::Event::Mouse(event)]);
    sim.into_messages().collect()
}

#[test]
fn wheel_targets_only_the_waveform_and_rows() {
    let mut s = editing();
    let size = Size::new(1280., 800.);
    let view = |s: &State| window(&axis(s, size, 29.6), size);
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
    let l = laid(&s, size);
    assert!(!l.rows.is_empty());
    let (top, h) = strip_place(size.height);
    for (y, zooms, pans) in [
        (top + h / 2., true, true),
        (l.top + TOOLS + 5., true, true),
        (l.top + 5., false, false),
        (700., false, false),
    ] {
        let wheel = mouse::Event::WheelScrolled {
            delta: ScrollDelta::Pixels { x: 0., y: 10. },
        };
        let zoomed = sent(&s, size, y, wheel).into_iter().any(|m| {
            matches!(
                m,
                Message::Act(Action::KaraokeEdit(EditAct::Inspect(Act::Zoom(0.5))))
            )
        });
        assert_eq!(zoomed, zooms, "y={y}");
        let right = mouse::Event::ButtonPressed(mouse::Button::Right);
        let panned = (sent(&s, size, y, right).into_iter())
            .any(|m| matches!(m, Message::Grab(Grab::EditPan { .. }, _)));
        assert_eq!(panned, pans, "pan at y={y}");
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
    let size = Size::new(1280., 800.);
    let mut s = labelling();
    let open = reserved(&s, size).unwrap();
    assert_eq!(open, bottom(&s, size) + super::super::labels::PALETTE);
    let before = laid(&s, size).rows.len();
    let id = edit::edit_mode(&s).unwrap().inspector.pending.unwrap();
    let ev = edit::inspect::Evidence::of(crate::work::lyrics::tracks::VocalTracks {
        spectrum: crate::work::lyrics::tracks::Spectrum(vec![[0; 64]; 32]),
        ..Default::default()
    });
    let path = s.queue.paths[0].clone();
    update(&mut s, Action::InspectRead(path, id, Ok(Arc::new(ev))));
    assert!(laid(&s, size).rows.len() > before);
    assert_eq!(reserved(&s, size), Some(open));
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
    assert_eq!(reserved(&s, size), Some(open));
    // Inspect closed: the stage as Karaoke mode has it, the palette's
    // foot at the glass's top or over it (in a window tall enough for the
    // band, the waveform and the palette over the glass at all).
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    assert_eq!(reserved(&s, size), None);
    for height in [1000., 1125., 1440., 2160.] {
        let area = (0., 0., 1280., height);
        let foot = bottom(&s, Size::new(1280., height)) + super::super::labels::PALETTE;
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
            size.width,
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
