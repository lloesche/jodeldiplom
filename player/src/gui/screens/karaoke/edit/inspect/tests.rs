//! Inspect's tests: the transcripts' boxes, the gestures over the
//! waveform, the rows and the label lane, and the one time map.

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
    let span = (1., 2.5);
    let boxes: Vec<_> = clip_boxes(&track, span, 300.).collect();
    assert_eq!((boxes[0].0, boxes[0].1), (0., 100.));
    assert_eq!((boxes[1].0, boxes[1].1), (100., 200.));
    let layout = Layout {
        top: 0.,
        step: 24.,
        rows: vec![track],
        more: false,
        height: 24.,
        lane_row: LANE_ROW,
        lane_rows: 1,
    };
    let mut sim = iced_test::simulator::Simulator::with_size(
        crate::gui::iced_settings(),
        Size::new(600., 300.),
        transcripts(&layout, span, 300.),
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
        panel(s, size, &rows(s)).unwrap(),
    );
    sim.point_at(Point::new(500., y));
    sim.simulate([iced::Event::Mouse(event)]);
    sim.into_messages().collect()
}

#[test]
fn wheel_targets_only_the_waveform_and_rows() {
    let mut s = editing();
    let size = Size::new(1280., 800.);
    let view = |s: &State| window(&edit::edit_mode(s).unwrap().inspector, size, 29.6);
    let initial = view(&s);
    let send = |s: &mut State, a| update(s, Action::KaraokeEdit(EditAct::Inspect(a)));
    send(&mut s, Act::Zoom(8.));
    let axis = Axis::new(&edit::edit_mode(&s).unwrap().inspector, size, 29.6);
    send(
        &mut s,
        Act::PanStart {
            at: 500.,
            focus: axis.focus(),
            seconds: axis.seconds(),
        },
    );
    send(&mut s, Act::PanTo(300.));
    send(&mut s, Act::PanEnd);
    let held = view(&s);
    assert!(((held.1 - held.0) * 2. - (initial.1 - initial.0)).abs() < 1e-6);
    assert!(
        (edit::edit_mode(&s).unwrap().inspector.focus(0.) - 29.6 - 200. * axis.seconds()).abs()
            < 1e-6
    );
    send(&mut s, Act::Toggle);
    assert_eq!(held, view(&s));
    let l = laid(&s, size);
    assert!(!l.rows.is_empty());
    let (top, h) = strip_place(size.height);
    let lane = l.top + TOOLS + l.height + PALETTE + l.lane_row / 2.;
    for (y, zooms, pans) in [
        (top + h / 2., true, true),
        (l.top + TOOLS + 5., true, true),
        (lane, true, false),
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
    };
    update(&mut s, Action::EditRead(Box::new(read)));
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    s
}

/// The label lane under Inspect's rows: a press grabs it by Edit Mode's
/// one time map (the label there held, or one placed: the core decides),
/// a right-click takes out the label under it, by its row. The lane under
/// the panel stays put as rows come (the vocal tracks read while a word
/// may be held) and as the labels' rows grow.
#[test]
fn the_label_lane_takes_presses_by_the_one_time_map() {
    let size = Size::new(1280., 800.);
    let lane_y = |s: &State| {
        let l = laid(s, size);
        l.top + TOOLS + l.height + PALETTE + l.lane_row * 0.5
    };
    let left = mouse::Event::ButtonPressed(mouse::Button::Left);
    let right = mouse::Event::ButtonPressed(mouse::Button::Right);
    let mut s = labelling();
    let y = lane_y(&s);
    let axis = Axis::new(&edit::edit_mode(&s).unwrap().inspector, size, s.heard());
    let grabbed = sent(&s, size, y, left);
    let Some(Message::Grab(
        Grab::Label {
            axis: by, top, row, ..
        },
        at,
    )) = grabbed.first()
    else {
        panic!("{grabbed:?}")
    };
    assert_eq!((*by, at.x), (axis, 500.));
    assert_eq!(((at.y - top) / row) as usize, 0);
    let removed = sent(&s, size, y, right);
    let Some(Message::Act(Action::KaraokeEdit(EditAct::Label(LabelAct::Remove { time, row })))) =
        removed.first()
    else {
        panic!("{removed:?}")
    };
    assert_eq!((*time, *row), (axis.time(500.), 0));
    // The vocal tracks come: more rows, the lane under the panel where it was.
    let before = (reserved(&s, size), laid(&s, size).rows.len());
    let id = edit::edit_mode(&s).unwrap().inspector.pending.unwrap();
    let ev = edit::inspect::Evidence::of(crate::work::lyrics::tracks::VocalTracks {
        spectrum: crate::work::lyrics::tracks::Spectrum(vec![[0; 64]; 32]),
        ..Default::default()
    });
    let path = s.queue.paths[0].clone();
    update(&mut s, Action::InspectRead(path, id, Ok(Arc::new(ev))));
    assert!(laid(&s, size).rows.len() > before.1);
    assert_eq!(reserved(&s, size), before.0);
    // Overlapping labels: six rows of them, the lane where it was.
    for k in 0..6 {
        let (time, row, slack) = (1.0 + 0.1 * f64::from(k), k as usize, 0.0);
        let mut lane = |a| update(&mut s, Action::KaraokeEdit(EditAct::Label(a)));
        lane(LabelAct::Press { time, row, slack });
        lane(LabelAct::Drag(time + 2.0));
        update(&mut s, Action::KaraokeEdit(EditAct::Drop));
    }
    assert_eq!(laid(&s, size).lane_rows, 6);
    assert_eq!(reserved(&s, size), before.0);
}

/// The first view after Inspect opens shows its rows' names: the widgets
/// ask the stage for this frame's rows (made then), as its lanes do, never
/// the rows of a frame before.
#[test]
fn the_first_view_after_opening_shows_the_rows() {
    let mut s = editing();
    let stage = crate::gui::stage_view::StageView::default();
    let size = Size::new(1280., 800.);
    drop(super::super::view(&s, &stage, size));
    update(&mut s, Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)));
    let first = rows(&s).first().map(|r| name(r.kind)).expect("a row");
    let mut sim = iced_test::simulator::Simulator::with_size(
        crate::gui::iced_settings(),
        size,
        super::super::view(&s, &stage, size),
    );
    sim.draw(&iced::Theme::Dark);
    assert!(sim.find(first.as_str()).is_ok(), "{first}");
}
