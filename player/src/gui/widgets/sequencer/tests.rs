use iced::mouse::Cursor;
use iced::{Point, Rectangle, Size};
use jodel_rhythm::key::Key;

use super::roll::{self, Down, Drag, Grip, Held, Roll};
use super::scale::Rows;
use super::steps::{self, Hit, Lane};
use super::{note_hand, Action, Columns, Focus, Row, Span, View};
use crate::jingle::edit::{Edit, NoteOp, Reach, TrackOp};
use crate::jingle::{Degree, Jingle, Notes, Scale, Time};

/// A jingle of a melody (a chord on its first step, a held note, a range,
/// two drawn on one row at once), a drum, and a clink off the grid.
fn moment() -> Jingle {
    Jingle::read(
        "test",
        "lands = \"now\"
[[track]]
kind = \"notes\"
instrument = \"Pluck\"
notes = [
  { degree = 1, len = 480 },
  { degree = 3, len = 480 },
  { step = 480, degree = [6, 9] },
  { step = 960, degree = [5, 5] },
  { step = 960, degree = [5, 5] },
  { step = 1440, degree = 15, len = 960 },
]
[[track]]
kind = \"notes\"
instrument = \"Thud\"
drum = 43
notes = [{ step = 0 }, { step = 960, vel = 0.5 }]
[[track]]
kind = \"clink\"
instruments = [\"CoinA\"]
degrees = [1, 3]
thick = 0.5
within = 0.2
",
    )
    .unwrap()
}

fn view(m: &Jingle) -> View {
    View {
        key: Some(Key::on(9, true)),
        ..View::new(m)
    }
}

fn bounds(w: f32, h: f32) -> Rectangle {
    Rectangle::new(Point::new(20.0, 40.0), Size::new(w, h))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

fn notes(m: &Jingle, t: usize) -> &Notes {
    m.tracks()[t].notes().unwrap()
}

/// Steps across an area: where each tick lies, which step a point is on,
/// the boundary nearest, a held note's bar a little short of its steps,
/// a note played as its patch holds it a short pill.
#[test]
fn columns_place_steps_across() {
    let span = Span {
        from: -960,
        to: 3840,
        res: 240,
        time: Time::Grid,
    };
    let c = Columns::new(bounds(200.0, 10.0), span);
    assert_eq!(c.steps(), 20);
    assert!(near(c.width(), 10.0) && near(c.x(-960), 20.0) && near(c.x(0), 60.0));
    assert_eq!(c.at(20.0), Some(-960));
    assert_eq!(c.at(219.9), Some(3600));
    assert_eq!((c.at(19.0), c.at(220.0)), (None, None));
    assert_eq!((c.edge_near(64.0), c.edge_near(66.0)), (0, 240));
    let (x, w) = c.bar(0, Some(480));
    assert!(x > c.x(0) && x + w < c.x(480) && w > 18.0);
    let (_, pill) = c.bar(0, None);
    assert!(pill <= 12.0);
}

/// A track's row: a note lies over its steps at its degree's height (a
/// range over all of its), a drum's is a bead in its step's middle; a
/// press on a step toggles notes at the track's pitch and puts the cursor
/// there; on the level sets it; a row off the grid chooses its track, its
/// name again folds it. Unfolded, its head alone takes the pointer, its
/// names' column only; its steps line up with the roll's under it and the
/// bar numbers' strip.
#[test]
fn a_row_lays_notes_and_says_what_is_pressed() {
    let m = moment();
    let v = view(&m);
    let lane = Lane::window(bounds(1000.0, steps::ROW), &v);
    let t = notes(&m, 0);
    let low = lane.note(t, &t.notes[0]);
    let third = lane.note(t, &t.notes[1]);
    let range = lane.note(t, &t.notes[2]);
    let top = lane.note(t, &t.notes[5]);
    assert!(third.y < low.y && top.y < range.y && range.height > low.height * 1.5);
    assert!(near(low.x, third.x) && low.width > 2.0 * range.width);
    let g = lane.grid();
    assert!(g.contains(top.position()) && g.y + g.height >= low.y + low.height - 0.01);
    let drum = notes(&m, 1);
    let bead = lane.note(drum, &drum.notes[0]);
    let cell = lane.cell(0);
    assert!(near(bead.center_x(), cell.center_x()) && near(bead.width, bead.height));
    // Presses.
    let track = |k: usize| &m.tracks()[k];
    let at = lane.cell(2640).center();
    assert_eq!(lane.hit(at, track(0), false), Some(Hit::Step(2640)));
    let pressed = steps::action(Hit::Step(2640), 0, &m, &v);
    let want = Action::Press {
        focus: Focus {
            track: 0,
            at: 2640,
            row: Row::Degree(1),
        },
        edit: Some(Edit::track(
            0,
            TrackOp::Toggle {
                at: 2640,
                width: v.span.res,
                row: Row::Degree(1),
                reach: Reach::Step,
            },
        )),
    };
    assert_eq!(pressed, want);

    assert!(matches!(
        lane.hit(lane.level().center(), track(0), false),
        Some(Hit::Level(_))
    ));
    assert_eq!(lane.hit(g.center(), track(2), false), Some(Hit::Name));
    assert_eq!(
        steps::action(Hit::Name, 2, &m, &v),
        Action::Select { track: Some(2) }
    );
    let chosen = View {
        selected: Some(2),
        ..v
    };
    assert_eq!(
        steps::action(Hit::Name, 2, &m, &chosen),
        Action::Select { track: None },
        "its own name folds it"
    );
    // In the canvas's own frame the same.
    let local = Lane::local(Size::new(1000.0, steps::ROW), &v);
    let p = local.cell(240).center();
    assert_eq!(local.hit(p, track(0), false), Some(Hit::Step(240)));
    // Unfolded: its head's names alone, nothing under the head.
    let open = Lane::window(bounds(1000.0, 400.0), &v);
    assert_eq!(open.head(), lane.head());
    assert_eq!(open.hit(at, track(0), true), None);
    let under = Point::new(at.x, lane.head().y + steps::ROW + 30.0);
    assert_eq!(open.hit(under, track(0), true), None);
    let (mute, _) = open.chips();
    assert_eq!(open.hit(mute.center(), track(0), true), Some(Hit::Mute));
    // The roll under it on the same columns.
    let roll = Roll::window(bounds(1000.0, roll::height(t)), t, &v);
    let (a, b) = (lane.columns(), roll.columns());
    assert!(near(a.x(960), b.x(960)) && near(a.width(), b.width()));
}

/// The rows: a scale's degrees spelled in the key over the register, the
/// pentatonic's five an octave, the chord's three; a drum's one row; with
/// no key the degrees' numbers.
#[test]
fn a_track_s_rows_are_its_scale_s_in_the_key() {
    let m = moment();
    let a_minor = Some(Key::on(9, true));
    let mut t = notes(&m, 0).clone();
    let rows = Rows::of(&t, a_minor);
    assert_eq!(rows.count(), 15);
    assert_eq!(rows.label(Row::Degree(1)), "1 · A4");
    assert_eq!(rows.label(Row::Degree(3)), "3 · C5");
    assert!(rows.tonic(Row::Degree(8)) && !rows.tonic(Row::Degree(6)));
    t.scale = Scale::Pentatonic;
    let penta = Rows::of(&t, a_minor);
    assert_eq!(penta.label(Row::Degree(2)), "2 · C5");
    assert!(penta.tonic(Row::Degree(6)));
    t.scale = Scale::Chord;
    let chord = Rows::of(&t, Some(Key::on(0, false)));
    assert_eq!(chord.count(), 8);
    assert_eq!(chord.label(Row::Degree(3)), "3 · G4");
    assert_eq!(Rows::of(&t, None).label(Row::Degree(3)), "3");
    let drum = Rows::of(notes(&m, 1), a_minor);
    assert_eq!((drum.count(), drum.all()), (1, vec![Row::Drum]));
    assert_eq!(drum.label(Row::Drum), "drum · G2");
}

/// The roll: rows from the bottom; notes on their rows (a range over all,
/// two drawn on one row at once each half of it); a press on a note's
/// end drags it, on a note moves the cursor there (on the one under the
/// cursor takes it away), on a cell adds one.
#[test]
fn the_roll_lays_notes_on_their_rows_and_says_what_is_pressed() {
    let m = moment();
    let mut v = view(&m);
    let t = notes(&m, 0);
    let roll = Roll::window(bounds(900.0, 600.0), t, &v);
    assert!(roll.row(Row::Degree(1)).y > roll.row(Row::Degree(15)).y);
    assert_eq!(
        roll.row_at(roll.row(Row::Degree(4)).center_y()),
        Some(Row::Degree(4))
    );
    let range = roll.note(t, 2);
    assert!(range.height > 3.0 * roll.row_height());
    let (good, great) = (roll.note(t, 3), roll.note(t, 4));
    assert!(near(good.x, great.x) && great.y > good.y);
    assert!(good.height < roll.row_height() * 0.6);
    let held = roll.note(t, 0);
    let end = Point::new(held.x + held.width - 1.0, held.center_y());
    assert_eq!(roll.hit(end, t), Some(roll::Hit::End(0)));
    assert_eq!(
        roll.hit(Point::new(held.x + 2.0, held.center_y()), t),
        Some(roll::Hit::Note(0))
    );
    let cell = roll.cell(240, Row::Degree(12));
    assert_eq!(
        roll.hit(cell.center(), t),
        Some(roll::Hit::Cell {
            at: 240,
            row: Row::Degree(12)
        })
    );
    let res = v.span.res;
    match roll::down(roll::Hit::End(0), 0, (t, roll.axis()), None) {
        Down::End(mut d) => {
            assert_eq!(
                d,
                Drag {
                    track: 0,
                    note: 0,
                    at: 0,
                    len: Some(480)
                }
            );
            assert_eq!(d.to(Some(480)), None);
            let stretch = |len| Some(Action::Edit(Edit::note(0, 0, NoteOp::Stretch(len))));
            assert_eq!(d.to(Some(720)), stretch(Some(720)));
            assert_eq!(d.to(None), stretch(None));
        }
        other => panic!("{other:?}"),
    }
    // A press on a note chooses it, the one under the cursor too: it is
    // never taken away.
    let on = |focus| roll::down(roll::Hit::Note(1), 0, (t, roll.axis()), focus);
    assert!(matches!(
        on(None),
        Down::Note {
            press: Action::Press { edit: None, .. },
            ..
        }
    ));
    assert!(matches!(on(None).grip(), Some(Grip::Body(_))));
    v.focus = Some(Focus {
        track: 0,
        at: 0,
        row: Row::Degree(3),
    });
    assert_eq!(
        on(v.focus).say(),
        Some(Action::Press {
            focus: v.focus.unwrap(),
            edit: None,
        })
    );
    assert_eq!(roll.len_to(0, roll.columns().x(960)), Some(960));
    assert_eq!(roll.len_to(0, roll.columns().x(res)), Some(res));
    assert_eq!(roll.len_to(0, roll.columns().x(0)), None);
    // Laid out its own height, its rows where the reveal reckons them.
    let laid = Roll::window(bounds(900.0, roll::height(t)), t, &v);
    for row in [Row::Degree(1), Row::Degree(4), Row::Degree(15)] {
        let (top, high) = roll::row_span(t, row);
        let band = laid.row(row);
        assert!(
            near(band.y - 40.0, top) && near(band.height, high),
            "{row:?}"
        );
    }
}

/// A track of one-shots (one on the first step, one a bar on) and a
/// held one a sixty-fourth long: the grid in sixty-fourths.
fn shots() -> Jingle {
    Jingle::read(
        "test",
        "lands = \"now\"
[[track]]
kind = \"notes\"
instrument = \"Pluck\"
notes = [{ degree = 1 }, { step = 960, degree = 1 }, { step = 1920, degree = 5, len = 60 }]
",
    )
    .unwrap()
}

/// A one-shot's end pressed and let go, the pointer still (or a few
/// points off): nothing changes; dragged out it is held, on the grid's
/// finest steps (here sixty-fourths); dragged back to its start, it is a
/// one-shot again.
#[test]
fn a_note_s_end_drags_on_the_finest_steps_and_back_to_a_one_shot() {
    let m = shots();
    let v = view(&m);
    assert_eq!(v.span.res, 60);
    let t = notes(&m, 0);
    let roll = Roll::local(Size::new(900.0, 600.0), t, &v);
    let pill = roll.note(t, 0);
    let end = Point::new(pill.x + pill.width - 1.0, pill.center_y());
    assert_eq!(roll.hit(end, t), Some(roll::Hit::End(0)));
    let grip = roll::down(roll::Hit::End(0), 0, (t, roll.axis()), None).grip();
    let mut held = Held::pressed(grip, end);
    let nudge = Point::new(end.x + 2.0, end.y + 1.0);
    assert_eq!(held.moved(&roll, &m, nudge), None, "a press that stays");
    assert_eq!(held.moved(&roll, &m, end), None);
    assert!(held.grip().is_some(), "still held");
    let c = roll.columns();
    let out = Point::new(c.x(180) + 1.0, end.y);
    let stretch = |len| Some(Action::Edit(Edit::note(0, 0, NoteOp::Stretch(len))));
    assert_eq!(held.moved(&roll, &m, out), stretch(Some(180)));
    let fine = Point::new(c.x(60) + 1.0, end.y);
    assert_eq!(held.moved(&roll, &m, fine), stretch(Some(60)));
    let back = Point::new(c.x(0) + 2.0, end.y);
    assert_eq!(held.moved(&roll, &m, back), stretch(None));
    assert_eq!(held.moved(&roll, &m, back), None, "the same length");
    assert_eq!(Held::default().moved(&roll, &m, back), None, "nothing held");
    // A press on an empty cell lets go of what was held.
    let cell = roll::down(
        roll::Hit::Cell {
            at: 240,
            row: Row::Degree(3),
        },
        0,
        (t, roll.axis()),
        None,
    );
    held = Held::pressed(cell.grip(), back);
    assert_eq!(held.grip(), None);
}

/// A note's body dragged moves it over steps and rows (the cursor with
/// it); onto a note on its pitch it is refused and stays where it last
/// fitted; a press that stays moves nothing.
#[test]
fn a_note_s_body_drags_it_over_steps_and_rows() {
    let mut m = shots();
    let v = view(&m);
    let t = notes(&m, 0).clone();
    let roll = Roll::local(Size::new(900.0, 600.0), &t, &v);
    let body = roll.note(&t, 0);
    let at = Point::new(body.x + 1.0, body.center_y());
    assert_eq!(roll.hit(at, &t), Some(roll::Hit::Note(0)));
    let grip = roll::down(roll::Hit::Note(0), 0, (&t, roll.axis()), None).grip();
    let mut held = Held::pressed(grip, at);
    assert_eq!(held.moved(&roll, &m, Point::new(at.x + 1.0, at.y)), None);
    let (w, h) = (roll.columns().width(), roll.row_height());
    // Eight sixty-fourths on and two rows up.
    let there = Point::new(at.x + 8.0 * w, at.y - 2.0 * h);
    let said = held.moved(&roll, &m, there);
    let edit = Edit::note(
        0,
        0,
        NoteOp::Move {
            at: 480,
            row: Row::Degree(3),
        },
    );
    assert_eq!(
        said,
        Some(Action::Press {
            focus: Focus {
                track: 0,
                at: 480,
                row: Row::Degree(3)
            },
            edit: Some(edit.clone()),
        })
    );
    m.apply(&edit).unwrap();
    let moved = notes(&m, 0);
    assert!(moved
        .notes
        .iter()
        .any(|n| n.step == 480 && n.degree == Some(Degree::Of(3))));
    // Onto the note a bar on, on its first row: refused, it stays.
    let onto = Point::new(at.x + 16.0 * w, at.y);
    assert_eq!(held.moved(&roll, &m, onto), None);
    // On past it, it goes on from where it last fitted.
    let past = Point::new(at.x + 20.0 * w, at.y);
    let said = held.moved(&roll, &m, past);
    assert!(
        matches!(
            said,
            Some(Action::Press {
                focus: Focus { at: 1200, .. },
                ..
            })
        ),
        "{said:?}"
    );
}

/// A note dragged in a roll whose track stops being the one chosen (folded
/// by a key while the button is down): the drag is let go of, the pointer
/// moving on edits nothing, the track chosen again or not.
#[test]
fn a_drag_ends_as_its_roll_folds() {
    use iced::widget::canvas::Program;
    use iced::{mouse, Event};
    use std::rc::Rc;
    let m = Rc::new(shots());
    let chosen = View {
        selected: Some(0),
        ..view(&m)
    };
    let sheet = |view: View| roll::Sheet {
        jingle: Rc::clone(&m),
        track: 0,
        view,
        on_action: Box::new(|a: Action, _: super::By| a),
    };
    let (open, folded) = (
        sheet(chosen),
        sheet(View {
            selected: None,
            ..chosen
        }),
    );
    let area = Rectangle::with_size(Size::new(900.0, 600.0));
    let t = notes(&m, 0);
    let body = Roll::local(area.size(), t, &chosen).note(t, 0);
    let at = Point::new(body.x + 1.0, body.center_y());
    let mut held = Held::default();
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let moved = |p: Point| Event::Mouse(mouse::Event::CursorMoved { position: p });
    assert!(open
        .update(&mut held, &press, area, Cursor::Available(at))
        .is_some());
    let far = Point::new(at.x + 200.0, at.y - 60.0);
    assert!(open
        .update(&mut held, &moved(far), area, Cursor::Available(far))
        .is_some());
    let further = Point::new(far.x + 100.0, far.y);
    let fold = folded.update(&mut held, &moved(further), area, Cursor::Available(further));
    assert!(
        fold.is_none() && held.grip().is_none(),
        "let go of as it folds"
    );
    let back = Point::new(at.x + 50.0, at.y);
    assert!(open
        .update(&mut held, &moved(back), area, Cursor::Available(back))
        .is_none());
}

/// A press anywhere on a note's bar (its outermost points, its rounded
/// ends) or just off it (the few points to its cell's edges) never takes
/// it away: it takes the note (its body or its end), and the pointer's
/// shape there says what the press does. Further off, on an empty cell, a
/// press adds a note and the note stays.
#[test]
fn a_press_on_or_beside_a_note_never_takes_it_away() {
    use iced::widget::canvas::Program;
    use iced::{mouse, Event};
    use std::rc::Rc;
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let area = Rectangle::with_size(Size::new(900.0, 600.0));
    // A held note, a range, a one-shot's short pill.
    for (jingle, k) in [(moment(), 0), (moment(), 2), (shots(), 0), (shots(), 2)] {
        let m = Rc::new(jingle);
        let v = View {
            selected: Some(0),
            ..view(&m)
        };
        let sheet = roll::Sheet {
            jingle: Rc::clone(&m),
            track: 0,
            view: v,
            on_action: Box::new(|a: Action, _: super::By| a),
        };
        let t = notes(&m, 0);
        let note = t.notes[k];
        let body = Roll::local(area.size(), t, &v).note(t, k);
        let (l, r) = (body.x, body.x + body.width - 0.01);
        let (top, bottom) = (body.y, body.y + body.height - 0.01);
        let (cx, cy) = (body.center_x(), body.center_y());
        let on = [
            (l, top),
            (r, top),
            (l, bottom),
            (r, bottom),
            (l, cy),
            (r, cy),
            (cx, top),
            (cx, bottom),
            (l + 1.0, cy),
            (cx, top + 1.0),
        ];
        let beside = [
            (l - 0.5, cy),
            (r + 0.5, cy),
            (cx, top - 0.5),
            (cx, bottom + 0.5),
            (l - 0.5, top - 0.5),
            (l, bottom + 1.0),
        ];
        let off = [(cx, top - 40.0), (cx, bottom + 40.0)];
        let points = on.iter().map(|&p| (p, true));
        let points = points.chain(beside.iter().chain(&off).map(|&p| (p, false)));
        for ((x, y), drawn) in points {
            let at = Point::new(x, y);
            let shape = sheet.mouse_interaction(&Held::default(), area, Cursor::Available(at));
            let mut held = Held::default();
            let said = sheet
                .update(&mut held, &press, area, Cursor::Available(at))
                .and_then(|a| a.into_inner().0);
            let mut after = (*m).clone();
            let edit = match &said {
                Some(Action::Press { edit, .. }) => edit.clone(),
                Some(Action::Edit(e)) => Some(e.clone()),
                _ => None,
            };
            if let Some(e) = &edit {
                after.apply(e).unwrap();
            }
            let kept = notes(&after, 0).notes.contains(&note);
            assert!(kept, "note {k} taken away by a press at {at:?}: {said:?}");
            // The pointer's shape and the press from one hit.
            match shape {
                mouse::Interaction::Grab => {
                    assert!(matches!(held.grip(), Some(Grip::Body(_))), "{at:?}");
                    assert!(edit.is_none(), "{at:?}");
                }
                mouse::Interaction::ResizingHorizontally => {
                    assert!(matches!(held.grip(), Some(Grip::End(_))), "{at:?}");
                    assert!(said.is_none(), "{at:?}");
                }
                mouse::Interaction::Pointer => {
                    assert!(held.grip().is_none(), "{at:?}");
                    assert!(
                        matches!(
                            edit,
                            Some(Edit::Track {
                                op: TrackOp::Toggle { .. },
                                ..
                            })
                        ),
                        "{at:?}"
                    );
                }
                // Off the grid: nothing.
                other => assert!(
                    said.is_none() && held.grip().is_none(),
                    "{other:?} at {at:?}"
                ),
            }
            if drawn {
                assert!(held.grip().is_some(), "a press on the bar at {at:?}");
            }
        }
    }
}

/// A row: a press on a step with a note chooses it, taking nothing away;
/// the level's LEDs set the level on its step.
#[test]
fn the_overview_chooses_notes_and_snaps_the_level() {
    let m = moment();
    let v = view(&m);
    assert_eq!(
        steps::action(Hit::Step(0), 0, &m, &v),
        Action::Press {
            focus: Focus {
                track: 0,
                at: 0,
                row: Row::Degree(1)
            },
            edit: None,
        }
    );
    let Action::Edit(Edit::Track {
        op: TrackOp::Param { value, .. },
        ..
    }) = steps::action(Hit::Level(0.734_126_9), 0, &m, &v)
    else {
        panic!("a level");
    };
    let k = crate::jingle::knobs::knobs(&m.tracks()[0])[crate::jingle::knobs::LEVEL];
    assert_eq!(value, k.at(0.734_126_9));
    assert!(value != f64::from(0.734_126_9_f32));
    let digits = format!("{value}");
    assert!(digits.len() <= 5, "{digits}");
}

/// The pieces: a row's felt, its chips, its level's LEDs, its beats and
/// its notes (unfolded, its head's alone; off the grid no steps); the
/// roll's beats, tonics and notes on the row's felt; a note's hand stays
/// while another goes.
#[test]
fn the_pieces_are_the_jingle_s() {
    let mut m = moment();
    let v = view(&m);
    let lane = Lane::window(bounds(1000.0, steps::ROW), &v);
    let row = |t: usize, open| {
        steps::pieces(&lane, (t, &m.tracks()[t]), &v, open, Cursor::Unavailable).len()
    };
    let beats = usize::from(v.span.steps() / v.span.per_beat());
    let t = notes(&m, 0);
    let head = row(0, true);
    assert!(head > 3, "felt, chips and a level's run: {head}");
    assert_eq!(row(0, false), head + beats + t.notes.len());
    assert_eq!(row(2, false), 3, "off the grid: felt and chips");
    let roll = Roll::window(bounds(900.0, 600.0), t, &v);
    let pieces = roll::pieces(&roll, t, 0, &v, Cursor::Unavailable);
    let tonics = 3;
    assert_eq!(pieces.len(), beats + tonics + t.notes.len());
    let before = note_hand(0, 1440, Row::Degree(15));
    m.apply(&Edit::note(0, 0, NoteOp::Delete)).unwrap();
    let after = notes(&m, 0);
    assert_eq!(
        note_hand(
            0,
            after.start() + after.notes[4].step,
            Row::of(&after.notes[4])
        ),
        before
    );
}

/// The reels running down (a track timed by seconds: a tick at once, one
/// 25 ms on) and a "wah" at 0.54 s held 0.27 s.
fn reels() -> Jingle {
    Jingle::read(
        "test",
        "lands = \"now\"
[[track]]
kind = \"notes\"
instrument = \"Tick\"
time = \"secs\"
drum = 60
notes = [{ vel = 0.6 }, { secs = 0.025, vel = 0.6 }]
[[track]]
kind = \"notes\"
instrument = \"Wah\"
time = \"secs\"
scale = \"pentatonic\"
notes = [{ secs = 0.54, degree = 1, hold = 0.27 }]
",
    )
    .unwrap()
}

/// A track timed by seconds lies on its own columns (its seconds, in
/// steps of a few milliseconds, not the jingle's grid): a note's bar from
/// its seconds over its hold; a press on an empty cell adds a note at its
/// milliseconds; its end dragged holds it longer, its body dragged moves
/// it on the milliseconds' steps and rows: each edit sets its seconds and
/// hold.
#[test]
fn a_roll_timed_by_seconds_edits_its_notes_on_its_own_seconds() {
    use crate::jingle::axis::{Axis, SNAP_MS};
    let mut m = reels();
    let v = view(&m);
    let t = notes(&m, 1).clone();
    let roll = Roll::local(Size::new(900.0, 600.0), &t, &v);
    let span = roll.axis().span;
    assert_eq!(roll.axis(), Axis::of(v.span, &t));
    assert_eq!((span.from, span.to, roll.axis().origin), (0, 1000, 0));
    assert_eq!((span.res, span.time), (SNAP_MS, Time::Secs));
    let c = roll.columns();
    let wah = roll.note(&t, 0);
    assert!(wah.x > c.x(540) && wah.x < c.x(545), "{wah:?}");
    assert!((wah.x + wah.width - c.x(810)).abs() < 3.0, "{wah:?}");
    // A press on an empty cell: a note added there, at its milliseconds.
    let cell = roll.cell(100, Row::Degree(3));
    let hit = roll.hit(cell.center(), &t).unwrap();
    assert_eq!(
        hit,
        roll::Hit::Cell {
            at: 100,
            row: Row::Degree(3)
        }
    );
    let Some(Action::Press {
        edit: Some(add), ..
    }) = roll::down(hit, 1, (&t, roll.axis()), None).say()
    else {
        panic!("a note added");
    };
    let mut added = m.clone();
    added.apply(&add).unwrap();
    let n = &notes(&added, 1).notes[0];
    assert_eq!(
        (n.secs, n.degree, n.hold),
        (0.1, Some(Degree::Of(3)), Some(0.005))
    );
    // Its end dragged: held to 0.9 s, in milliseconds.
    let end = Point::new(wah.x + wah.width - 1.0, wah.center_y());
    assert_eq!(roll.hit(end, &t), Some(roll::Hit::End(0)));
    let grip = roll::down(roll::Hit::End(0), 1, (&t, roll.axis()), None).grip();
    let mut held = Held::pressed(grip, end);
    let out = Point::new(c.x(900) + 1.0, end.y);
    let stretch = Edit::note(1, 0, NoteOp::Stretch(Some(360)));
    assert_eq!(
        held.moved(&roll, &m, out),
        Some(Action::Edit(stretch.clone()))
    );
    m.apply(&stretch).unwrap();
    assert_eq!(notes(&m, 1).notes[0].hold, Some(0.36));
    // Its body dragged four steps on and a row up.
    let t = notes(&m, 1).clone();
    let roll = Roll::local(Size::new(900.0, 600.0), &t, &v);
    let body = roll.note(&t, 0);
    let at = Point::new(body.x + 2.0, body.center_y());
    let grip = roll::down(roll::Hit::Note(0), 1, (&t, roll.axis()), None).grip();
    let mut held = Held::pressed(grip, at);
    let (w, h) = (roll.columns().width(), roll.row_height());
    let there = Point::new(at.x + 4.0 * w, at.y - h);
    let moved = Edit::note(
        1,
        0,
        NoteOp::Move {
            at: 560,
            row: Row::Degree(2),
        },
    );
    let said = held.moved(&roll, &m, there);
    assert!(
        matches!(&said, Some(Action::Press { focus, edit: Some(e) }) if focus.at == 560 && *e == moved),
        "{said:?}"
    );
    m.apply(&moved).unwrap();
    let n = &notes(&m, 1).notes[0];
    assert_eq!(
        (n.secs, n.degree, n.hold),
        (0.56, Some(Degree::Of(2)), Some(0.36))
    );
    // A drum's track timed by seconds: its one row.
    let ticks = notes(&m, 0);
    let roll = Roll::local(Size::new(900.0, 600.0), ticks, &v);
    let second = roll.note(ticks, 1);
    assert!(second.x > roll.columns().x(25) - 1.0 && second.x < roll.columns().x(30));
}
