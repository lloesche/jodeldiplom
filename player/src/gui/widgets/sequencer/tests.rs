use iced::mouse::Cursor;
use iced::{Point, Rectangle, Size};
use jodel_rhythm::key::Key;

use super::roll::{self, Down, Drag, Grip, Held, Roll};
use super::scale::Rows;
use super::steps::{self, Hit, Lanes};
use super::{note_hand, Action, Columns, Focus, On, Row, Span, View};
use crate::moment::edit::{Edit, NoteOp, Reach, TrackOp};
use crate::moment::{Degree, Moment, Notes, Scale};
use crate::theme::CLASSIC;
use crate::tiers::Tier;

/// A moment of a melody (a chord on its first step, a held note, a range,
/// two notes on one pitch at tiers apart), a drum, and a clink off the
/// grid.
fn moment() -> Moment {
    Moment::read(
        "test",
        "lands = \"now\"
[[track]]
kind = \"notes\"
instrument = \"Pluck\"
notes = [
  { degree = 1, len = 480 },
  { degree = 3, len = 480 },
  { step = 480, degree = [6, 9] },
  { step = 960, degree = 5, tiers = [\"Good\"] },
  { step = 960, degree = 5, tiers = [\"Great\"] },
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

fn view(m: &Moment) -> View {
    View {
        key: Some(Key::on(9, true)),
        ..View::new(&CLASSIC, m)
    }
}

fn bounds(w: f32, h: f32) -> Rectangle {
    Rectangle::new(Point::new(20.0, 40.0), Size::new(w, h))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

fn notes(m: &Moment, t: usize) -> &Notes {
    m.tracks()[t].grid().unwrap()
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

/// The overview: a note lies over its steps at its degree's height (a
/// range over all of its), a drum's is a bead in its step's middle; a
/// press on a step toggles notes at the track's pitch and puts the cursor
/// there; on an LED toggles its tier (none's first); a row off the grid
/// chooses its track.
#[test]
fn the_overview_lays_notes_and_says_what_is_pressed() {
    let m = moment();
    let v = view(&m);
    let lanes = Lanes::window(bounds(1000.0, steps::height(3, false)), &v);
    let t = notes(&m, 0);
    let low = lanes.note(0, t, &t.notes[0]);
    let third = lanes.note(0, t, &t.notes[1]);
    let range = lanes.note(0, t, &t.notes[2]);
    let top = lanes.note(0, t, &t.notes[5]);
    assert!(third.y < low.y && top.y < range.y && range.height > low.height * 1.5);
    assert!(near(low.x, third.x) && low.width > 2.0 * range.width);
    let g = lanes.grid(0);
    assert!(g.contains(top.position()) && g.y + g.height >= low.y + low.height - 0.01);
    let drum = notes(&m, 1);
    let bead = lanes.note(1, drum, &drum.notes[0]);
    let cell = lanes.cell(1, 0);
    assert!(near(bead.center_x(), cell.center_x()) && near(bead.width, bead.height));
    // Presses.
    let hit = |p: Point| lanes.hit(p, &m);
    let at = lanes.cell(0, 2640).center();
    assert_eq!(hit(at), Some(Hit::Step(0, 2640)));
    let pressed = steps::action(Hit::Step(0, 2640), &m, &v);
    let want = Action::Press {
        focus: Focus {
            track: 0,
            tick: 2640,
            row: Row::Degree(1),
        },
        on: On::Steps,
        edit: Some(Edit::track(
            0,
            TrackOp::Toggle {
                step: 2640,
                width: v.span.res,
                row: Row::Degree(1),
                reach: Reach::Step,
            },
        )),
    };
    assert_eq!(pressed, want);
    assert_eq!(hit(lanes.bead(1, 0).center()), Some(Hit::Tier(1, None)));
    assert_eq!(
        hit(lanes.bead(1, 1).center()),
        Some(Hit::Tier(1, Some(Tier::ALL[0])))
    );
    assert!(matches!(
        hit(lanes.level(0).unwrap().center()),
        Some(Hit::Level(0, _))
    ));
    assert_eq!(hit(lanes.grid(2).center()), Some(Hit::Name(2)));
    assert_eq!(
        steps::action(Hit::Name(2), &m, &v),
        Action::Select { track: 2 }
    );
    // In the canvas's own frame the same.
    let local = Lanes::local(Size::new(1000.0, steps::height(3, false)), &v);
    let p = local.cell(0, 240).center();
    assert_eq!(local.hit(p, &m), Some(Hit::Step(0, 240)));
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
/// two on one pitch at tiers apart each half its row); a press on a note's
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
            tick: 240,
            row: Row::Degree(12)
        })
    );
    let res = v.span.res;
    match roll::down(roll::Hit::End(0), 0, t, None, res) {
        Down {
            say: None,
            grip: Some(Grip::End(mut d)),
        } => {
            assert_eq!(
                d,
                Drag {
                    track: 0,
                    note: 0,
                    tick: 0,
                    len: Some(480)
                }
            );
            assert_eq!(d.to(Some(480)), None);
            assert_eq!(
                d.to(Some(720)),
                Some(Edit::note(0, 0, NoteOp::Stretch(Some(720))))
            );
            assert_eq!(d.to(None), Some(Edit::note(0, 0, NoteOp::Stretch(None))));
        }
        other => panic!("{other:?}"),
    }
    // A press on a note chooses it, the one under the cursor too: it is
    // never taken away.
    let on = |focus| roll::down(roll::Hit::Note(1), 0, t, focus, res);
    assert!(matches!(
        on(None),
        Down {
            say: Some(Action::Press { edit: None, .. }),
            grip: Some(Grip::Body(_)),
        }
    ));
    v.focus = Some(Focus {
        track: 0,
        tick: 0,
        row: Row::Degree(3),
    });
    assert_eq!(
        on(v.focus).say,
        Some(Action::Press {
            focus: v.focus.unwrap(),
            on: On::Roll,
            edit: None,
        })
    );
    assert_eq!(roll.len_to(0, roll.columns().x(960)), Some(960));
    assert_eq!(roll.len_to(0, roll.columns().x(res)), Some(res));
    assert_eq!(roll.len_to(0, roll.columns().x(0)), None);
}

/// A track of one-shots (one on the first step, one a bar on) and a
/// held one a sixty-fourth long: the grid in sixty-fourths.
fn shots() -> Moment {
    Moment::read(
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
    let grip = roll::down(roll::Hit::End(0), 0, t, None, v.span.res)
        .grip
        .unwrap();
    let mut held = Held::take(grip, end);
    let nudge = Point::new(end.x + 2.0, end.y + 1.0);
    assert_eq!(
        held.moved(&roll, &m, nudge),
        Some(None),
        "a press that stays"
    );
    assert_eq!(held.moved(&roll, &m, end), Some(None));
    let c = roll.columns();
    let out = Point::new(c.x(180) + 1.0, end.y);
    assert_eq!(
        held.moved(&roll, &m, out),
        Some(Some(Action::Edit(Edit::note(
            0,
            0,
            NoteOp::Stretch(Some(180))
        ))))
    );
    let fine = Point::new(c.x(60) + 1.0, end.y);
    assert_eq!(
        held.moved(&roll, &m, fine),
        Some(Some(Action::Edit(Edit::note(
            0,
            0,
            NoteOp::Stretch(Some(60))
        ))))
    );
    let back = Point::new(c.x(0) + 2.0, end.y);
    assert_eq!(
        held.moved(&roll, &m, back),
        Some(Some(Action::Edit(Edit::note(0, 0, NoteOp::Stretch(None)))))
    );
    assert_eq!(held.moved(&roll, &m, back), Some(None), "the same length");
    assert_eq!(Held::default().moved(&roll, &m, back), None, "nothing held");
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
    let grip = roll::down(roll::Hit::Note(0), 0, &t, None, v.span.res)
        .grip
        .unwrap();
    let mut held = Held::take(grip, at);
    assert_eq!(
        held.moved(&roll, &m, Point::new(at.x + 1.0, at.y)),
        Some(None)
    );
    let (w, h) = (roll.columns().width(), roll.row_height());
    // Eight sixty-fourths on and two rows up.
    let there = Point::new(at.x + 8.0 * w, at.y - 2.0 * h);
    let said = held.moved(&roll, &m, there).flatten();
    let edit = Edit::note(
        0,
        0,
        NoteOp::Move {
            step: 480,
            row: Row::Degree(3),
        },
    );
    assert_eq!(
        said,
        Some(Action::Press {
            focus: Focus {
                track: 0,
                tick: 480,
                row: Row::Degree(3)
            },
            on: On::Roll,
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
    assert_eq!(held.moved(&roll, &m, onto), Some(None));
    // On past it, it goes on from where it last fitted.
    let past = Point::new(at.x + 20.0 * w, at.y);
    let said = held.moved(&roll, &m, past).flatten();
    assert!(
        matches!(
            said,
            Some(Action::Press {
                focus: Focus { tick: 1200, .. },
                ..
            })
        ),
        "{said:?}"
    );
}

/// The overview: a press on a step with a note chooses it, taking
/// nothing away; the level's LEDs set the level on its step.
#[test]
fn the_overview_chooses_notes_and_snaps_the_level() {
    let m = moment();
    let v = view(&m);
    assert_eq!(
        steps::action(Hit::Step(0, 0), &m, &v),
        Action::Press {
            focus: Focus {
                track: 0,
                tick: 0,
                row: Row::Degree(1)
            },
            on: On::Steps,
            edit: None,
        }
    );
    let Action::Edit(Edit::Track {
        op: TrackOp::Param { value, .. },
        ..
    }) = steps::action(Hit::Level(0, 0.734_126_9), &m, &v)
    else {
        panic!("a level");
    };
    let k = crate::moment::knobs::knobs(&m.tracks()[0])[crate::moment::knobs::LEVEL];
    assert_eq!(value, k.at(0.734_126_9));
    assert!(value != f64::from(0.734_126_9_f32));
    let digits = format!("{value}");
    assert!(digits.len() <= 5, "{digits}");
}

/// The pieces: a row and its beats a track, its LEDs, its notes, a chip's
/// LEDs on a note in the roll; a note's hand stays while another goes.
#[test]
fn the_pieces_are_the_moment_s() {
    let mut m = moment();
    let v = view(&m);
    let lanes = Lanes::window(bounds(1000.0, steps::height(3, false)), &v);
    let all = steps::pieces(&lanes, &m, &v, Cursor::Unavailable);
    let beats = usize::from(v.span.steps() / v.span.per_beat());
    let leds = Tier::COUNT + 1;
    let level = |p: &[crate::gui::widgets::Piece]| p.len();
    // Two grid rows (felt, beats, LEDs, a level's run, notes) and a row
    // off the grid (felt and LEDs).
    assert!(level(&all) > 2 * (1 + beats + leds) + 8 + 1 + leds);
    let t = notes(&m, 0);
    let roll = Roll::window(bounds(900.0, 600.0), t, &v);
    let pieces = roll::pieces(&roll, t, 0, &v, Cursor::Unavailable);
    let tonics = 3;
    let chips = 2;
    assert_eq!(
        pieces.len(),
        1 + usize::from(v.span.steps() / v.span.per_beat()) + tonics + t.notes.len() + chips
    );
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
