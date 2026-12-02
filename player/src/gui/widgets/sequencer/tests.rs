use iced::mouse::Cursor;
use iced::{Point, Rectangle, Size};
use jodel_rhythm::key::Key;

use super::model::{Answer, Edit, Focus, Moment, Note, On, Press, Tiers, Track, DEGREES};
use super::roll::{self, Roll};
use super::scale::Scale;
use super::steps::{self, Hit, Lanes};
use super::View;
use crate::tiers::Tier;

/// A moment two bars long: a melody climbing (a chord on its first step),
/// and a drum.
fn moment() -> Moment {
    let mut melody = Track::new("Brass");
    melody.degree = 5;
    melody.notes = vec![
        Note::new(0, 2, 1),
        Note::new(0, 2, 3),
        Note::new(4, 2, 5),
        Note::new(8, 4, 8),
    ];
    let mut coins = Track::new("Coins");
    coins.drum = true;
    coins.notes = (0..8).map(|k| Note::new(k * 4, 1, 1)).collect();
    Moment {
        name: "Rung: Amazing ×16".into(),
        steps: 32,
        tracks: vec![melody, coins],
    }
}

fn bounds(w: f32, h: f32) -> Rectangle {
    Rectangle::new(Point::new(20.0, 40.0), Size::new(w, h))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

/// The overview: a step's cell is a 32nd of the steps' width; a melodic
/// note lies over its steps, the higher its degree the higher in its row,
/// within it; a drum's is a bead in its step's middle; a press is on what
/// is drawn there.
#[test]
fn the_overview_lays_notes_where_their_steps_and_degrees_are() {
    let m = moment();
    let lanes = Lanes::new(bounds(1000.0, steps::height(2)), m.steps);
    let w = lanes.step_width();
    assert!(near(
        lanes.cell(0, 31).x + w,
        lanes.grid(0).x + lanes.grid(0).width
    ));
    let brass = &m.tracks[0];
    let low = lanes.note(0, &brass.notes[0], false);
    let high = lanes.note(0, &brass.notes[3], false);
    let row = lanes.grid(0);
    assert!(high.y < low.y, "higher degrees higher");
    assert!(
        near(low.y + low.height, row.y + row.height),
        "degree 1 at the bottom"
    );
    let top = lanes.note(0, &Note::new(0, 1, DEGREES), false);
    assert!(near(top.y, row.y), "the last degree at the top");
    assert!(low.x > lanes.step_x(0) && low.x < lanes.step_x(0) + 3.0);
    assert!(
        high.width > 3.0 * w && high.width < 4.0 * w,
        "{}",
        high.width
    );
    let coin = lanes.note(1, &m.tracks[1].notes[2], true);
    let cell = lanes.cell(1, 8);
    assert!(near(coin.center_x(), cell.center_x()) && near(coin.center_y(), cell.center_y()));
    assert!(near(coin.width, coin.height) && coin.width <= cell.width);
    for (t, track) in m.tracks.iter().enumerate() {
        for n in &track.notes {
            let body = lanes.note(t, n, track.drum);
            let at = Point::new(body.x + 1.0, body.center_y());
            assert_eq!(lanes.hit(at, 2), Some(Hit::Step(t, n.step)));
        }
    }
    let bead = lanes.bead(1, 3).center();
    assert_eq!(
        lanes.hit(bead, 2),
        Some(Hit::Tier(1, Tier::named("Amazing")))
    );
    let level = lanes.level(0);
    let full = Point::new(level.x + level.width, level.center_y());
    assert_eq!(lanes.hit(full, 2), Some(Hit::Level(0, 1.0)));
    let name = Point::new(lanes.row(0).x + 20.0, lanes.row(0).y + 12.0);
    assert_eq!(lanes.hit(name, 2), Some(Hit::Name(0)));
    assert_eq!(lanes.hit(Point::new(30.0, 0.0), 2), None);
    // Narrow, the level keeps clear of the tiers and inside the names.
    let narrow = Lanes::new(bounds(600.0, steps::height(2)), m.steps);
    let (last, level) = (narrow.bead(0, Tier::COUNT - 1), narrow.level(0));
    assert!(level.x > last.x + last.width && level.x + level.width < narrow.grid(0).x);
    assert!(level.width >= 20.0);
}

/// The roll: fifteen rows, degree 15 at the top and 1 at the bottom, each
/// the point it is on; a note over its steps on its degree's row; a press
/// at a note's end takes its end, elsewhere its cell.
#[test]
fn the_roll_maps_degrees_to_rows_and_notes_to_cells() {
    let roll = Roll::new(bounds(900.0, 480.0), 32);
    let grid = roll.grid();
    assert!(near(roll.row(DEGREES).y, grid.y));
    assert!(near(
        roll.row(1).y + roll.row(1).height,
        grid.y + grid.height
    ));
    for d in 1..=DEGREES {
        let row = roll.row(d);
        assert_eq!(roll.degree_at(row.center_y()), Some(d));
        if d > 1 {
            assert!(near(roll.row(d - 1).y, row.y + row.height), "{d}");
        }
    }
    assert_eq!(roll.degree_at(grid.y - 1.0), None);
    assert_eq!(roll.step_at(grid.x + grid.width + 1.0), None);
    let n = Note::new(8, 4, 8);
    let body = roll.note(&n);
    let (first, last) = (roll.cell(8, 8), roll.cell(11, 8));
    assert!(body.x >= first.x && body.x + body.width <= last.x + last.width);
    assert!(body.y >= first.y && body.y + body.height <= first.y + first.height);
    assert!(body.width > 3.5 * roll.step_width());
    let notes = [n, Note::new(8, 1, 3)];
    let end = Point::new(body.x + body.width - 2.0, body.center_y());
    assert_eq!(
        roll.hit(end, &notes),
        Some(roll::Hit::End { step: 8, degree: 8 })
    );
    let middle = Point::new(body.x + 4.0, body.center_y());
    assert_eq!(
        roll.hit(middle, &notes),
        Some(roll::Hit::Cell { step: 8, degree: 8 })
    );
    // Dragged a step and a half on, its end lands on the nearest step.
    let to = roll.cell(13, 8).x + roll.step_width() * 0.4;
    assert_eq!(roll.len_to(8, to), 5);
    assert_eq!(roll.len_to(8, grid.x), 1);
    assert_eq!(roll.len_to(8, grid.x + 10.0 * grid.width), 24);
}

/// The rows' notes are spelled in the key, a letter a degree, the tonic
/// in the middle of a voice.
#[test]
fn degrees_are_named_in_the_songs_key() {
    let named = |tonic: u8, minor: bool, degrees: &[u8]| {
        let scale = Scale::of(Key::on(tonic, minor));
        degrees.iter().map(|&d| scale.name(d)).collect::<Vec<_>>()
    };
    let a_minor = Scale::of(Key::on(9, true));
    assert_eq!(a_minor.label(1), "1 · A3");
    assert_eq!(a_minor.key_name(), "A minor");
    assert_eq!(
        named(9, true, &[1, 2, 3, 7, 8, 15]),
        ["A3", "B3", "C4", "G4", "A4", "A5"]
    );
    assert_eq!(named(0, false, &[1, 3, 7, 8]), ["C4", "E4", "B4", "C5"]);
    assert_eq!(named(3, false, &[1, 4, 7, 8]), ["E♭4", "A♭4", "D5", "E♭5"]);
    assert_eq!(named(6, false, &[1, 7]), ["F♯4", "E♯5"]);
    assert_eq!(named(7, true, &[1, 3, 6]), ["G3", "B♭3", "E♭4"]);
    assert_eq!(named(1, true, &[1, 3]), ["C♯4", "E4"]);
    assert_eq!(Scale::of(Key::on(9, true)).midi(1), 57);
    assert_eq!(Scale::of(Key::on(9, false)).midi(3), 61);
    let tonics: Vec<u8> = (1..=DEGREES).filter(|&d| Scale::tonic(d)).collect();
    assert_eq!(tonics, [1, 8, 15]);
}

/// A step's press adds a note on the track's own degree and takes it away
/// again; on a step with notes it takes them all (a chord too); the roll's
/// takes only the one on its degree, or adds one beside it (a chord).
#[test]
fn a_press_adds_and_takes_notes() {
    let mut m = moment();
    let toggle = |step, degree| Edit::Toggle {
        track: 0,
        step,
        degree,
    };
    assert!(m.apply(&toggle(2, None)));
    assert!(m.tracks[0].notes.contains(&Note::new(2, 1, 5)));
    assert!(m.apply(&toggle(2, None)));
    assert!(!m.tracks[0].notes.iter().any(|n| n.step == 2));
    // The chord on step 0, sounding on step 1 too: both taken.
    assert!(m.apply(&toggle(1, None)));
    assert!(!m.tracks[0].notes.iter().any(|n| n.covers(0)));
    // The roll: a note on degree 8 at step 9 (inside the long one) goes;
    // one on degree 10 there joins the chord.
    assert!(m.apply(&toggle(4, Some(7))));
    assert!(m.apply(&toggle(4, Some(5))));
    let at4: Vec<u8> = m.tracks[0]
        .notes
        .iter()
        .filter(|n| n.step == 4)
        .map(|n| n.degree)
        .collect();
    assert_eq!(at4, [7]);
    assert!(m.apply(&toggle(9, Some(8))));
    assert!(m.tracks[0].note_at(9, Some(8)).is_none());
    assert!(!m.apply(&toggle(40, Some(8))), "past the end");
    let dot = Edit::Toggle {
        track: 1,
        step: 2,
        degree: None,
    };
    assert!(m.apply(&dot));
    assert_eq!(m.tracks[1].notes[1], Note::new(2, 1, 1));
}

/// A note's end dragged: never under a step, never into the next note on
/// its degree, never past the end; moved a degree: within the two octaves,
/// never onto another note.
#[test]
fn notes_stretch_and_move_within_their_room() {
    let mut m = moment();
    m.tracks[0].notes.push(Note::new(16, 2, 8));
    let stretch = |step, len| Edit::Stretch {
        track: 0,
        step,
        degree: 8,
        len,
    };
    assert!(m.apply(&stretch(9, 6)));
    assert_eq!(m.tracks[0].notes[3].len, 6);
    assert!(m.apply(&stretch(8, 20)));
    assert_eq!(
        m.tracks[0].notes[3].len, 8,
        "up to the next note on its degree"
    );
    assert!(m.apply(&stretch(17, 40)));
    assert_eq!(m.tracks[0].notes[4], Note::new(16, 16, 8), "up to the end");
    assert!(m.apply(&stretch(8, 0)));
    assert_eq!(m.tracks[0].notes[3].len, 1);
    assert!(!m.apply(&stretch(3, 2)), "no note there");
    let shift = |step, degree, by| Edit::Shift {
        track: 0,
        step,
        degree,
        by,
    };
    assert!(!m.apply(&shift(0, 1, 2)), "onto the chord's other note");
    assert!(m.apply(&shift(0, 1, 1)));
    assert!(m.tracks[0].note_at(0, Some(2)).is_some());
    assert!(m.apply(&shift(16, 8, 30)));
    assert_eq!(m.tracks[0].notes.last().unwrap().degree, DEGREES);
    assert!(!m.apply(&shift(16, DEGREES, 1)), "the top already");
    let edit = shift(4, 5, -1);
    assert_eq!(
        edit.focus(&m),
        Some(Focus {
            track: 0,
            step: 4,
            degree: 4
        })
    );
    assert!(m.apply(&Edit::Tier {
        track: 1,
        tier: Tier::named("Good"),
    }));
    assert!(!m.tracks[1].tiers.has(Tier::named("Good")));
    assert!(m.tracks[1].tiers.has(Tier::named("Diva")));
    assert!(m.apply(&Edit::Level {
        track: 1,
        level: 1.4,
    }));
    assert_eq!(m.tracks[1].level, 1.0);
    assert_eq!(
        Tiers::from(Tier::named("Amazing")),
        Tiers::of([Tier::named("Amazing"), Tier::TOP])
    );
}

/// The keys: arrows move the cursor over steps and tracks (the overview)
/// or degrees (the roll), within the moment; enter toggles there; `+`/`-`
/// move the note a degree, the cursor with it; shift with the arrows makes
/// it longer or shorter.
#[test]
fn keys_move_the_cursor_and_edit_where_it_is() {
    let mut m = moment();
    let start = Focus::start(&m, 0);
    assert_eq!(start.degree, 5);
    let left = start.press(Press::Left, On::Steps, &m);
    assert_eq!(
        left,
        Answer {
            focus: start,
            edit: None
        }
    );
    let down = start.press(Press::Down, On::Steps, &m).focus;
    assert_eq!((down.track, down.degree), (1, 1));
    assert_eq!(down.press(Press::Down, On::Steps, &m).focus, down);
    let up = Focus { degree: 1, ..start }
        .press(Press::Up, On::Roll, &m)
        .focus;
    assert_eq!(up.degree, 2);
    let end = Focus { step: 31, ..start }
        .press(Press::Right, On::Roll, &m)
        .focus;
    assert_eq!(end.step, 31);
    // On the chord's top note in the roll: up a degree, then longer.
    let on = Focus {
        track: 0,
        step: 1,
        degree: 3,
    };
    let raised = on.press(Press::Raise, On::Roll, &m);
    assert_eq!(raised.focus.degree, 4);
    assert!(m.apply(&raised.edit.unwrap()));
    let longer = raised.focus.press(Press::Longer, On::Roll, &m);
    assert!(m.apply(&longer.edit.unwrap()));
    assert_eq!(
        m.tracks[0].notes[m.tracks[0].note_at(0, Some(4)).unwrap()].len,
        3
    );
    // Enter in the overview on an empty step: the track's own degree.
    let empty = Focus { step: 20, ..start };
    let added = empty.press(Press::Enter, On::Steps, &m);
    assert!(m.apply(&added.edit.unwrap()));
    assert!(m.tracks[0].notes.contains(&Note::new(20, 1, 5)));
    // Nothing there: + and shift+arrows only keep the cursor.
    let none = Focus { step: 30, ..start }.press(Press::Raise, On::Steps, &m);
    assert_eq!(none.edit, None);
}

/// The note the cursor is on glows, in the overview and in the roll; a
/// track chosen is stitched; each note and bead by a hand of its own.
#[test]
fn the_cursors_note_glows_and_every_piece_is_its_own() {
    let m = moment();
    let view = View {
        selected: Some(0),
        focus: Some(Focus {
            track: 0,
            step: 4,
            degree: 5,
        }),
    };
    let lanes = Lanes::new(bounds(1000.0, steps::height(2)), m.steps);
    let pieces = steps::pieces(&lanes, &m, view, Cursor::Unavailable);
    let glowing: Vec<_> = pieces
        .iter()
        .map(|p| p.numbers())
        .filter(|n| {
            n.glow.a > 0.0 && n.kind == crate::gui::widgets::plate::Kind::Clay && n.emit == 0.0
        })
        .collect();
    assert_eq!(glowing.len(), 1);
    assert_eq!(glowing[0].body, lanes.note(0, &m.tracks[0].notes[2], false));
    assert!(
        pieces.iter().any(|p| p.numbers().thread.a > 0.0),
        "the chosen row stitched"
    );
    let mut seeds: Vec<u32> = pieces.iter().map(|p| p.numbers().seed).collect();
    let all = seeds.len();
    seeds.sort_unstable();
    seeds.dedup();
    assert!(
        seeds.len() * 10 >= all * 9,
        "{} hands for {all} pieces",
        seeds.len()
    );
    let roll = Roll::new(bounds(900.0, 480.0), m.steps);
    let pieces = roll::pieces(&roll, &m, 0, view, Cursor::Unavailable);
    let glowing: Vec<_> = pieces
        .iter()
        .map(|p| p.numbers())
        .filter(|n| n.glow.a > 0.0)
        .collect();
    assert_eq!(glowing.len(), 1);
    assert_eq!(glowing[0].body, roll.note(&m.tracks[0].notes[2]));
}
