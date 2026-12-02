use iced::mouse::Cursor;
use iced::{Color, Point, Rectangle, Size};
use jodel_rhythm::key::Key;

use super::keys::{Answer, Focus, On, Press};
use super::model::{is_tonic, Edit, Moment, Note, Reach, Tiers, Track, DEGREES};
use super::roll::{self, Down, Drag, Roll};
use super::scale::Scale;
use super::steps::{self, Hit, Lanes};
use super::{note_hand, Action, Columns, View};
use crate::gui::widgets::plate::Kind;
use crate::theme::{Theme, CLASSIC, THEMES};
use crate::tiers::Tier;

/// Whether an instrument of [`moment`]'s is a drum: the coins.
fn drum(instrument: &str) -> bool {
    instrument == "Coins"
}

/// A moment two bars long: a melody climbing (a chord on its first step),
/// and a drum.
fn moment() -> Moment {
    let mut melody = Track::new("Brass");
    melody.notes = vec![
        Note::new(0, 2, 1),
        Note::new(0, 2, 3),
        Note::new(4, 2, 5),
        Note::new(8, 4, 8),
    ];
    let mut coins = Track::new("Coins");
    coins.notes = (0..8).map(|k| Note::new(k * 4, 1, 1)).collect();
    Moment {
        name: "Rung: Amazing ×16".into(),
        steps: 32,
        tracks: vec![melody, coins],
    }
}

/// The editor's view of [`moment`]: new notes on degree 5, in `theme`.
fn view(theme: &'static Theme) -> View<'static> {
    View {
        degree: 5,
        drum: &drum,
        ..View::new(theme)
    }
}

fn bounds(w: f32, h: f32) -> Rectangle {
    Rectangle::new(Point::new(20.0, 40.0), Size::new(w, h))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

/// Steps across an area: where each starts, which one a point is on, the
/// boundary nearest, a note's bar a little short of its steps.
#[test]
fn columns_place_steps_across() {
    let c = Columns::new(bounds(320.0, 10.0), 32);
    assert!(near(c.width(), 10.0) && near(c.x(0), 20.0) && near(c.x(32), 340.0));
    assert_eq!(c.at(20.0), Some(0));
    assert_eq!(c.at(339.9), Some(31));
    assert_eq!((c.at(19.0), c.at(340.0)), (None, None));
    assert_eq!((c.edge_near(44.0), c.edge_near(46.0)), (2, 3));
    assert_eq!((c.edge_near(-99.0), c.edge_near(999.0)), (0, 32));
    let (x, w) = c.bar(4, 2);
    assert!(x > c.x(4) && x + w < c.x(6) && w > 18.0);
    assert_eq!(Columns::new(bounds(10.0, 1.0), 0).steps, 1);
}

/// The overview: a melodic note lies over its steps, the higher its degree
/// the higher in its row, within it; a drum's is a bead in its step's
/// middle; a press is on what is drawn there, in either frame.
#[test]
fn the_overview_lays_notes_where_their_steps_and_degrees_are() {
    let m = moment();
    let lanes = Lanes::window(bounds(1000.0, steps::height(2)), m.steps);
    let c = lanes.columns(0);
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
    assert!(high.width > 3.0 * c.width() && high.width < 4.0 * c.width());
    let coin = lanes.note(1, &m.tracks[1].notes[2], true);
    let cell = lanes.cell(1, 8);
    assert!(near(coin.center_x(), cell.center_x()) && near(coin.center_y(), cell.center_y()));
    assert!(near(coin.width, coin.height) && coin.width <= cell.width);
    // The same overview in its canvas's frame: everything moved by the
    // widget's place, a press found alike.
    let local = Lanes::local(Size::new(1000.0, steps::height(2)), m.steps);
    let moved = lanes.note(0, &brass.notes[2], false);
    let here = local.note(0, &brass.notes[2], false);
    assert!(near(moved.x - here.x, 20.0) && near(moved.y - here.y, 40.0));
    for (t, track) in m.tracks.iter().enumerate() {
        for n in &track.notes {
            let body = local.note(t, n, drum(&track.instrument));
            let at = Point::new(body.x + 1.0, body.center_y());
            assert_eq!(local.hit(at, 2), Some(Hit::Step(t, n.step)));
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
    let narrow = Lanes::window(bounds(600.0, steps::height(2)), m.steps);
    let (last, level) = (narrow.bead(0, Tier::COUNT - 1), narrow.level(0));
    assert!(level.x > last.x + last.width && level.x + level.width < narrow.grid(0).x);
    assert!(level.width >= 20.0);
}

/// A chord (notes on one step, as long) is drawn as one piece over all its
/// heights, so it never smears into one bar; a drum's notes each alone.
#[test]
fn a_chord_is_one_taller_piece() {
    let m = moment();
    let lanes = Lanes::window(bounds(1000.0, steps::height(2)), m.steps);
    let shapes: Vec<&[Note]> = steps::shapes(&m.tracks[0], false).collect();
    assert_eq!(shapes.len(), 3);
    assert_eq!(shapes[0], &m.tracks[0].notes[..2]);
    let chord = lanes.shape(0, shapes[0], false);
    let (low, high) = (
        lanes.note(0, &m.tracks[0].notes[0], false),
        lanes.note(0, &m.tracks[0].notes[1], false),
    );
    assert!(near(chord.y, high.y) && near(chord.y + chord.height, low.y + low.height));
    assert!(chord.height > low.height + 2.0);
    assert_eq!(steps::shapes(&m.tracks[1], true).count(), 8);
    // A chord of mixed lengths, close and wide: 1, 3 and 4 one piece as
    // long as the longest; 15 apart, its own; the next step's note alone.
    let mut wide = Track::new("Bell");
    wide.notes = vec![
        Note::new(0, 2, 1),
        Note::new(0, 6, 3),
        Note::new(0, 1, 4),
        Note::new(0, 4, 15),
        Note::new(1, 1, 8),
    ];
    let runs: Vec<&[Note]> = steps::shapes(&wide, false).collect();
    assert_eq!(
        runs,
        [&wide.notes[..3], &wide.notes[3..4], &wide.notes[4..]]
    );
    let close = lanes.shape(0, runs[0], false);
    assert!(near(
        close.width,
        lanes.note(0, &wide.notes[1], false).width
    ));
    let top = lanes.shape(0, runs[1], false);
    assert!(top.y + top.height < close.y, "15 stands clear above");
    // The cursor on the chord's short note's later step finds the run by
    // its long one.
    let m = Moment {
        tracks: vec![wide],
        ..moment()
    };
    let v = View {
        focus: Some(Focus {
            track: 0,
            step: 4,
            degree: 3,
        }),
        ..view(&CLASSIC)
    };
    let pieces = steps::pieces(&lanes, &m, &v, Cursor::Unavailable);
    let lit: Vec<_> = pieces
        .iter()
        .map(|p| p.numbers())
        .filter(|n| n.kind == Kind::Clay && n.glow.a > 0.0 && n.emit == 0.0)
        .collect();
    assert_eq!(lit.len(), 1);
    assert_eq!(lit[0].body, close);
}

/// The roll: fifteen rows, degree 15 at the top and 1 at the bottom, each
/// the point it is on; a note over its steps on its degree's row; a press
/// at a note's end takes its end, elsewhere its cell.
#[test]
fn the_roll_maps_degrees_to_rows_and_notes_to_cells() {
    let roll = Roll::window(bounds(900.0, 480.0), 32);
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
    let n = Note::new(8, 4, 8);
    let body = roll.note(&n);
    let (first, last) = (roll.cell(8, 8), roll.cell(11, 8));
    assert!(body.x >= first.x && body.x + body.width <= last.x + last.width);
    assert!(body.y >= first.y && body.y + body.height <= first.y + first.height);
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
    let w = roll.columns().width();
    assert_eq!(roll.len_to(8, roll.cell(13, 8).x + w * 0.4), 5);
    assert_eq!(roll.len_to(8, grid.x), 1);
    assert_eq!(roll.len_to(8, grid.x + 10.0 * grid.width), 24);
}

/// A press's path: what it is on, what that says, what the moment becomes.
/// A step's press toggles on the editor's degree; a name's chooses; a
/// roll's cell toggles its degree; a note's end held drags, each new
/// length said once.
#[test]
fn presses_say_what_they_are_on() {
    let mut m = moment();
    let v = view(&CLASSIC);
    let lanes = Lanes::local(Size::new(1000.0, steps::height(2)), m.steps);
    let empty = lanes.cell(0, 20).center();
    let Action::Edit(edit) = steps::action(lanes.hit(empty, 2).unwrap(), &v) else {
        panic!("an edit");
    };
    assert!(m.apply(&edit));
    assert!(m.tracks[0].notes.contains(&Note::new(20, 1, 5)));
    let name = Point::new(30.0, lanes.row(1).y + 10.0);
    assert_eq!(
        steps::action(lanes.hit(name, 2).unwrap(), &v),
        Action::Select { track: 1 }
    );
    assert_eq!(
        steps::action(Hit::Level(1, 0.25), &v),
        Action::Edit(Edit::Level {
            track: 1,
            level: 0.25
        })
    );
    let roll = Roll::local(Size::new(900.0, 480.0), m.steps);
    let notes = &m.tracks[0].notes;
    let cell = roll.cell(30, 9).center();
    let Down::Say(Action::Edit(toggle)) = roll::down(roll.hit(cell, notes).unwrap(), 0, notes)
    else {
        panic!("a toggle");
    };
    assert_eq!(
        toggle,
        Edit::Toggle {
            track: 0,
            step: 30,
            degree: 9,
            reach: Reach::Cell
        }
    );
    let long = roll.note(&notes[3]);
    let end = Point::new(long.x + long.width - 1.0, long.center_y());
    let Down::Drag(mut drag) = roll::down(roll.hit(end, notes).unwrap(), 0, notes) else {
        panic!("a drag");
    };
    assert_eq!(
        drag,
        Drag {
            track: 0,
            step: 8,
            degree: 8,
            len: 4
        }
    );
    assert_eq!(drag.to(4), None, "no length said twice");
    let six = drag.to(roll.len_to(8, roll.columns().x(14)));
    assert_eq!(
        six,
        Some(Edit::Stretch {
            track: 0,
            step: 8,
            degree: 8,
            len: 6
        })
    );
    assert_eq!(drag.to(6), None);
    assert!(m.apply(&six.unwrap()));
    assert_eq!(m.tracks[0].notes[3].len, 6);
}

/// Every key's degrees, spelled: a letter a degree from the tonic's, each
/// name's pitch the degree's note, one sharp or flat at most (E♭ minor's
/// C♭ and F♯ major's E♯ among them); the tonic in the middle of a voice.
#[test]
fn every_keys_degrees_are_spelled_in_it() {
    const LETTERS: &str = "CDEFGAB";
    const NATURAL: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
    let pitch = |name: &str| {
        let mut chars = name.chars();
        let letter = LETTERS.find(chars.next().unwrap()).unwrap();
        let rest: String = chars.collect();
        let (off, octave) = match rest.chars().next() {
            Some('♯') => (1, &rest['♯'.len_utf8()..]),
            Some('♭') => (-1, &rest['♭'.len_utf8()..]),
            _ => (0, rest.as_str()),
        };
        let octave: i32 = octave.parse().unwrap();
        (letter, (octave + 1) * 12 + NATURAL[letter] + off)
    };
    let mut spelled = Vec::new();
    for class in 0..24 {
        let key = Key {
            class,
            confidence: 1.0,
            tagged: false,
        };
        let scale = Scale::of(key);
        assert!((55..67).contains(&scale.midi(1)), "{}", key.name());
        let tonic = key.name().chars().next().unwrap();
        for d in 1..=DEGREES {
            let name = scale.name(d);
            let (letter, at) = pitch(&name);
            let first = LETTERS.find(tonic).unwrap();
            assert_eq!(
                letter,
                (first + usize::from(d - 1)) % 7,
                "{name} in {}",
                key.name()
            );
            assert_eq!(at, scale.midi(d), "{name} in {}", key.name());
            spelled.push((key.name(), name));
        }
    }
    let has = |key: &str, name: &str| spelled.iter().any(|(k, n)| k == key && n == name);
    assert!(has("E♭ minor", "C♭5") && has("F♯ major", "E♯5"));
    let a_minor = Scale::of(Key::on(9, true));
    assert_eq!(a_minor.label(1), "1 · A3");
    assert_eq!(a_minor.name(3), "C4");
    assert_eq!(Scale::of(Key::on(0, false)).name(1), "C4");
    assert_eq!(Scale::of(Key::on(7, true)).name(3), "B♭3");
    let tonics: Vec<u8> = (1..=DEGREES).filter(|&d| is_tonic(d)).collect();
    assert_eq!(tonics, [1, 8, 15]);
}

/// A step's press adds a note on the editor's degree and takes it away
/// again; on a step any note sounds on (a long note's later steps too, a
/// chord) it takes them all; the roll's takes only the one on its degree,
/// or adds one beside it (a chord).
#[test]
fn a_press_adds_and_takes_notes() {
    let mut m = moment();
    let toggle = |step, degree, reach| Edit::Toggle {
        track: 0,
        step,
        degree,
        reach,
    };
    assert!(m.apply(&toggle(2, 5, Reach::Step)));
    assert!(m.tracks[0].notes.contains(&Note::new(2, 1, 5)));
    assert!(m.apply(&toggle(2, 5, Reach::Step)));
    assert_eq!(m.tracks[0].sounding(2).count(), 0);
    assert!(
        m.apply(&toggle(1, 5, Reach::Step)),
        "the chord, on its second step"
    );
    assert_eq!(m.tracks[0].sounding(0).count(), 0);
    assert!(
        m.apply(&toggle(10, 1, Reach::Step)),
        "the long note, on its third"
    );
    assert_eq!(m.tracks[0].sounding(8).count(), 0);
    assert!(m.apply(&toggle(4, 7, Reach::Cell)));
    assert!(m.apply(&toggle(4, 5, Reach::Cell)));
    let at4: Vec<u8> = m.tracks[0].sounding(4).map(|n| n.degree).collect();
    assert_eq!(at4, [7]);
    assert!(!m.apply(&toggle(40, 8, Reach::Cell)), "past the end");
    assert_eq!(m.tracks[0].overlap(), None);
}

/// A note's end dragged: never under a step, never into the next note on
/// its degree, never past the end; moved a degree: within the two octaves,
/// never onto another note; tiers and level.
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
    assert!(m.tracks[0].note_at(0, 2).is_some());
    assert!(m.apply(&shift(16, 8, 30)));
    assert_eq!(m.tracks[0].notes.last().unwrap().degree, DEGREES);
    assert!(!m.apply(&shift(16, DEGREES, 1)), "the top already");
    assert_eq!(m.tracks[0].overlap(), None);
    let good = Tier::named("Good");
    assert!(m.apply(&Edit::Tier {
        track: 1,
        tier: good
    }));
    assert!(!m.tracks[1].tiers.has(good) && m.tracks[1].tiers.has(Tier::TOP));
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

/// The rule: two notes on one degree never sound at once. Found where it
/// is broken; kept through a long run of every edit, everywhere.
#[test]
fn no_two_notes_on_a_degree_sound_at_once() {
    let mut broken = Track::new("Bell");
    broken.notes = vec![Note::new(0, 4, 3), Note::new(2, 1, 3), Note::new(2, 1, 4)];
    assert_eq!(
        broken.overlap(),
        Some((Note::new(0, 4, 3), Note::new(2, 1, 3)))
    );
    let mut m = moment();
    let mut seed = 7_u32;
    let mut next = |n: u32| {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (seed >> 16) % n
    };
    for _ in 0..2_000 {
        let (step, degree) = (next(34) as u16, next(15) as u8 + 1);
        let edit = match next(4) {
            0 => Edit::Toggle {
                track: 0,
                step,
                degree,
                reach: if next(2) == 0 {
                    Reach::Step
                } else {
                    Reach::Cell
                },
            },
            1 => Edit::Stretch {
                track: 0,
                step,
                degree,
                len: next(12) as u16,
            },
            _ => Edit::Shift {
                track: 0,
                step,
                degree,
                by: next(5) as i8 - 2,
            },
        };
        m.apply(&edit);
        assert_eq!(m.tracks[0].overlap(), None, "{edit:?}");
        assert!(m.tracks[0].notes.iter().all(|n| n.end() <= m.steps));
    }
}

/// The keys: arrows move the cursor over steps and tracks (the overview)
/// or degrees (the roll), within the moment; enter toggles there; `+`/`-`
/// move the note a degree, the cursor with it; shift with the arrows makes
/// it longer or shorter.
#[test]
fn keys_move_the_cursor_and_edit_where_it_is() {
    let mut m = moment();
    let start = Focus::start(0, 5);
    let left = start.press(Press::Left, On::Steps, 5, &m);
    assert_eq!(
        left,
        Answer {
            focus: start,
            edit: None
        }
    );
    let down = start.press(Press::Down, On::Steps, 5, &m).focus;
    assert_eq!((down.track, down.degree), (1, 1), "onto the coin there");
    assert_eq!(down.press(Press::Down, On::Steps, 5, &m).focus, down);
    let up = Focus { degree: 1, ..start }
        .press(Press::Up, On::Roll, 5, &m)
        .focus;
    assert_eq!(up.degree, 2);
    let end = Focus { step: 31, ..start }
        .press(Press::Right, On::Roll, 5, &m)
        .focus;
    assert_eq!(end.step, 31);
    // On the chord's top note in the roll: up a degree, then longer.
    let on = Focus {
        track: 0,
        step: 1,
        degree: 3,
    };
    let raised = on.press(Press::Raise, On::Roll, 5, &m);
    assert_eq!(raised.focus.degree, 4);
    assert!(m.apply(&raised.edit.unwrap()));
    let longer = raised.focus.press(Press::Longer, On::Roll, 5, &m);
    assert!(m.apply(&longer.edit.unwrap()));
    let len = |m: &Moment| m.tracks[0].notes[m.tracks[0].note_at(0, 4).unwrap()].len;
    assert_eq!(len(&m), 3);
    // Down a degree again, and shorter twice: one step at least.
    let lowered = longer.focus.press(Press::Lower, On::Roll, 5, &m);
    assert_eq!(lowered.focus.degree, 3);
    assert!(m.apply(&lowered.edit.unwrap()));
    for _ in 0..2 {
        let shorter = lowered.focus.press(Press::Shorter, On::Roll, 5, &m);
        m.apply(&shorter.edit.unwrap());
    }
    assert_eq!(m.tracks[0].notes[m.tracks[0].note_at(0, 3).unwrap()].len, 1);
    // In the overview, + on a step with a note but not on the cursor's
    // degree takes the note there.
    let off = Focus { degree: 12, ..on };
    let shifted = off.press(Press::Raise, On::Steps, 5, &m);
    assert!(shifted.edit.is_some());
    assert!(off.press(Press::Raise, On::Roll, 5, &m).edit.is_none());
    // Enter in the overview on an empty step: the editor's degree.
    let added = Focus { step: 20, ..start }.press(Press::Enter, On::Steps, 6, &m);
    assert!(m.apply(&added.edit.unwrap()));
    assert!(m.tracks[0].notes.contains(&Note::new(20, 1, 6)));
    assert_eq!(added.focus.degree, 6);
    // Nothing there: + and shift+arrows only keep the cursor.
    let none = Focus { step: 30, ..start };
    for press in [Press::Raise, Press::Lower, Press::Longer, Press::Shorter] {
        assert_eq!(
            none.press(press, On::Steps, 5, &m),
            Answer {
                focus: none,
                edit: None
            }
        );
    }
}

/// The note the cursor is on glows, in the overview and in the roll; a
/// track chosen is stitched; the tiers' LEDs are lit in the theme's
/// colours.
#[test]
fn the_cursors_note_glows_and_the_tiers_wear_the_theme() {
    let m = moment();
    let v = View {
        selected: Some(0),
        focus: Some(Focus {
            track: 0,
            step: 4,
            degree: 5,
        }),
        ..view(&CLASSIC)
    };
    let lanes = Lanes::window(bounds(1000.0, steps::height(2)), m.steps);
    let pieces = steps::pieces(&lanes, &m, &v, Cursor::Unavailable);
    let glowing: Vec<_> = pieces
        .iter()
        .map(|p| p.numbers())
        .filter(|n| n.glow.a > 0.0 && n.kind == Kind::Clay && n.emit == 0.0)
        .collect();
    assert_eq!(glowing.len(), 1);
    assert_eq!(glowing[0].body, lanes.note(0, &m.tracks[0].notes[2], false));
    assert!(
        pieces.iter().any(|p| p.numbers().thread.a > 0.0),
        "the chosen row stitched"
    );
    let roll = Roll::window(bounds(900.0, 480.0), m.steps);
    let pieces = roll::pieces(&roll, &m, 0, &v, Cursor::Unavailable);
    let glowing: Vec<_> = pieces.iter().filter(|p| p.numbers().glow.a > 0.0).collect();
    assert_eq!(glowing.len(), 1);
    assert_eq!(glowing[0].numbers().body, roll.note(&m.tracks[0].notes[2]));
    // A theme of its own tier colours: the lit LEDs wear them.
    let other = THEMES
        .into_iter()
        .find(|t| {
            Tier::ALL
                .iter()
                .any(|&tier| t.color(tier) != tier.spec().color)
        })
        .expect("a theme with tier colours of its own");
    let lit = |theme: &'static Theme| -> Vec<Color> {
        let p = steps::pieces(&lanes, &m, &view(theme), Cursor::Unavailable);
        p.iter()
            .map(|p| p.numbers())
            // The tiers' LEDs glow round; the level's keep inside.
            .filter(|n| n.emit > 0.5 && n.glow.a > 0.0)
            .map(|n| n.fill)
            .collect()
    };
    let (mine, theirs) = (lit(&CLASSIC), lit(other));
    assert_eq!(mine.len(), 2 * Tier::COUNT, "every tier lit on both tracks");
    assert_ne!(mine, theirs);
    let [r, g, b] = other.color(Tier::ALL[0]);
    let on = crate::gui::look::lit(Color::from_rgb(r, g, b), 0.08);
    let good = theirs[0];
    assert!(near(good.r, on.r) && near(good.g, on.g) && near(good.b, on.b));
}

/// A note's hand is its own, made of what it is (its track, step and
/// degree): an unrelated note toggled leaves every other note's hand.
#[test]
fn a_notes_hand_stays_while_others_come_and_go() {
    let mut m = moment();
    let v = view(&CLASSIC);
    let roll = Roll::window(bounds(900.0, 480.0), m.steps);
    let hands = |m: &Moment| -> Vec<u32> {
        roll::pieces(&roll, m, 0, &v, Cursor::Unavailable)
            .iter()
            .filter(|p| p.numbers().kind == Kind::Clay)
            .map(|p| p.numbers().seed)
            .collect()
    };
    let before = hands(&m);
    let expected: Vec<u32> = m.tracks[0]
        .notes
        .iter()
        .map(|n| note_hand(0, n.step, n.degree))
        .collect();
    assert_eq!(before, expected);
    assert!(m.apply(&Edit::Toggle {
        track: 0,
        step: 2,
        degree: 9,
        reach: Reach::Cell,
    }));
    let after = hands(&m);
    assert_eq!(after.len(), before.len() + 1);
    assert!(before.iter().all(|h| after.contains(h)));
    let mut all = expected.clone();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), expected.len(), "each note a hand of its own");
}
