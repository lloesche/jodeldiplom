//! Where an editor of a jingle looks and the keys' cursor in it: the
//! grid it shows ([`Span`]: from the earliest lead-in to the bar after its
//! last note, in steps fine enough for every note, a sixteenth, a
//! thirty-second or a sixty-fourth) and the cursor ([`Focus`]) with what a
//! key asks there ([`Focus::press`]: it moves, or an [`Edit`] is made
//! where it is). The window binds the keys (arrows, `enter`, `+`/`-`,
//! shift with the arrows) to a [`Press`].

use super::edit::{Edit, NoteOp, Reach, Row, TrackOp, BAR};
use super::{Jingle, Notes, Track, TICKS};

/// A beat's ticks.
const BEAT: i32 = 4 * TICKS;

/// The grid an editor shows of a jingle: ticks from its hit, `from` (a
/// lead-in's, under 0) to `to`, in steps of `res` ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Its first tick (0, or a lead-in's beat before the hit).
    pub from: i32,
    /// The tick after its last.
    pub to: i32,
    /// A step's ticks: a sixteenth, or less where notes need it.
    pub res: i32,
}

impl Span {
    /// `jingle`'s grid: its tracks of notes on the grid, each note where
    /// its track starts and its step, from the beat of the earliest (or
    /// the hit) to the bar after the latest's end (or its length; a bar
    /// at least), its steps as fine as the finest note needs.
    pub fn of(jingle: &Jingle) -> Span {
        let mut from = 0;
        let mut to = jingle.length.max(1);
        let mut res = TICKS;
        for t in jingle.tracks.iter().filter_map(Track::grid) {
            let start = t.start();
            for n in &t.notes {
                let at = start + n.step;
                from = from.min(at.div_euclid(BEAT) * BEAT);
                to = to.max(at + Notes::held(n).unwrap_or(TICKS).max(1));
                for v in [at, Notes::held(n).unwrap_or(0)] {
                    while res > TICKS / 4 && v % res != 0 {
                        res /= 2;
                    }
                }
            }
        }
        Span {
            from,
            to: (to + BAR - 1).div_euclid(BAR).max(1) * BAR,
            res,
        }
    }

    /// Its steps.
    pub fn steps(&self) -> u16 {
        ((self.to - self.from) / self.res).max(1) as u16
    }

    /// The tick step `k` starts on.
    pub fn tick(&self, k: u16) -> i32 {
        self.from + i32::from(k) * self.res
    }

    /// The step tick `t` is on.
    pub fn step(&self, t: i32) -> u16 {
        ((t - self.from).div_euclid(self.res)).clamp(0, i32::from(self.steps()) - 1) as u16
    }

    /// The steps a beat.
    pub fn per_beat(&self) -> u16 {
        (BEAT / self.res) as u16
    }
}

/// Where the keys' cursor is: a track, a step (its tick from the hit), a
/// row (the roll's; in the overview, the row of the note it is on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Focus {
    /// The track.
    pub track: usize,
    /// The tick from the hit.
    pub tick: i32,
    /// The row.
    pub row: Row,
}

/// Where the keys are: on a track's row, or in the piano roll it unfolds
/// into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum On {
    /// A track's row: up and down go from track to track.
    Steps,
    /// The piano roll: up and down go from row to row, and off its top or
    /// bottom row to the track above or below.
    Roll,
}

/// What a key asks of the sequencer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Press {
    /// The step before.
    Left,
    /// The next step.
    Right,
    /// The track above (a track's row), the row above (the roll; off its
    /// top row the track above).
    Up,
    /// The track below, the row below.
    Down,
    /// A note added or taken away there.
    Enter,
    /// The note there a degree up.
    Raise,
    /// The note there a degree down.
    Lower,
    /// The note there a step longer (one played as its patch holds it:
    /// held a step).
    Longer,
    /// The note there a step shorter (one held a step: as its patch holds
    /// it).
    Shorter,
    /// The note there a step earlier, the cursor with it.
    Earlier,
    /// The note there a step later, the cursor with it.
    Later,
    /// The note there taken away (a track's row: every note at the step).
    Delete,
}

/// What a key comes to: where the cursor goes, and what it asks of the
/// jingle (none: only the cursor moves).
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// Where the cursor is now.
    pub focus: Focus,
    /// What the jingle is asked.
    pub edit: Option<Edit>,
}

impl Focus {
    /// The cursor on `track` of `jingle` at the hit, on the row of its
    /// first note (or the tonic, or its drum).
    pub fn start(jingle: &Jingle, track: usize) -> Focus {
        let row = (jingle.tracks.get(track))
            .and_then(Track::grid)
            .map_or(Row::Degree(1), Notes::default_row);
        Focus {
            track,
            tick: 0,
            row,
        }
    }

    /// The note of `t` the cursor is on: on its row; in the overview, else
    /// any there.
    pub fn note(&self, t: &Notes, on: On, res: i32) -> Option<usize> {
        let step = self.tick - t.start();
        t.at(step, res, Some(self.row)).next().or_else(|| match on {
            On::Steps => t.at(step, res, None).next(),
            On::Roll => None,
        })
    }

    /// Whether `press` (up or down) in `track`'s roll leaves its rows: off
    /// its top or bottom row, a drum's one row, a track off the grid's
    /// none.
    fn leaves(&self, track: &Track, press: Press) -> bool {
        match (track.grid(), self.row) {
            (Some(t), Row::Degree(d)) if t.drum.is_none() => match press {
                Press::Up => d >= t.scale.top(),
                _ => d <= 1,
            },
            _ => true,
        }
    }

    /// Where the cursor is with track `open` unfolded (none: none): in its
    /// roll while it is on that track, on a track's row else.
    pub fn on(&self, open: Option<usize>) -> On {
        match open == Some(self.track) {
            true => On::Roll,
            false => On::Steps,
        }
    }

    /// The row the cursor comes onto in the track of notes `t`, unfolded
    /// or not (`open`), from the track above (`down`) or below: in its roll
    /// the edge it comes in by (the top row from above, the lowest from
    /// below), so the way back is one key; on its row the note at the
    /// cursor's step, else the track's own pitch.
    fn row_onto(&self, t: &Notes, open: bool, down: bool, res: i32) -> Row {
        match (open, t.drum) {
            (true, Some(_)) => Row::Drum,
            (true, None) => Row::Degree(if down { t.scale.top() } else { 1 }),
            (false, _) => {
                let there = t.at(self.tick - t.start(), res, None).next();
                there.map_or_else(|| t.default_row(), |k| Row::of(&t.notes[k]))
            }
        }
    }

    /// What `press` comes to with track `open` unfolded (none: none) in
    /// `jingle` shown over `span`.
    pub fn press(self, press: Press, open: Option<usize>, span: Span, jingle: &Jingle) -> Answer {
        let moved = |focus: Focus| Answer { focus, edit: None };
        let Some(track) = jingle.tracks.get(self.track) else {
            return moved(self);
        };
        let on = self.on(open);
        let res = span.res;
        let last = span.tick(span.steps() - 1);
        match (press, on) {
            (Press::Left | Press::Right, _) => {
                // A held note under the cursor is one step: off its start
                // to the left, past its end to the right.
                let held = track.grid().and_then(|t| {
                    let n = &t.notes[self.note(t, on, res)?];
                    Some((t.start() + n.step, Notes::held(n)?))
                });
                let tick = match (press, held) {
                    (Press::Left, Some((start, _))) => start - res,
                    (Press::Left, None) => self.tick - res,
                    (_, Some((start, len))) => {
                        let end = start + len.max(res);
                        span.from
                            + (end - span.from).div_euclid(res) * res
                            + if (end - span.from).rem_euclid(res) > 0 {
                                res
                            } else {
                                0
                            }
                    }
                    (_, None) => self.tick + res,
                };
                return moved(Focus {
                    tick: tick.clamp(span.from, last),
                    ..self
                });
            }
            (Press::Up | Press::Down, _) if on == On::Steps || self.leaves(track, press) => {
                let to = match press {
                    Press::Up => self.track.saturating_sub(1),
                    _ => (self.track + 1).min(jingle.tracks.len() - 1),
                };
                if to == self.track {
                    return moved(self);
                }
                let down = press == Press::Down;
                let row = match jingle.tracks[to].grid() {
                    Some(t) => self.row_onto(t, open == Some(to), down, res),
                    None => self.row,
                };
                return moved(Focus {
                    track: to,
                    row,
                    ..self
                });
            }
            _ => {}
        }
        let Some(t) = track.grid() else {
            return moved(self);
        };
        let step = self.tick - t.start();
        let note = self.note(t, on, res);
        let edit = |edit: Edit, row: Row| Answer {
            focus: Focus { row, ..self },
            edit: Some(edit),
        };
        let track = self.track;
        match (press, on) {
            (Press::Up | Press::Down, _) => {
                let row = match self.row {
                    Row::Degree(d) => {
                        let by = if press == Press::Up { 1 } else { -1 };
                        Row::Degree((d + by).clamp(1, t.scale.top()))
                    }
                    Row::Drum => Row::Drum,
                };
                moved(Focus { row, ..self })
            }
            (Press::Enter, On::Steps) => edit(
                Edit::track(
                    track,
                    TrackOp::Toggle {
                        step,
                        width: res,
                        row: t.default_row(),
                        reach: Reach::Step,
                    },
                ),
                t.default_row(),
            ),
            (Press::Enter, On::Roll) => edit(
                Edit::track(
                    track,
                    TrackOp::Toggle {
                        step,
                        width: res,
                        row: self.row,
                        reach: Reach::Cell,
                    },
                ),
                self.row,
            ),
            (Press::Raise | Press::Lower, _) => note.map_or(moved(self), |k| {
                let by = if press == Press::Raise { 1 } else { -1 };
                let row = match Row::of(&t.notes[k]) {
                    Row::Degree(d) => Row::Degree((d + by).clamp(1, t.scale.top())),
                    Row::Drum => Row::Drum,
                };
                edit(Edit::note(track, k, NoteOp::Shift(by)), row)
            }),
            (Press::Longer | Press::Shorter, _) => note.map_or(moved(self), |k| {
                let n = &t.notes[k];
                let len = match (press, Notes::held(n)) {
                    (Press::Longer, None) => Some(res),
                    (Press::Longer, Some(l)) => Some(l + res),
                    (_, Some(l)) if l > res => Some(l - res),
                    _ => None,
                };
                edit(Edit::note(track, k, NoteOp::Stretch(len)), Row::of(n))
            }),
            (Press::Earlier | Press::Later, _) => note.map_or(moved(self), |k| {
                let n = &t.notes[k];
                let by = if press == Press::Later { res } else { -res };
                let to = (self.tick + by).clamp(span.from, last);
                if to == self.tick {
                    return moved(self);
                }
                let step = n.step + to - self.tick;
                let row = Row::of(n);
                Answer {
                    focus: Focus { tick: to, ..self },
                    edit: Some(Edit::note(track, k, NoteOp::Move { step, row })),
                }
            }),
            // The overview: every note at the step (as `enter` takes them
            // there); the roll: the note there.
            (Press::Delete, On::Steps) => match t.at(step, res, None).next() {
                Some(_) => edit(
                    Edit::track(
                        track,
                        TrackOp::Toggle {
                            step,
                            width: res,
                            row: self.row,
                            reach: Reach::Step,
                        },
                    ),
                    self.row,
                ),
                None => moved(self),
            },
            (Press::Delete, On::Roll) => note.map_or(moved(self), |k| Answer {
                focus: self,
                edit: Some(Edit::note(track, k, NoteOp::Delete)),
            }),
            (Press::Left | Press::Right, _) => moved(self),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jingle::{Degree, Len};

    /// The first track unfolded: the cursor on it is in its roll.
    const ROLL: Option<usize> = Some(0);
    /// None unfolded: the cursor on a track's row.
    const ROWS: Option<usize> = None;

    fn jingle(text: &str) -> Jingle {
        Jingle::read("test", &format!("lands = \"now\"\n{text}")).unwrap()
    }

    /// The grid spans the lead-ins to the bar after the last note, in
    /// steps as fine as the finest note needs.
    #[test]
    fn the_grid_spans_every_note_as_finely_as_they_need() {
        let m = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nat = -120\nnotes = [{ degree = 1 }]\n[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ step = 3840, degree = 1, len = 960 }]\n");
        let span = Span::of(&m);
        assert_eq!(
            span,
            Span {
                from: -960,
                to: 2 * BAR,
                res: 120
            }
        );
        assert_eq!(span.step(-960), 0);
        assert_eq!(span.tick(span.step(0)), 0);
        let plain = jingle(
            "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ degree = 1 }]\n",
        );
        assert_eq!(
            Span::of(&plain),
            Span {
                from: 0,
                to: BAR,
                res: 240
            }
        );
        let fine = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ step = 60, degree = 1 }]\n");
        assert_eq!(Span::of(&fine).res, 60);
    }

    /// A held note is one step for the arrows, wherever on it the cursor
    /// is: right goes past its end, left off its start.
    #[test]
    fn the_arrows_step_over_a_held_note_at_once() {
        let m = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ step = 240, degree = 1 }, { step = 480, degree = 1, len = 720 }]\n");
        let span = Span::of(&m);
        assert_eq!(span.res, 240);
        let on = |tick| Focus {
            track: 0,
            tick,
            row: Row::Degree(1),
        };
        for at in [480, 720, 960] {
            let right = on(at).press(Press::Right, ROLL, span, &m).focus.tick;
            let left = on(at).press(Press::Left, ROLL, span, &m).focus.tick;
            assert_eq!((right, left), (1200, 240), "from {at}");
        }
        // A note its patch holds is one step too, off it a step at a time.
        assert_eq!(on(240).press(Press::Right, ROLL, span, &m).focus.tick, 480);
        assert_eq!(on(0).press(Press::Right, ROLL, span, &m).focus.tick, 240);
    }

    /// The keys move the cursor across steps, tracks and rows, and edit
    /// where it is: enter adds and takes, shift-arrows move and stretch.
    #[test]
    fn keys_move_the_cursor_and_edit_where_it_is() {
        let mut m = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ degree = 3 }]\n[[track]]\nkind = \"notes\"\ninstrument = \"Thud\"\ndrum = 43\nnotes = [{ step = 240 }]\n");
        let span = Span::of(&m);
        let start = Focus::start(&m, 0);
        assert_eq!(start.row, Row::Degree(3));
        let left = start.press(Press::Left, ROWS, span, &m);
        assert_eq!(left.focus, start);
        let right = start.press(Press::Right, ROWS, span, &m).focus;
        assert_eq!(right.tick, 240);
        let down = right.press(Press::Down, ROWS, span, &m).focus;
        assert_eq!((down.track, down.row), (1, Row::Drum));
        let up = start.press(Press::Up, ROLL, span, &m).focus;
        assert_eq!(up.row, Row::Degree(4));
        // Off the roll's bottom row to the track below (the drum's one
        // row), off the drum's to the track above; over the first track
        // nowhere.
        let low = Focus {
            row: Row::Degree(1),
            ..start
        };
        let below = low.press(Press::Down, ROLL, span, &m).focus;
        assert_eq!((below.track, below.row), (1, Row::Drum));
        let back = below.press(Press::Up, Some(1), span, &m).focus;
        assert_eq!((back.track, back.row), (0, Row::Degree(3)));
        let top = Focus {
            row: Row::Degree(15),
            ..start
        };
        assert_eq!(top.press(Press::Up, ROLL, span, &m).focus, top);
        // Into the roll unfolded by the edge it comes in by, so one key
        // goes back: from below onto its lowest row, from above onto its
        // top one (a drum's onto its one row).
        let drum = Focus {
            track: 1,
            tick: 0,
            row: Row::Drum,
        };
        let into = drum.press(Press::Up, ROLL, span, &m).focus;
        assert_eq!((into.track, into.row), (0, Row::Degree(1)));
        assert_eq!(into.press(Press::Down, ROLL, span, &m).focus, drum);
        let first = Focus {
            row: Row::Degree(15),
            ..start
        };
        let onto = first.press(Press::Down, Some(1), span, &m).focus;
        assert_eq!((onto.track, onto.row), (1, Row::Drum));
        let unfolded = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = []\n[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ degree = 3 }]\n");
        let both = Span::of(&unfolded);
        let above = Focus::start(&unfolded, 0);
        let entered = above.press(Press::Down, Some(1), both, &unfolded).focus;
        assert_eq!((entered.track, entered.row), (1, Row::Degree(15)));
        let left = entered.press(Press::Up, Some(1), both, &unfolded).focus;
        assert_eq!(left, above, "back where it came from");
        // Enter in the roll adds a note there, the cursor on it.
        let added = up.press(Press::Enter, ROLL, span, &m);
        m.apply(added.edit.as_ref().unwrap()).unwrap();
        let t = m.tracks[0].grid().unwrap();
        assert_eq!(t.notes[1].degree, Some(Degree::Of(4)));
        let raised = added.focus.press(Press::Raise, ROLL, span, &m);
        assert_eq!(raised.focus.row, Row::Degree(5));
        m.apply(raised.edit.as_ref().unwrap()).unwrap();
        let longer = raised.focus.press(Press::Longer, ROLL, span, &m);
        m.apply(longer.edit.as_ref().unwrap()).unwrap();
        let t = m.tracks[0].grid().unwrap();
        assert_eq!(t.notes[1].len, Some(Len::Ticks(240)));
        let shorter = longer.focus.press(Press::Shorter, ROLL, span, &m);
        m.apply(shorter.edit.as_ref().unwrap()).unwrap();
        assert_eq!(m.tracks[0].grid().unwrap().notes[1].len, None);
        // Off a note in the roll nothing is edited; in the overview, the
        // step's note.
        let off = Focus {
            row: Row::Degree(9),
            ..start
        };
        assert!(off.press(Press::Raise, ROLL, span, &m).edit.is_none());
        assert!(off.press(Press::Raise, ROWS, span, &m).edit.is_some());
    }

    /// Alt with the arrows moves the note there a step, the cursor with
    /// it (not before the grid's first step); delete takes it away; off a
    /// note neither edits.
    #[test]
    fn keys_move_and_delete_the_note_there() {
        let mut m = jingle(
            "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ degree = 3 }]\n",
        );
        let span = Span::of(&m);
        let start = Focus::start(&m, 0);
        assert!(start.press(Press::Earlier, ROLL, span, &m).edit.is_none());
        let later = start.press(Press::Later, ROLL, span, &m);
        assert_eq!(later.focus.tick, 240);
        m.apply(later.edit.as_ref().unwrap()).unwrap();
        assert_eq!(m.tracks[0].grid().unwrap().notes[0].step, 240);
        assert_eq!(
            later.focus.note(m.tracks[0].grid().unwrap(), On::Roll, 240),
            Some(0)
        );
        assert!(start.press(Press::Delete, ROLL, span, &m).edit.is_none());
        let gone = later.focus.press(Press::Delete, ROLL, span, &m);
        m.apply(gone.edit.as_ref().unwrap()).unwrap();
        assert!(m.tracks[0].grid().unwrap().notes.is_empty());
        // The overview: every note at the step, whatever its row.
        let mut chord = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{ degree = 1 }, { degree = 3 }, { step = 240, degree = 5 }]\n");
        let span = Span::of(&chord);
        let at = Focus::start(&chord, 0);
        let gone = at.press(Press::Delete, ROWS, span, &chord);
        chord.apply(gone.edit.as_ref().unwrap()).unwrap();
        let left: Vec<i32> = chord.tracks[0]
            .grid()
            .unwrap()
            .notes
            .iter()
            .map(|n| n.step)
            .collect();
        assert_eq!(left, [240]);
        assert!(at.press(Press::Delete, ROWS, span, &chord).edit.is_none());
    }
}
