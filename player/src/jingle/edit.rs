//! A jingle changed by an editor (the sequencer): what an edit asks
//! ([`Edit`]: of the jingle, of a track, [`TrackOp`], of a note,
//! [`NoteOp`]) and how it is made ([`Jingle::applied`]). An edit is made
//! on a copy (its tracks through the jingle's own track edit, so their
//! keys follow them), its track's notes put back in time order, and the
//! copy checked ([`Jingle::check`]): one the check refuses (two notes on
//! one pitch at once, a degree off its scale's rows …) changes nothing and
//! says why. So whatever the editor does, the jingle stays one its file
//! may say.
//!
//! A note is named by its track and its place among the track's notes;
//! a step and a length lie on its track's axis ([`Time::when`]): ticks on
//! the grid ([`TICKS`] a sixteenth), milliseconds on a track timed by
//! seconds ([`MS`] a second). A track's start is its bars ([`BAR`] ticks
//! each, as the editor draws them), ticks and seconds. A track's settings
//! are its table's ([`super::knobs`]); its lists (its instruments, a
//! coin's degrees, its keyless notes), its scale and the jingle a jingle
//! inside plays are edits of their own ([`TrackOp`]).

use super::knobs::{self, Param};
use super::{
    Anchor, Degree, Jingle, Keyless, Lands, Len, Note, Notes, Scale, Time, Track, When, TICKS,
};

/// Ticks a bar, as the editor draws the grid (four beats).
pub const BAR: i32 = 16 * TICKS;

/// Milliseconds a second: a track timed by seconds lays its notes on an
/// editor's axis in them.
pub const MS: f64 = 1000.0;

/// Ticks a second at the tempo a track changed from the grid to seconds,
/// or back, is retimed at ([`Notes::retime`]): 120 beats a minute.
const TICKS_A_SECOND: f64 = 8.0 * TICKS as f64;

/// `secs` in whole milliseconds.
fn millis(secs: f64) -> i32 {
    (secs * MS).round() as i32
}

/// `ms` in seconds.
fn secs(ms: i32) -> f64 {
    f64::from(ms) / MS
}

impl Time {
    /// Where `n` lies on a track's axis timed so: its step (ticks) on the
    /// grid, its seconds in milliseconds timed by seconds.
    pub fn when(self, n: &Note) -> i32 {
        match self {
            Time::Grid => n.step,
            Time::Secs => millis(n.secs),
        }
    }

    /// How long `n` is held on that axis (none: as its patch holds it):
    /// its ticks on the grid (bars [`BAR`] each), its hold in
    /// milliseconds timed by seconds.
    pub fn held(self, n: &Note) -> Option<i32> {
        match (self, n.len) {
            (Time::Grid, Some(Len::Ticks(t))) => Some(t),
            (Time::Grid, Some(Len::Bars { bars })) => Some((bars * f64::from(BAR)).round() as i32),
            (Time::Grid, None) => None,
            (Time::Secs, _) => n.hold.map(millis),
        }
    }

    /// `n` put at `at` on that axis.
    fn put(self, n: &mut Note, at: i32) {
        match self {
            Time::Grid => n.step = at,
            Time::Secs => n.secs = secs(at),
        }
    }

    /// `n` held `len` on that axis (none: as its patch holds it).
    fn hold(self, n: &mut Note, len: Option<i32>) {
        match self {
            Time::Grid => n.len = len.map(Len::Ticks),
            Time::Secs => n.hold = len.map(secs),
        }
    }
}

/// A row of a track of notes: a degree of its scale, or its drum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Row {
    /// A degree (1 its tonic).
    Degree(i32),
    /// The track's drum: its single row.
    Drum,
}

impl Row {
    /// The row `n` is on at its lowest (a degree drawn at random from a
    /// range: its low one).
    pub fn of(n: &Note) -> Row {
        n.degree.map_or(Row::Drum, |d| Row::Degree(d.span().0))
    }

    /// Whether `n` lies on it (a range: any of its degrees).
    pub fn holds(self, n: &Note) -> bool {
        match (self, n.degree) {
            (Row::Drum, None) => true,
            (Row::Degree(r), Some(d)) => {
                let (low, high) = d.span();
                (low..=high).contains(&r)
            }
            _ => false,
        }
    }
}

/// How far a toggle reaches on its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    /// The whole step (the overview's row): every note there, on any row.
    Step,
    /// One cell (the roll's): the note on its row there.
    Cell,
}

/// What an edit asks of a jingle.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// Of the track at its place.
    Track {
        /// The track.
        track: usize,
        /// What.
        op: TrackOp,
    },
    /// A track of notes added at the end, on `instrument`, with no notes.
    Add {
        /// Its instrument, by its name.
        instrument: String,
    },
    /// Where the jingle lands.
    Lands(Lands),
}

/// What an edit asks of a track.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackOp {
    /// Of its note at its place (a track of notes').
    Note {
        /// The note.
        note: usize,
        /// What.
        op: NoteOp,
    },
    /// The notes there (starting within `width` from `step` on the
    /// track's axis, or held over `step`; as far as `reach` goes: on
    /// `row`, or on any) taken away; where there are none, one added on
    /// `row` at `step`: held `width` where the track's notes are held, else
    /// as its patch holds it.
    Toggle {
        /// From the track's start, on its axis.
        step: i32,
        /// The cell's width, on the track's axis.
        width: i32,
        /// The row.
        row: Row,
        /// How far it reaches.
        reach: Reach,
    },
    /// Whether its degrees follow the event's transpose (a track of
    /// notes').
    Transposes(bool),
    /// Its scale (its degrees kept where its rows hold them; a climb's is
    /// the chord's).
    Scale(Scale),
    /// Its instruments, by their names: one (a track of notes', a
    /// trail's, a climb's), or one at least (a clink's or a shower's,
    /// taken in turn or drawn).
    Instruments(Vec<String>),
    /// A clink's or a shower's degrees (one at least).
    Degrees(Vec<i32>),
    /// What its notes play with no key known.
    Keyless(Keyless),
    /// The jingle a jingle inside plays, by its name.
    Jingle(String),
    /// Its name (none: it has none).
    Rename(Option<String>),
    /// It taken away.
    Remove,
    /// A setting of its table ([`super::knobs`]) set.
    Param {
        /// The setting.
        param: Param,
        /// Its value.
        value: f64,
    },
}

/// What an edit asks of a note.
#[derive(Clone, Debug, PartialEq)]
pub enum NoteOp {
    /// It taken away.
    Delete,
    /// Held so long on its track's axis (none: as its patch holds it),
    /// never into the next note on its pitch.
    Stretch(Option<i32>),
    /// Held in bars (as long as the song's bars are), or (false) in ticks:
    /// a held note on the grid's.
    Bars(bool),
    /// Moved so many rows up (under 0: down; a range as a whole), within
    /// its scale's rows.
    Shift(i32),
    /// Moved to `step` (from its track's start, on its axis), its lowest
    /// degree onto `row` (a range as a whole; a drum's stays on its row):
    /// one the check refuses (onto a note on its pitch, off its scale's
    /// rows) changes nothing.
    Move {
        /// Its step.
        step: i32,
        /// Its (lowest) row.
        row: Row,
    },
    /// Its degree: one, or a range to draw one from.
    Degree(Degree),
    /// Its velocity (0 to 1).
    Vel(f64),
    /// Its pan (-1 to 1).
    Pan(f64),
    /// Its detune, semitones.
    Detune(f64),
    /// Its mono patch's voice.
    Line(u8),
}

impl Edit {
    /// `op` of track `track`.
    pub fn track(track: usize, op: TrackOp) -> Edit {
        Edit::Track { track, op }
    }

    /// `op` of note `note` of track `track`.
    pub fn note(track: usize, note: usize, op: NoteOp) -> Edit {
        Edit::track(track, TrackOp::Note { note, op })
    }
}

/// Where a track chosen at `chosen` is once `edit` is made: none where it
/// is the one taken away, a place down where one before it is.
pub fn remap_track(edit: &Edit, chosen: Option<usize>) -> Option<usize> {
    match (edit, chosen) {
        (
            Edit::Track {
                track,
                op: TrackOp::Remove,
            },
            Some(c),
        ) => match c.cmp(track) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(c - 1),
            std::cmp::Ordering::Less => Some(c),
        },
        _ => chosen,
    }
}

impl Track {
    /// Its name, to change.
    fn name_mut(&mut self) -> &mut Option<String> {
        match self {
            Track::Notes(t) => &mut t.name,
            Track::Clink(t) => &mut t.name,
            Track::Trail(t) => &mut t.name,
            Track::Shower(t) => &mut t.name,
            Track::Climb(t) => &mut t.name,
            Track::Call(t) => &mut t.name,
            Track::Jingle(t) => &mut t.name,
        }
    }

    /// Its notes, if it is a track of notes on the grid (what the
    /// sequencer's rows of steps show).
    pub fn grid(&self) -> Option<&Notes> {
        self.notes().filter(|n| n.time == Time::Grid)
    }

    /// Its notes, if it is a track of notes, on the grid or timed by
    /// seconds (what a piano roll shows).
    pub fn notes(&self) -> Option<&Notes> {
        match self {
            Track::Notes(n) => Some(n),
            _ => None,
        }
    }

    /// Its scale, if it has one.
    pub fn scale(&self) -> Option<Scale> {
        match self {
            Track::Notes(t) => Some(t.scale),
            Track::Clink(t) => Some(t.scale),
            Track::Trail(t) => Some(t.scale),
            Track::Shower(t) => Some(t.scale),
            Track::Climb(t) => Some(t.scale),
            Track::Call(_) | Track::Jingle(_) => None,
        }
    }

    /// Its scale, to change.
    fn scale_mut(&mut self) -> Option<&mut Scale> {
        match self {
            Track::Notes(t) => Some(&mut t.scale),
            Track::Clink(t) => Some(&mut t.scale),
            Track::Trail(t) => Some(&mut t.scale),
            Track::Shower(t) => Some(&mut t.scale),
            Track::Climb(t) => Some(&mut t.scale),
            Track::Call(_) | Track::Jingle(_) => None,
        }
    }

    /// What its notes play with no key known, if it plays notes.
    pub fn keyless(&self) -> Option<&Keyless> {
        match self {
            Track::Notes(t) => Some(&t.keyless),
            Track::Clink(t) => Some(&t.keyless),
            Track::Trail(t) => Some(&t.keyless),
            Track::Shower(t) => Some(&t.keyless),
            Track::Climb(t) => Some(&t.keyless),
            Track::Call(_) | Track::Jingle(_) => None,
        }
    }

    /// The same, to change.
    fn keyless_mut(&mut self) -> Option<&mut Keyless> {
        match self {
            Track::Notes(t) => Some(&mut t.keyless),
            Track::Clink(t) => Some(&mut t.keyless),
            Track::Trail(t) => Some(&mut t.keyless),
            Track::Shower(t) => Some(&mut t.keyless),
            Track::Climb(t) => Some(&mut t.keyless),
            Track::Call(_) | Track::Jingle(_) => None,
        }
    }

    /// A clink's or a shower's degrees, taken in turn or drawn.
    pub fn degrees(&self) -> Option<&[i32]> {
        match self {
            Track::Clink(t) => Some(&t.degrees),
            Track::Shower(t) => Some(&t.degrees),
            _ => None,
        }
    }

    /// Whether it plays a list of instruments (a clink's, a shower's), not
    /// one.
    pub fn plays_many(&self) -> bool {
        matches!(self, Track::Clink(_) | Track::Shower(_))
    }

    /// Its instrument, if it has one (the first of a clink's or a
    /// shower's).
    pub fn instrument(&self) -> Option<&str> {
        self.instruments().first().map(String::as_str)
    }

    /// What it says of itself in an editor's row: its instrument (or its
    /// kind), and its name.
    pub fn label(&self) -> (String, Option<&str>) {
        let what = match self {
            Track::Notes(n) => n.instrument.clone(),
            Track::Call(_) => "Announcer".to_owned(),
            Track::Jingle(s) => format!("→ {}", s.jingle),
            t => format!("{} · {}", t.kind(), t.instrument().unwrap_or("")),
        };
        (what, self.name())
    }
}

impl Notes {
    /// A track on `instrument` with no notes, every other key as a file
    /// leaving it out has it.
    pub fn on(instrument: String) -> Notes {
        Notes {
            name: None,
            when: When::default(),
            instrument,
            level: 1.0,
            anchor: Anchor::default(),
            at_bars: 0,
            at: 0,
            at_secs: 0.0,
            time: Time::Grid,
            scale: Scale::default(),
            register: 60,
            drum: None,
            keyless: Keyless::default(),
            transposes: false,
            size_level: None,
            bright: None,
            spread: 0.0,
            echo: None,
            tag: None,
            lasts: false,
            notes: Vec::new(),
        }
    }

    /// Where it starts from the hit, ticks (its bars and ticks; its
    /// seconds left out).
    pub fn start(&self) -> i32 {
        self.at_bars * BAR + self.at
    }

    /// Where its axis's naught lies, ticks from the hit: its start on the
    /// grid (its roll's columns the jingle's); a track timed by seconds
    /// counts from its own start (its roll's columns its own).
    pub fn origin(&self) -> i32 {
        match self.time {
            Time::Grid => self.start(),
            Time::Secs => 0,
        }
    }

    /// The notes there: starting within `width` from `step` on its axis,
    /// or held over `step`; on `row` (none: on any).
    pub fn at(&self, step: i32, width: i32, row: Option<Row>) -> impl Iterator<Item = usize> + '_ {
        let time = self.time;
        (self.notes.iter().enumerate())
            .filter(move |(_, n)| {
                let at = time.when(n);
                let starts = (step..step + width.max(1)).contains(&at);
                let over = time.held(n).is_some_and(|l| at < step && step < at + l);
                (starts || over) && row.is_none_or(|r| r.holds(n))
            })
            .map(|(k, _)| k)
    }

    /// `n` moved to `at` on its axis, its lowest degree onto `row` (a
    /// range as a whole); a drum's stays on its row, and neither goes onto
    /// the other's.
    pub fn moved(&self, n: &Note, at: i32, row: Row) -> Result<Note, String> {
        let degree = match (n.degree, row) {
            (None, Row::Drum) => None,
            (Some(d), Row::Degree(to)) => Some(d.shifted(to - d.span().0)),
            _ => return Err("a drum's note has one row".into()),
        };
        let mut moved = Note { degree, ..*n };
        self.time.put(&mut moved, at);
        Ok(moved)
    }

    /// It timed by `to`: changed from the grid to seconds (or back), its
    /// notes and lengths retimed as 120 beats a minute has them (a step
    /// on the grid's finest, a sixty-fourth; a length in bars held as many
    /// ticks); its start kept.
    pub fn retime(&mut self, to: Time) {
        if self.time == to {
            return;
        }
        for n in &mut self.notes {
            let (at, len) = (self.time.when(n), self.time.held(n));
            let (at, len) = match to {
                Time::Secs => {
                    let ms = |ticks: i32| (f64::from(ticks) / TICKS_A_SECOND * MS).round() as i32;
                    (ms(at), len.map(ms))
                }
                Time::Grid => {
                    let fine = f64::from(TICKS / 4);
                    let ticks = |ms: i32| {
                        let t = f64::from(ms) / MS * TICKS_A_SECOND;
                        ((t / fine).round() * fine) as i32
                    };
                    (ticks(at), len.map(|l| ticks(l).max(TICKS / 4)))
                }
            };
            *n = Note {
                step: 0,
                secs: 0.0,
                len: None,
                hold: None,
                ..*n
            };
            to.put(n, at);
            to.hold(n, len);
        }
        self.time = to;
        self.sort();
    }

    /// Its drum set (its notes on it, their degrees let go of), or (none)
    /// let go of: its notes put on its tonic, so a drum's notes (never two
    /// at once) stay apart.
    pub fn set_drum(&mut self, drum: Option<f64>) {
        for n in &mut self.notes {
            n.degree = match drum {
                Some(_) => None,
                None => Some(n.degree.unwrap_or(Degree::Of(1))),
            };
        }
        self.drum = drum;
    }

    /// The row a note added in the overview goes on: the drum, else the
    /// lowest degree of its first note, else the tonic.
    pub fn default_row(&self) -> Row {
        if self.drum.is_some() {
            return Row::Drum;
        }
        self.notes.first().map_or(Row::Degree(1), Row::of)
    }

    /// Its notes in time order (by step or seconds, then degree), as the
    /// check has them ([`super::check::place`]).
    fn sort(&mut self) {
        let time = self.time;
        self.notes.sort_by(|a, b| {
            let (a, b) = (super::check::place(time, a), super::check::place(time, b));
            a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
}

impl Jingle {
    /// It with `edit` made, checked ([`Jingle::check`]); or why the check
    /// refused it.
    pub fn applied(&self, edit: &Edit) -> Result<Jingle, String> {
        let mut next = self.clone();
        match edit {
            Edit::Lands(lands) => next.lands = *lands,
            Edit::Add { instrument } => next.edit_tracks(|tracks| {
                tracks.push(Track::Notes(Box::new(Notes::on(instrument.clone()))));
            }),
            Edit::Track { track, op } => {
                // Through the tracks' own edit: their keys found again.
                next.edit_tracks(|tracks| track_op(tracks, *track, op))?;
            }
        }
        next.check()?;
        Ok(next)
    }

    /// Makes `edit` ([`Jingle::applied`]); whether it changed anything, or
    /// (nothing changed) why the check refused it.
    pub fn apply(&mut self, edit: &Edit) -> Result<bool, String> {
        let next = self.applied(edit)?;
        let changed = next != *self;
        *self = next;
        Ok(changed)
    }
}

/// The track of notes `t`.
fn notes_of(t: &mut Track) -> Result<&mut Notes, String> {
    match t {
        Track::Notes(n) => Ok(n),
        _ => Err("not a track of notes".into()),
    }
}

/// `op` made on the track at `track` of `tracks`.
fn track_op(tracks: &mut Vec<Track>, track: usize, op: &TrackOp) -> Result<(), String> {
    if track >= tracks.len() {
        return Err("no such track".into());
    }
    let t = &mut tracks[track];
    match op {
        TrackOp::Remove => {
            tracks.remove(track);
        }
        TrackOp::Note { note, op } => note_op(notes_of(t)?, *note, op)?,
        &TrackOp::Toggle {
            step,
            width,
            row,
            reach,
        } => {
            let n = notes_of(t)?;
            let on = (reach == Reach::Cell).then_some(row);
            let there: Vec<usize> = n.at(step, width, on).collect();
            if there.is_empty() {
                let held = n.notes.iter().any(|m| n.time.held(m).is_some());
                let mut note = Note {
                    step: 0,
                    secs: 0.0,
                    degree: match row {
                        Row::Degree(d) => Some(Degree::Of(d)),
                        Row::Drum => None,
                    },
                    vel: 1.0,
                    pan: 0.0,
                    detune: 0.0,
                    len: None,
                    hold: None,
                    line: 0,
                };
                n.time.put(&mut note, step);
                n.time.hold(&mut note, held.then_some(width.max(1)));
                n.notes.push(note);
            } else {
                for k in there.into_iter().rev() {
                    n.notes.remove(k);
                }
            }
            n.sort();
        }
        &TrackOp::Transposes(on) => notes_of(t)?.transposes = on,
        &TrackOp::Scale(scale) => *t.scale_mut().ok_or("it has no scale")? = scale,
        TrackOp::Instruments(names) => match t {
            Track::Clink(c) => c.instruments.clone_from(names),
            Track::Shower(s) => s.instruments.clone_from(names),
            t => match (t.instruments_mut(), names.as_slice()) {
                ([one], [name]) => one.clone_from(name),
                ([], _) => return Err("it plays no instrument".into()),
                _ => return Err("it plays one instrument".into()),
            },
        },
        TrackOp::Degrees(degrees) => match t {
            Track::Clink(c) => c.degrees.clone_from(degrees),
            Track::Shower(s) => s.degrees.clone_from(degrees),
            _ => return Err("its degrees are not a list".into()),
        },
        TrackOp::Keyless(keyless) => {
            *t.keyless_mut().ok_or("it plays no notes")? = keyless.clone();
        }
        TrackOp::Jingle(name) => match t {
            Track::Jingle(sub) => name.clone_into(&mut sub.jingle),
            _ => return Err("not a jingle inside".into()),
        },
        TrackOp::Rename(name) => {
            *t.name_mut() = (name.as_deref().map(str::trim))
                .filter(|n| !n.is_empty())
                .map(str::to_owned);
        }
        &TrackOp::Param { param, value } => knobs::set(t, param, value),
    }
    Ok(())
}

/// `op` made on note `note` of `t`.
fn note_op(t: &mut Notes, note: usize, op: &NoteOp) -> Result<(), String> {
    let n = *t.notes.get(note).ok_or("no such note")?;
    let time = t.time;
    match *op {
        NoteOp::Delete => {
            t.notes.remove(note);
        }
        NoteOp::Stretch(len) => {
            let at = time.when(&n);
            let len = len.map(|l| {
                // Never into the next note on its pitch.
                let next = (t.notes.iter().enumerate())
                    .filter(|&(k, m)| {
                        k != note
                            && time.when(m) > at
                            && m.degree == n.degree
                            && m.detune == n.detune
                    })
                    .map(|(_, m)| time.when(m) - at)
                    .min()
                    .unwrap_or(i32::MAX);
                l.clamp(1, next.max(1))
            });
            time.hold(&mut t.notes[note], len);
        }
        NoteOp::Bars(bars) => {
            let held = time.held(&n).filter(|_| time == Time::Grid);
            let held = held.ok_or("only a held note on the grid is held in bars")?;
            t.notes[note].len = Some(match bars {
                true => Len::Bars {
                    bars: f64::from(held) / f64::from(BAR),
                },
                false => Len::Ticks(held),
            });
        }
        NoteOp::Shift(by) => {
            let d = n.degree.ok_or("a drum's note has one row")?;
            let (low, high) = d.span();
            let by = by.clamp(1 - low, t.scale.top() - high);
            t.notes[note].degree = Some(d.shifted(by));
            t.sort();
        }
        NoteOp::Move { step, row } => {
            t.notes[note] = t.moved(&n, step, row)?;
            t.sort();
        }
        NoteOp::Degree(degree) => {
            if n.degree.is_none() {
                return Err("a drum's note has one row".into());
            }
            t.notes[note].degree = Some(match degree {
                Degree::Between([a, b]) if a == b => Degree::Of(a),
                d => d,
            });
            t.sort();
        }
        NoteOp::Vel(vel) => t.notes[note].vel = vel.clamp(0.0, 1.0),
        NoteOp::Pan(pan) => t.notes[note].pan = pan.clamp(-1.0, 1.0),
        NoteOp::Detune(detune) => t.notes[note].detune = detune,
        NoteOp::Line(line) => t.notes[note].line = line,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jingle::knobs::{knobs, LEVEL};

    fn jingle(text: &str) -> Jingle {
        Jingle::read("test", &format!("lands = \"now\"\n{text}")).unwrap()
    }

    fn pluck(notes: &str) -> Jingle {
        jingle(&format!(
            "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{notes}]\n"
        ))
    }

    fn notes(m: &Jingle) -> &Notes {
        m.tracks()[0].grid().unwrap()
    }

    fn toggle(step: i32, row: Row, reach: Reach) -> Edit {
        Edit::track(
            0,
            TrackOp::Toggle {
                step,
                width: 240,
                row,
                reach,
            },
        )
    }

    /// A toggle adds a note where there is none (one-shot where the
    /// track's are, held a cell where they are held), takes away what is
    /// there (the step's, or the cell's), and keeps the notes in order.
    #[test]
    fn a_toggle_adds_and_takes_notes() {
        let mut m = pluck("{ degree = 1 }, { step = 480, degree = 5 }");
        assert_eq!(m.apply(&toggle(240, Row::Degree(3), Reach::Cell)), Ok(true));
        let n = notes(&m);
        assert_eq!(n.notes[1].step, 240);
        assert_eq!(n.notes[1].len, None);
        assert_eq!(m.apply(&toggle(480, Row::Degree(1), Reach::Step)), Ok(true));
        assert_eq!(notes(&m).notes.len(), 2);
        assert_eq!(m.apply(&toggle(0, Row::Degree(5), Reach::Cell)), Ok(true));
        let steps: Vec<i32> = notes(&m).notes.iter().map(|n| n.step).collect();
        assert_eq!(steps, [0, 0, 240]);
        // Held notes: a new one held a cell, and one held over a later
        // cell is that cell's.
        let mut held = pluck("{ degree = 1, len = 960 }");
        assert_eq!(
            held.apply(&toggle(1200, Row::Degree(1), Reach::Cell)),
            Ok(true)
        );
        assert_eq!(notes(&held).notes[1].len, Some(Len::Ticks(240)));
        assert_eq!(
            held.apply(&toggle(480, Row::Degree(1), Reach::Cell)),
            Ok(true)
        );
        assert_eq!(notes(&held).notes.len(), 1);
        // A thirty-second's cell.
        let mut fine = pluck("{ degree = 1 }");
        let half = Edit::track(
            0,
            TrackOp::Toggle {
                step: 120,
                width: 120,
                row: Row::Degree(1),
                reach: Reach::Cell,
            },
        );
        assert_eq!(fine.apply(&half), Ok(true));
        assert_eq!(notes(&fine).notes[1].step, 120);
    }

    /// No edit makes two notes on one pitch sound at once: a stretch stops
    /// at the next note on its pitch, a shift onto a note there is
    /// refused (nothing changes).
    #[test]
    fn edits_keep_notes_apart() {
        let mut m = pluck("{ degree = 1, len = 240 }, { step = 480, degree = 1, len = 240 }, { step = 480, degree = 3 }");
        let stretch = |len| Edit::note(0, 0, NoteOp::Stretch(len));
        assert_eq!(m.apply(&stretch(Some(2000))), Ok(true));
        assert_eq!(notes(&m).notes[0].len, Some(Len::Ticks(480)));
        assert_eq!(m.apply(&stretch(None)), Ok(true));
        assert_eq!(notes(&m).notes[0].len, None);
        let before = m.clone();
        assert!(m.apply(&Edit::note(0, 2, NoteOp::Shift(-2))).is_err());
        assert_eq!(m, before);
    }

    /// A move puts a note on a step and a row (a range as a whole), in
    /// time order again; onto a note on its pitch, or off its scale's
    /// rows, it is refused and nothing changes.
    #[test]
    fn a_note_moves_to_a_step_and_a_row() {
        let mut m = pluck("{ degree = 1, len = 240 }, { step = 480, degree = [2, 4] }, { step = 960, degree = 5 }");
        let to = |note, step, row| Edit::note(0, note, NoteOp::Move { step, row });
        assert_eq!(m.apply(&to(0, 720, Row::Degree(3))), Ok(true));
        let n = notes(&m);
        assert_eq!(
            (n.notes[1].step, n.notes[1].degree),
            (720, Some(Degree::Of(3)))
        );
        assert_eq!(n.notes[1].len, Some(Len::Ticks(240)));
        assert_eq!(m.apply(&to(0, 240, Row::Degree(6))), Ok(true));
        assert_eq!(notes(&m).notes[0].degree, Some(Degree::Between([6, 8])));
        let before = m.clone();
        assert!(m.apply(&to(1, 960, Row::Degree(5))).is_err(), "onto a note");
        assert!(
            m.apply(&to(0, 240, Row::Degree(14))).is_err(),
            "off the rows"
        );
        assert!(m.apply(&to(0, 240, Row::Drum)).is_err());
        assert_eq!(m, before);
    }

    /// A shift moves a note (a range as a whole) within its scale's rows;
    /// a degree set makes it a range or one again; the scale changed keeps
    /// what fits and refuses what does not.
    #[test]
    fn degrees_move_within_the_scale() {
        let mut m = pluck("{ degree = 14 }, { step = 240, degree = [2, 4] }");
        assert_eq!(m.apply(&Edit::note(0, 0, NoteOp::Shift(5))), Ok(true));
        assert_eq!(notes(&m).notes[0].degree, Some(Degree::Of(15)));
        assert_eq!(m.apply(&Edit::note(0, 1, NoteOp::Shift(-3))), Ok(true));
        assert_eq!(notes(&m).notes[1].degree, Some(Degree::Between([1, 3])));
        let fixed = Edit::note(0, 1, NoteOp::Degree(Degree::Between([2, 2])));
        assert_eq!(m.apply(&fixed), Ok(true));
        assert_eq!(notes(&m).notes[1].degree, Some(Degree::Of(2)));
        let chord = Edit::track(0, TrackOp::Scale(Scale::Chord));
        assert!(m.apply(&chord).is_err(), "15 is off the chord's rows");
    }

    /// A track of notes follows the transpose or not, written and read
    /// back so; one keyless on the chord's tones cannot (a chord tone
    /// shifted is one no more).
    #[test]
    fn a_track_follows_the_transpose_or_not() {
        let mut m = pluck("{ degree = 1 }");
        let follows = |on| Edit::track(0, TrackOp::Transposes(on));
        assert_eq!(m.apply(&follows(true)), Ok(true));
        assert!(notes(&m).transposes);
        let toml = m.to_toml();
        assert!(toml.contains("transposes = true"), "{toml}");
        assert_eq!(Jingle::read("test", &toml), Ok(m.clone()));
        assert_eq!(m.apply(&follows(false)), Ok(true));
        let mut chord = jingle("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nkeyless = \"chord\"\nnotes = [{ degree = 1 }]\n");
        assert!(chord.apply(&follows(true)).is_err());
    }

    /// Tracks added, renamed, re-instrumented and taken away (their keys
    /// following them, the others' as they were); a chosen track follows
    /// one taken away before it; the settings of a track set through its
    /// table and read back.
    #[test]
    fn tracks_come_and_go_and_their_settings_set() {
        let mut m = pluck("");
        let add = Edit::Add {
            instrument: "Chime".into(),
        };
        assert_eq!(m.apply(&add), Ok(true));
        assert_eq!(m.keys().tracks.len(), 2);
        let chime = m.keys().tracks[1];
        assert_eq!(m.tracks()[1].instrument(), Some("Chime"));
        let rename = Edit::track(1, TrackOp::Rename(Some(" bells ".into())));
        assert_eq!(m.apply(&rename), Ok(true));
        assert_eq!(m.tracks()[1].name(), Some("bells"));
        assert_ne!(m.keys().tracks[1], chime, "a track renamed is keyed anew");
        let bells = m.keys().tracks[1];
        let remove = Edit::track(0, TrackOp::Remove);
        assert_eq!(remap_track(&remove, Some(1)), Some(0));
        assert_eq!(remap_track(&remove, Some(0)), None);
        assert_eq!(remap_track(&add, Some(0)), Some(0));
        assert_eq!(m.apply(&remove), Ok(true));
        assert_eq!(m.keys().tracks, [bells]);
        let level = Edit::track(
            0,
            TrackOp::Param {
                param: LEVEL,
                value: 0.25,
            },
        );
        assert_eq!(m.apply(&level), Ok(true));
        assert_eq!(knobs(&m.tracks()[0])[LEVEL].value, 0.25);
        let mut call = jingle("[[track]]\nkind = \"call\"\nsays = \"good\"\n");
        let says = Edit::track(
            0,
            TrackOp::Param {
                param: 0,
                value: 1.0,
            },
        );
        assert_eq!(call.apply(&says), Ok(true));
        assert_eq!(knobs(&call.tracks()[0])[0].text(), "great");
        let mut trail = jingle("[[track]]\nkind = \"trail\"\ninstrument = \"Glitter\"\ncount = 4\nchance = 0.5\ndegree = [6, 15]\nvel = 0.5\n");
        let low = Edit::track(
            0,
            TrackOp::Param {
                param: 2,
                value: 15.0,
            },
        );
        assert_eq!(trail.apply(&low), Ok(true));
        let high = Edit::track(
            0,
            TrackOp::Param {
                param: 3,
                value: 14.0,
            },
        );
        assert!(trail.apply(&high).is_err(), "low over high");
        let k = knobs(&trail.tracks()[0])[1];
        assert_eq!((k.name(), k.at(0.504)), ("chance", 0.5));
    }

    /// A track retimed from the grid to seconds and back (at 120 beats a
    /// minute: a beat half a second), its drum set and let go of; its lists
    /// set whole (a coin's instruments and degrees, one at least; a track
    /// of one instrument one), its keyless notes, the jingle a jingle
    /// inside plays; a held note in bars and back; what the check refuses
    /// changes nothing.
    #[test]
    fn a_track_retimes_and_takes_every_list() {
        let mut m = pluck("{ degree = 1, len = 480 }, { step = 960, degree = 3 }");
        let mut t = notes(&m).clone();
        t.retime(Time::Secs);
        let at: Vec<(f64, Option<f64>)> = t.notes.iter().map(|n| (n.secs, n.hold)).collect();
        assert_eq!(at, [(0.0, Some(0.25)), (0.5, None)]);
        t.retime(Time::Grid);
        assert_eq!(t, *notes(&m), "back as it was");
        t.set_drum(Some(43.0));
        assert!(t.notes.iter().all(|n| n.degree.is_none()));
        t.set_drum(None);
        assert!(t.notes.iter().all(|n| n.degree == Some(Degree::Of(1))));
        // Lists, whole.
        let one = Edit::track(0, TrackOp::Instruments(vec!["Chime".into()]));
        assert_eq!(m.apply(&one), Ok(true));
        assert_eq!(m.tracks()[0].instrument(), Some("Chime"));
        let two = Edit::track(0, TrackOp::Instruments(vec!["A".into(), "B".into()]));
        assert!(m.apply(&two).is_err(), "a track of notes plays one");
        let keyless = Edit::track(0, TrackOp::Keyless(Keyless::Midi(96.0)));
        assert_eq!(m.apply(&keyless), Ok(true));
        let bars = Edit::note(0, 0, NoteOp::Bars(true));
        assert_eq!(m.apply(&bars), Ok(true));
        assert_eq!(notes(&m).notes[0].len, Some(Len::Bars { bars: 0.125 }));
        assert_eq!(m.apply(&Edit::note(0, 0, NoteOp::Bars(false))), Ok(true));
        assert_eq!(notes(&m).notes[0].len, Some(Len::Ticks(480)));
        assert!(m.apply(&Edit::note(0, 1, NoteOp::Bars(true))).is_err());
        let mut clink = jingle("[[track]]\nkind = \"clink\"\ninstruments = [\"CoinA\"]\ndegrees = [1]\nthick = 0.5\nwithin = 0.2\n");
        let coins = Edit::track(
            0,
            TrackOp::Instruments(vec!["CoinA".into(), "CoinB".into()]),
        );
        assert_eq!(clink.apply(&coins), Ok(true));
        assert_eq!(clink.tracks()[0].instruments().len(), 2);
        let none = Edit::track(0, TrackOp::Instruments(Vec::new()));
        assert!(clink.apply(&none).is_err(), "one at least");
        let degrees = Edit::track(0, TrackOp::Degrees(vec![1, 3, 5]));
        assert_eq!(clink.apply(&degrees), Ok(true));
        assert_eq!(clink.tracks()[0].degrees(), Some(&[1, 3, 5][..]));
        let off = Edit::track(0, TrackOp::Degrees(vec![16]));
        assert!(clink.apply(&off).is_err(), "off the scale's rows");
        let penta = Edit::track(0, TrackOp::Scale(Scale::Pentatonic));
        assert_eq!(clink.apply(&penta), Ok(true));
        assert_eq!(clink.tracks()[0].scale(), Some(Scale::Pentatonic));
        let mut sub = jingle("[[track]]\nkind = \"jingle\"\njingle = \"zap\"\n");
        let other = Edit::track(0, TrackOp::Jingle("tick".into()));
        assert_eq!(sub.apply(&other), Ok(true));
        assert!(sub
            .apply(&Edit::track(0, TrackOp::Jingle(" ".into())))
            .is_err());
        assert!(
            sub.apply(&degrees).is_err(),
            "a jingle inside has no degrees"
        );
    }

    /// A track made on an instrument is the one a file naming that
    /// instrument alone reads as.
    #[test]
    fn a_new_track_is_a_file_s_with_its_instrument_alone() {
        let read: Notes = toml::from_str("instrument = \"Pluck\"\n").unwrap();
        let mut made = Notes::on("Pluck".into());
        made.instrument = read.instrument.clone();
        assert_eq!(made, read);
    }
}
