//! A moment changed by an editor (the Synth tab's sequencer): what an
//! edit asks ([`Edit`]: of the moment, of a track, [`TrackOp`], of a note,
//! [`NoteOp`]) and how it is made ([`Moment::applied`]). An edit is made
//! on a copy (its tracks through the moment's own track edit, so their
//! keys follow them), its track's notes put back in time order, and the
//! copy checked ([`Moment::check`]): one the check refuses (two notes on
//! one pitch at once at a tier both play at, a degree off its scale's
//! rows, a note's tiers not its track's …) changes nothing and says why.
//! So whatever the editor does, the moment stays one its file may say.
//!
//! A note is named by its track and its place among the track's notes;
//! a step and a length are ticks ([`TICKS`] a sixteenth), a track's start
//! its bars ([`BAR`] ticks each, as the editor draws them) and ticks. A
//! track's settings off the grid are its table's ([`super::knobs`]).

use super::knobs::{self, Param};
use super::{
    Anchor, Degree, Follows, Instrument, Keyless, Lands, Len, Moment, Note, Notes, Scale, Tiers,
    Time, Track, When, TICKS,
};
use crate::tiers::Tier;

/// Ticks a bar, as the editor draws the grid (four beats).
pub const BAR: i32 = 16 * TICKS;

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

/// What an edit asks of a moment.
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
        /// Its instrument.
        instrument: Instrument,
    },
    /// Where the moment lands.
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
    /// The notes there (starting within `width` ticks from `step`, or
    /// held over `step`; as far as `reach` goes: on `row`, or on any)
    /// taken away; where there are none, one added on `row` at `step`:
    /// held `width` ticks where the track's notes are held, else as its
    /// patch holds it.
    Toggle {
        /// Ticks from the track's start.
        step: i32,
        /// The cell's width, ticks.
        width: i32,
        /// The row.
        row: Row,
        /// How far it reaches.
        reach: Reach,
    },
    /// It plays at the tier (none: under the first) if it did not, no
    /// longer if it did.
    Tier(Option<Tier>),
    /// A track of notes' scale (its notes' degrees kept where its rows
    /// hold them).
    Scale(Scale),
    /// Its instrument (a track of notes', a trail's, a climb's).
    Instrument(Instrument),
    /// Its name (none: it is no layer).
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
    /// Held so many ticks (none: as its patch holds it), never into the
    /// next note on its pitch.
    Stretch(Option<i32>),
    /// Moved so many rows up (under 0: down; a range as a whole), within
    /// its scale's rows.
    Shift(i32),
    /// Moved to `step` (ticks from its track's start), its lowest degree
    /// onto `row` (a range as a whole; a drum's stays on its row): one the
    /// check refuses (onto a note on its pitch, off its scale's rows)
    /// changes nothing.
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
    /// It plays at the tier if it did not, no longer if it did (its chip:
    /// some of its track's tiers; all of them again: no chip).
    Tier(Option<Tier>),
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
    /// Its tiers, to change.
    fn tiers_mut(&mut self) -> &mut Tiers {
        match self {
            Track::Notes(t) => &mut t.tiers,
            Track::Clink(t) => &mut t.tiers,
            Track::Trail(t) => &mut t.tiers,
            Track::Shower(t) => &mut t.tiers,
            Track::Climb(t) => &mut t.tiers,
            Track::Call(t) => &mut t.tiers,
            Track::Moment(t) => &mut t.tiers,
        }
    }

    /// Its name, to change.
    fn name_mut(&mut self) -> &mut Option<String> {
        match self {
            Track::Notes(t) => &mut t.name,
            Track::Clink(t) => &mut t.name,
            Track::Trail(t) => &mut t.name,
            Track::Shower(t) => &mut t.name,
            Track::Climb(t) => &mut t.name,
            Track::Call(t) => &mut t.name,
            Track::Moment(t) => &mut t.name,
        }
    }

    /// Its notes, if it is a track of notes on the grid (what the
    /// sequencer's grid shows).
    pub fn grid(&self) -> Option<&Notes> {
        match self {
            Track::Notes(n) if n.time == Time::Grid => Some(n),
            _ => None,
        }
    }

    /// Its instrument, if it has one (the first of a clink's or a
    /// shower's).
    pub fn instrument(&self) -> Option<&Instrument> {
        self.instruments().first()
    }

    /// What it says of itself in an editor's row: its instrument (or its
    /// kind), and its layer's name.
    pub fn label(&self) -> (String, Option<&str>) {
        let what = match self {
            Track::Notes(n) => n.instrument.name.clone(),
            Track::Call(_) => "Announcer".to_owned(),
            Track::Moment(s) => format!("→ {}", s.moment),
            t => format!(
                "{} · {}",
                t.kind(),
                t.instrument().map_or("", |i| i.name.as_str())
            ),
        };
        (what, self.name())
    }
}

impl Notes {
    /// A track on `instrument` with no notes, every other key as a file
    /// leaving it out has it.
    pub fn on(instrument: Instrument) -> Notes {
        Notes {
            name: None,
            tiers: Tiers::ALL,
            when: When::default(),
            instrument,
            level: 1.0,
            tier_level: None,
            anchor: Anchor::default(),
            at_bars: 0,
            at: 0,
            at_secs: 0.0,
            time: Time::Grid,
            scale: Scale::default(),
            register: 60,
            drum: None,
            keyless: Keyless::default(),
            follows: Follows::default(),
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

    /// The ticks `n` is held (none: as its patch holds it), a bar
    /// [`BAR`].
    pub fn held(n: &Note) -> Option<i32> {
        match n.len {
            Some(Len::Ticks(t)) => Some(t),
            Some(Len::Bars { bars }) => Some((bars * f64::from(BAR)).round() as i32),
            None => None,
        }
    }

    /// The notes there: starting within `width` from `step`, or held over
    /// `step`; on `row` (none: on any).
    pub fn at(&self, step: i32, width: i32, row: Option<Row>) -> impl Iterator<Item = usize> + '_ {
        (self.notes.iter().enumerate())
            .filter(move |(_, n)| {
                let starts = (step..step + width.max(1)).contains(&n.step);
                let over = Notes::held(n).is_some_and(|l| n.step < step && step < n.step + l);
                (starts || over) && row.is_none_or(|r| r.holds(n))
            })
            .map(|(k, _)| k)
    }

    /// The row a note added in the overview goes on: the drum, else the
    /// lowest degree of its first note, else the tonic.
    pub fn default_row(&self) -> Row {
        if self.drum.is_some() {
            return Row::Drum;
        }
        self.notes.first().map_or(Row::Degree(1), Row::of)
    }

    /// Its notes in time order (by step, then degree).
    fn sort(&mut self) {
        self.notes
            .sort_by_key(|n| (n.step, n.degree.map_or(i32::MIN, |d| d.span().0)));
    }
}

impl Moment {
    /// It with `edit` made, checked ([`Moment::check`]); or why the check
    /// refused it.
    pub fn applied(&self, edit: &Edit) -> Result<Moment, String> {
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

    /// Makes `edit` ([`Moment::applied`]); whether it changed anything, or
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
            if n.time != Time::Grid {
                return Err("timed by seconds: not on the grid".into());
            }
            let on = (reach == Reach::Cell).then_some(row);
            let there: Vec<usize> = n.at(step, width, on).collect();
            if there.is_empty() {
                let held = n.notes.iter().any(|n| n.len.is_some());
                n.notes.push(Note {
                    step,
                    secs: 0.0,
                    degree: match row {
                        Row::Degree(d) => Some(Degree::Of(d)),
                        Row::Drum => None,
                    },
                    vel: 1.0,
                    pan: 0.0,
                    detune: 0.0,
                    len: held.then_some(Len::Ticks(width.max(1))),
                    hold: None,
                    line: 0,
                    tiers: None,
                });
            } else {
                for k in there.into_iter().rev() {
                    n.notes.remove(k);
                }
            }
            n.sort();
        }
        &TrackOp::Tier(tier) => {
            let tiers = t.tiers_mut();
            let on = !tiers.has(tier);
            *tiers = if on {
                tiers.with(tier)
            } else {
                tiers.without(tier)
            };
            if let Track::Notes(n) = t {
                // A level for a tier it plays at newly: its nearest's.
                if let Some(levels) = n.tier_level.as_mut().filter(|_| on) {
                    levels.0[super::TierLevels::place(tier)] = Some(levels.near(tier));
                }
                // Its notes' chips lose the tier with it.
                let all = n.tiers;
                for note in &mut n.notes {
                    if let Some(chip) = note.tiers {
                        let kept = chip.and(all);
                        note.tiers = (kept != all).then_some(kept);
                    }
                }
            }
        }
        &TrackOp::Scale(scale) => notes_of(t)?.scale = scale,
        TrackOp::Instrument(instrument) => match t {
            Track::Notes(n) => n.instrument = instrument.clone(),
            Track::Trail(n) => n.instrument = instrument.clone(),
            Track::Climb(n) => n.instrument = instrument.clone(),
            _ => return Err("its instruments are a list (in its file)".into()),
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
    match *op {
        NoteOp::Delete => {
            t.notes.remove(note);
        }
        NoteOp::Stretch(len) => {
            let len = len.map(|l| {
                // Never into the next note on its pitch.
                let next = (t.notes.iter().enumerate())
                    .filter(|&(k, m)| {
                        k != note && m.step > n.step && m.degree == n.degree && m.detune == n.detune
                    })
                    .map(|(_, m)| m.step - n.step)
                    .min()
                    .unwrap_or(i32::MAX);
                l.clamp(1, next.max(1))
            });
            t.notes[note].len = len.map(Len::Ticks);
        }
        NoteOp::Shift(by) => {
            let d = n.degree.ok_or("a drum's note has one row")?;
            let (low, high) = d.span();
            let by = by.clamp(1 - low, t.scale.top() - high);
            t.notes[note].degree = Some(match d {
                Degree::Of(d) => Degree::Of(d + by),
                Degree::Between([a, b]) => Degree::Between([a + by, b + by]),
            });
            t.sort();
        }
        NoteOp::Move { step, row } => {
            let degree = match (n.degree, row) {
                (None, Row::Drum) => None,
                (Some(d), Row::Degree(to)) => {
                    let by = to - d.span().0;
                    Some(match d {
                        Degree::Of(d) => Degree::Of(d + by),
                        Degree::Between([a, b]) => Degree::Between([a + by, b + by]),
                    })
                }
                _ => return Err("a drum's note has one row".into()),
            };
            t.notes[note].step = step;
            t.notes[note].degree = degree;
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
        NoteOp::Tier(tier) => {
            let chip = n.tiers.unwrap_or(t.tiers);
            let chip = if chip.has(tier) {
                chip.without(tier)
            } else {
                chip.with(tier)
            };
            t.notes[note].tiers = (chip != t.tiers).then_some(chip);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moment::knobs::{knobs, LEVEL};

    fn moment(text: &str) -> Moment {
        Moment::read("test", &format!("lands = \"now\"\n{text}")).unwrap()
    }

    fn pluck(notes: &str) -> Moment {
        moment(&format!(
            "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{notes}]\n"
        ))
    }

    fn notes(m: &Moment) -> &Notes {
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
    /// refused (nothing changes), a note's chip disjoint from another's
    /// on its pitch at once is fine.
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
        // Disjoint chips on one pitch at once.
        let mut chips =
            pluck("{ degree = 1, tiers = [\"Good\"] }, { degree = 1, tiers = [\"Great\"] }");
        let more = Edit::note(0, 0, NoteOp::Tier(Some(Tier::ALL[1])));
        assert!(chips.apply(&more).is_err());
        assert_eq!(chips.apply(&Edit::note(0, 0, NoteOp::Tier(None))), Ok(true));
        let chip = notes(&chips).notes[0].tiers.unwrap();
        assert!(chip.has(None) && chip.has(Some(Tier::ALL[0])));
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

    /// A track's tiers: none and each tier toggled; a level found for a
    /// tier newly played where it has its tiers' levels; its notes' chips
    /// lose a tier it no longer plays (one left with none is refused).
    #[test]
    fn a_track_s_tiers_toggle_with_their_levels_and_chips() {
        let text = "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\ntiers = [\"Good\", \"Great\"]\ntier_level = { Good = 0.5, Great = 0.7 }\nnotes = [{ degree = 1, tiers = [\"Great\"] }, { step = 240, degree = 1, tiers = [\"Good\"] }]\n";
        let mut m = moment(text);
        let tier = |tier| Edit::track(0, TrackOp::Tier(tier));
        assert_eq!(m.apply(&tier(None)), Ok(true));
        let n = notes(&m);
        assert!(n.tiers.has(None));
        assert_eq!(n.tier_level.unwrap().at(None), 0.5);
        assert!(
            m.apply(&tier(Some(Tier::ALL[1]))).is_err(),
            "a chip left empty"
        );
        let toml = m.to_toml();
        assert_eq!(Moment::read("test", &toml), Ok(m));
    }

    /// Tracks added, renamed, re-instrumented and taken away (their keys
    /// following them, the others' as they were); a chosen track follows
    /// one taken away before it; the settings of a track set through its
    /// table and read back.
    #[test]
    fn tracks_come_and_go_and_their_settings_set() {
        let mut m = pluck("");
        let add = Edit::Add {
            instrument: Instrument::named("Chime"),
        };
        assert_eq!(m.apply(&add), Ok(true));
        assert_eq!(m.keys().tracks.len(), 2);
        let chime = m.keys().tracks[1];
        assert_eq!(
            m.tracks()[1].instrument(),
            Some(&Instrument::named("Chime"))
        );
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
        let mut call = moment("[[track]]\nkind = \"call\"\nsays = \"name\"\n");
        let says = Edit::track(
            0,
            TrackOp::Param {
                param: 0,
                value: 1.0,
            },
        );
        assert_eq!(call.apply(&says), Ok(true));
        assert_eq!(knobs(&call.tracks()[0])[0].text(), "times");
        let mut trail = moment("[[track]]\nkind = \"trail\"\ninstrument = \"Glitter\"\ncount = 4\nchance = 0.5\ndegree = [6, 15]\nvel = 0.5\n");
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

    /// A track made on an instrument is the one a file naming that
    /// instrument alone reads as.
    #[test]
    fn a_new_track_is_a_file_s_with_its_instrument_alone() {
        let read: Notes = toml::from_str("instrument = \"Pluck\"\n").unwrap();
        let mut made = Notes::on(Instrument::named("Pluck"));
        made.instrument = read.instrument.clone();
        assert_eq!(made, read);
    }
}
