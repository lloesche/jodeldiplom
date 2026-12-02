//! The moment the sequencer shows and edits, kept small: a moment
//! ([`Moment`]: what the game plays at an event) of tracks ([`Track`]: an
//! instrument's part, its notes, its level and the tiers it plays at), each
//! note ([`Note`]) on a sixteenth's step, so many steps long, on a degree of
//! the song's scale; what an edit asks of it ([`Edit`]) and how it is made
//! ([`Moment::apply`]). The game's own moment model stands in for it when
//! the widgets are wired in; this one holds only what they draw and change.
//!
//! One rule holds a track's notes together: two notes on one degree never
//! sound at once ([`Track::overlap`]). Every edit keeps it: a note is added
//! only where none sounds on its degree, made longer only up to the next
//! one there, moved only onto a degree free for all its steps.

use crate::tiers::Tier;

/// A beat's steps (sixteenths).
pub const STEPS_PER_BEAT: u16 = 4;
/// A bar's beats.
pub const BEATS_PER_BAR: u16 = 4;
/// The degrees a note can be on: 1 (the tonic) to 15, two octaves up.
pub const DEGREES: u8 = 15;

/// Whether degree `degree` is a tonic (1, 8, 15).
pub fn is_tonic(degree: u8) -> bool {
    degree >= 1 && (degree - 1).is_multiple_of(7)
}

/// The tiers a track plays at, as a set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tiers(u8);

impl Tiers {
    /// None.
    pub const NONE: Tiers = Tiers(0);
    /// Every tier.
    pub const ALL: Tiers = Tiers((1 << Tier::COUNT) - 1);

    /// The set of `tiers`.
    pub fn of(tiers: impl IntoIterator<Item = Tier>) -> Tiers {
        tiers
            .into_iter()
            .fold(Tiers::NONE, |set, t| Tiers(set.0 | 1 << t.index()))
    }

    /// From `tier` up to the top.
    pub fn from(tier: Tier) -> Tiers {
        Tiers::of(Tier::ALL.into_iter().filter(|t| *t >= tier))
    }

    /// Whether `tier` is in it.
    pub fn has(self, tier: Tier) -> bool {
        self.0 & 1 << tier.index() != 0
    }

    /// It with `tier` in it if it was not, out if it was.
    pub fn toggled(self, tier: Tier) -> Tiers {
        Tiers(self.0 ^ 1 << tier.index())
    }
}

/// A note: from its step, so many steps long, on a degree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// The step it starts on (0: the moment's first).
    pub step: u16,
    /// How many steps it lasts (1 at least).
    pub len: u16,
    /// Its degree of the scale (1 the tonic … [`DEGREES`]).
    pub degree: u8,
    /// How hard it is played (0 to 1).
    pub velocity: f32,
}

impl Note {
    /// A note on `step`, `len` steps long, on `degree`, played full.
    pub fn new(step: u16, len: u16, degree: u8) -> Note {
        Note {
            step,
            len: len.max(1),
            degree,
            velocity: 1.0,
        }
    }

    /// Played at `velocity`.
    pub fn velocity(self, velocity: f32) -> Note {
        Note {
            velocity: velocity.clamp(0.0, 1.0),
            ..self
        }
    }

    /// The step after its last.
    pub fn end(&self) -> u16 {
        self.step + self.len
    }

    /// Whether it sounds on `step`.
    pub fn covers(&self, step: u16) -> bool {
        (self.step..self.end()).contains(&step)
    }

    /// Whether it and `other` are on one degree and sound at once.
    fn clashes(&self, other: &Note) -> bool {
        self.degree == other.degree && self.step < other.end() && other.step < self.end()
    }
}

/// An instrument's part in a moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// The instrument it is played on, by its name.
    pub instrument: String,
    /// The tiers it plays at.
    pub tiers: Tiers,
    /// Its level (0 to 1).
    pub level: f32,
    /// Its notes, in order of their steps, then their degrees.
    pub notes: Vec<Note>,
}

impl Track {
    /// A part on `instrument`, playing at every tier, at three quarters'
    /// level, no notes yet.
    pub fn new(instrument: impl Into<String>) -> Track {
        Track {
            instrument: instrument.into(),
            tiers: Tiers::ALL,
            level: 0.75,
            notes: Vec::new(),
        }
    }

    /// The note sounding on `step` on `degree`.
    pub fn note_at(&self, step: u16, degree: u8) -> Option<usize> {
        self.notes
            .iter()
            .position(|n| n.covers(step) && n.degree == degree)
    }

    /// The notes sounding on `step`, on any degree.
    pub fn sounding(&self, step: u16) -> impl Iterator<Item = &Note> {
        self.notes.iter().filter(move |n| n.covers(step))
    }

    /// The first two of its notes on one degree sounding at once, if any:
    /// none in a track kept whole.
    pub fn overlap(&self) -> Option<(Note, Note)> {
        self.notes.iter().enumerate().find_map(|(i, a)| {
            self.notes[i + 1..]
                .iter()
                .find(|b| a.clashes(b))
                .map(|b| (*a, *b))
        })
    }

    /// Its notes put back in order.
    fn sort(&mut self) {
        self.notes.sort_by_key(|n| (n.step, n.degree));
    }
}

/// What the game plays at an event: its tracks over so many steps.
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    /// Its name ("Rung: Amazing ×16").
    pub name: String,
    /// How many steps (sixteenths) it lasts.
    pub steps: u16,
    /// Its tracks, from the top.
    pub tracks: Vec<Track>,
}

/// How far a toggle reaches on its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// The whole step (the overview's row): every note sounding there, on
    /// any degree.
    Step,
    /// One cell (the roll's): the note on its degree there.
    Cell,
}

/// What an edit asks of a moment. A track is named by its place, a note
/// by a step it sounds on and its degree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edit {
    /// The notes sounding on `step` (as far as `reach` goes) taken away;
    /// where there are none, one a step long added on `degree`.
    Toggle {
        /// The track.
        track: usize,
        /// The step.
        step: u16,
        /// The degree: the cell's, or a new note's.
        degree: u8,
        /// How far it reaches.
        reach: Reach,
    },
    /// The note sounding on `step` on `degree` made `len` steps long (at
    /// least one, never past the moment's end or into the next note on its
    /// degree).
    Stretch {
        /// The track.
        track: usize,
        /// A step the note sounds on.
        step: u16,
        /// Its degree.
        degree: u8,
        /// Its new length.
        len: u16,
    },
    /// The note sounding on `step` on `degree` moved `by` degrees (kept
    /// within the two octaves; never onto another note).
    Shift {
        /// The track.
        track: usize,
        /// A step the note sounds on.
        step: u16,
        /// Its degree.
        degree: u8,
        /// How many degrees up (under 0: down).
        by: i8,
    },
    /// The track plays at `tier` if it did not, no longer if it did.
    Tier {
        /// The track.
        track: usize,
        /// The tier.
        tier: Tier,
    },
    /// The track's level set (0 to 1).
    Level {
        /// The track.
        track: usize,
        /// Its level.
        level: f32,
    },
}

impl Edit {
    /// The track it is on.
    pub fn track(&self) -> usize {
        match *self {
            Edit::Toggle { track, .. }
            | Edit::Stretch { track, .. }
            | Edit::Shift { track, .. }
            | Edit::Tier { track, .. }
            | Edit::Level { track, .. } => track,
        }
    }
}

/// `degree` moved `by`, within the two octaves.
pub(super) fn shifted(degree: u8, by: i8) -> u8 {
    (i16::from(degree) + i16::from(by)).clamp(1, i16::from(DEGREES)) as u8
}

impl Moment {
    /// Makes `edit`, keeping every track whole ([`Track::overlap`]);
    /// whether anything changed.
    pub fn apply(&mut self, edit: &Edit) -> bool {
        let steps = self.steps;
        let Some(track) = self.tracks.get_mut(edit.track()) else {
            return false;
        };
        let changed = match *edit {
            Edit::Toggle {
                step,
                degree,
                reach,
                ..
            } => toggle(track, steps, step, degree, reach),
            Edit::Stretch {
                step, degree, len, ..
            } => stretch(track, steps, step, degree, len),
            Edit::Shift {
                step, degree, by, ..
            } => shift(track, step, degree, by),
            Edit::Tier { tier, .. } => {
                track.tiers = track.tiers.toggled(tier);
                true
            }
            Edit::Level { level, .. } => {
                let level = level.clamp(0.0, 1.0);
                let changed = level != track.level;
                track.level = level;
                changed
            }
        };
        debug_assert_eq!(track.overlap(), None, "{edit:?}");
        changed
    }
}

/// [`Edit::Toggle`] on `track`.
fn toggle(track: &mut Track, steps: u16, step: u16, degree: u8, reach: Reach) -> bool {
    if step >= steps {
        return false;
    }
    let before = track.notes.len();
    track
        .notes
        .retain(|n| !(n.covers(step) && (reach == Reach::Step || n.degree == degree)));
    if track.notes.len() == before {
        // Nothing sounds there on its degree: the new note has the step
        // to itself.
        track
            .notes
            .push(Note::new(step, 1, degree.clamp(1, DEGREES)));
        track.sort();
    }
    true
}

/// [`Edit::Stretch`] on `track`.
fn stretch(track: &mut Track, steps: u16, step: u16, degree: u8, len: u16) -> bool {
    let Some(i) = track.note_at(step, degree) else {
        return false;
    };
    let note = track.notes[i];
    let next = track
        .notes
        .iter()
        .filter(|n| n.degree == degree && n.step > note.step)
        .map(|n| n.step)
        .min()
        .unwrap_or(steps)
        .min(steps);
    let len = len.clamp(1, (next - note.step).max(1));
    track.notes[i].len = len;
    len != note.len
}

/// [`Edit::Shift`] on `track`.
fn shift(track: &mut Track, step: u16, degree: u8, by: i8) -> bool {
    let Some(i) = track.note_at(step, degree) else {
        return false;
    };
    let moved = Note {
        degree: shifted(degree, by),
        ..track.notes[i]
    };
    let taken = track
        .notes
        .iter()
        .enumerate()
        .any(|(k, n)| k != i && n.clashes(&moved));
    if moved.degree == degree || taken {
        return false;
    }
    track.notes[i] = moved;
    track.sort();
    true
}
