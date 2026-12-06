//! A track of notes' axis in an editor ([`Axis`]): where its notes lie
//! and how long they are held, in the positions its roll is drawn and its
//! cursor moves in. On the grid the positions are ticks from the jingle's
//! hit (the jingle's grid, every row's columns); a track timed by seconds
//! counts milliseconds from its own start ([`MS`] a second), on a grid of
//! its own ([`SNAP_MS`] a step). What a note's time is on its track
//! ([`Time::when`], [`Time::held`]) and how it is set are [`Time`]'s, the
//! one place a step or a seconds' value is read or written for an editor.

use super::cursor::Span;
use super::edit::{Row, BAR};
use super::{Len, Note, Notes, Time};

/// Milliseconds a second: a track timed by seconds lays its notes on an
/// editor's axis in them.
pub const MS: f64 = 1000.0;

/// The step a track timed by seconds snaps to, milliseconds.
pub const SNAP_MS: i32 = 5;

/// A track timed by seconds' "beat" and "bar", milliseconds: its roll's
/// patches a tenth of a second wide, the warmer one and the numbers each
/// half second.
pub(super) const TENTH: i32 = 100;
pub(super) const HALF: i32 = 500;

/// `secs` in whole milliseconds.
pub(super) fn millis(secs: f64) -> i32 {
    (secs * MS).round() as i32
}

/// `ms` in seconds.
pub(super) fn secs(ms: i32) -> f64 {
    f64::from(ms) / MS
}

impl Time {
    /// Where `n` lies on its track timed so: its step (ticks) on the grid,
    /// its seconds in milliseconds timed by seconds.
    pub fn when(self, n: &Note) -> i32 {
        match self {
            Time::Grid => n.step,
            Time::Secs => millis(n.secs),
        }
    }

    /// How long `n` is held, so counted (none: as its patch holds it): its
    /// ticks on the grid (bars [`BAR`] each), its hold in milliseconds
    /// timed by seconds.
    pub fn held(self, n: &Note) -> Option<i32> {
        match (self, n.len) {
            (Time::Grid, Some(Len::Ticks(t))) => Some(t),
            (Time::Grid, Some(Len::Bars { bars })) => Some((bars * f64::from(BAR)).round() as i32),
            (Time::Grid, None) => None,
            (Time::Secs, _) => n.hold.map(millis),
        }
    }

    /// `n` put at `at` on its track timed so.
    pub(super) fn put(self, n: &mut Note, at: i32) {
        match self {
            Time::Grid => n.step = at,
            Time::Secs => n.secs = secs(at),
        }
    }

    /// `n` held `len` (none: as its patch holds it).
    pub(super) fn hold(self, n: &mut Note, len: Option<i32>) {
        match self {
            Time::Grid => n.len = len.map(Len::Ticks),
            Time::Secs => n.hold = len.map(secs),
        }
    }

    /// Where a note of a track timed so is, to order them by: its step
    /// (or seconds, to the last digit), then its degree (the drum's
    /// first). What the check holds a file's notes to, and what an edit
    /// sorts them by.
    pub(super) fn place(self, n: &Note) -> (f64, i32) {
        let at = match self {
            Time::Grid => f64::from(n.step),
            Time::Secs => n.secs,
        };
        (at, n.degree.map_or(i32::MIN, |d| d.span().0))
    }

    /// `n` moved to `at` on its track timed so, its lowest degree onto
    /// `row` (a range as a whole); a drum's stays on its row, and neither
    /// goes onto the other's.
    pub fn moved(self, n: &Note, at: i32, row: Row) -> Result<Note, String> {
        let degree = match (n.degree, row) {
            (None, Row::Drum) => None,
            (Some(d), Row::Degree(to)) => Some(d.shifted(to - d.span().0)),
            _ => return Err("a drum's note has one row".into()),
        };
        let mut moved = Note { degree, ..*n };
        self.put(&mut moved, at);
        Ok(moved)
    }
}

/// The axis of a track of notes' roll: the grid it is drawn over (its
/// span, whose time says what a position counts), and where its naught
/// lies, ticks from the hit (its start on the grid; timed by seconds, its
/// own start: naught). A position on it is the origin and a note's own
/// time ([`Axis::at`]); an edit's step is a position less the origin
/// ([`Axis::step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    /// The grid its positions lie on.
    pub span: Span,
    /// Where its naught lies, ticks from the hit.
    pub origin: i32,
}

impl Axis {
    /// The axis of the track of notes `t` in a jingle shown over `grid`:
    /// on the grid that grid, from its start; timed by seconds its own
    /// seconds, from naught to the half second after its latest note's end
    /// (a tenth of a second past it at least), in steps of [`SNAP_MS`].
    pub fn of(grid: Span, t: &Notes) -> Axis {
        match t.time {
            Time::Grid => Axis {
                span: grid,
                origin: t.start(),
            },
            Time::Secs => {
                let end = (t.notes.iter())
                    .map(|n| t.time.when(n) + t.time.held(n).unwrap_or(0).max(1))
                    .max()
                    .unwrap_or(0);
                let span = Span {
                    from: 0,
                    to: (end + TENTH).div_euclid(HALF).max(0) * HALF + HALF,
                    res: SNAP_MS,
                    time: Time::Secs,
                };
                Axis { span, origin: 0 }
            }
        }
    }

    /// The jingle's own grid, `grid`, for a track not of notes: ticks from
    /// the hit.
    pub fn grid(grid: Span) -> Axis {
        Axis {
            span: grid,
            origin: 0,
        }
    }

    /// What its positions count.
    pub fn time(&self) -> Time {
        self.span.time
    }

    /// A step's length.
    pub fn res(&self) -> i32 {
        self.span.res
    }

    /// Where `n` lies on it.
    pub fn at(&self, n: &Note) -> i32 {
        self.origin + self.time().when(n)
    }

    /// How long `n` is held on it (none: as its patch holds it).
    pub fn held(&self, n: &Note) -> Option<i32> {
        self.time().held(n)
    }

    /// The step on its track position `at` is (what an edit names).
    pub fn step(&self, at: i32) -> i32 {
        at - self.origin
    }

    /// Its last step's position.
    pub fn last(&self) -> i32 {
        self.span.at(self.span.steps() - 1)
    }
}
