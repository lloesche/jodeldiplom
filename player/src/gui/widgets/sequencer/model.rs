//! What the sequencer shows and edits: a moment ([`Moment`]: what the game
//! plays at an event) of tracks ([`Track`]: an instrument's part, its
//! notes, its level and the tiers it plays at), each note ([`Note`]) on a
//! sixteenth's step, so many steps long, on a degree of the song's scale.
//! What a press on the widgets asks ([`Edit`]) and how it changes the
//! moment ([`Moment::apply`]); where the keys' cursor is ([`Focus`]) and
//! what a key asks there ([`Focus::press`]).

use crate::tiers::Tier;

/// A beat's steps (sixteenths).
pub const STEPS_PER_BEAT: u16 = 4;
/// A bar's beats.
pub const BEATS_PER_BAR: u16 = 4;
/// The degrees a note can be on: 1 (the tonic) to 15, two octaves up.
pub const DEGREES: u8 = 15;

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
}

/// An instrument's part in a moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// Its name: its instrument's.
    pub name: String,
    /// The tiers it plays at.
    pub tiers: Tiers,
    /// Its level (0 to 1).
    pub level: f32,
    /// A drum: one pitch, its notes drawn as dots.
    pub drum: bool,
    /// The degree a note added by a step's press takes.
    pub degree: u8,
    /// Its notes, in order of their steps.
    pub notes: Vec<Note>,
}

impl Track {
    /// A track named `name`, playing at every tier, at three quarters'
    /// level, no notes yet, its new notes on the tonic.
    pub fn new(name: impl Into<String>) -> Track {
        Track {
            name: name.into(),
            tiers: Tiers::ALL,
            level: 0.75,
            drum: false,
            degree: 1,
            notes: Vec::new(),
        }
    }

    /// The note sounding on `step` on `degree` (any degree: none), the
    /// one on `degree` first where there are several.
    pub fn note_at(&self, step: u16, degree: Option<u8>) -> Option<usize> {
        let on = |n: &Note| n.covers(step);
        match degree {
            Some(d) => self.notes.iter().position(|n| on(n) && n.degree == d),
            None => self.notes.iter().position(on),
        }
    }

    /// Its notes put back in order of their steps, then their degrees.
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

/// What a press on the sequencer asks of the moment. A track is named by
/// its place, a note by a step it sounds on and its degree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edit {
    /// The track chosen (its name pressed): its piano roll opens.
    Select {
        /// The track.
        track: usize,
    },
    /// A note on `step` taken away where one sounds there (on `degree`,
    /// or on any where none is given: all those sounding there), else one
    /// a step long added (on `degree`, or on the track's own).
    Toggle {
        /// The track.
        track: usize,
        /// The step.
        step: u16,
        /// The degree (none: the overview's row, any degree).
        degree: Option<u8>,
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
    /// within the two octaves; not onto another note).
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
            Edit::Select { track }
            | Edit::Toggle { track, .. }
            | Edit::Stretch { track, .. }
            | Edit::Shift { track, .. }
            | Edit::Tier { track, .. }
            | Edit::Level { track, .. } => track,
        }
    }

    /// Where the keys' cursor goes with it: onto the step and degree
    /// pressed, the degree a note moved to; none for what is not on a
    /// step (the track's name, its tiers, its level).
    pub fn focus(&self, moment: &Moment) -> Option<Focus> {
        let at = |track: usize, step: u16, degree: u8| Focus {
            track,
            step,
            degree,
        };
        match *self {
            Edit::Toggle {
                track,
                step,
                degree,
            } => {
                let home = moment.tracks.get(track).map_or(1, |t| t.degree);
                Some(at(track, step, degree.unwrap_or(home)))
            }
            Edit::Stretch {
                track,
                step,
                degree,
                ..
            } => Some(at(track, step, degree)),
            Edit::Shift {
                track,
                step,
                degree,
                by,
            } => Some(at(track, step, shifted(degree, by))),
            Edit::Select { .. } | Edit::Tier { .. } | Edit::Level { .. } => None,
        }
    }
}

/// `degree` moved `by`, within the two octaves.
fn shifted(degree: u8, by: i8) -> u8 {
    (i16::from(degree) + i16::from(by)).clamp(1, i16::from(DEGREES)) as u8
}

impl Moment {
    /// Its bars (whole or begun).
    pub fn bars(&self) -> u16 {
        self.steps.div_ceil(STEPS_PER_BEAT * BEATS_PER_BAR)
    }

    /// Makes `edit`; whether anything changed.
    pub fn apply(&mut self, edit: &Edit) -> bool {
        let steps = self.steps;
        let Some(track) = self.tracks.get_mut(edit.track()) else {
            return false;
        };
        match *edit {
            Edit::Select { .. } => false,
            Edit::Toggle { step, degree, .. } => {
                if step >= steps {
                    return false;
                }
                let before = track.notes.len();
                track
                    .notes
                    .retain(|n| !(n.covers(step) && degree.is_none_or(|d| n.degree == d)));
                if track.notes.len() == before {
                    let degree = degree.unwrap_or(track.degree).clamp(1, DEGREES);
                    track.notes.push(Note::new(step, 1, degree));
                    track.sort();
                }
                true
            }
            Edit::Stretch {
                step, degree, len, ..
            } => {
                let Some(i) = track.note_at(step, Some(degree)) else {
                    return false;
                };
                let note = track.notes[i];
                let next = track
                    .notes
                    .iter()
                    .filter(|n| n.degree == degree && n.step > note.step)
                    .map(|n| n.step)
                    .min()
                    .unwrap_or(steps);
                let len = len.clamp(1, (next.min(steps) - note.step).max(1));
                let changed = len != note.len;
                track.notes[i].len = len;
                changed
            }
            Edit::Shift {
                step, degree, by, ..
            } => {
                let Some(i) = track.note_at(step, Some(degree)) else {
                    return false;
                };
                let note = track.notes[i];
                let to = shifted(degree, by);
                let taken = track.notes.iter().enumerate().any(|(k, n)| {
                    k != i && n.degree == to && n.step < note.end() && note.step < n.end()
                });
                if to == degree || taken {
                    return false;
                }
                track.notes[i].degree = to;
                track.sort();
                true
            }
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
        }
    }
}

/// Where the keys' cursor is: a track, a step, a degree (the roll's row;
/// in the overview, the degree of the note it is on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Focus {
    /// The track.
    pub track: usize,
    /// The step.
    pub step: u16,
    /// The degree.
    pub degree: u8,
}

/// Which widget the keys are on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum On {
    /// The overview: up and down go from track to track.
    Steps,
    /// The piano roll: up and down go from degree to degree.
    Roll,
}

/// What a key asks of the sequencer (the window binds the keys:
/// arrows, enter, `+`/`-`, shift with the arrows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// The step before.
    Left,
    /// The next step.
    Right,
    /// The track above (the overview), the degree above (the roll).
    Up,
    /// The track below, the degree below.
    Down,
    /// A note added or taken away there.
    Enter,
    /// The note there a degree up.
    Raise,
    /// The note there a degree down.
    Lower,
    /// The note there a step longer.
    Longer,
    /// The note there a step shorter.
    Shorter,
}

/// What a key comes to: where the cursor goes, and what it asks of the
/// moment (none: only the cursor moves).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    /// Where the cursor is now.
    pub focus: Focus,
    /// What the moment is asked.
    pub edit: Option<Edit>,
}

impl Focus {
    /// The cursor at the moment's start on `track`, on its own degree.
    pub fn start(moment: &Moment, track: usize) -> Focus {
        Focus {
            track,
            step: 0,
            degree: moment.tracks.get(track).map_or(1, |t| t.degree),
        }
    }

    /// What `press` comes to with the keys `on` a widget of `moment`.
    pub fn press(self, press: Press, on: On, moment: &Moment) -> Answer {
        let moved = |focus: Focus| Answer { focus, edit: None };
        let last_step = moment.steps.saturating_sub(1);
        let tracks = moment.tracks.len();
        let Some(track) = moment.tracks.get(self.track) else {
            return moved(self);
        };
        // The note the cursor is on: on its degree in the roll; in the
        // overview, any there (the one on its degree first).
        let note = || {
            let i = match on {
                On::Roll => track.note_at(self.step, Some(self.degree)),
                On::Steps => track
                    .note_at(self.step, Some(self.degree))
                    .or_else(|| track.note_at(self.step, None)),
            }?;
            Some(track.notes[i])
        };
        let edit = |edit: Edit| Answer {
            focus: edit.focus(moment).unwrap_or(self),
            edit: Some(edit),
        };
        match (press, on) {
            (Press::Left, _) => moved(Focus {
                step: self.step.saturating_sub(1),
                ..self
            }),
            (Press::Right, _) => moved(Focus {
                step: (self.step + 1).min(last_step),
                ..self
            }),
            (Press::Up | Press::Down, On::Steps) => {
                let to = match press {
                    Press::Up => self.track.saturating_sub(1),
                    _ => (self.track + 1).min(tracks.saturating_sub(1)),
                };
                let t = &moment.tracks[to];
                let degree = t
                    .note_at(self.step, None)
                    .map_or(t.degree, |i| t.notes[i].degree);
                moved(Focus {
                    track: to,
                    degree,
                    ..self
                })
            }
            (Press::Up | Press::Down, On::Roll) => moved(Focus {
                degree: shifted(self.degree, if press == Press::Up { 1 } else { -1 }),
                ..self
            }),
            (Press::Enter, _) => edit(Edit::Toggle {
                track: self.track,
                step: self.step,
                degree: match on {
                    On::Roll => Some(self.degree),
                    On::Steps => None,
                },
            }),
            (Press::Raise | Press::Lower, _) => match note() {
                Some(n) => edit(Edit::Shift {
                    track: self.track,
                    step: self.step,
                    degree: n.degree,
                    by: if press == Press::Raise { 1 } else { -1 },
                }),
                None => moved(self),
            },
            (Press::Longer | Press::Shorter, _) => match note() {
                Some(n) => Answer {
                    focus: Focus {
                        degree: n.degree,
                        ..self
                    },
                    edit: Some(Edit::Stretch {
                        track: self.track,
                        step: self.step,
                        degree: n.degree,
                        len: if press == Press::Longer {
                            n.len + 1
                        } else {
                            n.len.saturating_sub(1).max(1)
                        },
                    }),
                },
                None => moved(self),
            },
        }
    }
}
