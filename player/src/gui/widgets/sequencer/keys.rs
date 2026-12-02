//! The keys' cursor over the sequencer ([`Focus`]) and what a key asks
//! there ([`Focus::press`]): the window binds the keys (arrows, `enter`,
//! `+`/`-`, shift with the arrows) to a [`Press`] and makes the edit that
//! comes of it.

use super::model::{shifted, Edit, Moment, Note, Reach};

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

/// What a key asks of the sequencer.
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
    /// The cursor at the moment's start on `track`, on `degree`.
    pub fn start(track: usize, degree: u8) -> Focus {
        Focus {
            track,
            step: 0,
            degree,
        }
    }

    /// Where the cursor goes with `edit`: onto its step and degree, the
    /// degree a note moved to; none for what is not on a step.
    pub fn after(edit: &Edit) -> Option<Focus> {
        let at = |track, step, degree| {
            Some(Focus {
                track,
                step,
                degree,
            })
        };
        match *edit {
            Edit::Toggle {
                track,
                step,
                degree,
                ..
            }
            | Edit::Stretch {
                track,
                step,
                degree,
                ..
            } => at(track, step, degree),
            Edit::Shift {
                track,
                step,
                degree,
                by,
            } => at(track, step, shifted(degree, by)),
            Edit::Tier { .. } | Edit::Level { .. } => None,
        }
    }

    /// What `press` comes to with the keys `on` a widget of `moment`, a
    /// note added there going on `degree` (the overview's; the roll's is
    /// the cursor's own).
    pub fn press(self, press: Press, on: On, degree: u8, moment: &Moment) -> Answer {
        let moved = |focus: Focus| Answer { focus, edit: None };
        let Some(track) = moment.tracks.get(self.track) else {
            return moved(self);
        };
        // The note the cursor is on: on its degree; in the overview, else
        // any there.
        let note: Option<Note> = track
            .note_at(self.step, self.degree)
            .map(|i| track.notes[i])
            .or_else(|| match on {
                On::Steps => track.sounding(self.step).next().copied(),
                On::Roll => None,
            });
        let edit = |edit: Edit| Answer {
            focus: Focus::after(&edit).unwrap_or(self),
            edit: Some(edit),
        };
        let (t, step) = (self.track, self.step);
        match (press, on) {
            (Press::Left, _) => moved(Focus {
                step: step.saturating_sub(1),
                ..self
            }),
            (Press::Right, _) => moved(Focus {
                step: (step + 1).min(moment.steps.saturating_sub(1)),
                ..self
            }),
            (Press::Up | Press::Down, On::Steps) => {
                let to = match press {
                    Press::Up => t.saturating_sub(1),
                    _ => (t + 1).min(moment.tracks.len() - 1),
                };
                let there = moment.tracks[to].sounding(step).next();
                moved(Focus {
                    track: to,
                    degree: there.map_or(degree, |n| n.degree),
                    ..self
                })
            }
            (Press::Up | Press::Down, On::Roll) => moved(Focus {
                degree: shifted(self.degree, if press == Press::Up { 1 } else { -1 }),
                ..self
            }),
            (Press::Enter, On::Steps) => edit(Edit::Toggle {
                track: t,
                step,
                degree,
                reach: Reach::Step,
            }),
            (Press::Enter, On::Roll) => edit(Edit::Toggle {
                track: t,
                step,
                degree: self.degree,
                reach: Reach::Cell,
            }),
            (Press::Raise | Press::Lower, _) => note.map_or(moved(self), |n| {
                edit(Edit::Shift {
                    track: t,
                    step,
                    degree: n.degree,
                    by: if press == Press::Raise { 1 } else { -1 },
                })
            }),
            (Press::Longer | Press::Shorter, _) => note.map_or(moved(self), |n| {
                edit(Edit::Stretch {
                    track: t,
                    step,
                    degree: n.degree,
                    len: if press == Press::Longer {
                        n.len + 1
                    } else {
                        n.len.saturating_sub(1).max(1)
                    },
                })
            }),
        }
    }
}
