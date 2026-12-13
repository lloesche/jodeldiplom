//! Edit Mode's one time map ([`Axis`]): where each moment of the song lies
//! across the window while Edit Mode is on. The stage lays its pill lane
//! by it ([`super::Stage::song_lane`]: the song's [`super::Song::edit_map`]),
//! and the window lays the waveform, Inspect's rows and its label lane by
//! it and takes their presses through it, so a word's pill, its marks in
//! the rows, the spectrogram and the waveform are where one another are.

use crate::core::karaoke::edit::inspect::Inspector;

/// A time map at one speed: the time held at the usual playhead, where
/// that is across, and the seconds a unit across (a point in the window's
/// widgets, a pixel on the stage: [`Axis::scaled`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    /// The time at the usual head.
    focus: f64,
    /// The usual head, across.
    head: f32,
    /// Seconds a unit across.
    seconds: f64,
}

impl Axis {
    /// The map of Inspect's view `i` in a window of `size` points, `heard`
    /// seconds into the song: the game's lane's usual speed times its zoom,
    /// its time held (or the one heard) at the game's playhead.
    pub(crate) fn new(i: &Inspector, size: iced::Size, heard: f64) -> Axis {
        let lane = super::Lane::new((0., 0., size.width.max(1.), size.height), heard);
        Axis {
            focus: i.focus(heard),
            head: lane.head,
            seconds: 1. / (f64::from(lane.map.base()) * i.magnification()),
        }
    }

    /// The same map in units `scale` times as small (the stage's pixels of
    /// the window's points).
    pub fn scaled(self, scale: f32) -> Axis {
        Axis {
            focus: self.focus,
            head: self.head * scale,
            seconds: self.seconds / f64::from(scale),
        }
    }

    /// The time at `x` across.
    pub fn time(self, x: f32) -> f64 {
        self.focus + f64::from(x - self.head) * self.seconds
    }

    /// Where `time` is across.
    pub fn x(self, time: f64) -> f32 {
        self.head + ((time - self.focus) / self.seconds) as f32
    }

    /// The time held at the usual head.
    pub fn focus(self) -> f64 {
        self.focus
    }

    /// Seconds a unit across.
    pub fn seconds(self) -> f64 {
        self.seconds
    }

    /// Units across a second: the lane's speed.
    pub fn speed(self) -> f32 {
        (1. / self.seconds) as f32
    }
}
