//! Scrubbing, as a DJ spins a record: the track read at a speed that eases
//! from what it is to what is asked (through zero, backwards too) and back,
//! as hands grab a record and let it go.
//!
//! - [`Speed`]: where the speed is and where it goes, eased over
//!   [`SCRUB_RAMP`] (an ease in and out), from whatever it is now (one change
//!   asked during another starts from where that one got to).
//! - [`level`]: how loud the record sounds at a speed: silent at a stand,
//!   full from [`QUIET`] on, a smooth curve between (so a stop, a start and a
//!   turn through zero never click).
//! - [`tape::Tape`]: the track's stems held around where it is read, at the
//!   separator's rate; [`tape::Tape::read`] reads it at any position, through
//!   a windowed sinc whose cutoff follows the speed (plain varispeed: read
//!   twice as fast the pitch is an octave up, backwards the sound reversed).
//! - [`feed::Feed`]: fills the tape ahead of the reading, either way, from
//!   the stems kept: one stem run read on ahead, a stretch at a time read
//!   back.
//! - [`Scrubber`]: the reading itself: a frame of the stems at each output
//!   frame, the position moved on by the speed after it, so the position is
//!   continuous whatever the speed does.

pub(crate) mod feed;
pub mod tape;

use std::time::Duration;

use tape::Tape;

/// How fast a scrub plays the track when its key is held: twice the speed,
/// forward or back.
pub const SCRUB_SPEED: f64 = 2.0;

/// The fastest a scrub reads, either way.
pub const SCRUB_MOST: f64 = 4.0;

/// How long the speed takes to get where it is asked to go: a hand grabbing
/// the record, or letting it go.
pub const SCRUB_RAMP: Duration = Duration::from_millis(300);

/// The speed (either way) from which the record sounds at its full level;
/// slower, it fades to silence at a stand.
pub const QUIET: f64 = 0.2;

/// The ease in and out over `x` from 0 to 1 (a smoothstep): its slope zero
/// at both ends.
pub fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How loud the record sounds at `speed`: 0 at a stand, 1 from [`QUIET`] on.
pub fn level(speed: f64) -> f64 {
    ease(speed.abs() / QUIET)
}

/// The speed and where it is going: from `from` to `to` over `len` output
/// frames, eased ([`ease`]), `at` frames in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speed {
    from: f64,
    to: f64,
    at: u64,
    len: u64,
}

impl Speed {
    /// A speed standing at `v`.
    pub fn at(v: f64) -> Speed {
        Speed {
            from: v,
            to: v,
            at: 0,
            len: 0,
        }
    }

    /// The speed now.
    pub fn now(&self) -> f64 {
        if self.at >= self.len {
            return self.to;
        }
        let x = self.at as f64 / self.len as f64;
        self.from + (self.to - self.from) * ease(x)
    }

    /// Where it is going.
    pub fn target(&self) -> f64 {
        self.to
    }

    /// Whether it got there.
    pub fn settled(&self) -> bool {
        self.at >= self.len
    }

    /// It goes to `to` from where it is now, over `len` frames.
    pub fn go(&mut self, to: f64, len: u64) {
        let now = self.now();
        *self = Speed {
            from: now,
            to,
            at: 0,
            len: if now == to { 0 } else { len },
        };
    }

    /// One frame on.
    pub fn step(&mut self) {
        self.at = (self.at + 1).min(self.len);
    }
}

/// A track read at a speed eased where it is asked to go: the frames of a
/// [`Tape`] (its stems) at the output's rate, each at its level for its speed
/// ([`level`]), from a position in tape frames that moves on by the speed
/// after each frame.
///
/// It never stops making frames. Where the tape runs short of room to ease
/// to a stand the way it reads (its feed fell behind), the speed eases to a
/// stand there ([`Scrubber::starved`]) and goes back to the one asked for
/// once the tape has room again; should the tape not hold even the frame
/// read, it stands there at once, silent, so the output flows on and the
/// position is always where it is.
pub struct Scrubber {
    /// Where it reads, in tape frames.
    pos: f64,
    /// Tape frames an output frame at speed 1.
    step: f64,
    speed: Speed,
    /// The speed asked for.
    want: f64,
    /// It stands, or eases to a stand, for the tape.
    starved: bool,
    /// Output frames a change of speed takes ([`SCRUB_RAMP`]).
    ramp: u64,
    /// The track's end, in tape frames, once known: it reads no further.
    end: Option<f64>,
    frame: Vec<f64>,
}

impl Scrubber {
    /// Reading from tape frame `pos` at `speed`, the tape at `tape_rate`,
    /// the output at `out_rate`.
    pub fn new(pos: f64, speed: f64, tape_rate: u32, out_rate: u32) -> Scrubber {
        let out = f64::from(out_rate.max(1));
        Scrubber {
            pos: pos.max(0.0),
            step: f64::from(tape_rate) / out,
            speed: Speed::at(speed),
            want: speed,
            starved: false,
            ramp: (SCRUB_RAMP.as_secs_f64() * out).round() as u64,
            end: None,
            frame: Vec::new(),
        }
    }

    /// The track ends at tape frame `end`: the reading stops there.
    pub fn set_end(&mut self, end: f64) {
        self.end = Some(end);
        self.pos = self.pos.min(end);
    }

    /// The speed goes to `to` (clamped to [`SCRUB_MOST`] either way), eased
    /// from where it is (once the tape has room, when it is starved).
    pub fn go(&mut self, to: f64) {
        let to = if to.is_finite() { to } else { 0.0 };
        self.want = to.clamp(-SCRUB_MOST, SCRUB_MOST);
        if !self.starved {
            self.speed.go(self.want, self.ramp);
        }
    }

    /// The speed now.
    pub fn speed(&self) -> f64 {
        self.speed.now()
    }

    /// Where the speed is asked to go.
    pub fn target(&self) -> f64 {
        self.want
    }

    /// Whether the speed got where it was asked to go.
    pub fn settled(&self) -> bool {
        !self.starved && self.speed.settled() && self.speed.target() == self.want
    }

    /// Whether it stands (or eases to a stand) for the tape.
    pub fn starved(&self) -> bool {
        self.starved
    }

    /// Where it reads next, in tape frames.
    pub fn position(&self) -> f64 {
        self.pos
    }

    /// Tape frames an output frame at speed 1.
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Whether `tape` has room, from where it reads, to ease from `speed`
    /// to a stand the way it goes, and the kernel's reach besides.
    fn room(&self, tape: &Tape, speed: f64) -> bool {
        let p = self.pos.floor() as i64;
        let ease = (speed.abs() * self.step * self.ramp as f64 / 2.0).ceil() as i64;
        let room = ease + Tape::reach(speed.abs() * self.step) + 1;
        if speed > 0.0 {
            tape.covers(p, p + room)
        } else if speed < 0.0 {
            tape.covers(p - room, p + 1)
        } else {
            true
        }
    }

    /// `frames` frames read from `tape` and appended to `out`
    /// ([`Tape::width`] samples a frame, each at its speed's level).
    pub fn render(&mut self, tape: &Tape, frames: usize, out: &mut Vec<f64>) {
        let width = tape.width();
        self.frame.resize(width, 0.0);
        for _ in 0..frames {
            // Short of room the way it goes: to a stand; room again (twice
            // what the speed asked for needs): on.
            if !self.starved && !self.room(tape, self.speed.now()) {
                self.starved = true;
                self.speed.go(0.0, self.ramp);
            } else if self.starved && self.room(tape, 2.0 * self.want) {
                self.starved = false;
                self.speed.go(self.want, self.ramp);
            }
            let v = self.speed.now();
            if !tape.read(self.pos, v * self.step, &mut self.frame) {
                // Not even this frame: a stand, at once (silent there).
                self.starved = true;
                self.speed = Speed::at(0.0);
                out.extend(std::iter::repeat_n(0.0, width));
                continue;
            }
            // Held at the track's start or end it stands: silent (a track
            // is silent there anyway, nearly always).
            let stuck = (v < 0.0 && self.pos <= 0.0) || (v > 0.0 && self.end == Some(self.pos));
            let gain = if stuck { 0.0 } else { level(v) };
            out.extend(self.frame.iter().map(|&x| x * gain));
            self.pos = (self.pos + v * self.step).max(0.0);
            if let Some(end) = self.end {
                self.pos = self.pos.min(end);
            }
            self.speed.step();
        }
    }
}
#[cfg(test)]
mod tests;
