//! The stems held around where a scrub reads ([`Tape`]), and their reading
//! at any position and speed ([`Tape::read`]) through the interpolation
//! kernel time-warped readings share ([`crate::warp::Kernel`]): its cutoff
//! lowered as the reading speeds up, so what is read faster than the tape's
//! rate is not folded back down.

use std::collections::VecDeque;

use crate::warp::Kernel;

/// A stretch of the track's stems, `width` samples a frame (in 24-bit
/// units), from tape frame `start`: held in order, nothing missing between.
/// Before the track's first frame and from its end on it is silent.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    start: i64,
    width: usize,
    data: VecDeque<f32>,
    /// The track's end, in tape frames, once known.
    end: Option<i64>,
}

impl Tape {
    /// An empty tape of `width` samples a frame.
    pub fn new(width: usize) -> Tape {
        Tape {
            width: width.max(1),
            ..Tape::default()
        }
    }

    /// Samples a frame.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The first frame held.
    pub fn start(&self) -> i64 {
        self.start
    }

    /// The frame after the last held.
    pub fn end(&self) -> i64 {
        self.start + self.frames() as i64
    }

    /// Frames held.
    pub fn frames(&self) -> usize {
        self.data.len() / self.width
    }

    /// Whether it holds nothing.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The track's end, in tape frames, once known.
    pub fn track_end(&self) -> Option<i64> {
        self.end
    }

    /// The track ends at tape frame `end`.
    pub fn set_track_end(&mut self, end: i64) {
        self.end = Some(end);
    }

    /// Whether frame `k` is in the track (outside it, silence).
    fn inside(&self, k: i64) -> bool {
        k >= 0 && self.end.is_none_or(|end| k < end)
    }

    /// Whether every frame from `from` to `to` (not included) can be read:
    /// held, or outside the track.
    pub fn covers(&self, from: i64, to: i64) -> bool {
        // The part of it in the track.
        let (a, b) = (from.max(0), self.end.map_or(to, |end| to.min(end)));
        a >= b || (a >= self.start && b <= self.end())
    }

    /// Frames from `at` on (whole frames): put where they follow what is
    /// held (or start it, held nothing), or just before it. False (nothing
    /// put) where they would leave a gap or overlap.
    pub fn put(&mut self, at: i64, frames: &[f32]) -> bool {
        let n = (frames.len() / self.width) as i64;
        if n == 0 {
            return true;
        }
        if self.data.is_empty() {
            self.start = at;
            self.data.extend(frames);
        } else if at == self.end() {
            self.data.extend(frames);
        } else if at + n == self.start {
            for &x in frames.iter().rev() {
                self.data.push_front(x);
            }
            self.start = at;
        } else {
            return false;
        }
        true
    }

    /// Lets go of what is held before frame `from` and from frame `to` on.
    pub fn keep(&mut self, from: i64, to: i64) {
        let w = self.width;
        if to < self.end() {
            let keep = (to - self.start).max(0) as usize;
            self.data.truncate(keep * w);
        }
        if from > self.start {
            let drop = ((from - self.start) as usize).min(self.frames());
            self.data.drain(..drop * w);
            self.start += drop as i64;
        }
        if self.data.is_empty() {
            self.start = from.max(0);
        }
    }

    /// The frames a reading moving `speed` tape frames an output frame
    /// reaches on each side of its position.
    pub fn reach(speed: f64) -> i64 {
        Kernel::reach(Kernel::cutoff(speed)).ceil() as i64 + 1
    }

    /// The tape read at position `pos` (in frames) by a reading moving
    /// `speed` tape frames an output frame, into `out` (a frame). False
    /// (nothing read) where the tape does not hold what it reaches.
    pub fn read(&self, pos: f64, speed: f64, out: &mut [f64]) -> bool {
        let cutoff = Kernel::cutoff(speed);
        let reach = Kernel::reach(cutoff);
        let (first, last) = ((pos - reach).ceil() as i64, (pos + reach).floor() as i64);
        if !self.covers(first, last + 1) {
            return false;
        }
        let kernel = Kernel::shared();
        out.fill(0.0);
        for k in first..=last {
            if !self.inside(k) {
                continue;
            }
            let w = kernel.weight(pos - k as f64, cutoff);
            if w == 0.0 {
                continue;
            }
            let at = (k - self.start) as usize * self.width;
            for (o, &s) in out.iter_mut().zip(self.data.range(at..at + self.width)) {
                *o += w * f64::from(s);
            }
        }
        true
    }
}
