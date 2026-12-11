//! What fills a scrub's tape ([`Feed`]): the track's stems where they are
//! kept, on stem runs' threads ([`StemRun`]). One run reads on after what
//! is held, kept open as long as it follows it; what comes before is read a
//! stretch at a time ([`STRETCH`]), each by a run of its own (a run reads
//! forward), put on once whole. The tape keeps a few seconds either side of
//! the reading ([`KEEP`]), so holding a scrub for minutes holds no more.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::resample::{gcd, output_frames};
use crate::stem_file::StemStore;
use crate::stems::{Pull, StemRun, Unkept, RATE, STEMS};

use super::tape::Tape;

/// Samples a frame of the tape: each stem's left and right.
pub const WIDTH: usize = 2 * STEMS;

/// Seconds of the track a stretch read before what is held is long.
const STRETCH: f64 = 1.5;

/// Seconds held ahead of the reading (either way) before more is read.
const LOOK: f64 = 2.0;

/// Seconds held either side of the reading at most.
const KEEP: f64 = 6.0;

/// Seconds read before a stretch's first frame and dropped (a run starts
/// where a track frame falls on a tape frame).
const RUN_UP: f64 = 0.05;

/// Frames taken from a run at a time.
const PIECE: usize = 4096;

/// A run of the stems and where its frames go on the tape: its next frame
/// taken is tape frame `next`, its first ones before `from` dropped.
struct Run {
    run: StemRun,
    next: i64,
    from: i64,
}

/// A stretch before what is held, being read: what it got from its first
/// frame (`first`) on, up to `to`.
struct Before {
    read: Run,
    first: i64,
    to: i64,
    got: Vec<f32>,
}

/// What fills a scrub's tape: the kept stems of the file at `path` (its
/// frames at `rate`).
pub struct Feed {
    path: PathBuf,
    rate: u32,
    store: Arc<dyn StemStore>,
    /// The run reading on after what is held.
    after: Option<Run>,
    /// A stretch before what is held, being read.
    before: Option<Before>,
    taken: Vec<f64>,
    /// The stems could not be read.
    failed: Option<String>,
}

/// What a take from a run came to.
enum Took {
    /// Frames, put where they go (`got`), or none yet.
    Some,
    /// The track's stems end at this tape frame.
    End(i64),
    Failed(String),
}

impl Feed {
    /// A feed for the file at `path` (`rate` its rate, `frames` its length
    /// when known), its stems kept in `store`; and its empty tape.
    pub fn new(
        path: PathBuf,
        rate: u32,
        frames: Option<u64>,
        store: Arc<dyn StemStore>,
    ) -> (Feed, Tape) {
        let mut tape = Tape::new(WIDTH);
        if let Some(frames) = frames {
            tape.set_track_end(output_frames(rate.max(1), RATE, frames) as i64);
        }
        let feed = Feed {
            path,
            rate: rate.max(1),
            store,
            after: None,
            before: None,
            taken: Vec::new(),
            failed: None,
        };
        (feed, tape)
    }

    /// Why the stems could not be read, if they could not.
    pub fn failed(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    /// Tape frames of `seconds`.
    fn frames(seconds: f64) -> i64 {
        (seconds * f64::from(RATE)).round() as i64
    }

    /// The tape filled around tape frame `pos`: what is far from it let go
    /// of, what the runs have read put on, a run started where the tape
    /// runs short of [`LOOK`] either way. Nothing here waits.
    pub fn fill(&mut self, tape: &mut Tape, pos: f64) {
        let pos = pos.floor() as i64;
        let keep = Feed::frames(KEEP);
        tape.keep(pos - keep, pos + keep);
        self.take_after(tape, pos + keep);
        self.take_before(tape);
        if self.failed.is_some() {
            return;
        }
        let look = Feed::frames(LOOK);
        let more_after = tape.end() < pos + look && tape.track_end().is_none_or(|e| tape.end() < e);
        if (tape.is_empty() || more_after) && self.after.is_none() {
            let from = if tape.is_empty() {
                (pos - look / 2).max(0)
            } else {
                tape.end()
            };
            self.after = Some(self.run_from(from));
        }
        let more_before = !tape.is_empty() && tape.start() > (pos - look).max(0);
        if more_before && self.before.is_none() {
            let to = tape.start();
            let from = (to - Feed::frames(STRETCH)).max(0);
            self.before = Some(Before {
                read: self.run_from(from),
                first: from,
                to,
                got: Vec::new(),
            });
        }
    }

    /// A run for the tape from frame `from` on, from a little before (a run
    /// starts where a track frame falls on a tape frame).
    fn run_from(&self, from: i64) -> Run {
        let rate = i64::from(self.rate);
        let tape_rate = i64::from(RATE);
        // Track frames a whole number of tape frames apart.
        let step = rate / gcd(u64::from(self.rate), u64::from(RATE)) as i64;
        let want = (from - Feed::frames(RUN_UP)).max(0) * rate / tape_rate;
        let first = want / step * step;
        let run = StemRun::start(
            self.path.clone(),
            first as u64,
            Unkept::Missing,
            Some(Arc::clone(&self.store)),
        );
        Run {
            run,
            next: first * tape_rate / rate,
            from,
        }
    }

    /// Takes what `read` has (none waited for) up to tape frame `to`, its
    /// frames from its `from` on appended to `got`.
    fn take(taken: &mut Vec<f64>, read: &mut Run, to: i64, got: &mut Vec<f32>) -> Took {
        while read.next < to {
            taken.clear();
            let want = (to - read.next).min(PIECE as i64) as usize;
            match read.run.take(want, taken, Duration::ZERO) {
                Pull::Frames => {}
                Pull::Waiting => return Took::Some,
                Pull::End => return Took::End(read.next),
                Pull::Failed(why) => return Took::Failed(why),
                Pull::Missing => return Took::Failed("the track's stems are not kept".into()),
            }
            let n = (taken.len() / WIDTH) as i64;
            let skip = (read.from - read.next).clamp(0, n) as usize;
            got.extend(taken[skip * WIDTH..].iter().map(|&x| x as f32));
            read.next += n;
            read.from = read.from.max(read.next);
        }
        Took::Some
    }

    /// The run after what is held: what it read put on, up to tape frame
    /// `to`; gone once it no longer follows what is held (let go of there).
    fn take_after(&mut self, tape: &mut Tape, to: i64) {
        let Some(read) = self.after.as_mut() else {
            return;
        };
        if read.from != tape.end() && !tape.is_empty() {
            self.after = None;
            return;
        }
        let mut got = Vec::new();
        let at = read.from;
        let took = Feed::take(&mut self.taken, read, to, &mut got);
        tape.put(at, &got);
        self.ended(tape, took, true);
    }

    /// The stretch before what is held: put on once whole (and the run
    /// gone), or gone should it no longer come just before what is held.
    fn take_before(&mut self, tape: &mut Tape) {
        let Some(b) = self.before.as_mut() else {
            return;
        };
        let took = Feed::take(&mut self.taken, &mut b.read, b.to, &mut b.got);
        if matches!(took, Took::Some) && b.read.next < b.to {
            return;
        }
        let (got, start) = (std::mem::take(&mut b.got), b.first);
        self.before = None;
        let n = (got.len() / WIDTH) as i64;
        if start + n == tape.start() {
            tape.put(start, &got);
        }
        self.ended(tape, took, false);
    }

    /// What a take came to, for the run `after` what is held or one before
    /// it: the track's end where its stems end, a failure kept.
    fn ended(&mut self, tape: &mut Tape, took: Took, after: bool) {
        match took {
            Took::Some => {}
            Took::End(end) => {
                if tape.track_end().is_none_or(|e| e > end) {
                    tape.set_track_end(end);
                }
                if after {
                    self.after = None;
                }
            }
            Took::Failed(why) => {
                self.failed = Some(why);
                self.after = None;
                self.before = None;
            }
        }
    }
}
