//! Sharing the GPU with the window: the networks' work time-sliced.
//!
//! A network run as one submission keeps the GPU to itself until it is
//! done: a 6 s chunk of stems, a 30 s piece of speech, a tenth of a second
//! or more on a laptop's GPU, and every frame the window wants meanwhile
//! waits. So every run here goes in short submissions ([`dispatch`]), a
//! few milliseconds of GPU time apiece, and the window's frames go in
//! between. The next submission is made while the last one runs, so the
//! GPU does not wait for the processor between them. The recogniser's
//! decoder steps are never split: their submissions are whole steps, one
//! at least, so a step costs one round trip at most (the language model's
//! steps, longer, may be split). A model's weights go up the same way
//! ([`Uploading`]).
//!
//! Background work gives way to the window: the beat network, the speech
//! models, the story's language and picture models, and
//! [`crate::GpuSeparator::background`] (the analyses' stems, the lyrics'
//! voice). The window tells the pace of each of its ticks ([`tick`],
//! [`Tick`]): whether it missed a refresh (it came a whole frame or more
//! late: its frame, or getting it, waited for the GPU, as Metal's
//! `nextDrawable` does while the GPU is busy with other work), whether
//! something on it moves, and whether a dropped frame hurts there. It
//! gives way in three steps, the cheapest first:
//!
//! 1. **While something moves** background work keeps one piece's worth
//!    on the GPU at most: its submissions are half a piece each, the next
//!    made while the last runs (so the GPU does not wait for the processor
//!    between them, however busy the processor is), so a frame of the
//!    window never queues behind more than one piece. No rests.
//! 2. **While the window is starved** ([`STARVING`] missed refreshes
//!    within a second, each while a background submission was on the GPU
//!    or finished within that frame, but behind one far longer than its
//!    piece: one dispatch no pace splits) its pieces shrink, step by step from
//!    [`PIECE`] to [`SMALLEST`] of it (each submission's dispatches fill a
//!    smaller share of a piece: [`cost::Sizing`]).
//! 3. **Still starved with the smallest pieces**, it keeps to a share of
//!    the time ([`duty`]): one submission on the GPU at most, waited for
//!    before the next is made (that one recorded meanwhile), and a rest
//!    after each (before its next, its processor work done meanwhile) so
//!    the GPU is idle for the
//!    window's frames and the compositor's: never under [`FLOOR`], but
//!    where the window says a dropped frame hurts ([`Tick::strict`]: the
//!    transition while music plays), down to [`LEAST`].
//!
//! Each missed refresh past the [`STARVING`]th of a second takes the next
//! step down; once [`HOLD`] has gone by since the last, each second of
//! ticks on time gives one back (the share first, then the piece). The
//! stems of the track playing ([`crate::GpuSeparator::shared`]), which
//! have to keep up with it, never give way, and background work does not
//! run beside them: while they have work on the GPU, it waits (at most
//! [`LONGEST_WAIT`] at a time), so the GPU has one network on it at once,
//! as when they shared a separator.
//!
//! A background job can be stopped between two submissions ([`Cut`]): its
//! next submission is refused ([`INTERRUPTED`]) and every one after, so
//! the job ends at once, and whoever asked for it reads that it was
//! ([`Cut::refused`]). A model's weights going up are never refused: a
//! model is not left half loaded.
//!
//! [`background`] marks a thread whose work is background work, and
//! [`crate::GpuSeparator::for_this_thread`] picks the background separator
//! there. Each network keeps a [`Tally`] of what its GPU work cost so far:
//! its submissions, the times it waited for the GPU, and how long it gave
//! way. All of this is the process's one pace, which every network's work
//! keeps to ([`working`] tells the window whether background work runs).
//! The submissions themselves are made in [`submit`].

mod cost;
mod submit;

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

#[cfg(test)]
pub(crate) use cost::within_two_pieces;
pub(crate) use cost::{Cost, M4_MAX_BANDWIDTH, RTX_5080_BANDWIDTH};
pub(crate) use submit::{dispatch, dispatch_left, finish, Ran, Track, Uploading};

thread_local! {
    static BACKGROUND: Cell<bool> = const { Cell::new(false) };
    /// The cut of the job this thread works on ([`Cut::here`]).
    static CUT: RefCell<Option<Cut>> = const { RefCell::new(None) };
}

/// Marks the calling thread as one doing background work (see the
/// module's doc).
pub fn background() {
    BACKGROUND.with(|b| b.set(true));
}

/// Whether the calling thread's GPU work is background work.
pub fn is_background() -> bool {
    BACKGROUND.with(Cell::get)
}

/// The least share of the time background work keeps to where a dropped
/// frame hurts ([`Tick::strict`]).
pub const LEAST: f32 = 0.1;
/// And elsewhere.
pub const FLOOR: f32 = 0.5;
/// How long one submission should take on the GPU (and a picture model's
/// dispatch at most: `image::plan`).
pub(crate) const PIECE: Duration = Duration::from_millis(5);
/// The smallest share of a [`PIECE`] a starved window shrinks the pieces
/// to: about 1.5 ms.
pub const SMALLEST: f32 = 0.3;
/// Each step down: the piece, then the share, times this.
const STEP: f32 = 0.6;
/// Each step back: the share up by this, then the piece over [`STEP`].
const BACK: f32 = 0.1;
/// Background work keeps one submission on the GPU this long after the
/// window's last tick of something moving.
const MOVING: Duration = Duration::from_millis(500);
/// This many missed refreshes within a second, while background work was
/// on the GPU, mean the window is starved of it (it and each one past it
/// take a step down).
pub const STARVING: u64 = 2;
/// Nothing is given back until this long after the window was last
/// starved: long enough that it does not flap (given way, the ticks come
/// on time; given back at once, the next few miss again).
pub const HOLD: Duration = Duration::from_secs(5);
/// Background work counts as running this long after a submission of it
/// was made or found done: ticks on time then give some back.
const WORKING: Duration = Duration::from_millis(250);
/// And as working for the window ([`working`]) this long: a model loading
/// between its uploads, or its processor work between two runs, still
/// works.
const BUSY: Duration = Duration::from_secs(1);
/// The longest rest after one.
const LONGEST_REST: Duration = Duration::from_millis(60);
/// The longest background work waits for other work at a time.
pub const LONGEST_WAIT: Duration = Duration::from_secs(1);
/// Why a submission of a job that was cut was refused ([`Cut`]).
pub const INTERRUPTED: &str = "background GPU work interrupted";

/// What a network's GPU work cost so far, for traces: the difference of
/// two ([`Tally::since`]) is what was done between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Submissions made ([`dispatch`]).
    pub submissions: u64,
    /// Times it waited for the GPU to finish work: its round trips; and
    /// how long they took.
    pub waits: u64,
    pub waited: Duration,
    /// The processor's time recording the submissions and making them.
    pub recorded: Duration,
    /// Rests taken to give way to the window, and their total.
    pub rests: u64,
    pub rested: Duration,
    /// How long it waited for the work that does not rest.
    pub held: Duration,
}

impl Tally {
    /// What was added since `earlier` (an earlier tally of the same
    /// network).
    pub fn since(&self, earlier: &Tally) -> Tally {
        Tally {
            submissions: self.submissions.saturating_sub(earlier.submissions),
            waits: self.waits.saturating_sub(earlier.waits),
            waited: self.waited.saturating_sub(earlier.waited),
            recorded: self.recorded.saturating_sub(earlier.recorded),
            rests: self.rests.saturating_sub(earlier.rests),
            rested: self.rested.saturating_sub(earlier.rested),
            held: self.held.saturating_sub(earlier.held),
        }
    }

    /// This and `other` together (two runs, or two networks' work).
    pub fn and(&self, other: &Tally) -> Tally {
        Tally {
            submissions: self.submissions + other.submissions,
            waits: self.waits + other.waits,
            waited: self.waited + other.waited,
            recorded: self.recorded + other.recorded,
            rests: self.rests + other.rests,
            rested: self.rested + other.rested,
            held: self.held + other.held,
        }
    }
}

impl std::fmt::Display for Tally {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} submissions ({:.3} s recording them), {} waits for the GPU ({:.3} s), {} rests ({:.1} s), {:.1} s behind the track playing",
            self.submissions,
            self.recorded.as_secs_f64(),
            self.waits,
            self.waited.as_secs_f64(),
            self.rests,
            self.rested.as_secs_f64(),
            self.held.as_secs_f64()
        )
    }
}

/// A network's [`Tally`] as it grows: shared with whoever asks for it
/// ([`Counts::tally`] never waits for the network's work), its times in µs.
#[derive(Clone, Debug, Default)]
pub(crate) struct Counts(Arc<[AtomicU64; 7]>);

impl Counts {
    const SUBMISSIONS: usize = 0;
    const WAITS: usize = 1;
    const RESTS: usize = 2;
    const RESTED: usize = 3;
    const HELD: usize = 4;
    const WAITED: usize = 5;
    const RECORDED: usize = 6;

    fn add(&self, which: usize, n: u64) {
        self.0[which].fetch_add(n, Ordering::Relaxed);
    }

    fn add_time(&self, which: usize, d: Duration) {
        self.add(which, d.as_micros() as u64);
    }

    /// The tally so far.
    pub(crate) fn tally(&self) -> Tally {
        let n = |which: usize| self.0[which].load(Ordering::Relaxed);
        Tally {
            submissions: n(Counts::SUBMISSIONS),
            waits: n(Counts::WAITS),
            waited: Duration::from_micros(n(Counts::WAITED)),
            recorded: Duration::from_micros(n(Counts::RECORDED)),
            rests: n(Counts::RESTS),
            rested: Duration::from_micros(n(Counts::RESTED)),
            held: Duration::from_micros(n(Counts::HELD)),
        }
    }
}

/// A background job's way to be stopped between two of its submissions:
/// asked ([`Cut::ask`]), the next background submission of a thread
/// working on it ([`Cut::here`]) is refused with [`INTERRUPTED`], and
/// every one after; [`Cut::refused`] then says the job was stopped (not
/// failed). A job asked that makes no submission more ends as it would
/// have; one asked and then let off ([`Cut::withdraw`]) before its next
/// goes on. A refusal is final. A cut reaches a thread only by being handed
/// to it: the job's own thread works under it ([`Cut::here`]), and a
/// thread it starts takes [`Cut::current`] along.
#[derive(Clone, Debug, Default)]
pub struct Cut(Arc<AtomicU8>);

impl Cut {
    const ASKED: u8 = 1;
    const REFUSED: u8 = 2;

    /// Its job's next submission is refused.
    pub fn ask(&self) {
        let _ = self
            .0
            .compare_exchange(0, Cut::ASKED, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Asked and nothing refused yet: asked no more.
    pub fn withdraw(&self) {
        let _ = self
            .0
            .compare_exchange(Cut::ASKED, 0, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Whether a submission of its job was refused: the job was stopped.
    pub fn refused(&self) -> bool {
        self.0.load(Ordering::Acquire) == Cut::REFUSED
    }

    /// The calling thread works on its job until what this gives goes (a
    /// thread's cut before comes back then).
    pub fn here(&self) -> CutHere {
        CutHere(CUT.with(|c| c.replace(Some(self.clone()))))
    }

    /// The cut the calling thread works under, for a thread it starts for
    /// the same job.
    pub fn current() -> Option<Cut> {
        CUT.with(|c| c.borrow().clone())
    }

    /// Whether the calling thread's job had a submission refused: what it
    /// does next is for nothing (a fallback to the processor, a setup
    /// counted as failed).
    pub fn refused_here() -> bool {
        CUT.with(|c| c.borrow().as_ref().is_some_and(Cut::refused))
    }
}

/// A cut point of the calling thread's job ([`Cut`]): refused, as its next
/// background submission would be, where the job was asked to stop (the cut
/// marked so). The GPU's runs check it before each background submission,
/// a model before it is set up ([`crate::Kept`]); a job checks it itself
/// between pieces of its own work that would go on without the GPU.
pub fn checkpoint() -> Result<(), String> {
    CUT.with(|c| {
        let Some(cut) = c.borrow().clone() else {
            return Ok(());
        };
        match (cut.0).compare_exchange(
            Cut::ASKED,
            Cut::REFUSED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Err(0) => Ok(()),
            _ => Err(INTERRUPTED.to_owned()),
        }
    })
}

/// A thread working on a job until it goes ([`Cut::here`]).
pub struct CutHere(Option<Cut>);

impl Drop for CutHere {
    fn drop(&mut self) {
        let before = self.0.take();
        CUT.with(|c| *c.borrow_mut() = before);
    }
}

/// A tick of the window, as it tells the pace ([`tick`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tick {
    /// It missed a refresh: it came a whole frame or more after it was
    /// due (getting its frame waited for the GPU), or its last frame was
    /// not through the GPU by then.
    pub missed: bool,
    /// How long after the tick before it came: a background submission
    /// finished within that held it up.
    pub since: Duration,
    /// Something on it moves at a frame rate.
    pub moving: bool,
    /// A dropped frame hurts where it is (the transition while music
    /// plays): the share may go down to [`LEAST`].
    pub strict: bool,
}

/// A pace that work keeps to: the window's ticks and how background work
/// gives way to them, the runs of work that does not rest under way, and
/// what the trace is told. The process has one ([`Pace::global`]); a test
/// makes its own.
#[derive(Debug)]
pub(crate) struct Pace {
    epoch: Instant,
    /// The window's last tick of something moving, and of a place where a
    /// dropped frame hurts, in µs from `epoch`, plus one (0: none yet).
    moving_at: AtomicU64,
    strict_at: AtomicU64,
    /// The missed refreshes counted since the second they are counted in
    /// began (the same way), and when the window was last starved.
    lates: AtomicU64,
    lates_from: AtomicU64,
    starved_at: AtomicU64,
    /// When a background submission was last made or found done, the same
    /// way; how many are on the GPU now ([`OnGpu`]); and when the last one
    /// far longer than its piece was found done ([`Pace::overlong`]).
    worked_at: AtomicU64,
    on_gpu: AtomicU32,
    long_at: AtomicU64,
    /// When the last step was given back, the same way.
    climbed_at: AtomicU64,
    /// The share of the time background work keeps to (1: no rests), and
    /// its pieces' share of a [`PIECE`], as `f32` bits.
    share: AtomicU32,
    piece: AtomicU32,
    /// Runs of work that does not rest under way now.
    live: AtomicU32,
    /// For the trace: missed refreshes while background work was on the
    /// GPU, those that found the window starved (each a step down), rests
    /// taken and their total (µs), and the time background work waited
    /// for other work (µs).
    late: AtomicU64,
    starved: AtomicU64,
    rests: AtomicU64,
    rested: AtomicU64,
    waited: AtomicU64,
    /// And the misses behind a submission far longer than its piece, the
    /// submissions made, their GPU time (µs) and the longest (µs).
    overlong: AtomicU64,
    submissions: AtomicU64,
    busy: AtomicU64,
    longest: AtomicU64,
}

impl Pace {
    fn new() -> Pace {
        Pace {
            epoch: Instant::now(),
            moving_at: AtomicU64::new(0),
            strict_at: AtomicU64::new(0),
            lates: AtomicU64::new(0),
            lates_from: AtomicU64::new(0),
            starved_at: AtomicU64::new(0),
            worked_at: AtomicU64::new(0),
            on_gpu: AtomicU32::new(0),
            long_at: AtomicU64::new(0),
            climbed_at: AtomicU64::new(0),
            share: AtomicU32::new(1.0f32.to_bits()),
            piece: AtomicU32::new(1.0f32.to_bits()),
            live: AtomicU32::new(0),
            late: AtomicU64::new(0),
            starved: AtomicU64::new(0),
            rests: AtomicU64::new(0),
            rested: AtomicU64::new(0),
            waited: AtomicU64::new(0),
            overlong: AtomicU64::new(0),
            submissions: AtomicU64::new(0),
            busy: AtomicU64::new(0),
            longest: AtomicU64::new(0),
        }
    }

    /// The process's pace: the window's ticks say how it goes ([`tick`]),
    /// and every network's work keeps to it.
    fn global() -> &'static Pace {
        static PACE: OnceLock<Pace> = OnceLock::new();
        PACE.get_or_init(Pace::new)
    }

    fn now(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64 + 1
    }

    fn since(&self, at: &AtomicU64) -> Option<Duration> {
        match at.load(Ordering::Relaxed) {
            0 => None,
            t => Some(Duration::from_micros(self.now().saturating_sub(t))),
        }
    }

    /// Whether `at` is less than `long` ago.
    fn within(&self, at: &AtomicU64, long: Duration) -> bool {
        self.since(at).is_some_and(|d| d < long)
    }

    fn load(at: &AtomicU32) -> f32 {
        f32::from_bits(at.load(Ordering::Relaxed))
    }

    fn store(at: &AtomicU32, v: f32, least: f32) {
        at.store(v.clamp(least, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// Whether a dropped frame hurts where the window is now.
    fn strict(&self) -> bool {
        self.within(&self.strict_at, MOVING)
    }

    /// The least share there now.
    fn floor(&self) -> f32 {
        if self.strict() {
            LEAST
        } else {
            FLOOR
        }
    }

    /// See [`duty`].
    fn duty(&self) -> f32 {
        Pace::load(&self.share).max(self.floor())
    }

    /// The share of a [`PIECE`] a background submission fills now.
    fn piece(&self) -> f32 {
        Pace::load(&self.piece)
    }

    /// Whether background work gives way: while something moves, or while
    /// the window is starved (its pieces halved: [`Pieces::target`]).
    fn giving_way(&self) -> bool {
        self.within(&self.moving_at, MOVING) || self.duty() < 1.0 || self.piece() < 1.0
    }

    /// Whether a background submission is on the GPU now, or was made or
    /// found done within `long`.
    fn ran_within(&self, long: Duration) -> bool {
        let on = self.on_gpu.load(Ordering::Acquire) > 0;
        on || self
            .since(&self.worked_at)
            .is_some_and(|d| d <= long.max(Duration::from_millis(1)))
    }

    /// Whether a background submission that took more than twice its piece
    /// on the GPU (one dispatch longer than any piece) was found done within
    /// `long`: the frame a miss is told of. Not only the last found done:
    /// beside a long one in flight, shorter ones come and go.
    fn overlong(&self, long: Duration) -> bool {
        (self.since(&self.long_at)).is_some_and(|d| d <= long.max(Duration::from_millis(1)))
    }

    /// Whether a submission that took `took` on the GPU is far longer than
    /// its piece ([`Pace::overlong`]).
    fn is_long(&self, took: Duration) -> bool {
        took > PIECE.mul_f32(2.0 * self.piece())
    }

    /// One step down: the pieces shrink, and once they are the smallest,
    /// the share.
    fn step_down(&self) {
        let piece = self.piece();
        if piece > SMALLEST {
            Pace::store(&self.piece, piece * STEP, SMALLEST);
        } else {
            Pace::store(&self.share, self.duty() * STEP, LEAST);
        }
    }

    /// One step back: the share, and once it is whole, the pieces.
    fn step_back(&self) {
        let duty = self.duty();
        if duty < 1.0 {
            Pace::store(&self.share, duty + BACK, LEAST);
        } else {
            Pace::store(&self.piece, self.piece() / STEP, SMALLEST);
        }
    }

    /// See [`tick`].
    fn tick(&self, t: Tick) {
        let now = self.now();
        if t.moving {
            self.moving_at.store(now, Ordering::Relaxed);
        }
        if t.strict {
            self.strict_at.store(now, Ordering::Relaxed);
        }
        if !t.missed {
            let back = self.within(&self.worked_at, WORKING)
                && !self.within(&self.starved_at, HOLD)
                && !self.within(&self.climbed_at, Duration::from_secs(1));
            if back {
                self.step_back();
                self.climbed_at.store(now, Ordering::Relaxed);
            }
            return;
        }
        // Missed while no background work was on the GPU (the window's own
        // work, a file being read): not what giving way would help.
        if !self.ran_within(t.since) {
            return;
        }
        self.late.fetch_add(1, Ordering::Relaxed);
        // Behind a submission far longer than its piece (a dispatch no pace
        // splits, a first use far over its estimate): smaller pieces would
        // not shorten it, nor would rests; it is cut where it is planned.
        if self.overlong(t.since) {
            self.overlong.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if !self.within(&self.lates_from, Duration::from_secs(1)) {
            self.lates_from.store(now, Ordering::Relaxed);
            self.lates.store(0, Ordering::Relaxed);
        }
        if self.lates.fetch_add(1, Ordering::Relaxed) + 1 < STARVING {
            return;
        }
        self.starved.fetch_add(1, Ordering::Relaxed);
        self.starved_at.store(now, Ordering::Relaxed);
        self.step_down();
    }

    /// See [`report`].
    fn report(&self) -> Report {
        let us = |at: &AtomicU64| Duration::from_micros(at.swap(0, Ordering::Relaxed));
        Report {
            late: self.late.swap(0, Ordering::Relaxed),
            starved: self.starved.swap(0, Ordering::Relaxed),
            rests: self.rests.swap(0, Ordering::Relaxed),
            rested: us(&self.rested),
            waited: us(&self.waited),
            duty: self.duty(),
            piece: PIECE.mul_f32(self.piece()),
            overlong: self.overlong.swap(0, Ordering::Relaxed),
            submissions: self.submissions.swap(0, Ordering::Relaxed),
            busy: us(&self.busy),
            longest: us(&self.longest),
        }
    }

    /// A background submission made now: on the GPU until what this gives
    /// is found done or dropped.
    fn made(&'static self) -> OnGpu {
        self.worked_at.store(self.now(), Ordering::Relaxed);
        self.on_gpu.fetch_add(1, Ordering::AcqRel);
        self.submissions.fetch_add(1, Ordering::Relaxed);
        OnGpu(self)
    }

    /// See [`working`].
    fn working(&self) -> bool {
        self.on_gpu.load(Ordering::Acquire) > 0 || self.within(&self.worked_at, BUSY)
    }
}

/// A background submission on the GPU, counted while it lives: found done
/// ([`OnGpu::done`]) or dropped (its run ended on an error, or refused
/// before it was waited for), it is counted no more.
pub(crate) struct OnGpu(&'static Pace);

impl OnGpu {
    /// Found done, having taken `took` on the GPU where that is known.
    fn done(self, took: Option<Duration>) {
        let p = self.0;
        p.worked_at.store(p.now(), Ordering::Relaxed);
        if let Some(took) = took {
            let us = took.as_micros() as u64;
            if p.is_long(took) {
                p.long_at.store(p.now(), Ordering::Relaxed);
            }
            p.busy.fetch_add(us, Ordering::Relaxed);
            p.longest.fetch_max(us, Ordering::Relaxed);
        }
    }
}

impl Drop for OnGpu {
    fn drop(&mut self) {
        self.0.on_gpu.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Counts a run of work that does not rest while it lives.
struct Live(&'static Pace);

impl Live {
    fn start(pace: &'static Pace) -> Live {
        pace.live.fetch_add(1, Ordering::AcqRel);
        Live(pace)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.live.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Background work, before a submission: the rest it owes for the one
/// before (while it keeps to a share), then waits while other work is on
/// the GPU (at most [`LONGEST_WAIT`]); both counted.
fn give_way(pieces: &mut Pieces) {
    let p = pieces.pace;
    let owed = std::mem::take(&mut pieces.owed);
    if !owed.is_zero() && p.duty() < 1.0 {
        p.rests.fetch_add(1, Ordering::Relaxed);
        p.rested
            .fetch_add(owed.as_micros() as u64, Ordering::Relaxed);
        pieces.counts.add(Counts::RESTS, 1);
        pieces.counts.add_time(Counts::RESTED, owed);
        std::thread::sleep(owed);
    }
    let started = Instant::now();
    while p.live.load(Ordering::Acquire) > 0 && started.elapsed() < LONGEST_WAIT {
        std::thread::sleep(Duration::from_millis(1));
    }
    let waited = started.elapsed();
    if waited > Duration::from_micros(500) {
        p.waited
            .fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        pieces.counts.add_time(Counts::HELD, waited);
    }
}

/// A tick of the window (see the module's doc and [`Tick`]): while it
/// moves, background work keeps one submission on the GPU at most; while
/// it misses refreshes ([`STARVING`] within a second while background work
/// was on the GPU) the pieces shrink, then the share; [`HOLD`] after the
/// last, each second of ticks on time while background work runs gives a
/// step back.
pub fn tick(t: Tick) {
    Pace::global().tick(t);
}

/// The share of the time background work keeps to now: 1 (no rests) but
/// while the window is starved with the smallest pieces, down to
/// [`FLOOR`], or [`LEAST`] where a dropped frame hurts ([`tick`]).
pub fn duty() -> f32 {
    Pace::global().duty()
}

/// Whether background work gives way now: one piece's worth on the GPU at
/// most (something on the window moves, or it is starved).
pub fn giving_way() -> bool {
    Pace::global().giving_way()
}

/// Whether background work runs on the GPU: a submission of it made or
/// found done within the last second (a model loading, its processor's
/// work between two runs, included). The window caps its frames then.
pub fn working() -> bool {
    Pace::global().working()
}

/// How background work has given way since the last call, for a trace.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    /// The window's missed refreshes while it was on the GPU, and those
    /// that found the window starved (each a step down).
    pub late: u64,
    pub starved: u64,
    /// Rests it took, and their total.
    pub rests: u64,
    pub rested: Duration,
    /// How long it waited for the work that does not rest.
    pub waited: Duration,
    /// Its share of the time now, and the GPU time its submissions fill.
    pub duty: f32,
    pub piece: Duration,
    /// The window's missed refreshes behind a submission far longer than
    /// its piece (told, not counted: [`STARVING`]).
    pub overlong: u64,
    /// Its submissions made, the GPU time of those found done (from when
    /// the GPU could start each to when it was found done), and the
    /// longest of them.
    pub submissions: u64,
    pub busy: Duration,
    pub longest: Duration,
}

/// [`Report`] since the last call.
pub fn report() -> Report {
    Pace::global().report()
}

/// After a submission of background work that took `took`: the rest that
/// keeps the work to its share `duty`, owed until its next submission
/// ([`give_way`]).
fn owe(pieces: &mut Pieces, took: Duration, duty: f32) {
    if duty >= 1.0 {
        return;
    }
    let rest = took.mul_f32((1.0 - duty) / duty).min(LONGEST_REST);
    if rest > Duration::from_micros(200) {
        pieces.owed = rest;
    }
}

/// How large a submission is, learned per run: about [`PIECE`] of GPU
/// time (a share of it while the window is starved), reckoned in its
/// dispatches' estimated costs ([`Cost`]: a norm some microseconds, a
/// multiply's slice a piece), each kind corrected by the submissions'
/// times ([`cost::Sizing`]); whether the work is background work, which
/// gives way, and the rest it owes; what its runs cost so far; and the
/// pace it keeps to (the process's).
#[derive(Clone, Debug)]
pub(crate) struct Pieces {
    sizing: cost::Sizing,
    rests: bool,
    owed: Duration,
    counts: Counts,
    pace: &'static Pace,
}

impl Pieces {
    /// For work that does not rest (the stems of the track playing).
    pub(crate) fn foreground() -> Pieces {
        Pieces {
            sizing: cost::Sizing::default(),
            rests: false,
            owed: Duration::ZERO,
            counts: Counts::default(),
            pace: Pace::global(),
        }
    }

    /// For background work.
    pub(crate) fn resting() -> Pieces {
        Pieces {
            rests: true,
            ..Pieces::foreground()
        }
    }

    /// For the calling thread's work ([`is_background`]).
    pub(crate) fn for_this_thread() -> Pieces {
        if is_background() {
            Pieces::resting()
        } else {
            Pieces::foreground()
        }
    }

    /// What its runs cost, as it grows.
    pub(crate) fn counts(&self) -> Counts {
        self.counts.clone()
    }

    /// What its runs cost so far.
    pub(crate) fn tally(&self) -> Tally {
        self.counts.tally()
    }

    /// Before a run's submission: background work refused where its job
    /// was cut ([`Cut`]), then it gives way ([`give_way`]).
    fn admit(&mut self) -> Result<(), String> {
        if self.rests {
            checkpoint()?;
        }
        self.before();
        Ok(())
    }

    /// Before a submission: background work gives way ([`give_way`]).
    fn before(&mut self) {
        if self.rests {
            give_way(self);
        }
    }

    /// A submission made: background work's, counted on the GPU while what
    /// this gives lives ([`OnGpu`]); none for other work.
    fn made(&self) -> Option<OnGpu> {
        self.rests.then(|| self.pace.made())
    }

    /// After one that took `took`: background work owes the rest that
    /// keeps it to its share now ([`owe`]).
    fn after(&mut self, took: Duration) {
        if self.rests {
            let duty = self.pace.duty();
            owe(self, took, duty);
        }
    }

    /// Whether it keeps one submission on the GPU at most now, each waited
    /// for before the next is made: background work while it rests (its
    /// share under 1); never other work.
    fn single(&self) -> bool {
        self.rests && self.pace.duty() < 1.0
    }

    /// The share of a [`PIECE`] its submissions fill now: background
    /// work's ([`Pace::piece`]), halved while it gives way (two in flight
    /// are a piece's worth); the whole of it for other work.
    fn target(&self) -> f32 {
        match (self.rests, self.pace.giving_way()) {
            (true, true) => self.pace.piece() / 2.0,
            (true, false) => self.pace.piece(),
            (false, _) => 1.0,
        }
    }
}

/// What a run of a decoding model is, each kind paced on its own (the
/// sizes are learned for each: a prompt's multiplies and a step's one-row
/// ones are estimated unlike ways).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// The prompt (the recogniser's encoder with it).
    Prompt,
    /// A batch of steps.
    Steps,
}

/// The pacing of each [`Phase`] of a decoding model's runs (the
/// recogniser's, the language model's), both background work.
pub(crate) struct Paces {
    pub(crate) prompt: Pieces,
    pub(crate) steps: Pieces,
}

impl Paces {
    /// Both resting.
    pub(crate) fn resting() -> Paces {
        Paces {
            prompt: Pieces::resting(),
            steps: Pieces::resting(),
        }
    }

    /// The pacing of `phase`'s runs.
    pub(crate) fn of(&mut self, phase: Phase) -> &mut Pieces {
        match phase {
            Phase::Prompt => &mut self.prompt,
            Phase::Steps => &mut self.steps,
        }
    }
}

#[cfg(test)]
mod tests;
