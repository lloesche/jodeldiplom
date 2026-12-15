//! The GPU's stages: a song's preparation goes by model, not by song.
//!
//! Each model the background work runs has a queue of its own (a
//! [`Stage`]): the separator of the stems in the background, the beat
//! network, the speech recogniser, the speech model that times the
//! words, and the karaoke story's (the moods' model hearing the song, its
//! language model, its image model's text encoder, the image model itself,
//! the depth model taking its scenes apart, and the camera models). A job
//! waits in the queues of the models it needs, first in first out (the song playing next goes
//! before no other), one job a model at a time, and runs on the thread
//! that queued it once its turn comes ([`run`]).
//!
//! The models stay on the card as its memory allows ([`plan`]): the
//! budget is read through the backend ([`jodel_gpu::memory`]), and a
//! model is loaded beside the others while what is loaded, by each
//! model's footprint ([`jodel_gpu::Resident`], worked out from its shapes
//! before it is loaded), fits the budget less a margin. The plan is made
//! before loading, never found out by failing (Windows pages video memory
//! out silently, and everything crawls). Where the next model would not
//! fit, the others not in use are let go (the one used longest ago
//! first); one at work, or with a job queued before, is never let go: a
//! model drains what was queued before another takes its room, and a job
//! queued meanwhile waits until then. Once every queue has been empty for
//! a minute ([`plan::IDLE`]), every model is let go, on any card: the
//! memory goes back to the game and the other programs.
//!
//! Karaoke mode takes the card ([`sing`]): while it holds it, no job
//! starts, not even for the song sung (nothing heavy runs as a song is
//! sung: what it needs was prepared before), one running stops at its next
//! background submission ([`jodel_gpu::pace::Cut`]) and is queued again in
//! its old place, and every model not at work goes. Once the mode lets go,
//! a job asked to stop that has not been stopped yet goes on
//! ([`Cut::withdraw`]), and the jobs stopped run again in the order they
//! were queued, their models loaded again as the plan allows. A model's
//! upload, its memory and its work would come out of the game's frames
//! otherwise.
//!
//! One thread plans each set of stages ([`Stages::planned`]: the
//! process's, [`Stages::global`], or a test's own): it reads the budget,
//! makes the plan, lets models go with no lock held, and only then starts
//! the jobs granted. Queuing a job, ending one and singing only tell it.
//!
//! # A stage's job
//!
//! - **The models it needs:** its stages, each one model ([`run`]). The
//!   models register themselves where they are made ([`register`]), each
//!   a [`jodel_gpu::Resident`]: its footprint, and its release. A stage
//!   nobody registered plans as taking nothing.
//! - **Its input and output:** what the job's closure takes and gives
//!   back; it runs on the caller's thread (a thread marked for background
//!   work: [`jodel_gpu::pace::background`]).
//! - **A model is loaded inside the job** (on its first use there), never
//!   outside a turn, so that nothing goes on the card the plan did not
//!   make room for.
//! - **One song's whole work for the model** (every chunk, every piece): a
//!   model is let go only between jobs.
//! - **Stopped, and run again:** a job running while a song is sung ends
//!   at its next background submission (refused: the GPU's work errs with [`jodel_gpu::pace::INTERRUPTED`]) and runs again, whole,
//!   once its turn comes back: what it kept meanwhile (a story's pictures
//!   drawn, its scenes taken apart, a voice's stems kept) it finds there;
//!   what it held only in memory is done again. What it gave back when it
//!   was stopped is dropped: whatever a job tells as it goes, it tells
//!   again ([`run`]).
//! - **Never one turn inside another:** a job that queues another job on
//!   its own thread panics ([`run`]); on a card where the two do not fit,
//!   neither would ever run. (A job waiting for another thread's job is
//!   not caught: do not.) A song's next stage is queued once this one is
//!   done.

pub mod plan;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use jodel_gpu::memory::Budget;
use jodel_gpu::pace::Cut;
use jodel_gpu::{Footprint, Resident};

use crate::clock::AppClock;
use plan::Plan;

/// A model's queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// The separator of the stems in the background (an analysis's, the
    /// lyrics' voice), not the track playing's.
    Stems,
    /// The beat network of an analysis.
    Beats,
    /// The speech recogniser hearing the voice: the words checked against
    /// it, or heard where none were found.
    Hearing,
    /// The speech model timing the words against the voice.
    Timing,
    /// CLAP2-S hearing a song's moods, the story's first step
    /// ([`crate::work::moods`]).
    Moods,
    /// The karaoke story's language model writing a song's plan.
    StoryPlan,
    /// The story's image model's text encoder, a song's prompts.
    StoryEncode,
    /// The story's image model drawing a song's pictures.
    StoryDraw,
    /// The depth model taking a song's story scenes apart.
    Scenes,
    /// SHARP making a song's scenes' Gaussians: a model of its own (some
    /// 7 GB), planned apart
    /// from the scenes' others.
    SceneSharp,
    /// InfiniSplat making a song's scenes' Gaussians: a model of its own
    /// too, after SHARP's.
    SceneInfiniSplat,
}

impl Stage {
    /// Every stage.
    pub const ALL: [Stage; 11] = [
        Stage::Stems,
        Stage::Beats,
        Stage::Hearing,
        Stage::Timing,
        Stage::Moods,
        Stage::StoryPlan,
        Stage::StoryEncode,
        Stage::StoryDraw,
        Stage::Scenes,
        Stage::SceneSharp,
        Stage::SceneInfiniSplat,
    ];
}

thread_local! {
    /// The turns this thread holds ([`run`]).
    static TURNS: Cell<usize> = const { Cell::new(0) };
}

/// Runs `job`, which needs the models of `stages`, on this thread once its
/// turn comes in the process's stages ([`Stages::global`]), `what` naming
/// it in the trace; what it gives back. Stopped while a song is sung
/// ([`sing`]), it runs again once its turn comes back.
///
/// # Panics
/// Inside another job's turn: a turn inside a turn could wait for ever.
pub fn run<T>(stages: &[Stage], what: &str, job: impl FnMut() -> T) -> T {
    Stages::global().run(stages, what, job)
}

/// `model` is `stage`'s in the process's stages from now on (in place of
/// any registered before).
pub fn register(stage: Stage, model: Arc<dyn Resident>) {
    Stages::global().register(stage, model);
}

/// Karaoke mode holds the card in the process until what this gives goes
/// ([`Singing`], [`Stages::sing`]).
pub fn sing() -> Singing<'static> {
    Stages::global().sing()
}

/// The plan, the models it plans for, and what the planner is told.
struct Inner {
    plan: Plan,
    models: [Option<Arc<dyn Resident>>; Stage::ALL.len()],
    /// Those holding the card for Karaoke mode ([`Stages::sing`]).
    singers: usize,
    /// Something changed since the planner last planned.
    dirty: bool,
    /// The tickets whose jobs start (their models' room made).
    started: Vec<u64>,
    /// The cuts of the jobs running, by ticket ([`Stages::sing`] asks them
    /// all).
    cuts: Vec<(u64, Cut)>,
    /// The planner's thread asked to exit ([`Stages`] dropped).
    stopped: bool,
}

/// The state shared between [`Stages`] and its planner thread.
struct Core {
    inner: Mutex<Inner>,
    changed: Condvar,
    clock: AppClock,
    memory: Box<dyn Fn() -> Option<Budget> + Send + Sync>,
}

/// The GPU's stages (see the module's doc): their queues, and the models
/// on the card. The process has one ([`Stages::global`]); a test makes
/// its own on a stepped clock and a budget of its own, and plans it by
/// hand (`plan_once`), or has it planned ([`Stages::planned`]).
pub struct Stages {
    core: Arc<Core>,
    planner: Option<JoinHandle<()>>,
    footprints: Mutex<Vec<JoinHandle<()>>>,
}

impl Stages {
    /// Stages timed by `clock`, the card's budget read by `memory`, with no
    /// planner yet.
    pub fn new(
        clock: AppClock,
        memory: impl Fn() -> Option<Budget> + Send + Sync + 'static,
    ) -> Stages {
        Stages {
            core: Arc::new(Core {
                inner: Mutex::new(Inner {
                    plan: Plan::default(),
                    models: Default::default(),
                    singers: 0,
                    dirty: false,
                    started: Vec::new(),
                    cuts: Vec::new(),
                    stopped: false,
                }),
                changed: Condvar::new(),
                clock,
                memory: Box::new(memory),
            }),
            planner: None,
            footprints: Mutex::new(Vec::new()),
        }
    }

    /// The process's stages ([`Stages::planned`]): the card's budget read
    /// through its backend, on the wall clock.
    ///
    /// # Panics
    /// Where the planner's thread cannot be made (then on every call until
    /// one can, so that no job waits for a planner that is not there).
    pub fn global() -> &'static Stages {
        static STAGES: OnceLock<Stages> = OnceLock::new();
        STAGES.get_or_init(|| Stages::planned(AppClock::default(), jodel_gpu::memory::budget))
    }

    /// Stages timed by `clock`, the card's budget read by `memory`, planned
    /// by a thread of their own (the planner: `plan_once` each time it is
    /// told of a change, or once the idle deadline is due), joined when
    /// dropped: the process's ([`Stages::global`]), or a test's own, whose
    /// turns wait for no other test's.
    ///
    /// # Panics
    /// Where the planner's thread cannot be made.
    pub fn planned(
        clock: AppClock,
        memory: impl Fn() -> Option<Budget> + Send + Sync + 'static,
    ) -> Stages {
        let mut stages = Stages::new(clock, memory);
        let core = Arc::clone(&stages.core);
        let handle = std::thread::Builder::new()
            .name("gpu stages".into())
            .spawn(move || core.plan_for_ever())
            .expect("a thread for the GPU's stages");
        stages.planner = Some(handle);
        stages
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.core.lock()
    }

    /// `model` is `stage`'s from now on, in place of one registered
    /// before: the plan neither counts nor lets go of that one any more
    /// (its holder does, as it is dropped). The app registers each once.
    ///
    /// Its footprint is worked out at once on a thread of its own (a
    /// model's may take a second or two: weights packed, checkpoints read),
    /// so the first plan that asks for it finds it known, or ready soon.
    pub fn register(&self, stage: Stage, model: Arc<dyn Resident>) {
        self.lock().models[stage as usize] = Some(Arc::clone(&model));
        let warmed = std::thread::Builder::new()
            .name("gpu footprint".into())
            .spawn(move || {
                if std::panic::catch_unwind(AssertUnwindSafe(|| model.footprint())).is_err() {
                    crate::trace::note(format_args!("stages: {stage:?}'s footprint panicked"));
                }
            });
        let mut footprints = self
            .footprints
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut i = 0;
        while i < footprints.len() {
            if footprints[i].is_finished() {
                let _ = footprints.swap_remove(i).join();
            } else {
                i += 1;
            }
        }
        match warmed {
            Ok(handle) => footprints.push(handle),
            Err(_) => crate::trace::note(format_args!(
                "stages: {stage:?}'s footprint left to the plan"
            )),
        }
    }

    /// [`run`] in these stages.
    pub fn run<T>(&self, stages: &[Stage], what: &str, mut job: impl FnMut() -> T) -> T {
        assert!(
            TURNS.get() == 0,
            "{what}: a turn on the GPU inside another job's turn"
        );
        let ticket = {
            let mut inner = self.lock();
            let ticket = inner.plan.queue(stages);
            self.tell(&mut inner);
            ticket
        };
        loop {
            let (turn, cut) = self.granted(ticket, (stages, what));
            let done = {
                let _here = cut.here();
                job()
            };
            if !cut.refused() {
                turn.end(false);
                return done;
            }
            // Stopped for Karaoke mode: what it gave back dropped, queued
            // again in its old place.
            drop(done);
            crate::trace::note(format_args!(
                "stages: {stages:?} for {what} stopped for Karaoke mode, queued again"
            ));
            turn.end(true);
        }
    }

    /// Waits until `ticket`'s job (its `stages`, `what` it is for the
    /// trace) is granted: its turn, and the cut it runs under (asked at
    /// once where Karaoke mode took the card just after the grant: no job
    /// runs in it).
    fn granted(&self, ticket: u64, (stages, what): (&[Stage], &str)) -> (Turn<'_>, Cut) {
        let queued = self.core.clock.now();
        let mut inner = self.lock();
        while !inner.started.contains(&ticket) {
            inner = self
                .core
                .changed
                .wait(inner)
                .unwrap_or_else(PoisonError::into_inner);
        }
        inner.started.retain(|&t| t != ticket);
        let cut = Cut::default();
        if inner.singers > 0 {
            cut.ask();
        }
        inner.cuts.push((ticket, cut.clone()));
        drop(inner);
        TURNS.set(TURNS.get() + 1);
        let turn = Turn {
            stages: self,
            ticket,
            ended: false,
        };
        let waited = self.core.clock.since(queued);
        if waited >= Duration::from_secs(1) {
            crate::trace::note(format_args!(
                "stages: {stages:?} for {what} waited {:.1} s for its turn",
                waited.as_secs_f64()
            ));
        }
        (turn, cut)
    }

    /// Karaoke mode holds the card until what this gives goes: while anyone
    /// does, no job starts, those running are stopped (their cuts asked:
    /// they end at their next background submission and are queued
    /// again), and the models not at work go ([`plan::Plan::sing`]).
    pub fn sing(&self) -> Singing<'_> {
        let mut inner = self.lock();
        inner.singers += 1;
        if inner.singers == 1 {
            inner.plan.sing(true);
            for (_, cut) in &inner.cuts {
                cut.ask();
            }
            self.tell(&mut inner);
        }
        Singing { stages: self }
    }

    /// Whether Karaoke mode holds the card now ([`Stages::sing`]).
    pub fn sung(&self) -> bool {
        self.lock().singers > 0
    }

    /// Waits while Karaoke mode holds the card: what does no heavy work
    /// while a song is sung, even on the processor, waits here (the
    /// shine's preparation: `crate::work::lyrics`).
    pub fn wait_unsung(&self) {
        let mut inner = self.lock();
        while inner.singers > 0 {
            inner = self
                .core
                .changed
                .wait(inner)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Whether `stage`'s model may be on the card now.
    #[cfg(test)]
    fn loaded(&self, stage: Stage) -> bool {
        self.lock().plan.loaded(stage)
    }

    /// The jobs waiting for `stage`.
    #[cfg(test)]
    pub(crate) fn queued(&self, stage: Stage) -> usize {
        self.lock().plan.waiting(stage)
    }

    /// The planner told of a change.
    fn tell(&self, inner: &mut Inner) {
        inner.dirty = true;
        self.core.changed.notify_all();
    }

    /// Plans once by hand (for tests without a planner thread).
    #[cfg(test)]
    fn plan_once(&self) {
        self.core.plan_once();
    }
}

impl Drop for Stages {
    fn drop(&mut self) {
        {
            let mut inner = self.core.lock();
            inner.stopped = true;
            self.core.changed.notify_all();
        }
        if let Some(planner) = self.planner.take() {
            let _ = planner.join();
        }
        let footprints = std::mem::take(
            &mut *self
                .footprints
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for handle in footprints {
            let _ = handle.join();
        }
    }
}

impl Core {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The plan made once: every model's footprint and the card's budget
    /// read, the plan stepped, the models it lets go released with no lock
    /// held, and only then the jobs it grants started. Only the planner
    /// plans (and a test, by hand): two could let a model go that the
    /// other's grant is loading. A model whose footprint panics is told in
    /// the trace and taken as not known ([`jodel_gpu::UNKNOWN`]: it runs
    /// alone); one whose release panics, as let go. A stage nobody
    /// registered takes nothing.
    fn plan_once(&self) {
        let models = {
            let mut inner = self.lock();
            inner.dirty = false;
            inner.models.clone()
        };
        let declared: Vec<Footprint> = (Stage::ALL.into_iter().zip(models.each_ref()))
            .map(|(stage, m)| {
                m.as_ref().map_or(Footprint::default(), |m| {
                    std::panic::catch_unwind(AssertUnwindSafe(|| m.footprint())).unwrap_or_else(
                        |_| {
                            crate::trace::note(format_args!(
                                "stages: {stage:?}'s footprint panicked"
                            ));
                            jodel_gpu::UNKNOWN
                        },
                    )
                })
            })
            .collect();
        let budget = (self.memory)();
        let step = {
            let mut inner = self.lock();
            for (stage, footprint) in Stage::ALL.into_iter().zip(declared) {
                inner.plan.declare(stage, footprint);
            }
            inner.plan.step(budget, self.clock.now())
        };
        // From the step to the grants, nothing that can panic but the
        // releases (caught): a grant lost there would wait for ever.
        for stage in step.released {
            if let Some(model) = &models[stage as usize] {
                crate::trace::note(format_args!("stages: {stage:?}'s model let go"));
                if std::panic::catch_unwind(AssertUnwindSafe(|| model.release())).is_err() {
                    crate::trace::note(format_args!("stages: {stage:?}'s release panicked"));
                }
            }
        }
        let mut inner = self.lock();
        inner.started.extend(step.granted);
        self.changed.notify_all();
    }

    /// The planner's loop: plans whenever told of a change, or once the
    /// idle deadline is due, until stopped.
    fn plan_for_ever(&self) {
        loop {
            let mut inner = self.lock();
            loop {
                if inner.stopped {
                    return;
                }
                let now = self.clock.now();
                let due = inner.plan.deadline();
                if inner.dirty || due.is_some_and(|d| now >= d) {
                    break;
                }
                inner = match due {
                    Some(d) => {
                        self.changed
                            .wait_timeout(inner, d - now)
                            .unwrap_or_else(PoisonError::into_inner)
                            .0
                    }
                    None => self
                        .changed
                        .wait(inner)
                        .unwrap_or_else(PoisonError::into_inner),
                };
            }
            drop(inner);
            // A bug in the plan stops no work for good: told, and planned
            // again at the next change.
            if std::panic::catch_unwind(AssertUnwindSafe(|| self.plan_once())).is_err() {
                crate::trace::note("stages: the plan panicked");
            }
        }
    }
}

/// Karaoke mode holding the card ([`Stages::sing`]), until it goes: the
/// cuts of the jobs not refused yet are withdrawn then ([`Cut::withdraw`]).
pub struct Singing<'a> {
    stages: &'a Stages,
}

impl Drop for Singing<'_> {
    fn drop(&mut self) {
        let stages = self.stages;
        let mut inner = stages.lock();
        inner.singers -= 1;
        if inner.singers == 0 {
            inner.plan.sing(false);
            // A job asked to stop that has not been refused yet goes on.
            for (_, cut) in &inner.cuts {
                cut.withdraw();
            }
            stages.tell(&mut inner);
        }
    }
}

/// A job's turn, until it ends ([`Turn::end`]: the job done, or stopped and
/// queued again in its old place) or its job panics (dropped: done).
struct Turn<'a> {
    stages: &'a Stages,
    ticket: u64,
    ended: bool,
}

impl Turn<'_> {
    /// The job ended: done, or stopped (`again`) and queued again in its old
    /// place; the next goes.
    fn end(mut self, again: bool) {
        self.ended = true;
        self.close(again);
    }

    fn close(&self, again: bool) {
        TURNS.set(TURNS.get() - 1);
        let stages = self.stages;
        let mut inner = stages.lock();
        inner.cuts.retain(|(t, _)| *t != self.ticket);
        let now = stages.core.clock.now();
        if again {
            inner.plan.again(self.ticket, now);
        } else {
            inner.plan.done(self.ticket, now);
        }
        stages.tell(&mut inner);
    }
}

impl Drop for Turn<'_> {
    /// Its job panicked: done.
    fn drop(&mut self) {
        if !self.ended {
            self.close(false);
        }
    }
}
