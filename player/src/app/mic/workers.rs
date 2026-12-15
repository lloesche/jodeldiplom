//! Background workers owned by [`super::MicSession`]:
//! - [`PitchWorker`]: runs [`jodel_rhythm::yin::Yin`] off the UI thread on
//!   `"jodel-yin"`, dropping stale generations without blocking.
//! - [`KeepSaver`]: writes finished singing takes ([`Kept::save`]) off the UI
//!   thread on `"jodel-keep-save"`, joining cleanly on shutdown.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::core::Action;
use crate::store::keep::Kept;
use crate::work::outbox::{Notify, Outbox};

/// Maximum number of placed voice blocks queued for the background pitch
/// tracker before dropping excess blocks (keeps memory bounded if the worker
/// ever stalls; 512 blocks is ~1.3 s at 48 kHz).
const PITCH_QUEUE: usize = 512;

/// A job sent from the UI thread to the background [`PitchWorker`].
enum PitchJob {
    /// A placed block of cleaned voice samples to track pitch on.
    Block {
        generation: u64,
        samples: Vec<f32>,
        rate: u32,
        at: f64,
        continues: bool,
        late: f64,
    },
    /// Reply once all preceding jobs have been processed and sent back.
    Flush(Sender<()>),
}

/// One pitch frame produced by [`jodel_rhythm::yin::Yin`] on the background
/// pitch thread.
pub(super) struct PitchFrame {
    pub(super) generation: u64,
    pub(super) at: f64,
    pub(super) late: f64,
    pub(super) cents: Option<f32>,
    pub(super) voiced: bool,
}

/// Runs [`jodel_rhythm::yin::Yin`] off the UI thread, lazily spawning one
/// lightweight worker thread on first singing block and joining cleanly on
/// shutdown / drop.
pub(super) struct PitchWorker {
    generation: u64,
    current_gen: Arc<AtomicU64>,
    in_flight: Arc<AtomicUsize>,
    tx: Option<SyncSender<PitchJob>>,
    reply_tx: Sender<PitchFrame>,
    rx: Receiver<PitchFrame>,
    gap: bool,
    thread: Option<JoinHandle<()>>,
    notify: Notify,
}

impl PitchWorker {
    pub(super) fn new(notify: Notify) -> PitchWorker {
        let (reply_tx, rx) = mpsc::channel();
        PitchWorker {
            generation: 0,
            current_gen: Arc::new(AtomicU64::new(0)),
            in_flight: Arc::new(AtomicUsize::new(0)),
            tx: None,
            reply_tx,
            rx,
            gap: false,
            thread: None,
            notify,
        }
    }

    fn ensure_started(&mut self) -> &SyncSender<PitchJob> {
        if self.tx.is_none() {
            let (tx, job_rx) = mpsc::sync_channel::<PitchJob>(PITCH_QUEUE);
            let reply_tx = self.reply_tx.clone();
            let current_gen = Arc::clone(&self.current_gen);
            let in_flight = Arc::clone(&self.in_flight);
            let notify = Arc::clone(&self.notify);
            let handle = thread::Builder::new()
                .name("jodel-yin".into())
                .spawn(move || {
                    let centre = jodel_rhythm::yin::WINDOW / 2.0;
                    let mut yin: Option<(u32, jodel_rhythm::yin::Yin)> = None;
                    let mut last_gen = u64::MAX;
                    for job in job_rx {
                        match job {
                            PitchJob::Block {
                                generation,
                                samples,
                                rate,
                                at,
                                continues,
                                late,
                            } => {
                                if generation != current_gen.load(Ordering::Acquire) {
                                    yin = None;
                                    last_gen = u64::MAX;
                                    if in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
                                        notify();
                                    }
                                    continue;
                                }
                                let fresh = last_gen != generation
                                    || match &yin {
                                        Some((r, _)) => *r != rate || !continues,
                                        None => true,
                                    };
                                if fresh {
                                    yin = Some((rate, jodel_rhythm::yin::Yin::new(rate)));
                                    last_gen = generation;
                                }
                                let mut produced = false;
                                if let Some((_, tracker)) = yin.as_mut() {
                                    let sr = f64::from(rate.max(1));
                                    for (i, &x) in samples.iter().enumerate() {
                                        tracker.push_voiced(&[x], |cents, voiced| {
                                            let t = at + i as f64 / sr - centre;
                                            if reply_tx
                                                .send(PitchFrame {
                                                    generation,
                                                    at: t,
                                                    late,
                                                    cents,
                                                    voiced,
                                                })
                                                .is_ok()
                                            {
                                                produced = true;
                                            }
                                        });
                                    }
                                }
                                let drained = in_flight.fetch_sub(1, Ordering::AcqRel) == 1;
                                if produced || drained {
                                    notify();
                                }
                            }
                            PitchJob::Flush(done) => {
                                let _ = done.send(());
                            }
                        }
                    }
                })
                .expect("spawn pitch worker");
            self.tx = Some(tx);
            self.thread = Some(handle);
        }
        self.tx.as_ref().expect("pitch worker started")
    }

    /// Starts pitch tracking afresh; any queued or already-produced frames from
    /// earlier generations are discarded without blocking the UI thread.
    pub(super) fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.current_gen.store(self.generation, Ordering::Release);
        self.gap = false;
        while self.rx.try_recv().is_ok() {}
    }

    /// Queues a placed voice block for off-thread YIN estimation without
    /// blocking the UI thread.
    pub(super) fn push(
        &mut self,
        samples: Vec<f32>,
        rate: u32,
        at: f64,
        continues: bool,
        late: f64,
    ) {
        let continues = continues && !self.gap;
        let generation = self.generation;
        self.in_flight.fetch_add(1, Ordering::Release);
        let tx = self.ensure_started();
        match tx.try_send(PitchJob::Block {
            generation,
            samples,
            rate,
            at,
            continues,
            late,
        }) {
            Ok(()) => self.gap = false,
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.in_flight.fetch_sub(1, Ordering::Release);
                self.gap = true;
            }
        }
    }

    /// Drains all completed pitch frames belonging to the current generation.
    pub(super) fn drain(&mut self, mut on_frame: impl FnMut(PitchFrame)) {
        let want = self.generation;
        while let Ok(frame) = self.rx.try_recv() {
            if frame.generation == want {
                on_frame(frame);
            }
        }
    }

    /// Number of queued/active pitch blocks not yet finished by the worker.
    pub(super) fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Whether the worker thread is currently running (returns `false` if not
    /// started yet or if it has exited/panicked, so callers never wedge waiting
    /// on `in_flight() > 0`).
    pub(super) fn is_alive(&self) -> bool {
        self.thread.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Waits for all queued blocks to finish processing (used only on
    /// shutdown / drop before saving a take cut short by exit).
    pub(super) fn flush(&mut self) {
        let Some(tx) = &self.tx else {
            return;
        };
        let (done_tx, done_rx) = mpsc::channel();
        if tx.send(PitchJob::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv();
        }
    }

    /// Stops the worker thread and joins it cleanly.
    pub(super) fn finish(&mut self) {
        self.tx = None;
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PitchWorker {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Saves completed singing takes ([`Kept::save`]) on a background worker thread
/// so writing large WAV files and `fsync`ing never stalls the UI thread, and
/// joins cleanly on shutdown / drop so no saved recording is lost or truncated.
pub(super) struct KeepSaver {
    tx: Option<Sender<(Kept, PathBuf)>>,
    thread: Option<JoinHandle<()>>,
    outbox: Outbox,
}

impl KeepSaver {
    pub(super) fn new(outbox: Outbox) -> KeepSaver {
        KeepSaver {
            tx: None,
            thread: None,
            outbox,
        }
    }

    pub(super) fn save(&mut self, kept: Kept, dir: PathBuf) {
        if self.tx.is_none() {
            let (tx, rx) = mpsc::channel::<(Kept, PathBuf)>();
            let outbox = self.outbox.clone();
            let handle = thread::Builder::new()
                .name("jodel-keep-save".into())
                .spawn(move || {
                    for (kept, dir) in rx {
                        let action = match kept.save(&dir) {
                            Ok(folder) => {
                                Action::Info(format!("Your singing kept: {}", folder.display()))
                            }
                            Err(why) => {
                                Action::Failed(format!("Your singing could not be kept: {why}"))
                            }
                        };
                        outbox.send(action);
                    }
                })
                .expect("spawn keep saver");
            self.tx = Some(tx);
            self.thread = Some(handle);
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send((kept, dir));
        }
    }

    /// Closes the queue and waits for all queued takes to finish writing to disk.
    pub(super) fn finish(&mut self) {
        self.tx = None;
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for KeepSaver {
    fn drop(&mut self) {
        self.finish();
    }
}
