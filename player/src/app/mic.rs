//! The microphone and the singing heard through it, for the
//! [`App`](super::App): the microphone opened in the background while
//! Karaoke shows and closed after, another one chosen (the next, or one
//! from the list: [`crate::core::mics`]), its reading for
//! each frame, the singer's pitch held against the song's notes, the
//! singing kept ([`crate::store::keep`]), a recording for the echo canceller,
//! and the workers the game's singing needs (the original singer's phrases,
//! the song's loudness).
//!
//! The microphone is only listened to: nothing of it is played.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use jodel_output::input::Input;
use jodel_output::mixer::Mixer;

use crate::core::mics::MicPick;
use crate::core::{self, Action, State};
use crate::store::keep::Kept;
use crate::store::song::Songs;
use crate::work::outbox::{Notify, Outbox};

/// Opens a microphone: the input with this id, or the system's default.
pub type MicOpener = Arc<dyn Fn(Option<&str>) -> Result<Input, String> + Send + Sync>;

/// Lists the microphones (input devices) as (id, name).
pub type MicLister = Arc<dyn Fn() -> Result<Vec<(String, String)>, String> + Send + Sync>;

/// The real microphone with this id, or the system's default input.
pub fn open_mic(id: Option<&str>) -> Result<Input, String> {
    let id = match id {
        Some(id) => id.to_owned(),
        None => {
            jodel_output::input::default_input()
                .map_err(|e| e.to_string())?
                .id
        }
    };
    jodel_output::input::open_input(&id).map_err(|e| e.to_string())
}

/// The real input devices.
pub fn list_mics() -> Result<Vec<(String, String)>, String> {
    jodel_output::input::input_devices()
        .map(|list| list.into_iter().map(|d| (d.id, d.name)).collect())
        .map_err(|e| e.to_string())
}

/// How long a microphone giving only exact zeros is open before the tab
/// says so.
const MIC_SILENT_AFTER: Duration = Duration::from_millis(1_500);

/// How often the microphone's line goes into the trace while it is open.
const MIC_NOTE_EVERY: Duration = Duration::from_secs(1);

/// A microphone opened in the background (or why not), with the count of
/// the ask it answers.
type Opened = (u64, Result<Input, String>);

/// The next microphone enumerated in the background (id, name), or why not,
/// with the count of the ask it answers.
type Picked = (u64, Result<(String, String), String>);

/// What [`MicSession::choose`] did immediately on the UI thread.
pub(crate) enum ChooseOutcome {
    /// A concrete device was chosen synchronously: its display name.
    Chosen(String),
    /// Input device enumeration was kicked off in the background; its result
    /// arrives through [`MicSession::pump`].
    Pending,
}

/// What [`MicSession::pump`] took in from the background.
pub(crate) struct MicPumped {
    /// Whether any background message arrived.
    pub(crate) any: bool,
    /// The result of an asynchronous [`MicPick::Next`] enumeration, if one
    /// completed for the active request.
    pub(crate) picked: Option<Result<String, String>>,
}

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
struct PitchFrame {
    generation: u64,
    at: f64,
    late: f64,
    cents: Option<f32>,
    voiced: bool,
}

/// Runs [`jodel_rhythm::yin::Yin`] off the UI thread, lazily spawning one
/// lightweight worker thread on first singing block and joining cleanly on
/// shutdown / drop.
struct PitchWorker {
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
    fn new(notify: Notify) -> PitchWorker {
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
                                    in_flight.fetch_sub(1, Ordering::Release);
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
                                if let Some((_, tracker)) = yin.as_mut() {
                                    let sr = f64::from(rate.max(1));
                                    let mut produced = false;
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
                                    if produced {
                                        notify();
                                    }
                                }
                                in_flight.fetch_sub(1, Ordering::Release);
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
    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.current_gen.store(self.generation, Ordering::Release);
        self.gap = false;
        while self.rx.try_recv().is_ok() {}
    }

    /// Queues a placed voice block for off-thread YIN estimation without
    /// blocking the UI thread.
    fn push(&mut self, samples: Vec<f32>, rate: u32, at: f64, continues: bool, late: f64) {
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
    fn drain(&mut self, mut on_frame: impl FnMut(PitchFrame)) {
        let want = self.generation;
        while let Ok(frame) = self.rx.try_recv() {
            if frame.generation == want {
                on_frame(frame);
            }
        }
    }

    /// Number of queued/active pitch blocks not yet finished by the worker.
    fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Waits for all queued blocks to finish processing (used only on
    /// shutdown / drop before saving a take cut short by exit).
    fn flush(&mut self) {
        let Some(tx) = &self.tx else {
            return;
        };
        let (done_tx, done_rx) = mpsc::channel();
        if tx.send(PitchJob::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv();
        }
    }

    /// Stops the worker thread and joins it cleanly.
    fn finish(&mut self) {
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
struct KeepSaver {
    tx: Option<Sender<(Kept, PathBuf)>>,
    thread: Option<JoinHandle<()>>,
    outbox: Outbox,
}

impl KeepSaver {
    fn new(outbox: Outbox) -> KeepSaver {
        KeepSaver {
            tx: None,
            thread: None,
            outbox,
        }
    }

    fn save(&mut self, kept: Kept, dir: PathBuf) {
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
    fn finish(&mut self) {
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

/// The microphone, open while Karaoke shows, and the singing heard through
/// it.
pub(crate) struct MicSession {
    /// The microphone open; how one opens, how they are listed, and why
    /// it last did not open (not tried again until Karaoke shows anew).
    input: Option<Input>,
    open: MicOpener,
    list: MicLister,
    failed: bool,
    /// The microphone being opened (its ask), an in-flight `MicPick::Next`
    /// enumeration (its ask), and the count of asks; the channels their
    /// results come back on.
    opening: Option<u64>,
    picking: Option<u64>,
    asks: u64,
    opened_tx: Sender<Opened>,
    opened_rx: Receiver<Opened>,
    picked_tx: Sender<Picked>,
    picked_rx: Receiver<Picked>,
    notify: Notify,
    /// When the microphone's line last went into the trace.
    noted: Option<Instant>,
    /// The singer's voice the cleaner gave since the last frame.
    sung: Vec<jodel_output::VoiceBlock>,
    /// The singer's pitch, tracked off the UI thread at the voice's rate,
    /// and which song it is tracking.
    pitch: PitchWorker,
    pitch_song: Option<PathBuf>,
    /// The singing of the song in Karaoke mode, kept ([`crate::store::keep`]),
    /// and the background worker writing finished takes to disk.
    kept: Option<Kept>,
    keep_saver: KeepSaver,
    /// A recording of the echo canceller under way.
    echo_recording: Option<jodel_output::EchoRecording>,
    /// The original singer's phrases, as preparation kept them, read in
    /// for the shine.
    shine: crate::work::shine::ShineReader,
    /// The songs' loudness as played, as measured when each was prepared,
    /// read in for the game's sounds.
    loudness: crate::work::loudness::LoudnessReader,
}

impl MicSession {
    /// A session opening microphones with `open` and listing them with
    /// `list`, reading what preparation kept in the songs' folders in
    /// `songs` (none: nothing kept), a song's shine's yardstick not kept
    /// asked of its preparation by `ask_shine`, each result told through
    /// `outbox`.
    pub(crate) fn new(
        open: MicOpener,
        list: MicLister,
        songs: Option<&Songs>,
        ask_shine: crate::work::shine::Ask,
        outbox: Outbox,
    ) -> MicSession {
        let notify = outbox.notify();
        let (opened_tx, opened_rx) = mpsc::channel();
        let (picked_tx, picked_rx) = mpsc::channel();
        MicSession {
            input: None,
            open,
            list,
            failed: false,
            opening: None,
            picking: None,
            asks: 0,
            opened_tx,
            opened_rx,
            picked_tx,
            picked_rx,
            notify: Arc::clone(&notify),
            noted: None,
            sung: Vec::new(),
            pitch: PitchWorker::new(Arc::clone(&notify)),
            pitch_song: None,
            kept: None,
            keep_saver: KeepSaver::new(outbox),
            echo_recording: None,
            shine: crate::work::shine::ShineReader::new(
                songs.cloned(),
                ask_shine,
                Arc::clone(&notify),
            ),
            loudness: crate::work::loudness::LoudnessReader::new(songs.cloned(), notify),
        }
    }

    /// The microphone open.
    pub(crate) fn input(&self) -> Option<&Input> {
        self.input.as_ref()
    }

    /// Whether a microphone is being opened (or enumerated to switch to).
    pub(crate) fn opening(&self) -> bool {
        self.opening.is_some() || self.picking.is_some()
    }

    /// Gives `mixer` the microphone open (or none): its port on the desk.
    pub(crate) fn give(&self, mixer: Option<&Mixer>) {
        if let Some(mixer) = mixer {
            mixer.set_mic(self.input.clone());
        }
    }

    /// Opens the microphone while Karaoke shows (in the background: an
    /// audio device can take a while to answer) and closes it after,
    /// giving `mixer` the change.
    pub(crate) fn turn(&mut self, state: &mut State, mixer: Option<&Mixer>) {
        let want = core::karaoke::mic_wanted(state);
        if want
            && self.input.is_none()
            && self.opening.is_none()
            && self.picking.is_none()
            && !self.failed
        {
            self.asks += 1;
            let ask = self.asks;
            self.opening = Some(ask);
            let id = state.config.karaoke_mic_device.clone();
            let (open, tx, notify) = (
                Arc::clone(&self.open),
                self.opened_tx.clone(),
                Arc::clone(&self.notify),
            );
            thread::spawn(move || {
                let result = open(id.as_deref());
                if tx.send((ask, result)).is_ok() {
                    notify();
                }
            });
        } else if !want {
            self.failed = false;
            // One being opened is dropped when it comes.
            self.opening = None;
            if self.input.take().is_some() {
                state.karaoke.mic = core::karaoke::MicShown::default();
                self.give(mixer);
                self.pitch.reset();
            }
        }
        if let Some(input) = &self.input {
            input.set_echo_cancel(state.config.karaoke_echo);
        }
    }

    /// Takes in what came from the background: a microphone opened (or
    /// not), taken if it is the one still wanted and given to `mixer`; an
    /// asynchronous [`MicPick::Next`] device enumeration result; the
    /// original singer's phrases, for the notes they were read in for (the
    /// song's words timed anew since: asked again); the songs'
    /// loudness, for the game's sounds to follow.
    pub(crate) fn pump(&mut self, state: &mut State, mixer: Option<&Mixer>) -> MicPumped {
        let mut any = false;
        let mut picked = None;
        while let Ok((ask, result)) = self.picked_rx.try_recv() {
            any = true;
            if let Some(outcome) = self.picked(state, mixer, ask, result) {
                picked = Some(outcome);
            }
        }
        while let Ok((ask, result)) = self.opened_rx.try_recv() {
            any = true;
            self.opened(state, mixer, ask, result);
        }
        while let Some(found) = self.shine.take() {
            let singing = &mut state.karaoke.singing;
            let made = &found.made;
            if singing.is_made_of(&made.path, &made.lyrics, &made.waveform) {
                singing.set_reference(found.reference);
                any = true;
            }
        }
        while let Some(found) = self.loudness.take() {
            if let Some(course) = found.course {
                state.karaoke.loudness.insert(found.path, course);
                any = true;
            }
        }
        MicPumped { any, picked }
    }

    fn picked(
        &mut self,
        state: &mut State,
        mixer: Option<&Mixer>,
        ask: u64,
        result: Result<(String, String), String>,
    ) -> Option<Result<String, String>> {
        if self.picking != Some(ask) {
            return None;
        }
        self.picking = None;
        match result {
            Ok((id, name)) => {
                self.apply_choice(id, state, mixer);
                Some(Ok(name))
            }
            Err(why) => Some(Err(why)),
        }
    }

    fn opened(
        &mut self,
        state: &mut State,
        mixer: Option<&Mixer>,
        ask: u64,
        result: Result<Input, String>,
    ) {
        if self.opening != Some(ask) {
            return;
        }
        self.opening = None;
        match result {
            Ok(input) => {
                state.karaoke.mic = core::karaoke::MicShown {
                    id: Some(input.info().id.clone()),
                    name: Some(input.info().name.clone()),
                    error: None,
                    silent: false,
                };
                input.set_echo_cancel(state.config.karaoke_echo);
                self.input = Some(input);
                self.give(mixer);
            }
            Err(why) => {
                self.failed = true;
                state.karaoke.mic = core::karaoke::MicShown {
                    id: None,
                    name: None,
                    error: Some(why),
                    silent: false,
                };
            }
        }
    }

    /// How the microphones are listed.
    pub(crate) fn lister(&self) -> MicLister {
        Arc::clone(&self.list)
    }

    fn apply_choice(&mut self, id: String, state: &mut State, mixer: Option<&Mixer>) {
        state.config.karaoke_mic_device = Some(id);
        self.input = None;
        self.failed = false;
        self.opening = None;
        self.picking = None;
        state.karaoke.mic = core::karaoke::MicShown::default();
        self.give(mixer);
        self.pitch.reset();
    }

    /// The microphone `pick` names: a concrete device chosen from the list is
    /// applied synchronously (`ChooseOutcome::Chosen`), while [`MicPick::Next`]
    /// enumerates input devices on a background thread (`ChooseOutcome::Pending`,
    /// delivered via [`MicSession::pump`]) so COM/WASAPI device enumeration
    /// never blocks the UI thread.
    pub(crate) fn choose(
        &mut self,
        pick: &MicPick,
        state: &mut State,
        mixer: Option<&Mixer>,
    ) -> ChooseOutcome {
        match pick {
            MicPick::Next => {
                let current = self
                    .input
                    .as_ref()
                    .map(|m| m.info().id.clone())
                    .or_else(|| state.config.karaoke_mic_device.clone());
                self.asks += 1;
                let ask = self.asks;
                self.input = None;
                self.failed = false;
                self.opening = None;
                self.picking = Some(ask);
                state.karaoke.mic = core::karaoke::MicShown::default();
                self.give(mixer);
                self.pitch.reset();
                let (list, tx, notify) = (
                    Arc::clone(&self.list),
                    self.picked_tx.clone(),
                    Arc::clone(&self.notify),
                );
                thread::spawn(move || {
                    let result = match list() {
                        Ok(devices) if !devices.is_empty() => {
                            let at = current
                                .and_then(|id| devices.iter().position(|(i, _)| *i == id))
                                .map_or(0, |i| (i + 1) % devices.len());
                            Ok(devices[at].clone())
                        }
                        Ok(_) => Err("No microphone found".into()),
                        Err(why) => Err(format!("Listing microphones failed: {why}")),
                    };
                    if tx.send((ask, result)).is_ok() {
                        notify();
                    }
                });
                ChooseOutcome::Pending
            }
            MicPick::Device(mic) => {
                self.apply_choice(mic.id.clone(), state, mixer);
                ChooseOutcome::Chosen(mic.name.clone())
            }
        }
    }

    /// Records 30 s of what the echo canceller works with, beside the
    /// settings file (`recordings`), for tuning it to a room: what to say.
    pub(crate) fn record_echo(&mut self, state: &State) -> Action {
        let Some(input) = &self.input else {
            return Action::Failed("No microphone open".into());
        };
        let dir = recordings(state);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path = dir.join(format!("echo-{stamp}.wav"));
        let started = durable::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|()| input.record_echo(&path, 30.0));
        match started {
            Ok(recording) => {
                self.echo_recording = Some(recording);
                Action::Info(format!(
                    "Recording 30 s for the echo canceller (sing over the music): {}",
                    path.display()
                ))
            }
            Err(why) => Action::Failed(format!("Could not record: {why}")),
        }
    }

    /// A recording of the echo canceller done: where it is.
    pub(crate) fn echo_recorded(&mut self) -> Option<Action> {
        let done = self.echo_recording.as_mut().and_then(|r| r.done())?;
        self.echo_recording = None;
        Some(match done {
            Ok(path) => Action::Info(format!("Recorded: {}", path.display())),
            Err(why) => Action::Failed(format!("The recording failed: {why}")),
        })
    }

    /// The microphone read once for the frame into `state` (the Karaoke
    /// tab and the Mixer tab draw from it), and the voice the cleaner gave
    /// since the last frame taken: what it was.
    pub(crate) fn listen(&mut self, state: &mut State) -> &[jodel_output::VoiceBlock] {
        state.mic = None;
        self.sung.clear();
        if let Some(mic) = &self.input {
            let status = mic.status();
            let echo = mic.echo_status();
            let reading = core::mic::MicReading {
                rate: mic.rate(),
                peak: mic.peak(),
                voice: mic.voice_peak(),
                echo_on: mic.echo_cancel(),
                removed_db: echo.removed_db,
                learnt: echo.learnt,
                delay: echo.delay,
                drift_ppm: status.adjust * 1e6,
                fill_ms: status.buffered().as_secs_f64() * 1000.0,
                xruns: status.underruns + status.overruns,
            };
            state.mic = Some(reading);
            state.karaoke.mic.silent = mic.only_silence(MIC_SILENT_AFTER);
            // The voice cleaned, block by block with where in the song it
            // was sung: for scoring the singing once that comes. Taken so
            // the cleaner's queue keeps the newest.
            mic.take_voice(&mut self.sung);
            if crate::trace::on() && self.noted.is_none_or(|t| t.elapsed() >= MIC_NOTE_EVERY) {
                self.noted = Some(Instant::now());
                note_mic(mic, reading.voice, &echo);
            }
        }
        &self.sung
    }

    /// The singer's pitch from the voice the cleaner gave this frame
    /// ([`MicSession::listen`]), each frame of it at the time in the song
    /// it was sung (the output frame playing as it was caught, less how
    /// late the voice comes: [`crate::core::lag`]), held against the song's
    /// notes in Karaoke mode ([`crate::core::singing`]), and the delay
    /// estimated from it. No microphone: the notes made all the same,
    /// nothing heard. The demo key held, the demo sings instead
    /// ([`crate::core::singing::Demo`]).
    pub(crate) fn sing(&mut self, state: &mut State) {
        // Every frame, whatever is heard: the demo let go of hands over to
        // the microphone on the song's time.
        let (now, late) = (state.heard(), state.karaoke.lag.late);
        state.karaoke.demo.follow(now, late);
        let heard = self.input.is_some();
        let song = core::karaoke::song_index(state).filter(|_| core::karaoke::in_mode(state));
        // Where in the song each block was sung, through the head it was
        // heard on (a hand-over moves the microphone's tap).
        let Some(index) = song else {
            return;
        };
        let Some(clock) = core::voice_time::VoiceClock::of(state, index) else {
            return;
        };
        let path = state.queue.paths[index].clone();
        let lyrics = match core::karaoke::lyrics_of(state, index) {
            Some(core::karaoke::SongLyrics::Found { shown, .. }) => Arc::clone(shown),
            _ => return,
        };
        let waveform = match state.rhythm.get(&path) {
            Some(core::Rhythm::Ready(r)) => r.waveform.clone(),
            _ => None,
        };
        let Some(waveform) = waveform.filter(|w| w.melody.is_some()) else {
            return;
        };
        let game = state.show().scored;
        let shine_kept = state.karaoke.shine_kept;
        // Only words settled or saved have a shine: never a draft not saved.
        let landed = core::karaoke::edit::shows_landed(state, &path);
        // A word dragged in Edit Mode: its notes follow, the scoring kept.
        let holding = core::karaoke::edit::holding(state);
        let sung_now = state.karaoke.sung_clock(state.heard());
        // The song scrubbed: nothing heard is placed in it, as across a seek.
        let scrubbed = core::karaoke::scrub::scrubbing(state);
        // Estimated even with a delay measured: the singing corrects it
        // ([`crate::core::lag::correction`]).
        let karaoke = &mut state.karaoke;
        let (singing, estimate) = (&mut karaoke.singing, &mut karaoke.lag.estimate);
        // The microphone's own delay (the demo's path returns below before
        // it is used): what its frames are placed by and Keep records.
        let (late, source) = (karaoke.lag.late, karaoke.lag.source);
        let demo = &mut karaoke.demo;
        if holding && singing.is_of(&path) {
            singing.renote(&lyrics);
        } else {
            singing.prepare(&path, &lyrics, &waveform);
        }
        // The song's loudness as played, for the game's sounds (the game
        // on): measured as the song was prepared, read in off this thread,
        // set as it comes ([`MicSession::pump`]).
        if game && !karaoke.loudness.contains_key(&path) {
            self.loudness.want(&path);
        }
        // Without a microphone (nor the demo) the notes are still made (the
        // lane shows them), nothing heard.
        if !heard && !demo.held() {
            return;
        }
        // The original singer's phrases, for the shine (the game on, a
        // microphone open or the demo singing): only read in, as the song's
        // preparation kept them, off this thread, set as they come
        // ([`MicSession::pump`]); not kept yet, none (no shine), asked of
        // its preparation and read again once one is kept. Words not saved
        // in Edit Mode: none, nothing read nor asked.
        if game && landed && singing.reference().is_none() {
            self.shine.want(&path, (&lyrics, &waveform), shine_kept);
        }
        // Kept as it is heard, where that is on.
        if state.config.karaoke_keep && self.kept.as_ref().is_none_or(|k| k.song != path) {
            self.kept = Some(Kept::new(
                path.clone(),
                Arc::clone(&lyrics),
                Arc::clone(&waveform),
            ));
        }
        if self.pitch_song.as_deref() != Some(path.as_path()) {
            self.pitch.reset();
            self.pitch_song = Some(path.clone());
        }
        if scrubbed {
            self.pitch.reset();
            return;
        }
        // The singer's pitch comes from one place: the demo key held, the
        // demo, up to the singing's time now (the microphone not listened
        // to, the delay not estimated from it, the song's singing not
        // kept; the pitch tracker starts afresh after); else the
        // microphone, through the background pitch tracker.
        if demo.held() {
            demo.sing(singing, sung_now);
            if let Some(kept) = self.kept.as_mut().filter(|k| k.song == path) {
                kept.sung_by_demo();
            }
            self.pitch.reset();
            return;
        }
        // Drain pitch readings finished by the background Yin worker.
        let mut voiced = 0usize;
        self.pitch.drain(|frame| {
            voiced += usize::from(frame.cents.is_some());
            demo.microphone(
                (&mut *singing, &mut *estimate),
                (frame.at, frame.late),
                (frame.cents, frame.voiced),
            );
        });
        let mut kept = self.kept.as_mut().filter(|_| state.config.karaoke_keep);
        if let Some(kept) = kept.as_mut() {
            kept.voiced(voiced);
        }
        // Place each cleaned block on the song's timeline, keep it if enabled,
        // and hand its samples off to the background Yin worker.
        let mut gap = false;
        for mut block in self.sung.drain(..) {
            let Some(at) = clock.seconds(block.stream_frame as f64) else {
                gap = true;
                continue;
            };
            let continues = block.continues && !std::mem::take(&mut gap);
            if let Some(kept) = kept.as_mut() {
                let how = crate::store::keep::Sung::new(late, source.key(), singing.shift());
                kept.push(&block.samples, block.rate, at, continues, how);
            }
            let samples = std::mem::take(&mut block.samples);
            self.pitch.push(samples, block.rate, at, continues, late);
        }
    }

    /// Saves the singing kept on a background worker thread once its song is
    /// over: another song in the mode, the mode left, or keeping turned off
    /// (`now`: whatever, waiting for the save to finish so nothing is lost on
    /// exit). The outcome is sent through the app's outbox.
    pub(crate) fn save_kept(&mut self, state: &State, now: bool) {
        let Some(kept) = self.kept.as_ref() else {
            if now {
                self.keep_saver.finish();
            }
            return;
        };
        let still = core::karaoke::in_mode(state)
            && state.config.karaoke_keep
            && core::karaoke::song_index(state)
                .and_then(|i| state.queue.paths.get(i))
                .is_some_and(|p| *p == kept.song);
        if still && !now {
            return;
        }
        if now {
            self.pitch.flush();
        }
        let mut voiced = 0usize;
        self.pitch.drain(|frame| {
            voiced += usize::from(frame.cents.is_some());
        });
        if let Some(kept) = self.kept.as_mut() {
            kept.voiced(voiced);
            if !now && !kept.worth_saving() && self.pitch.in_flight() > 0 {
                return;
            }
        }
        let Some(kept) = self.kept.take() else {
            if now {
                self.keep_saver.finish();
            }
            return;
        };
        if kept.worth_saving() {
            self.keep_saver.save(kept, recordings(state));
        }
        if now {
            self.keep_saver.finish();
        }
    }

    /// Joins background pitch and recording-save threads cleanly on exit.
    pub(crate) fn shutdown(&mut self) {
        self.pitch.finish();
        self.keep_saver.finish();
    }
}

/// Where recordings go: `recordings` beside the settings file.
fn recordings(state: &State) -> PathBuf {
    match state.config_file.as_deref().and_then(Path::parent) {
        Some(dir) => dir.join("recordings"),
        None => std::env::temp_dir(),
    }
}

/// The microphone and its echo canceller, for the trace: the voice's peak
/// as captured and as cleaned (the music's echo out of it), what the
/// canceller does, and how the capture keeps up with the output (a skip
/// moves the echo's delay).
fn note_mic(mic: &Input, cleaned: Option<f32>, echo: &jodel_output::aec::EchoStatus) {
    let dbfs = |v: f32| 20.0 * v.max(1e-6).log10();
    let status = mic.status();
    let cleaned = cleaned.map_or_else(
        || "no output tapped".to_owned(),
        |v| format!("{:.0} dBFS cleaned", dbfs(v)),
    );
    let echo_line = if !mic.echo_cancel() {
        "off".to_owned()
    } else if echo.learnt {
        format!(
            "{:.0} dB out ({:.0} by the filter), the echo {} late",
            echo.removed_db,
            echo.filter_db,
            echo.delay
                .map_or_else(|| "?".to_owned(), |d| format!("{:.0} ms", d * 1000.0))
        )
    } else {
        "learning".to_owned()
    };
    crate::trace::note(format_args!(
        "microphone: {:.0} dBFS captured, {cleaned}; echo canceller {echo_line}; \
         {:.1} ms buffered (target {} frames at {} Hz), clocks {:+.0} ppm apart, \
         {} underruns, {} resyncs, {} overruns, {} blocks lost to the canceller, \
         {} cleaned blocks not taken",
        dbfs(mic.peak()),
        status.buffered().as_secs_f64() * 1000.0,
        status.target,
        status.rate,
        status.adjust * 1e6,
        status.underruns,
        status.resyncs,
        status.overruns,
        status.blocks_dropped,
        status.voice_dropped,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::keep::{is_take, Sung, ABOUT, LYRICS, MELODY, TIMES, VOICE, VOICED_ENOUGH};

    fn test_kept() -> Kept {
        let lyrics = Arc::new(jodel_lyrics::Lyrics::parse(
            "la la",
            jodel_lyrics::Source::Unknown,
        ));
        let waveform = Arc::new(jodel_rhythm::waveform::Waveform::default());
        let mut kept = Kept::new("/song.flac".into(), lyrics, waveform);
        kept.push(
            &[0.25; 400],
            16_000,
            1.0,
            false,
            Sung::new(0.1, "default", 0),
        );
        let frames = (VOICED_ENOUGH / jodel_rhythm::yin::HOP).ceil() as usize;
        kept.voiced(frames);
        kept
    }

    #[test]
    fn keep_saver_writes_off_thread_and_joins_cleanly_on_finish() {
        let dir = jodel_testkit::TempDir::new("keep-saver-bg");
        let (tx, rx) = mpsc::channel();
        let outbox = Outbox::new(tx, Arc::new(|| {}));
        let mut saver = KeepSaver::new(outbox);
        saver.save(test_kept(), dir.to_path_buf());
        saver.finish();

        let action = rx.try_recv().expect("save outcome sent to outbox");
        let Action::Info(msg) = action else {
            panic!("expected Action::Info, got {action:?}");
        };
        assert!(msg.starts_with("Your singing kept: "), "{msg}");

        let takes: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_take(p))
            .collect();
        assert_eq!(takes.len(), 1, "{takes:?}");
        for name in [VOICE, TIMES, LYRICS, MELODY, ABOUT] {
            assert!(takes[0].join(name).is_file(), "{name}");
        }
    }

    #[test]
    fn pitch_worker_tracks_tone_off_thread_and_drops_stale_generations() {
        let mut worker = PitchWorker::new(Arc::new(|| {}));
        let rate = 16_000u32;
        let hz = 440.0f64;
        let samples: Vec<f32> = (0..rate as usize / 2)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (0.3 * (std::f64::consts::TAU * hz * t).sin()) as f32
            })
            .collect();
        for (idx, chunk) in samples.chunks(256).enumerate() {
            let at = 1.0 + (idx * 256) as f64 / f64::from(rate);
            worker.push(chunk.to_vec(), rate, at, idx > 0, 0.05);
        }
        worker.flush();
        let mut frames = Vec::new();
        worker.drain(|f| frames.push(f));
        assert!(frames.len() >= 40, "got {} frames", frames.len());
        let pitched: Vec<f32> = frames.iter().filter_map(|f| f.cents).collect();
        assert!(pitched.len() >= 40, "pitched {}", pitched.len());
        for c in pitched.iter().skip(1) {
            assert!((*c - 6900.0).abs() < 15.0, "expected A4 (6900), got {c}");
        }

        // Reset advances generation and discards frames queued before it.
        worker.push(samples.clone(), rate, 5.0, false, 0.05);
        worker.reset();
        worker.flush();
        let mut stale = Vec::new();
        worker.drain(|f| stale.push(f));
        assert!(stale.is_empty(), "stale frames leaked after reset");
        worker.finish();
    }

    #[test]
    fn choose_next_enumerates_off_thread_and_handles_empty_and_stale() {
        let (tx, _rx) = mpsc::channel();
        let outbox = Outbox::new(tx, Arc::new(|| {}));
        let caller = thread::current().id();
        let worker_tid = Arc::new(std::sync::Mutex::new(None));
        let tid_slot = Arc::clone(&worker_tid);
        let list: MicLister = Arc::new(move || {
            *tid_slot.lock().unwrap() = Some(thread::current().id());
            Ok(vec![
                ("a".into(), "Mic A".into()),
                ("b".into(), "Mic B".into()),
            ])
        });
        let open: MicOpener = Arc::new(|_| Err("unused".into()));
        let ask_shine: crate::work::shine::Ask = Arc::new(|_, _, _| {});
        let mut session = MicSession::new(open, list, None, ask_shine, outbox);
        let mut state = State::new("/music".into(), crate::config::Config::default());
        state.config.karaoke_mic_device = Some("a".into());

        assert!(matches!(
            session.choose(&MicPick::Next, &mut state, None),
            ChooseOutcome::Pending
        ));
        assert!(session.opening(), "marked busy while enumerating");

        let deadline = Instant::now() + Duration::from_secs(5);
        let picked = loop {
            let p = session.pump(&mut state, None);
            if let Some(res) = p.picked {
                break res;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for MicPick::Next"
            );
            thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(picked, Ok("Mic B".into()));
        assert_eq!(state.config.karaoke_mic_device.as_deref(), Some("b"));
        assert!(!session.opening());
        let ran_on = worker_tid.lock().unwrap().expect("lister ran");
        assert_ne!(ran_on, caller, "lister must not run on the UI thread");

        // Choosing a concrete device cancels any in-flight MicPick::Next.
        assert!(matches!(
            session.choose(&MicPick::Next, &mut state, None),
            ChooseOutcome::Pending
        ));
        let chosen = session.choose(
            &MicPick::Device(core::mics::MicChoice {
                id: "c".into(),
                name: "Mic C".into(),
            }),
            &mut state,
            None,
        );
        assert!(matches!(chosen, ChooseOutcome::Chosen(ref n) if n == "Mic C"));
        thread::sleep(Duration::from_millis(20));
        let p = session.pump(&mut state, None);
        assert!(
            p.picked.is_none(),
            "stale MicPick::Next reply must be ignored"
        );
        assert_eq!(state.config.karaoke_mic_device.as_deref(), Some("c"));
        session.shutdown();
    }
}
