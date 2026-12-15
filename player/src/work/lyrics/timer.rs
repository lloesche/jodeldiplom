//! The speech model's word timing, and the voice it times the words
//! against.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use std::time::{Duration, Instant};

use jodel_gpu::{GpuAsr, GpuSpeech, Kept, Resident};
use jodel_lyrics::aligner::Aligner;
use jodel_lyrics::asr::{Part, Transcript};
use jodel_lyrics::ctc::Emissions;
use jodel_lyrics::lines::transcript_lyrics;
use jodel_lyrics::notes::Pitch;
use jodel_lyrics::prepare::{self, Text};
use jodel_lyrics::speech::Acoustic;
use jodel_lyrics::{Lyrics, Maker};
use jodel_rhythm::waveform::Melody;

use super::evidence::{self, Capture};
use super::models::{Models, ASR_FILE, MODEL_FILE};
use super::{aligners, tracks};
use super::{relined, WordTimer, TOO_LITTLE_HEARD};
use crate::setup::Unreadable;
use crate::store::song::Songs;
use crate::work::stages::{self, Stage};
use crate::work::voice::{voice, voice_16k, Voice};

/// The word timing of the speech model: the voice separated on the GPU,
/// wav2vec2 on the GPU, and CTC alignment over the whole song (the words' times
/// ours; the lines held near their source's synced times only where those
/// fit the recording: [`jodel_lyrics::scaffold`]). Any text is first
/// checked against what the speech recogniser hears in the voice (on the
/// GPU, where it and the recogniser are there), one from LRCLIB swapped for
/// one of LRCLIB's others when it does not fit ([`prepare`]); what it
/// heard, in the transcript's parts and in glimpses
/// ([`jodel_lyrics::glimpses`]), pins the words to where it was sung; its
/// pitch (on the processor, between the two) settles the words on its
/// notes ([`jodel_lyrics::notes`]).
///
/// A song's timing is three jobs of the GPU's stages, one after another:
/// its voice separated (where its stems are not kept), heard by the
/// recogniser ([`Stage::Hearing`]), timed by the speech model
/// ([`Stage::Timing`]). Both models are kept on the GPU as the stages
/// plan ([`Kept`], registered for their stages as the timer is made), set
/// up in their turns. What they make of the voice is kept as the song's
/// evidence ([`evidence`]), and its vocal tracks with it ([`tracks`]):
/// timed again, a song's words are aligned on its evidence alone.
pub struct SpeechTimer {
    /// The aligner it times with ([`WordTimer::set_aligner`]).
    aligner: Mutex<&'static dyn Aligner>,
    models: Arc<Models>,
    /// Each song's evidence gathered by one at a time.
    gathering: Gathering,
    /// The songs (their folders, else files) whose incomplete evidence the
    /// recogniser heard again this run, or left incomplete: each once.
    heard_again: Mutex<std::collections::HashSet<PathBuf>>,
    /// Told each time it keeps a song's vocal tracks
    /// ([`WordTimer::tell_prepared`]).
    prepared: Mutex<Option<Arc<super::Prepared>>>,
    /// The songs' folders, the voice taken from the stems kept there.
    stems: Option<Songs>,
    /// The speech model on the GPU.
    gpu: Arc<Kept<GpuSpeech>>,

    /// The recogniser on the GPU.
    asr: Arc<Kept<GpuAsr>>,
    /// Told of a model gone, or that could not be read (checked, and got
    /// again where it is gone or damaged).
    unreadable: Unreadable,
}

/// A lock for each song whose evidence is being gathered: only the same
/// song's wait for one another.
#[derive(Default)]
struct Gathering(Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>);

impl Gathering {
    /// The lock of the song whose folder (or file) is `key`.
    fn of(&self, key: &Path) -> Arc<Mutex<()>> {
        let mut locks = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lock) = locks.get(key).and_then(Weak::upgrade) {
            return lock;
        }
        locks.retain(|_, v| v.strong_count() > 0);
        let lock = Arc::new(Mutex::new(()));
        locks.insert(key.to_owned(), Arc::downgrade(&lock));
        lock
    }
}

/// The bytes of the file at `path`, where it is there.
fn bytes_of(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

/// The speech model on the GPU as the aligner takes it.
struct OnGpu(Arc<Kept<GpuSpeech>>);

impl Acoustic for OnGpu {
    fn maker(&self) -> Maker {
        jodel_lyrics::speech::maker()
    }

    fn emissions(&self, vocals_16k: &[f32]) -> Option<Emissions> {
        self.0.run(|m| Ok(m.emissions(vocals_16k))).ok().flatten()
    }
}

impl SpeechTimer {
    /// The timer for `models` (each read when first needed), the voice
    /// taken from the stems kept in the songs' folders in `stems` where they are there; its
    /// models registered for their stages; one gone, or that cannot be
    /// read or set up, told to `unreadable`. It times with the default
    /// aligner ([`aligners::default`]) until told otherwise.
    pub fn new(models: Arc<Models>, stems: Option<Songs>, unreadable: Unreadable) -> SpeechTimer {
        let (on_disk, read) = (Arc::clone(&models), Arc::clone(&models));
        let told = unreadable.clone();
        let gpu = Arc::new(Kept::new(
            move || bytes_of(&on_disk.speech_now()).map(GpuSpeech::footprint),
            Box::new(move || {
                let opened = told.report(
                    MODEL_FILE,
                    jodel_tensors::SafeTensors::open(&read.speech_now()),
                )?;
                let speech = GpuSpeech::load(&opened)?;
                let name = speech.name().to_owned();
                Ok((speech, name))
            }),
        ));
        let (on_disk, read) = (Arc::clone(&models), Arc::clone(&models));
        let told = unreadable.clone();
        let asr = Arc::new(Kept::new(
            move || {
                let at = on_disk.asr_now();
                let dims = jodel_lyrics::asr::packed::PackedModel::dims_of(&at).ok()?;
                bytes_of(&at).map(|bytes| GpuAsr::footprint(bytes, &dims))
            },
            Box::new(move || {
                let packed = jodel_lyrics::asr::packed::PackedModel::open(&read.asr_now());
                let asr = GpuAsr::new(&told.report(ASR_FILE, packed)?)?;
                let name = asr.name().to_owned();
                Ok((asr, name))
            }),
        ));
        stages::register(Stage::Timing, Arc::clone(&gpu) as Arc<dyn Resident>);
        stages::register(Stage::Hearing, Arc::clone(&asr) as Arc<dyn Resident>);
        SpeechTimer {
            aligner: Mutex::new(aligners::default()),
            gathering: Gathering::default(),
            heard_again: Mutex::default(),
            prepared: Mutex::default(),
            models,
            stems,
            gpu,

            asr,
            unreadable,
        }
    }

    /// The folder of the song at `path`, found (or made) on the worker,
    /// for a song not in the index too.
    fn song(&self, path: &Path) -> Option<PathBuf> {
        let songs = self.stems.as_ref()?;
        songs.folder(path)
    }

    /// The speech recogniser, where it is there.
    fn recogniser(&self) -> Option<&Kept<GpuAsr>> {
        let there = (self.unreadable).present(ASR_FILE, &self.models.asr_now());
        (there && self.models.has_asr()).then_some(&*self.asr)
    }

    /// What the speech recogniser `asr` (where it is there) hears in the
    /// `voice` of `path`, in the recogniser's turn ([`Steps::listen`]): its
    /// transcript, checked by `enough`, and its glimpses.
    fn heard(
        &self,
        path: &Path,
        steps: &mut Steps,
        (asr, voice): (Option<&Kept<GpuAsr>>, &[f32]),
        enough: impl Fn(&Transcript) -> Result<(), String>,
    ) -> Result<(Transcript, Vec<Part>), String> {
        let Some(asr) = asr else {
            return steps.listen(None, voice, enough);
        };
        let name = crate::work::song_name(path);
        stages::run(&[Stage::Hearing], &name, || {
            steps.listen(asr.usable().then_some(asr), voice, &enough)
        })
    }

    /// Whether the incomplete evidence of the song `key` (its folder, else
    /// its file) is to be heard again: the first time this run it is asked.
    fn hear_again(&self, key: &Path) -> bool {
        let mut heard = self.heard_again.lock().unwrap_or_else(|e| e.into_inner());
        heard.insert(key.to_owned())
    }

    /// Keeps the vocal tracks of the complete evidence `capture` of the
    /// song at `path` (its folder `song`), told where it newly wrote them.
    fn keep_tracks(&self, path: &Path, song: &Path, capture: &Capture) {
        if tracks::keep(song, capture) != tracks::Keep::Written {
            return;
        }
        let told = self
            .prepared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(told) = told {
            told(path, Ok(()));
        }
    }

    /// The aligner it times with.
    fn aligner(&self) -> &'static dyn Aligner {
        *self.aligner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The evidence of the voice of `path` (its song's folder `song`, where
    /// it has one): as kept, where it is whole; else gathered now (its
    /// recognition run again where it was not complete), on the GPU, and
    /// kept, with the vocal tracks made from it. `require_transcript`: an
    /// error where the recogniser hears nothing (none to time without).
    ///
    /// Preparation's alone (the timing thread's: a song's timing, hearing,
    /// and its evidence kept whole: [`super::timing::keep_evidence`]); the
    /// inspector never gathers, it only reads what is kept.
    ///
    /// The song's lock ([`Gathering`]) is held only to read what is kept
    /// and to keep what was gathered, never while its turn on the GPU is
    /// waited for. Two gathering the same song both gather; the first kept
    /// whole stands.
    fn gather(
        &self,
        path: &Path,
        song: Option<&Path>,
        steps: &mut Steps,
        require_transcript: bool,
    ) -> Result<evidence::KeptEvidence, String> {
        let lock = self.gathering.of(song.unwrap_or(path));
        let held = || lock.lock().unwrap_or_else(|e| e.into_inner());
        let kept = {
            let _read = held();
            song.and_then(evidence::read)
        };
        let (r, changed) = if let Some(kept) = kept {
            steps.complete = kept.complete;
            let mut r = kept.capture;
            let mut changed = false;
            if !kept.complete && self.hear_again(song.unwrap_or(path)) {
                // The signal and the emissions kept; only the hearing again
                // (once a run: what failed fails the same until something
                // changes, a model or the next run).
                match self.heard(path, steps, (self.recogniser(), &r.voice), |_| Ok(())) {
                    Ok((transcript, glimpses)) => {
                        changed = steps.complete
                            || (!transcript.parts.is_empty() && r.transcript != transcript);
                        if !transcript.parts.is_empty() {
                            r.transcript = transcript;
                        }
                        if !glimpses.is_empty() {
                            r.glimpses = glimpses;
                        }
                    }
                    Err(e) if require_transcript && r.transcript.parts.is_empty() => return Err(e),
                    Err(_) => {}
                }
            }
            (r, changed)
        } else {
            if !self.ready() || (require_transcript && self.recogniser().is_none()) {
                return Err("Speech models unavailable".into());
            }
            let voice = steps.voice(song, path)?;
            let heard = self.heard(path, steps, (self.recogniser(), &voice), |_| Ok(()));
            let (transcript, glimpses) = if require_transcript {
                heard?
            } else {
                heard.unwrap_or_default()
            };
            let pitch = steps.pitch(&voice);
            let emissions = stages::run(&[Stage::Timing], &crate::work::song_name(path), || {
                OnGpu(Arc::clone(&self.gpu))
                    .emissions(&voice)
                    .ok_or_else(|| "GPU timing unavailable".to_string())
            })?;
            let capture = Capture {
                voice,
                pitch,
                transcript,
                glimpses,
                emissions,
            };
            (capture, true)
        };
        if let Some(song) = song {
            let _keep = held();
            // Kept whole meanwhile by another gather: that stands.
            if let Some(whole) = changed.then(|| evidence::read(song)).flatten() {
                if whole.complete {
                    self.keep_tracks(path, song, &whole.capture);
                    return Ok(whole);
                }
            }
            if let Some(why) = steps.incomplete.as_deref() {
                // Said once: the recogniser runs for it once a run.
                self.hear_again(song);
                crate::trace::note(format_args!(
                    "lyrics: {}: its voice's evidence incomplete ({why}): heard again next run",
                    path.display(),
                ));
            }
            if changed {
                if let Err(e) = evidence::save(song, &r, steps.complete) {
                    crate::trace::note(format_args!(
                        "lyrics: {}: its voice's evidence not kept: {e}",
                        path.display()
                    ));
                }
            }
            if steps.complete {
                self.keep_tracks(path, song, &r);
            }
        }
        Ok(evidence::KeptEvidence {
            capture: r,
            complete: steps.complete,
        })
    }

    /// The words of `input` (none: those heard) timed against the voice of
    /// `path`: by the aligner it times with, the edits by hand by the
    /// default aligner.
    fn decode(&self, path: &Path, input: Option<(&Lyrics, &Text)>) -> Result<Lyrics, String> {
        let mut steps = Steps::default();
        let song = self.song(path);
        let aligner = match input {
            Some((_, Text::Edited)) => aligners::default(),
            _ => self.aligner(),
        };
        let r = (self.gather(path, song.as_deref(), &mut steps, input.is_none())?).capture;
        let (source, fit) = match input {
            Some((l, Text::Found(others))) => prepare::fitting(l, &r.transcript.text, *others),
            Some((l, Text::Edited)) => (l.clone(), None),
            None => {
                if !prepare::enough_heard(&r.transcript.text) {
                    return Err(TOO_LITTLE_HEARD.into());
                }
                (transcript_lyrics(&r.transcript, asr_maker()), None)
            }
        };
        let start = Instant::now();
        let timed = aligner.align(&r.recording(), &source, fit)?;
        steps.aligned = start.elapsed();
        steps.note(path);
        Ok(timed)
    }
}

impl WordTimer for SpeechTimer {
    fn ready(&self) -> bool {
        (self.unreadable).present(MODEL_FILE, &self.models.speech_now())
    }

    fn maker(&self) -> Maker {
        self.aligner().maker()
    }

    fn time(&self, path: &Path, lyrics: &Lyrics, text: &Text) -> Result<Lyrics, String> {
        self.decode(path, Some((lyrics, text)))
    }

    fn transcribe(&self, path: &Path) -> Result<(Lyrics, Lyrics), String> {
        self.decode(path, None).map(|l| relined(&l))
    }

    fn set_aligner(&self, aligner: &'static dyn Aligner) {
        *self.aligner.lock().unwrap_or_else(|e| e.into_inner()) = aligner;
    }

    fn tell_prepared(&self, prepared: Arc<super::Prepared>) {
        *self.prepared.lock().unwrap_or_else(|e| e.into_inner()) = Some(prepared);
    }

    fn evidence(&self, path: &Path) -> Result<evidence::KeptEvidence, String> {
        let song = self.song(path);
        self.gather(path, song.as_deref(), &mut Steps::default(), false)
    }
}

/// How long a song's timing took, step by step, for the trace; with the
/// trace on, also what the separator and the recogniser did in their steps.
#[derive(Default)]
struct Steps {
    voiced: Duration,
    /// The voice was separated now (not taken from the kept stems).
    separated: bool,
    /// The separators' GPU work meanwhile (other work on them included).
    separator: Option<jodel_gpu::pace::Tally>,
    heard: Step,
    glimpsed: Step,
    /// Both recognition passes succeeded, even if they heard silence.
    complete: bool,
    /// Why they did not, where one failed (or could not run).
    incomplete: Option<String>,
    pitched: Duration,
    aligned: Duration,
}

/// A step of the recogniser's: how long it took, and (with the trace on)
/// what the recogniser did in it.
#[derive(Default)]
struct Step {
    took: Duration,
    hearing: Option<jodel_gpu::Hearing>,
}

impl Steps {
    /// The voice of `path` ([`track_voice`], from the stems kept in
    /// `stems`), its time, and where it came from.
    fn voice(&mut self, stems: Option<&Path>, path: &Path) -> Result<Vec<f32>, String> {
        let tally = jodel_gpu::GpuSeparator::tally_all;
        let before = crate::trace::on().then(tally);
        let started = Instant::now();
        let (voice, separated) = track_voice(stems, path)?;
        self.voiced = started.elapsed();
        self.separated = separated;
        self.separator = before
            .filter(|_| separated)
            .map(|before| tally().since(&before));
        Ok(voice)
    }

    /// The pitch of `voice` ([`voice_pitch`]); how long it took.
    fn pitch(&mut self, voice: &[f32]) -> Pitch {
        let started = Instant::now();
        let pitch = voice_pitch(voice);
        self.pitched = started.elapsed();
        pitch
    }

    /// What the recogniser `asr` (none: it does not set up here) hears in
    /// `voice`: its transcript, checked by `enough` before its glimpses
    /// are heard (none where they fail).
    fn listen(
        &mut self,
        asr: Option<&Kept<GpuAsr>>,
        voice: &[f32],
        enough: impl Fn(&Transcript) -> Result<(), String>,
    ) -> Result<(Transcript, Vec<Part>), String> {
        let Some(asr) = asr else {
            let why = "the speech recogniser does not set up here";
            self.incomplete = Some(why.into());
            return Err(why.into());
        };
        let heard = self.hear(asr, || asr.run(|a| a.transcribe(voice)), |s| &mut s.heard);
        let heard =
            heard.inspect_err(|e| self.incomplete = Some(format!("its transcript failed: {e}")))?;
        enough(&heard)?;
        let glimpses = self.hear(asr, || asr.run(|a| a.glimpses(voice)), |s| &mut s.glimpsed);
        self.incomplete = (glimpses.as_ref().err()).map(|e| format!("its glimpses failed: {e}"));
        self.complete = self.incomplete.is_none();
        Ok((heard, glimpses.unwrap_or_default()))
    }

    /// `f`, a step of the recogniser `asr`'s, into the step `step` picks.
    fn hear<T>(
        &mut self,
        asr: &Kept<GpuAsr>,
        f: impl FnOnce() -> T,
        step: impl FnOnce(&mut Self) -> &mut Step,
    ) -> T {
        let hearing = || asr.run(|a| a.hearing()).ok();
        let before = crate::trace::on().then(hearing).flatten();
        let started = Instant::now();
        let out = f();
        let step = step(self);
        step.took = started.elapsed();
        step.hearing = before.and_then(|b| Some(hearing()?.since(&b)));
        out
    }

    /// The trace's lines for `path`: the steps' times, what the separator
    /// did for the voice (when it separated it), and the recogniser's work
    /// in the transcript and in the glimpses.
    fn note(&self, path: &Path) {
        if !crate::trace::on() {
            return;
        }
        let s = |d: Duration| d.as_secs_f64();
        let name = crate::work::song_name(path);
        let from = if self.separated {
            "separated now"
        } else {
            "its kept stems"
        };
        crate::trace::note(format_args!(
            "lyrics: {name} timed: the voice {:.1} s ({from}), heard {:.1} s, glimpses {:.1} s, pitch {:.1} s, aligned {:.1} s",
            s(self.voiced),
            s(self.heard.took),
            s(self.glimpsed.took),
            s(self.pitched),
            s(self.aligned),
        ));
        if let Some(separator) = self.separator {
            crate::trace::note(format_args!(
                "lyrics: {name}, the separators for the voice (other work on them meanwhile included): {separator}"
            ));
        }
        for (what, step) in [
            ("the transcript", &self.heard),
            ("the glimpses", &self.glimpsed),
        ] {
            if let Some(hearing) = &step.hearing {
                crate::trace::note(format_args!(
                    "lyrics: {name}, the recogniser in {what}: {hearing}"
                ));
            }
        }
    }
}

/// The pitch of `voice` (mono at 16 kHz) as the player's melody has it
/// ([`Melody`]), which the words are settled on ([`jodel_lyrics::notes`]).
pub fn voice_pitch(voice: &[f32]) -> Pitch {
    let melody = Melody::from_pitch(&jodel_rhythm::pitch::pitch_of(voice));
    Pitch {
        cents: melody.cents,
        sure: melody.sure,
    }
}

/// What made a transcript's text: the speech recogniser setup gets
/// ([`super::models::SHIPPED`]).
pub fn asr_maker() -> Maker {
    super::models::SHIPPED.maker()
}

/// The voice of `path`, mono at 16 kHz ([`voice`]), and whether it was
/// separated now.
fn track_voice(stems: Option<&Path>, path: &Path) -> Result<(Vec<f32>, bool), String> {
    match voice(stems, path)? {
        Voice::Kept(file) => Ok((voice_16k(*file)?, false)),
        Voice::Separated(voice) => Ok((voice, true)),
    }
}
