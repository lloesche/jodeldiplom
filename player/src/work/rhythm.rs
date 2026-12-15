//! Beats and tempo of the tracks being played: the analysis in the
//! background, and a cache of its results on disk.
//!
//! A file is decoded as it is stored, mixed to mono, resampled to the
//! analysis rate and given to [`jodel_rhythm::Analyzer`]; the same mono, at
//! 44.1 kHz (its first [`KEY_SECONDS`]), tells the key
//! ([`jodel_rhythm::key`]). With stems (a
//! [`RhythmRecipe`] asking for them, and a GPU), the same decode also goes
//! as stereo at 44.1 kHz through the separator on the GPU
//! ([`jodel_gpu::GpuSeparator`]), chunk by chunk, and the cues listen to the
//! stems; their loudness as the karaoke plays them is measured as they come
//! and kept beside them before they are told ([`crate::work::loudness`]: a
//! song whose stems were kept without it owes it alone, read from them,
//! nothing analysed again). One [`RhythmWorker`] thread analyses the files it is asked for,
//! in the order asked, and answers with [`Action::Rhythm`]; it first looks
//! for the GPU, if it is told how ([`GpuLookup`]), and says what it found
//! ([`Action::Gpu`]). Results are kept
//! in each song's folder ([`crate::store::song`]), a small text file with
//! its waveform beside it ([`kept`]), under [`jodel_rhythm::VERSION`] and
//! the recipe ([`cache_key`]), so a changed file (another folder), a
//! changed analysis or another recipe is analysed afresh. The loading
//! thread finds a song's folder by the index only; a song the index does
//! not know is found by the analysing thread, which reads its file once,
//! for its key and, where its folder has no analysis, to decode it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use jodel_dsp::FULL_SCALE;
use jodel_gpu::GpuSeparator;
use jodel_playback::{Input, Resampler, Source, StereoFeed};
use jodel_rhythm::parts::Parts;
use jodel_rhythm::stems::{PartsBuilder, Separator, Splitter};
use jodel_rhythm::waveform::{Lane, LaneBuilder, Melody, Waveform};
use jodel_rhythm::{Analysis, Analyzer, Evidence, Method, SAMPLE_RATE};

use crate::core::{Action, Facts, Heard, Job, RhythmFacts, RhythmRecipe, Rhythmed};
use crate::store::song::Songs;
use crate::work::outbox::Outbox;
use crate::work::stages::{self, Stage};
use crate::work::{Lane as Ask, Lanes, Queue};

mod report;
pub use report::{describe, recent, remember, Timings, RECENT_KEPT};
mod feeding;
mod kept;
mod owed;
#[cfg(test)]
mod tests_pieces;
pub use kept::{
    adopt, cache_key, from_text, kept, load, ready, store, stored, stored_now, to_text, waveform,
};
pub(crate) use kept::{beats_text, parse_beats};

/// The seconds of a track the key is found from (a long mix is not held
/// whole: ten minutes is about 100 MB).
pub const KEY_SECONDS: usize = 600;

/// What was heard in a file.
pub struct Listened {
    /// The evidence for the analysis.
    pub evidence: Evidence,
    /// Why the stems could not be used, when they were asked for and there
    /// was a GPU (the cues then come from the fast split).
    pub stems_failed: Option<String>,
    /// The mix's waveform, and the stems' when they were separated.
    pub waveform: Waveform,
    /// How long each part took.
    pub timings: Timings,
    /// The key it is in, where it could be told.
    pub key: Option<jodel_rhythm::key::Key>,
}

impl Listened {
    /// The analysis: the beat decided, the key found.
    pub fn analysis(&self) -> Analysis {
        Analysis {
            key: self.key,
            ..self.evidence.conclude()
        }
    }
}

/// Decodes `path` and analyses it by `recipe`.
pub fn analyze_file(path: &Path, recipe: &RhythmRecipe) -> Result<Analysis, String> {
    listen_file(path, recipe).map(|l| l.analysis())
}

/// The separator to use for `recipe`: the GPU's, when stems are asked for
/// and there is one; on a background thread its own, apart from the stems
/// of the track playing.
fn separator(recipe: &RhythmRecipe) -> Option<&'static GpuSeparator> {
    recipe.stems.then(GpuSeparator::background).flatten()
}

/// The key the tags name, where one does (`INITIALKEY`, ID3's `TKEY`, or
/// `KEY`) in a spelling [`jodel_rhythm::key::Key::from_tag`] reads.
pub fn key_tag(tags: &jodel_playback::Tags) -> Option<jodel_rhythm::key::Key> {
    ["INITIALKEY", "TKEY", "KEY"]
        .iter()
        .find_map(|name| tags.get(name).and_then(jodel_rhythm::key::Key::from_tag))
}

/// The vocals stem as it is separated, mono at the pitch network's rate
/// (the blocks come in order, each sample once), for its melody.
struct VoiceFeed {
    resampler: Resampler,
    mono: Vec<f64>,
    out: Vec<f64>,
    voice: Vec<f32>,
}

impl VoiceFeed {
    fn new() -> VoiceFeed {
        VoiceFeed {
            resampler: Resampler::new(jodel_playback::stems::RATE, jodel_rhythm::pitch::RATE, 1),
            mono: Vec::new(),
            out: Vec::new(),
            voice: Vec::new(),
        }
    }

    fn take(&mut self, b: &jodel_rhythm::stems::StemBlock) {
        let [l, r] = b.stems[jodel_playback::stems::Stem::Vocals];
        self.mono.clear();
        self.mono.extend(
            l.iter()
                .zip(r)
                .map(|(a, c)| (f64::from(*a) + f64::from(*c)) / 2.0),
        );
        self.out.clear();
        self.resampler.process_f64(&self.mono, &mut self.out);
        self.voice.extend(self.out.iter().map(|&v| v as f32));
    }

    /// The voice's melody ([`jodel_rhythm::pitch`]), once every block is in.
    fn melody(mut self) -> Option<Melody> {
        self.out.clear();
        self.resampler.finish_f64(&mut self.out);
        self.voice.extend(self.out.iter().map(|&v| v as f32));
        (!self.voice.is_empty()).then(|| Melody::of_voice(&self.voice))
    }
}

/// Seconds of stereo the stems may fall behind the decoding: enough for
/// most tracks whole, so the GPU and the network work side by side; a
/// longer track's decoding waits (about 100 MB at most).
const STEMS_BEHIND: usize = 300;

/// What the analysis's stems thread is sent: a second of stereo, or that
/// the file was decoded whole.
enum Fed {
    Stereo(Vec<f32>, Vec<f32>),
    End,
}

/// What the stems thread gives once the whole file came: the parts, the
/// voice's melody, and how long the separation took.
type Separated = Result<(Parts, Option<Melody>, Duration), String>;

/// The analysis's stems thread ([`Feeding::start`]) as it is fed: its
/// stereo sent, and its end told once the file was decoded whole
/// ([`Feeding::end`]). Dropped before that (an early return: an error, the
/// job cut), the thread is told to stop (what it was sent and has not
/// separated yet left alone) and joined there: no stems file kept, nothing
/// told, no GPU work past the job's turn.
struct Feeding {
    tx: Option<SyncSender<Fed>>,
    worker: Option<JoinHandle<Separated>>,
    stop: Arc<AtomicBool>,
}

impl Feeding {
    /// The stems thread started: `gpu` separates what it is sent, under
    /// the calling thread's cut (a background thread where that is one),
    /// each chunk told to `report` with the stems' waveforms so far (the
    /// song `lane_frames` long in the waveform's frames) and measured for
    /// the loudness the karaoke plays ([`crate::work::loudness::Feed`]);
    /// once the whole file came, the stems are kept by `writer` (none: not
    /// kept), then their loudness beside them, and told.
    /// At each second it takes, it stops where its job was cut
    /// ([`jodel_gpu::pace::checkpoint`]), or where it was told to.
    fn start(
        gpu: &'static GpuSeparator,
        mut writer: Option<crate::store::stems::Keeping>,
        (report, lane_frames): (Option<Report>, Option<usize>),
    ) -> Feeding {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Fed>(STEMS_BEHIND);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let background = jodel_gpu::pace::is_background();
        let cut = jodel_gpu::pace::Cut::current();
        let worker = thread::spawn(move || -> Separated {
            if background {
                jodel_gpu::pace::background();
            }
            let _here = cut.as_ref().map(jodel_gpu::pace::Cut::here);
            let began = Instant::now();
            let mut splitter = Splitter::overlapped(gpu.for_job());
            let mut parts = PartsBuilder::new();
            let mut voice = VoiceFeed::new();
            // Only stems kept have their loudness kept.
            let mut loudness = writer.is_some().then(crate::work::loudness::Feed::new);
            let mut take = |b: &jodel_rhythm::stems::StemBlock| {
                parts.take(b);
                voice.take(b);
                if let Some(feed) = loudness.as_mut() {
                    feed.take(&b.stems);
                }
                if let Some(w) = writer.as_mut() {
                    if w.push(b.stems).is_err() {
                        writer = None;
                    }
                }
                // Each chunk: the stems' waveforms so far, as they are.
                if let (Some(report), Some(frames)) = (&report, lane_frames) {
                    let so_far = crate::core::prep::Separating::of(parts.lanes(), frames);
                    report(Heard::Separating(Arc::new(so_far)));
                }
            };
            // Kept and told only once the whole file came: an analysis that
            // ended before (an error, its job cut) keeps nothing.
            loop {
                jodel_gpu::pace::checkpoint()?;
                if stopped.load(Ordering::Acquire) {
                    return Err("told to stop".into());
                }
                match rx.recv() {
                    Ok(Fed::Stereo(left, right)) => splitter.push(&left, &right, &mut take)?,
                    Ok(Fed::End) => break,
                    Err(_) => return Err("fed no more".into()),
                }
            }
            splitter.finish(&mut take)?;
            if let Some(w) = writer {
                let song = w.song();
                // The loudness made of the stems as kept: once they are.
                if let (Ok(()), Some(song), Some(feed)) = (w.finish(), song, loudness) {
                    feed.keep(&song);
                }
            }
            if let Some(report) = &report {
                report(Heard::Stems);
            }
            Ok((parts.finish(), voice.melody(), began.elapsed()))
        });
        Feeding {
            tx: Some(tx),
            worker: Some(worker),
            stop,
        }
    }

    /// A second of stereo for it (none where it stopped: it says why when
    /// joined).
    fn send(&self, left: Vec<f32>, right: Vec<f32>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Fed::Stereo(left, right));
        }
    }

    /// The file was decoded whole: told so; the thread, to be joined.
    fn end(mut self) -> Option<JoinHandle<Separated>> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Fed::End);
        }
        self.worker.take()
    }
}

impl Drop for Feeding {
    /// Dropped before its end ([`Feeding::end`] takes the thread first):
    /// the thread told to stop and joined. After its end, nothing: the
    /// thread separates what it was sent, up to the end told.
    fn drop(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        self.stop.store(true, Ordering::Release);
        self.tx.take();
        let _ = worker.join();
    }
}

/// Decodes `path` and gathers what `recipe` hears in it, before the
/// analysis decides on the beat.
pub fn listen_file(path: &Path, recipe: &RhythmRecipe) -> Result<Listened, String> {
    listen_keeping(path, recipe, None)
}

/// [`listen_file`], and with stems separated, their audio kept in the
/// stems file `keep` ([`crate::store::stems`]), so they are never separated
/// again.
pub fn listen_keeping(
    path: &Path,
    recipe: &RhythmRecipe,
    keep: Option<PathBuf>,
) -> Result<Listened, String> {
    listen_reporting(path, recipe, keep, None, Input::default())
}

/// Told of each part of an analysis as it is done ([`Heard`]).
pub type Report = Arc<dyn Fn(Heard) + Send + Sync>;

/// [`listen_keeping`], the file read from `input`, telling `report` of the
/// key once the file is decoded, of the stems so far as each chunk is
/// separated (where the file says how long it is) and once all are.
///
/// A recipe with work on the GPU is heard as one job of the GPU's stages
/// ([`stages::run`]): the separator's ([`Stage::Stems`]) for its stems,
/// the beat network's ([`Stage::Beats`]) for its network. The whole of it
/// is the one job: the separator is fed as the file decodes and the
/// network runs on what is decoded, so the GPU is at work from the first
/// second decoded to the last.
pub fn listen_reporting(
    path: &Path,
    recipe: &RhythmRecipe,
    keep: Option<PathBuf>,
    report: Option<Report>,
    input: Input,
) -> Result<Listened, String> {
    let stems = recipe.stems.then_some(Stage::Stems);
    let network = recipe
        .methods
        .contains(&Method::Network)
        .then_some(Stage::Beats);
    let needs: Vec<Stage> = stems.into_iter().chain(network).collect();
    if needs.is_empty() {
        return listen_now(path, recipe, keep, report, input);
    }
    let name = crate::work::song_name(path);
    // A song the index did not know has its bytes in `input` while this
    // waits for its turn on the GPU: one song's at most, the one this
    // worker is at.
    stages::run(&needs, &name, || {
        listen_now(path, recipe, keep.clone(), report.clone(), input.clone())
    })
}

/// The background separator and the beat network, registered for their
/// stages ([`Stage::Stems`], [`Stage::Beats`]) once.
pub(crate) fn register_networks() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        stages::register(Stage::Stems, GpuSeparator::background_resident());
        stages::register(Stage::Beats, jodel_gpu::GpuNetwork::shared_resident());
    });
}

/// [`listen_reporting`], now.
fn listen_now(
    path: &Path,
    recipe: &RhythmRecipe,
    keep: Option<PathBuf>,
    report: Option<Report>,
    input: Input,
) -> Result<Listened, String> {
    let started = Instant::now();
    let mut source = Source::open_input(path, input).map_err(|e| e.to_string())?;
    let (rate, channels, tagged, frames) = {
        let info = source.info();
        (
            info.rate,
            usize::from(info.channels).max(1),
            key_tag(&info.tags),
            info.frames,
        )
    };
    // The song's length in the waveform's frames, for the stems so far.
    let lane_frames =
        frames.map(|f| (f as f64 * jodel_rhythm::waveform::FPS / f64::from(rate)) as usize);
    let mut resampler = (rate != SAMPLE_RATE).then(|| Resampler::new(rate, SAMPLE_RATE, 1));
    // The same mono at the key's rate, its first KEY_SECONDS.
    let key_rate = jodel_rhythm::key::RATE;
    let mut to_key = (rate != key_rate).then(|| Resampler::new(rate, key_rate, 1));
    // A key in the tags is taken as it is, and none heard.
    let key_most = if tagged.is_some() {
        0
    } else {
        KEY_SECONDS * key_rate as usize
    };
    let mut for_key: Vec<f32> = Vec::new();
    let mut key_out = Vec::new();
    let mut analyzer = Analyzer::with_methods(&recipe.methods);
    // The beat network on the GPU (required when Method::Network is enabled),
    // set up only for a recipe that runs it.
    let network = if recipe.methods.contains(&Method::Network) {
        let net = jodel_gpu::GpuNetwork::shared()
            .ok_or_else(|| "the beat network requires a GPU".to_owned())?;
        // Under the job's cut, on whatever thread the analysis runs it.
        analyzer.run_network_on(net.for_job());
        Some(net)
    } else {
        None
    };
    let network_before = network.map(|n| (n, n.tally()));
    let mut mix = LaneBuilder::new(SAMPLE_RATE);
    // The stems kept for the song where they stand (its folder: where they
    // are kept): read, never separated again.
    let kept = (keep.as_deref().filter(|_| recipe.stems))
        .and_then(Path::parent)
        .and_then(|song| crate::store::stems::standing(song).ok().flatten());
    // Else the stems in a thread of their own, fed a second of stereo at a
    // time, so the GPU works while the file decodes and the network runs.
    let gpu = kept.is_none().then(|| separator(recipe)).flatten();
    let separator_name = gpu.map(|g| g.name());
    let stems_before = gpu.map(|g| (g, g.tally()));
    let stems = gpu.map(|gpu| {
        // The stems' audio into their file as they come (a file that cannot
        // be written is left out: they are separated live then); what
        // wants them meanwhile waits for it.
        let writer = keep
            .as_deref()
            .and_then(|to| crate::store::stems::Keeping::create(to, path, rate, &gpu.name()));
        let feeding = Feeding::start(gpu, writer, (report.clone(), lane_frames));
        (StereoFeed::new(rate), feeding)
    });
    let (mut feed, feeding) = match kept {
        Some(file) => {
            // Their loudness measured on the way where it is owed.
            let song = (keep.as_deref().and_then(Path::parent))
                .filter(|song| matches!(crate::work::loudness::standing(song), Ok(None)))
                .map(Path::to_path_buf);
            let told = (report.clone(), lane_frames);
            (None, Some(Feeding::kept(file, song, told)))
        }
        None => stems.unzip(),
    };
    let mut put = |left, right| {
        if let Some(feeding) = &feeding {
            feeding.send(left, right);
        }
    };
    let (mut block, mut mono, mut out, mut samples) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let scale = 1.0 / (FULL_SCALE * channels as f64);
    loop {
        // Stopped for the song sung (a stems' submission refused): at once,
        // not decoded on for nothing.
        jodel_gpu::pace::checkpoint()?;
        block.clear();
        let frames = source
            .read_unquantized(&mut block)
            .map_err(|e| e.to_string())?;
        if frames == 0 {
            break;
        }
        if let Some(feed) = feed.as_mut() {
            feed.push(&block, channels, &mut put);
        }
        mono.clear();
        mono.extend(
            block
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f64>() * scale),
        );
        if for_key.len() < key_most {
            let at_key = match to_key.as_mut() {
                Some(r) => {
                    key_out.clear();
                    r.process_f64(&mono, &mut key_out);
                    &key_out
                }
                None => &mono,
            };
            let room = key_most - for_key.len();
            for_key.extend(at_key.iter().take(room).map(|&s| s as f32));
        }
        let ready = match resampler.as_mut() {
            Some(r) => {
                out.clear();
                r.process_f64(&mono, &mut out);
                &out
            }
            None => &mono,
        };
        samples.clear();
        samples.extend(ready.iter().map(|&s| s as f32));
        mix.push(&samples);
        analyzer.push(&samples);
    }
    if let Some(r) = resampler.as_mut() {
        out.clear();
        r.finish_f64(&mut out);
        samples.clear();
        samples.extend(out.iter().map(|&s| s as f32));
        mix.push(&samples);
        analyzer.push(&samples);
    }
    if let Some(feed) = feed {
        feed.finish(&mut put);
    }
    let stems_worker = feeding.and_then(Feeding::end);
    if let Some(r) = to_key.as_mut().filter(|_| for_key.len() < key_most) {
        key_out.clear();
        r.finish_f64(&mut key_out);
        let room = key_most - for_key.len();
        for_key.extend(key_out.iter().take(room).map(|&s| s as f32));
    }
    let key = tagged.or_else(|| jodel_rhythm::key::key_of(&for_key));
    drop(for_key);
    if let Some(report) = &report {
        report(Heard::Key(key));
    }
    let decode = started.elapsed();
    let listening = Instant::now();
    let failed = Mutex::new(None);
    let lanes: Mutex<Option<[Lane; 4]>> = Mutex::new(None);
    let melody: Mutex<Option<Melody>> = Mutex::new(None);
    let stems_times: Mutex<(Option<Duration>, Option<Duration>)> = Mutex::new((None, None));
    let evidence = analyzer.listen_with(|| {
        let worker = stems_worker?;
        let waiting = Instant::now();
        let joined = worker.join();
        let waited = waiting.elapsed();
        match joined {
            Ok(Ok((mut parts, heard, took))) => {
                *stems_times.lock().unwrap_or_else(|e| e.into_inner()) = (Some(took), Some(waited));
                *lanes.lock().unwrap_or_else(|e| e.into_inner()) = parts.lanes.take();
                *melody.lock().unwrap_or_else(|e| e.into_inner()) = heard;
                Some(parts)
            }
            Ok(Err(e)) => {
                *failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                None
            }
            Err(_) => {
                *failed.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some("the stems stopped".into());
                None
            }
        }
    })?;
    let listen = listening.elapsed();
    let (stems_took, stems_waited) = stems_times.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(Listened {
        evidence,
        stems_failed: failed.into_inner().unwrap_or_else(|e| e.into_inner()),
        waveform: Waveform {
            mix: mix.finish(),
            stems: lanes.into_inner().unwrap_or_else(|e| e.into_inner()),
            melody: melody.into_inner().unwrap_or_else(|e| e.into_inner()),
        },
        timings: Timings {
            decode,
            separator: separator_name,
            stems: stems_took,
            stems_waited,
            stems_gpu: stems_took
                .and(stems_before)
                .map(|(g, before)| g.tally().since(&before)),
            listen,
            network_gpu: network_before.map(|(n, before)| n.tally().since(&before)),
        },
        key,
    })
}

/// What the worker is asked for, in two steps: each file first looked for
/// in the cache ([`load`]), then the files not there analysed. Both in two
/// lanes: wanted now by `recipe`, and to get into the cache ahead by
/// `ahead_recipe` (with a cache only). A file found missing for an earlier
/// ask ([`Lanes::asked`]) is not analysed.
struct Wanted {
    load: Lanes<PathBuf>,
    analyse: Lanes<PathBuf>,
    recipe: RhythmRecipe,
    ahead_recipe: Option<RhythmRecipe>,
}

impl Wanted {
    /// The recipe the files of `lane` are asked by.
    fn recipe(&self, lane: Ask) -> Option<RhythmRecipe> {
        match lane {
            Ask::Now => Some(self.recipe.clone()),
            Ask::Ahead => self.ahead_recipe.clone(),
        }
    }
}

/// How the GPU is looked for: its name, or why there is none (the real
/// one: [`jodel_gpu::gpu_name`]).
pub type GpuLookup = fn() -> Result<String, String>;

/// Analyses files in the background, one at a time, and answers from the
/// cache at once.
///
/// Two threads: one takes what is wanted from the cache (and says which
/// files to get ready are there already), so a file analysed before never
/// waits behind an analysis under way; the other analyses the rest, the
/// files wanted first.
pub struct RhythmWorker {
    queue: Arc<Queue<Wanted>>,
}

impl RhythmWorker {
    /// Starts the threads; the analysing one first looks for the GPU by
    /// `gpu` (answered with [`Action::Gpu`]; none: not looked for, nothing
    /// told). Results go to `outbox` as [`Action::Rhythm`] and are kept in
    /// the songs' folders `cache` (if any), with a song's grid fixed by
    /// hand from there; each file whose analysis is in the cache (or
    /// failed) is told with [`Action::Ready`].
    pub fn new(outbox: Outbox, cache: Option<Songs>, gpu: Option<GpuLookup>) -> RhythmWorker {
        RhythmWorker::with_looks(outbox, cache, gpu, None)
    }

    /// Like [`RhythmWorker::new`], additionally preparing theme look strengths
    /// in the background using user-kept looks from `looks_dir`.
    pub fn with_looks(
        outbox: Outbox,
        cache: Option<Songs>,
        gpu: Option<GpuLookup>,
        looks_dir: Option<PathBuf>,
    ) -> RhythmWorker {
        register_networks();
        let queue = Arc::new(Queue::new(Wanted {
            load: Lanes::default(),
            analyse: Lanes::default(),
            recipe: RhythmRecipe::default(),
            ahead_recipe: None,
        }));
        {
            let (queue, outbox) = (Arc::clone(&queue), outbox.clone());
            let cache = cache.clone();
            thread::spawn(move || {
                load_wanted(&queue, &outbox, cache.as_ref());
            });
        }
        let worker = Arc::clone(&queue);
        thread::spawn(move || {
            // Its GPU work gives way to the window's frames.
            jodel_gpu::pace::background();
            // Only the GPU's name for now: the separator is set up when
            // stems are first used.
            if let Some(lookup) = gpu {
                if let Ok(name) = lookup() {
                    if !outbox.send(Action::Gpu(name)) {
                        return;
                    }
                }
            }
            analyse_wanted(&worker, &outbox, cache.as_ref(), looks_dir.as_deref());
        });
        RhythmWorker { queue }
    }

    /// Answers exactly `paths`, in this order, by `recipe` from now on: at
    /// once those in the cache, then the others as they are analysed (what
    /// was asked for before and not started yet is dropped).
    pub fn want(&self, paths: Vec<PathBuf>, recipe: RhythmRecipe) {
        self.queue.change(|wanted| {
            wanted.load.want(paths);
            wanted.analyse.want([]);
            wanted.recipe = recipe;
        });
    }

    /// Gets `paths` into the cache by `recipe`, in this order, after what
    /// is wanted (what was asked for before and not started is dropped);
    /// nothing without a cache or a recipe. Each is answered with
    /// [`Action::Working`] while it is analysed and [`Action::Ready`] once
    /// it is in the cache (at once for those there already), not with its
    /// analysis.
    pub fn prepare(&self, paths: Vec<PathBuf>, recipe: Option<RhythmRecipe>) {
        self.queue.change(|wanted| {
            wanted.load.prepare(paths);
            wanted.analyse.prepare([]);
            wanted.ahead_recipe = recipe;
        });
    }
}

/// Tells the app that the analysis of `path` is in the cache (or failed):
/// nothing is left to do for it; with what it found (`analysis`), for the
/// queue's icons, and before it its stems' rough outlines where its
/// stems are kept in its folder `song` (read, else made once and kept:
/// [`crate::work::outlines`]). False when the app is gone.
fn tell_ready(
    path: &Path,
    analysis: Option<&Analysis>,
    song: Option<&Path>,
    outbox: &Outbox,
) -> bool {
    let stems = song.filter(|_| analysis.is_some_and(|a| a.stems));
    if let Some(outlines) = stems.and_then(crate::work::outlines::of) {
        let part = Heard::Outlines(Arc::new(outlines));
        if !outbox.send(Action::Heard {
            path: path.to_owned(),
            part,
        }) {
            return false;
        }
    }
    outbox.send(Action::Ready {
        path: path.to_owned(),
        job: Job::Rhythm,
        facts: analysis.map(|a| Facts::Rhythm(RhythmFacts::of(a))),
    })
}

/// A track's analysis as the app takes it: with its grid fixed by hand
/// (in its folder `song`) where there is one, and any precomputed look
/// strengths cheaply loaded from disk (never probing audio or running
/// shaders on the fast cache-loading thread).
fn rhythmed(analysis: Analysis, waveform: Waveform, song: Option<&Path>) -> Arc<Rhythmed> {
    let found = Rhythmed::new(analysis, Some(waveform));
    let fixed = song.and_then(crate::store::grids::load);
    let found = match fixed {
        Some(grid) => found.with_grid(&grid),
        None => found,
    };
    let strengths = song.map_or_else(
        crate::work::look_strengths::LookStrengths::default,
        crate::work::look_strengths::load,
    );
    Arc::new(found.with_look_strengths(Arc::new(strengths)))
}

/// Ensures precomputed theme look strengths exist for `song`, applying any
/// hand-fixed grid first so the `curves_hash` matches what playback uses.
fn prepare_look_strengths(
    song: &Path,
    path: &Path,
    analysis: &Analysis,
    waveform: Option<&Waveform>,
    looks_dir: Option<&Path>,
) {
    let looks = crate::work::look_strengths::theme_looks(looks_dir);
    if looks.is_empty() {
        return;
    }
    let adjusted = crate::store::grids::load(song).map(|grid| grid.apply(analysis));
    let analysis = adjusted.as_ref().unwrap_or(analysis);
    let _ = crate::work::look_strengths::prepare(song, path, analysis, waveform, &looks);
}

/// Recovers whole orphaned stems in `song` ([`adopt`]); an error where it
/// cannot be read now.
fn take_over(song: &Path) -> std::io::Result<()> {
    adopt(song).inspect_err(|e| {
        crate::trace::note(format_args!(
            "beats: {}: what was kept not taken over now: {e}",
            song.display()
        ));
    })
}

/// The loading thread's loop: each file wanted from the cache, at once
/// (one not there goes to be analysed), and each file to get ready looked
/// for there (one not there goes to be analysed ahead).
fn load_wanted(queue: &Queue<Wanted>, outbox: &Outbox, cache: Option<&Songs>) {
    let next = |wanted: &mut Wanted| {
        let (path, lane) = wanted.load.pop()?;
        Some((path, lane, wanted.recipe(lane), wanted.load.asked(lane)))
    };
    while let Some((path, lane, recipe, asked)) = queue.next(next) {
        let Some(recipe) = recipe else {
            continue;
        };
        // Not there (and not asked anew since): analysed.
        let to_analyse = |path: PathBuf| {
            queue.change(|wanted| {
                if wanted.load.asked(lane) == asked {
                    wanted.analyse.lane(lane).push_back(path);
                }
            });
        };
        // Its folder as the index knows it (a song not known yet is read
        // for its key by the analysing thread, not here).
        let song = cache.and_then(|songs| Some(songs.folder_of(songs.lookup(&path)?)));
        let song = song.as_deref();
        // What was kept before manifests taken over; what is not read now
        // is not analysed now either.
        let read = song.map(|s| take_over(s).and_then(|()| kept(s, &recipe)));
        if let Some(Err(why)) = &read {
            let not_now = Err(format!("its analysis could not be read now: {why}"));
            if lane == Ask::Now && !outbox.send(Action::Rhythm(path.clone(), recipe, not_now)) {
                return;
            }
            continue;
        }
        let read = read.and_then(Result::ok).flatten();
        if lane == Ask::Now {
            if let Some((analysis, waveform)) = read {
                // Ready once its stems and their loudness are kept too
                // (else getting it ready ahead separates them, or measures
                // the loudness of those kept).
                let whole = song.map_or(!recipe.stems, |s| ready(s, &recipe).unwrap_or(false));
                let facts = analysis.clone();
                let found = rhythmed(analysis, waveform, song);
                if !outbox.send(Action::Rhythm(path.clone(), recipe, Ok(found)))
                    || (whole && !tell_ready(&path, Some(&facts), song, outbox))
                {
                    return;
                }
                continue;
            }
            to_analyse(path);
        } else if let Some(analysis) = song.and_then(|s| stored(s, &recipe)) {
            if !tell_ready(&path, Some(&analysis), song, outbox) {
                return;
            }
        } else if cache.is_some() {
            // Not kept, or kept but not read (damaged): analysed again.
            to_analyse(path);
        }
    }
}

/// Outcome of [`analyse`]: the analysis result and whether the caller should
/// emit [`Action::Ready`] after preparing look strengths.
struct Analysed {
    result: Result<(Analysis, Waveform), String>,
    tell_ready: bool,
}

/// Analyses `path` by `recipe`, read from `input`, and keeps it in its
/// folder `song` (if any) of the songs' folders `cache`, saying on
/// `outbox` that it is at work on it meanwhile. Returns `None` when the app
/// is gone.
fn analyse(
    (path, input): (&Path, Input),
    recipe: &RhythmRecipe,
    outbox: &Outbox,
    cache: Option<&Songs>,
    song: Option<&Path>,
) -> Option<Analysed> {
    let working = |on: bool| {
        outbox.send(Action::Working {
            path: path.to_owned(),
            job: Job::Rhythm,
            on,
        })
    };
    if !working(true) {
        return None;
    }
    let started = Instant::now();
    // With stems: those kept read where they stand (never separated again),
    // else separated and kept, in the song's folder. Their manifest not read
    // now: not analysed now (nothing separated again for that).
    let stems = song.filter(|_| recipe.stems);
    if let Some(Err(e)) = stems.map(crate::store::stems::standing) {
        let why = format!("its stems could not be read now: {e}");
        return working(false).then_some(Analysed {
            result: Err(why),
            tell_ready: false,
        });
    }
    let keep = stems.map(|s| crate::store::mover::current(&crate::store::stems::writing(s)));
    let report: Report = {
        let (outbox, path) = (outbox.clone(), path.to_owned());
        Arc::new(move |part| {
            outbox.send(Action::Heard {
                path: path.clone(),
                part,
            });
        })
    };
    // Only the stems' loudness owed ([`owed`]): measured alone, nothing
    // analysed nor separated again; not measured now, not ready (owed
    // still), the analysis as it is.
    if let Some((song, found)) = stems.and_then(|s| Some((s, owed::only_loudness(s, recipe)?))) {
        drop(input);
        let measured = owed::measure(song, &report);
        return working(false).then_some(Analysed {
            result: Ok(found),
            tell_ready: measured,
        });
    }
    let result = match listen_reporting(path, recipe, keep, Some(report), input) {
        Ok(listened) => {
            if let Some(e) = &listened.stems_failed {
                let name = crate::work::song_name(path);
                let note = format!("Stems failed for {name} ({e}): the mix's cues used");
                if !outbox.send(Action::Failed(note)) {
                    return None;
                }
            }
            let deciding = Instant::now();
            let analysis = listened.analysis();
            let decide = deciding.elapsed();
            let at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let entry = describe(
                at,
                path,
                recipe,
                &listened,
                &analysis,
                decide,
                started.elapsed(),
            );
            crate::trace::note(format_args!("beats: {}", entry.replace('\n', "; ")));
            if let Some(song) = song {
                let _ = store(song, &analysis, &listened.waveform);
            }
            if let Some(songs) = cache {
                let _ = remember(songs.dir(), &entry);
            }
            let beats = crate::core::prep::BeatsFound::of(&analysis, &listened.waveform.mix);
            if !outbox.send(Action::Heard {
                path: path.to_owned(),
                part: Heard::Beats(Arc::new(beats)),
            }) {
                return None;
            }
            if let Some(songs) = cache.filter(|_| recipe.stems) {
                crate::store::stems::prune(songs.dir(), crate::store::stems::BUDGET);
            }
            Ok((analysis, listened.waveform))
        }
        Err(e) => Err(e),
    };
    // In the cache now (or it failed): ready, as far as it goes.
    working(false).then_some(Analysed {
        result,
        tell_ready: true,
    })
}

/// The analysing thread's loop: the next file wanted that the cache did
/// not have (it may have since), else one to get ready ahead (with a
/// cache only).
fn analyse_wanted(
    queue: &Queue<Wanted>,
    outbox: &Outbox,
    cache: Option<&Songs>,
    looks_dir: Option<&Path>,
) {
    let next = |wanted: &mut Wanted| {
        if let Some(path) = wanted.analyse.lane(Ask::Now).pop_front() {
            return Some((path, wanted.recipe.clone(), Ask::Now));
        }
        let recipe = wanted.ahead_recipe.clone().filter(|_| cache.is_some())?;
        let path = wanted.analyse.lane(Ask::Ahead).pop_front()?;
        Some((path, recipe, Ask::Ahead))
    };
    while let Some((path, recipe, lane)) = queue.next(next) {
        // Its folder: a song the index does not know is read here, once,
        // its bytes the decoding's below (`input`, dropped with it: at once
        // where its folder has the analysis, as a song moved or renamed's).
        let found = cache.and_then(|songs| songs.find_for_work(&path));
        let (song, input) = found.unzip();
        let (song, input) = (song.as_deref(), input.unwrap_or_default());
        // What was kept before manifests taken over; what is not read now
        // is not analysed now either (nothing separated again for that).
        if let Some(Err(why)) = song.map(|s| take_over(s).and_then(|()| stored_now(s, &recipe))) {
            drop(input);
            let not_now = Err(format!("its analysis could not be read now: {why}"));
            if !outbox.send(Action::Rhythm(path, recipe, not_now)) {
                return;
            }
            continue;
        }
        let outcome = if lane == Ask::Ahead {
            // Kept and read; else (not kept, or damaged) analysed again.
            match song.and_then(|s| stored(s, &recipe)) {
                Some(analysis) => {
                    drop(input);
                    if let Some(s) = song {
                        let wave = waveform(s).ok().flatten();
                        prepare_look_strengths(s, &path, &analysis, wave.as_ref(), looks_dir);
                    }
                    tell_ready(&path, Some(&analysis), song, outbox).then_some(None)
                }
                None => match analyse((&path, input), &recipe, outbox, cache, song) {
                    None => None,
                    Some(Analysed {
                        result: res,
                        tell_ready: should_tell,
                    }) => {
                        if let (Some(s), Ok((a, w))) = (song, &res) {
                            prepare_look_strengths(s, &path, a, Some(w), looks_dir);
                        }
                        let analysis = res.as_ref().ok().map(|(a, _)| a);
                        (!should_tell || tell_ready(&path, analysis, song, outbox)).then_some(None)
                    }
                },
            }
        } else {
            match song.and_then(|s| load(s, &recipe)) {
                Some(found) => {
                    drop(input);
                    if let Some(s) = song {
                        prepare_look_strengths(s, &path, &found.0, Some(&found.1), looks_dir);
                    }
                    // Ready once its stems and their loudness are kept too
                    // (getting it ready ahead sees to them).
                    let whole = song.is_some_and(|s| ready(s, &recipe).unwrap_or(false));
                    (!whole || tell_ready(&path, Some(&found.0), song, outbox))
                        .then_some(Some(Ok(found)))
                }
                None => match analyse((&path, input), &recipe, outbox, cache, song) {
                    None => None,
                    Some(Analysed {
                        result: res,
                        tell_ready: should_tell,
                    }) => {
                        if let (Some(s), Ok((a, w))) = (song, &res) {
                            prepare_look_strengths(s, &path, a, Some(w), looks_dir);
                        }
                        let analysis = res.as_ref().ok().map(|(a, _)| a);
                        (!should_tell || tell_ready(&path, analysis, song, outbox))
                            .then_some(Some(res))
                    }
                },
            }
        };
        let result = match outcome {
            // The app is gone.
            None => return,
            Some(None) => continue,
            Some(Some(result)) => result,
        };
        let result = result.map(|(analysis, waveform)| rhythmed(analysis, waveform, song));
        if !outbox.send(Action::Rhythm(path, recipe, result)) {
            return;
        }
    }
}

/// Both threads told to stop: each ends once it waits again (the analysing
/// one after the file it is at). Not joined: an analysis under way would
/// hold up the player's end.
impl Drop for RhythmWorker {
    fn drop(&mut self) {
        self.queue.stop();
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: tracks that change under their analysis"
)]
mod tests {
    use std::fs;

    use super::*;

    /// The stems thread told the feed's end separates on up to it (behind
    /// the decoder as it mostly is): the end never tells it to stop. Dropped
    /// before its end (an early return), the feed tells it to.
    #[test]
    fn the_feed_s_end_lets_the_stems_finish_and_only_a_drop_stops_them() {
        let feeding = |stop: &Arc<AtomicBool>| {
            let (tx, _rx) = std::sync::mpsc::sync_channel::<Fed>(STEMS_BEHIND);
            let worker = thread::spawn(|| -> Separated { Err("a stand-in".into()) });
            (
                Feeding {
                    tx: Some(tx),
                    worker: Some(worker),
                    stop: Arc::clone(stop),
                },
                _rx,
            )
        };
        let stop = Arc::new(AtomicBool::new(false));
        let (fed, _rx) = feeding(&stop);
        let worker = fed.end().expect("its thread");
        assert!(!stop.load(Ordering::Acquire), "the end: not told to stop");
        let _ = worker.join();
        let stop = Arc::new(AtomicBool::new(false));
        drop(feeding(&stop));
        assert!(stop.load(Ordering::Acquire), "dropped early: told to stop");
    }

    #[test]
    fn the_last_three_analyses_are_kept_newest_first() {
        let dir = jodel_testkit::TempDir::new("recent-test");
        assert!(recent(&dir).is_empty());
        for i in 1..=4 {
            remember(&dir, &format!("at {i}\ntrack: {i}.flac (3:00)\n")).unwrap();
        }
        let kept = recent(&dir);
        assert_eq!(kept.len(), RECENT_KEPT);
        assert_eq!(kept[0], "at 4\ntrack: 4.flac (3:00)");
        assert_eq!(kept[2], "at 2\ntrack: 2.flac (3:00)");
        // As --diag prints them: the time as how long ago.
        let lines = crate::diag::recent_lines(&kept, 3_604);
        assert_eq!(lines[0], "1 h ago");
        assert_eq!(lines[1], "track: 4.flac (3:00)");
        assert_eq!(lines[2], "");
        assert_eq!(
            crate::diag::recent_lines(&[], 0),
            vec!["none yet (analyses taken from the cache are not counted)".to_owned()]
        );
    }

    /// A 16-bit mono WAV of `seconds` of clicks at 120 BPM.
    fn clicks_wav(path: &Path, seconds: usize) {
        let rate = 44_100usize;
        let n = rate * seconds;
        let samples: Vec<i16> = (0..n)
            .map(|i| if i % (rate / 2) < 200 { 12_000 } else { 0 })
            .collect();
        fs::write(path, jodel_dsp::wav::pcm16(rate as u32, 1, &samples)).unwrap();
    }

    /// An analysis cut for the song sung in the middle of its stems (as the
    /// first chunk is told) keeps no stems file and tells no stems: its
    /// stems thread stops at its next second, the rest it was sent left
    /// alone (on the playing separator too, which no cut refuses). Skipped
    /// (with a note) where there is no usable GPU.
    #[test]
    fn a_cut_analysis_keeps_no_stems_and_tells_none() {
        if GpuSeparator::background().is_none() {
            jodel_testkit::needs::no_gpu("no separator set up");
            return;
        }
        let dir = jodel_testkit::TempDir::new("rhythm-cut");
        let song = dir.join("song.wav");
        clicks_wav(&song, 30);
        let keep = dir.join("stems");
        fs::create_dir_all(&keep).unwrap();
        let recipe = RhythmRecipe {
            methods: vec![Method::Flux],
            stems: true,
        };
        let cut = jodel_gpu::pace::Cut::default();
        let stems_told = Arc::new(AtomicBool::new(false));
        let report: Report = {
            let (told, cut) = (Arc::clone(&stems_told), cut.clone());
            Arc::new(move |heard| match heard {
                Heard::Separating(_) => cut.ask(),
                Heard::Stems => told.store(true, Ordering::SeqCst),
                _ => {}
            })
        };
        {
            let _here = cut.here();
            let _ = listen_now(
                &song,
                &recipe,
                Some(keep.clone()),
                Some(report),
                Input::default(),
            );
        }
        assert!(cut.refused(), "cut in the middle");
        assert!(!stems_told.load(Ordering::SeqCst), "no stems told");
        let files = walkdir(&keep);
        assert!(files.is_empty(), "{files:?}");
    }

    /// Every file under `dir`.
    fn walkdir(dir: &Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                found.extend(walkdir(&path));
            } else {
                found.push(path);
            }
        }
        found
    }

    /// A file in the cache is answered at once, even while another is
    /// being analysed; one to get ready that is in the cache is ready at
    /// once, and one analysed ahead is ready when its analysis is kept.
    #[test]
    fn the_cache_answers_while_an_analysis_is_under_way() {
        let dir = jodel_testkit::TempDir::new("rhythm-loader");
        let cache = dir.join("cache");
        let recipe = RhythmRecipe {
            methods: vec![Method::Flux],
            stems: false,
        };
        // A: analysed before.
        let a = dir.join("a.wav");
        fs::write(&a, b"kept").unwrap();
        let analysis = Analysis {
            beats: vec![0.5, 1.0, 1.5],
            methods: vec![Method::Flux],
            ..Analysis::default()
        };
        let wave = Waveform {
            mix: Lane {
                peak: vec![1, 2],
                rms: vec![0, 1],
            },
            stems: None,
            melody: None,
        };
        // Known to the index (as a song read before is).
        let cache = Songs::open(cache);
        let song = cache.folder(&a).unwrap();
        store(&song, &analysis, &wave).unwrap();
        // B: long, analysed ahead.
        let b = dir.join("b.wav");
        clicks_wav(&b, 240);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = RhythmWorker::new(
            Outbox::new(tx, Arc::new(|| {})),
            Some(cache.clone()),
            Some(|| Ok("Test GPU".into())),
        );
        worker.prepare(vec![b.clone()], Some(recipe.clone()));
        let wait = Duration::from_secs(120);
        let next = || loop {
            match rx.recv_timeout(wait).unwrap() {
                Action::Gpu(_) => continue,
                other => return other,
            }
        };
        assert!(
            matches!(next(), Action::Working { ref path, on: true, .. } if *path == b),
            "B's analysis starts"
        );
        worker.want(vec![a.clone()], recipe.clone());
        let mut seen = Vec::new();
        loop {
            match next() {
                Action::Rhythm(path, _, Ok(found)) => {
                    assert_eq!(path, a);
                    assert_eq!(found.analysis.beats, analysis.beats);
                    seen.push("A answered");
                }
                Action::Ready { path, .. } if path == a => seen.push("A ready"),
                // B's parts as they are done.
                Action::Heard { path, .. } if path == b => {}
                Action::Working {
                    path, on: false, ..
                } if path == b => {
                    seen.push("B done");
                    break;
                }
                other => panic!("{other:?}"),
            }
            if seen.len() == 2 {
                break;
            }
        }
        assert_eq!(seen, ["A answered", "A ready"], "A came before B was done");
        // Getting A ready: it is there already.
        worker.prepare(vec![a.clone(), b.clone()], Some(recipe.clone()));
        let mut ready = Vec::new();
        while ready.len() < 2 {
            match next() {
                Action::Ready { path, .. } => ready.push(path),
                Action::Working { .. } | Action::Heard { .. } => {}
                other => panic!("{other:?}"),
            }
        }
        // B was analysed ahead (and kept) meanwhile, or is now: both ready.
        assert!(ready.contains(&a) && ready.contains(&b), "{ready:?}");
        drop(worker);
    }

    /// A song the index does not know is read once, for its key, and
    /// analysed from those same bytes (here the file is gone right after
    /// that read), its analysis kept in its folder.
    #[test]
    fn a_song_is_read_once_for_its_key_and_its_analysis() {
        let dir = jodel_testkit::TempDir::new("rhythm-once");
        let songs = Songs::open(dir.join("songs"));
        songs.after_read(|path| fs::remove_file(path).unwrap());
        let song = dir.join("clicks.wav");
        clicks_wav(&song, 20);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = RhythmWorker::new(Outbox::new(tx, Arc::new(|| {})), Some(songs.clone()), None);
        let recipe = RhythmRecipe {
            methods: vec![Method::Flux],
            stems: false,
        };
        worker.want(vec![song.clone()], recipe.clone());
        loop {
            match rx.recv_timeout(Duration::from_secs(120)).unwrap() {
                Action::Rhythm(_, _, Err(e)) => panic!("not analysed: {e}"),
                Action::Rhythm(..) => break,
                _ => {}
            }
        }
        assert!(!song.exists(), "gone after it was read");
        let [(_, key)] = songs.known()[..] else {
            panic!("one song known");
        };
        assert!(stored(&songs.folder_of(key), &recipe).is_some());
    }

    /// Dropped while both its threads wait, the worker ends them both:
    /// what they share goes once neither holds it.
    #[test]
    fn dropping_the_worker_ends_both_threads() {
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = RhythmWorker::new(
            Outbox::new(tx, Arc::new(|| {})),
            None,
            Some(|| Ok("Test GPU".into())),
        );
        // The analysing thread has told the GPU's name: it waits for work.
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(60)),
            Ok(Action::Gpu(_))
        ));
        let shared = Arc::downgrade(&worker.queue);
        drop(worker);
        let started = Instant::now();
        while shared.strong_count() > 0 {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "a thread still waits"
            );
            thread::sleep(Duration::from_millis(5));
        }
        drop(rx);
    }
}
