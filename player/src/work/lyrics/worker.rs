//! The lyrics' worker: what it is asked for ([`Wanted`]), the look-up
//! thread, and where each track's answer goes from there ([`route`]): to
//! be timed, to be heard, or settled.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use jodel_lyrics::aligner::Aligner;
use jodel_lyrics::Lyrics;

use super::aligners;
use super::edits::EditsWrite;
use super::finder::Finder;
use super::shining::{prepare_shines, Shining, SHINER};
use super::store::now;
use super::timing::{queue_comparing, time_words, Job, Sinks};
use super::tracks::{NoTracks, NotPrepared, VocalTracks};
use super::web::Lrclib;
use super::{Answer, Options, WordTimer, WriteAck, FAILED_PAUSE};
use crate::core::prep::{Origin, Words};
use crate::core::SettledLyrics;
use crate::store::song::Songs;
use crate::work::{Lane as Ask, Lanes, Queue};

/// Where a track no source has lyrics for stands in this run's hearing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hearing {
    /// To be heard, or being heard: for the look-up that found none, its
    /// song's edits asked to be written so many times as it began
    /// ([`Wanted::generation`]).
    Coming(u64),
    /// Heard (a hearing that failed kept nothing, and the track stays
    /// without lyrics until the next run).
    Heard,
}

/// What the worker is asked for, and has to do.
pub(super) struct Wanted {
    /// Tracks to look up: wanted now, and to get into the cache after those
    /// (not delivered).
    looking: Lanes<PathBuf>,
    /// The tracks last wanted (a timing for another is dropped).
    pub(super) wanted: Vec<PathBuf>,
    /// Each track's place in the order last got ready ahead
    /// ([`Wanted::prepare`]), the lanes ahead taken in
    /// ([`Wanted::order_ahead`]).
    places: HashMap<PathBuf, usize>,
    /// Lyrics found, to be timed, in order: for the tracks wanted, and for
    /// those ahead.
    pub(super) timing: Lanes<ToTime>,
    /// The track being timed now, taken from [`Wanted::timing`].
    pub(super) timing_now: Option<PathBuf>,
    /// The track being looked up now (or its edits written).
    looking_now: Option<PathBuf>,
    /// Songs edited by hand, their new edits to keep (or forget), then the
    /// song timed with them ([`LyricsWorker::edited`]).
    edited: VecDeque<(PathBuf, EditsWrite)>,
    /// How many times each song's edits were asked to be written, of the
    /// songs something in flight was begun for ([`Wanted::generation`]).
    generations: HashMap<PathBuf, u64>,
    /// Songs whose look-up after a write of their edits is being timed or
    /// heard: what that answers is delivered, wanted or not (the write
    /// waits for it).
    pub(super) owed: HashSet<PathBuf>,
    /// Tracks no source has lyrics for, to be heard by the speech
    /// recogniser ([`WordTimer::transcribe`]), in order: wanted, and ahead.
    pub(super) hearing: Lanes<PathBuf>,
    /// The tracks heard this run, each once.
    pub(super) heard: HashMap<PathBuf, Hearing>,
    /// The aligners compared with the one the songs are timed by, as the
    /// settings choose ([`LyricsWorker::set_aligners`]).
    pub(super) compare: Vec<&'static dyn Aligner>,
    /// Songs' texts found and timed, to be timed by the aligners compared
    /// too, in order: after everything else.
    pub(super) comparing: VecDeque<(PathBuf, Lyrics)>,
    /// The songs compared this run (or to be), each once.
    pub(super) compared: HashSet<PathBuf>,
    /// Songs whose voice's evidence (and the vocal tracks made of it) is to
    /// be kept whole and current, by their preparation ([`Wanted::gather`]):
    /// wanted now (the inspector found one not prepared), and ahead (each
    /// song settled with its words timed, looked at once a run).
    pub(super) gathering: Lanes<PathBuf>,
    /// The songs whose evidence is (or was) looked at this run.
    pub(super) gathered: HashSet<PathBuf>,
    /// The songs the inspector asked to be prepared, waiting in
    /// [`Wanted::gathering`]'s Now lane until taken (whatever is wanted
    /// meanwhile: its answer is waited for).
    pub(super) inspected: HashSet<PathBuf>,
    /// The songs whose vocal tracks their preparation gave up on this run
    /// ([`super::timing::keep_evidence`]): tried again next run, or once
    /// they stand otherwise than they did.
    pub(super) gave_up: HashMap<PathBuf, GaveUp>,
    /// Whether anything prepares the songs' evidence (a timer: the timing
    /// thread takes [`Wanted::gathering`]).
    prepares: bool,
    /// The songs whose original singer's phrases (the shine's yardstick)
    /// are to be measured, by their preparation's thread of its own; none
    /// where nothing keeps them (no songs' folder).
    pub(super) shining: Option<Shining>,
    /// Whether LRCLIB is asked.
    pub(super) online: bool,
}

/// Why a song's preparation gave up on its vocal tracks this run, and how
/// they stood then (none: not read): the inspector says so, and asks again
/// only once they stand otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GaveUp {
    /// How they stood once it gave up.
    pub(super) at: Option<NotPrepared>,
    /// Why, in a few words.
    pub(super) why: String,
}

/// A song's words to be timed ([`Wanted::timing`]): its song, the job, and
/// its edits asked to be written so many times as the look-up that found
/// them began ([`Wanted::generation`]).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ToTime {
    /// The song.
    pub(super) path: PathBuf,
    /// Its words to time.
    pub(super) job: Job,
    /// Its generation as its look-up began.
    pub(super) generation: u64,
}

impl Wanted {
    /// Nothing asked for yet; LRCLIB asked where `online`; the songs'
    /// evidence prepared where something `prepares` it, their shine's
    /// yardsticks by `shining` where something keeps them.
    pub(super) fn new(online: bool, prepares: bool, shining: Option<Shining>) -> Wanted {
        Wanted {
            looking: Lanes::default(),
            wanted: Vec::new(),
            places: HashMap::new(),
            timing: Lanes::default(),
            timing_now: None,
            looking_now: None,
            edited: VecDeque::new(),
            generations: HashMap::new(),
            owed: HashSet::new(),
            hearing: Lanes::default(),
            heard: HashMap::new(),
            compare: Vec::new(),
            comparing: VecDeque::new(),
            compared: HashSet::new(),
            gathering: Lanes::default(),
            gathered: HashSet::new(),
            gave_up: HashMap::new(),
            inspected: HashSet::new(),
            prepares,
            shining,
            online,
        }
    }

    /// A song settled (`path`, its answer `answer`): its shine's yardstick
    /// measured for its words as settled ([`Shining::settled`], every time:
    /// words saved by hand are measured for again, wanted now before what
    /// waits ahead); and, with its words timed, its evidence looked at by
    /// its preparation, and kept whole and current where it is not
    /// ([`super::timing::keep_evidence`]), once a run; in the lane it is
    /// wanted in, after that lane's timings and hearings (the song's own
    /// timing's models, so no other model comes between). The one place
    /// preparation is asked for either from what settles.
    pub(super) fn settled(&mut self, path: &Path, answer: &Answer) {
        let wanted = self.wanted.iter().any(|p| p == path);
        if let Some(shining) = &mut self.shining {
            shining.settled(path, answer, wanted);
        }
        let timed = matches!(answer, Answer::Found { timed: Some(_), .. });
        if !timed || !self.prepares || !self.gathered.insert(path.to_owned()) {
            return;
        }
        let lane = match wanted {
            true => Ask::Now,
            false => Ask::Ahead,
        };
        self.gathering.lane(lane).push_back(path.to_owned());
    }

    /// The song at `path` found not prepared by the inspector: its
    /// evidence looked at by its preparation before what waits ahead,
    /// whether it was this run or not (once waiting).
    pub(super) fn gather_now(&mut self, path: &Path) {
        if !self.prepares {
            return;
        }
        self.gathered.insert(path.to_owned());
        self.inspected.insert(path.to_owned());
        let path = path.to_owned();
        self.gathering.hurry(&path);
        if !self.gathering.lane(Ask::Now).contains(&path) {
            self.gathering.lane(Ask::Now).push_back(path);
        }
    }
    /// Exactly `paths` wanted now ([`LyricsWorker::want`]): words waiting to
    /// be timed now for others dropped, but those owed to a write of their
    /// edits ([`Wanted::owed`]: a Revert's words timed again).
    fn want(&mut self, paths: Vec<PathBuf>) {
        let owed = &self.owed;
        (self.timing.lane(Ask::Now)).retain(|t| paths.contains(&t.path) || owed.contains(&t.path));
        // The evidence of a song no longer wanted waits ahead, after those
        // wanted (let go there too where it is not ahead either); but for
        // one the inspector asked for: its answer is waited for.
        let inspected = &self.inspected;
        let (now, gone): (VecDeque<_>, VecDeque<_>) = (self.gathering.lane(Ask::Now).drain(..))
            .partition(|p| paths.contains(p) || inspected.contains(p));
        *self.gathering.lane(Ask::Now) = now;
        self.gathering.lane(Ask::Ahead).extend(gone);
        if let Some(shining) = &mut self.shining {
            shining.want(&paths);
        }
        self.wanted = paths.clone();
        self.looking.want(paths);
    }

    /// `paths` got ready ahead ([`LyricsWorker::prepare`]), in this order
    /// ([`Wanted::places`]): words waiting to be timed ahead for others
    /// dropped, but those owed to a write.
    fn prepare(&mut self, paths: Vec<PathBuf>) {
        self.places = paths.iter().cloned().zip(0..).collect();
        let (keep, owed) = (&self.places, &self.owed);
        (self.timing.lane(Ask::Ahead))
            .retain(|t| keep.contains_key(&t.path) || owed.contains(&t.path));
        self.comparing.retain(|(p, _)| keep.contains_key(p));
        self.compared.retain(|p| keep.contains_key(p));
        // As the comparisons: a song no longer ahead let go, looked at
        // again once it is.
        self.gathering
            .lane(Ask::Ahead)
            .retain(|p| keep.contains_key(p));
        self.gathered.retain(|p| keep.contains_key(p));
        if let Some(shining) = &mut self.shining {
            shining.prepare(keep, &self.wanted);
        }
        self.looking.prepare(paths);
    }

    /// The songs waiting ahead to be timed, heard or looked at by their
    /// preparation, each lane in the order last got ready
    /// ([`Wanted::places`]: from the song held to play, or playing, round
    /// the queue), whenever their words were found; one with no place there
    /// (owed to a write) first. The timing thread puts them so before it
    /// takes the next: the queue got ready anew from a song, that song's
    /// words are timed right after the task under way (heard, where none
    /// were found, after the timings waiting: the lanes keep their turns).
    pub(super) fn order_ahead(&mut self) {
        let places = &self.places;
        let place = |path: &Path| places.get(path).copied();
        self.timing.order_ahead(|t| place(&t.path));
        self.hearing.order_ahead(|p| place(p));
        self.gathering.order_ahead(|p| place(p));
    }

    /// Whether the words found for `path` are being timed, or wait to be
    /// in either lane.
    fn timing_has(&self, path: &Path) -> bool {
        self.timing_now.as_deref() == Some(path) || self.timing.waiting().any(|t| t.path == path)
    }

    /// How many times the edits of the song at `path` were asked to be
    /// written ([`LyricsWorker::edited`]): read as work for it begins, kept
    /// with that work, and what comes of the work is taken only while it is
    /// still so, under the same lock it is taken under
    /// ([`super::timing::fenced`]). A look-up, a timing or a hearing begun
    /// before a Revert never settles the song, nor answers for it.
    pub(super) fn generation(&self, path: &Path) -> u64 {
        self.generations.get(path).copied().unwrap_or_default()
    }

    /// Each song's count let go of ([`Wanted::generations`]) where nothing
    /// in flight was begun for it: its writes waiting, its look-up, its
    /// words to be timed or being timed, its hearing. Counted from naught
    /// again, the song has no work an older count could stand for.
    fn let_go(&mut self) {
        let in_flight: HashSet<PathBuf> = (self.generations.keys())
            .filter(|p| {
                self.looking_now.as_ref() == Some(*p)
                    || self.edited.iter().any(|(e, _)| e == *p)
                    || self.timing_has(p)
                    || matches!(self.heard.get(*p), Some(Hearing::Coming(_)))
            })
            .cloned()
            .collect();
        self.generations.retain(|p, _| in_flight.contains(p));
    }
}

/// What comes of a track's answer once it is looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// Its words to be timed: first after a write of the song's edits, else
    /// last; delivered as found meanwhile but where `hold`.
    Time {
        /// After a write: timed before all else.
        first: bool,
        /// Held until timed.
        hold: bool,
    },
    /// None found anywhere: heard from the voice instead (the answer comes
    /// from there), once a run.
    Hear,
    /// Settled (told so): delivered, but where `hold`.
    Settle {
        /// Held (the song keeps the edits as applied to its times).
        hold: bool,
    },
}

/// Where `answer` goes: timed when it was found without our times and the
/// timer can run (`ready`); heard when nothing was found, the timer can run
/// and the track was not heard this run (its [`Hearing`]); else settled.
/// `write`: the song's edits written just now, each kind by its own rule:
/// edits kept are held until timed (the song keeps them as applied to its
/// times until then; nothing timing them, held still); edits forgotten
/// (Revert without the timing as detected) hold nothing, their look-up's
/// answer delivered at once, whatever it is. Either is timed first.
pub(super) fn route(
    answer: &Answer,
    ready: bool,
    write: Option<&EditsWrite>,
    heard: Option<Hearing>,
) -> Route {
    let first = write.is_some();
    let hold = matches!(write, Some(EditsWrite::Keep(_)));
    match answer {
        Answer::Found {
            lyrics,
            timed: None,
            ..
        } if ready && !lyrics.is_empty() => Route::Time { first, hold },
        Answer::NotFound if ready && heard.is_none_or(|h| h != Hearing::Heard) => Route::Hear,
        Answer::Found { timed: None, .. } => Route::Settle { hold },
        _ => Route::Settle { hold: false },
    }
}

impl Route {
    /// Whether the answer is delivered now.
    fn delivers(self) -> bool {
        matches!(
            self,
            Route::Time { hold: false, .. } | Route::Settle { hold: false }
        )
    }

    /// Whether an answer comes later, from its timing or its hearing.
    fn answers_later(self) -> bool {
        matches!(self, Route::Time { .. } | Route::Hear)
    }
}

/// Looks up lyrics in the background, one track at a time.
pub struct LyricsWorker {
    queue: Arc<Queue<Wanted>>,
    timer: Option<Arc<dyn WordTimer>>,
    /// The inspector's asks for a song's vocal tracks
    /// ([`LyricsWorker::inspect`]).
    inspecting: mpsc::Sender<(PathBuf, Reply)>,
}

/// Takes the vocal tracks the inspector asked for
/// ([`LyricsWorker::inspect`]), or why there are none.
pub type Inspected = Box<dyn FnOnce(Result<VocalTracks, NoTracks>) + Send>;

/// An inspector's ask's answer, made once: dropped unmade (the ask passed
/// over for a later one, its thread gone), it answers why.
struct Reply(Option<Inspected>);

impl Reply {
    /// Answers with `tracks`.
    fn give(mut self, tracks: Result<VocalTracks, NoTracks>) {
        if let Some(reply) = self.0.take() {
            reply(tracks);
        }
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if let Some(reply) = self.0.take() {
            reply(Err(NoTracks::Unavailable(
                "Vocal tracks not read: asked again meanwhile".into(),
            )));
        }
    }
}

impl LyricsWorker {
    /// Starts the thread; each answer goes to `deliver` with its track's
    /// path.
    pub fn new(
        options: Options,
        deliver: impl FnMut(PathBuf, Answer) + Send + 'static,
    ) -> LyricsWorker {
        let queue = Arc::new(Queue::new(Wanted::new(
            options.online,
            options.timer.is_some(),
            options.songs.is_some().then(Shining::default),
        )));
        let extras_done: Arc<super::ExtrasDone> =
            (options.extras_done.clone()).unwrap_or_else(|| Arc::new(|_, _, _| {}));
        let sinks = Arc::new(Sinks {
            deliver: Mutex::new(Box::new(deliver)),
            working: (options.working.clone()).unwrap_or_else(|| Arc::new(|_, _| {})),
            told: (options.told.clone()).unwrap_or_else(|| Arc::new(|_, _| {})),
            done: (options.done.clone()).unwrap_or_else(|| Arc::new(|_, _| {})),
            written: (options.written.clone()).unwrap_or_else(|| Arc::new(|_, _| {})),
            prepared: (options.prepared.clone()).unwrap_or_else(|| Arc::new(|_, _| {})),
            extras_done: Arc::clone(&extras_done),
        });
        let audited = (options.audited.clone()).unwrap_or_else(|| Arc::new(|_, _| {}));
        // One LRCLIB for both threads, so they keep to its spacing together.
        let lrclib = Lrclib::new(Arc::clone(&options.http), options.base.clone());
        if let Some(timer) = options.timer.clone() {
            timer.set_online(options.online);
            timer.tell_prepared(Arc::clone(&sinks.prepared));
            let (queue, sinks) = (Arc::clone(&queue), Arc::clone(&sinks));
            let songs = options.songs.clone();
            let lrclib = lrclib.clone();
            let probe = Arc::clone(&options.probe);
            thread::spawn(move || {
                // Its GPU work gives way to the window's frames.
                jodel_gpu::pace::background();
                time_words(&queue, &*timer, songs.as_ref(), &lrclib, &*probe, &sinks);
            });
        }
        if let Some(songs) = options.songs.clone() {
            let queue = Arc::clone(&queue);
            let shone = (options.shone.clone()).unwrap_or_else(|| Arc::new(|_| {}));
            let extras_done = Arc::clone(&extras_done);
            let custom_stages = options.stages.clone();
            let spawned = thread::Builder::new().name(SHINER.into()).spawn(move || {
                let stages = match custom_stages.as_deref() {
                    Some(s) => s,
                    None => crate::work::stages::Stages::global(),
                };
                prepare_shines(&queue, &songs, &*shone, &*extras_done, stages);
            });
            if let Err(e) = spawned {
                crate::trace::note(format_args!(
                    "lyrics: the shine's preparation thread not started: {e}"
                ));
            }
        }
        let kept_timer = options.timer.clone();
        let inspecting = inspector(
            options.songs.clone(),
            Arc::clone(&queue),
            super::tracks::load,
        );
        let worker = Arc::clone(&queue);
        thread::spawn(move || {
            let queue = &*worker;
            let mut finder = Finder::of(&options, lrclib);
            let ready = || options.timer.as_ref().is_some_and(|t| t.ready());
            // Tracks the web failed for, and when.
            let mut failed: HashMap<PathBuf, Instant> = HashMap::new();
            // Waits `pause` unless told to stop.
            let wait = |pause: Duration| queue.pause(pause);
            // The tracks told found from what was kept (not fetched), each
            // once a run: asked again, nothing new was found.
            let mut told_kept: HashSet<PathBuf> = HashSet::new();
            // Each track's length as its header said when it was last read.
            let mut lengths: HashMap<PathBuf, Option<f64>> = HashMap::new();
            loop {
                // A song edited (kept first), else a track wanted, else one
                // to get ready ahead; its generation read as it is taken.
                let next = queue.next(|wanted| {
                    wanted.looking_now = None;
                    wanted.let_go();
                    let (path, lane, edits) = if let Some((path, edits)) = wanted.edited.pop_front()
                    {
                        (path, Ask::Now, Some(edits))
                    } else if let Some(path) = wanted.looking.lane(Ask::Now).pop_front() {
                        (path, Ask::Now, None)
                    } else {
                        // A song whose words, found, already wait to be timed
                        // has nothing new to look up (the queue asked anew
                        // when it or the track playing changed).
                        let mut taken = None;
                        while let Some(path) = wanted.looking.lane(Ask::Ahead).pop_front() {
                            if !wanted.wanted.contains(&path) && !wanted.timing_has(&path) {
                                taken = Some(path);
                                break;
                            }
                        }
                        (taken?, Ask::Ahead, None)
                    };
                    finder.online = wanted.online;
                    wanted.looking_now = Some(path.clone());
                    let generation = wanted.generation(&path);
                    Some((path, lane, edits, generation))
                });
                let Some((path, lane, edited, generation)) = next else {
                    return;
                };
                let ahead = lane == Ask::Ahead;
                // New edits written before the song is looked up with them
                // (its length as its header said when it was last read: the
                // write waits on no reading).
                if let Some(edits) = &edited {
                    let duration = *lengths
                        .entry(path.clone())
                        .or_insert_with(|| (options.probe)(&path).and_then(|t| t.duration));
                    let song = finder.songs.as_ref().and_then(|s| s.folder(&path));
                    let told = (&*sinks, &*audited);
                    if write(queue, &path, edits, (song.as_deref(), duration), told) == Flow::Done {
                        continue;
                    }
                }
                let Some(track) = (options.probe)(&path) else {
                    if !ahead {
                        let failed = Answer::Failed("the file cannot be read".into());
                        queue.change(|w| {
                            if w.generation(&path) == generation {
                                sinks.deliver(path, failed);
                            }
                        });
                    }
                    continue;
                };
                lengths.insert(path.clone(), track.duration);
                let resting = failed
                    .get(&path)
                    .is_some_and(|at| at.elapsed() < FAILED_PAUSE);
                let mut asked = finder.clone();
                asked.online &= !resting;
                // A look-up on LRCLIB told as it begins; whether one was.
                let fetched = std::cell::Cell::new(false);
                let fetching = |on: bool| {
                    if on {
                        fetched.set(true);
                        (sinks.told)(&path, Words::Looking);
                    }
                    (sinks.working)(&path, on);
                };
                // The song's edits are timed as they are; a text found may
                // give way to a better fitting one.
                let (answer, edits, audit) = asked.lookup(&track, now(), &wait, &fetching);
                let song = finder.songs.as_ref().and_then(|s| s.folder(&path));
                if let (None, Some(saved)) = (&edited, audit) {
                    audited(&path, saved);
                }
                // What was kept of its lyrics before manifests, taken over
                // where it stands (nothing fetched nor timed again for it).
                if let Some(song) = song {
                    let text = match &answer {
                        Answer::Found { lyrics, .. } => Some((lyrics, edits)),
                        _ => None,
                    };
                    if let Err(e) = super::store::adopt(&song, text, finder.timer.as_deref()) {
                        crate::trace::note(format_args!(
                            "lyrics: {}: what was kept not taken over now: {e}",
                            path.display()
                        ));
                    }
                }
                if matches!(answer, Answer::Failed(_)) {
                    failed.insert(path.clone(), Instant::now());
                } else if !resting {
                    failed.remove(&path);
                }
                if queue.stopped() {
                    return;
                }
                // Taken only while the song's edits were not asked to be
                // written since the look-up began, under the lock that is
                // read under, told and delivered with it: a look-up of
                // edits a Revert forgot never comes after it.
                queue.change(|wanted| {
                    if wanted.generation(&path) != generation {
                        return;
                    }
                    let heard = wanted.heard.get(&path).copied();
                    let route = route(&answer, ready(), edited.as_ref(), heard);
                    // What its timing or hearing answers is owed to the
                    // write: delivered, wanted or not.
                    if edited.is_some() && route.answers_later() {
                        wanted.owed.insert(path.clone());
                    }
                    match route {
                        Route::Time { first, .. } => {
                            if let Some(job) = Job::of(edits, &answer) {
                                let timing = wanted.timing.lane(lane);
                                let to_time = ToTime {
                                    path: path.clone(),
                                    job,
                                    generation,
                                };
                                if first {
                                    timing.push_front(to_time);
                                } else {
                                    timing.push_back(to_time);
                                }
                            }
                        }
                        Route::Hear => {
                            let coming = Hearing::Coming(generation);
                            let was = wanted.heard.insert(path.clone(), coming);
                            if was.is_none() {
                                wanted.hearing.lane(lane).push_back(path.clone());
                            } else if !ahead {
                                // Wanted now: heard before the songs ahead.
                                wanted.hearing.hurry(&path);
                            }
                        }
                        Route::Settle { .. } => {
                            // A text found, timed and kept: compared after
                            // all else.
                            if let Answer::Found {
                                lyrics,
                                timed: Some(_),
                                ..
                            } = &answer
                            {
                                if !edits && edited.is_none() {
                                    queue_comparing(wanted, &path, lyrics);
                                }
                            }
                            let settled = SettledLyrics::of(&answer);
                            sinks.settled(wanted, &path, &answer, settled);
                        }
                    }
                    // Found by work now (fetched, or to be timed): told
                    // where; found to be timed from what was kept, once a
                    // run (but for new edits).
                    if let Answer::Found { lyrics, .. } = &answer {
                        let news = fetched.get()
                            || (matches!(route, Route::Time { .. })
                                && (edited.is_some() || told_kept.insert(path.clone())));
                        if news {
                            (sinks.told)(&path, Words::Found(Origin::of(&lyrics.source)));
                        }
                    }
                    if route.delivers() && !ahead {
                        sinks.deliver(path, answer);
                    }
                });
            }
        });
        LyricsWorker {
            queue,
            timer: kept_timer,
            inspecting,
        }
    }

    /// Looks up exactly `paths`, in this order (what was asked for before
    /// and not started yet is dropped): the playing track, then the next
    /// ones in the queue.
    pub fn want(&self, paths: Vec<PathBuf>) {
        self.queue.change(|wanted| wanted.want(paths));
    }

    /// Looks up `paths` ahead, in this order, after what is wanted, and
    /// times the words of what is found, into the cache only (nothing is
    /// delivered; what was asked for before and not started is dropped).
    pub fn prepare(&self, paths: Vec<PathBuf>) {
        self.queue.change(|wanted| wanted.prepare(paths));
    }

    /// Writes `write` of the song at `path`, before anything else: keeps
    /// its edits, lyrics confirmed by hand (saved or audited:
    /// [`jodel_lyrics::Timing::hand`]) and their labels, as its record,
    /// then looks the song up with them (delivered as they are); or forgets
    /// them (Revert: the record set aside, the song settled as detected,
    /// nothing looked up nor timed). What came of the write is told first
    /// ([`WriteAck`], by the write's number); a Revert without the song's
    /// timing as detected at hand looks it up after, its words timed again.
    /// Edits that take the place of others still waiting ([`carried`]); the
    /// song's words waiting to be timed, now or ahead, dropped, and nothing
    /// begun for it before (a look-up, a timing, a hearing) settles it nor
    /// answers for it ([`Wanted::generation`]).
    pub fn edited(&self, path: PathBuf, write: EditsWrite) {
        self.queue.change(|wanted| {
            let waiting = (wanted.edited.iter()).find(|(p, _)| *p == path);
            let write = carried(waiting.map(|(_, w)| w), write);
            wanted.edited.retain(|(p, _)| *p != path);
            for lane in [Ask::Now, Ask::Ahead] {
                (wanted.timing.lane(lane)).retain(|t| t.path != path);
            }
            wanted.owed.remove(&path);
            *wanted.generations.entry(path.clone()).or_default() += 1;
            wanted.edited.push_back((path, write));
        });
    }

    /// The aligners the settings choose by their versions (`chosen`,
    /// [`aligners::selected`]): the songs timed by the first from now on,
    /// their texts found timed by the others too, to compare (each song
    /// once a run, after all else).
    pub fn set_aligners(&self, chosen: &[u32]) {
        let mut all = aligners::selected(chosen);
        let first = all.remove(0);
        if let Some(timer) = &self.timer {
            timer.set_aligner(first);
        }
        self.queue.change(|wanted| {
            wanted.compare = all;
            wanted.compared.clear();
        });
    }

    /// The vocal tracks of the song at `path` for the inspector, to
    /// `reply`, as its preparation kept them ([`super::tracks::load`]: only
    /// read, never made); on the inspector's own thread, the last asked for
    /// only (one asked before and not started yet is dropped, its reply
    /// never made). A song not prepared is answered so, and its preparation
    /// asked for before what waits ahead ([`Wanted::gather`]).
    pub fn inspect(
        &self,
        path: PathBuf,
        reply: impl FnOnce(Result<VocalTracks, NoTracks>) + Send + 'static,
    ) {
        if let Err(mpsc::SendError((path, reply))) =
            self.inspecting.send((path, Reply(Some(Box::new(reply)))))
        {
            crate::trace::note(format_args!(
                "lyrics: {}: the inspector's thread is gone",
                path.display()
            ));
            reply.give(Err(NoTracks::Unavailable(
                "Vocal tracks unavailable".into(),
            )));
        }
    }

    /// The analysis of the song at `path` is kept (its stems and melody with
    /// it): its shine's yardstick prepared where its words wait for it
    /// ([`Shining::analysed`]).
    pub fn analysed(&self, path: &Path) {
        self.queue.change(|w| {
            let wanted = w.wanted.iter().any(|p| p == path);
            if let Some(shining) = &mut w.shining {
                shining.analysed(path, wanted);
            }
        });
    }

    /// How the karaoke asks for a song's shine's yardstick found not kept
    /// for the words it shows ([`crate::work::shine::ShineReader`]): those
    /// words, on the melody it shows them on, measured by its preparation, before what waits ahead
    /// ([`Shining::now`]), never by the asker.
    pub fn shine_asker(&self) -> crate::work::shine::Ask {
        let queue = Arc::clone(&self.queue);
        Arc::new(move |path: &Path, lyrics: Arc<Lyrics>, waveform| {
            if !queue.stopped() {
                queue.change(|w| {
                    if let Some(shining) = &mut w.shining {
                        shining.now(path, lyrics, waveform);
                    }
                });
            }
        })
    }

    /// Turns the LRCLIB look-ups on or off, from the next track.
    pub fn set_online(&self, online: bool) {
        self.queue.lock().online = online;
        if let Some(timer) = &self.timer {
            timer.set_online(online);
        }
    }
}

/// Why nothing prepares a song's vocal tracks where there is no timer.
pub(super) const NO_MODEL: &str = "no speech model is here";

/// The inspector's thread's name.
pub(super) const INSPECTOR: &str = "lyrics-inspector";

/// How the inspector reads a song's vocal tracks ([`super::tracks::load`]).
type Load = fn(Option<&Songs>, &Path) -> Result<VocalTracks, NoTracks>;

/// The inspector's thread ([`INSPECTOR`]): each song's vocal tracks asked
/// for, the last asked for at a time (those passed over answered so), only
/// read as their preparation kept them. It holds no timer, no model and
/// nothing of the GPU's: a song not prepared is answered so, and its
/// preparation asked of the work in `queue` ([`Wanted::gather_now`]), never
/// done here while the editor looks. Each read by `load`
/// ([`super::tracks::load`]); one that panics is answered so, and the
/// thread goes on. It ends with its worker.
fn inspector(
    songs: Option<Songs>,
    queue: Arc<Queue<Wanted>>,
    load: Load,
) -> mpsc::Sender<(PathBuf, Reply)> {
    let (inspecting, asked) = mpsc::channel::<(PathBuf, Reply)>();
    let spawned = thread::Builder::new()
        .name(INSPECTOR.into())
        .spawn(move || {
            while let Ok(mut next) = asked.recv() {
                while let Ok(later) = asked.try_recv() {
                    next = later;
                }
                let (path, reply) = next;
                let load = || load(songs.as_ref(), &path);
                let tracks = std::panic::catch_unwind(std::panic::AssertUnwindSafe(load))
                    .unwrap_or_else(|_| {
                        crate::trace::note(format_args!(
                            "lyrics: {}: reading its vocal tracks panicked",
                            path.display()
                        ));
                        Err(NoTracks::Unavailable(
                            "Vocal tracks not read: it failed".into(),
                        ))
                    });
                // Not prepared: its preparation asked for, after the reply
                // (whatever preparation keeps meanwhile is told, and read
                // again); one it gave up on this run, as it stands now, is
                // said so and not asked again.
                let mut tracks = tracks;
                let mut ask = false;
                if let Err(NoTracks::NotPrepared { why, gave_up }) = &mut tracks {
                    *gave_up = {
                        let w = queue.lock();
                        match w.prepares {
                            // Nothing here prepares it: no promise.
                            false => Some(NO_MODEL.to_owned()),
                            true => (w.gave_up.get(&path))
                                .filter(|g| g.at.as_ref().is_none_or(|at| at == why))
                                .map(|g| g.why.clone()),
                        }
                    };
                    ask = gave_up.is_none();
                    let song = path.display();
                    crate::trace::note(format_args!(
                        "lyrics: {song}: not prepared for the inspector ({why})"
                    ));
                }
                reply.give(tracks);
                if ask && !queue.stopped() {
                    queue.change(|w| w.gather_now(&path));
                }
            }
        });
    if let Err(e) = spawned {
        crate::trace::note(format_args!(
            "lyrics: the inspector's thread not started: {e}"
        ));
    }
    inspecting
}

#[cfg(test)]
impl LyricsWorker {
    /// Its work, for the tests that queue it by hand.
    pub(super) fn queue(&self) -> &Queue<Wanted> {
        &self.queue
    }
}

impl Drop for LyricsWorker {
    fn drop(&mut self) {
        self.queue.stop();
    }
}

/// What follows a write of a song's edits ([`write`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flow {
    /// Nothing more for the song.
    Done,
    /// The song looked up with what was written.
    LookUp,
}

/// Writes `edits` of the song at `path` (its folder `song`, its length
/// `duration` as last read), whole or not at all, and tells what came of it
/// first ([`WriteAck`], by the write's number; `told`'s `audited` whether
/// the record is audited now). Kept, the song is looked up with them; a
/// Revert with the song's timing as detected settles it so (the queue's
/// facts, the story's, as Edit Mode shows it) and nothing is looked up (a
/// look-up would time the words again where the timing kept is an older
/// aligner's); one without it has the song looked up, its words timed
/// again. Not written: nothing more.
fn write(
    queue: &Queue<Wanted>,
    path: &Path,
    edits: &EditsWrite,
    (song, duration): (Option<&Path>, Option<f64>),
    (sinks, audited): (&Sinks, &super::Audited),
) -> Flow {
    let result = match (song, edits) {
        (None, _) => Err(super::edits::NotKept {
            why: "no song folder available".into(),
            rescued: None,
        }),
        (Some(song), EditsWrite::Keep(work)) => {
            super::edits::keep_work(song, work, duration, now()).map(|r| Some(r.status()))
        }
        (Some(song), EditsWrite::Forget { .. }) => super::edits::forget(song, now())
            .map(|()| None)
            .map_err(|e| super::edits::NotKept {
                why: e.to_string(),
                rescued: None,
            }),
    };
    let status = match result {
        Ok(status) => status,
        Err(e) => {
            let ack = WriteAck::NotSaved {
                serial: edits.serial(),
                why: e.why,
                rescued: e.rescued,
            };
            (sinks.written)(path.to_owned(), ack);
            return Flow::Done;
        }
    };
    // The edit committed (as the record has it: saved back as they were
    // audited, audited), told even if the audio probe fails next.
    audited(path, status == Some(jodel_lyrics::Hand::Audited));
    match edits {
        EditsWrite::Keep(work) => {
            (sinks.written)(path.to_owned(), WriteAck::Kept(work.serial));
            Flow::LookUp
        }
        EditsWrite::Forget {
            serial,
            detected: Some(detected),
        } => {
            let timed = Lyrics::clone(detected);
            let answer = Answer::Found {
                lyrics: timed.clone(),
                timed: Some(timed),
                found: None,
            };
            queue.change(|w| sinks.settled(w, path, &answer, SettledLyrics::of(&answer)));
            (sinks.written)(path.to_owned(), WriteAck::Reverted(*serial));
            Flow::Done
        }
        EditsWrite::Forget {
            serial,
            detected: None,
        } => {
            (sinks.written)(path.to_owned(), WriteAck::Reverted(*serial));
            Flow::LookUp
        }
    }
}

/// `write` taking the place of the song's write still `waiting` (none
/// waiting; or a forget): a keep with the labels a keep waiting carried
/// where it carries none (never a save without labels over one with them).
fn carried(waiting: Option<&EditsWrite>, mut write: EditsWrite) -> EditsWrite {
    let labels = match waiting {
        Some(EditsWrite::Keep(w)) => w.labels.clone(),
        _ => None,
    };
    if let EditsWrite::Keep(e) = &mut write {
        if e.labels.is_none() {
            e.labels = labels;
        }
    }
    write
}

#[cfg(test)]
mod tests {
    use super::*;
    use jodel_lyrics::{Lyrics, Source};

    /// A save without labels taking the place of one still waiting carries
    /// its labels; after a forget waiting, or with labels of its own, it
    /// carries nothing; a forget stays one.
    #[test]
    fn a_save_in_place_of_one_waiting_carries_its_labels() {
        use super::super::edits::{record::Label, record::LabelKind, HandWork};
        let lyrics = Lyrics::parse_text("Some words", Source::Lrclib);
        let label = |start| Label {
            kind: LabelKind::Breath,
            start,
            end: start + 1.0,
        };
        let work = |labels: Option<Vec<Label>>| HandWork {
            lyrics: lyrics.clone(),
            labels,
            serial: 1,
        };
        let keep = |labels| EditsWrite::Keep(work(labels));
        let labels = |w: EditsWrite| match w {
            EditsWrite::Keep(w) => w.labels,
            EditsWrite::Forget { .. } => panic!("a forget"),
        };
        let forget = EditsWrite::Forget {
            serial: 2,
            detected: Some(std::sync::Arc::new(lyrics.clone())),
        };
        let waiting = keep(Some(vec![label(1.0)]));
        assert_eq!(
            labels(carried(Some(&waiting), keep(None))),
            Some(vec![label(1.0)])
        );
        assert_eq!(
            labels(carried(Some(&waiting), keep(Some(vec![])))),
            Some(vec![])
        );
        assert_eq!(
            labels(carried(Some(&forget), keep(None))),
            None,
            "after a forget"
        );
        assert_eq!(labels(carried(None, keep(None))), None);
        assert_eq!(carried(Some(&waiting), forget.clone()), forget);
    }

    /// A song's count of writes is let go of once nothing in flight was
    /// begun for it (its look-up, a write waiting, its words to be timed or
    /// being timed, its hearing); kept while something is.
    #[test]
    fn a_songs_writes_are_counted_only_while_work_for_it_is_in_flight() {
        let mut w = Wanted::new(false, true, None);
        let song = |name: &str| PathBuf::from(name);
        let job = Job::Found(Lyrics::parse_text("Some words", Source::Lrclib));
        for name in ["looked", "written", "timed", "heard", "done"] {
            w.generations.insert(song(name), 2);
        }
        w.looking_now = Some(song("looked"));
        let forget = EditsWrite::Forget {
            serial: 1,
            detected: None,
        };
        w.edited.push_back((song("written"), forget));
        w.timing.lane(Ask::Ahead).push_back(ToTime {
            path: song("timed"),
            job,
            generation: 2,
        });
        w.heard.insert(song("heard"), Hearing::Coming(2));
        w.let_go();
        for name in ["looked", "written", "timed", "heard"] {
            assert_eq!(w.generation(&song(name)), 2, "{name}");
        }
        assert!(!w.generations.contains_key(&song("done")));
        assert_eq!(w.generation(&song("done")), 0, "counted from naught");
    }

    /// A song settled with its words timed has its evidence looked at by its
    /// preparation once a run, in the lane it is wanted in (none settled
    /// untimed, none where nothing prepares it); the inspector's asks go
    /// before what waits ahead, whenever they come; a song no longer wanted
    /// waits ahead, one no longer ahead is let go and looked at again once
    /// it is.
    #[test]
    fn a_songs_evidence_is_prepared_once_a_run_but_for_the_inspectors_asks() {
        let timed = |_: &str| Answer::Found {
            lyrics: Lyrics::parse_text("Some words", Source::Lrclib),
            timed: Some(Lyrics::parse_text("Some words", Source::Lrclib)),
            found: None,
        };
        let path = |p: &str| PathBuf::from(p);
        let lane = |w: &mut Wanted, l| w.gathering.lane(l).iter().cloned().collect::<Vec<_>>();
        let mut idle = Wanted::new(false, false, None);
        idle.settled(&path("a"), &timed("a"));
        idle.gather_now(&path("a"));
        assert!(
            idle.gathering.waiting().next().is_none(),
            "nothing prepares it"
        );
        let mut w = Wanted::new(false, true, None);
        w.want(vec![path("a")]);
        w.settled(&path("a"), &timed("a"));
        w.settled(&path("b"), &timed("b"));
        w.settled(&path("c"), &Answer::NotFound);
        assert_eq!(lane(&mut w, Ask::Now), [path("a")]);
        assert_eq!(lane(&mut w, Ask::Ahead), [path("b")]);
        w.gathering.lane(Ask::Now).clear();
        w.settled(&path("a"), &timed("a"));
        assert!(lane(&mut w, Ask::Now).is_empty(), "once a run");
        // The inspector's ask: hurried from ahead, else asked now, once.
        w.gather_now(&path("b"));
        w.gather_now(&path("a"));
        w.gather_now(&path("a"));
        assert_eq!(lane(&mut w, Ask::Now), [path("b"), path("a")]);
        assert!(lane(&mut w, Ask::Ahead).is_empty());
        // Another song wanted: the inspector's asks stay, waited for.
        w.want(vec![path("c")]);
        assert_eq!(lane(&mut w, Ask::Now), [path("b"), path("a")]);
        // Once taken, they are asks like any other.
        w.inspected.clear();
        // No longer wanted: ahead; no longer ahead: let go.
        w.want(vec![path("a")]);
        assert_eq!(lane(&mut w, Ask::Now), [path("a")]);
        assert_eq!(lane(&mut w, Ask::Ahead), [path("b")]);
        w.prepare(vec![path("c")]);
        assert!(lane(&mut w, Ask::Ahead).is_empty());
        assert!(!w.gathered.contains(&path("b")));
        w.settled(&path("b"), &timed("b"));
        assert_eq!(lane(&mut w, Ask::Ahead), [path("b")], "looked at again");
    }
    /// A read of the inspector's that panics is answered (why), and the
    /// inspector goes on answering; a song not prepared has its preparation
    /// asked for, before what waits ahead.
    #[test]
    fn the_inspector_answers_a_read_that_panicked_and_goes_on() {
        use super::super::evidence::Standing;
        let missing = || NoTracks::NotPrepared {
            why: NotPrepared::Evidence(Standing::Missing),
            gave_up: None,
        };
        fn panics(_: Option<&Songs>, path: &Path) -> Result<VocalTracks, NoTracks> {
            match path.to_str() {
                Some("panics") => panic!("a read that panics"),
                Some("incomplete") => Err(NoTracks::NotPrepared {
                    why: NotPrepared::Evidence(Standing::Incomplete),
                    gave_up: None,
                }),
                _ => Err(NoTracks::NotPrepared {
                    why: NotPrepared::Evidence(Standing::Missing),
                    gave_up: None,
                }),
            }
        }
        let queue = Arc::new(Queue::new(Wanted::new(false, true, None)));
        let inspecting = inspector(None, Arc::clone(&queue), panics);
        let ask = |path: &str| {
            let (tx, rx) = mpsc::channel();
            let reply = Reply(Some(Box::new(move |r| {
                let _ = tx.send(r);
            })));
            inspecting.send((PathBuf::from(path), reply)).unwrap();
            rx.recv_timeout(Duration::from_secs(10)).unwrap()
        };
        for _ in 0..2 {
            let failed = Err(NoTracks::Unavailable(
                "Vocal tracks not read: it failed".into(),
            ));
            assert_eq!(ask("panics"), failed);
        }
        // Given up on this run as it stands: said, nothing asked; given up
        // on as it stood otherwise: asked again.
        let incomplete = NotPrepared::Evidence(Standing::Incomplete);
        let gave_up = |at: NotPrepared| GaveUp {
            at: Some(at),
            why: "a pass of the recogniser failed".into(),
        };
        let gave = gave_up(NotPrepared::TracksNotMade);
        queue.lock().gave_up.insert(PathBuf::from("song"), gave);
        assert_eq!(ask("song"), Err(missing()));
        let gave = gave_up(incomplete.clone());
        queue
            .lock()
            .gave_up
            .insert(PathBuf::from("incomplete"), gave);
        let said = NoTracks::NotPrepared {
            why: incomplete,
            gave_up: Some("a pass of the recogniser failed".into()),
        };
        assert_eq!(ask("incomplete"), Err(said));
        // Nothing prepares here: said so, never promised.
        let idle = Arc::new(Queue::new(Wanted::new(false, false, None)));
        let inspecting_idle = inspector(None, Arc::clone(&idle), panics);
        let (tx, rx) = mpsc::channel();
        let reply = Reply(Some(Box::new(move |r| {
            let _ = tx.send(r);
        })));
        inspecting_idle
            .send((PathBuf::from("song"), reply))
            .unwrap();
        let no_model = NoTracks::NotPrepared {
            why: NotPrepared::Evidence(Standing::Missing),
            gave_up: Some(NO_MODEL.into()),
        };
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(no_model)
        );
        assert!(idle.lock().gathering.waiting().next().is_none());
        // Asked for after the reply: waited for here, by the reply's time.
        let begun = std::time::Instant::now();
        while queue.lock().gathering.waiting().count() == 0 {
            assert!(begun.elapsed() < Duration::from_secs(10));
            thread::sleep(Duration::from_millis(5));
        }
        let waiting: Vec<_> = queue.lock().gathering.waiting().cloned().collect();
        assert_eq!(waiting, [PathBuf::from("song")]);
    }

    /// Words to be timed owed to a write of their edits stay when another
    /// song is wanted or got ready instead; any other's are dropped.
    #[test]
    fn words_owed_to_a_write_are_timed_whatever_is_wanted() {
        let mut w = Wanted::new(false, true, None);
        let job = || Job::Found(Lyrics::parse_text("Some words", Source::Lrclib));
        let to_time = |name: &str| ToTime {
            path: PathBuf::from(name),
            job: job(),
            generation: 0,
        };
        for lane in [Ask::Now, Ask::Ahead] {
            w.timing.lane(lane).push_back(to_time("reverted"));
            w.timing.lane(lane).push_back(to_time("other"));
        }
        w.owed.insert(PathBuf::from("reverted"));
        w.want(vec![PathBuf::from("next")]);
        w.prepare(vec![PathBuf::from("after")]);
        for lane in [Ask::Now, Ask::Ahead] {
            let left: Vec<_> = w.timing.lane(lane).iter().map(|t| t.path.clone()).collect();
            assert_eq!(left, [PathBuf::from("reverted")], "{lane:?}");
        }
    }

    /// The queue got ready anew from its last song (held to play): the
    /// songs waiting ahead to be timed, heard or looked at go in the new
    /// order, that song first, those found after the ask too; one owed to
    /// a write before them all.
    #[test]
    fn the_songs_waiting_ahead_follow_the_order_got_ready() {
        let mut w = Wanted::new(false, true, None);
        let song = |name: &str| PathBuf::from(name);
        let to_time = |name: &str| ToTime {
            path: song(name),
            job: Job::Found(Lyrics::parse_text("Some words", Source::Lrclib)),
            generation: 0,
        };
        w.prepare(["a", "b", "c", "d"].map(song).into());
        for name in ["a", "b", "d"] {
            w.timing.lane(Ask::Ahead).push_back(to_time(name));
        }
        w.timing.lane(Ask::Ahead).push_back(to_time("reverted"));
        w.owed.insert(song("reverted"));
        w.hearing.lane(Ask::Ahead).extend(["a", "d"].map(song));
        w.gathering.lane(Ask::Ahead).extend(["b", "d"].map(song));
        w.prepare(["d", "a", "b", "c"].map(song).into());
        // Found after the ask, last in its lane as the look-up puts it.
        w.timing.lane(Ask::Ahead).push_back(to_time("c"));
        w.order_ahead();
        let timing: Vec<_> = (w.timing.lane(Ask::Ahead).iter())
            .map(|t| t.path.clone())
            .collect();
        assert_eq!(timing, ["reverted", "d", "a", "b", "c"].map(song));
        let lane = |lanes: &mut Lanes<PathBuf>| lanes.lane(Ask::Ahead).clone();
        assert_eq!(lane(&mut w.hearing), ["d", "a"].map(song));
        assert_eq!(lane(&mut w.gathering), ["d", "b"].map(song));
    }

    /// Each write of a song's edits routes its look-up's answer by its own
    /// rule: edits kept are timed first and held until then (nothing timing
    /// them: held still); edits forgotten are timed first, nothing held.
    #[test]
    fn an_answer_is_timed_heard_or_settled() {
        let text = Lyrics::parse_text("Some words", Source::Lrclib);
        let found = |timed: Option<Lyrics>| Answer::Found {
            lyrics: text.clone(),
            timed,
            found: None,
        };
        let keep = EditsWrite::Keep(super::super::edits::HandWork {
            lyrics: text.clone(),
            labels: None,
            serial: 1,
        });
        let forget = EditsWrite::Forget {
            serial: 2,
            detected: None,
        };
        let (keep, forget) = (Some(&keep), Some(&forget));
        let untimed = found(None);
        // Found without our times: timed when the timer can, first after a
        // write; held after edits kept, else delivered meanwhile.
        let time = |first, hold| Route::Time { first, hold };
        assert_eq!(route(&untimed, true, None, None), time(false, false));
        assert_eq!(route(&untimed, true, keep, None), time(true, true));
        assert_eq!(route(&untimed, true, forget, None), time(true, false));
        assert!(time(false, false).delivers() && time(true, false).delivers());
        assert!(!time(true, true).delivers());
        // Nothing times them: settled, edits just kept held; forgotten,
        // delivered.
        let settle = |hold| Route::Settle { hold };
        assert_eq!(route(&untimed, false, None, None), settle(false));
        assert_eq!(route(&untimed, false, keep, None), settle(true));
        assert_eq!(route(&untimed, false, forget, None), settle(false));
        assert!(!settle(true).delivers());
        // Nothing to time: settled.
        let empty = Answer::Found {
            lyrics: Lyrics::parse_text("", Source::Lrclib),
            timed: None,
            found: None,
        };
        assert_eq!(route(&empty, true, None, None), settle(false));
        let timed = found(Some(text.clone()));
        assert_eq!(route(&timed, true, keep, None), settle(false));
        // None found: heard, once a run; nothing to time it, delivered.
        assert_eq!(route(&Answer::NotFound, true, None, None), Route::Hear);
        let coming = Some(Hearing::Coming(0));
        assert_eq!(route(&Answer::NotFound, true, forget, coming), Route::Hear);
        let heard = Some(Hearing::Heard);
        assert_eq!(route(&Answer::NotFound, true, None, heard), settle(false));
        assert_eq!(route(&Answer::NotFound, false, forget, None), settle(false));
        assert!(!Route::Hear.delivers() && Route::Hear.answers_later());
        let failed = Answer::Failed("no".into());
        assert_eq!(route(&failed, true, forget, None), settle(false));
        assert_eq!(
            route(&Answer::Instrumental, true, None, None),
            settle(false)
        );
    }
}
