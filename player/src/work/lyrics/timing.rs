//! The timing thread: the words of the texts found without our times
//! timed, in order ([`time_words`]), and the songs no source has words for
//! heard from their voice instead ([`hear`]); each kept in the cache and
//! sent on for a track still wanted ([`Sinks::settle`]). After all else,
//! the texts found timed by the aligners compared too ([`compare`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jodel_lyrics::aligner::Aligner;
use jodel_lyrics::prepare::{Others, Text};
use jodel_lyrics::{Found, Lyrics, Source};

use super::edits;
use super::evidence;
use super::store::{self, now};
use super::tracks::{self, NotPrepared};
use super::versions;
use super::web::Lrclib;
use super::worker::GaveUp;
use super::worker::{Hearing, ToTime, Wanted};
use super::{Answer, Done, Probe, Told, WordTimer, Working, TOO_LITTLE_HEARD};
use crate::core::prep::{Origin, Preview, Words};
use crate::core::{LyricsFacts, SettledLyrics};
use crate::store::song::Songs;
use crate::work::status::{Extra, Extras};
use crate::work::{Lane, Queue};

/// A song's words to time: a text found, or one edited by hand.
#[derive(Clone, Debug, PartialEq)]
pub enum Job {
    /// Found by a source: when it does not fit what is sung, one of
    /// LRCLIB's others may be timed in its place ([`Text::Found`]).
    Found(Lyrics),
    /// The song's edits by hand: timed as they are ([`Text::Edited`]).
    Edited {
        /// The edits.
        edits: Lyrics,
        /// The text as found they were made from, as the look-up's answer
        /// had it (delivered with them; none: not at hand).
        found: Option<Box<Lyrics>>,
    },
}

impl Job {
    /// The text.
    fn text(&self) -> &Lyrics {
        match self {
            Job::Found(text) | Job::Edited { edits: text, .. } => text,
        }
    }

    /// What times `answer`'s words: its text, as the song's `edited` by
    /// hand (with the text as found they were made from, from the answer),
    /// or as found; none for an answer of no text.
    pub(super) fn of(edited: bool, answer: &Answer) -> Option<Job> {
        let Answer::Found { lyrics, found, .. } = answer else {
            return None;
        };
        Some(match edited {
            true => Job::Edited {
                edits: lyrics.clone(),
                found: found.clone(),
            },
            false => Job::Found(lyrics.clone()),
        })
    }

    /// The text as found of `lyrics`, the job's text as the song has it
    /// from now on: they themselves for a text found, the one the edits
    /// were made from for edits (none where it is not at hand).
    fn found(&self, lyrics: &Lyrics) -> Option<Box<Lyrics>> {
        match self {
            Job::Found(_) => Some(Box::new(lyrics.clone())),
            Job::Edited { found, .. } => found.clone(),
        }
    }

    /// Its timing as kept in the song's folder `song`, where it is, and
    /// whether it stands for `timer` ([`store::timing`]); an error where it
    /// cannot be read now.
    fn cached(
        &self,
        song: &Path,
        timer: &dyn WordTimer,
    ) -> std::io::Result<Option<(Lyrics, bool)>> {
        let edited = matches!(self, Job::Edited { .. });
        store::timing(song, self.text(), edited, Some(timer))
    }

    /// Its words timed by `timer` against the voice of `path`; `others`
    /// the song's other texts, for a text found.
    fn time(&self, timer: &dyn WordTimer, path: &Path, others: &Others) -> Result<Lyrics, String> {
        match self {
            Job::Found(text) => timer.time(path, text, &Text::Found(others)),
            Job::Edited { edits, .. } => timer.time(path, edits, &Text::Edited),
        }
    }

    /// The text the song has from now on, timed as `timed`, kept with that
    /// timing in the song's folder `song`. Another text
    /// chosen as its fit says ([`jodel_lyrics::Fit::swapped`]) is the
    /// song's from now on; not one that fits and was timed with the
    /// repeats heard put in ([`jodel_lyrics::prepare::text`]): it stays as
    /// found, and the repeats are put in again, as heard then, whenever it
    /// is timed. With its text as found, taken as the job is used up: the
    /// edits' from the look-up, a text found's itself ([`Job::found`]).
    fn store(self, song: Option<&Path>, timed: &Lyrics) -> (Lyrics, Option<Box<Lyrics>>) {
        match self {
            Job::Edited { edits, found } => {
                if let Some(song) = song {
                    let _ = store::store_edited(song, &edits, timed);
                }
                (edits, found)
            }
            Job::Found(text) => {
                let swapped = timed.timing.fit.is_some_and(|f| f.swapped);
                let text = if swapped {
                    let mut text = timed.clone();
                    text.drop_times();
                    text
                } else {
                    text
                };
                if let Some(song) = song {
                    if swapped {
                        let _ = store::store_text(song, &text);
                    }
                    let _ = store::store_timed(song, &text, timed);
                }
                let found = Some(Box::new(text.clone()));
                (text, found)
            }
        }
    }
}

/// Where the worker's threads send what comes of their work.
pub(super) struct Sinks {
    /// Each answer, with its track's path.
    pub(super) deliver: Mutex<Box<Deliver>>,
    /// Told when work on a file starts and ends.
    pub(super) working: Arc<Working>,
    /// Told of each step of a file's work.
    pub(super) told: Arc<Told>,
    /// Told when a file's lyrics are settled.
    pub(super) done: Arc<Done>,
    /// Told what came of a write of a song's edits.
    pub(super) written: Arc<super::Written>,
    /// Told that a song's vocal tracks are kept, whole and current.
    pub(super) prepared: Arc<super::Prepared>,
    /// Told when background extra work clears or gives up on extras (U2).
    pub(super) extras_done: Arc<super::ExtrasDone>,
}

/// Takes each answer, with its track's path.
pub(super) type Deliver = dyn FnMut(PathBuf, Answer) + Send;

impl Sinks {
    /// `answer` for `path` sent on.
    pub(super) fn deliver(&self, path: PathBuf, answer: Answer) {
        (self.deliver.lock().unwrap_or_else(|e| e.into_inner()))(path, answer);
    }

    /// `path` settled as `how` (told so), and `answer` delivered when the
    /// track is still wanted or the answer is owed to a write of its edits
    /// ([`Wanted::owed`]), in `w` (the work, locked); neither where its
    /// edits were asked to be written since its work began (`generation`:
    /// [`fenced`]).
    fn settle(
        &self,
        w: &mut Wanted,
        (path, generation): (PathBuf, u64),
        answer: Answer,
        how: LyricsFacts,
    ) {
        fenced(w, &path, generation, |w| {
            self.settle_now(w, path.clone(), answer, how)
        });
    }

    /// [`Sinks::settle`], inside its fence.
    fn settle_now(&self, w: &mut Wanted, path: PathBuf, answer: Answer, how: LyricsFacts) {
        let settled = SettledLyrics {
            how,
            ..SettledLyrics::of(&answer)
        };
        self.settled(w, &path, &answer, settled);
        let owed = w.owed.remove(&path);
        if owed || w.wanted.contains(&path) {
            self.deliver(path, answer);
        }
    }
    /// `path` settled as `settled` (told so), its answer `answer`, in `w`
    /// (the work, locked): a song settled with its words timed has its
    /// evidence prepared ([`Wanted::settled`]). Every answer settled goes by
    /// here (a timing that failed settles no answer: the text stays as it
    /// came).
    pub(super) fn settled(
        &self,
        w: &mut Wanted,
        path: &Path,
        answer: &Answer,
        settled: SettledLyrics,
    ) {
        (self.done)(path, settled);
        w.settled(path, answer);
    }
}

/// `then` done where the edits of the song at `path` were not asked to be
/// written since its work began (`generation`, [`Wanted::generation`]
/// then): what came of the work still stands. Under the lock `w` is held
/// by, so a write asked meanwhile comes after all `then` tells.
pub(super) fn fenced(w: &mut Wanted, path: &Path, generation: u64, then: impl FnOnce(&mut Wanted)) {
    if w.generation(path) == generation {
        then(w);
    }
}

/// Queues comparisons of the text `text` found for `path`, timed and
/// settled: once a run, where the settings compare aligners
/// ([`Wanted::compare`]); after all else, never a condition for anything.
pub(super) fn queue_comparing(w: &mut Wanted, path: &Path, text: &Lyrics) {
    if w.compare.is_empty() || !w.compared.insert(path.to_owned()) {
        return;
    }
    w.comparing.push_back((path.to_owned(), text.clone()));
}

/// What the timing thread does next.
enum Task {
    /// A song's words timed.
    Time(Box<ToTime>),
    /// A song heard.
    Hear(PathBuf),
    /// A song's evidence kept whole and current, asked for in this lane.
    Gather(PathBuf, Lane),
    /// A song's text timed by the aligners compared.
    Compare(PathBuf, Box<Lyrics>),
}
/// The timing thread: takes the lyrics found without our times, in order,
/// times them (a text from LRCLIB that does not fit the song swapped for
/// one of its others that does: [`jodel_lyrics::prepare::fitting`]), keeps
/// them in the cache and sends them on (for a track still wanted).
pub(super) fn time_words(
    queue: &Queue<Wanted>,
    timer: &dyn WordTimer,
    songs: Option<&Songs>,
    lrclib: &Lrclib,
    probe: &Probe,
    sinks: &Sinks,
) {
    let (working, told) = (&*sinks.working, &*sinks.told);
    loop {
        let next = queue.next(|w| {
            w.timing_now = None;
            w.order_ahead();
            for lane in [Lane::Now, Lane::Ahead] {
                if let Some(to_time) = w.timing.lane(lane).pop_front() {
                    w.timing_now = Some(to_time.path.clone());
                    return Some(Task::Time(Box::new(to_time)));
                }
                if let Some(path) = w.hearing.lane(lane).pop_front() {
                    return Some(Task::Hear(path));
                }
                if let Some(path) = w.gathering.lane(lane).pop_front() {
                    w.inspected.remove(&path);
                    return Some(Task::Gather(path, lane));
                }
            }
            let (path, text) = w.comparing.pop_front()?;
            Some(Task::Compare(path, Box::new(text)))
        });
        let ToTime {
            path,
            job,
            generation,
        } = match next {
            Some(Task::Time(to_time)) => *to_time,
            Some(Task::Hear(path)) => {
                hear(queue, timer, songs, sinks, path);
                continue;
            }
            Some(Task::Gather(path, lane)) => {
                // Told where kept now, and every outcome of an ask for now
                // (the inspector waits on it); given up on, kept for the run.
                // Uniformly emits `extras_done` for both Now and Ahead lanes (U2).
                let prepared = &*sinks.prepared;
                let gathered = Extras::of(&[Extra::VoiceEvidence, Extra::VocalTracks]);
                match keep_evidence(timer, songs, &path) {
                    Ok(kept) => {
                        if kept || lane == Lane::Now {
                            prepared(&path, Ok(()));
                        }
                        (sinks.extras_done)(&path, gathered, Extras::NONE);
                    }
                    Err(gave_up) => {
                        crate::trace::note(format_args!(
                            "lyrics: {}: its vocal tracks not prepared this run: {}",
                            path.display(),
                            gave_up.why
                        ));
                        let why = gave_up.why.clone();
                        queue.change(|w| w.gave_up.insert(path.clone(), gave_up));
                        if lane == Lane::Now {
                            prepared(&path, Err(why));
                        }
                        (sinks.extras_done)(&path, Extras::NONE, gathered);
                    }
                }
                continue;
            }
            Some(Task::Compare(path, text)) => {
                let takes = Extras::of(&[Extra::AlignmentTakes]);
                if compare(queue, songs, &path, &text) {
                    (sinks.extras_done)(&path, takes, Extras::NONE);
                } else {
                    (sinks.extras_done)(&path, Extras::NONE, takes);
                }
                continue;
            }
            None => return,
        };
        // Its folder, found once; timed meanwhile (wanted and ahead both):
        // not again.
        let song = songs.and_then(|s| s.folder(&path));
        let song = song.as_deref();
        // A song with a record by hand: its words are the user's, never
        // timed again (whatever was queued before it was saved).
        if song.is_some_and(hand_kept) {
            crate::trace::note(format_args!(
                "lyrics: {}: kept by hand, not timed",
                path.display()
            ));
            continue;
        }
        let kept = match song.map(|s| job.cached(s, timer)) {
            Some(Err(e)) => {
                // Not timed again for a file not read now.
                crate::trace::note(format_args!(
                    "lyrics: {}: its timing not read now: {e}",
                    path.display()
                ));
                continue;
            }
            Some(Ok(kept)) => kept.filter(|(_, stands)| *stands).map(|(t, _)| t),
            None => None,
        };
        if let Some(timed) = kept {
            if let Job::Found(text) = &job {
                queue.change(|w| queue_comparing(w, &path, text));
            }
            let answer = Answer::Found {
                lyrics: job.text().clone(),
                timed: Some(timed),
                found: job.found(job.text()),
            };
            queue.change(|w| sinks.settle(w, (path, generation), answer, LyricsFacts::Timed));
            continue;
        }
        working(&path, true);
        told(&path, Words::Timing);
        // LRCLIB's other texts of the song, asked for only when this one
        // does not fit (and only of LRCLIB's: the file's own are kept).
        let others = || -> Vec<Lyrics> {
            let online = !queue.stopped() && queue.lock().online;
            if job.text().source != Source::Lrclib || !online {
                return Vec::new();
            }
            // Waits `pause` unless told to stop.
            let wait = |pause: Duration| queue.pause(pause);
            probe(&path)
                .and_then(|track| lrclib.candidates(&track, &wait).ok())
                .unwrap_or_default()
        };
        let timed = job.time(timer, &path, &others);
        working(&path, false);
        let timed = match timed {
            Ok(timed) => timed,
            // The text stays as it came; nothing to say, nothing more to do.
            Err(_) => {
                let settled = SettledLyrics {
                    how: LyricsFacts::Untimed,
                    print: SettledLyrics::print(job.text()),
                    said: crate::core::karaoke::describe_found(&job.text().source, job.text()),
                };
                queue.change(|w| fenced(w, &path, generation, |_| (sinks.done)(&path, settled)));
                continue;
            }
        };
        // Kept, shown and settled only where the song's edits were not
        // written meanwhile (a Save since: its words are the user's, the
        // machine's neither cached nor shown for it). The queue stays locked
        // across these small durable writes so a Save asked meanwhile comes
        // after them, never between the check and the write.
        queue.change(|w| {
            fenced(w, &path, generation, |w| {
                let found_text = matches!(job, Job::Found(_));
                let (lyrics, found) = job.store(song, &timed);
                if found_text {
                    queue_comparing(w, &path, &lyrics);
                }
                if let Some(preview) = Preview::of(&timed) {
                    told(&path, Words::Timed(Arc::new(preview)));
                }
                let answer = Answer::Found {
                    lyrics,
                    timed: Some(timed),
                    found,
                };
                sinks.settle_now(w, path.clone(), answer, LyricsFacts::Timed);
            })
        });
    }
}

/// Whether the song's folder `song` holds a record of its lyrics confirmed
/// by hand, saved or audited ([`edits::Record`]), or edits not read now:
/// its words are the user's, never timed nor heard again by anything.
fn hand_kept(song: &Path) -> bool {
    !matches!(edits::checked(song), Ok(None))
}

/// The evidence of the song at `path` kept whole and current, with the
/// vocal tracks made of it, by its preparation (on this thread, the GPU's
/// work in its stages' turns), by where its tracks stand
/// ([`tracks::readiness`], their manifest alone): standing, nothing to
/// make; evidence complete, the tracks made of it (no model); else gathered
/// ([`WordTimer::evidence`]: made anew where none is kept or it is of other
/// models, the recogniser heard again where a pass of it failed, once a
/// run). Whether they were kept now (by it: the timer tells what it keeps
/// itself); where it gives up on them this run, why, and how they stand
/// then. Never the song's words: its timing and its record are not
/// touched.
pub(super) fn keep_evidence(
    timer: &dyn WordTimer,
    songs: Option<&Songs>,
    path: &Path,
) -> Result<bool, GaveUp> {
    let Some(song) = songs.and_then(|s| s.folder(path)) else {
        return Err(GaveUp {
            at: None,
            why: "the song has no folder here".into(),
        });
    };
    let give_up = |why: String| GaveUp {
        at: tracks::readiness(&song).ok().flatten(),
        why,
    };
    let why = match tracks::readiness(&song) {
        Ok(None) => return Ok(false),
        Ok(Some(why)) => why,
        Err(e) => return Err(give_up(format!("they are not read now ({e})"))),
    };
    match &why {
        NotPrepared::Evidence(evidence::Standing::Waiting(what)) => {
            Err(give_up(format!("its {what} is not kept yet")))
        }
        NotPrepared::TracksNotMade => match evidence::read(&song) {
            Some(kept) if kept.complete => match tracks::keep(&song, &kept.capture) {
                tracks::Keep::Written => Ok(true),
                tracks::Keep::Stood => Ok(false),
                tracks::Keep::Failed => Err(give_up("they could not be kept".into())),
            },
            _ => Err(give_up("its evidence is not read now".into())),
        },
        NotPrepared::Evidence(_) if !timer.ready() => Err(give_up(super::worker::NO_MODEL.into())),
        NotPrepared::Evidence(_) => match timer.evidence(path) {
            Ok(kept) if !kept.complete => Err(give_up(
                "its evidence stays incomplete (a pass of the recogniser failed)".into(),
            )),
            Ok(_) if tracks::stands(&song) => Ok(false),
            Ok(_) => Err(give_up("they were not kept".into())),
            Err(e) => Err(give_up(e)),
        },
    }
}
/// Hears the words sung in `path` ([`WordTimer::transcribe`]), for a track
/// no source has lyrics for: kept in the cache as the track's text (marked
/// as heard, not from a trusted source) and timing, and delivered when the
/// track is still wanted. Too little heard: kept as having no words. Else
/// (no recogniser here, or it failed): none found. Either way the track
/// is heard once a run ([`Hearing::Heard`]), however often it is asked for.
/// Settled only where the song's edits were not asked to be written since
/// the last look-up that found none and asked for it began (its
/// [`Hearing::Coming`] as the hearing ends: [`fenced`]): one after a
/// Revert asks the same hearing, and takes it.
fn hear(
    queue: &Queue<Wanted>,
    timer: &dyn WordTimer,
    songs: Option<&Songs>,
    sinks: &Sinks,
    path: PathBuf,
) {
    let (working, told) = (&*sinks.working, &*sinks.told);
    let song = songs.and_then(|s| s.folder(&path));
    // Saved by hand since it was asked for: its words are the user's, never
    // heard; the song no longer waits for a hearing (a look-up after a
    // Revert asks again, as for any song).
    if song.as_deref().is_some_and(hand_kept) {
        queue.change(|w| w.heard.remove(&path));
        return;
    }
    working(&path, true);
    told(&path, Words::Hearing);
    let heard = timer.transcribe(&path);
    working(&path, false);
    // Kept, shown and settled only where the song's edits were not written
    // since the look-up that asked for it (a Save meanwhile: its words are
    // the user's, the machine's neither cached nor shown for it). The queue
    // stays locked across these small writes so a Save asked meanwhile
    // comes after them, never between the check and the write.
    queue.change(|w| {
        let Some(Hearing::Coming(generation)) = w.heard.insert(path.clone(), Hearing::Heard) else {
            return;
        };
        fenced(w, &path, generation, |w| {
            let answer = match heard {
                Ok((text, timed)) => {
                    if let Some(song) = &song {
                        let _ = store::store_text(song, &text);
                        let _ = store::store_timed(song, &text, &timed);
                    }
                    told(&path, Words::Found(Origin::Heard));
                    if let Some(preview) = Preview::of(&timed) {
                        told(&path, Words::Timed(Arc::new(preview)));
                    }
                    Answer::Found {
                        found: Some(Box::new(text.clone())),
                        lyrics: text,
                        timed: Some(timed),
                    }
                }
                Err(e) if e == TOO_LITTLE_HEARD => {
                    if let Some(song) = &song {
                        let _ = store::store_none(song, &Found::Instrumental, now());
                    }
                    Answer::Instrumental
                }
                Err(_) => Answer::NotFound,
            };
            let facts = LyricsFacts::of(&answer);
            sinks.settle_now(w, path.clone(), answer, facts);
        });
    });
}
/// Times the text `text` of `path` by each aligner compared
/// ([`Wanted::compare`]) on its evidence as kept ([`compare_on`]). Returns
/// `true` when every compared aligner's take now stands on disk, `false` when
/// evidence is absent or any aligner failed.
fn compare(queue: &Queue<Wanted>, songs: Option<&Songs>, path: &Path, text: &Lyrics) -> bool {
    let Some(song) = songs.and_then(|s| s.folder(path)) else {
        return false;
    };
    let aligners = queue.lock().compare.clone();
    if let Err(e) = compare_on(&song, text, &aligners) {
        crate::trace::note(format_args!(
            "lyrics: {}: not compared: {e}",
            path.display()
        ));
        return false;
    }
    if aligners.is_empty() {
        return true;
    }
    let have: Vec<u32> = versions::standing(&song, text)
        .iter()
        .filter_map(|t| Some(t.timing.origin.aligner()?.version))
        .collect();
    aligners.iter().all(|a| have.contains(&a.version()))
}

/// Times the text `text` of the song's folder `song` by each of
/// `aligners` that has no take of it yet, on the evidence kept of its voice
/// (none kept: nothing; it is never gathered for this), as the song's own
/// timing is made ([`jodel_lyrics::prepare::fitting`], none of LRCLIB's
/// others): kept as its takes ([`versions::add`]). An aligner that fails is
/// left out, said.
pub(super) fn compare_on(
    song: &Path,
    text: &Lyrics,
    aligners: &[&'static dyn Aligner],
) -> Result<(), String> {
    let have: Vec<u32> = (versions::standing(song, text).iter())
        .filter_map(|t| Some(t.timing.origin.aligner()?.version))
        .collect();
    let missing: Vec<_> = (aligners.iter().copied())
        .filter(|a| !have.contains(&a.version()))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let Some(kept) = evidence::read(song) else {
        return Ok(());
    };
    let c = &kept.capture;
    let (source, fit) = match text.source {
        Source::Transcribed(_) => (text.clone(), None),
        _ => jodel_lyrics::prepare::fitting(text, &c.transcript.text, &Vec::new),
    };
    let (mut takes, mut failed) = (Vec::new(), Vec::new());
    for aligner in missing {
        match aligner.align(&c.recording(), &source, fit) {
            Ok(take) => takes.push(take),
            Err(e) => failed.push(format!("aligner {}: {e}", aligner.version())),
        }
    }
    if !takes.is_empty() {
        versions::add(song, text, &takes).map_err(|e| e.to_string())?;
    }
    match failed.is_empty() {
        true => Ok(()),
        false => Err(failed.join("; ")),
    }
}
