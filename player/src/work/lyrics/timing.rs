//! The timing thread: the words of the texts found without our times
//! timed, in order ([`time_words`]), and the songs no source has words for
//! heard from their voice instead ([`hear`]); each kept in the cache and
//! sent on for a track still wanted ([`Sinks::settle`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jodel_lyrics::prepare::{Others, Text};
use jodel_lyrics::{Found, Lyrics, Source};

use super::store::{self, now};
use super::web::Lrclib;
use super::worker::{Hearing, Wanted};
use super::{Answer, Done, Probe, Told, WordTimer, Working, TOO_LITTLE_HEARD};
use crate::core::prep::{Origin, Preview, Words};
use crate::core::{LyricsFacts, SettledLyrics};
use crate::store::song::Songs;
use crate::work::Queue;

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
}

/// Takes each answer, with its track's path.
pub(super) type Deliver = dyn FnMut(PathBuf, Answer) + Send;

impl Sinks {
    /// `answer` for `path` sent on.
    pub(super) fn deliver(&self, path: PathBuf, answer: Answer) {
        (self.deliver.lock().unwrap_or_else(|e| e.into_inner()))(path, answer);
    }

    /// `path` settled as `facts` (told so), and `answer` delivered when the
    /// track is still wanted.
    fn settle(&self, queue: &Queue<Wanted>, path: PathBuf, answer: Answer, how: LyricsFacts) {
        let settled = SettledLyrics {
            how,
            ..SettledLyrics::of(&answer)
        };
        (self.done)(&path, settled);
        let still = !queue.stopped() && queue.lock().wanted.contains(&path);
        if still {
            self.deliver(path, answer);
        }
    }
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
        // A timing first (its track timed now), else a track to hear.
        let next = queue.next(|wanted| {
            let next = (wanted.timing.pop().map(|(job, _)| Ok(job)))
                .or_else(|| wanted.hearing.pop().map(|(path, _)| Err(path)));
            wanted.timing_now = match &next {
                Some(Ok((path, _))) => Some(path.clone()),
                _ => None,
            };
            next
        });
        let (path, job) = match next {
            Some(Ok(job)) => job,
            Some(Err(path)) => {
                hear(queue, timer, songs, sinks, path);
                continue;
            }
            None => return,
        };
        // Its folder, found once; timed meanwhile (wanted and ahead both):
        // not again.
        let song = songs.and_then(|s| s.folder(&path));
        let song = song.as_deref();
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
            let answer = Answer::Found {
                lyrics: job.text().clone(),
                timed: Some(timed),
                found: job.found(job.text()),
            };
            sinks.settle(queue, path, answer, LyricsFacts::Timed);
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
                (sinks.done)(&path, settled);
                continue;
            }
        };
        let (lyrics, found) = job.store(song, &timed);
        if let Some(preview) = Preview::of(&timed) {
            told(&path, Words::Timed(Arc::new(preview)));
        }
        let answer = Answer::Found {
            lyrics,
            timed: Some(timed),
            found,
        };
        sinks.settle(queue, path, answer, LyricsFacts::Timed);
    }
}

/// Hears the words sung in `path` ([`WordTimer::transcribe`]), for a track
/// no source has lyrics for: kept in the cache as the track's text (marked
/// as heard, not from a trusted source) and timing, and delivered when the
/// track is still wanted. Too little heard: kept as having no words. Else
/// (no recogniser here, or it failed): none found. Either way the track
/// is heard once a run ([`Hearing::Heard`]), however often it is asked for.
fn hear(
    queue: &Queue<Wanted>,
    timer: &dyn WordTimer,
    songs: Option<&Songs>,
    sinks: &Sinks,
    path: PathBuf,
) {
    let (working, told) = (&*sinks.working, &*sinks.told);
    working(&path, true);
    told(&path, Words::Hearing);
    let heard = timer.transcribe(&path);
    working(&path, false);
    let song = songs.and_then(|s| s.folder(&path));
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
    queue.lock().heard.insert(path.clone(), Hearing::Heard);
    let facts = LyricsFacts::of(&answer);
    sinks.settle(queue, path, answer, facts);
}
