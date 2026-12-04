//! A track's text looked up: its edits by hand, else the first source that
//! has it (the file's tags, a `.lrc` file beside it, the cache, LRCLIB),
//! with our times of it where they are kept and still stand.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use jodel_lyrics::lrclib::{self, Record};
use jodel_lyrics::sources::{SidecarSource, TagSource};
use jodel_lyrics::{Found, Lyrics, LyricsSource, Source, Track};

use super::edits;
use super::store::{self, Kept};
use super::timing::Job;
use super::web::Lrclib;
use super::{relined, Answer, Options, WordTimer, OUTDATED};
use crate::store::song::Songs;

/// What a look-up uses.
#[derive(Clone)]
pub struct Finder {
    /// The songs' folders the cache and the edits by hand are kept in, if
    /// any.
    pub songs: Option<Songs>,
    /// Whether LRCLIB is asked.
    pub online: bool,
    /// LRCLIB.
    pub lrclib: Lrclib,
    /// What times the words, if anything: a kept timing it did not make is
    /// passed over (and the words timed again) while it can run.
    pub timer: Option<Arc<dyn WordTimer>>,
}

/// Whether `timed`, kept, still stands for `timer`: made by it, or made by
/// anything when it cannot run now (so an older timing is better than
/// none until it can).
pub(super) fn still_current(timed: &Lyrics, timer: Option<&dyn WordTimer>) -> bool {
    match timer {
        Some(t) if t.ready() => timed.timing.by.as_ref() == Some(&t.maker()),
        _ => true,
    }
}

/// What times an answer's words: its text (and, for edits, the text as
/// found they were made from) as a job of the timing thread.
pub(super) type MakeJob = fn(Lyrics, Option<Box<Lyrics>>) -> Job;

/// `edits` as the text they were made from, where that is not found here:
/// their words, nothing set on them by hand.
fn unmarked(edits: &Lyrics) -> Lyrics {
    let mut text = edits.clone();
    for word in text.lines.iter_mut().flat_map(|l| &mut l.words) {
        word.edit = jodel_lyrics::WordEdit::default();
    }
    text
}

/// The text of `track` found here, never fetched: in its tags, in a file
/// beside it, else as kept in its folder `song`.
fn local_text(track: &Track, song: Option<&Path>) -> Kept {
    let local: [&dyn LyricsSource; 2] = [&TagSource, &SidecarSource];
    for source in local {
        if let Ok(Found::Lyrics(lyrics)) = source.find(track) {
            return Kept::Current(lyrics);
        }
    }
    song.map_or(Kept::Missing, store::text)
}

impl Finder {
    /// What the worker of `options` looks up with, asking LRCLIB through
    /// `lrclib` (shared with whatever else asks it, so they keep to its
    /// spacing together).
    pub fn of(options: &Options, lrclib: Lrclib) -> Finder {
        Finder {
            songs: options.songs.clone(),
            online: options.online,
            lrclib,
            timer: options.timer.clone(),
        }
    }

    /// The lyrics of `track`: its edits by hand ([`Finder::edited`]), else
    /// from the first source that has them ([`Finder::found`]), saying to
    /// `fetching` when a web request starts (`true`) and ends; `now` is the
    /// time for the cache's records, `wait` waits out a busy service (saying
    /// `false` to give up). With what its words are timed as: edits as they
    /// are, a text found as found ([`Job`]).
    pub fn lookup(
        &self,
        track: &Track,
        now: u64,
        wait: &dyn Fn(Duration) -> bool,
        fetching: &dyn Fn(bool),
    ) -> (Answer, MakeJob) {
        // Its folder, found once (read for its key where the index does
        // not know it).
        let song = self.songs.as_ref().and_then(|s| s.folder(&track.path));
        let song = song.as_deref();
        match song.and_then(edits::load) {
            Some(edits) => {
                let job = |edits, found| Job::Edited { edits, found };
                (self.edited(track, song, &edits), job)
            }
            None => {
                let job = |text, _| Job::Found(text);
                (self.found(track, song, now, wait, fetching), job)
            }
        }
    }

    /// The lyrics of a song edited by hand as `edits`: their text, with the
    /// line times of the text found here ([`local_text`]) as its scaffold,
    /// and our times of it when kept for these edits by the timer in use;
    /// with the text as found they were made from (where it is not found
    /// here, their own words with nothing set on them by hand).
    fn edited(&self, track: &Track, song: Option<&Path>, edits: &Lyrics) -> Answer {
        let mut text = edits.clone();
        let local = match local_text(track, song) {
            Kept::Current(found) => Some(found),
            Kept::Outdated | Kept::Missing => None,
        };
        if let Some(found) = &local {
            jodel_lyrics::scaffold::attach(&mut text, found);
        }
        let timed = song
            .and_then(|s| store::edited(s, edits))
            .filter(|t| still_current(t, self.timer.as_deref()));
        Answer::Found {
            lyrics: text,
            timed,
            found: Some(Box::new(local.unwrap_or_else(|| unmarked(edits)))),
        }
    }

    /// The lyrics of a song not edited, from the first source that has
    /// them ([`local_text`], else LRCLIB), saying to `fetching` when a web
    /// request starts (`true`) and ends.
    fn found(
        &self,
        track: &Track,
        song: Option<&Path>,
        now: u64,
        wait: &dyn Fn(Duration) -> bool,
        fetching: &dyn Fn(bool),
    ) -> Answer {
        let found = |lyrics: Lyrics| {
            let timed = song
                .and_then(store::timed)
                .filter(|t| t.source == lyrics.source)
                .filter(|t| still_current(t, self.timer.as_deref()));
            // Heard lyrics: lines from their words' timing (also those kept
            // before lines were made so).
            if let (Source::Transcribed(_), Some(t)) = (&lyrics.source, &timed) {
                let (lyrics, timed) = relined(t);
                return Answer::Found {
                    lyrics,
                    timed: Some(timed),
                    found: None,
                };
            }
            Answer::Found {
                lyrics,
                timed,
                found: None,
            }
        };
        let outdated = match local_text(track, song) {
            Kept::Current(lyrics) => return found(lyrics),
            Kept::Outdated => true,
            Kept::Missing => false,
        };
        if let Some(song) = song {
            match store::none(song, now) {
                Some(Found::Instrumental) => return Answer::Instrumental,
                Some(_) => return Answer::NotFound,
                None => {}
            }
        }
        let nameless = lrclib::get_url("", track).is_none();
        if !self.online || nameless {
            // A text kept by an older player waits until LRCLIB can be
            // asked for it again: none found, the song would be heard
            // instead, and that kept as its text.
            if outdated && !nameless {
                return Answer::Failed(OUTDATED.into());
            }
            return Answer::NotFound;
        }
        fetching(true);
        let fetched = self.lrclib.fetch(track, wait);
        fetching(false);
        match fetched {
            Ok(record) => {
                let answer = record.as_ref().map_or(Found::NotFound, Record::found);
                if let Some(song) = song {
                    // The words, and when LRCLIB synced the lines.
                    let _ = match &answer {
                        Found::Lyrics(lyrics) => store::store_text(song, lyrics),
                        _ => store::store_none(song, &answer, now),
                    };
                }
                match answer {
                    Found::Lyrics(lyrics) => found(lyrics),
                    Found::Instrumental => Answer::Instrumental,
                    Found::NotFound => Answer::NotFound,
                }
            }
            Err(e) => Answer::Failed(e),
        }
    }
}

/// What a track is, for its lyrics: its tags and length from its headers.
pub fn track_of(path: &Path) -> Option<Track> {
    let info = jodel_playback::probe_header(path).ok()?;
    Some(Track {
        path: path.to_owned(),
        title: info.tags.title.clone(),
        artist: info.tags.artist.clone(),
        album: info.tags.album.clone(),
        duration: info.duration().map(|d| d.as_secs_f64()),
        tags: info.tags.all.clone(),
    })
}
