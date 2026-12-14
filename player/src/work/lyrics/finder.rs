//! A track's text looked up: its edits by hand, else the first source that
//! has it (the file's tags, a `.lrc` file beside it, the cache, LRCLIB),
//! with our times of it where they are kept and still stand.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use jodel_lyrics::lrclib::{self, Record};
use jodel_lyrics::sources::{SidecarSource, TagSource};
use jodel_lyrics::{Found, Lyrics, LyricsSource, Track};

use super::edits;
use super::store::{self, Kept};
use super::web::Lrclib;
use super::{Answer, Options, WordTimer, OUTDATED};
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
        Some(t) if t.ready() => timed.timing.origin.aligner() == Some(&t.maker()),
        _ => true,
    }
}

/// The song's timing as detected ([`store::detected`]) of `track`, kept in
/// its folder `song`: of its text found here as the look-up finds it
/// ([`local_text`]), never fetched.
pub fn detected(track: &Track, song: &Path) -> Result<Lyrics, String> {
    store::detected(song, local_text(track, Some(song)))
}

/// The text of `track` found here, never fetched: in its tags, in a file
/// beside it, else as kept in its folder `song`.
pub(super) fn local_text(track: &Track, song: Option<&Path>) -> Kept {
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
    /// are, a text found as found: whether they are the song's edits
    /// (what the timing thread makes of them). The last field says whether
    /// the song has an audit, independently of retrieval; `None` where its
    /// edits cannot be read now.
    pub fn lookup(
        &self,
        track: &Track,
        now: u64,
        wait: &dyn Fn(Duration) -> bool,
        fetching: &dyn Fn(bool),
    ) -> (Answer, bool, Option<bool>) {
        // Its folder, found once (read for its key where the index does
        // not know it).
        let song = self.songs.as_ref().and_then(|s| s.folder(&track.path));
        let song = song.as_deref();
        match song.map(edits::checked).transpose() {
            Ok(Some(Some(kept))) => {
                let audited = kept.is_audited();
                (self.edited(track, song, kept), true, Some(audited))
            }
            Ok(empty) => (
                self.found(track, song, now, wait, fetching),
                false,
                empty.map(|_| false),
            ),
            Err(e) => (Answer::Failed(e.to_string()), true, None),
        }
    }

    /// The lyrics of a song edited by hand as `kept` says: a record's as
    /// they are (never timed again); an older player's edits' text, with
    /// the line times of the text found here ([`local_text`]) as its
    /// scaffold, and our times of it when kept for these edits; with the
    /// text as found they were made from where it is found here (none where
    /// it is not: never a guess). Nothing is written ([`takes_over`] says
    /// what the worker takes over).
    fn edited(&self, track: &Track, song: Option<&Path>, kept: edits::Kept) -> Answer {
        let found = || match local_text(track, song) {
            Kept::Current(l) => Some(Box::new(l)),
            _ => None,
        };
        let edits = match kept {
            edits::Kept::Record(record) => {
                let lyrics = record.lyrics();
                return Answer::Found {
                    lyrics: lyrics.clone(),
                    timed: Some(lyrics),
                    found: found(),
                };
            }
            edits::Kept::Pins(edits) => edits,
        };
        let mut text = edits.clone();
        let local = match local_text(track, song) {
            Kept::Current(found) => Some(found),
            Kept::Outdated | Kept::Missing => None,
            // Never timed against a scaffold it lacks for now.
            Kept::NotNow(why) => return Answer::Failed(why),
        };
        if let Some(found) = &local {
            jodel_lyrics::scaffold::attach(&mut text, found);
        }
        let timed = match song.map(|s| store::timing(s, &text, true, self.timer.as_deref())) {
            Some(Err(e)) => return Answer::Failed(format!("its timing could not be read: {e}")),
            // Legacy pin-only edits may still have the user's last complete
            // timing. Keep that matching take across engine upgrades.
            Some(Ok(kept)) => kept.map(|(t, _)| t),
            None => None,
        };
        Answer::Found {
            lyrics: text,
            timed,
            found: local.map(Box::new),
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
            let timed = match song.map(|s| store::timing(s, &lyrics, false, self.timer.as_deref()))
            {
                Some(Err(e)) => {
                    return Answer::Failed(format!("its timing could not be read: {e}"))
                }
                Some(Ok(kept)) => kept.filter(|(_, stands)| *stands).map(|(t, _)| t),
                None => None,
            };
            // Heard lyrics: lines from their words' timing (also those kept
            // before lines were made so).
            let (lyrics, timed) = match timed {
                Some(t) => {
                    let (lyrics, t) = super::as_shown(lyrics, t);
                    (lyrics, Some(t))
                }
                None => (lyrics, None),
            };
            Answer::Found {
                found: Some(Box::new(lyrics.clone())),
                lyrics,
                timed,
            }
        };
        let outdated = match local_text(track, song) {
            Kept::Current(lyrics) => return found(lyrics),
            Kept::Outdated => true,
            Kept::Missing => false,
            // Never fetched again for a text not read now.
            Kept::NotNow(why) => return Answer::Failed(why),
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
                        Found::Lyrics(lyrics) => store::store_text_asked(song, lyrics, Some(track)),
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

/// The timing of an older player's edits a look-up gave (its `answer`, of
/// the song's edits where `edited`): our times of them, not confirmed by
/// hand. The lyrics' worker takes the song over with it as a saved record
/// ([`edits::take_over`]); a look-up never writes.
pub(super) fn takes_over(answer: &Answer, edited: bool) -> Option<&Lyrics> {
    match answer {
        Answer::Found {
            timed: Some(timed), ..
        } if edited && timed.timing.origin.hand().is_none() => Some(timed),
        _ => None,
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
