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

/// Whether `timed`, kept, still stands for an explicit active aligner `maker`
/// (`Some` when a timer can run, `None` when none can).
pub(super) fn still_current_maker(timed: &Lyrics, maker: Option<&jodel_lyrics::Maker>) -> bool {
    match maker {
        Some(m) => timed.timing.origin.aligner() == Some(m),
        None => true,
    }
}

/// The song's timing as detected ([`store::detected`]) of `track`, kept in
/// its folder `song`: of its text found here as the look-up finds it
/// ([`local_text`]), never fetched.
pub fn detected(track: &Track, song: &Path) -> Result<Lyrics, String> {
    store::detected(song, local_text(track, Some(song)))
}

/// The text of `track` from the file itself (tags or sidecar `.lrc`), never
/// reading the cache or network.
fn file_text(track: &Track) -> Option<Lyrics> {
    let local: [&dyn LyricsSource; 2] = [&TagSource, &SidecarSource];
    for source in local {
        if let Ok(Found::Lyrics(lyrics)) = source.find(track) {
            return Some(lyrics);
        }
    }
    None
}

/// The text of `track` found here, never fetched: in its tags, in a file
/// beside it, else as kept in its folder `song`.
pub(super) fn local_text(track: &Track, song: Option<&Path>) -> Kept {
    if let Some(lyrics) = file_text(track) {
        return Kept::Current(lyrics);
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

    /// The lyrics of `track`: as what is kept here says ([`here`]: its
    /// edits by hand, else its text found here or kept, with our word times
    /// of it where they stand), else from LRCLIB ([`Finder::fetch`]), saying
    /// to `fetching` when a web request starts (`true`) and ends; `now` is
    /// the time for the cache's records, `wait` waits out a busy service
    /// (saying `false` to give up). With whether they are the song's edits
    /// (what the timing thread makes of them), and whether the song has an
    /// audit; `None` where what is kept cannot be read now.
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
        let maker = self
            .timer
            .as_deref()
            .filter(|t| t.ready())
            .map(WordTimer::maker);
        // Whether audited: known only of a song with a folder.
        let audited = |edits: Option<bool>| song.as_ref().map(|_| edits == Some(true));
        match here(song.as_deref(), file_text(track), now, maker.as_ref()) {
            Ok(Here::Settled { answer, edits, .. }) => (*answer, edits.is_some(), audited(edits)),
            Ok(Here::Ask { outdated }) => {
                let answer = self.fetch(track, song.as_deref(), now, (wait, fetching), outdated);
                (answer, false, audited(None))
            }
            Err(e) => (Answer::Failed(e.to_string()), false, None),
        }
    }

    /// The lyrics of a song nothing kept here settles, from LRCLIB, saying
    /// to `fetching` when a web request starts (`true`) and ends; kept in
    /// its folder `song` as they come. Offline (or a song with no name to
    /// ask by): none found, but for a text an older player kept
    /// (`outdated`), which waits until LRCLIB can be asked.
    fn fetch(
        &self,
        track: &Track,
        song: Option<&Path>,
        now: u64,
        (wait, fetching): (&dyn Fn(Duration) -> bool, &dyn Fn(bool)),
        outdated: bool,
    ) -> Answer {
        let maker = self
            .timer
            .as_deref()
            .filter(|t| t.ready())
            .map(WordTimer::maker);
        let found = |lyrics: Lyrics| match here(song, Some(lyrics), now, maker.as_ref()) {
            Ok(Here::Settled { answer, .. }) => *answer,
            Ok(Here::Ask { .. }) => Answer::NotFound,
            Err(e) => Answer::Failed(format!("its timing could not be read: {e}")),
        };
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

/// What is kept here alone says of a song's lyrics ([`here`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Here {
    /// Settled: its `answer`; whether its words are the song's edits by
    /// hand (`Some`: whether audited); when a "nothing found" kept is to be
    /// asked again (seconds since 1970).
    Settled {
        /// The answer.
        answer: Box<Answer>,
        /// Whether its words are the song's edits (`Some`: audited or not).
        edits: Option<bool>,
        /// When a "nothing found" kept is to be asked again.
        expires_at: Option<u64>,
    },
    /// Only LRCLIB can say: nothing is kept, or a text an older player kept.
    Ask {
        /// A text an older player kept, to be fetched again.
        outdated: bool,
    },
}

/// What is kept here says of the lyrics of the song whose folder is `song`
/// (none: it has none), its file's own text `file_text` (its tags or a file
/// beside it, [`file_text`]) at `now`, its words timed by `maker` (none:
/// nothing can time them now): its edits by hand (never timed again), else
/// its text (its file's own, else as kept) with our word times of it where
/// they stand for `maker`, else a "nothing found" kept and not expired.
/// Nothing is fetched nor written. The one way a song's lyrics are routed
/// through what is kept: the look-up's ([`Finder::lookup`]) and the
/// checker's ([`stand`]).
pub fn here(
    song: Option<&Path>,
    file_text: Option<Lyrics>,
    now: u64,
    maker: Option<&jodel_lyrics::Maker>,
) -> std::io::Result<Here> {
    let settled = |answer, edits, expires_at| Here::Settled {
        answer: Box::new(answer),
        edits,
        expires_at,
    };
    let Some(song) = song else {
        return Ok(match file_text {
            Some(lyrics) => settled(found(lyrics, None), None, None),
            None => Here::Ask { outdated: false },
        });
    };
    if let Some(record) = edits::checked(song)? {
        let audited = record.is_audited();
        // The text as found here beside them (none where it is not: never a
        // guess).
        let text = match file_text.map_or_else(|| store::text(song), Kept::Current) {
            Kept::Current(l) => Some(Box::new(l)),
            _ => None,
        };
        let lyrics = record.lyrics();
        let answer = Answer::Found {
            lyrics: lyrics.clone(),
            timed: Some(lyrics),
            found: text,
        };
        return Ok(settled(answer, Some(audited), None));
    }
    Ok(
        match store::local_lookup_unedited(song, now, maker, file_text)? {
            store::LocalLookup::Found { lyrics, timed } => {
                settled(found(lyrics, timed), None, None)
            }
            store::LocalLookup::NoneRecord {
                found: Found::Instrumental,
                expires_at,
            } => settled(Answer::Instrumental, None, Some(expires_at)),
            store::LocalLookup::NoneRecord { expires_at, .. } => {
                settled(Answer::NotFound, None, Some(expires_at))
            }
            store::LocalLookup::Outdated => Here::Ask { outdated: true },
            store::LocalLookup::Missing => Here::Ask { outdated: false },
        },
    )
}

/// What the checker reads a song's lyrics by ([`stand`]).
#[derive(Clone, Debug, Default)]
pub struct Check<'a> {
    /// Now, seconds since 1970 (a "nothing found" kept expires).
    pub now: u64,
    /// What times the words now (none: nothing can).
    pub maker: Option<&'a jodel_lyrics::Maker>,
    /// The comparison aligners' versions asked for.
    pub compare_aligners: &'a [u32],
    /// The song's waveform where it is read already (its shine is held to
    /// its voice's melody).
    pub waveform: Option<&'a jodel_rhythm::waveform::Waveform>,
}

/// A song's lyrics settled, as the checker finds them ([`stand`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Stand {
    /// How they were settled, for the queue's icons.
    pub settled: crate::core::SettledLyrics,
    /// What its story and look strengths are made from (none: no lyrics).
    pub lyrics: Option<Lyrics>,
    /// Whether they are its edits by hand, audited.
    pub audited: bool,
    /// When a "nothing found" they settled on is to be asked again.
    pub expires_at: Option<u64>,
    /// The extras still owed beside them.
    pub extras: crate::work::status::Extras,
}

/// Where the lyrics of the song at `path`, its folder `song`, stand for
/// the checker: settled as the worker settles them ([`here`], then
/// [`super::worker::route`]: a text to time, or nothing found to hear, is
/// owed), or owed (none). Its tags are never read (no audio file is): its
/// own text is the file beside it alone, and lyrics from its tags are known
/// by their word times kept, which only they are timed from. An error where
/// what is kept cannot be read now.
pub fn stand(song: &Path, path: &Path, check: &Check<'_>) -> std::io::Result<Option<Stand>> {
    let beside = store::beside(path);
    let mut kept = here(Some(song), beside.clone(), check.now, check.maker)?;
    if kept == (Here::Ask { outdated: false }) && beside.is_none() {
        if let Some(timed) = store::standing_tag_timing(song, check.maker)? {
            let mut plain = timed.clone();
            plain.drop_times();
            kept = Here::Settled {
                answer: Box::new(found(plain, Some(timed))),
                edits: None,
                expires_at: None,
            };
        }
    }
    let Here::Settled {
        answer,
        edits,
        expires_at,
    } = kept
    else {
        return Ok(None);
    };
    let answer = *answer;
    let route = super::worker::route(&answer, check.maker.is_some(), None, None);
    if !matches!(route, super::worker::Route::Settle { .. }) {
        return Ok(None);
    }
    let extras = match &answer {
        Answer::Found { lyrics, timed, .. } => store::extras_owed(
            song,
            lyrics,
            timed.as_ref(),
            edits.is_some(),
            check.compare_aligners,
            check.waveform,
        )?,
        _ => crate::work::status::Extras::NONE,
    };
    let lyrics =
        super::made_from(&answer, Some(song), edits.is_some()).map_err(std::io::Error::other)?;
    Ok(Some(Stand {
        settled: crate::core::SettledLyrics::of(&answer),
        lyrics,
        audited: edits == Some(true),
        expires_at,
        extras,
    }))
}

/// The answer of a text `lyrics` found, our word times of it `timed`.
fn found(lyrics: Lyrics, timed: Option<Lyrics>) -> Answer {
    Answer::Found {
        found: Some(Box::new(lyrics.clone())),
        lyrics,
        timed,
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
