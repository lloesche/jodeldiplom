//! The lyrics of the songs Karaoke is about: which are wanted, what is
//! known of each ([`SongLyrics`]), and the speech model that times their
//! words ([`ModelState`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Detail, Lyrics, Source};

use super::{in_mode, song_index, Written, SONGS_AHEAD};
use crate::core::{Effect, Side, State};
use crate::work::lyrics::Answer;

/// The warning shown with lyrics a speech recogniser heard ([`SongLyrics::heard`]).
pub const HEARD_WARNING: &str =
    "No trusted source has these lyrics: machine learning heard them from the voice, so they may be wrong.";

/// What is known of a song's lyrics.
#[derive(Clone, Debug, PartialEq)]
pub enum SongLyrics {
    /// Asked for.
    Pending,
    /// Found: the text as answered (as found, or the user's edits of it),
    /// as shown (with our word times once the speech model has them), and
    /// the text as found where it is at hand.
    Found {
        /// As answered.
        lyrics: Arc<Lyrics>,
        /// As shown.
        shown: Arc<Lyrics>,
        /// As found, never the user's edits (none: not at hand, so whether
        /// the song is edited by hand is not known).
        found: Option<Arc<Lyrics>>,
    },
    /// The song has no words.
    Instrumental,
    /// None were found.
    NotFound,
    /// The look-up failed (it is tried again later).
    Failed(String),
}

impl SongLyrics {
    /// From a look-up's answer.
    pub fn from_answer(answer: Answer) -> SongLyrics {
        match answer {
            Answer::Found {
                lyrics,
                timed,
                found,
            } => {
                let shown = timed.unwrap_or_else(|| lyrics.clone());
                let lyrics = Arc::new(lyrics);
                // A text found is its own: one copy.
                let found = found.map(|f| match *f == *lyrics {
                    true => Arc::clone(&lyrics),
                    false => Arc::new(*f),
                });
                SongLyrics::Found {
                    lyrics,
                    shown: Arc::new(shown),
                    found,
                }
            }
            Answer::Instrumental => SongLyrics::Instrumental,
            Answer::NotFound => SongLyrics::NotFound,
            Answer::Failed(why) => SongLyrics::Failed(why),
        }
    }

    /// Whether its lyrics were heard from the voice by a speech recogniser,
    /// no trusted source having them ([`Source::Transcribed`]).
    pub fn heard(&self) -> bool {
        matches!(self, SongLyrics::Found { lyrics, .. } if matches!(lyrics.source, Source::Transcribed(_)))
    }

    /// In a few words, for the queue's lyrics icon ([`describe_found`]).
    pub fn describe(&self) -> String {
        match self {
            SongLyrics::Pending => "looking…".into(),
            SongLyrics::Found { lyrics, shown, .. } => describe_found(&lyrics.source, shown),
            SongLyrics::Instrumental => "instrumental".into(),
            SongLyrics::NotFound => "none found".into(),
            SongLyrics::Failed(why) => format!("not looked up: {why}"),
        }
    }
}

/// What a look-up's `answer` is, in a few words: as [`SongLyrics::describe`]
/// says it once delivered.
pub fn describe_answer(answer: &Answer) -> String {
    match answer {
        Answer::Found { lyrics, timed, .. } => {
            describe_found(&lyrics.source, timed.as_ref().unwrap_or(lyrics))
        }
        Answer::Instrumental => "instrumental".into(),
        Answer::NotFound => "none found".into(),
        Answer::Failed(why) => format!("not looked up: {why}"),
    }
}

/// Lyrics found from `source`, `shown` as they are: where they came from,
/// how their words were timed, how well the text fit what the recogniser
/// heard (`from LRCLIB, words timed (ctc:…); fits the song (81 % heard)`).
pub fn describe_found(source: &Source, shown: &Lyrics) -> String {
    let from = match source {
        Source::Tag => "from its tags",
        Source::Sidecar => "from its .lrc file",
        Source::Lrclib => "from LRCLIB",
        Source::Transcribed(_) => "heard from the voice by machine learning (no trusted source)",
        Source::Unknown => "found",
    };
    let timed = match (&shown.timing.by, shown.timing.detail) {
        (Some(by), Detail::Words) => format!("words timed ({})", by.name),
        _ => "not timed yet".into(),
    };
    let fit = match shown.timing.fit {
        Some(f) if f.swapped => format!(
            "; its first text did not fit the song, this one does ({} % heard)",
            f.percent
        ),
        Some(f) if f.fits() => format!("; fits the song ({} % heard)", f.percent),
        Some(f) => format!("; may not fit the song (only {} % heard)", f.percent),
        None => String::new(),
    };
    format!("{from}, {timed}{fit}")
}

/// The songs whose lyrics are wanted: while the tab or the mode shows, the one
/// playing (or held), then the next [`SONGS_AHEAD`] in the queue (in the
/// mode, the one before it after them: previous holds it, ready; the lyrics
/// editor's song before them while it shows); while the Transition tab
/// shows, its tracks' ([`crate::core::transition::tab::lyrics_wanted`]).
pub fn lyrics_wanted(state: &State) -> Vec<PathBuf> {
    if let Some(paths) = crate::core::transition::tab::lyrics_wanted(state) {
        return paths;
    }
    // The lyrics editor's song first, its timing taken as it comes again.
    let editing = crate::core::lyric_edit::editor(state).map(|e| e.path.clone());
    if !(state.keys_on(Side::Karaoke) || in_mode(state) || editing.is_some()) {
        return Vec::new();
    }
    let mut out: Vec<PathBuf> = editing.into_iter().collect();
    if let Some(first) = song_index(state) {
        let ahead = state.queue.paths.iter().skip(first).take(1 + SONGS_AHEAD);
        // In the mode the song before too, kept read in: previous (the
        // controls' button, `P`) holds a song Start plays at once, never
        // one whose lyrics are to be read in and timed again first.
        let before = (in_mode(state) && first > 0)
            .then(|| &state.queue.paths[first - 1])
            .into_iter();
        for path in ahead.chain(before) {
            if !out.contains(path) {
                out.push(path.clone());
            }
        }
    }
    out
}

/// Asks for the lyrics wanted that are not known yet, when what is wanted
/// changed; forgets those no longer wanted.
pub(crate) fn want_lyrics(state: &mut State, fx: &mut Vec<Effect>) {
    let wanted = lyrics_wanted(state);
    if wanted == state.karaoke.lyrics_wanted {
        return;
    }
    let k = &mut state.karaoke;
    k.lyrics
        .retain(|p, l| wanted.contains(p) && !matches!(l, SongLyrics::Failed(_)));
    k.written.retain(|p, _| wanted.contains(p));
    let ask: Vec<PathBuf> = wanted
        .iter()
        .filter(|p| !k.lyrics.contains_key(*p))
        .cloned()
        .collect();
    for path in &ask {
        k.lyrics.insert(path.clone(), SongLyrics::Pending);
    }
    k.lyrics_wanted = wanted;
    if !ask.is_empty() {
        fx.push(Effect::WantLyrics(ask));
    }
}

/// A song's lyrics arrived.
pub(crate) fn lyrics_arrived(state: &mut State, path: PathBuf, answer: Answer) {
    // Words timed by us: the speech model is here (fetched meanwhile).
    if let Answer::Found {
        timed: Some(timed), ..
    } = &answer
    {
        if timed.timing.detail == Detail::Words && timed.timing.by.is_some() {
            state.karaoke.model = ModelState::Ready;
        }
    }
    if state.karaoke.lyrics_wanted.contains(&path) {
        let mut lyrics = SongLyrics::from_answer(answer);
        // An answer for words other than the editor last wrote (edits since
        // changed or undone, its timing under way): what the song shows
        // stays, the editor open or not. The answer for them lands the
        // write: later answers are taken as they come.
        let k = &mut state.karaoke;
        if let (
            SongLyrics::Found {
                lyrics: words,
                shown,
                found,
            },
            Some(written),
        ) = (&mut lyrics, k.written.get(&path))
        {
            let landed = match written {
                Written::Edits(edits) => crate::core::lyric_edit::same_words(words, edits),
                // A text found (not the user's edits): its own text as found.
                Written::AsFound => found.as_ref().is_some_and(|f| **f == **words),
            };
            if landed {
                k.written.remove(&path);
            } else if let Some(SongLyrics::Found { shown: was, .. }) = k.lyrics.get(&path) {
                *shown = Arc::clone(was);
            }
        }
        k.lyrics.insert(path.clone(), lyrics);
        crate::core::lyric_edit::arrived(state, &path);
    }
}

/// The lyrics of the song at `index`, when known.
pub fn lyrics_of(state: &State, index: usize) -> Option<&SongLyrics> {
    state.karaoke.lyrics.get(state.queue.paths.get(index)?)
}

/// The lyrics shown for `path` once they are as they stay: found, their
/// words timed by the speech model (or as found, where there is no model
/// to time them); none before, or with no lyrics.
pub fn lyrics_settled<'a>(state: &'a State, path: &Path) -> Option<&'a Arc<Lyrics>> {
    match state.karaoke.lyrics.get(path)? {
        SongLyrics::Found { shown, .. }
            if shown.timing.detail == Detail::Words
                || state.karaoke.model == ModelState::Missing =>
        {
            Some(shown)
        }
        _ => None,
    }
}

/// Whether what was delivered of the lyrics of `path` is as it stays:
/// lyrics settled ([`lyrics_settled`]: a timing kept), or an answer of no
/// lyrics. What a job's being done falls back on before the worker tells it
/// ([`crate::core::job_done`]).
pub fn lyrics_answered(state: &State, path: &Path) -> bool {
    match state.karaoke.lyrics.get(path) {
        Some(SongLyrics::Found { .. }) => lyrics_settled(state, path).is_some(),
        Some(SongLyrics::Pending) | None => false,
        Some(_) => true,
    }
}

/// The speech model that times the words. Setup gets it before the player
/// starts ([`crate::setup`]); a player started without (tests) has none.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ModelState {
    /// Not found, and nowhere to fetch it to: the words are shown, not
    /// timed.
    #[default]
    Missing,
    /// Not here yet: fetched when first needed (unless the lyrics are kept
    /// offline).
    Coming,
    /// There.
    Ready,
}
