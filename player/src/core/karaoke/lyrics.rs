//! The lyrics of the songs Karaoke is about: which are wanted, what is
//! known of each ([`SongLyrics`]), and the speech model that times their
//! words ([`ModelState`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Detail, Hand, Lyrics, Origin, Source};

use crate::core::lyric_edit::same_record;

use super::{in_mode, song_index, song_path, SONGS_AHEAD};
use crate::core::{Effect, Screen, Side, State};
use crate::work::lyrics::{Answer, WriteAck};

/// A write of Edit Mode's in flight, or one that failed
/// ([`super::KaraokeState::written`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Written {
    /// This hand work: the edits written, confirmed by hand, with their
    /// labels; whether this very write was kept
    /// ([`crate::work::lyrics::WriteAck::Kept`] of its number): only then
    /// does the record's answer land it (an answer to an earlier write of
    /// the same words does not).
    Edits {
        /// What was written.
        work: crate::work::lyrics::edits::HandWork,
        /// Whether it was kept.
        kept: bool,
    },
    /// Revert's: no edits, no labels; how the song was before it, put back
    /// where the write fails; and what lands it.
    Reverted {
        /// The song before it.
        before: Box<BeforeRevert>,
        /// What lands it.
        lands: Lands,
    },
    /// This hand work could not be written: kept as the song's draft and
    /// labels, to be saved again from Edit Mode, never let go of (a copy of
    /// what would have been written is beside the song's record too).
    Failed(crate::work::lyrics::edits::HandWork),
}

/// What lands a Revert's write ([`Written::Reverted`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lands {
    /// Its own answer ([`crate::work::lyrics::WriteAck::Reverted`]): the
    /// song shows its timing as detected and nothing is looked up for it;
    /// a look-up's answer meanwhile is from before it, dropped.
    ByAck,
    /// The first answer of the song looked up after it not confirmed by
    /// hand, whatever it is (found, none found, failed): without its timing
    /// as detected, the words as found are timed again.
    ByAnswer,
}

/// The song before a Revert ([`Written::Reverted`]): put back where its
/// write fails.
#[derive(Clone, Debug, PartialEq)]
pub struct BeforeRevert {
    /// The write's number ([`crate::work::lyrics::WriteAck::Reverted`]).
    pub serial: u64,
    /// Its lyrics as answered (its edits by hand), where known.
    pub answered: Option<Arc<jodel_lyrics::Lyrics>>,
    /// What its record held as last answered (an edit's save not yet
    /// kept is not that).
    pub saved: jodel_lyrics::Lyrics,
    /// What its record held of its labels (none: not known).
    pub labels: Option<Vec<crate::work::lyrics::edits::record::Label>>,
    /// A write that had failed before Revert, or not been kept yet, kept as
    /// the song's draft ([`Written::Failed`]): the song's again where
    /// Revert's fails too.
    pub failed: Option<crate::work::lyrics::edits::HandWork>,
    /// Whether that save was kept meanwhile ([`crate::work::lyrics::WriteAck::Kept`]
    /// of its number): then the record holds it.
    pub kept: bool,
    /// The Revert still waiting that this one carried forward from, by its
    /// number, and how the song is should that one land after all (its
    /// record set aside before this one is written).
    pub prior: Option<(u64, Box<BeforeRevert>)>,
}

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
    let timed = match (&shown.timing.origin, shown.timing.detail) {
        (
            Origin::Hand {
                status: Hand::Audited,
                ..
            },
            _,
        ) => "words audited by you".into(),
        (Origin::Hand { .. }, _) => "words timed by you".into(),
        (Origin::Aligner(by), Detail::Words) => format!("words timed ({})", by.name),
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

/// What a timing of a song's lyrics is, for its name where its takes are
/// chosen (Settings, Edit Mode and Inspect: [`TakeName::label`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TakeName {
    /// Confirmed by hand and audited.
    Audited,
    /// Confirmed by hand, saved.
    Saved,
    /// An aligner's, by its version.
    Aligner(u32),
    /// The source's own.
    Original,
}

impl TakeName {
    /// What the timing `l` is.
    pub fn of(l: &Lyrics) -> TakeName {
        match &l.timing.origin {
            Origin::Hand {
                status: Hand::Audited,
                ..
            } => TakeName::Audited,
            Origin::Hand { .. } => TakeName::Saved,
            Origin::Aligner(m) => TakeName::Aligner(m.version),
            Origin::Source => TakeName::Original,
        }
    }

    /// How the take is named wherever takes are shown (Settings, Edit Mode,
    /// Inspect).
    pub fn label(self) -> String {
        match self {
            TakeName::Audited => "Audited".into(),
            TakeName::Saved => "Saved".into(),
            TakeName::Aligner(version) => format!("Aligner v{version}"),
            TakeName::Original => "Original".into(),
        }
    }
}

/// The songs whose lyrics are wanted: while the tab or the mode shows, the one
/// playing (or held), then the next [`SONGS_AHEAD`] in the queue (in the
/// mode, the one before it after them: previous holds it, ready); while
/// Settings shows, the Karaoke tab's songs if it is active, else the current
/// song alone (for its version picker); while the Transition tab shows, its
/// tracks' ([`crate::core::transition::tab::lyrics_wanted`]).
pub fn lyrics_wanted(state: &State) -> Vec<PathBuf> {
    if let Some(paths) = crate::core::transition::tab::lyrics_wanted(state) {
        return paths;
    }
    if state.screen == Screen::Settings {
        if state.side != Side::Karaoke {
            return song_path(state)
                .map(Path::to_path_buf)
                .into_iter()
                .collect();
        }
    } else if !(state.keys_on(Side::Karaoke) || in_mode(state)) {
        return Vec::new();
    }
    let mut out: Vec<PathBuf> = Vec::new();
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
    k.lyrics.retain(|p, l| {
        (wanted.contains(p) || k.written.contains_key(p)) && !matches!(l, SongLyrics::Failed(_))
    });
    k.takes.retain(|p, _| wanted.contains(p));
    k.take_reads.retain(|p, _| wanted.contains(p));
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
pub(crate) fn lyrics_arrived(
    state: &mut State,
    path: PathBuf,
    answer: Answer,
    fx: &mut Vec<Effect>,
) {
    // Lyrics confirmed by hand are never replaced by a timing a worker
    // already had in flight, even of the same words at other times.
    let by_hand = |l: &Lyrics| l.timing.origin.hand().is_some();
    let pending = state.karaoke.written.get(&path);
    let mut revert_landed = false;
    let incoming = match &answer {
        Answer::Found { timed: Some(l), .. } => Some(l),
        _ => None,
    };
    match pending {
        Some(Written::Edits { work: expected, .. } | Written::Failed(expected)) => {
            // The record answered holds what was written: the same words
            // as confirmed (its status the record's).
            let Some(incoming) = incoming.filter(|l| same_record(l, &expected.lyrics)) else {
                return;
            };
            state.info(match incoming.timing.origin.hand() {
                Some(Hand::Audited) => "Audit saved",
                _ => "Edits saved",
            });
        }
        // A look-up's answer from before Revert (the edits it forgot): the
        // song shows its timing as detected, Revert's; nothing of it is
        // taken.
        Some(Written::Reverted {
            lands: Lands::ByAck,
            ..
        }) => return,
        // The song looked up after Revert: its first answer not confirmed
        // by hand lands it, whatever it is (none found, failed too).
        Some(Written::Reverted {
            lands: Lands::ByAnswer,
            ..
        }) => {
            if incoming.is_some_and(by_hand) {
                return;
            }
            revert_landed = true;
        }
        None => {
            if let Some(SongLyrics::Found { lyrics, .. }) = state.karaoke.lyrics.get(&path) {
                if by_hand(lyrics) && !incoming.is_some_and(by_hand) {
                    return;
                }
            }
        }
    }
    // Words timed by us: the speech model is here (fetched meanwhile).
    if let Answer::Found {
        timed: Some(timed), ..
    } = &answer
    {
        if timed.timing.detail == Detail::Words && timed.timing.origin.aligner().is_some() {
            state.karaoke.model = ModelState::Ready;
        }
    }
    if state.karaoke.lyrics_wanted.contains(&path) || state.karaoke.written.contains_key(&path) {
        let mut lyrics = SongLyrics::from_answer(answer);
        // An answer for words other than Edit Mode last saved (edits since
        // changed or undone, its timing under way): what the song shows
        // stays, Edit Mode on or not. The answer for them lands the write:
        // later answers are taken as they come.
        let k = &mut state.karaoke;
        if revert_landed {
            k.written.remove(&path);
            k.chosen_takes.remove(&path);
        }
        if let (
            SongLyrics::Found {
                lyrics: words,
                shown,
                ..
            },
            Some(written),
        ) = (&mut lyrics, k.written.get(&path))
        {
            let landed = match written {
                // Only once this very write was kept: an answer to an
                // earlier write of the same words (labels changed since)
                // leaves it in flight.
                Written::Edits { work, kept } => {
                    *kept && crate::core::lyric_edit::same_words(words, &work.lyrics)
                }
                Written::Failed(edits) => crate::core::lyric_edit::same_words(words, &edits.lyrics),
                // Dropped or landed above.
                Written::Reverted { .. } => false,
            };
            if landed {
                // The draft written stays as it is shown: the record holds
                // what was confirmed of it, nothing it shows is changed but
                // its status, as the record gives it.
                if let Some(Written::Edits { work, .. }) = k.written.remove(&path) {
                    let mut draft = work.lyrics;
                    draft.timing.origin = words.timing.origin.clone();
                    let draft = Arc::new(draft);
                    (*words, *shown) = (Arc::clone(&draft), draft);
                }
            } else if let Some(SongLyrics::Found { shown: was, .. }) = k.lyrics.get(&path) {
                *shown = Arc::clone(was);
            }
        }
        let found = matches!(lyrics, SongLyrics::Found { .. });
        let again = match (&lyrics, revert_landed) {
            (SongLyrics::Found { lyrics, .. }, true) => Some(Arc::clone(lyrics)),
            _ => None,
        };
        k.lyrics.insert(path.clone(), lyrics);
        if found {
            super::edit::takes::request_read(state, path.clone(), fx);
        }
        // Edit Mode on the song takes the words looked up after Revert
        // where its draft is still the edits.
        if let Some(again) = again {
            super::edit::reverted_again(state, &path, &again);
        }
        super::edit::arrived(state, &path);
    }
}

/// What came of Edit Mode's write of the song at `path` ([`WriteAck`]).
pub(crate) fn lyrics_written(state: &mut State, path: &Path, ack: WriteAck) {
    match ack {
        WriteAck::Kept(serial) => kept(state, path, serial),
        WriteAck::Reverted(serial) => reverted(state, path, serial),
        WriteAck::NotSaved {
            serial,
            why,
            rescued,
        } => not_saved(state, path, serial, (&why, rescued.as_deref())),
    }
}

/// The write waiting for an answer of the song at `path`, where it is the
/// one numbered `serial` (an answer to an earlier write, taken over by a
/// later one, is none of its).
fn waiting(state: &State, path: &Path, serial: u64) -> bool {
    match state.karaoke.written.get(path) {
        Some(Written::Edits { work, .. } | Written::Failed(work)) => work.serial == serial,
        Some(Written::Reverted { before, .. }) => before.serial == serial,
        None => false,
    }
}

/// Edit Mode's write `serial` for `path` could not be made, for `why` (an
/// earlier one's than the write waiting only said): a Revert's,
/// the song as it was before it put back (its edits as answered; Edit Mode
/// on it told what it had saved, its labels not saved, its draft the song
/// as detected, to save or undo); edits', kept as the song's draft to save
/// again ([`Written::Failed`], never let go of), with their labels, Edit
/// Mode on the song told neither is saved (what it last saved is what was
/// answered; the record's labels not known). Said, with where a copy of
/// them was left (`rescued`).
fn not_saved(state: &mut State, path: &Path, serial: u64, (why, rescued): (&str, Option<&Path>)) {
    let ours = waiting(state, path, serial);
    let k = &mut state.karaoke;
    let answered = match k.lyrics.get(path) {
        Some(SongLyrics::Found { lyrics, .. }) => Some(Arc::clone(lyrics)),
        _ => None,
    };
    let copy = rescued.map_or_else(String::new, |p| {
        format!(" A copy of your edits is in {}.", p.display())
    });
    let pending = if ours { k.written.remove(path) } else { None };
    let said = match pending {
        Some(Written::Reverted { mut before, .. }) => {
            // A save kept meanwhile is what the record holds.
            if let Some(work) = before.failed.take_if(|_| before.kept) {
                before.saved = work.lyrics.clone();
                before.labels = work.labels.clone();
                before.answered = Some(Arc::new(work.lyrics));
            }
            if let Some(SongLyrics::Found { shown, lyrics, .. }) = k.lyrics.get_mut(path) {
                if let Some(answered) = before.answered.take() {
                    *lyrics = answered;
                }
                *shown = lyrics.clone();
            }
            // A save that had failed before is the song's draft again.
            if let Some(work) = before.failed.take() {
                k.written.insert(path.to_owned(), Written::Failed(work));
            }
            super::edit::revert_failed(state, path, &before);
            format!("Could not save lyrics: {why}. Revert failed.")
        }
        Some(Written::Edits { work: draft, .. } | Written::Failed(draft)) => {
            k.written.insert(path.to_owned(), Written::Failed(draft));
            let edit = k.edit.as_deref_mut().filter(|e| e.editor.path == path);
            if let Some(edit) = edit {
                if let Some(answered) = answered {
                    edit.editor.saved = Lyrics::clone(&answered);
                }
                edit.labels.write_failed();
            }
            format!("Could not save lyrics: {why}.{copy} Retry with Save in Edit Mode.")
        }
        None => format!("Could not save lyrics: {why}.{copy}"),
    };
    state.info(said);
}

/// Revert's write `serial` of the song at `path` landed (its record set
/// aside): no write is waiting for it any more, where it is that very
/// write and it put the song's timing as detected in place (nothing is
/// looked up for it). One that has the song looked up after it waits for
/// its answer ([`Lands::ByAnswer`]).
fn reverted(state: &mut State, path: &Path, serial: u64) {
    // The Revert a later one carried forward from landed after all: the
    // song before the later one is as that one left it.
    if let Some(Written::Reverted { before, .. }) = state.karaoke.written.get_mut(path) {
        if before
            .prior
            .as_ref()
            .is_some_and(|(prior, _)| *prior == serial)
        {
            if let Some((_, own)) = before.prior.take() {
                **before = *own;
            }
            return;
        }
    }
    let by_ack = matches!(
        state.karaoke.written.get(path),
        Some(Written::Reverted {
            lands: Lands::ByAck,
            ..
        })
    );
    if by_ack && waiting(state, path, serial) {
        state.karaoke.written.remove(path);
        state.karaoke.chosen_takes.remove(path);
    }
}

/// Edit Mode's write `serial` of the song at `path` was kept: the write in
/// flight marked kept where it is that very write (the record's answer then
/// lands it); an earlier write's, nothing.
fn kept(state: &mut State, path: &Path, serial: u64) {
    match state.karaoke.written.get_mut(path) {
        Some(Written::Edits { work, kept }) if work.serial == serial => {
            *kept = true;
            state.karaoke.chosen_takes.remove(path);
        }
        // The save a Revert since took the place of: the record holds it
        // where that Revert fails.
        Some(Written::Reverted { before, .. })
            if before.failed.as_ref().is_some_and(|w| w.serial == serial) =>
        {
            before.kept = true;
        }
        _ => {}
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
