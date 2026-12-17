//! Lyrics of the tracks for karaoke: found in the background, and kept on
//! disk.
//!
//! A [`LyricsWorker`] thread looks up the tracks it is asked for, one at a
//! time, in this order:
//!
//! 1. the file's lyrics tag ([`jodel_lyrics::sources::TagSource`]);
//! 2. a `.lrc` file beside it ([`jodel_lyrics::sources::SidecarSource`]);
//! 3. what was fetched before, from the cache;
//! 4. LRCLIB ([`web::Lrclib`]): first the one record for the artist, title,
//!    album and length, then a search by title and artist. A record marked
//!    instrumental is kept as "no lyrics". Only when `online` is on.
//!
//! The web requests go one after another, at most one a second
//! ([`web::SPACING`]), with a `User-Agent` of `jodeldiplom/<version>` and
//! nothing about the user; a `429` (or `503`) answer is waited out for as
//! long as its `Retry-After` says, within reason, and asked again.
//!
//! The cache is a few files in each song's folder
//! ([`crate::store::song`], as the beat analysis's cache is):
//!
//! - `lyrics.lrc`: the text as fetched, after a `[source:...]` line, with
//!   when the source synced each line (LRCLIB's synced lyrics, an LRC
//!   file's times) as the scaffold the aligner checks and holds the lines
//!   near (`jodel_lyrics::scaffold`), never as the lines' own times;
//! - `lyrics.none`: "nothing found" or "instrumental", with when; asked
//!   again after [`store::ASK_AGAIN`];
//! - `lyrics.timed.lrc`: our own word times, as Enhanced LRC, with a header
//!   naming the source and the aligner, kept by
//!   [`store::Cache::store_timed`];
//! - `lyrics.edited.lrc`: our word times of edits by hand, named by the
//!   edits they were made with ([`store::store_edited`]).
//!
//! A song's lyrics confirmed by hand, saved or audited, are its record
//! ([`edits`]): the lookup returns it as it is, never timed again,
//! independent of the model and the cache. Explicit comparison takes live in
//! [`versions`].
//!
//! The modules: `finder` (a track's text looked up: [`Finder`]), `worker`
//! (the look-up thread, and where each answer goes from there),
//! `timing` (the timing and hearing thread, and the comparisons after),
//! [`web`] (the requests, LRCLIB), [`store`] (the cache), [`edits`] (the
//! edits kept), [`models`] (the models' files), [`timer`] (the speech
//! model's timing and the voice it times against), [`evidence`] (what is
//! kept of the voice), [`tracks`] (the inspector's vocal tracks),
//! `shining` (the shine's yardsticks prepared, on a thread of their own),
//! [`aligners`] (the aligners installed, and which run), [`versions`] (the
//! other aligners' timings, to compare).

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use jodel_lyrics::prepare::Text;
use jodel_lyrics::{lrclib, Lyrics, Maker, Source, Track};

pub mod aligners;
pub mod edits;
pub mod evidence;
mod finder;
pub mod models;
mod shining;
pub mod store;
pub mod timer;
mod timing;
pub mod tracks;
pub mod versions;
pub mod web;
mod worker;

pub use finder::{detected, here, stand, track_of, Check, Finder, Here, Stand};
pub use worker::LyricsWorker;

use web::{Http, Web};

use crate::core::prep::Words;
use crate::store::song::Songs;

/// How long a track whose look-up failed (the network, the service) is
/// not looked up on the web again.
const FAILED_PAUSE: Duration = Duration::from_secs(10 * 60);

/// Why a track's lyrics could not be looked up: the text kept for it is
/// of an older version ([`store::Kept::Outdated`]), to be fetched again,
/// and LRCLIB cannot be asked now.
pub const OUTDATED: &str =
    "the lyrics kept are to be fetched again, and LRCLIB cannot be asked now";

/// The answer for a track.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// Its lyrics, and our word times for them when they are kept.
    Found {
        /// The text, with the times it came with.
        lyrics: Lyrics,
        /// Our times, from the cache, when they were made from a text of
        /// the same source.
        timed: Option<Lyrics>,
        /// The text as found, where it is at hand: `lyrics` themselves for
        /// a text found; for the song's edits by hand, the text they were made
        /// from (none: not at hand, never guessed).
        found: Option<Box<Lyrics>>,
    },
    /// The track has no words.
    Instrumental,
    /// Nothing was found.
    NotFound,
    /// It could not be looked up (it may be on another try).
    Failed(String),
}

/// What came of Edit Mode's write of a song's edits by hand
/// ([`LyricsWorker::edited`]), by the write's number
/// ([`edits::EditsWrite::serial`]), told apart from the look-ups' answers
/// ([`Options::written`]).
#[derive(Clone, Debug, PartialEq)]
pub enum WriteAck {
    /// The edits asked to be kept were written, whole. The song is looked
    /// up with them next, as ever.
    Kept(u64),
    /// The edits asked to be forgotten (Revert) were set aside: nothing is
    /// looked up for it (the song shows its timing as detected, never timed
    /// again for it).
    Reverted(u64),
    /// The edits asked to be kept (or forgotten) could not be written: the
    /// song's file is as it was.
    NotSaved {
        /// The write's number.
        serial: u64,
        /// Why.
        why: String,
        /// Where what would have been written was left instead, where it
        /// could be ([`edits::UNSAVED`]).
        rescued: Option<std::path::PathBuf>,
    },
}

/// Reads a track's details from its path.
pub type Probe = dyn Fn(&Path) -> Option<Track> + Send + Sync;

/// How a [`LyricsWorker`] works. Its callbacks (`working`, `done`, `told`,
/// `audited`, `written`, and the answers delivered) may run under the
/// worker's queue lock, so what is told in one step stays in order with the
/// writes asked meanwhile: they must hand what they are told on (as the
/// player's outbox does) and never call into the [`LyricsWorker`].
#[derive(Clone)]
pub struct Options {
    /// The songs' folders the cache and the lyrics edited by hand are kept
    /// in ([`crate::store::dirs::Data::songs`]), if any.
    pub songs: Option<Songs>,
    /// Whether LRCLIB is asked (`karaoke_online` in the settings).
    pub online: bool,
    /// How web requests are made.
    pub http: Arc<dyn Http>,
    /// LRCLIB's address.
    pub base: String,
    /// How a track's details are read ([`track_of`]).
    pub probe: Arc<Probe>,
    /// What times the words of lyrics found without our times (`None`:
    /// nothing; they keep the times they came with).
    pub timer: Option<Arc<dyn WordTimer>>,
    /// Told when work on a file starts (`true`) and ends: a web look-up or
    /// a timing.
    pub working: Option<Arc<Working>>,
    /// Told when a file's lyrics are settled in the cache: found and timed
    /// by us (or found, with nothing to time them), none found, or the
    /// look-up failed (asked again later).
    pub done: Option<Arc<Done>>,

    /// Told of each step of a file's work as it begins and what it finds
    /// ([`crate::core::prep::Words`]): a look-up on LRCLIB, the words found
    /// (fetched now, or to be timed), heard, timed.
    pub told: Option<Arc<Told>>,
    /// Told whether a song's lyrics are audited by hand, each time its
    /// record is read or written (never where it cannot be read now).
    pub audited: Option<Arc<Audited>>,
    /// Told what came of each write of a song's edits by hand, in order
    /// with the answers (before the look-up a kept write brings).
    pub written: Option<Arc<Written>>,
    /// Told what a song's preparation of its vocal tracks came to (what
    /// Edit Mode's Inspect reads): kept whole and current (newly, or found
    /// so for the inspector's ask), or given up on this run, why.
    pub prepared: Option<Arc<Prepared>>,
    /// Told each time a song's preparation keeps its original singer's
    /// phrases, the shine's yardstick, measured now (what the karaoke reads
    /// in: [`crate::work::shine::ShineReader`]).
    pub shone: Option<Arc<Shone>>,
    /// Told when background lyrics extra work (`SHINE`, `VOICE_EVIDENCE`,
    /// `VOCAL_TRACKS`, `ALIGNMENT_TAKES`) clears or gives up on extras for a
    /// song (U2).
    pub extras_done: Option<Arc<ExtrasDone>>,
    /// The GPU's stages whose Karaoke mode the shine's preparation waits
    /// out (none: the process's, [`crate::work::stages::Stages::global`]).
    pub stages: Option<Arc<crate::work::stages::Stages>>,
}

/// Told that a song's shine's yardstick was kept.
pub type Shone = dyn Fn(&Path) + Send + Sync;

/// Told when background lyrics extra work finishes (`cleared`) or gives up
/// (`failed`) on non-blocking extras for a song (U2).
pub type ExtrasDone =
    dyn Fn(&Path, crate::work::status::Extras, crate::work::status::Extras) + Send + Sync;

/// Told what a song's preparation of its vocal tracks came to: kept, or
/// given up on this run (why).
pub type Prepared = dyn Fn(&Path, Result<(), String>) + Send + Sync;

/// Told what came of a write of a song's edits by hand.
pub type Written = dyn Fn(std::path::PathBuf, WriteAck) + Send + Sync;

/// Told when a file's lyrics are settled: how (for the queue's icons), and
/// which they are (what its story is made from).
pub type Done = dyn Fn(&Path, crate::core::SettledLyrics) + Send + Sync;

/// Told when work on a file starts (`true`) and ends.
pub type Working = dyn Fn(&Path, bool) + Send + Sync;

/// Told of a step of a file's work and what it finds.
pub type Told = dyn Fn(&Path, Words) + Send + Sync;

/// Told whether a file's lyrics are audited by hand.
pub type Audited = dyn Fn(&Path, bool) + Send + Sync;

impl Options {
    /// The player's own, without a cache (the player gives its own):
    /// the web through [`Web`], LRCLIB at [`lrclib::BASE`].
    pub fn new(online: bool) -> Options {
        Options {
            songs: None,
            online,
            http: Arc::new(Web::new()),
            base: lrclib::BASE.into(),
            probe: Arc::new(track_of),
            timer: None,
            working: None,
            done: None,
            told: None,
            audited: None,
            written: None,
            prepared: None,
            shone: None,
            extras_done: None,
            stages: None,
        }
    }
}

/// The lyrics of the track at `path` as the worker of `options` settled
/// them (never fetched nor timed here): its edits by hand, else its text
/// found here or kept, with our word times of it where they are kept and
/// still stand ([`Finder::lookup`] offline); none where it has none, why
/// not where they cannot be read now (its file, the look-up). What a
/// song's story is made from (`crate::work::story::worker`).
pub fn settled(options: &Options, path: &Path) -> Result<Option<Lyrics>, String> {
    let lrclib = web::Lrclib::new(Arc::clone(&options.http), options.base.clone());
    let finder = Finder {
        online: false,
        ..Finder::of(options, lrclib)
    };
    let track = (options.probe)(path).ok_or("its file could not be read")?;
    let (answer, edited, _) = finder.lookup(&track, store::now(), &|_| false, &|_| {});
    let song = options.songs.as_ref().and_then(|s| s.folder(path));
    made_from(&answer, song.as_deref(), edited)
}

/// What a song's story and look strengths are made from, of its lyrics'
/// `answer` (its edits by hand where `edited`), its folder `song`: our word
/// times; a timing kept of this very text but made otherwise (an older
/// aligner's: what is made from them waits on the words timed again, never
/// takes the text as found meanwhile); else the text as found. None where
/// it has none, why not where they cannot be read now.
pub(crate) fn made_from(
    answer: &Answer,
    song: Option<&Path>,
    edited: bool,
) -> Result<Option<Lyrics>, String> {
    match answer {
        Answer::Found {
            timed: Some(timed), ..
        } => Ok(Some(timed.clone())),
        Answer::Found { lyrics, .. } => {
            let kept = match song {
                Some(song) => store::timing(song, lyrics, edited, None)
                    .map_err(|e| format!("its timing could not be read: {e}"))?,
                None => None,
            };
            Ok(Some(
                kept.map_or_else(|| lyrics.clone(), |(timed, _)| timed),
            ))
        }
        Answer::Instrumental | Answer::NotFound => Ok(None),
        Answer::Failed(why) => Err(why.clone()),
    }
}
/// Times the words of lyrics against a track's voice.
pub trait WordTimer: Send + Sync {
    /// Whether it can run now (its model is there, or can be fetched).
    fn ready(&self) -> bool;

    /// What its timings are made by ([`jodel_lyrics::Timing::by`]): a kept
    /// timing by anything else (an older aligner) is made again.
    fn maker(&self) -> Maker;

    /// `lyrics` with each word timed against the voice of `path`, the text
    /// made as `text` lets it be ([`jodel_lyrics::prepare::text`]): a text
    /// found that does not fit what is sung gives way to the best fitting
    /// of LRCLIB's other texts of the song; a text edited by hand is timed
    /// as it is, its words moved by hand ([`jodel_lyrics::WordEdit::pin`])
    /// held where they were set, the rest fitted around them.
    fn time(&self, path: &Path, lyrics: &Lyrics, text: &Text) -> Result<Lyrics, String>;

    /// The words sung in the voice of `path`, heard by a speech recogniser
    /// (for a track no source has lyrics for): the text, its lines cut
    /// where the recogniser's punctuation (or a line's length) says
    /// ([`jodel_lyrics::lines::transcript_lyrics`]), and the text timed.
    /// Its source is [`jodel_lyrics::Source::Transcribed`]: no trusted source, so it may
    /// be wrong.
    fn transcribe(&self, _path: &Path) -> Result<(Lyrics, Lyrics), String> {
        Err("no speech recogniser".into())
    }

    /// Whether it may fetch what it is missing (the lyrics' online
    /// setting).
    fn set_online(&self, _online: bool) {}

    /// Times with `aligner` from now on ([`aligners::selected`]'s first):
    /// what its timings are made by ([`WordTimer::maker`]).
    fn set_aligner(&self, _aligner: &'static dyn jodel_lyrics::aligner::Aligner) {}

    /// The evidence of the voice of `path` its words are timed on: as kept
    /// in its folder, else gathered now (on the GPU) and kept. Preparation's
    /// alone (the timing thread's): never asked while a song is inspected.
    fn evidence(&self, _path: &Path) -> Result<evidence::KeptEvidence, String> {
        Err("no speech model".into())
    }

    /// Tells `prepared` each time it keeps a song's vocal tracks (as it
    /// times a song, its evidence gathered: [`tracks::keep`]).
    fn tell_prepared(&self, _prepared: Arc<Prepared>) {}
}

/// Timed heard lyrics with their lines made again where the words' timing
/// says they break ([`jodel_lyrics::lines::relined`]): the text (untimed) and
/// the timing.
pub fn relined(timed: &Lyrics) -> (Lyrics, Lyrics) {
    let timed = jodel_lyrics::lines::relined(timed);
    let mut text = timed.clone();
    text.drop_times();
    (text, timed)
}

/// The text found `text` and our timing `timed` of it as the song shows
/// them: heard lyrics with their lines made again where the timing breaks
/// them ([`relined`]), any other as they are. A look-up's answer and
/// Revert's song as detected ([`store::detected`]) alike.
pub(crate) fn as_shown(text: Lyrics, timed: Lyrics) -> (Lyrics, Lyrics) {
    match text.source {
        Source::Transcribed(_) => relined(&timed),
        _ => (text, timed),
    }
}

/// Why a transcription gave nothing: the voice sings too few words.
pub const TOO_LITTLE_HEARD: &str = "too little was heard";
#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: stand-in tracks, sidecar and kept lyrics files in a temporary folder"
)]
mod tests;
