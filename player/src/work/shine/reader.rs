//! The original singer's phrases read in for the song sung in Karaoke mode,
//! as its preparation kept them ([`super::prepare`]), on a thread of their
//! own (never the audio's, never holding up a frame): only read, never
//! measured here. It holds nothing of the song's voice nor of the GPU's.
//!
//! The karaoke asks for them only for words settled or saved (never a draft
//! of Edit Mode's not saved, nor a take shown in its place: those have no
//! shine until they are saved). A song whose phrases are not kept for the
//! words it shows and its melody ([`super::key`]) has none, and its
//! preparation is asked to measure those very words ([`Ask`]: before what
//! waits ahead); the karaoke is told once they stand
//! (`crate::core::Action::ShinePrepared`), and they are read in again.
//! Words not timed word by word have no shine: nothing is read nor asked
//! for them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Detail, Lyrics};
use jodel_rhythm::waveform::Waveform;

use crate::core::shine::Reference;
use crate::store::song::Songs;
use crate::work::outbox::Outbox;
use crate::work::Latest;

/// Asks a song's preparation to measure its phrases for the words the
/// karaoke shows on its melody, before what waits ahead (the lyrics' worker's:
/// [`crate::work::lyrics::LyricsWorker::shine_asker`]).
pub type Ask = Arc<AskFn>;

/// [`Ask`]'s function: the song, the words it shows and their melody.
pub type AskFn = dyn Fn(&Path, Arc<Lyrics>, Arc<Waveform>) + Send + Sync;

/// A song's notes, wanted with their reference: the song, the lyrics and
/// the waveform they are made from, and how often its preparation told it
/// kept as they were asked for (told since: read again).
#[derive(Clone, Debug)]
pub struct Made {
    /// The song.
    pub path: PathBuf,
    /// Its lyrics, as the karaoke shows them.
    pub lyrics: Arc<Lyrics>,
    /// Its waveform (its melody).
    pub waveform: Arc<Waveform>,
    /// How often preparation told the song sung's phrases kept
    /// (`crate::core::karaoke::KaraokeState::shine_kept`).
    pub kept: u64,
}

impl Made {
    /// Whether it is of these (the same lyrics and waveform, not copies),
    /// asked after as many tellings.
    fn is(&self, path: &Path, lyrics: &Arc<Lyrics>, waveform: &Arc<Waveform>, kept: u64) -> bool {
        self.path == path
            && Arc::ptr_eq(&self.lyrics, lyrics)
            && Arc::ptr_eq(&self.waveform, waveform)
            && self.kept == kept
    }
}

/// A reference read in (or not: none), for the notes `made` of.
pub struct Found {
    /// What the notes were made of.
    pub made: Made,
    /// The reference.
    pub reference: Option<Arc<Reference>>,
}

/// The thread reading references in, the last asked for at a time
/// ([`Latest`]).
pub struct ShineReader(Latest<Made, Found>);

impl ShineReader {
    /// A reader of the songs' folders in `songs` (none: nothing kept, so
    /// nothing read), asking preparation by `ask` for a song with none kept
    /// for its notes, telling `outbox` as each is read (and of one kept
    /// broken: [`crate::work::status::corrupt`]).
    pub fn new(songs: Option<Songs>, ask: Ask, outbox: Outbox) -> ShineReader {
        let notify = outbox.notify();
        ShineReader(Latest::new(
            move || {
                let mut seen = Seen::default();
                move |made| read(songs.as_ref(), &*ask, &outbox, made, &mut seen)
            },
            notify,
        ))
    }
    /// The reference wanted for `path`'s notes made from `lyrics` (settled
    /// or saved: what preparation may be asked to measure) and `waveform`,
    /// preparation having told the song sung's kept `kept` times (asked
    /// once for these).
    pub fn want(
        &mut self,
        path: &Path,
        (lyrics, waveform): (&Arc<Lyrics>, &Arc<Waveform>),
        kept: u64,
    ) {
        self.0.want(
            |a| a.is(path, lyrics, waveform, kept),
            || Made {
                path: path.to_owned(),
                lyrics: Arc::clone(lyrics),
                waveform: Arc::clone(waveform),
                kept,
            },
        );
    }

    /// A reference read since the last call, if one was.
    pub fn take(&self) -> Option<Found> {
        self.0.take()
    }
}

/// How [`read`] asks preparation (an [`Ask`], or a test's own).
pub(crate) type Asking<'a> = dyn Fn(&Path, Arc<Lyrics>, Arc<Waveform>) + 'a;

/// What the reader's thread remembers between reads: the last notes it
/// asked preparation for (asked at most once for the same lyrics and
/// waveform, however often preparation tells), and the last song it noted
/// had no words timed word by word (noted once).
#[derive(Default)]
pub(crate) struct Seen {
    asked: Option<(PathBuf, Arc<Lyrics>, Arc<Waveform>)>,
    noted: Option<PathBuf>,
}

impl Seen {
    /// Whether `made`'s notes are asked for now (not asked before).
    fn ask(&mut self, made: &Made) -> bool {
        let same = self.asked.as_ref().is_some_and(|(p, l, w)| {
            *p == made.path && Arc::ptr_eq(l, &made.lyrics) && Arc::ptr_eq(w, &made.waveform)
        });
        if !same {
            let what = (made.path.clone(), Arc::clone(&made.lyrics));
            self.asked = Some((what.0, what.1, Arc::clone(&made.waveform)));
        }
        !same
    }
}

/// `made`'s reference as kept in its folder in `songs` (its folder found by
/// the index alone: the song is not read for it); none kept for its notes,
/// its preparation asked by `ask` to measure its words on its melody (once
/// for these: [`Seen`]). None for words not timed word by word, nothing
/// read nor asked; one that cannot be read now is not asked for (nothing
/// is measured again for that).
pub(crate) fn read(
    songs: Option<&Songs>,
    ask: &Asking<'_>,
    outbox: &Outbox,
    made: Made,
    seen: &mut Seen,
) -> Found {
    let path = &made.path;
    let none = |made| Found {
        made,
        reference: None,
    };
    if made.lyrics.timing.detail != Detail::Words {
        if seen.noted.as_ref() != Some(path) {
            seen.noted = Some(path.clone());
            crate::trace::note(format_args!(
                "shine: {}: none, its words are not timed word by word",
                path.display()
            ));
        }
        return none(made);
    }
    let Some(song) = songs.and_then(|s| Some(s.folder_of(s.lookup(path)?))) else {
        crate::trace::note(format_args!(
            "shine: {}: none, the song has no folder here",
            path.display()
        ));
        return none(made);
    };
    let key = super::key(&made.lyrics, &made.waveform);
    let reference = match super::standing_checked(&song, &key) {
        Ok(super::StandingCheck::Standing(r)) => {
            crate::trace::note(format_args!(
                "shine: {} phrases of {} to shine on, as prepared",
                r.shining(),
                path.display()
            ));
            Some(Arc::new(r))
        }
        Ok(super::StandingCheck::Corrupt) => {
            crate::work::status::corrupt(
                &song,
                path,
                crate::work::status::Broken::Piece(crate::store::pieces::registry::SHINE),
                outbox,
            );
            if seen.ask(&made) {
                ask(path, Arc::clone(&made.lyrics), Arc::clone(&made.waveform));
            }
            None
        }
        Ok(super::StandingCheck::Missing) if seen.ask(&made) => {
            crate::trace::note(format_args!(
                "shine: {} not prepared for its words as shown: asked of its preparation",
                path.display()
            ));
            ask(path, Arc::clone(&made.lyrics), Arc::clone(&made.waveform));
            None
        }
        Ok(super::StandingCheck::Missing) => None,
        Err(e) => {
            crate::trace::note(format_args!(
                "shine: {}: its yardstick could not be read now: {e}",
                path.display()
            ));
            None
        }
    };
    Found { made, reference }
}
