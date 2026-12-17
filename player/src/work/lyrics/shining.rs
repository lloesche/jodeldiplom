//! The shine's yardsticks prepared: each song's original singer's phrases
//! measured and kept ([`crate::work::shine::prepare::keep`]) as it is
//! prepared, never as it is sung, on a thread of their own
//! ([`SHINER`]: their work is the CPU's, and waits for no model).
//!
//! A song is measured for words timed word by word, never anything else
//! (line-timed words have no shine), from three places:
//!
//! - its words as settled ([`Shining::settled`]: every answer settled goes
//!   by it, a text found and timed, one kept, a record saved or audited by
//!   hand, a Revert's timing as detected), in the lane it is wanted in;
//!   the same words settled again are not looked at again;
//! - the words the karaoke shows, where it found none kept for them
//!   ([`Shining::now`]: only words settled or saved, never a draft not
//!   saved), on the melody it shows them on, before what waits ahead. They
//!   are what the karaoke reads its yardstick by, so preparation measures
//!   exactly those (a record saved reads back a little otherwise than the
//!   draft shown after a Save);
//! - the song's analysis kept ([`Shining::analysed`]): its latest words
//!   (those the karaoke asked for, else those settled) looked at again on
//!   the melody kept, so a song analysed anew is prepared ahead.
//!
//! Words the karaoke asked for are never replaced by words settled after
//! them: those are the song's latest at once and are measured once the ask
//! stands. Words wait, held once, until they are measured or found kept
//! already; where that cannot be yet (the song's analysis or stems not
//! kept), they wait for the song's analysis. Nothing is measured while
//! Karaoke mode holds the card (no heavy work as a song is sung): the
//! thread waits, a measuring under way as the mode comes is cut short
//! between two hearings of the voice (nothing kept), and what was taken is
//! first again once the mode lets go; a song sung without its yardstick
//! kept has no shine while it is sung. Nothing here times or moves a word.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Detail, Lyrics};
use jodel_rhythm::waveform::Waveform;

use super::worker::Wanted;
use super::{Answer, ExtrasDone, Shone};
use crate::store::song::Songs;
use crate::work::shine::prepare::{self, Kept};
use crate::work::stages::Stages;
use crate::work::status::{Extra, Extras};
use crate::work::{Lane as Ask, Lanes, Queue};

/// The shine's preparation thread's name.
pub(super) const SHINER: &str = "lyrics-shine";

/// Where words to be measured come from.
#[derive(Clone, Debug)]
pub(super) enum Source {
    /// Settled (or looked at again for the analysis): on the melody kept.
    Settled,
    /// Asked for by the karaoke ([`Shining::now`]), with the melody it
    /// shows them on: measured on that one (its key the karaoke's by
    /// construction), and told once they stand, measured now or not (it
    /// reads them again then).
    Asked(Arc<Waveform>),
}

/// Words a song is to be measured for.
#[derive(Clone, Debug)]
pub(super) struct Words {
    /// The words, timed word by word.
    lyrics: Arc<Lyrics>,
    /// Where they come from.
    source: Source,
    /// Which words of the song these are ([`Shining::gens`]).
    gen: u64,
    /// The lane they were taken from ([`Shining::next`]): settled words cut
    /// short go back to its front.
    from: Ask,
}

impl Words {
    /// Whether the karaoke asked for them.
    fn asked(&self) -> bool {
        matches!(self.source, Source::Asked(_))
    }

    /// The melody the karaoke showed them on, where it asked.
    fn shown(&self) -> Option<&Waveform> {
        match &self.source {
            Source::Asked(waveform) => Some(waveform),
            Source::Settled => None,
        }
    }
}

/// What came of a measuring ([`Shining::done`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Measured and kept, or found standing.
    Stands,
    /// Not now (its analysis or stems not kept yet, a file not read now).
    NotYet,
}

/// The songs whose phrases are to be measured (`Wanted::shining`, where a
/// songs' folder keeps them).
#[derive(Default)]
pub(super) struct Shining {
    /// The songs to look at, wanted now and ahead.
    lanes: Lanes<PathBuf>,
    /// Each song's words still to be measured for: those waiting, and those
    /// that could not be yet.
    words: HashMap<PathBuf, Words>,
    /// Each song's latest words' generation: words taken to be measured
    /// are held again only while still the latest (never words forgotten
    /// or replaced meanwhile).
    gens: HashMap<PathBuf, u64>,
    /// The last generation given.
    serial: u64,
    /// Each song's words last settled, by their print
    /// ([`crate::work::shine::words_print`]): the same settled again are
    /// not looked at again (after a Save the karaoke shows the draft as it
    /// landed, which reads a little otherwise than the record settling
    /// again and again; the two would take turns in the one file).
    settled_print: HashMap<PathBuf, String>,
    /// Each song's latest words, the karaoke's or settled: what its
    /// analysis kept anew is looked at for ([`Shining::analysed`]).
    latest: HashMap<PathBuf, Arc<Lyrics>>,
    /// Each song's words settled while words the karaoke asked for wait or
    /// are measured, and whether the song was wanted then: held and queued
    /// once the ask stands (or is forgotten with the song).
    after: HashMap<PathBuf, (Arc<Lyrics>, bool)>,
    /// The song being measured now, and whether for words the karaoke asked
    /// for.
    measuring: Option<(PathBuf, bool)>,
}

impl Shining {
    /// The song at `path` settled as `answer` (`wanted`: now): its words as
    /// the karaoke shows them as they come (its timing, else the text
    /// found) to be measured for, where they are timed word by word and are
    /// not those it last settled with; in place of settled words waiting (a
    /// Save's), never of words the karaoke asked for (those it shows): those
    /// settled then wait for the ask to stand ([`Shining::after`]), and are
    /// the song's latest already. No words timed word by word: everything of the song forgotten, but
    /// words the karaoke asked for.
    pub(super) fn settled(&mut self, path: &Path, answer: &Answer, wanted: bool) {
        let measured_asked = (self.measuring.as_ref()).is_some_and(|(p, a)| p == path && *a);
        let asked = measured_asked || self.words.get(path).is_some_and(Words::asked);
        let shown = match answer {
            Answer::Found { lyrics, timed, .. } => Some(timed.as_ref().unwrap_or(lyrics)),
            _ => None,
        };
        let Some(shown) = shown.filter(|l| l.timing.detail == Detail::Words) else {
            if !asked {
                self.forget(path);
            }
            return;
        };
        let print = crate::work::shine::words_print(shown);
        if self.settled_print.get(path) == Some(&print) {
            return;
        }
        self.settled_print.insert(path.to_owned(), print);
        let lyrics = Arc::new(shown.clone());
        self.latest.insert(path.to_owned(), Arc::clone(&lyrics));
        if asked {
            self.after.insert(path.to_owned(), (lyrics, wanted));
            return;
        }
        self.hold(path, lyrics, Source::Settled);
        self.queue(path, wanted);
    }

    /// The karaoke found none kept for the song at `path` for `lyrics`, the
    /// words it shows (settled or saved), on `waveform`, the melody it
    /// shows them on: measured for those, before what waits ahead, in place
    /// of any waiting (words settled before them dropped). Words not timed
    /// word by word are never measured.
    pub(super) fn now(&mut self, path: &Path, lyrics: Arc<Lyrics>, waveform: Arc<Waveform>) {
        if lyrics.timing.detail != Detail::Words {
            return;
        }
        // Words settled before are older than those shown now.
        self.after.remove(path);
        self.latest.insert(path.to_owned(), Arc::clone(&lyrics));
        self.hold(path, lyrics, Source::Asked(waveform));
        self.queue(path, true);
    }

    /// The analysis of the song at `path` kept (its stems with it, its
    /// melody perhaps anew): its words that could not be measured yet
    /// looked at again, else its latest words, on the melody kept (found
    /// standing where it is the one they were measured on).
    pub(super) fn analysed(&mut self, path: &Path, wanted: bool) {
        if self.waits(path) {
            return;
        }
        if !self.words.contains_key(path) {
            let Some(lyrics) = self.latest.get(path).cloned() else {
                return;
            };
            self.hold(path, lyrics, Source::Settled);
        }
        self.queue(path, wanted);
    }

    /// Exactly `paths` wanted: a song waiting now that no longer is waits
    /// ahead, after those wanted.
    pub(super) fn want(&mut self, paths: &[PathBuf]) {
        let (now, gone): (VecDeque<_>, VecDeque<_>) =
            (self.lanes.lane(Ask::Now).drain(..)).partition(|p| paths.contains(p));
        *self.lanes.lane(Ask::Now) = now;
        self.lanes.lane(Ask::Ahead).extend(gone);
    }

    /// The songs got ready ahead (`keep`, by their places), those wanted
    /// (`wanted`) aside: any other let go of, everything of it forgotten.
    pub(super) fn prepare(&mut self, keep: &HashMap<PathBuf, usize>, wanted: &[PathBuf]) {
        let stays = |p: &PathBuf| keep.contains_key(p) || wanted.contains(p);
        self.lanes.lane(Ask::Ahead).retain(stays);
        self.words.retain(|p, _| stays(p));
        self.gens.retain(|p, _| stays(p));
        self.settled_print.retain(|p, _| stays(p));
        self.latest.retain(|p, _| stays(p));
        self.after.retain(|p, _| stays(p));
    }

    /// `lyrics` from `source` the song's latest words to measure.
    fn hold(&mut self, path: &Path, lyrics: Arc<Lyrics>, source: Source) {
        self.serial += 1;
        let gen = self.serial;
        self.gens.insert(path.to_owned(), gen);
        let words = Words {
            lyrics,
            source,
            gen,
            from: Ask::Now,
        };
        self.words.insert(path.to_owned(), words);
    }

    /// The next song to measure, with its words (taken: held no more but
    /// where [`Shining::done`] or [`Shining::put_back`] holds them again):
    /// marked as measured now.
    fn next(&mut self) -> Option<(PathBuf, Words)> {
        loop {
            let (path, from) = self.lanes.pop()?;
            if let Some(mut words) = self.words.remove(&path) {
                words.from = from;
                self.measuring = Some((path.clone(), words.asked()));
                return Some((path, words));
            }
        }
    }

    /// Whether `words` are still the song at `path`'s latest.
    fn current(&self, path: &Path, words: &Words) -> bool {
        self.gens.get(path) == Some(&words.gen)
    }

    /// The song at `path` measured now is done, as `outcome` says, for
    /// `words`: standing, they are held no more, and words settled while
    /// they were asked for are held and queued in their lane; not yet, they
    /// are held again for its analysis, while still its latest.
    fn done(&mut self, path: &Path, words: Words, outcome: Outcome) {
        self.measuring = None;
        let current = self.current(path, &words);
        match outcome {
            Outcome::Stands if current => {
                self.gens.remove(path);
                if let Some((lyrics, wanted)) = self.after.remove(path) {
                    self.hold(path, lyrics, Source::Settled);
                    self.queue(path, wanted);
                }
            }
            Outcome::NotYet if current => {
                self.words.insert(path.to_owned(), words);
            }
            Outcome::Stands | Outcome::NotYet => {}
        }
    }

    /// The song at `path`'s `words`, taken but not measured or cut short
    /// (Karaoke mode took the card): first again, while still its latest,
    /// the karaoke's before all, settled ones in the lane they came from.
    fn put_back(&mut self, path: &Path, words: Words) {
        self.measuring = None;
        if self.current(path, &words) {
            let lane = if words.asked() { Ask::Now } else { words.from };
            self.words.insert(path.to_owned(), words);
            self.unqueue(path);
            self.lanes.lane(lane).push_front(path.to_owned());
        }
    }

    /// Whether the song at `path` waits, in either lane.
    fn waits(&self, path: &Path) -> bool {
        self.lanes.waiting().any(|p| p == path)
    }

    /// The song at `path` queued (once) in the lane it is wanted in.
    fn queue(&mut self, path: &Path, wanted: bool) {
        self.unqueue(path);
        let lane = if wanted { Ask::Now } else { Ask::Ahead };
        self.lanes.lane(lane).push_back(path.to_owned());
    }

    /// The song at `path` waiting no more.
    fn unqueue(&mut self, path: &Path) {
        for lane in [Ask::Now, Ask::Ahead] {
            self.lanes.lane(lane).retain(|p| p != path);
        }
    }

    /// The song at `path` neither measured for nor waiting, its words
    /// forgotten.
    fn forget(&mut self, path: &Path) {
        self.words.remove(path);
        self.gens.remove(path);
        self.settled_print.remove(path);
        self.latest.remove(path);
        self.after.remove(path);
        self.unqueue(path);
    }

    /// The songs waiting, in order (now, then ahead).
    #[cfg(test)]
    pub(super) fn waiting(&self) -> Vec<PathBuf> {
        self.lanes.waiting().cloned().collect()
    }
}

/// The shine's preparation thread's loop ([`SHINER`]): each song waiting
/// in `queue` measured and kept in its folder in `songs`
/// ([`prepare::keep`]), `shone` told of each kept now, and of each the
/// karaoke asked for that stands. Nothing is measured while Karaoke mode
/// holds the card in `stages` (no heavy work as a song is sung): it waits;
/// what was taken as the mode came, or cut short by it, is first again
/// once it lets go. What cannot be now is noted, its words held for its
/// analysis; one that panics is noted, and the thread goes on. It ends
/// with its worker.
pub(super) fn prepare_shines(
    queue: &Queue<Wanted>,
    songs: &Songs,
    shone: &Shone,
    extras_done: &ExtrasDone,
    stages: &Stages,
) {
    let next = |w: &mut Wanted| w.shining.as_mut()?.next();
    let cut = || stages.sung();
    let shine = Extras::of(&[Extra::Shine]);
    loop {
        stages.wait_unsung();
        let Some((path, words)) = queue.next(next) else {
            return;
        };
        let keep = || match songs.folder(&path) {
            Some(song) => prepare::keep(&song, &words.lyrics, words.shown(), &cut),
            None => Err("the song has no folder here".into()),
        };
        let kept = match cut() {
            true => Ok(Ok(Kept::Cut)),
            false => std::panic::catch_unwind(std::panic::AssertUnwindSafe(keep)),
        };
        let outcome = match kept {
            Ok(Ok(Kept::Measured)) => {
                shone(&path);
                extras_done(&path, shine, Extras::NONE);
                Ok(Outcome::Stands)
            }
            Ok(Ok(Kept::Stood)) => {
                if words.asked() {
                    shone(&path);
                }
                extras_done(&path, shine, Extras::NONE);
                Ok(Outcome::Stands)
            }
            Ok(Ok(Kept::Cut)) => Err(None),
            Ok(Err(why)) => {
                extras_done(&path, Extras::NONE, shine);
                Err(Some(why))
            }
            Err(_) => {
                extras_done(&path, Extras::NONE, shine);
                Err(Some("measuring it panicked".to_owned()))
            }
        };
        queue.change(|w| {
            if let Some(s) = w.shining.as_mut() {
                match &outcome {
                    Ok(outcome) => s.done(&path, words, *outcome),
                    Err(None) => s.put_back(&path, words),
                    Err(Some(_)) => s.done(&path, words, Outcome::NotYet),
                }
            }
        });
        if let Err(Some(why)) = outcome {
            crate::trace::note(format_args!(
                "shine: {}: not prepared now: {why}",
                path.display()
            ));
        }
    }
}

#[cfg(test)]
mod tests;
