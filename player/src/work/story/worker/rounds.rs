//! What the stories' thread keeps between rounds: what it is asked
//! ([`Asked`]), what it tried ([`Tried`]), and what comes after a round
//! ([`Next`]).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::{MOST_RETRY, RETRY};
use crate::core::StorySong;

/// What the thread is asked: the songs wanted, how many times they were
/// asked for and when last, and how long it waits after an ask before it
/// starts a round ([`super::SETTLE`]).
pub(super) struct Asked {
    songs: Vec<StorySong>,
    times: u64,
    at: Instant,
    pub(super) settle: Duration,
}

impl Asked {
    /// Nothing asked yet, a round waiting `settle` after each ask.
    pub(super) fn new(settle: Duration) -> Asked {
        Asked {
            songs: Vec::new(),
            times: 0,
            // Means nothing before the first ask: no round is due then.
            at: Instant::now(),
            settle,
        }
    }

    /// `songs` asked for at `now`.
    pub(super) fn ask(&mut self, songs: Vec<StorySong>, now: Instant) {
        self.songs = songs;
        self.times += 1;
        self.at = now;
    }

    /// When the queue has settled: `settle` after the last ask.
    pub(super) fn settles(&self) -> Instant {
        self.at + self.settle
    }

    /// The songs for a round at `now`, after `next` and with the asks up
    /// to `seen` taken up (counted on to these): where one is due (asked
    /// anew, songs left for it, or a song to be tried again) and the queue
    /// has settled. Else when to look again besides the next ask: once
    /// the queue settles where a round is due, once a song is to be tried
    /// again where one is.
    pub(super) fn round_due(
        &self,
        next: Next,
        seen: &mut u64,
        now: Instant,
    ) -> Result<Vec<StorySong>, Option<Instant>> {
        let retry = next.due();
        let late = retry.is_some_and(|at| now >= at);
        if !(next == Next::Round || late || self.times != *seen) {
            return Err(retry);
        }
        if now < self.settles() {
            return Err(Some(self.settles()));
        }
        *seen = self.times;
        Ok(self.songs.clone())
    }

    /// Whether `song` is still wanted, of the very same lyrics.
    pub(super) fn still(&self, song: &StorySong) -> bool {
        self.songs.contains(song)
    }
}

/// What the thread keeps from round to round: the songs told ready (made,
/// or none for good) with the lyrics they were made of
/// ([`StorySong::lyrics`]), not looked at again for them; and the songs
/// left without their story now, each with its lyrics, when it is tried
/// again and how long it waited last ([`RETRY`]); and the songs made whose
/// SHARP Gaussians wait for a round that settles the queue (research mode).
#[derive(Debug, Default)]
pub struct Tried {
    finished: HashMap<PathBuf, u64>,
    failed: HashMap<PathBuf, Failed>,
    sharp_later: HashMap<PathBuf, u64>,
}

/// A song left without its story now ([`Tried`]).
#[derive(Clone, Copy, Debug)]
struct Failed {
    lyrics: u64,
    again: Instant,
    wait: Duration,
}

impl Tried {
    /// Whether `song` is left out of a round at `now`: finished for its
    /// lyrics, or left without its story now for them and not to be tried
    /// again yet.
    pub(super) fn rests(&self, song: &StorySong, now: Instant) -> bool {
        let failed = self.failed.get(&song.path);
        self.finished.get(&song.path) == Some(&song.lyrics)
            || failed.is_some_and(|f| f.lyrics == song.lyrics && now < f.again)
    }

    /// `song` finished for its lyrics.
    pub(super) fn finish(&mut self, song: &StorySong) {
        self.failed.remove(&song.path);
        self.finished.insert(song.path.clone(), song.lyrics);
    }

    /// `song`, finished, its SHARP Gaussians left for a round that settles
    /// the queue ([`Tried::sharp_now`]).
    pub(super) fn sharp_later(&mut self, song: &StorySong) {
        self.sharp_later.insert(song.path.clone(), song.lyrics);
    }

    /// Whether `song`'s SHARP Gaussians were left for now (for its very
    /// lyrics), no longer left once asked.
    pub(super) fn sharp_now(&mut self, song: &StorySong) -> bool {
        self.sharp_later.remove(&song.path) == Some(song.lyrics)
    }

    /// `song` left without its story now at `now`: how long it is left
    /// out ([`RETRY`], twice the last for the same lyrics, at most
    /// [`MOST_RETRY`]).
    pub(super) fn fail(&mut self, song: &StorySong, now: Instant) -> Duration {
        let wait = match self.failed.get(&song.path) {
            Some(f) if f.lyrics == song.lyrics => (f.wait * 2).min(MOST_RETRY),
            _ => RETRY,
        };
        let failed = Failed {
            lyrics: song.lyrics,
            again: now + wait,
            wait,
        };
        self.failed.insert(song.path.clone(), failed);
        wait
    }

    /// When the first of `songs` left without its story now for its
    /// lyrics is to be tried again.
    pub(super) fn due<'a>(&self, songs: impl Iterator<Item = &'a StorySong>) -> Option<Instant> {
        let failed = |s: &StorySong| self.failed.get(&s.path).filter(|f| f.lyrics == s.lyrics);
        songs.filter_map(|s| failed(s).map(|f| f.again)).min()
    }
}

/// What comes after a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Nothing, until the songs wanted change.
    Wait,
    /// Another round at once: it left songs for the next.
    Round,
    /// Another round then (or once the songs wanted change): a song left
    /// without its story now is to be tried again.
    At(Instant),
}

impl Next {
    /// When the thread is to go on by itself, where it is not asked anew
    /// first.
    fn due(self) -> Option<Instant> {
        match self {
            Next::At(at) => Some(at),
            Next::Wait | Next::Round => None,
        }
    }
}
