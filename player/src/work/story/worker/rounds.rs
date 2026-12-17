//! What the stories' thread keeps between rounds: what it is asked
//! ([`Asked`]), what it tried ([`Tried`]), and what comes after a round
//! ([`Next`]).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::{MOST_RETRY, RETRY};
use crate::core::StorySong;

/// What the thread is asked: the songs wanted, whether the first is the
/// song held to play, how many times they were asked for and when last,
/// how long it waits after an ask before it starts a round
/// ([`super::SETTLE`]), and the song the round under way began with.
pub(super) struct Asked {
    songs: Vec<StorySong>,
    held: bool,
    times: u64,
    at: Instant,
    pub(super) settle: Duration,
    begun: Option<StorySong>,
    forgotten: Vec<PathBuf>,
}

impl Asked {
    /// Nothing asked yet, a round waiting `settle` after each ask.
    pub(super) fn new(settle: Duration) -> Asked {
        Asked {
            songs: Vec::new(),
            held: false,
            times: 0,
            // Means nothing before the first ask: no round is due then.
            at: Instant::now(),
            settle,
            begun: None,
            forgotten: Vec::new(),
        }
    }

    /// Forgets cached finished/failed status for `path` so the next round
    /// re-evaluates it (e.g. after runtime corruption or missing extras).
    pub(super) fn forget(&mut self, path: PathBuf, now: Instant) {
        self.forgotten.push(path);
        self.times += 1;
        self.at = now;
    }

    /// Drains forgotten paths to clear from [`Tried`].
    pub(super) fn take_forgotten(&mut self) -> Vec<PathBuf> {
        std::mem::take(&mut self.forgotten)
    }

    /// `songs` asked for at `now`, the first `held` to play.
    pub(super) fn ask(&mut self, songs: Vec<StorySong>, held: bool, now: Instant) {
        self.songs = songs;
        self.held = held;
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
    /// has settled, the round under way begun with the first of them. Else
    /// when to look again besides the next ask: once
    /// the queue settles where a round is due, once a song is to be tried
    /// again where one is.
    pub(super) fn round_due(
        &mut self,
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
        self.begun = self.songs.first().cloned();
        Ok(self.songs.clone())
    }

    /// Whether `song` is still wanted, of the very same lyrics, in the
    /// round under way: none is where the round gives way
    /// ([`Asked::gives_way`]). Ignores `extras` changes so clearing `MOODS`
    /// mid-round never aborts an in-progress story build.
    pub(super) fn still(&self, song: &StorySong) -> bool {
        self.songs
            .iter()
            .any(|s| s.path == song.path && s.lyrics == song.lyrics)
            && !self.gives_way()
    }

    /// Whether the round under way gives way to the song held to play: one
    /// asked for (first) that the round did not begin with. Only that
    /// song cuts a round short (another order of the songs waits for the
    /// next, each model loaded once for them all); the round stops where
    /// it gives up a song no longer wanted, what it made kept, and the
    /// next begins with the song held.
    fn gives_way(&self) -> bool {
        let same_head = match (self.songs.first(), self.begun.as_ref()) {
            (Some(a), Some(b)) => a.path == b.path && a.lyrics == b.lyrics,
            (None, None) => true,
            _ => false,
        };
        self.held && !same_head
    }
}

/// What the thread keeps from round to round: the songs told ready (made,
/// or none for good) with the lyrics they were made of
/// ([`StorySong::lyrics`]), not looked at again for them; and the songs
/// left without their story now, each with its lyrics, when it is tried
/// again and how long it waited last ([`RETRY`]).
#[derive(Debug, Default)]
pub struct Tried {
    finished: HashMap<PathBuf, u64>,
    failed: HashMap<PathBuf, Failed>,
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

    /// Forgets any finished/failed record for `path` so the next round
    /// re-checks it.
    pub(super) fn forget(&mut self, path: &std::path::Path) {
        self.finished.remove(path);
        self.failed.remove(path);
    }

    /// `song` finished for its lyrics.
    pub(super) fn finish(&mut self, song: &StorySong) {
        self.failed.remove(&song.path);
        self.finished.insert(song.path.clone(), song.lyrics);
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
