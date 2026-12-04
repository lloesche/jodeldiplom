//! Changes to the queue while it plays ([`crate::Command::Remove`],
//! [`crate::Command::Move`], [`crate::Command::Arrange`]): every index
//! the engine holds (the track playing and the one waiting, a switch, a
//! transition and its next track, the cues still to be heard) is moved
//! along with its track, so playback goes on as it was. Each first hears
//! what the clock has reached, so it works from what is heard. The track being heard, removed, gives way to the one after it; a
//! track decoded ahead of it and not heard yet goes without a break in it.

use std::path::PathBuf;

use super::api::Event;
use super::arrange::arrange;
use super::cues::CueEvent;
use super::Engine;
use crate::error::Error;

/// What follows the track heard, decided once its last frame is written
/// (its end queued) and no transition is under way.
struct Decided {
    /// The track heard (its index before the queue changed).
    heard: usize,
    /// Where the cues of what follows begin in the queue of cues (none:
    /// nothing of it is queued).
    start: Option<usize>,
    follow: Follow,
}

/// What was decided to follow the track heard (indices before the queue
/// changed).
enum Follow {
    /// This track, decoded ahead or waiting for the output to play out.
    Track(usize),
    /// This track, held for ([`crate::Command::HoldAtEnd`]).
    Held(usize),
    /// Nothing: the queue ends after it (`last`, its last index then).
    End { last: usize },
}

impl Decided {
    /// Whether it still holds once the queue changed by `map` (the track
    /// heard at `now` in the queue of `len` tracks): the tracks from the one
    /// heard to the one decided follow it as they did, and at the queue's
    /// end nothing more follows them.
    fn still_follows(&self, map: &dyn Fn(usize) -> Option<usize>, now: usize, len: usize) -> bool {
        let heard = self.heard;
        let last = match self.follow {
            Follow::Track(next) | Follow::Held(next) => next,
            Follow::End { last } => last,
        };
        let run = (heard + 1..=last).all(|i| map(i) == Some(now + i - heard));
        run && match self.follow {
            Follow::End { last } => len == now + 1 + (last - heard),
            Follow::Track(_) | Follow::Held(_) => true,
        }
    }
}
/// What a track removed is to playback.
enum Removed {
    /// Decoded ahead of the track heard and not heard yet: its start is
    /// queued (the cue at this place in the queue of cues; `None`: it
    /// waits for the output to play out, nothing of it written).
    Ahead { start: Option<usize> },
    /// Heard, or about to be (playback is not under way to it from a
    /// track heard).
    Heard,
    /// Anything else: only the indices move.
    Other,
}

impl Engine {
    /// [`crate::Command::Remove`].
    pub(super) fn remove_track(&mut self, index: usize) {
        if index >= self.queue.len() {
            // Nothing to do; the queue is said all the same (a frontend may
            // wait for it).
            return self.emit_queue();
        }
        self.fire_cues();
        match self.removed(index) {
            Removed::Ahead { start } => self.remove_ahead(index, start),
            Removed::Heard => {
                // What is heard (or about to be) goes: the track after it
                // plays, from its start, as the next track key would. Only
                // a track heard ends; the jump ends any other heard.
                self.queue.remove(index);
                if self.heard.as_ref().is_some_and(|h| h.index == index) {
                    self.emit(Event::TrackEnded {
                        index,
                        finished: false,
                    });
                    self.heard = None;
                }
                self.emit_queue();
                if index < self.queue.len() {
                    self.paused = false;
                    self.jump(index, 0.0);
                } else {
                    self.stop(true);
                }
            }
            Removed::Other => {
                self.queue.remove(index);
                self.reindex(&gone(index));
                self.emit_queue();
            }
        }
        debug_assert!(self.indices_name_their_tracks(), "a stale index");
    }

    /// What track `index` is to playback, from the timeline: ahead when a
    /// track other than it is heard, no transition is under way, and its
    /// start is queued or it is the track waiting; heard when it is heard,
    /// playing, waiting or a transition's committed next track.
    fn removed(&self, index: usize) -> Removed {
        let heard = self.heard.as_ref().map(|h| h.index);
        let start = self
            .cues
            .position(|e| matches!(e, CueEvent::Started(s, _) if s.index == index));
        let waiting = self.next.as_ref().is_some_and(|t| t.index == index);
        let other_heard = heard.is_some_and(|h| h != index);
        if other_heard && !self.transition_running() && (start.is_some() || waiting) {
            return Removed::Ahead { start };
        }
        let playing = self.head.playing.as_ref().map(|t| t.index);
        let waiting = self.next.as_ref().map(|t| t.index);
        // A transition's next track handed over to, or being handed over
        // to, is heard whatever the queue says: as the track on air.
        let committed = self.committed();
        if [heard, playing, waiting, committed].contains(&Some(index)) {
            Removed::Heard
        } else {
            Removed::Other
        }
    }

    /// Removes track `index`, decoded ahead ([`Removed::Ahead`]): the queue
    /// is said first. Then what was written from its start on is taken
    /// back, and the track after it follows the one heard from there, as
    /// if it had been next all along (held there with
    /// [`crate::Command::HoldAtEnd`]); the heard one plays to its end. The
    /// output gives back all but what the device keeps (a few of its
    /// buffers, for one on a mixer's input): what it keeps of the removed
    /// track is heard after the heard one's end, the next track after it.
    fn remove_ahead(&mut self, index: usize, start: Option<usize>) {
        self.queue.remove(index);
        self.reindex(&gone(index));
        self.emit_queue();
        // Every cue from its start on is its own or a later track's.
        self.follow_anew(start, index);
    }

    /// What follows the track heard, written to its end, is decided again:
    /// the cues from the one at `start` on go (all are of what was to
    /// follow it), what was written from that cue's frame on is taken back,
    /// what was decoded or waiting for it is dropped, and track `next`
    /// follows the track heard from there ([`Engine::after_end`]).
    fn follow_anew(&mut self, start: Option<usize>, next: usize) {
        let from = start.map(|i| self.cues.cut_at(i));
        let mut end = 0;
        if let Some(out) = self.head.out.as_mut() {
            let written = out.output.written();
            let back = from.map_or(0, |from| written.saturating_sub(from));
            if back > 0 {
                if let Err(e) = out.output.retract(back) {
                    return self.fail(None, e.into());
                }
            }
            end = out.output.written();
        }
        self.drop_underway();
        self.finishing = false;
        self.tail = None;
        if let Err(error) = self.after_end(next, end) {
            self.fail(None, error);
        }
    }

    /// [`crate::Command::Arrange`]: the queue given anew ([`super::arrange`]
    /// says where each track goes), every index the engine holds moved
    /// along with its track; the track heard plays on as it was, and so
    /// does one committed to follow it (a transition's next track handed
    /// over to, or being handed over to), both kept in the queue if the list
    /// leaves them out. What follows the track heard, decided already (its
    /// last frame written: the next track decoded ahead or waiting, held
    /// for, or the queue's end), stays when the same tracks still follow
    /// it, and is decided again from the new queue otherwise. A transition
    /// follows its tracks or is called off ([`Engine::reindex_transition`]).
    /// The queue is said once.
    pub(super) fn arrange(&mut self, paths: Vec<PathBuf>) {
        // What the clock has reached is heard before anything is decided:
        // the track anchored on is the one reported.
        self.fire_cues();
        let current = self.anchor();
        let decided = self.decided();
        let ahead = self.next.as_ref().or(self.head.playing.as_ref());
        let ahead = ahead.map(|t| t.index).filter(|&i| Some(i) != current);
        let pinned: Vec<usize> = current
            .into_iter()
            .chain(self.committed().filter(|&i| Some(i) != current))
            .collect();
        let mut a = arrange(&self.queue, paths, &pinned, ahead);
        self.queue = std::mem::take(&mut a.queue);
        self.reindex(&|i| a.to(i));
        self.emit_queue();
        self.follow_again(decided, &|i| a.to(i));
        debug_assert!(self.indices_name_their_tracks(), "a stale index");
    }

    /// The track a queue given anew is anchored on: the one heard (as the
    /// queue reports it), or, nothing heard yet, the one installed whose
    /// start is still to be heard.
    fn anchor(&self) -> Option<usize> {
        let heard = self.heard.as_ref().map(|h| h.index);
        heard.or(self.head.playing.as_ref().map(|t| t.index))
    }

    /// After the queue changed by `map`, what follows the track heard:
    /// decided already (`decided`, from before the change), it stays when
    /// the same tracks still follow it, and is decided again from the new
    /// queue otherwise; not decided yet, the queue that had played out runs
    /// on when there is a track after now ([`Engine::run_on`]).
    fn follow_again(&mut self, decided: Option<Decided>, map: &dyn Fn(usize) -> Option<usize>) {
        let Some(decided) = decided else {
            return self.run_on();
        };
        let Some(now) = map(decided.heard) else {
            // Both callers keep the track heard; were it gone, nothing that
            // followed it can stay: the queue ends after it.
            debug_assert!(false, "the track heard is always kept");
            return self.follow_anew(decided.start, self.queue.len());
        };
        if !decided.still_follows(map, now, self.queue.len()) {
            self.follow_anew(decided.start, now + 1);
        }
    }

    /// What follows the track heard, when its last frame is written (its
    /// end is queued) and no transition is under way.
    fn decided(&self) -> Option<Decided> {
        let heard = self.heard.as_ref()?.index;
        if self.transition_running() {
            return None;
        }
        let ended = self
            .cues
            .position(|e| matches!(e, CueEvent::Ended { index } if *index == heard))?;
        let start = (ended + 1 < self.cues.len()).then_some(ended + 1);
        let held = self.cues.find_map(|e| match e {
            CueEvent::Held { index } => Some(*index),
            _ => None,
        });
        let next = self.next.as_ref().or(self.head.playing.as_ref());
        let next = next.map(|t| t.index).filter(|&i| i != heard);
        let follow = match (next, held) {
            (Some(next), _) => Follow::Track(next),
            (None, Some(next)) => Follow::Held(next),
            (None, None) => Follow::End {
                last: self.queue.len() - 1,
            },
        };
        Some(Decided {
            heard,
            start,
            follow,
        })
    }

    /// Whether every queue index the engine holds names its own track, by
    /// its file and, where the engine knows which track it is, by identity
    /// (so a stale index onto another copy of the same file is caught): the
    /// tracks decoded, the one heard, the cues to be heard (each start by
    /// its file; each end that of the track started last before it, or of
    /// the one heard; a hold within the queue), the queue's last track
    /// played, and a transition's tracks. For `debug_assert!` only.
    fn indices_name_their_tracks(&self) -> bool {
        let names = |index: usize, path: &std::path::Path| {
            self.queue.get(index).map(PathBuf::as_path) == Some(path)
        };
        let parked = self.desk.as_deref().and_then(|p| p.playing.as_ref());
        let switch = self.head.switch.as_ref().map(|s| &s.track);
        let tracks = [
            self.head.playing.as_ref(),
            self.next.as_ref(),
            parked,
            switch,
        ];
        let decoded = tracks
            .iter()
            .flatten()
            .all(|t| names(t.index, &t.info.path) && t.held.events().all(|e| self.cue_names(e)));
        let heard = self.heard.as_ref();
        let heard_ok = heard.is_none_or(|h| names(h.index, &h.info.path));
        let mut last = heard.map(|h| h.index);
        let cues_ok = self.cues.events().all(|e| {
            match e {
                CueEvent::Started(s, _) => last = Some(s.index),
                CueEvent::Ended { index } if last.is_some_and(|l| l != *index) => return false,
                _ => {}
            }
            self.cue_names(e)
        });
        let tail_ok = self.tail.is_none_or(|t| t < self.queue.len());
        decoded && heard_ok && cues_ok && tail_ok && self.plan_names_its_tracks()
    }

    /// Whether a cue's index names its track: a start (and how it is
    /// heard) by its file, an end or a hold within the queue.
    fn cue_names(&self, event: &CueEvent) -> bool {
        let names = |index: usize, path: &std::path::Path| {
            self.queue.get(index).map(PathBuf::as_path) == Some(path)
        };
        match event {
            CueEvent::Started(s, h) => names(s.index, &s.info.path) && names(h.index, &h.info.path),
            CueEvent::Heard(h) => names(h.index, &h.info.path),
            CueEvent::Ended { index } | CueEvent::Held { index } => *index < self.queue.len(),
            _ => true,
        }
    }
    /// [`crate::Command::Enqueue`], [`crate::Command::Arrange`],
    /// [`crate::Command::Move`]: when the queue had played out to its end
    /// and the last track is still playing out, playback goes on gaplessly
    /// with the track after it, if there is one now.
    pub(super) fn run_on(&mut self) {
        if !self.finishing || self.next.is_some() {
            return;
        }
        let Some(last) = self.tail.filter(|&last| last + 1 < self.queue.len()) else {
            return;
        };
        self.tail = None;
        self.cues.retract(0, |e| matches!(e, CueEvent::QueueEnded));
        self.finishing = false;
        let end = self.head.out.as_ref().map_or(0, |o| o.output.written());
        if let Err(error) = self.after_end(last + 1, end) {
            self.fail(None, error);
        }
    }

    /// What follows a track whose last frame is written by output frame
    /// `end`: with [`crate::Command::HoldAtEnd`], track `next` waits to be
    /// started (playback stops once the track is heard to its end);
    /// otherwise playback goes on with it.
    pub(super) fn after_end(&mut self, next: usize, end: u64) -> Result<(), Error> {
        if self.hold && next < self.queue.len() {
            self.cues.push(end, CueEvent::Held { index: next });
            self.tail = None;
            self.finishing = true;
            return Ok(());
        }
        self.advance(next, end)
    }

    /// [`crate::Command::Move`]: as [`Engine::arrange`] for the one track
    /// moved (what follows the track heard decided again if another track
    /// follows it now).
    pub(super) fn move_track(&mut self, from: usize, to: usize) {
        let len = self.queue.len();
        if from >= len || to >= len || from == to {
            return self.emit_queue();
        }
        self.fire_cues();
        let decided = self.decided();
        let path = self.queue.remove(from);
        self.queue.insert(to, path);
        let moved = |i: usize| {
            Some(if i == from {
                to
            } else if from < to && i > from && i <= to {
                i - 1
            } else if to < from && i >= to && i < from {
                i + 1
            } else {
                i
            })
        };
        self.reindex(&moved);
        self.emit_queue();
        self.follow_again(decided, &moved);
        debug_assert!(self.indices_name_their_tracks(), "a stale index");
    }

    /// Moves every queue index the engine holds by `map` (`None`: that
    /// track is gone; nothing it held can stay).
    fn reindex(&mut self, map: &dyn Fn(usize) -> Option<usize>) {
        let keep = |i: usize| map(i).unwrap_or(i);
        // A transition's next track on the parked head too (its plan
        // follows in eindex_transition).
        let parked = self.desk.as_deref_mut().and_then(|p| p.playing.as_mut());
        for track in [self.head.playing.as_mut(), self.next.as_mut(), parked]
            .into_iter()
            .flatten()
        {
            track.index = keep(track.index);
            track.held.reindex(map);
        }
        if let Some(switch) = &mut self.head.switch {
            switch.track.index = keep(switch.track.index);
        }
        if let Some(heard) = &mut self.heard {
            heard.index = keep(heard.index);
        }
        self.tail = self.tail.and_then(map);
        self.cues.reindex(map);
        self.reindex_jumps(map);
        self.reindex_transition(map);
    }
}

/// The queue indices once track `index` is removed (`None`: that track).
fn gone(index: usize) -> impl Fn(usize) -> Option<usize> {
    move |i| match i.cmp(&index) {
        std::cmp::Ordering::Less => Some(i),
        std::cmp::Ordering::Equal => None,
        std::cmp::Ordering::Greater => Some(i - 1),
    }
}
