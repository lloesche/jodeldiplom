//! The queue given anew while it plays ([`Command::Arrange`]): the track
//! heard plays on, on the one stream, never cut or padded, and what
//! follows it is the new queue's: the same order, upcoming tracks
//! reordered, taken out and put back, the track heard moved, left out
//! (it stays where its old index falls), repeated paths (the nearest is
//! it), an empty list; the next track decoded ahead or waiting for
//! another rate kept or decided again, held at the end, and paused.
//! [`Command::Move`] decides what follows again the same way.

use crate::common;

use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use jodel_output::{SampleFormat, SimClock};
use jodel_playback::{Captures, Command, Event, MemoryTarget, PlayState, Player, PlayerOptions};
use jodel_testkit::TempDir;

const RATE: u32 = 44_100;

/// `frames` stereo frames of one value, as a 24-bit WAV at `rate`.
fn level_wav(path: &std::path::Path, rate: u32, frames: usize, value: i32) -> Vec<i32> {
    let samples = vec![value; frames * 2];
    write_wav(path, rate, 2, &samples);
    samples
}

/// A player, its tracks (by letter: `paths[k]` and `samples[k]` are the
/// `k`th letter's) and what the device got.
struct Run {
    _dir: TempDir,
    paths: Vec<PathBuf>,
    samples: Vec<Vec<i32>>,
    player: Option<Player>,
    events: Receiver<Event>,
    captures: Captures,
}

impl Run {
    fn player(&self) -> &Player {
        self.player.as_ref().expect("not closed")
    }

    /// The player goes (and the device's streams are closed).
    fn close(&mut self) {
        self.player = None;
    }

    /// The files of `letters`, in that order.
    fn files(&self, letters: &str) -> Vec<PathBuf> {
        letters
            .chars()
            .map(|c| self.paths[letter(c)].clone())
            .collect()
    }

    /// The samples of `letters` one after the other.
    fn heard(&self, letters: &str) -> Vec<i32> {
        letters
            .chars()
            .flat_map(|c| self.samples[letter(c)].iter().copied())
            .collect()
    }

    /// The tracks heard: their index then and their letter.
    fn started(&self, seen: &[Event]) -> Vec<(usize, char)> {
        started_paths(seen)
            .into_iter()
            .map(|(i, p)| (i, self.name(&p)))
            .collect()
    }

    fn name(&self, path: &PathBuf) -> char {
        let k = self.paths.iter().position(|p| p == path).expect("a track");
        char::from(b'a' + k as u8)
    }

    /// Every queue said, as letters, and the track heard then.
    fn queues(&self, seen: &[Event]) -> Vec<(String, Option<usize>)> {
        seen.iter()
            .filter_map(|e| match e {
                Event::QueueChanged { queue, current } => {
                    Some((queue.iter().map(|p| self.name(p)).collect(), *current))
                }
                _ => None,
            })
            .collect()
    }
}

fn letter(c: char) -> usize {
    usize::from(c as u8 - b'a')
}

/// The files of `letters` in `dir`, each a level of its own, `frames`
/// long at 44.1 kHz (as long at 48 kHz, for the letters in `at_48`).
fn files(
    dir: &TempDir,
    letters: &str,
    frames: usize,
    at_48: &str,
) -> (Vec<PathBuf>, Vec<Vec<i32>>) {
    letters
        .chars()
        .enumerate()
        .map(|(k, c)| {
            let path = dir.join(format!("{c}.wav"));
            let rate = if at_48.contains(c) { 48_000 } else { RATE };
            let value = (k as i32 + 1) << 18;
            let samples = level_wav(&path, rate, frames * rate as usize / RATE as usize, value);
            (path, samples)
        })
        .unzip()
}

/// Checks the one stream the device got against `heard`: nothing cut,
/// padded or reopened.
fn heard_exactly(captures: &Captures, heard: &[i32]) {
    let streams = captured(captures);
    assert_eq!(streams.len(), 1, "one stream, never reopened");
    let bytes = &streams[0].1;
    let want = device_bytes(heard, SampleFormat::S24In32Low);
    let first = bytes.iter().zip(&want).position(|(x, y)| x != y);
    assert_eq!(first.map(|i| i / 8), None, "the first frame heard wrong");
    assert_eq!(bytes.len() / 8, heard.len() / 2, "nothing cut or padded");
}

// On a gated device: the track heard is being decoded (half of it
// written), nothing after it decided yet.

/// The files `letters` (a second each), the queue `queue` of them loaded
/// and track `play` playing, half a second of it written.
fn gated(name: &str, letters: &str, queue: &str, play: usize) -> (Run, Arc<Gate>) {
    let dir = TempDir::new(name);
    let (paths, samples) = files(&dir, letters, RATE as usize, "");
    let (target, captures, gate) = GatedTarget::new(caps(&[RATE], &[SampleFormat::S24In32Low]));
    let (player, events) = Player::new(Box::new(target), PlayerOptions::default());
    let run = Run {
        _dir: dir,
        paths,
        samples,
        player: Some(player),
        events,
        captures,
    };
    run.player().load(run.files(queue)).unwrap();
    gate.allow(u64::from(RATE) / 2);
    run.player().play(play).unwrap();
    gate.wait_written(u64::from(RATE) / 2);
    (run, gate)
}

/// Gives the queue as `letters`, then lets everything play: the events
/// from the start.
fn arrange_and_play(r: &Run, gate: &Gate, letters: &[&str]) -> Vec<Event> {
    for l in letters {
        r.player().arrange(r.files(l)).unwrap();
    }
    gate.allow_all();
    until_queue_end(&r.events)
}

/// The last position's track index.
fn last_position(seen: &[Event]) -> Option<usize> {
    seen.iter()
        .filter_map(|e| match e {
            Event::Position(p) => Some(p.index),
            _ => None,
        })
        .next_back()
}

#[test]
fn the_same_order_changes_nothing() {
    let (mut r, gate) = gated("arrange-same", "abc", "abc", 0);
    let seen = arrange_and_play(&r, &gate, &["abc"]);
    r.close();
    assert_eq!(
        r.queues(&seen),
        [("abc".into(), None), ("abc".into(), Some(0))],
        "the load's, then the arrangement's (once)"
    );
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'b'), (2, 'c')]);
    heard_exactly(&r.captures, &r.heard("abc"));
}

#[test]
fn upcoming_tracks_reordered_play_in_their_new_order() {
    let (mut r, gate) = gated("arrange-reorder", "abcd", "abcd", 0);
    let seen = arrange_and_play(&r, &gate, &["adbc"]);
    r.close();
    assert_eq!(r.queues(&seen)[1], ("adbc".into(), Some(0)));
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'd'), (2, 'b'), (3, 'c')]);
    heard_exactly(&r.captures, &r.heard("adbc"));
}

#[test]
fn tracks_taken_out_and_put_back_play_where_they_are_put() {
    // "c" out and back in, "d" new: one queue said for each arrangement.
    let (mut r, gate) = gated("arrange-out-in", "abcd", "abc", 0);
    let seen = arrange_and_play(&r, &gate, &["ab", "adcb"]);
    r.close();
    assert_eq!(
        r.queues(&seen),
        [
            ("abc".into(), None),
            ("ab".into(), Some(0)),
            ("adcb".into(), Some(0))
        ]
    );
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'd'), (2, 'c'), (3, 'b')]);
    heard_exactly(&r.captures, &r.heard("adcb"));
}

#[test]
fn the_track_heard_moved_plays_on_from_its_new_place() {
    let (mut r, gate) = gated("arrange-moved", "abc", "abc", 0);
    let seen = arrange_and_play(&r, &gate, &["bac"]);
    r.close();
    assert_eq!(r.queues(&seen)[1], ("bac".into(), Some(1)));
    // "b" is before it now: "c" follows it.
    assert_eq!(r.started(&seen), [(0, 'a'), (2, 'c')]);
    assert!(seen.iter().any(|e| matches!(
        e,
        Event::TrackEnded {
            index: 1,
            finished: true
        }
    )));
    heard_exactly(&r.captures, &r.heard("ac"));
}

#[test]
fn the_track_heard_left_out_stays_where_its_index_falls() {
    // "b" heard (index 1), left out of "dca": it stays at 1, "c" and "a"
    // after it.
    let (mut r, gate) = gated("arrange-absent", "abcd", "abcd", 1);
    let seen = arrange_and_play(&r, &gate, &["dca"]);
    r.close();
    assert_eq!(r.queues(&seen)[1], ("dbca".into(), Some(1)));
    assert_eq!(r.started(&seen), [(1, 'b'), (2, 'c'), (3, 'a')]);
    heard_exactly(&r.captures, &r.heard("bca"));
}

#[test]
fn of_a_path_queued_twice_the_nearest_is_the_track_heard() {
    // The second "a" heard (index 2). In "cabba" one "a" is at 1, the
    // other at 4: 1 is nearer, and "b", "b", "a" follow it.
    let (mut r, gate) = gated("arrange-twice", "abc", "abac", 2);
    let seen = arrange_and_play(&r, &gate, &["cabba"]);
    r.close();
    assert_eq!(r.queues(&seen)[1], ("cabba".into(), Some(1)));
    assert_eq!(r.started(&seen), [(2, 'a'), (2, 'b'), (3, 'b'), (4, 'a')]);
    heard_exactly(&r.captures, &r.heard("abba"));
    // Of two as near, the earlier: from index 2, the "a"s of "caba" at 1
    // and 3 are as near; it is the one at 1.
    let (mut r, gate) = gated("arrange-twice-tie", "abc", "abac", 2);
    let seen = arrange_and_play(&r, &gate, &["caba"]);
    r.close();
    assert_eq!(r.queues(&seen)[1], ("caba".into(), Some(1)));
    assert_eq!(r.started(&seen), [(2, 'a'), (2, 'b'), (3, 'a')]);
}

#[test]
fn an_empty_list_leaves_the_track_heard_alone() {
    let (mut r, gate) = gated("arrange-empty", "abc", "abc", 1);
    let seen = arrange_and_play(&r, &gate, &[""]);
    r.close();
    assert_eq!(r.queues(&seen)[1], ("b".into(), Some(0)));
    assert_eq!(r.started(&seen), [(1, 'b')]);
    assert_eq!(last_position(&seen), Some(0), "its positions say index 0");
    heard_exactly(&r.captures, &r.heard("b"));
}

// On a held device: the track heard is written to its end, what follows
// it decided (decoded ahead, waiting for another rate, or held for).

/// Frames the held device lets the engine write ahead of what it played.
const ROOM: u64 = RATE as u64 / 4;

/// Frames played before the queue is given anew: the first track's last
/// eighth of a second is still to be heard.
const PLAYED: u64 = RATE as u64 * 7 / 8;

/// Waits until the device has played `played` frames and holds `held`.
fn wait_held(hold: &Hold, played: u64, held: u64) {
    let deadline = Instant::now() + TIMEOUT;
    while hold.played() < played || (hold.held_words().len() as u64) < held {
        assert!(Instant::now() < deadline, "not played and held");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The files "abc" (a second each, "b" at 48 kHz when `b_at_48`) queued on
/// a held device, "a" playing, `PLAYED` frames of it let through, and
/// what follows it decided.
fn held(name: &str, b_at_48: bool) -> (Run, Arc<Hold>) {
    let (run, hold, _) = held_on(name, b_at_48);
    (run, hold)
}

/// [`held`], and the device's [`Stall`], to hold the engine in a write.
fn held_on(name: &str, b_at_48: bool) -> (Run, Arc<Hold>, Arc<Stall>) {
    let dir = TempDir::new(name);
    let (paths, samples) = files(&dir, "abc", RATE as usize, if b_at_48 { "b" } else { "" });
    let device = MemoryTarget::new(
        caps(&[RATE, 48_000], &[SampleFormat::S24In32Low]),
        SimClock::Instant,
    );
    let captures = device.captures();
    let (holding, hold) = HoldingTarget::around(Box::new(device), ROOM);
    let (target, stall) = StallTarget::around(Box::new(holding));
    let (player, events) = Player::new(Box::new(target), PlayerOptions::default());
    let run = Run {
        _dir: dir,
        paths,
        samples,
        player: Some(player),
        events,
        captures,
    };
    run.player().load(run.files("abc")).unwrap();
    run.player().play(0).unwrap();
    hold.play(PLAYED);
    // "a" written to its end, its last eighth held: "b" decoded ahead (its
    // first eighth held after it), or waiting for the output to play out.
    let a_left = u64::from(RATE) - PLAYED;
    wait_held(&hold, PLAYED, if b_at_48 { a_left } else { ROOM });
    (run, hold, stall)
}

/// Gives the queue as `letters`; returns the events until it is done (a
/// move that changes nothing follows: its queue said, the arrangement is
/// done, and the device may play on).
fn arrange_held(r: &Run, letters: &str) -> Vec<Event> {
    change_held(r, || r.player().arrange(r.files(letters)).unwrap())
}

/// Changes the queue by `change`; returns the events until it is done
/// (as [`arrange_held`]).
fn change_held(r: &Run, change: impl Fn()) -> Vec<Event> {
    change();
    r.player().move_track(0, 0).unwrap();
    let said = std::cell::Cell::new(0);
    collect_until(&r.events, |e| {
        if matches!(e, Event::QueueChanged { .. }) {
            said.set(said.get() + 1);
        }
        said.get() == 3
    })
}

fn ended(seen: &[Event]) -> Vec<(usize, bool)> {
    seen.iter()
        .filter_map(|e| match e {
            Event::TrackEnded { index, finished } => Some((*index, *finished)),
            _ => None,
        })
        .collect()
}

#[test]
fn the_next_track_decoded_ahead_stays_while_it_still_follows() {
    // "c" before "a" now; "b" follows "a" still: nothing written is taken
    // back, and "c" is never heard.
    let (mut r, hold) = held("arrange-ahead-kept", false);
    let mut seen = arrange_held(&r, "cab");
    hold.play_all();
    seen.extend(until_queue_end(&r.events));
    r.close();
    assert_eq!(r.queues(&seen)[1], ("cab".into(), Some(1)));
    assert_eq!(r.started(&seen), [(0, 'a'), (2, 'b')]);
    assert_eq!(ended(&seen), [(1, true), (2, true)]);
    heard_exactly(&r.captures, &r.heard("ab"));
}

#[test]
fn the_next_track_decoded_ahead_gives_way_to_the_new_next() {
    // "c" after "a" now: what was written of "b" is taken back, "c"
    // follows "a" gaplessly, then "b" from its start.
    let (mut r, hold) = held("arrange-ahead-new", false);
    let mut seen = arrange_held(&r, "acb");
    hold.play_all();
    seen.extend(until_queue_end(&r.events));
    r.close();
    assert_eq!(r.queues(&seen)[1], ("acb".into(), Some(0)));
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'c'), (2, 'b')]);
    assert_eq!(ended(&seen), [(0, true), (1, true), (2, true)]);
    heard_exactly(&r.captures, &r.heard("acb"));
}

#[test]
fn the_next_track_waiting_for_another_rate_gives_way_to_the_new_next() {
    let (mut r, hold) = held("arrange-waiting", true);
    let mut seen = arrange_held(&r, "acb");
    hold.play_all();
    seen.extend(until_queue_end(&r.events));
    r.close();
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'c'), (2, 'b')]);
    // "a" then "c" on the first stream, gapless ("b" after them).
    let streams = captured(&r.captures);
    let want = device_bytes(&r.heard("ac"), SampleFormat::S24In32Low);
    assert!(
        streams[0].1.starts_with(&want),
        "a then c, nothing cut or padded"
    );
}

#[test]
fn held_at_the_end_the_new_next_track_is_the_one_held_for() {
    let (mut r, hold) = held("arrange-held", false);
    r.player().send(Command::HoldAtEnd(true)).unwrap();
    let mut seen = arrange_held(&r, "acb");
    hold.play_all();
    seen.extend(collect_until(&r.events, |e| {
        matches!(e, Event::Held { .. })
    }));
    r.close();
    assert!(
        matches!(seen.last(), Some(Event::Held { index: 1 })),
        "{:?}",
        seen.last()
    );
    assert_eq!(r.started(&seen), [(0, 'a')]);
    heard_exactly(&r.captures, &r.heard("a"));
}

#[test]
fn paused_it_stays_paused_and_plays_the_new_order_on_resume() {
    let (mut r, hold) = held("arrange-paused", false);
    r.player().pause().unwrap();
    let seen = arrange_held(&r, "acb");
    let states: Vec<_> = seen
        .iter()
        .filter_map(|e| match e {
            Event::State(s) => Some(*s),
            _ => None,
        })
        .collect();
    assert_eq!(
        states,
        [PlayState::Playing, PlayState::Paused],
        "the play's and the pause's, no more"
    );
    r.player().resume().unwrap();
    hold.play_all();
    let mut all = seen;
    all.extend(until_queue_end(&r.events));
    r.close();
    assert_eq!(r.started(&all), [(0, 'a'), (1, 'c'), (2, 'b')]);
    heard_exactly(&r.captures, &r.heard("acb"));
}

#[test]
fn a_track_moved_before_the_next_one_decoded_ahead_plays_next() {
    // "c" moved before "b", which is decoded ahead: what was written of
    // "b" is taken back, "c" follows "a" gaplessly, then "b".
    let (mut r, hold) = held("move-ahead-new", false);
    let mut seen = change_held(&r, || r.player().move_track(2, 1).unwrap());
    hold.play_all();
    seen.extend(until_queue_end(&r.events));
    r.close();
    assert_eq!(r.queues(&seen)[1], ("acb".into(), Some(0)));
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'c'), (2, 'b')]);
    assert_eq!(ended(&seen), [(0, true), (1, true), (2, true)]);
    heard_exactly(&r.captures, &r.heard("acb"));
}

#[test]
fn a_move_that_leaves_the_next_track_keeps_what_was_decoded_ahead() {
    // "c" moved before "a": "b" still follows it, nothing taken back.
    let (mut r, hold) = held("move-ahead-kept", false);
    let mut seen = change_held(&r, || r.player().move_track(2, 0).unwrap());
    hold.play_all();
    seen.extend(until_queue_end(&r.events));
    r.close();
    assert_eq!(r.queues(&seen)[1], ("cab".into(), Some(1)));
    assert_eq!(r.started(&seen), [(0, 'a'), (2, 'b')]);
    assert_eq!(ended(&seen), [(1, true), (2, true)]);
    heard_exactly(&r.captures, &r.heard("ab"));
}

#[test]
fn what_the_clock_has_reached_is_heard_before_the_queue_is_given_anew() {
    // "b" decoded ahead after "a". The engine is held inside a write while
    // the device is let play past "a"'s end and the queue is given anew:
    // the write plays it, so "b" is heard when the arrangement is handled.
    // It is "b" that is kept (at 2), it plays whole, and "c" never comes
    // between: nothing heard is taken back.
    let (mut r, hold, stall) = held_on("arrange-due", false);
    let held = stall.hold();
    hold.play(u64::from(RATE) - PLAYED + 1_000);
    r.player().arrange(r.files("acb")).unwrap();
    drop(held);
    // The arrangement is handled before the engine writes again.
    hold.play_all();
    let seen = until_queue_end(&r.events);
    r.close();
    assert_eq!(r.queues(&seen).last(), Some(&("acb".into(), Some(2))));
    assert_eq!(r.started(&seen), [(0, 'a'), (1, 'b')]);
    heard_exactly(&r.captures, &r.heard("ab"));
}
