//! The control word of the stem parts ([`jodel_output::lanes::Parts`]):
//! none until the stems are separated, there from the first frame from a
//! store, quietly none for a track not kept, ended before they run out and
//! there again after, before a next track that has none, given back by a
//! jump with the promise kept, and offline the writing waits for them
//! without ever waiting for good.

use crate::common;

use std::path::Path;

use common::lanes::*;
use common::*;
use jodel_output::lanes::ending_frames;
use jodel_output::SampleFormat;
use jodel_playback::{Event, MakeStems, Player, Source, StemStore};
use jodel_testkit::TempDir;
use SampleFormat::*;

#[test]
fn kept_stems_are_there_from_the_first_frame() {
    let dir = TempDir::new("lanes-kept");
    let samples = tones(RATE, 3 * RATE as usize);
    let file = dir.join("tones.wav");
    write_wav(&file, RATE, 2, &samples);
    let store = kept(&dir, &file, &samples);
    // Offline: there from the first frame.
    let opts = |offline| options(offline, store.clone());
    let (target, captures, gate) = wide_target(caps(&[RATE], &[S24In32Low]));
    let (player, events) = Player::new(Box::new(target), opts(true));
    player.make_stems(MakeStems::Kept).unwrap();
    player.load(vec![file.clone()]).unwrap();
    gate.allow_all();
    player.play(0).unwrap();
    let seen = until_queue_end(&events);
    drop(player);
    assert!(!seen.iter().any(|e| matches!(e, Event::PartsStopped { .. })));
    let wide = Wide::of(&captures);
    assert!(wide.control.iter().all(|&c| c == 1), "there from frame 0");
    // Kept at 16 bits a block: within a step of that, four times.
    let (worst, _) = wide.worst(0..wide.frames());
    assert!(worst <= 4 * 256, "{worst} steps off");
    // On a device: there as soon as half a second of them is read, and in
    // step.
    let (target, captures, gate) = wide_target(caps(&[RATE], &[S24In32Low]));
    let (player, events) = Player::new(Box::new(target), opts(false));
    player.make_stems(MakeStems::Kept).unwrap();
    player.load(vec![file]).unwrap();
    player.play(0).unwrap();
    pace_once_present(&gate, &events, &captures, 1_024);
    drop(player);
    let wide = Wide::of(&captures);
    wide.keeps_the_promise(&[]).unwrap();
    let first = wide.saying(1)[0];
    assert!(wide.control[first..].iter().all(|&c| c == 1));
    assert!(wide.worst(first..wide.frames()).0 <= 4 * 256);
}

/// Kept only: a track whose stems are not kept has none, quietly.
#[test]
fn a_track_not_kept_has_no_parts_and_nothing_is_said() {
    let dir = TempDir::new("lanes-not-kept");
    let file = tone_file(&dir, "tones.wav", RATE, RATE as usize);
    let options = options(true, kept(&dir, &dir.join("other.wav"), &tones(RATE, 100)));
    let (target, captures, gate) = wide_target(caps(&[RATE], &[S24In32Low]));
    let (player, events) = Player::new(Box::new(target), options);
    player.make_stems(MakeStems::Kept).unwrap();
    player.load(vec![file]).unwrap();
    gate.allow_all();
    player.play(0).unwrap();
    let seen = until_queue_end(&events);
    drop(player);
    assert!(!seen.iter().any(|e| matches!(e, Event::PartsStopped { .. })));
    assert!(Wide::of(&captures).control.iter().all(|&c| c == 0));
}

/// The next track's stems fail: this track's end over a switch's length
/// before its last frame, and the next has none.
#[test]
fn a_next_track_without_stems_has_this_ones_end_before_it() {
    let dir = TempDir::new("lanes-next-fails");
    let one = tone_file(&dir, "one.wav", RATE, 2 * RATE as usize);
    let two = dir.join("two.wav");
    write_wav(&two, RATE, 2, &vec![0; 4 * RATE as usize]);
    let store = FailingStore::for_tracks(vec![two.clone()]);
    let (wide, seen) = play_wide(
        caps(&[RATE], &[S24In32Low]),
        vec![one, two],
        options(true, store),
    );
    let end = 2 * RATE as usize;
    let e = ending_frames(RATE) as usize;
    assert!(wide.control[..end - e].iter().all(|&c| c == 1));
    assert!(wide.control[end - e..end].iter().all(|&c| c == 2));
    assert!(wide.control[end..].iter().all(|&c| c == 0));
    assert!(seen
        .iter()
        .any(|e| matches!(e, Event::PartsStopped { index: 1, .. })));
}

/// A file whose length is not stated: offline its parts are waited for
/// as it plays, and it plays to its end.
#[test]
fn a_file_of_no_stated_length_plays_to_its_end_offline() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/formats/lossy.mp2");
    let source = Source::open(&path).unwrap();
    let info = source.info().clone();
    assert_eq!(info.frames, None, "a file of no stated length");
    let (wide, _) = play_wide(
        caps_of(&[info.rate], info.channels),
        vec![path.clone()],
        options(true, quarter_store()),
    );
    let frames = read_all(&path).len() / usize::from(info.channels);
    assert_eq!(wide.frames(), frames, "the whole file");
    assert!(!wide.saying(1).is_empty());
}

#[test]
fn a_corrupt_stem_file_stops_the_parts_and_says_so() {
    let dir = TempDir::new("lanes-broken");
    let file = tone_file(&dir, "tones.wav", RATE, 2 * RATE as usize);
    let (wide, seen) = play_wide(
        caps(&[RATE], &[S24In32Low]),
        vec![file.clone()],
        options(true, corrupt_store()),
    );
    assert!(wide.control.iter().all(|&c| c == 0));
    assert!(seen
        .iter()
        .any(|e| matches!(e, Event::PartsStopped { index: 0, .. })));
    assert!(wide.main == read_all(&file), "main is the file");
}

/// A store whose stems for a track run on past its end (kept for a longer
/// version), and the next track's: offline the next one's are waited for
/// without the first run ever being read to its end.
#[test]
fn stems_kept_longer_than_the_track_do_not_hold_the_next_one_up() {
    let dir = TempDir::new("lanes-kept-longer");
    let one = dir.join("one.wav");
    write_wav(&one, RATE, 2, &tones(RATE, RATE as usize));
    let two = tone_file(&dir, "two.wav", RATE, RATE as usize);
    let long = dir.join("long");
    std::fs::create_dir_all(&long).unwrap();
    let longer = kept(&long, &one, &tones(RATE, 12 * RATE as usize));
    let next = kept(&dir, &two, &tones(RATE, RATE as usize));
    let store: std::sync::Arc<dyn StemStore> = std::sync::Arc::new(Both(longer, next));
    let options = options(true, store);
    let (target, captures, gate) = wide_target(caps(&[RATE], &[S24In32Low]));
    let (player, events) = Player::new(Box::new(target), options);
    player.make_stems(MakeStems::Kept).unwrap();
    player.load(vec![one, two]).unwrap();
    gate.allow_all();
    player.play(0).unwrap();
    let seen = until_queue_end(&events);
    drop(player);
    let wide = Wide::of(&captures);
    wide.keeps_the_promise(&track_starts(&seen)).unwrap();
    assert_eq!(wide.frames(), 2 * RATE as usize);
    assert!(wide.control.iter().all(|&c| c == 1), "there across both");
}
