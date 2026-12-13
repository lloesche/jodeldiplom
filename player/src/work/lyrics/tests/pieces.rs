//! The lyrics' pieces (`lyrics-text`, `word-timing`): the same text
//! fetched again changes nothing, a word set by hand times the words again
//! but leaves the sung lines (so the story) as they were, what was kept
//! before manifests is taken over as it is, and nothing is deleted on read.

use std::path::PathBuf;

use super::*;
use crate::store::pieces::commit::{self, manifest_path};
use crate::store::pieces::registry::{EDITED_TIMING, LYRICS_TEXT, WORD_TIMING};
use crate::store::pieces::views::{self, TEXT_SCAFFOLD};
use crate::store::pieces::PieceId;

/// A song's folder of its own.
fn folder(tag: &str) -> (jodel_testkit::TempDir, PathBuf) {
    let dir = jodel_testkit::TempDir::new(tag);
    let song = dir.join("0123456789abcdef0123456789abcdef");
    fs::create_dir_all(&song).unwrap();
    (dir, song)
}

/// The manifest of `id` in the song's folder `song`, as its text.
fn manifest(song: &Path, id: PieceId) -> String {
    fs::read_to_string(manifest_path(song, id)).unwrap()
}

const LRC: &str = "[00:01.00]One line here\n[00:03.00]Two lines there\n";

/// LRCLIB's text fetched again, the same words: the same piece committed
/// (its manifest as it was), the timing of it still standing. Other words:
/// the timing kept is not theirs (timed again), and stays on disk.
#[test]
fn refetch_same_text_changes_nothing() {
    let (_dir, song) = folder("lyrics-refetch");
    let text = Lyrics::parse_text(LRC, Source::Lrclib);
    store::store_text(&song, &text).unwrap();
    store::store_timed(&song, &text, &timed_by(&text, "marker")).unwrap();
    let before = [LYRICS_TEXT, WORD_TIMING].map(|id| manifest(&song, id));
    let again = Lyrics::parse_text(LRC, Source::Lrclib);
    store::store_text(&song, &again).unwrap();
    assert_eq!(
        [LYRICS_TEXT, WORD_TIMING].map(|id| manifest(&song, id)),
        before
    );
    let Kept::Current(kept) = store::text(&song) else {
        panic!("its text");
    };
    let stands = |t: &Lyrics| store::timing(&song, t, false, Some(&Marker)).unwrap();
    assert_eq!(stands(&kept).map(|(_, s)| s), Some(true));
    let other = Lyrics::parse_text(&LRC.replace("there", "elsewhere"), Source::Lrclib);
    assert_eq!(stands(&other), None);
    assert!(store::timed(&song).is_some(), "kept, never deleted on read");
}

/// A word's times set by hand: the edits' timing is not theirs any more
/// (timed again), but the sung lines the story is planned from are the
/// same, so the story stands.
#[test]
fn edit_pin_retimes_without_replanning() {
    let (_dir, song) = folder("lyrics-pin");
    let text = Lyrics::parse_text(LRC, Source::Lrclib);
    // As the look-up gives edits: the text found's line times laid on them.
    let scaffolded = |mut edits: Lyrics| {
        jodel_lyrics::scaffold::attach(&mut edits, &text);
        edits
    };
    let edits = scaffolded(text.edits());
    let mut timed = timed_by(&edits, "marker");
    timed.timing.detail = jodel_lyrics::Detail::Words;
    store::store_edited(&song, &edits, &timed).unwrap();
    let kept = |e: &Lyrics| store::timing(&song, e, true, Some(&Marker)).unwrap();
    assert_eq!(kept(&edits).map(|(_, s)| s), Some(true));
    let mut pinned = text.clone();
    pinned.lines[1].words[0].pin_to(3.1, 3.4);
    let pinned = scaffolded(pinned.edits());
    assert_eq!(kept(&pinned), None, "timed again");
    let digest = |l: &Lyrics| views::text_scaffold(l).digest();
    assert_ne!(digest(&pinned), digest(&edits), "{}", TEXT_SCAFFOLD.name);
    let sung = |l: &Lyrics| {
        let song = crate::core::story::Song {
            title: "t".into(),
            artist: "a".into(),
            duration: 10.0,
            lines: crate::core::story::lines_of(l),
        };
        views::sung_lines(&song).digest()
    };
    assert_eq!(sung(&pinned), sung(&edits), "the story's lines the same");
}

/// The text and its timing kept before manifests (`lyrics.lrc`,
/// `lyrics.timed.lrc`) are taken over as they are: committed under their
/// hash names, the old files gone, the timing standing (not timed again).
/// A timing by another aligner is not taken over: it stays, read as it is,
/// not standing, until the words are timed again.
#[test]
fn lyrics_kept_before_manifests_are_taken_over() {
    let (_dir, song) = folder("lyrics-before");
    let text = Lyrics::parse_text(LRC, Source::Lrclib);
    store::store_text(&song, &text).unwrap();
    store::store_timed(&song, &text, &timed_by(&text, "marker")).unwrap();
    // As an older player kept them.
    for (id, name) in [
        (LYRICS_TEXT, "lyrics.lrc"),
        (WORD_TIMING, "lyrics.timed.lrc"),
    ] {
        let m = commit::read(&song, id).unwrap().unwrap();
        fs::rename(song.join(&m.outputs[0].name), song.join(name)).unwrap();
        fs::remove_file(manifest_path(&song, id)).unwrap();
    }
    let Kept::Current(found) = store::text(&song) else {
        panic!("read as kept before");
    };
    assert_eq!(
        store::timing(&song, &found, false, Some(&Marker))
            .unwrap()
            .map(|(_, s)| s),
        Some(true)
    );
    // Reading took nothing over.
    assert!(!manifest_path(&song, LYRICS_TEXT).exists());
    store::adopt(&song, Some((&found, false)), Some(&Marker)).unwrap();
    for id in [LYRICS_TEXT, WORD_TIMING] {
        assert!(manifest(&song, id).contains("\nadopted "), "{}", id.0);
    }
    assert!(!song.join("lyrics.lrc").exists() && !song.join("lyrics.timed.lrc").exists());
    assert_eq!(store::text(&song), Kept::Current(found.clone()));
    assert_eq!(
        store::timing(&song, &found, false, Some(&Marker))
            .unwrap()
            .map(|(_, s)| s),
        Some(true)
    );
    // Another aligner's: kept and read, not standing, not taken over.
    let (_dir2, other) = folder("lyrics-before-older");
    let mut older = timed_by(&found, "marker");
    older.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("marker", 0));
    store::store_text(&other, &found).unwrap();
    store::store_timed(&other, &found, &older).unwrap();
    let m = commit::read(&other, WORD_TIMING).unwrap().unwrap();
    fs::rename(
        other.join(&m.outputs[0].name),
        other.join("lyrics.timed.lrc"),
    )
    .unwrap();
    fs::remove_file(manifest_path(&other, WORD_TIMING)).unwrap();
    store::adopt(&other, Some((&found, false)), Some(&Marker)).unwrap();
    assert!(!manifest_path(&other, WORD_TIMING).exists());
    assert!(other.join("lyrics.timed.lrc").is_file());
    let kept = store::timing(&other, &found, false, Some(&Marker)).unwrap();
    assert_eq!(
        kept.map(|(t, s)| (t.timing.origin.aligner().cloned(), s)),
        Some((older.timing.origin.aligner().cloned(), false))
    );
}

/// The edits timed beside the text found's timing: both kept, each its own
/// piece; timing the edits never lets the found timing go (the edits reset,
/// nothing is timed again). Kept before manifests, both stay reachable,
/// each taken over on its own.
#[test]
fn timing_the_edits_keeps_the_found_timing() {
    let (_dir, song) = folder("lyrics-both");
    let text = Lyrics::parse_text(LRC, Source::Lrclib);
    let mut edits = text.edits();
    jodel_lyrics::scaffold::attach(&mut edits, &text);
    store::store_timed(&song, &text, &timed_by(&text, "marker")).unwrap();
    store::store_edited(&song, &edits, &timed_by(&edits, "marker")).unwrap();
    let stands = |t: &Lyrics, edited| {
        store::timing(&song, t, edited, Some(&Marker))
            .unwrap()
            .map(|(_, s)| s)
    };
    assert_eq!(stands(&text, false), Some(true), "the found timing kept");
    assert_eq!(stands(&edits, true), Some(true));
    // Both as an older player kept them: each reachable, taken over alone.
    for (id, name) in [
        (WORD_TIMING, "lyrics.timed.lrc"),
        (EDITED_TIMING, "lyrics.edited.lrc"),
    ] {
        let m = commit::read(&song, id).unwrap().unwrap();
        fs::rename(song.join(&m.outputs[0].name), song.join(name)).unwrap();
        fs::remove_file(manifest_path(&song, id)).unwrap();
    }
    store::adopt(&song, Some((&edits, true)), Some(&Marker)).unwrap();
    assert!(manifest_path(&song, EDITED_TIMING).exists());
    assert!(!manifest_path(&song, WORD_TIMING).exists());
    assert_eq!(
        stands(&text, false),
        Some(true),
        "still read as kept before"
    );
    store::adopt(&song, Some((&text, false)), Some(&Marker)).unwrap();
    assert!(manifest_path(&song, WORD_TIMING).exists());
    assert_eq!(stands(&edits, true), Some(true));
}

/// The text's and the timing's manifests damaged (cut in half): both read
/// from the files they named, the timing standing (never fetched again nor
/// timed again for that), and taken over again.
#[test]
fn damaged_lyrics_manifests_fetch_and_time_nothing_again() {
    let (_dir, song) = folder("lyrics-damaged");
    let text = Lyrics::parse_text(LRC, Source::Lrclib);
    store::store_text(&song, &text).unwrap();
    store::store_timed(&song, &text, &timed_by(&text, "marker")).unwrap();
    for id in [LYRICS_TEXT, WORD_TIMING] {
        let whole = manifest(&song, id);
        fs::write(manifest_path(&song, id), &whole[..whole.len() / 2]).unwrap();
    }
    let Kept::Current(found) = store::text(&song) else {
        panic!("read from the file it named");
    };
    let stands = |t: &Lyrics| store::timing(&song, t, false, Some(&Marker)).unwrap();
    assert_eq!(stands(&found).map(|(_, s)| s), Some(true));
    store::adopt(&song, Some((&found, false)), Some(&Marker)).unwrap();
    for id in [LYRICS_TEXT, WORD_TIMING] {
        assert!(manifest(&song, id).contains("\nadopted "), "{}", id.0);
    }
    assert_eq!(stands(&found).map(|(_, s)| s), Some(true));
}
