use super::*;
use jodel_lyrics::Source;

/// "one two three / four five", each word a second from 0 s, half a second
/// long.
fn song() -> Lyrics {
    let mut l = Lyrics::parse_text("one two three\nfour five\n", Source::Lrclib);
    for (k, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
        (w.start, w.end, w.confidence) = (Some(k as f64), Some(k as f64 + 0.5), 0.9);
    }
    l
}

fn editor() -> LyricEditor {
    LyricEditor::open(PathBuf::from("/music/a.flac"), &song())
}

fn at(line: usize, word: usize) -> WordAt {
    WordAt { line, word }
}

fn times(e: &LyricEditor, a: WordAt) -> (f64, f64) {
    let w = &e.lyrics.lines[a.line].words[a.word];
    (w.start.unwrap(), w.end.unwrap())
}

fn text(e: &LyricEditor) -> Vec<String> {
    e.lyrics.lines.iter().map(Line::text).collect()
}

/// The word selected.
fn selected(e: &LyricEditor) -> &Word {
    &e.lyrics[e.selected_word().expect("a word selected")]
}

fn near(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
}

/// Nothing is selected as the edits begin; a word that is there is
/// selected, one that is not leaves the selection as it was; a sung line's
/// word is found by its place among the lines with words.
#[test]
fn a_word_is_selected_where_it_is() {
    let mut e = editor();
    assert_eq!(e.selected_word(), None);
    assert!(e.apply(Change::Move(0.1)).is_none(), "nothing selected");
    e.select(at(1, 1));
    assert_eq!(e.selected_word(), Some(at(1, 1)));
    e.select(at(5, 0));
    assert_eq!(e.selected_word(), Some(at(1, 1)));
    let mut gap = song();
    gap.lines.insert(1, Line::default());
    let e = LyricEditor::open(PathBuf::from("/a"), &gap);
    assert_eq!(e.sung_word(1, 1), Some(at(2, 1)));
    assert_eq!(e.sung_word(1, 2), None);
    assert_eq!(e.sung_word(2, 0), None);
}

#[test]
fn a_word_moved_and_made_longer_is_set_by_hand_and_its_neighbours_make_room() {
    let mut e = editor();
    e.select(at(0, 1));
    // "two" moved 0.8 s later, over "three" (2.0 to 2.5).
    assert!(e.apply(Change::Move(0.8)).is_some());
    assert!(near(times(&e, at(0, 1)), (1.8, 2.3)));
    let two = selected(&e);
    assert!(two.edit.pin.is_some() && two.confidence == jodel_lyrics::GIVEN);
    assert_eq!(times(&e, at(0, 2)), (times(&e, at(0, 1)).1, 2.5));
    // Made longer at its end, shorter at its start.
    assert!(e.apply(Change::NudgeEnd(0.1)).is_some());
    assert!(e.apply(Change::NudgeStart(0.05)).is_some());
    assert!(near(times(&e, at(0, 1)), (1.85, 2.4)));
    // Never shorter than the shortest.
    e.apply(Change::NudgeStart(5.0));
    assert!(near(times(&e, at(0, 1)), (2.4 - SHORTEST, 2.4)));
    // Never across a word set by hand: "three" set, then "two" pushed
    // into it stops at its start.
    e.select(at(0, 2));
    assert!(e.apply(Change::Move(0.6)).is_some());
    let three = times(&e, at(0, 2)).0;
    e.select(at(0, 1));
    e.apply(Change::Move(10.0));
    assert!(near(times(&e, at(0, 1)), (three - SHORTEST, three)));
    // Its letters stay inside it.
    let two = selected(&e);
    assert!(two.letters.iter().all(|&t| f64::from(t) <= SHORTEST + 1e-6));
}

/// A word's pitch is set at its start and end, and cleared; set as it
/// was, it is no change; no number is none.
#[test]
fn a_word_s_pitch_is_set_and_cleared() {
    let mut e = editor();
    e.select(at(1, 0));
    assert!(e.apply(Change::Pitch(Some((6000.0, 6400.0)))).is_some());
    assert_eq!(selected(&e).edit.pitch, Some((6000.0, 6400.0)));
    assert!(e.apply(Change::Pitch(Some((6000.0, 6400.0)))).is_none());
    assert!(e.apply(Change::Pitch(Some((f64::NAN, 6400.0)))).is_none());
    assert!(e.apply(Change::Pitch(None)).is_some());
    assert_eq!(selected(&e).edit.pitch, None);
}

#[test]
fn the_text_is_edited_word_by_word_and_line_by_line() {
    let mut e = editor();
    e.select(at(0, 1));
    // A word replaced keeps its times; by two words, the second put in
    // after it.
    assert!(e.apply(Change::ReplaceWord("too".into())).is_some());
    assert_eq!(times(&e, at(0, 1)), (1.0, 1.5));
    assert!(e.apply(Change::ReplaceWord("too (oh)".into())).is_some());
    assert_eq!(text(&e), ["one too (oh) three", "four five"]);
    assert!(e.lyrics.lines[0].words[2].backing);
    // Put in between its neighbours: timed between them.
    let oh = times(&e, at(0, 2));
    assert!(oh.0 >= 1.5 && oh.1 <= 2.0, "{oh:?}");
    e.select(at(0, 0));
    assert!(e.apply(Change::DeleteWord).is_some());
    assert_eq!(text(&e)[0], "too (oh) three");
    assert_eq!(e.selected_word(), Some(at(0, 0)), "the word after it");
    // A line replaced by as many words keeps their times; by others, they
    // are spread over its time (words put in, backing ones among them).
    e.select(at(1, 1));
    assert!(e.apply(Change::ReplaceLine("for fife".into())).is_some());
    assert_eq!(times(&e, at(1, 1)), (4.0, 4.5));
    assert!(e
        .apply(Change::ReplaceLine("four (five) six".into()))
        .is_some());
    assert_eq!(times(&e, at(1, 0)).0, 3.0);
    assert_eq!(times(&e, at(1, 2)).1, 4.5);
    assert!(e.lyrics.lines[1].words[1].backing);
    // A line written as nothing is taken out.
    assert!(e.apply(Change::ReplaceLine("  ".into())).is_some());
    assert_eq!(text(&e), ["too (oh) three"]);
    // A word replaced by nothing is taken out; the last of its line takes
    // the line with it.
    e.select(at(0, 0));
    for _ in 0..3 {
        assert!(e.apply(Change::ReplaceWord(" ".into())).is_some());
    }
    assert!(e.lyrics.lines.is_empty() && e.selected_word().is_none());
}

#[test]
fn a_word_without_room_is_an_editable_unscored_guide() {
    let mut e = editor();
    e.lyrics.lines[0].words[0].end = Some(1.);
    e.select(at(0, 0));
    e.apply(Change::ReplaceLine("one more two three".into()))
        .unwrap();
    let w = &e.lyrics.lines[0].words[1];
    assert!(w.omitted && !w.is_timed());
    assert!(guide(&e.lyrics.lines[0], 1).is_some());
    e.select(at(0, 1));
    e.apply(Change::Move(-0.2)).unwrap();
    assert!(selected(&e).edit.pin.is_some() && !selected(&e).omitted);
}

#[test]
fn inserting_words_preserves_other_times_pins_and_omissions() {
    let mut e = editor();
    e.lyrics.lines[0].words[2].pin_to(2., 2.55);
    e.lyrics.lines[1].words[0].clear_times();
    e.lyrics.lines[1].words[0].omitted = true;
    let before = e.lyrics.clone();
    e.select(at(0, 1));
    e.apply(Change::ReplaceLine("one two more three".into()))
        .unwrap();
    assert_eq!(e.lyrics.lines[0].words[..2], before.lines[0].words[..2]);
    assert_eq!(e.lyrics.lines[0].words[3], before.lines[0].words[2]);
    assert_eq!(e.lyrics.lines[1], before.lines[1]);
    assert!(e.lyrics.lines[0].words[2].is_timed());
}

/// Edits differ from those saved until saved; times alone (the aligner's)
/// are no edit.
#[test]
fn what_is_unsaved_is_what_differs_from_what_was_saved() {
    let mut e = editor();
    assert!(!e.unsaved());
    e.select(at(0, 1));
    e.apply(Change::Pitch(Some((6000.0, 6000.0))));
    assert!(e.unsaved());
    e.saved_now();
    assert!(!e.unsaved());
    e.lyrics.lines[0].words[0].start = Some(0.2);
    assert!(!e.unsaved());
    e.apply(Change::ReplaceWord("to".into()));
    assert!(e.unsaved());
}

/// Lyrics put back (an undo or a redo) select the first word they change:
/// its text or what is set on it by hand, not its times alone; one taken
/// out the word after it (the last where there is none); nothing changed
/// keeps the word selected.
#[test]
fn lyrics_put_back_select_the_word_they_change() {
    let mut e = editor();
    let start = e.lyrics.clone();
    e.select(at(1, 1));
    e.apply(Change::Pitch(Some((6000.0, 6000.0))));
    let marked = e.lyrics.clone();
    e.select(at(0, 0));
    e.put(&start);
    assert_eq!(
        (e.lyrics.clone(), e.selected_word()),
        (start.clone(), Some(at(1, 1)))
    );
    // Times alone (the aligner's): not a change; the word selected kept.
    let mut timed = marked.clone();
    timed.lines[0].words[0].start = Some(0.1);
    e.put(&marked);
    e.select(at(0, 2));
    e.put(&timed);
    assert_eq!(e.selected_word(), Some(at(0, 2)));
    // The last word taken out, then put back: it selected; taken out
    // again (redone): the last word.
    e.select(at(1, 1));
    e.apply(Change::DeleteWord);
    let shorter = e.lyrics.clone();
    e.put(&timed);
    assert_eq!(e.selected_word(), Some(at(1, 1)));
    e.put(&shorter);
    assert_eq!(e.selected_word(), Some(at(1, 0)));
}

#[test]
fn the_song_timed_again_with_the_same_edits_is_taken() {
    let mut e = editor();
    e.select(at(0, 1));
    e.apply(Change::Move(0.8));
    e.saved_now();
    let mut timed = e.lyrics.clone();
    timed.lines[0].words[2].start = Some(2.35);
    assert!(e.timed_again(&timed));
    assert_eq!(times(&e, at(0, 2)).0, 2.35);
    // Nothing was unsaved: saved as timed too.
    assert_eq!(e.saved, timed);
    // Other edits (made since): not taken.
    let mut other = timed.clone();
    other.lines[0].words[0].edit.not_sung = true;
    assert!(!e.timed_again(&other));
}

/// The text as found timed with a line put in where it was heard, the
/// edits on it begun before (without): taken, the line with it, the same
/// word selected; as found from then on. Not into edits whose words are
/// others (edited since).
#[test]
fn the_timing_that_puts_a_line_in_is_taken_by_edits_begun_before() {
    let mut e = editor();
    e.select(at(1, 1));
    let mut timed = song();
    let mut again = timed.lines[1].clone();
    again.heard = Some(jodel_lyrics::Heard {
        start: 6.0,
        end: 8.0,
        text: "four five".into(),
    });
    timed.lines.insert(1, again);
    let mut edited = editor();
    edited.lyrics.lines[0].words[0].text = "One".into();
    assert!(!edited.timed_again(&timed));
    assert!(e.timed_again(&timed));
    assert_eq!(text(&e), ["one two three", "four five", "four five"]);
    assert!(e.lyrics.lines[1].is_put_in());
    assert_eq!(e.selected_word(), Some(at(2, 1)), "the text's own five");
    assert_eq!(e.put_in, ["four five"]);
    assert!(e.as_found(Some(&song())));
    // Timed again as it is: taken as any.
    assert!(e.timed_again(&timed));
}

/// The edits are as found while their text is the text found and nothing
/// is set by hand; not where the text found is not at hand.
#[test]
fn as_found_is_the_text_found_with_nothing_set() {
    let mut e = editor();
    let found = song();
    assert!(e.as_found(Some(&found)));
    assert!(!e.as_found(None), "not known");
    e.select(at(0, 0));
    e.apply(Change::Pitch(Some((6000.0, 6000.0))));
    assert!(!e.as_found(Some(&found)));
    let before = e.revert(found.clone());
    assert_ne!(before, found);
    assert!(e.as_found(Some(&found)) && !e.unsaved());
}

/// A drag that leads nowhere the word may go (an untimed word) changes
/// nothing: the lyrics are as the drag found them.
#[test]
fn a_drag_that_cannot_be_made_leaves_the_lyrics_as_found() {
    let mut e = editor();
    e.select(at(0, 1));
    let from = e.lyrics.clone();
    assert!(e.drag(&from, Change::Move(0.25)));
    assert_ne!(e.lyrics, from);
    let mut untimed = from.clone();
    untimed[at(0, 1)].clear_times();
    e.lyrics = untimed.clone();
    assert!(!e.drag(&untimed, Change::Move(0.25)));
    assert_eq!(e.lyrics, untimed);
}

/// A word made longer over the next one: the next starts where it ends,
/// its letters kept where they were sung (shifted with its start), within
/// it.
#[test]
fn the_word_after_keeps_its_letters_where_they_were_sung() {
    let mut e = editor();
    e.lyrics[at(0, 2)].letters = vec![0.0, 0.1, 0.2, 0.3, 0.4];
    e.select(at(0, 1));
    // "two" (1.0 to 1.5) to 2.2: "three" (2.0 to 2.5) from 2.2.
    assert!(e.apply(Change::NudgeEnd(0.7)).is_some());
    let three = &e.lyrics[at(0, 2)];
    assert!(near(times(&e, at(0, 2)), (2.2, 2.5)));
    let letters: Vec<f64> = three.letters.iter().map(|&t| f64::from(t)).collect();
    for (got, want) in letters.iter().zip([0.0, 0.0, 0.0, 0.1, 0.2]) {
        assert!((got - want).abs() < 1e-6, "{letters:?}");
    }
}
