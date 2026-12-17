//! The stretch marked: drawn, resized, heard, cleared; carried onto the pill
//! lane to place a word, `esc` undoing the drop exactly, `enter` keeping it
//! as one step.

use super::super::tests::{
    act, depth, edit, op, path, read, reading, shown_lyrics, song, state, take,
};
use super::*;
use crate::core::history::Gesture;
use crate::core::{update, Action};

fn stretch(s: &mut State, what: StretchAct) -> Vec<Effect> {
    act(s, EditAct::Stretch(what))
}

/// The excerpt of the stretch `span` as heard with the draft shown.
fn heard(span: std::ops::Range<f64>, hear: Hear) -> Effect {
    let clip = Audition {
        showing: Showing::Draft,
        of: Excerpt::Stretch,
        span,
        hear,
    };
    Effect::Audition(path(), clip)
}

fn marked(s: &State) -> Option<(f64, f64)> {
    edit(s).stretch().map(Stretch::span)
}

/// The pointer's edges, inside and off a stretch: an edge within its reach
/// (never more than a third of the stretch), else inside or off; the mark
/// of a row a time lies in.
#[test]
fn a_stretch_s_edges_inside_and_marks_are_found_in_time() {
    let s = (1.0, 2.0);
    assert_eq!(grip(s, 1.02, 0.05), Grip::Start);
    assert_eq!(grip(s, 0.97, 0.05), Grip::Start, "just before it");
    assert_eq!(grip(s, 1.96, 0.05), Grip::End);
    assert_eq!(grip(s, 1.5, 0.05), Grip::Inside);
    assert_eq!(grip(s, 2.5, 0.05), Grip::Outside);
    // A short stretch keeps a middle.
    assert_eq!(grip((1.0, 1.06), 1.03, 0.05), Grip::Inside);
    let marks = vec![
        Mark::new(1.0, 2.0, "a".into()),
        Mark::new(1.8, 3.0, "b".into()),
        Mark::new(4.0, 4.0, "c".into()),
    ];
    assert_eq!(mark_at(&marks, 1.5).map(|m| m.text.as_str()), Some("a"));
    assert_eq!(
        mark_at(&marks, 1.9).map(|m| m.text.as_str()),
        Some("a"),
        "nearer"
    );
    assert_eq!(mark_at(&marks, 2.5).map(|m| m.text.as_str()), Some("b"));
    assert!(mark_at(&marks, 3.5).is_none() && mark_at(&marks, 4.0).is_none());
}

/// A stretch drawn is marked in order and heard as it is let go of (once),
/// its edges dragged (never shorter than a label, never before the start),
/// a click inside heard again (`shift`: the voice), a click off it gone; a
/// word of an aligner's row clicked is marked as that row timed it and
/// heard; `esc` takes it away, Edit Mode still on. Nothing of it changes
/// the draft or its history, a take shown in its place or not.
#[test]
fn a_stretch_is_marked_drawn_resized_heard_and_cleared() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let before = depth(&s);
    assert!(stretch(&mut s, StretchAct::Draw(12.8, 12.2)).is_empty());
    assert_eq!(marked(&s), Some((12.2, 12.8)));
    let fx = stretch(&mut s, StretchAct::Drawn(Hear::Mix));
    assert!(fx.contains(&heard(12.2..12.8, Hear::Mix)), "{fx:?}");
    assert!(stretch(&mut s, StretchAct::Drawn(Hear::Mix)).is_empty());
    stretch(&mut s, StretchAct::Edge(Part::Start, 12.0));
    stretch(&mut s, StretchAct::Edge(Part::End, 11.0));
    assert_eq!(marked(&s), Some((12.0, 12.0 + labels::SHORTEST)));
    stretch(&mut s, StretchAct::Edge(Part::End, 12.5));
    stretch(&mut s, StretchAct::Edge(Part::Start, -3.0));
    assert_eq!(marked(&s), Some((0.0, 12.5)));
    let fx = stretch(&mut s, StretchAct::Play(Hear::Voice));
    assert!(fx.contains(&heard(0.0..12.5, Hear::Voice)));
    stretch(&mut s, StretchAct::Clear);
    assert_eq!(marked(&s), None);
    let word = StretchAct::Word {
        span: (11.0, 11.5),
        text: "two".into(),
        hear: Hear::Mix,
    };
    assert!(stretch(&mut s, word).contains(&heard(11.0..11.5, Hear::Mix)));
    assert_eq!(
        edit(&s).stretch().and_then(|m| m.word.as_deref()),
        Some("two")
    );
    op(&mut s, Op::Back);
    assert!(on(&s) && marked(&s).is_none());
    // A take shown in the draft's place: marked and heard all the same.
    let id = reading(&s);
    read(&mut s, id, Ok(vec![Arc::new(take(12))]), Some(vec![]));
    act(&mut s, EditAct::Show(Showing::Take(0)));
    stretch(&mut s, StretchAct::Draw(10.0, 10.4));
    let fx = stretch(&mut s, StretchAct::Drawn(Hear::Mix));
    assert!(fx.iter().any(|e| matches!(e, Effect::Audition(..))));
    act(&mut s, EditAct::Show(Showing::Draft));
    assert_eq!(edit(&s).editor.lyrics, song());
    assert_eq!(depth(&s), before);
}

/// The word of an aligner's row "and" marked over the end of "three"
/// (12–12.5 s), from 12.3 s to 12.9 s.
fn marked_and(s: &mut State) {
    let word = StretchAct::Word {
        span: (12.3, 12.9),
        text: "and".into(),
        hear: Hear::Mix,
    };
    stretch(s, word);
}

/// The stretch carried: off the pill lane the draft as it was (its own
/// edges show where it lands, no guides over them), over it the word it places
/// shown exactly over the stretch, "three" trimmed back to its start, the
/// game's notes following without the scoring starting over. Let go of
/// there, it is written at once with the word clicked; `esc` puts the
/// draft back exactly (nothing in the history), the mark kept; `enter`
/// keeps it, the drop and its text one step undo takes back whole.
#[test]
fn a_stretch_carried_onto_the_lane_places_a_word_written_at_once() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    marked_and(&mut s);
    let before = depth(&s);
    stretch(&mut s, StretchAct::Carry(false));
    assert!(holding(&s));
    assert_eq!(edit(&s).held_span(), None, "the mark's own edges show");
    assert_eq!(edit(&s).editor.lyrics, song());
    stretch(&mut s, StretchAct::Carry(true));
    let shown = shown_lyrics(&s);
    assert_eq!(shown.lines[0].text(), "one two three and");
    let new = &shown.lines[0].words[3];
    assert_eq!((new.start, new.end), (Some(12.3), Some(12.9)));
    let three = &shown.lines[0].words[2];
    assert_eq!((three.start, three.end), (Some(12.0), Some(12.3)));
    stretch(&mut s, StretchAct::Carry(false));
    assert_eq!(*shown_lyrics(&s), song());
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Let);
    let at = WordAt { line: 0, word: 3 };
    let written = edit(&s).writing().map(|w| (w.target, w.text.as_str()));
    assert_eq!(written, Some((Target::Word(at), "and")));
    assert!(!holding(&s));
    assert_eq!(depth(&s), before, "no step while written");
    // `esc`: as if it was never dropped.
    op(&mut s, Op::Back);
    assert_eq!(edit(&s).editor.lyrics, song());
    assert_eq!(*shown_lyrics(&s), song());
    assert_eq!(edit(&s).writing(), None);
    assert_eq!(depth(&s), before);
    assert_eq!(marked(&s), Some((12.3, 12.9)), "the mark kept");
    // `enter`: kept with what was typed, one step.
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Let);
    act(&mut s, EditAct::Draft("und".into()));
    op(&mut s, Op::Accept);
    let kept = edit(&s).editor.lyrics.clone();
    assert_eq!(kept.lines[0].text(), "one two three und");
    assert_eq!(kept[at].edit.pin, Some((12.3, 12.9)));
    assert_eq!(kept.lines[0].words[2].end, Some(12.3));
    assert_eq!(edit(&s).editor.selected_word(), Some(at));
    assert_eq!(depth(&s), (before.0 + 1, 0));
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).editor.lyrics, song());
    op(&mut s, Op::Redo);
    assert_eq!(edit(&s).editor.lyrics, kept);
}

/// Let go of anywhere but the pill lane, nothing is placed and the mark
/// stays; `esc` while it is carried takes the mark away, the draft as it
/// was; a word dropped kept with no text is as if it was never dropped.
#[test]
fn a_stretch_let_go_of_off_the_lane_places_nothing() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    marked_and(&mut s);
    let before = depth(&s);
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Carry(false));
    stretch(&mut s, StretchAct::Let);
    assert_eq!((edit(&s).writing(), edit(&s).holding()), (None, false));
    assert_eq!(edit(&s).editor.lyrics, song());
    assert_eq!(marked(&s), Some((12.3, 12.9)));
    stretch(&mut s, StretchAct::Carry(true));
    op(&mut s, Op::Back);
    assert!(on(&s) && !holding(&s) && marked(&s).is_none());
    assert_eq!(*shown_lyrics(&s), song());
    marked_and(&mut s);
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Let);
    act(&mut s, EditAct::Draft("  ".into()));
    op(&mut s, Op::Accept);
    assert_eq!(edit(&s).editor.lyrics, song());
    assert_eq!(depth(&s), before);
}

/// While a take shows in the draft's place, the stretch is carried
/// nowhere: nothing placed.
#[test]
fn a_take_shown_takes_no_drop() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    marked_and(&mut s);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![Arc::new(take(12))]), Some(vec![]));
    act(&mut s, EditAct::Show(Showing::Take(0)));
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Let);
    assert!(!edit(&s).holding() && edit(&s).writing().is_none());
    act(&mut s, EditAct::Show(Showing::Draft));
    assert_eq!(edit(&s).editor.lyrics, song());
}

/// Edit Mode left another way while a word dropped is written: kept, as
/// any edit left so is saved.
#[test]
fn a_word_dropped_and_left_another_way_is_kept() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    marked_and(&mut s);
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Let);
    let mut fx = Vec::new();
    s.screen = crate::core::Screen::Main;
    settle(&mut s, &mut fx);
    let saved = fx.iter().find_map(|e| match e {
        Effect::SaveLyricEdits(_, crate::work::lyrics::edits::EditsWrite::Keep(w)) => {
            Some(w.lyrics.lines[0].text())
        }
        _ => None,
    });
    assert_eq!(saved.as_deref(), Some("one two three and"));
}

/// `esc` while a stretch is drawn takes it away for good: the rest of the
/// drag marks nothing and its release hears nothing; the next drag marks
/// anew.
#[test]
fn esc_while_drawing_sticks_for_the_rest_of_the_drag() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let gesture = |s: &mut State, g| {
        update(s, Action::Gesture(g));
    };
    gesture(&mut s, Gesture::Hold);
    stretch(&mut s, StretchAct::Draw(11.0, 11.4));
    stretch(&mut s, StretchAct::Draw(11.0, 11.8));
    assert_eq!(marked(&s), Some((11.0, 11.8)));
    op(&mut s, Op::Back);
    assert!(on(&s) && marked(&s).is_none());
    stretch(&mut s, StretchAct::Draw(11.0, 12.0));
    assert!(stretch(&mut s, StretchAct::Drawn(Hear::Mix)).is_empty());
    assert_eq!(marked(&s), None);
    gesture(&mut s, Gesture::Release);
    gesture(&mut s, Gesture::Hold);
    stretch(&mut s, StretchAct::Draw(12.0, 12.4));
    assert_eq!(marked(&s), Some((12.0, 12.4)));
    gesture(&mut s, Gesture::Release);
}

/// Over "two" (11–11.5 s) marked from its aligner's word "Two": carried,
/// the draft shows "two" moved there, no second pill; kept as it is, one
/// step, nothing doubled; written as another word, that word is put in
/// beside "two" (trimmed) instead, still one step.
#[test]
fn a_word_of_the_same_text_is_moved_not_doubled() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let before = depth(&s);
    let word = StretchAct::Word {
        span: (11.2, 11.8),
        text: "Two".into(),
        hear: Hear::Mix,
    };
    stretch(&mut s, word);
    stretch(&mut s, StretchAct::Carry(true));
    let shown = shown_lyrics(&s);
    assert_eq!(shown.lines[0].text(), "one two three", "no second pill");
    let two = &shown.lines[0].words[1];
    assert_eq!((two.start, two.end), (Some(11.2), Some(11.8)));
    stretch(&mut s, StretchAct::Let);
    op(&mut s, Op::Accept);
    assert_eq!(edit(&s).editor.lyrics.lines[0].text(), "one two three");
    assert_eq!(depth(&s), (before.0 + 1, 0));
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).editor.lyrics, song());
    stretch(&mut s, StretchAct::Carry(true));
    stretch(&mut s, StretchAct::Let);
    act(&mut s, EditAct::Draft("too".into()));
    op(&mut s, Op::Accept);
    let kept = &edit(&s).editor.lyrics;
    assert_eq!(kept.lines[0].text(), "one two too three");
    assert_eq!(kept.lines[0].words[1].end, Some(11.2), "two trimmed");
    assert_eq!(depth(&s), (before.0 + 1, 0));
}
