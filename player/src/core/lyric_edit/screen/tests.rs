use std::path::PathBuf;
use std::sync::Arc;

use jodel_lyrics::Source;

use super::*;
use crate::config::Config;
use crate::core::karaoke::SongLyrics;
use crate::core::keymap::{lookup, Key, Meaning};
use crate::core::timeview::PanOf;
use crate::core::{update, Action, Screen, Side, DOUBLE_CLICK_MS};

/// A queue of one song, "one two three / four five" on it, each word a
/// second from 10 s, half a second long; the Karaoke tab shown.
fn state() -> State {
    let mut l = Lyrics::parse_text("one two three\nfour five\n", Source::Lrclib);
    for (k, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
        (w.start, w.end, w.confidence) = (Some(10.0 + k as f64), Some(10.5 + k as f64), 0.9);
    }
    let mut s = State::new("/m".into(), Config::default());
    s.side = Side::Karaoke;
    let path = PathBuf::from("/m/a.flac");
    s.queue.paths = vec![path.clone()];
    s.karaoke.lyrics_wanted = vec![path.clone()];
    let l = Arc::new(l);
    s.karaoke.lyrics.insert(
        path,
        SongLyrics::Found {
            lyrics: Arc::clone(&l),
            found: Some(Arc::clone(&l)),
            shown: l,
        },
    );
    s
}

fn op(s: &mut State, op: Op) -> Vec<Effect> {
    update(s, Action::Op(op))
}

fn input(s: &mut State, what: LyricsEdit) -> Vec<Effect> {
    update(s, Action::LyricsEdit(what))
}

fn pan(s: &mut State, input: PanInput) -> Vec<Effect> {
    update(
        s,
        Action::Pan {
            of: PanOf::Lyrics,
            input,
        },
    )
}

fn editor(s: &State) -> &LyricEditor {
    super::editor(s).expect("the editor is open")
}

fn times(s: &State, line: usize, word: usize) -> (f64, f64) {
    let w = &editor(s).lyrics.lines[line].words[word];
    (w.start.unwrap(), w.end.unwrap())
}

fn saves(fx: &[Effect]) -> usize {
    fx.iter()
        .filter(|e| matches!(e, Effect::SaveLyricEdits(..)))
        .count()
}

fn at(line: usize, word: usize) -> WordAt {
    WordAt { line, word }
}

/// `e` on the Karaoke tab opens the editor on its screen, the first word
/// selected a third of the way into the view; `esc` there closes it, back
/// to the tab; what leaves the screen does nothing there.
#[test]
fn the_editor_opens_on_its_screen_and_esc_closes_it() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    assert!(matches!(s.screen, Screen::Lyrics(_)));
    assert_eq!(editor(&s).selected, Some(at(0, 0)));
    let (a, b) = window(&s).unwrap();
    assert!((b - a - SPAN).abs() < 1e-9 && (10.0 - a - SPAN / 3.0).abs() < 1e-9);
    // The palette, the settings, the tabs: not from here.
    for o in [Op::Palette, Op::Settings, Op::ToggleSide, Op::Help] {
        op(&mut s, o);
        assert!(
            matches!(s.screen, Screen::Lyrics(_)) && s.palette.is_none(),
            "{o:?}"
        );
    }
    op(&mut s, Op::Back);
    assert_eq!((&s.screen, s.side), (&Screen::Main, Side::Karaoke));
    // Without lyrics: it says so and stays shut.
    s.karaoke.lyrics.clear();
    op(&mut s, Op::LyricsEditor);
    assert_eq!(s.screen, Screen::Main);
    assert!(s.message.is_some());
}

/// A word held by its end and dragged: its end goes with the pointer, set
/// by hand; kept once, as one step of the history, when let go of.
#[test]
fn a_word_dragged_by_its_end_is_set_by_hand_in_one_step() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let hold = LyricsEdit::Hold {
        word: at(0, 1),
        part: Part::End,
        time: 11.5,
        slop: 0.01,
    };
    assert_eq!(saves(&input(&mut s, hold)), 0);
    assert_eq!(editor(&s).selected, Some(at(0, 1)));
    for t in [11.6, 11.7, 11.8] {
        assert_eq!(saves(&input(&mut s, LyricsEdit::Drag(t))), 0);
    }
    assert!((times(&s, 0, 1).1 - 11.8).abs() < 1e-9);
    let fx = input(&mut s, LyricsEdit::Drop);
    assert_eq!(saves(&fx), 1);
    let w = &editor(&s).lyrics.lines[0].words[1];
    assert!(w.edit.pin.is_some());
    assert!(editor(&s).screen.held.is_none());
    // One step back: as it was.
    op(&mut s, Op::Undo);
    assert_eq!(times(&s, 0, 1), (11.0, 11.5));
    assert!(!editor(&s).lyrics.lines[0].words[1].edit.pin.is_some());
    // Its middle moves all of it, its start only the start.
    let hold = |part, time| LyricsEdit::Hold {
        word: at(0, 1),
        part,
        time,
        slop: 0.01,
    };
    input(&mut s, hold(Part::Middle, 11.2));
    input(&mut s, LyricsEdit::Drag(11.0));
    input(&mut s, LyricsEdit::Drop);
    assert!(near(times(&s, 0, 1), (10.8, 11.3)));
    input(&mut s, hold(Part::Start, 10.8));
    input(&mut s, LyricsEdit::Drag(10.9));
    input(&mut s, LyricsEdit::Drop);
    assert!(near(times(&s, 0, 1), (10.9, 11.3)));
}

fn near(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
}

/// A press that trembles within its slop changes nothing (no word set by
/// hand); a second click on the word soon after writes it; a press on the
/// lane while writing keeps what was written.
#[test]
fn a_click_selects_and_a_second_writes_the_word() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let click = |s: &mut State, now: u64| {
        update(s, Action::Tick(now));
        input(
            s,
            LyricsEdit::Hold {
                word: at(1, 0),
                part: Part::Middle,
                time: 13.2,
                slop: 0.05,
            },
        );
        input(s, LyricsEdit::Drag(13.22));
        input(s, LyricsEdit::Drop)
    };
    assert_eq!(saves(&click(&mut s, 1_000)), 0);
    assert!(!editor(&s).lyrics.lines[1].words[0].edit.pin.is_some());
    assert!(!writing(&s));
    click(&mut s, 1_000 + DOUBLE_CLICK_MS / 2);
    assert!(writing(&s));
    assert_eq!(
        editor(&s).screen.draft,
        Some(Draft {
            line: false,
            text: "four".into()
        })
    );
    input(&mut s, LyricsEdit::Draft("for".into()));
    let fx = input(&mut s, LyricsEdit::Seek(12.0));
    assert_eq!(saves(&fx), 1);
    assert!(!writing(&s));
    assert_eq!(editor(&s).lyrics.lines[1].words[0].text, "for");
}

/// The keys: the word after and the line below; its start and end nudged
/// and the whole word moved; not sung; the voice's level up from the
/// slider's and back; written and left or kept; undo and redo.
#[test]
fn the_keys_nudge_mark_level_write_and_undo() {
    let mut s = state();
    s.config.karaoke_voice = 100;
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNext);
    assert_eq!(editor(&s).selected, Some(at(0, 1)));
    op(&mut s, Op::Down);
    assert_eq!(editor(&s).selected, Some(at(1, 0)));
    op(&mut s, Op::Up);
    assert_eq!(editor(&s).selected, Some(at(0, 0)));
    op(&mut s, Op::LyricsNext);
    op(&mut s, Op::LyricsNudge(Part::Start, 1));
    op(&mut s, Op::LyricsNudge(Part::End, -1));
    assert!(near(times(&s, 0, 1), (11.0 + NUDGE, 11.5 - NUDGE)));
    op(&mut s, Op::LyricsNudge(Part::Middle, 1));
    assert!(near(times(&s, 0, 1), (11.0 + 2.0 * NUDGE, 11.5)));
    assert!(editor(&s).word().unwrap().edit.pin.is_some());
    op(&mut s, Op::LyricsNotSung);
    assert!(editor(&s).word().unwrap().edit.not_sung);
    // Not sung, the voice at the slider's top (0 dB): raised 6 dB, then a
    // step louder from there is the most.
    op(&mut s, Op::LyricsLevel(1));
    assert_eq!(editor(&s).word().unwrap().edit.voice_db, Some(LEVEL_MOST));
    op(&mut s, Op::LyricsLevel(-1));
    assert_eq!(
        editor(&s).word().unwrap().edit.voice_db,
        Some(LEVEL_MOST - LEVEL_STEP)
    );
    op(&mut s, Op::LyricsLevelReset);
    assert_eq!(editor(&s).word().unwrap().edit.voice_db, None);
    // Written, then left: as it was; written again and kept.
    op(&mut s, Op::LyricsWrite);
    input(&mut s, LyricsEdit::Draft("too".into()));
    op(&mut s, Op::Back);
    assert_eq!(editor(&s).word().unwrap().text, "two");
    assert!(
        matches!(s.screen, Screen::Lyrics(_)),
        "esc left the text, not the editor"
    );
    op(&mut s, Op::LyricsWriteLine);
    input(&mut s, LyricsEdit::Draft("one too three".into()));
    op(&mut s, Op::Accept);
    assert_eq!(editor(&s).lyrics.lines[0].text(), "one too three");
    op(&mut s, Op::Undo);
    assert_eq!(editor(&s).lyrics.lines[0].text(), "one two three");
    op(&mut s, Op::Redo);
    assert_eq!(editor(&s).lyrics.lines[0].text(), "one too three");
    // Redone, the word it changed selected: taken out.
    assert_eq!(editor(&s).selected, Some(at(0, 1)));
    op(&mut s, Op::LyricsDelete);
    assert_eq!(editor(&s).lyrics.lines[0].text(), "one three");
}

/// `z` zooms the view to the widest span at which no word's box cuts its
/// text short, as the Transition tab's `z` fits its lanes: a step of the
/// wheel wider would cut one. The word selected stays where it was across
/// the view; it is said.
#[test]
fn z_zooms_the_editor_to_fit_its_lyrics() {
    const LETTERS: u16 = 120;
    let mut s = state();
    s.fit.lyric_letters = LETTERS;
    op(&mut s, Op::LyricsEditor);
    let (a, b) = window(&s).unwrap();
    let share = |(a, b): (f64, f64)| (10.25 - a) / (b - a);
    let before = share((a, b));
    op(&mut s, Op::FitLyrics);
    let cut = |s: &State| {
        let (a, b) = window(s).unwrap();
        let words = lanes::fitted_words(&editor(s).lyrics);
        crate::core::timeview::words_cut(&words, f64::from(LETTERS) / (b - a), BOX_PAD)
    };
    let fitted = window(&s).unwrap();
    assert_eq!(cut(&s), 0, "{fitted:?}");
    assert!(fitted.1 - fitted.0 < SPAN, "{fitted:?}");
    assert!((share(fitted) - before).abs() < 1e-9, "{fitted:?}");
    assert!(s
        .message
        .as_ref()
        .is_some_and(|m| m.text.starts_with("Zoomed the song to fit its lyrics")));
    // A step of the wheel wider: a word cut short.
    input(
        &mut s,
        LyricsEdit::Zoom {
            steps: -1,
            at: 10.25,
        },
    );
    assert!(cut(&s) > 0, "{:?}", window(&s));
    // Again from there: the same span.
    op(&mut s, Op::FitLyrics);
    let again = window(&s).unwrap();
    assert!(((again.1 - again.0) - (fitted.1 - fitted.0)).abs() < 1e-9);
}

/// The wheel zooms round the time under the pointer; the secondary button
/// drags the view by the span over the lane's width a point.
#[test]
fn the_view_zooms_round_the_pointer_and_pans() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let (a, b) = window(&s).unwrap();
    input(&mut s, LyricsEdit::Zoom { steps: 1, at: 12.0 });
    let (c, d) = window(&s).unwrap();
    assert!(d - c < b - a);
    let share = |x: f64, (a, b): (f64, f64)| (x - a) / (b - a);
    assert!((share(12.0, (a, b)) - share(12.0, (c, d))).abs() < 1e-9);
    // Dragged left by a tenth of the lane: a tenth of the span later.
    pan(
        &mut s,
        PanInput::Start {
            at: 500.0,
            width: 1000.0,
        },
    );
    pan(&mut s, PanInput::To(400.0));
    pan(&mut s, PanInput::End);
    let (e, _) = window(&s).unwrap();
    assert!((e - (c + 0.1 * (d - c))).abs() < 1e-6);
    // Not played: no playhead, nothing to seek.
    assert_eq!(playhead(&s), None);
    let fx = input(&mut s, LyricsEdit::Seek(20.0));
    assert!(!fx.iter().any(|e| matches!(e, Effect::Engine(_))), "{fx:?}");
}

/// The editor's keys and playing's reach it; nothing else from anywhere
/// does: `alt+3` (the vocals) is playing's, `,` (the settings) and `?`
/// (the help) mean nothing there.
#[test]
fn only_its_own_keys_and_playings_reach_the_editor() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let meaning = |s: &State, key: Key| lookup(s, key);
    assert_eq!(
        meaning(&s, Key::alt('3')),
        Some(Meaning::Op(Op::ToggleVocals))
    );
    assert_eq!(meaning(&s, Key::ch(' ')), Some(Meaning::Op(Op::LyricsPlay)));
    assert_eq!(meaning(&s, Key::ch(',')), None);
    assert_eq!(meaning(&s, Key::ch('?')), None);
    // Playing's ops pass through the screen to be done as anywhere.
    assert!(!apply(&mut s, Op::ToggleVocals, &mut Vec::new()));
    assert!(apply(&mut s, Op::Settings, &mut Vec::new()));
    assert!(matches!(s.screen, Screen::Lyrics(_)));
}

// The editor's changes on the app's one history (its scope `Lyrics`).

use crate::core::history::{Gesture, Scope};

/// How many changes of the editor can be undone, and redone.
fn depth(s: &State) -> (usize, usize) {
    s.history.depth(Scope::Lyrics)
}

/// `o` pressed and its key let go of: one key's gesture.
fn key(s: &mut State, o: Op) -> Vec<Effect> {
    update(s, Action::Gesture(Gesture::KeyDown));
    let fx = op(s, o);
    update(s, Action::Gesture(Gesture::KeyUp));
    fx
}

/// The edits written by `fx`, each as the worker is asked to keep them.
fn written(fx: &[Effect]) -> Vec<Option<Lyrics>> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::SaveLyricEdits(_, edits) => Some(edits.clone()),
            _ => None,
        })
        .collect()
}

/// Every change is a step of the editor's history, undone and redone by
/// the app's undo and redo, the word it changed selected; a new change
/// drops what could be redone; nothing left to undo is said.
#[test]
fn every_change_is_undone_and_redone_until_a_new_one() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let start = editor(&s).lyrics.clone();
    op(&mut s, Op::LyricsNext);
    input(&mut s, Change::Move(0.25).into());
    let moved = editor(&s).lyrics.clone();
    op(&mut s, Op::LyricsNext);
    input(&mut s, Change::NotSung(true).into());
    let marked = editor(&s).lyrics.clone();
    assert_eq!(depth(&s), (2, 0), "a selection is no step");
    op(&mut s, Op::LyricsPrevious);
    op(&mut s, Op::Undo);
    assert_eq!(editor(&s).lyrics, moved);
    assert_eq!(editor(&s).selected, Some(at(0, 2)), "the word marked");
    op(&mut s, Op::Undo);
    assert_eq!(editor(&s).lyrics, start);
    assert_eq!(editor(&s).selected, Some(at(0, 1)), "the word moved");
    op(&mut s, Op::Undo);
    assert_eq!(s.message.as_ref().unwrap().text, "Nothing to undo");
    op(&mut s, Op::Redo);
    assert_eq!(editor(&s).lyrics, moved);
    op(&mut s, Op::Redo);
    assert_eq!(editor(&s).lyrics, marked);
    assert!(s
        .message
        .as_ref()
        .unwrap()
        .text
        .starts_with("Redone: the lyrics of a"));
    assert_eq!(depth(&s), (2, 0));
    // A new change after an undo: nothing left to redo.
    op(&mut s, Op::Undo);
    input(&mut s, Change::Voice(Some(0.0)).into());
    assert_eq!(depth(&s), (2, 0));
    // Undoing a deleted line's change keeps a word selected: the line's
    // first, back.
    input(
        &mut s,
        LyricsEdit::Edit(Edit::Select(Selection::Word(at(1, 1)))),
    );
    input(&mut s, Change::DeleteLine.into());
    assert_eq!(editor(&s).lyrics.lines.len(), 1);
    op(&mut s, Op::Undo);
    assert_eq!(editor(&s).selected, Some(at(1, 0)));
    assert_eq!(editor(&s).lyrics.lines.len(), 2);
}

/// One step per edit: a key held (its repeats) is one, a word's drag is
/// one once let go of, a text written is one once kept, whatever was typed
/// in the field (a draft is the field's, not the lyrics'); a change that
/// changes nothing is none.
#[test]
fn a_held_key_a_drag_and_a_text_written_are_a_step_each() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNext);
    update(&mut s, Action::Gesture(Gesture::KeyDown));
    for _ in 0..3 {
        op(&mut s, Op::LyricsNudge(Part::Middle, 1));
    }
    update(&mut s, Action::Gesture(Gesture::KeyUp));
    assert!(near(
        times(&s, 0, 1),
        (11.0 + 3.0 * NUDGE, 11.5 + 3.0 * NUDGE)
    ));
    assert_eq!(depth(&s), (1, 0), "a key held");
    update(&mut s, Action::Gesture(Gesture::Hold));
    let hold = LyricsEdit::Hold {
        word: at(0, 1),
        part: Part::End,
        time: 11.5,
        slop: 0.01,
    };
    input(&mut s, hold);
    for t in [11.6, 11.7, 11.8] {
        input(&mut s, LyricsEdit::Drag(t));
    }
    input(&mut s, LyricsEdit::Drop);
    update(&mut s, Action::Gesture(Gesture::Release));
    assert_eq!(depth(&s), (2, 0), "a drag");
    key(&mut s, Op::LyricsWrite);
    for text in ["t", "tw", "two!"] {
        input(&mut s, LyricsEdit::Draft(text.into()));
    }
    assert_eq!(depth(&s), (2, 0), "typing is the field's");
    let fx = key(&mut s, Op::Accept);
    assert_eq!(written(&fx).len(), 1);
    assert_eq!(depth(&s), (3, 0), "a text kept");
    assert_eq!(editor(&s).lyrics.lines[0].words[1].text, "two!");
    // Not sung twice over the same word: the second changes nothing.
    key(&mut s, Op::LyricsNotSung);
    input(&mut s, Change::NotSung(true).into());
    assert_eq!(depth(&s), (4, 0));
    // The text undone: the word as it was, selected.
    key(&mut s, Op::Undo);
    key(&mut s, Op::LyricsNext);
    key(&mut s, Op::Undo);
    assert_eq!(editor(&s).lyrics.lines[0].words[1].text, "two");
    assert_eq!(editor(&s).selected, Some(at(0, 1)));
}

/// There is nothing unsaved in the editor: every change is written as it
/// is made, and so is an undo and a redo; undone back to the lyrics as
/// found, no edits are written (they are forgotten) and the editor says
/// "as found", the undo and redo buttons following the history.
#[test]
fn an_undo_is_written_as_a_change_is() {
    use crate::view::lyrics::Editor;
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let start = editor(&s).lyrics.clone();
    let fx = op(&mut s, Op::LyricsNotSung);
    let marked = editor(&s).lyrics.clone();
    assert_eq!(written(&fx), [Some(marked.edits())]);
    let shown = Editor::of(&s).unwrap();
    assert!(shown.edited && shown.undo && !shown.redo);
    let fx = op(&mut s, Op::Undo);
    assert_eq!(written(&fx), [None], "as found: no edits");
    let shown = Editor::of(&s).unwrap();
    assert!(!shown.edited && !shown.undo && shown.redo, "{shown}");
    // The song's lyrics shown (karaoke's) are the editor's.
    assert_eq!(*shown_of(&s), start);
    let fx = op(&mut s, Op::Redo);
    assert_eq!(written(&fx), [Some(marked.edits())]);
}

/// The song's lyrics as karaoke shows them.
fn shown_of(s: &State) -> Arc<Lyrics> {
    let Some(SongLyrics::Found { shown, .. }) = s.karaoke.lyrics.get(&editor(s).path) else {
        panic!("the song's lyrics");
    };
    Arc::clone(shown)
}

/// Whether the editor's header says "edited by hand".
fn chip(s: &State) -> bool {
    crate::view::lyrics::Editor::of(s).unwrap().edited
}

/// The answer for the song at [`state`]'s path: `edited` (none: the text
/// as found), its text as found [`state`]'s, `timed` as given.
fn answer(s: &mut State, edited: Option<&Lyrics>, timed: Option<Lyrics>) {
    let found = found_of();
    answer_with(s, edited, timed, Some(found));
}

/// [`state`]'s lyrics, as found.
fn found_of() -> Lyrics {
    let Some(SongLyrics::Found { found, .. }) = state()
        .karaoke
        .lyrics
        .get(&PathBuf::from("/m/a.flac"))
        .cloned()
    else {
        panic!("the song's lyrics");
    };
    Lyrics::clone(&found.unwrap())
}

/// The answer for the song at [`state`]'s path: `edited` (none: `found`),
/// `timed` and the text as found (`found`: none, not at hand) as given.
fn answer_with(
    s: &mut State,
    edited: Option<&Lyrics>,
    timed: Option<Lyrics>,
    found: Option<Lyrics>,
) {
    let path = PathBuf::from("/m/a.flac");
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: edited.or(found.as_ref()).cloned().expect("a text"),
        timed,
        found: found.map(Box::new),
    };
    update(s, Action::Lyrics(path, answer));
}

/// "Edited by hand" is a fact of the lyrics, not of the history: a text
/// edited before a restart (its answer carrying the text as found) says
/// so; an edit undone says "as found" before its answer comes and after;
/// an edit undone by hand (a mark set, then cleared) says "as found", no
/// edits written.
#[test]
fn edited_by_hand_is_the_lyrics_against_the_text_found() {
    let mut s = state();
    let mut edited = song_of(&mut s, std::path::Path::new("/m/a.flac"));
    edited.lines[0].words[1].text = "too".into();
    // After a restart: the edits' answer, no history.
    answer(&mut s, Some(&edited), None);
    op(&mut s, Op::LyricsEditor);
    assert!(chip(&s) && depth(&s) == (0, 0));
    // As found again; then a text edited and undone, before and after its
    // answer.
    input(&mut s, LyricsEdit::AskRevert(true));
    input(&mut s, LyricsEdit::Revert);
    op(&mut s, Op::LyricsEditor);
    assert!(!chip(&s));
    op(&mut s, Op::LyricsWrite);
    input(&mut s, LyricsEdit::Draft("won".into()));
    op(&mut s, Op::Accept);
    let won = editor(&s).lyrics.clone();
    assert!(chip(&s));
    op(&mut s, Op::Undo);
    assert!(!chip(&s), "undone, before its answer");
    answer(&mut s, Some(&won), Some(won.clone()));
    assert!(!chip(&s), "undone, after its answer");
    // A mark set, then cleared by hand.
    op(&mut s, Op::LyricsNotSung);
    assert!(chip(&s));
    let fx = op(&mut s, Op::LyricsNotSung);
    assert_eq!(written(&fx), [None]);
    assert!(!chip(&s));
}

/// An answer for edits since undone (its timing was under way) arrives:
/// the song goes on showing the editor's lyrics, the last written, never
/// the undone ones; the text as found stays the found one.
#[test]
fn an_answer_for_an_undone_edit_is_not_shown() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let found = editor(&s).lyrics.clone();
    op(&mut s, Op::LyricsNotSung);
    let marked = editor(&s).lyrics.clone();
    op(&mut s, Op::Undo);
    answer(&mut s, Some(&marked), Some(marked.clone()));
    assert_eq!(editor(&s).lyrics, found);
    assert_eq!(*shown_of(&s), found);
    let Some(SongLyrics::Found { found, .. }) = s.karaoke.lyrics.get(&editor(&s).path) else {
        panic!("the song's lyrics");
    };
    assert_eq!(found.as_ref().unwrap().lines[0].text(), "one two three");
}

/// Revert (every edit of a song forgotten) is a change as any: written as
/// no edits, the editor closed; undone in the editor, the edits come back
/// and are written again.
#[test]
fn revert_is_a_step_undone_as_any() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let found = editor(&s).lyrics.clone();
    op(&mut s, Op::LyricsNotSung);
    op(&mut s, Op::LyricsNext);
    op(&mut s, Op::LyricsDelete);
    op(&mut s, Op::Undo);
    let marked = editor(&s).lyrics.clone();
    assert_eq!(depth(&s), (1, 1));
    input(&mut s, LyricsEdit::AskRevert(true));
    let fx = input(&mut s, LyricsEdit::Revert);
    assert_eq!(written(&fx), [None]);
    assert_eq!(s.screen, Screen::Main);
    assert_eq!(depth(&s), (2, 0), "a step; what could be redone dropped");
    op(&mut s, Op::LyricsEditor);
    assert_eq!(editor(&s).lyrics, found);
    let fx = op(&mut s, Op::Undo);
    assert_eq!(editor(&s).lyrics, marked);
    assert_eq!(written(&fx), [Some(marked.edits())]);
}

/// While a text is written the header's undo and redo are not lit, and
/// `ctrl+z` is the field's: no undo can drop what is written.
#[test]
fn undo_is_the_fields_while_a_text_is_written() {
    use crate::view::lyrics::Editor;
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    op(&mut s, Op::LyricsWrite);
    input(&mut s, LyricsEdit::Draft("won".into()));
    let shown = Editor::of(&s).unwrap();
    assert!(!shown.undo && !shown.redo);
    for k in [Key::ctrl('z'), Key::ctrl_shift('z'), Key::ctrl('y')] {
        assert_eq!(lookup(&s, k), None, "{k:?}");
    }
    assert!(writing(&s));
    assert_eq!(depth(&s), (1, 0));
}
/// The editor's history is one across songs: an undo that reaches a
/// change of another song opens the editor on that song, the word it
/// changed selected, and writes it there. Elsewhere (the Karaoke tab) the
/// editor's history is not the one undone.
#[test]
fn an_undo_of_another_songs_change_goes_to_that_song() {
    let mut s = state();
    let (a, b) = (PathBuf::from("/m/a.flac"), PathBuf::from("/m/b.flac"));
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNext);
    op(&mut s, Op::LyricsNotSung);
    let a_marked = editor(&s).lyrics.clone();
    // The editor on another song, edited there too.
    s.queue.paths.push(b.clone());
    let found = song_of(&mut s, &b);
    s.screen = Screen::Lyrics(Box::new(LyricEditor::open(b.clone(), &found)));
    op(&mut s, Op::LyricsDelete);
    assert_eq!(depth(&s), (2, 0));
    op(&mut s, Op::Undo);
    assert_eq!(editor(&s).path, b);
    let fx = op(&mut s, Op::Undo);
    assert_eq!(editor(&s).path, a, "the editor went to the song");
    assert_eq!(editor(&s).selected, Some(at(0, 1)));
    assert!(!editor(&s).lyrics.lines[0].words[1].edit.not_sung);
    let at_a = |e: &Effect| matches!(e, Effect::SaveLyricEdits(p, _) if *p == a);
    assert!(fx.iter().any(at_a), "{fx:?}");
    op(&mut s, Op::Redo);
    assert_eq!(editor(&s).lyrics, a_marked);
    // Closed: the Karaoke tab keeps no history; nothing is undone there.
    op(&mut s, Op::Back);
    op(&mut s, Op::Undo);
    assert!(s
        .message
        .as_ref()
        .unwrap()
        .text
        .starts_with("Nothing to undo here"));
    assert_eq!(depth(&s), (1, 1));
}

/// An undo reaching a song karaoke is no longer about (its lyrics not at
/// hand, its answers dropped) passes the step over, said as an item gone
/// is; the editor stays where it is.
#[test]
fn an_undo_of_a_song_no_longer_at_hand_is_passed_over() {
    let mut s = state();
    let (a, b) = (PathBuf::from("/m/a.flac"), PathBuf::from("/m/b.flac"));
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    s.queue.paths = vec![b.clone()];
    let found = song_of(&mut s, &b);
    s.karaoke.lyrics.remove(&a);
    s.karaoke.lyrics_wanted.retain(|p| *p != a);
    s.screen = Screen::Lyrics(Box::new(LyricEditor::open(b.clone(), &found)));
    let fx = op(&mut s, Op::Undo);
    assert!(written(&fx).is_empty(), "{fx:?}");
    assert_eq!(editor(&s).path, b);
    let said = &s.message.as_ref().unwrap().text;
    assert!(
        said.starts_with("the lyrics of ") && said.contains("are not loaded now"),
        "{said}"
    );
    assert_eq!(depth(&s), (0, 1));
}

/// The song at `path`'s lyrics, as [`state`]'s, found for it.
fn song_of(s: &mut State, path: &std::path::Path) -> Lyrics {
    let a = PathBuf::from("/m/a.flac");
    let Some(SongLyrics::Found { lyrics, .. }) = s.karaoke.lyrics.get(&a).cloned() else {
        panic!("the first song's lyrics");
    };
    s.karaoke.lyrics_wanted.push(path.to_owned());
    let found = SongLyrics::Found {
        lyrics: Arc::clone(&lyrics),
        shown: Arc::clone(&lyrics),
        found: Some(Arc::clone(&lyrics)),
    };
    s.karaoke.lyrics.insert(path.to_owned(), found);
    Lyrics::clone(&lyrics)
}

/// Neighbouring steps share their lyrics: one step's end is the next one's
/// start, one allocation, not two.
#[test]
fn neighbouring_steps_share_their_lyrics() {
    use crate::core::history::Snapshot;
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    op(&mut s, Op::LyricsNext);
    op(&mut s, Op::LyricsNotSung);
    let lyrics = |s: &Snapshot| match s {
        Snapshot::Lyrics { lyrics, .. } => Arc::clone(lyrics),
        _ => panic!("{s:?}"),
    };
    let second = s.history.undo(Scope::Lyrics).unwrap();
    let first = s.history.undo(Scope::Lyrics).unwrap();
    assert!(Arc::ptr_eq(&lyrics(&second[0].to), &lyrics(&first[0].from)));
}

/// The text as found not at hand (the song's lyrics asked for again while
/// the editor is open): nothing is written as no edits; each change, an
/// undo too, keeps the edits, and the header says "edited".
#[test]
fn edits_are_kept_while_the_found_text_is_not_at_hand() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    let path = editor(&s).path.clone();
    s.karaoke.lyrics.insert(path, SongLyrics::Pending);
    op(&mut s, Op::LyricsNext);
    op(&mut s, Op::LyricsWrite);
    input(&mut s, LyricsEdit::Draft("too".into()));
    let fx = op(&mut s, Op::Accept);
    assert!(matches!(&written(&fx)[..], [Some(_)]), "{fx:?}");
    for _ in 0..2 {
        let fx = op(&mut s, Op::Undo);
        assert!(matches!(&written(&fx)[..], [Some(_)]), "{fx:?}");
    }
    assert!(crate::core::lyric_edit::edited(&s, editor(&s)));
}

/// A song edited by hand whose kept text is outdated: its answer carries no
/// text as found (never a guess), so the header says "edited", and a mark
/// set and cleared writes the edits, never none.
#[test]
fn edits_are_kept_where_the_kept_text_is_outdated() {
    let mut s = state();
    let mut edited = found_of();
    edited.lines[0].words[1].text = "too".into();
    answer_with(&mut s, Some(&edited), None, None);
    op(&mut s, Op::LyricsEditor);
    assert!(chip(&s));
    for _ in 0..2 {
        let fx = op(&mut s, Op::LyricsNotSung);
        assert!(matches!(&written(&fx)[..], [Some(_)]), "{fx:?}");
    }
    assert!(chip(&s));
}

/// Revert while the text as found is not at hand: no edits written, the
/// editor closed, nothing noted and the song's steps forgotten (nothing to
/// put in their place, no undo to promise or to put edits back).
#[test]
fn revert_without_the_found_text_writes_no_edits_and_closes() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    let path = editor(&s).path.clone();
    s.karaoke.lyrics.insert(path, SongLyrics::Pending);
    input(&mut s, LyricsEdit::AskRevert(true));
    let fx = input(&mut s, LyricsEdit::Revert);
    assert_eq!(written(&fx), [None]);
    assert_eq!(s.screen, Screen::Main);
    let said = &s.message.as_ref().unwrap().text;
    assert_eq!(
        said,
        "Every edit forgotten: the lyrics as found, timed again"
    );
    assert_eq!(depth(&s), (0, 0));
    // The lyrics found again: no undo puts the edits back over them.
    answer(&mut s, None, None);
    op(&mut s, Op::LyricsEditor);
    let fx = op(&mut s, Op::Undo);
    assert!(written(&fx).is_empty());
    assert_eq!(s.message.as_ref().unwrap().text, "Nothing to undo");
}

/// An answer for an undone edit arriving after the editor closed is not
/// shown either; an answer for the words last written is taken, the
/// editor's and the song's, even with other lines or source (a refusal
/// that is not about other words pins nothing).
#[test]
fn only_answers_for_other_words_are_kept_out() {
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    let found = editor(&s).lyrics.clone();
    op(&mut s, Op::LyricsNotSung);
    let marked = editor(&s).lyrics.clone();
    op(&mut s, Op::Undo);
    op(&mut s, Op::Back);
    answer(&mut s, Some(&marked), Some(marked.clone()));
    let path = PathBuf::from("/m/a.flac");
    let shown = |s: &State| match s.karaoke.lyrics.get(&path) {
        Some(SongLyrics::Found { shown, .. }) => Lyrics::clone(shown),
        other => panic!("{other:?}"),
    };
    assert_eq!(shown(&s), found, "closed: still not shown");
    // The words as found timed again, relined and of another source: taken.
    op(&mut s, Op::LyricsEditor);
    let mut timed = found.clone();
    timed.source = Source::Tag;
    let moved = timed.lines[1].words.remove(0);
    timed.lines[0].words.push(moved);
    for w in timed.lines.iter_mut().flat_map(|l| &mut l.words) {
        w.start = w.start.map(|t| t + 0.1);
    }
    answer(&mut s, None, Some(timed.clone()));
    assert_eq!(shown(&s), timed);
    assert_eq!(editor(&s).lyrics, timed, "the editor takes it");
    assert!(editor(&s).word().is_some());
}

/// A write lands once its answer comes: after the lyrics are back as found
/// (an undo, Revert) or edits have landed, an answer of another text (a
/// better fitting one found) is shown, not kept out.
#[test]
fn a_write_landed_lets_later_answers_through() {
    let mut s = state();
    let path = PathBuf::from("/m/a.flac");
    let shown = |s: &State| match s.karaoke.lyrics.get(&path) {
        Some(SongLyrics::Found { shown, .. }) => Lyrics::clone(shown),
        other => panic!("{other:?}"),
    };
    let mut better = found_of();
    better.lines[0].words[2].text = "tree".into();
    let mut timed = better.clone();
    timed.lines[0].words[0].start = Some(9.9);
    // Undone back to as found, the editor closed.
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    op(&mut s, Op::Undo);
    op(&mut s, Op::Back);
    answer_with(&mut s, None, Some(timed.clone()), Some(better.clone()));
    assert_eq!(shown(&s), timed, "after an undo to as found");
    // Revert.
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    input(&mut s, LyricsEdit::AskRevert(true));
    input(&mut s, LyricsEdit::Revert);
    answer_with(&mut s, None, Some(timed.clone()), Some(better.clone()));
    assert_eq!(shown(&s), timed, "after Revert");
    // Edits landed by their answer, then another text.
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNotSung);
    let marked = editor(&s).lyrics.clone();
    op(&mut s, Op::Back);
    answer(&mut s, Some(&marked), Some(marked.clone()));
    assert!(s.karaoke.written.is_empty(), "landed");
    answer_with(&mut s, None, Some(timed.clone()), Some(better));
    assert_eq!(shown(&s), timed, "after edits landed");
}

/// A word moved to an aligner-like time, its edits kept in the file and
/// read back (as the worker does before it times the song): the answer
/// for them lands the write, the song shows it and the editor takes it.
#[test]
fn edits_read_back_from_the_file_land() {
    use crate::work::lyrics::edits;
    let mut s = state();
    op(&mut s, Op::LyricsEditor);
    op(&mut s, Op::LyricsNext);
    let fx = input(
        &mut s,
        Change::SetTimes(11.234_567_89, 11.456_789_12).into(),
    );
    let [Some(kept)] = &written(&fx)[..] else {
        panic!("{fx:?}");
    };
    let pin = editor(&s).lyrics.lines[0].words[1].edit.pin.unwrap();
    assert_eq!(pin, (11.234_568, 11.456_789), "kept to the microsecond");
    let dir = jodel_testkit::TempDir::new("lyric-edit-pins");
    edits::save(&dir.join("song"), Some(kept)).unwrap();
    let loaded = edits::load(&dir.join("song")).unwrap();
    assert!(crate::core::lyric_edit::same_words(&loaded, kept));
    let mut timed = editor(&s).lyrics.clone();
    timed.lines[1].words[0].start = Some(13.05);
    answer(&mut s, Some(&loaded), Some(timed.clone()));
    assert!(s.karaoke.written.is_empty(), "the write landed");
    assert_eq!(*shown_of(&s), timed);
    assert_eq!(editor(&s).lyrics, timed, "the editor takes it");
}

// Lines put in where a recogniser heard them sung, and stretches of words
// missing ([`jodel_lyrics::Line::heard`]): the editor shows both.

use jodel_lyrics::{Heard, Line};

/// [`state`] as timed with what its text leaves out: its last line put in
/// again twice where it was heard (from 15.5 s and from 18 s), and the
/// stretch before them where words were heard that no line has marked
/// (14.6 to 15.4 s, "la di da" heard).
fn heard_state() -> State {
    let mut s = state();
    let path = s.queue.paths[0].clone();
    let Some(SongLyrics::Found { shown, .. }) = s.karaoke.lyrics.get(&path) else {
        unreachable!("the song's lyrics");
    };
    let mut timed = Lyrics::clone(shown);
    let heard = |start: f64, end: f64, text: &str| Heard {
        start,
        end,
        text: text.into(),
    };
    let again = |line: &Line, from: f64| {
        let mut line = line.clone();
        for (k, w) in line.words.iter_mut().enumerate() {
            let at = from + 0.5 * k as f64;
            (w.start, w.end) = (Some(at), Some(at + 0.4));
        }
        line.heard = Some(heard(from - 0.1, from + 1.0, "four five"));
        line
    };
    let (first, second) = (again(&timed.lines[1], 15.5), again(&timed.lines[1], 18.0));
    let missing = Line::missing_words(heard(14.6, 15.4, "la di da"));
    timed.lines.extend([missing, first, second]);
    let timed = Arc::new(timed);
    if let Some(SongLyrics::Found { lyrics, shown, .. }) = s.karaoke.lyrics.get_mut(&path) {
        (*lyrics, *shown) = (Arc::clone(&timed), timed);
    }
    s
}

/// A line put in where it was heard has a sign on its words and says so
/// selected; a stretch of words missing is marked over the lane, what was
/// heard there a hint: no box of it, no word of it to select. The outline
/// says both.
#[test]
fn a_line_put_in_and_words_missing_are_shown() {
    use crate::view::lyrics::{Editor, Missing, PUT_IN};
    let mut s = heard_state();
    op(&mut s, Op::LyricsEditor);
    let shown = Editor::of(&s).unwrap();
    let signed: Vec<(WordAt, bool)> = shown.words.iter().map(|w| (w.at, w.put_in)).collect();
    let mut want: Vec<(WordAt, bool)> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
        .map(|(l, w)| (at(l, w), false))
        .to_vec();
    want.extend([(at(3, 0), true), (at(3, 1), true)]);
    assert_eq!(signed, want, "the second put in is out of view");
    assert_eq!(
        shown.missing,
        [Missing {
            start: 14.6,
            end: 15.4,
            heard: "la di da".into()
        }]
    );
    let outline = shown.to_string();
    assert!(
        outline.contains("words missing, heard: “la di da”"),
        "{outline}"
    );
    assert!(outline.contains(" put-in]"), "{outline}");
    // From the line's last word on: the first put in's, the mark passed.
    input(
        &mut s,
        LyricsEdit::Edit(Edit::Select(Selection::Word(at(1, 1)))),
    );
    op(&mut s, Op::LyricsNext);
    assert_eq!(editor(&s).selected, Some(at(3, 0)));
    let shown = Editor::of(&s).unwrap();
    assert!(shown.selected.as_ref().is_some_and(|w| w.put_in));
    assert!(shown.to_string().contains(PUT_IN));
}

/// A line put in is taken out as any line, its text written empty and
/// kept: the edits written have the text's lines and the other line put
/// in (a line of the text now), no mark. Both taken out, the text is the
/// one found, but not as found (timed so, they would be put back in): the
/// edits are written. Lines put in as they were put in are as found: no
/// "edited by hand", and undone back to them, no edits.
#[test]
fn a_line_put_in_is_taken_out_as_any() {
    let mut s = heard_state();
    op(&mut s, Op::LyricsEditor);
    assert!(!chip(&s), "as found, its lines put in");
    let take_out = |s: &mut State, line: usize| {
        input(
            s,
            LyricsEdit::Edit(Edit::Select(Selection::Word(at(line, 1)))),
        );
        op(s, Op::LyricsWriteLine);
        input(s, LyricsEdit::Draft(String::new()));
        op(s, Op::Accept)
    };
    let texts = |l: &Lyrics| -> Vec<String> { l.lines.iter().map(Line::text).collect() };
    let fx = take_out(&mut s, 3);
    let lines = &editor(&s).lyrics;
    assert_eq!(
        texts(lines),
        ["one two three", "four five", "", "four five"]
    );
    assert!(lines.lines[3].is_put_in(), "the other one");
    let [Some(edits)] = &written(&fx)[..] else {
        panic!("{fx:?}");
    };
    assert_eq!(texts(edits), ["one two three", "four five", "four five"]);
    assert!(edits.lines.iter().all(|l| l.heard.is_none()), "no mark");
    assert!(chip(&s));
    let fx = take_out(&mut s, 3);
    let [Some(edits)] = &written(&fx)[..] else {
        panic!("{fx:?}");
    };
    assert_eq!(texts(edits), ["one two three", "four five"]);
    op(&mut s, Op::Undo);
    op(&mut s, Op::Undo);
    assert_eq!(editor(&s).lyrics.lines.len(), 5);
    assert!(editor(&s).lyrics.lines[3].is_put_in());
    assert!(!chip(&s));
    // A word of a line put in written otherwise: edited.
    input(
        &mut s,
        LyricsEdit::Edit(Edit::Select(Selection::Word(at(3, 0)))),
    );
    op(&mut s, Op::LyricsWrite);
    input(&mut s, LyricsEdit::Draft("for".into()));
    let fx = op(&mut s, Op::Accept);
    assert!(matches!(&written(&fx)[..], [Some(_)]), "{fx:?}");
}
