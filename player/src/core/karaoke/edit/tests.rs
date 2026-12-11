//! Edit Mode's tests: in and out (asked with edits not saved, saved when
//! left another way), the keys it takes, the words moved, made longer,
//! their pitch set and slid, selected, taken out and written, a line
//! written; the draft shown until Save; undo and redo by song; Revert; the
//! timing coming back; the run not sung whole.

use std::path::PathBuf;
use std::sync::Arc;

use jodel_lyrics::{Lyrics, Source};
use jodel_playback::{Command, PlayState};
use jodel_rhythm::waveform::Melody;

use super::*;
use crate::config::Config;
use crate::core::history::Scope;
use crate::core::keymap::{lookup, Key, KeyCode, Meaning};
use crate::core::{update, Action, Screen, Side, DOUBLE_CLICK_MS};

/// The song's path.
fn path() -> PathBuf {
    PathBuf::from("/m/a.flac")
}

/// "one two three / four five", each word a second from 10 s, half a
/// second long.
fn song() -> Lyrics {
    let mut l = Lyrics::parse_text("one two three\nfour five\n", Source::Lrclib);
    for (k, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
        (w.start, w.end, w.confidence) = (Some(10.0 + k as f64), Some(10.5 + k as f64), 0.9);
    }
    l
}

/// Karaoke mode on a queue of one song, "one two three / four five" on
/// it, its text as found at hand, its notes made from a melody on C4 (but
/// "two" on E4), the song paused in its first line.
fn state() -> State {
    let mut s = State::new("/m".into(), Config::default());
    s.side = Side::Karaoke;
    s.screen = Screen::Karaoke;
    s.queue.paths = vec![path()];
    s.karaoke.lyrics_wanted = vec![path()];
    s.karaoke.held = Some(0);
    let l = Arc::new(song());
    s.karaoke.lyrics.insert(
        path(),
        SongLyrics::Found {
            lyrics: Arc::clone(&l),
            found: Some(Arc::clone(&l)),
            shown: Arc::clone(&l),
        },
    );
    let mut m = Melody {
        cents: vec![6000; 1600],
        sure: vec![255; 1600],
    };
    for c in &mut m.cents[1100..1150] {
        *c = 6400;
    }
    let waveform = crate::core::singing::melodic(&m);
    s.karaoke.singing.prepare(&path(), &l, &waveform);
    s
}

fn op(s: &mut State, op: Op) -> Vec<Effect> {
    update(s, Action::Op(op))
}

fn act(s: &mut State, what: EditAct) -> Vec<Effect> {
    update(s, Action::KaraokeEdit(what))
}

fn edit(s: &State) -> &EditMode {
    edit_mode(s).expect("Edit Mode on")
}

/// The song's lyrics as it shows them.
fn shown_lyrics(s: &State) -> Arc<Lyrics> {
    match s.karaoke.lyrics.get(&path()) {
        Some(SongLyrics::Found { shown, .. }) => Arc::clone(shown),
        _ => panic!("no lyrics"),
    }
}

/// The edits written, by every save among `fx`.
fn saves(fx: &[Effect]) -> Vec<Option<Lyrics>> {
    fx.iter()
        .filter_map(|e| match e {
            Effect::SaveLyricEdits(_, edits) => Some(edits.clone()),
            _ => None,
        })
        .collect()
}

fn hold(s: &mut State, (line, word): (usize, usize), part: Part) {
    act(s, EditAct::Hold { line, word, part });
}

/// `cents` as a share of the lane at the word `(line, word)` (its first
/// note's scale), as the pointer's drag gives it.
fn up(s: &State, (line, word): (usize, usize), cents: f64) -> f64 {
    let notes = &s.karaoke.singing.notes;
    let k = (notes.lines[line].notes.iter()).position(|n| n.word == word);
    cents / notes.lane_reach(line, k.unwrap()).unwrap()
}

/// A drag of the word at `at` by `secs` across or `cents` up, let go of.
fn drag(s: &mut State, at: (usize, usize), part: Part, (secs, cents): (f64, f64)) {
    hold(s, at, part);
    let across = secs != 0.0;
    let up = up(s, at, cents);
    act(s, EditAct::Drag { secs, up, across });
    act(s, EditAct::Drop);
}

/// Whether `pin` is set within a hair of `want`.
fn pinned(pin: Option<(f64, f64)>, want: (f64, f64)) -> bool {
    pin.is_some_and(|(a, b)| (a - want.0).abs() < 1e-6 && (b - want.1).abs() < 1e-6)
}

fn word(s: &State, line: usize, word: usize) -> jodel_lyrics::Word {
    edit(s).editor.lyrics.lines[line].words[word].clone()
}

/// The undo and redo there are of the song.
fn depth(s: &State) -> (usize, usize) {
    s.history.depth(Scope::lyrics(&path()))
}

/// `home` pauses a song playing and turns Edit Mode on, its keys in force
/// before the mode's; `home` again turns it off; it comes and goes over
/// [`SLIDE_MS`].
#[test]
fn home_pauses_the_song_and_turns_edit_mode_on_and_off() {
    let mut s = state();
    s.playing.state = PlayState::Playing;
    assert_eq!(
        lookup(&s, Key::plain(KeyCode::Home)),
        Some(Meaning::Op(Op::KaraokeEdit))
    );
    let fx = op(&mut s, Op::KaraokeEdit);
    assert!(fx.contains(&Effect::Engine(Command::Pause)));
    assert!(on(&s));
    let ctx = crate::core::keymap::contexts(&s);
    assert_eq!(ctx[..2], [Context::KaraokeEdit, Context::KaraokeMode]);
    assert_eq!(Scope::shown(&s), Some(Scope::lyrics(&path())));
    // Sliding in.
    s.drawn_ms = Some(s.now_ms + SLIDE_MS / 2);
    assert!(shown(&s) > 0.0 && shown(&s) < 1.0 && moving(&s));
    s.drawn_ms = Some(s.now_ms + SLIDE_MS);
    assert_eq!(shown(&s), 1.0);
    op(&mut s, Op::KaraokeEdit);
    assert!(!on(&s) && view(&s).is_some_and(|v| !v.on), "going");
    assert_eq!(Scope::shown(&s), None);
}

/// Edit Mode is for listening: coming on it drops a game pause's count-in,
/// its own pause (by `home` or in it) sets none, and none is left after it.
#[test]
fn edit_mode_leaves_no_count_in_on_resume() {
    let mut s = state();
    s.karaoke.count_in_on_resume = true;
    op(&mut s, Op::KaraokeEdit);
    assert!(!s.karaoke.count_in_on_resume, "dropped as it comes on");
    // The engine's word of `home`'s pause.
    s.playing.state = PlayState::Playing;
    update(
        &mut s,
        Action::Engine(jodel_playback::Event::State(PlayState::Paused)),
    );
    assert!(!s.karaoke.count_in_on_resume, "home's pause sets none");
    op(&mut s, Op::KaraokeEdit);
    assert!(!on(&s));
    assert!(!s.karaoke.count_in_on_resume, "none after it");
}

/// In Edit Mode `enter` (and Next's other keys) starts no song, with or
/// without a question; `N` and `P` wait for it to be left, a question open
/// or not; undo and redo with a question open only call it off.
#[test]
fn edit_mode_keeps_the_keys_that_would_start_or_change_the_song() {
    let mut s = state();
    s.queue.paths.push(PathBuf::from("/m/b.flac"));
    op(&mut s, Op::KaraokeEdit);
    for key in [Op::Accept, Op::KaraokeNext, Op::Open] {
        let fx = op(&mut s, key);
        assert!(fx.is_empty() && s.karaoke.countdown.is_none(), "{key:?}");
        assert_eq!(s.karaoke.held, Some(0));
    }
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    for key in [Op::Skip, Op::Previous] {
        op(&mut s, key);
        assert_eq!(s.karaoke.held, Some(0), "{key:?}");
        assert!(on(&s));
    }
    // Undo with the question open: called off, the draft as it was.
    let draft = edit(&s).editor.lyrics.clone();
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).doing, Doing::Idle);
    assert_eq!(edit(&s).editor.lyrics, draft);
    assert_eq!(depth(&s), (1, 0));
}

/// A run Edit Mode was on in is never sung whole: not once the scoring
/// starts over (the notes made anew by an edit, a seek back), only a new
/// run (another song, Next from the start) forgets it.
#[test]
fn a_run_edit_mode_was_on_in_is_not_sung_whole() {
    use crate::core::karaoke::result::{Before, SongResult};
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Save);
    assert!(!on(&s));
    // The scoring started over as the edits came: still edited.
    let lyrics = shown_lyrics(&s);
    let m = Melody {
        cents: vec![6000; 1600],
        sure: vec![255; 1600],
    };
    s.karaoke
        .singing
        .prepare(&path(), &lyrics, &crate::core::singing::melodic(&m));
    s.karaoke.singing.restart();
    assert!(s.karaoke.run_edited);
    let mut tally = crate::core::singing::Tally::default();
    (tally.hit_words, tally.scored_words, tally.score) = (5, 5, 500);
    let result =
        |edited| SongResult::new("a".into(), (&tally, edited), Vec::new(), 5, Before::First);
    assert!(!result(s.karaoke.run_edited).whole);
    assert!(result(false).whole);
    crate::core::karaoke::new_run(&mut s);
    assert!(!s.karaoke.run_edited);
}

/// A word dragged by its middle across moves in time, set by hand; by an
/// end across, that end; up or down by its middle, its whole pitch by
/// whole semitones from its notes'; by an end, that end onto a semitone, a
/// slide, the other end as it was; each drag one step once let go of,
/// shown at once, nothing saved.
#[test]
fn a_word_is_moved_made_longer_and_its_pitch_set_by_dragging() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert_eq!(edit(&s).editor.selected, Some(WordAt { line: 0, word: 1 }));
    drag(&mut s, (0, 2), Part::End, (0.3, 0.0));
    assert!(pinned(word(&s, 0, 2).edit.pin, (12.0, 12.8)));
    // "two" on E4 (its notes'), up three semitones and a little.
    let fx = act(
        &mut s,
        EditAct::Hold {
            line: 0,
            word: 1,
            part: Part::Middle,
        },
    );
    assert!(fx.is_empty());
    let (a, b) = (up(&s, (0, 1), 310.0), up(&s, (0, 1), 290.0));
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: a,
            across: false,
        },
    );
    // Once it went up, across moves it no more.
    act(
        &mut s,
        EditAct::Drag {
            secs: 1.0,
            up: b,
            across: true,
        },
    );
    act(&mut s, EditAct::Drop);
    assert_eq!(word(&s, 0, 1).edit.pitch, Some((6700.0, 6700.0)));
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    // Its end down two: a slide from G4 to F4.
    drag(&mut s, (0, 1), Part::End, (0.0, -200.0));
    assert_eq!(word(&s, 0, 1).edit.pitch, Some((6700.0, 6500.0)));
    // "one" (C4 from its notes, not set by hand): its start up a little
    // more than a tone, onto D4; its end where it was.
    drag(&mut s, (0, 0), Part::Start, (0.0, 230.0));
    assert_eq!(word(&s, 0, 0).edit.pitch, Some((6200.0, 6000.0)));
    // Shown as edited, a step each, nothing saved.
    assert_eq!(*shown_lyrics(&s), edit(&s).editor.lyrics);
    assert_eq!(depth(&s), (5, 0));
    assert!(edit(&s).editor.unsaved());
}

/// While a word is dragged its notes follow it, the scoring kept (nothing
/// of the run starts over); let go of, the lyrics as edited are the notes'
/// and the scoring starts over once.
#[test]
fn a_drag_moves_the_notes_without_starting_the_scoring_over() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let starts = s.karaoke.singing.starts();
    hold(&mut s, (0, 1), Part::Middle);
    assert!(holding(&s));
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.3,
            up: 0.0,
            across: true,
        },
    );
    let lyrics = shown_lyrics(&s);
    s.karaoke.singing.renote(&lyrics);
    let two = (s.karaoke.singing.notes.lines[0].notes.iter()).find(|n| n.word == 1);
    assert!(
        two.is_some_and(|n| (n.start - 11.3).abs() < 1e-6),
        "{two:?}"
    );
    assert_eq!(s.karaoke.singing.starts(), starts);
    act(&mut s, EditAct::Drop);
    assert!(!holding(&s));
}

/// A word with no pitch scale on the lane (its notes not the song's) is
/// still moved across; up and down does nothing to it.
#[test]
fn a_word_without_a_pitch_scale_still_moves_in_time() {
    let mut s = state();
    s.karaoke.singing = crate::core::singing::Singing::default();
    op(&mut s, Op::KaraokeEdit);
    hold(&mut s, (0, 1), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: 0.5,
            across: false,
        },
    );
    act(&mut s, EditAct::Drop);
    assert_eq!(word(&s, 0, 1).edit.pitch, None);
    hold(&mut s, (0, 1), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.2,
            up: 0.0,
            across: true,
        },
    );
    act(&mut s, EditAct::Drop);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
}

/// A click selects a word; `delete` takes it out (and with nothing
/// selected does nothing); a double click writes it, kept with enter, left
/// as it was with esc; a double click on a line writes the line (words
/// put in among it); a press elsewhere while writing keeps the text.
#[test]
fn words_are_selected_taken_out_and_written_and_lines_written() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).editor.lyrics, song(), "nothing selected");
    let click = |s: &mut State, at: (usize, usize)| {
        hold(s, at, Part::Middle);
        act(s, EditAct::Drop);
    };
    click(&mut s, (1, 0));
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).editor.lyrics.lines[1].text(), "five");
    // Written: a double click (the second soon after).
    s.now_ms += DOUBLE_CLICK_MS * 2;
    click(&mut s, (0, 0));
    s.now_ms += DOUBLE_CLICK_MS / 2;
    click(&mut s, (0, 0));
    assert!(writing(&s));
    assert_eq!(
        lookup(&s, Key::plain(KeyCode::Enter)),
        Some(Meaning::Op(Op::Accept))
    );
    act(&mut s, EditAct::Draft("won".into()));
    op(&mut s, Op::Accept);
    assert!(!writing(&s));
    assert_eq!(edit(&s).editor.lyrics.lines[0].text(), "won two three");
    // Left as it was with esc.
    s.now_ms += DOUBLE_CLICK_MS * 2;
    click(&mut s, (0, 1));
    click(&mut s, (0, 1));
    act(&mut s, EditAct::Draft("to".into()));
    op(&mut s, Op::Back);
    assert!(!writing(&s) && on(&s), "esc left the text, not Edit Mode");
    assert_eq!(edit(&s).editor.lyrics.lines[0].text(), "won two three");
    // A line: its backing words, a word put in; kept by a press elsewhere.
    s.now_ms += DOUBLE_CLICK_MS * 2;
    act(&mut s, EditAct::PressLine(1));
    act(&mut s, EditAct::PressLine(1));
    assert_eq!(
        edit(&s).writing(),
        Some(&Writing {
            target: Target::Line(1),
            text: "five".into()
        })
    );
    act(&mut s, EditAct::Draft("(oh) five alive".into()));
    hold(&mut s, (0, 0), Part::Middle);
    act(&mut s, EditAct::Drop);
    let line = &edit(&s).editor.lyrics.lines[1];
    assert_eq!(line.text(), "(oh) five alive");
    assert!(line.words[0].backing);
    // Every change one step; nothing saved; the song shows the draft.
    assert_eq!(depth(&s), (3, 0));
    assert_eq!(shown_lyrics(&s).lines[1].text(), "(oh) five alive");
}

/// The edits are a draft until Save: written once (their edits, the song
/// timed again), then nothing unsaved; Save with nothing new saves
/// nothing. The timing coming back is taken in place of the draft.
#[test]
fn save_writes_the_draft_and_the_timing_coming_back_is_taken() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let fx = act(&mut s, EditAct::Save);
    let saved = saves(&fx);
    assert_eq!(saved.len(), 1);
    let edits = saved[0].clone().expect("edits");
    assert!(pinned(edits.lines[0].words[1].edit.pin, (11.2, 11.7)));
    assert!(!edit(&s).editor.unsaved() && on(&s));
    assert!(saves(&act(&mut s, EditAct::Save)).is_empty());
    // The song timed again with them: taken, nothing unsaved.
    let mut timed = edit(&s).editor.lyrics.clone();
    timed.lines[0].words[2].start = Some(11.75);
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: edits.clone(),
        timed: Some(timed.clone()),
        found: Some(Box::new(song())),
    };
    update(&mut s, Action::Lyrics(path(), answer));
    assert_eq!(edit(&s).editor.lyrics, timed);
    assert_eq!(*shown_lyrics(&s), timed);
    assert!(!edit(&s).editor.unsaved());
    // A timing of other words (the song's as found) while a draft is under
    // way: the draft stays what the song shows.
    drag(&mut s, (1, 0), Part::Middle, (-0.2, 0.0));
    let draft = edit(&s).editor.lyrics.clone();
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: song(),
        timed: Some(song()),
        found: Some(Box::new(song())),
    };
    update(&mut s, Action::Lyrics(path(), answer));
    assert_eq!(*shown_lyrics(&s), draft);
}

/// Leaving with edits not saved asks: Keep editing stays; Discard puts the
/// lyrics as saved back (shown at once; undone, the draft comes back) and
/// leaves; Save saves and leaves. Without edits it leaves at once.
#[test]
fn leaving_with_edits_not_saved_asks_save_discard_or_keep_editing() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    // Esc (or home) again: Keep editing.
    op(&mut s, Op::Back);
    assert_eq!(edit(&s).asking(), None);
    assert!(on(&s));
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Discard);
    assert!(!on(&s));
    assert_eq!(*shown_lyrics(&s), song());
    // Back on, the edits undone back: a draft again.
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::Undo);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert!(edit(&s).editor.unsaved());
    // Asked, enter: Save, and out.
    op(&mut s, Op::KaraokeEdit);
    let fx = op(&mut s, Op::Accept);
    assert_eq!(saves(&fx).len(), 1);
    assert!(!on(&s));
    // Nothing unsaved: out at once.
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    assert!(!on(&s));
}

/// Undo and redo in Edit Mode: each change put back as a draft, the word
/// it changed selected; not saved; another song's steps are not its.
#[test]
fn undo_and_redo_put_the_draft_back_a_gesture_at_a_time() {
    let mut s = state();
    // Another song's step, from before.
    let other = Scope::lyrics(std::path::Path::new("/m/b.flac"));
    assert_ne!(other, Scope::lyrics(&path()));
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    drag(&mut s, (1, 1), Part::Start, (-0.1, 0.0));
    assert_eq!(depth(&s), (2, 0));
    assert_eq!(s.history.depth(other), (0, 0));
    assert_eq!(
        view(&s).unwrap().steps,
        Steps {
            undo: true,
            redo: false
        }
    );
    let fx = op(&mut s, Op::Undo);
    assert!(saves(&fx).is_empty());
    assert_eq!(word(&s, 1, 1).edit.pin, None);
    assert_eq!(edit(&s).editor.selected, Some(WordAt { line: 1, word: 1 }));
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).editor.lyrics, song());
    assert_eq!(*shown_lyrics(&s), song());
    op(&mut s, Op::Redo);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert_eq!(depth(&s), (1, 1));
    // Out of Edit Mode undo is none of its.
    act(&mut s, EditAct::Save);
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::Undo);
    assert_eq!(depth(&s), (1, 1));
}

/// Revert asks first; answered, every edit of the song is forgotten (no
/// edits written, the song timed again), Edit Mode off; the song shows its
/// text as found. Called off, nothing.
#[test]
fn revert_asks_then_forgets_every_edit() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    act(&mut s, EditAct::Save);
    act(&mut s, EditAct::AskRevert);
    assert_eq!(edit(&s).asking(), Some(Ask::Revert));
    act(&mut s, EditAct::Stay);
    assert_eq!(edit(&s).asking(), None);
    act(&mut s, EditAct::AskRevert);
    let fx = op(&mut s, Op::Accept);
    assert_eq!(saves(&fx), [None]);
    assert!(!on(&s));
    assert_eq!(*shown_lyrics(&s), song());
}

/// Left any other way than its own (Karaoke mode left round its keys, the
/// song gone on to the next), Edit Mode goes and its edits not saved are
/// saved, and said; with nothing unsaved, nothing is written.
#[test]
fn edit_mode_left_another_way_saves_its_edits() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let draft = edit(&s).editor.lyrics.clone();
    let fx = update(&mut s, Action::ShowSide(Side::Karaoke));
    assert!(s.karaoke.edit.is_none());
    assert_eq!(saves(&fx).len(), 1);
    assert_eq!(*shown_lyrics(&s), draft);
    assert!(s.message.as_ref().is_some_and(|m| m.text.contains("saved")));
    let mut s = state();
    s.queue.paths.push(PathBuf::from("/m/b.flac"));
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    s.karaoke.held = Some(1);
    let now = s.now_ms + 1;
    let fx = update(&mut s, Action::Tick(now));
    assert_eq!(saves(&fx).len(), 1);
    assert!(!on(&s));
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let fx = update(&mut s, Action::ShowSide(Side::Karaoke));
    assert!(saves(&fx).is_empty() && s.karaoke.edit.is_none());
}

/// What Edit Mode shows: the word selected and held, as the stage counts
/// them (lines with words), the text written.
#[test]
fn the_view_counts_words_as_the_stage_does() {
    let mut s = state();
    let mut gap = song();
    gap.lines.insert(1, jodel_lyrics::Line::default());
    let gap = Arc::new(gap);
    if let Some(SongLyrics::Found { shown, .. }) = s.karaoke.lyrics.get_mut(&path()) {
        *shown = gap;
    }
    op(&mut s, Op::KaraokeEdit);
    hold(&mut s, (1, 1), Part::End);
    let v = view(&s).unwrap();
    let five = SungWord { line: 1, word: 1 };
    assert_eq!(v.selected, Some(five));
    assert_eq!(
        v.held,
        Some(HeldShown {
            word: five,
            part: Part::End
        })
    );
    act(&mut s, EditAct::Drop);
    act(&mut s, EditAct::PressLine(1));
    act(&mut s, EditAct::PressLine(1));
    let writing = view(&s).unwrap().writing.unwrap();
    assert_eq!((writing.line, writing.word), (1, None));
    assert_eq!(writing.text, "four five");
}

/// A drag up or down by less than half a semitone (a wobble of the hand)
/// changes nothing: no pitch set, no step to undo, the song as it was.
#[test]
fn a_wobble_short_of_a_semitone_changes_nothing() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let before = edit(&s).editor.lyrics.clone();
    for part in [Part::Middle, Part::Start, Part::End] {
        drag(&mut s, (0, 1), part, (0.0, 40.0));
        assert_eq!(edit(&s).editor.lyrics, before, "{part:?}");
        assert_eq!(word(&s, 0, 1).edit.pitch, None, "{part:?}");
    }
    assert_eq!(depth(&s), (0, 0), "no step to undo");
    // Up two semitones and back down, in one drag: nothing either.
    hold(&mut s, (0, 1), Part::Middle);
    let two = up(&s, (0, 1), 200.0);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: two,
            across: false,
        },
    );
    assert_ne!(edit(&s).editor.lyrics, before);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: two / 8.0,
            across: false,
        },
    );
    assert_eq!(edit(&s).editor.lyrics, before);
    act(&mut s, EditAct::Drop);
    assert_eq!(depth(&s), (0, 0));
}

/// A word held: `del` does not take it out (nor spoils its drag); `home`
/// lets it go first, so its drag is one step to undo (asked to save, as
/// any edit), and leaving another way saves it.
#[test]
fn keys_while_a_word_is_held_let_it_go_first() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    hold(&mut s, (0, 1), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.25,
            up: 0.0,
            across: true,
        },
    );
    let dragged = edit(&s).editor.lyrics.clone();
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).editor.lyrics, dragged, "the word held stays");
    assert!(holding(&s));
    // Home: let go (one step), then asked about the edit.
    op(&mut s, Op::KaraokeEdit);
    assert!(!holding(&s));
    assert_eq!(depth(&s), (1, 0));
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    act(&mut s, EditAct::Stay);
    // Held again and the mode left round its keys: saved, the drag in it.
    hold(&mut s, (0, 2), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.25,
            up: 0.0,
            across: true,
        },
    );
    s.screen = Screen::Main;
    let fx = update(&mut s, Action::Tick(1));
    assert_eq!(saves(&fx).len(), 1, "{fx:?}");
    assert_eq!(depth(&s), (2, 0));
}
