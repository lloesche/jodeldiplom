//! The lyrics editor's actions: a song's words selected, moved, made
//! longer or shorter, marked as not to be sung, the voice's level set over
//! them, their text edited, and every change undone and redone. The
//! editor ([`LyricEditor`]) holds the song's lyrics as edited, its
//! selection and its screen; it is pure.
//!
//! - **Times:** a word moved or made longer or shorter is set by hand
//!   ([`jodel_lyrics::WordEdit::pin`]): never across a word set by hand
//!   before it or after it, never shorter than [`SHORTEST`]; the words
//!   not set by hand that it now covers make room at once (the aligner fits
//!   them around it when it times the song again). Its letters keep their
//!   places in it, stretched with it.
//! - **Marks:** a word is marked as not to be sung, or not, and the voice's
//!   level over it set (dB against the voice as recorded) or cleared.
//! - **Text:** a word or a line replaced (several words where the text
//!   has several), put in before or after the one selected, or taken out.
//!   A word replaced keeps its times and marks; words put in are timed
//!   between their neighbours until the song is timed again; a line
//!   replaced by as many words keeps their times, else its new words are
//!   spread over its time.
//! - **Lines put in:** the timing of the text as found may put lines in
//!   where a recogniser heard them sung ([`Line::is_put_in`]). They are the
//!   lyrics as found, no edit, and come into an editor opened before that
//!   timing ([`LyricEditor::timed_again`]); one taken out or written
//!   otherwise is an edit, even where what is left is the text as found
//!   ([`as_found`]), and the edits keep the others as lines of the text.
//! - **History:** the app's one history ([`crate::core::history`]), the
//!   editor its scope ([`Scope::Lyrics`]): every change of the lyrics
//!   passes through [`changed`], which notes them before and after. A
//!   change is a step: a key's (its repeats too, as long as it is held),
//!   a word's drag (once let go of), a text written (once kept: what is
//!   typed in the field is the field's own, never a step of its own).
//!   Undo and redo put a song's lyrics back ([`put_back`]), the editor on
//!   that song, the word where they changed selected; written as any
//!   change. Revert (every edit forgotten) is a change too, undone as any.
//!
//! In the app ([`act`]): the editor opens on the song karaoke is about as
//! its screen ([`Screen::Lyrics`], which holds it: [`screen`]), and each
//! change is shown at once (the song's lyrics as shown are the editor's, so
//! its bubbles' notes are read from the melody over the new times) and kept
//! ([`Effect::SaveLyricEdits`]): the lyrics' worker keeps the edits and
//! times the song again with them, and the song timed comes back as any
//! lyrics do. There is nothing unsaved: an undo is kept as a change is.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_lyrics::{Line, Lyrics, Word, WordAt};

use super::history::{Item, Scope, Snapshot};
use super::karaoke::{self, SongLyrics, Written};
use super::{Effect, Screen, State};
use crate::core::timeview::PanInput;
use screen::{Ctx, Draft, Held};

pub mod screen;

/// The shortest a word can be made by hand, in seconds.
pub const SHORTEST: f64 = 0.05;

/// What a press on a word holds: its start, its middle (all of it) or its
/// end; what a key nudges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// Its start: dragged, its start moves.
    Start,
    /// All of it: dragged, it moves.
    Middle,
    /// Its end: dragged, its end moves.
    End,
}

/// Another word selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// This one.
    Word(WordAt),
    /// The next word (over lines).
    Next,
    /// The word before.
    Previous,
}

/// A change to the lyrics at the word selected (or its line).
#[derive(Clone, Debug, PartialEq)]
pub enum Change {
    /// Moves its start by this many seconds (its end stays).
    NudgeStart(f64),
    /// Moves its end by this many seconds (its start stays).
    NudgeEnd(f64),
    /// Moves it whole by this many seconds.
    Move(f64),
    /// Sets its start and end, in seconds into the song.
    SetTimes(f64, f64),
    /// Marks it as not to be sung, or to be sung.
    NotSung(bool),
    /// Sets the voice's level over it, in dB against the voice as recorded
    /// (`None`: as the karaoke's voice level has it).
    Voice(Option<f32>),
    /// Replaces its text (several words where there are several; none takes
    /// it out).
    ReplaceWord(String),
    /// Puts the words of a text in after it, or before it.
    InsertWord {
        /// After it, else before.
        after: bool,
        /// The text.
        text: String,
    },
    /// Takes it out (its line too, when it was the last word).
    DeleteWord,
    /// Replaces its line's words with those of a text (none takes the line
    /// out).
    ReplaceLine(String),
    /// Puts a line of a text's words in after its line, or before it.
    InsertLine {
        /// After it, else before.
        after: bool,
        /// The text.
        text: String,
    },
    /// Takes its line out.
    DeleteLine,
}

impl Change {
    /// The change that moves `part` of a word by `by` seconds: its start,
    /// all of it, or its end.
    pub fn nudge(part: Part, by: f64) -> Change {
        match part {
            Part::Start => Change::NudgeStart(by),
            Part::Middle => Change::Move(by),
            Part::End => Change::NudgeEnd(by),
        }
    }
}

/// One action of the editor's.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// Selects another word.
    Select(Selection),
    /// Changes the lyrics, one step of the history.
    Change(Change),
}

/// The editor on one song's lyrics.
#[derive(Clone, Debug, PartialEq)]
pub struct LyricEditor {
    /// The song.
    pub path: PathBuf,
    /// Its lyrics as edited, timed as shown.
    pub lyrics: Lyrics,
    /// The word selected.
    pub selected: Option<WordAt>,
    /// What its screen shows and holds.
    pub screen: screen::EditorScreen,
    /// Its lyrics as the history's last step left them: the next step's
    /// start shares them while they are the same.
    noted: Option<Arc<Lyrics>>,
    /// The text of the lines the timing of the text as found put in where a
    /// recogniser heard them ([`put_in`]), as the editor had that timing
    /// (opened on it, or taken since: [`LyricEditor::timed_again`]): its
    /// lyrics are as found only with each of them as it was ([`as_found`]).
    put_in: Vec<String>,
}

/// The places of every word of `lyrics`, in order.
fn places(lyrics: &Lyrics) -> Vec<WordAt> {
    lyrics.words().map(|(at, _)| at).collect()
}

/// The text of each line of `lyrics` put in where a recogniser heard it
/// ([`Line::is_put_in`]).
fn put_in(lyrics: &Lyrics) -> Vec<String> {
    (lyrics.lines.iter())
        .filter(|l| l.is_put_in())
        .map(Line::text)
        .collect()
}

/// `lyrics` without the lines put in where a recogniser heard them: the
/// text's own.
fn text_lines(lyrics: &Lyrics) -> Lyrics {
    let mut out = lyrics.clone();
    out.lines.retain(|l| !l.is_put_in());
    out
}

/// The words of `text`, as written, untimed.
fn words_of(text: &str) -> Vec<Word> {
    text.split_whitespace().map(Word::new).collect()
}

impl LyricEditor {
    /// The editor on `lyrics` (the song at `path`'s, as shown), its first
    /// word selected.
    pub fn open(path: PathBuf, lyrics: &Lyrics) -> LyricEditor {
        let first = lyrics.words().next();
        LyricEditor {
            path,
            selected: first.map(|(at, _)| at),
            screen: screen::EditorScreen::at(first.and_then(|(_, w)| w.start)),
            lyrics: lyrics.clone(),
            noted: None,
            put_in: put_in(lyrics),
        }
    }

    /// The word selected.
    pub fn word(&self) -> Option<&Word> {
        self.lyrics.word(self.selected?)
    }

    /// Takes the song as timed again with its words (`timed`): their text
    /// and marks kept as they were ([`same_words`]), the times the aligner
    /// fitted around them in place of those shown, the same word selected.
    /// Not when they are other words (edits made since). The timing of the
    /// text as found may put lines in where a recogniser heard them: they
    /// come with it where the editor has none (it opened before that
    /// timing came), as found from then on ([`as_found`]).
    pub fn timed_again(&mut self, timed: &Lyrics) -> bool {
        let to = if same_words(timed, &self.lyrics) {
            places(timed)
        } else if self.put_in.is_empty()
            && put_in(&self.lyrics).is_empty()
            && same_words(&text_lines(timed), &self.lyrics)
        {
            self.put_in = put_in(timed);
            (timed.words())
                .filter(|(at, _)| !timed.lines[at.line].is_put_in())
                .map(|(at, _)| at)
                .collect()
        } else {
            return false;
        };
        let k = (self.selected).and_then(|s| places(&self.lyrics).iter().position(|w| *w == s));
        self.lyrics = timed.clone();
        self.selected = k.and_then(|k| to.get(k).copied());
        true
    }

    /// Carries out `edit`: the lyrics as they were where it changed them
    /// (a selection does not; a change that cannot be made, or makes them
    /// as they were, leaves them and the selection as they were).
    pub fn apply(&mut self, edit: Edit) -> Option<Lyrics> {
        match edit {
            Edit::Select(selection) => {
                self.select(selection);
                None
            }
            Edit::Change(change) => {
                let before = (self.lyrics.clone(), self.selected);
                if self.change(change) && self.lyrics != before.0 {
                    Some(before.0)
                } else {
                    (self.lyrics, self.selected) = before;
                    None
                }
            }
        }
    }

    /// Selects another word.
    fn select(&mut self, selection: Selection) {
        let all = places(&self.lyrics);
        let k = self.selected.and_then(|s| all.iter().position(|w| *w == s));
        self.selected = match selection {
            Selection::Word(at) => all.contains(&at).then_some(at).or(self.selected),
            Selection::Next => k
                .map_or(all.first(), |k| all.get(k + 1).or(all.get(k)))
                .copied(),
            Selection::Previous => k
                .map_or(all.first(), |k| all.get(k.saturating_sub(1)))
                .copied(),
        };
    }

    /// While a word is dragged: `change` (a nudge or a move of the word
    /// selected) made to `from` (the lyrics as the drag found them) in
    /// place of what is shown, out of the history until the drag ends (one
    /// change from `from`, [`changed`]). Whether it could be made; where it
    /// could not, the lyrics are `from`.
    pub fn drag(&mut self, from: &Lyrics, change: Change) -> bool {
        self.lyrics = from.clone();
        let made = self.change(change);
        if !made {
            self.lyrics = from.clone();
        }
        made
    }

    /// `lyrics` put in place of the editor's (an undo or a redo): the
    /// first word that differs between the two (its text or what is set
    /// on it by hand, not its times, which the aligner moves) selected;
    /// where none does, the word selected kept if it is still there, else
    /// the last.
    fn put(&mut self, lyrics: &Lyrics) {
        let was = std::mem::replace(&mut self.lyrics, lyrics.clone());
        let all = places(&self.lyrics);
        let same = |(a, w): (WordAt, &Word), (b, v): (WordAt, &Word)| {
            a == b && w.text == v.text && w.edit == v.edit
        };
        // Else, one more or fewer at the end: the first past the shorter.
        let n = was.words().count();
        let first = (was.words().zip(self.lyrics.words()))
            .position(|(a, b)| !same(a, b))
            .or((n != all.len()).then_some(n.min(all.len())));
        let kept = self.selected.filter(|s| all.contains(s));
        self.selected = match first {
            Some(k) => all.get(k).or(all.last()).copied(),
            None => kept.or(all.last().copied()),
        };
    }

    /// A change to the lyrics (not a step of the history): whether it could
    /// be made.
    fn change(&mut self, change: Change) -> bool {
        let Some(at) = self.selected else {
            return false;
        };
        match change {
            Change::NudgeStart(by) => {
                self.retime(at, |a, b, lo, _| ((a + by).min(b - SHORTEST).max(lo), b))
            }
            Change::NudgeEnd(by) => {
                self.retime(at, |a, b, _, hi| (a, (b + by).max(a + SHORTEST).min(hi)))
            }
            Change::Move(by) => self.retime(at, |a, b, lo, hi| {
                let by = by.min(hi - b).max(lo - a);
                (a + by, b + by)
            }),
            Change::SetTimes(a, b) => self.retime(at, |_, _, lo, hi| (a.max(lo), b.min(hi))),
            Change::NotSung(on) => {
                self.lyrics[at].edit.not_sung = on;
                true
            }
            Change::Voice(db) => {
                self.lyrics[at].edit.voice_db = db.filter(|d| d.is_finite());
                true
            }
            Change::ReplaceWord(text) => {
                let mut new = words_of(&text);
                if new.is_empty() {
                    return self.change(Change::DeleteWord);
                }
                let line = &mut self.lyrics.lines[at.line];
                line.words[at.word].retext(new.remove(0).text);
                line.words.splice(at.word + 1..at.word + 1, new);
                self.fill_untimed();
                true
            }
            Change::InsertWord { after, text } => {
                let new = words_of(&text);
                if new.is_empty() {
                    return false;
                }
                let word = at.word + usize::from(after);
                self.lyrics.lines[at.line].words.splice(word..word, new);
                self.selected = Some(WordAt { word, ..at });
                self.fill_untimed();
                true
            }
            Change::DeleteWord => {
                let k = places(&self.lyrics).iter().position(|w| *w == at);
                let line = &mut self.lyrics.lines[at.line];
                line.words.remove(at.word);
                if line.words.is_empty() {
                    self.lyrics.lines.remove(at.line);
                }
                let all = places(&self.lyrics);
                self.selected = k.and_then(|k| all.get(k).or(all.last())).copied();
                self.fill_untimed();
                true
            }
            Change::ReplaceLine(text) => {
                let mut new = words_of(&text);
                if new.is_empty() {
                    return self.change(Change::DeleteLine);
                }
                let line = &mut self.lyrics.lines[at.line];
                if new.len() == line.words.len() {
                    for (w, n) in line.words.iter_mut().zip(new) {
                        w.retext(n.text);
                    }
                } else {
                    let start = line.words.iter().find_map(|w| w.start);
                    let end = line.words.iter().rev().find_map(|w| w.end);
                    if let (Some(a), Some(b)) = (start, end) {
                        // By their letters.
                        let weights: Vec<f64> =
                            new.iter().map(|w| w.text.chars().count() as f64).collect();
                        jodel_lyrics::spread::across(&mut new, a, b - a, &weights);
                    }
                    line.words = new;
                }
                line.is_break = false;
                self.selected = Some(WordAt { word: 0, ..at });
                self.fill_untimed();
                true
            }
            Change::InsertLine { after, text } => {
                let words = words_of(&text);
                if words.is_empty() {
                    return false;
                }
                let line = at.line + usize::from(after);
                let new = Line {
                    words,
                    ..Line::default()
                };
                self.lyrics.lines.insert(line, new);
                self.selected = Some(WordAt { line, word: 0 });
                self.fill_untimed();
                true
            }
            Change::DeleteLine => {
                self.lyrics.lines.remove(at.line);
                let all = places(&self.lyrics);
                self.selected = all
                    .iter()
                    .find(|w| w.line >= at.line)
                    .or(all.last())
                    .copied();
                true
            }
        }
    }

    /// Sets the times of the word at `at` (a timed one) to what `to` makes
    /// of its start, its end, and the earliest and latest it may reach (the
    /// end of the word set by hand before it, the start of the one after):
    /// set by hand, its letters stretched with it, the words not set by
    /// hand under it making room. Not when it would be shorter than
    /// [`SHORTEST`].
    fn retime(&mut self, at: WordAt, to: impl FnOnce(f64, f64, f64, f64) -> (f64, f64)) -> bool {
        let all = places(&self.lyrics);
        let k = all.iter().position(|w| *w == at).unwrap_or(0);
        let word = |w: &WordAt| &self.lyrics[*w];
        let Some((a, b)) = word(&at).start.zip(word(&at).end) else {
            return false;
        };
        let lo = all[..k]
            .iter()
            .rev()
            .find_map(|w| word(w).edit.pin.map(|p| p.1))
            .unwrap_or(0.0);
        let hi = all[k + 1..]
            .iter()
            .find_map(|w| word(w).edit.pin.map(|p| p.0))
            .unwrap_or(f64::INFINITY);
        let (a2, b2) = to(a, b, lo, hi);
        let fits = a2 >= lo - 1e-9 && b2 <= hi + 1e-9 && b2 - a2 >= SHORTEST - 1e-9;
        if !(a2.is_finite() && b2.is_finite() && fits) {
            return false;
        }
        let w = &mut self.lyrics[at];
        let stretch = ((b2 - a2) / (b - a).max(1e-9)) as f32;
        for t in &mut w.letters {
            *t *= stretch;
        }
        w.pin_to(a2, b2);
        make_room(&mut self.lyrics, &all, k, (a2, b2));
        true
    }

    /// After a change of the text: each line's backing words marked again,
    /// and the words without times timed between their neighbours.
    fn fill_untimed(&mut self) {
        for line in &mut self.lyrics.lines {
            line.mark_backing();
        }
        jodel_lyrics::spread::interpolate(&mut self.lyrics.lines, 0.0);
    }

    /// The word selected brought into the screen's view where it is not in
    /// it.
    fn reveal(&mut self, ctx: &Ctx) {
        if let Some(times) = self.word().and_then(|w| w.start.zip(w.end)) {
            self.screen.reveal(ctx, times);
        }
    }
}

/// The words not set by hand around word `k` of `all` (the words of
/// `lyrics`, in order), now from `a` to `b` seconds, made to end by `a`
/// (those before it) or start from `b` (those after), as far as they
/// reach into it; their letters kept where they were sung, within them.
fn make_room(lyrics: &mut Lyrics, all: &[WordAt], k: usize, (a, b): (f64, f64)) {
    for at in all[..k].iter().rev() {
        let w = &mut lyrics[*at];
        let Some(end) = w.end.filter(|_| w.edit.pin.is_none()) else {
            continue;
        };
        if end <= a {
            break;
        }
        let start = w.start.map(|s| s.min(a));
        (w.start, w.end) = (start, Some(a));
        w.clip_letters();
    }
    for at in &all[k + 1..] {
        let w = &mut lyrics[*at];
        let Some(start) = w.start.filter(|_| w.edit.pin.is_none()) else {
            continue;
        };
        if start >= b {
            break;
        }
        // Its letters as far after its new start as they were after b.
        let later = (b - start) as f32;
        for t in &mut w.letters {
            *t = (*t - later).max(0.0);
        }
        let end = w.end.map(|e| e.max(b));
        (w.start, w.end) = (Some(b), end);
        w.clip_letters();
    }
}

/// What the app does with the editor open ([`open`]).
#[derive(Clone, Debug, PartialEq)]
pub enum LyricsEdit {
    /// Closes it, back to the main screen.
    Close,
    /// An action of the editor's.
    Edit(Edit),
    /// Asks whether every edit is to be forgotten (`true`), or calls the
    /// question off.
    AskRevert(bool),
    /// Forgets every edit of the song: its text as found, timed again
    /// (the editor closes).
    Revert,
    /// A press on `word`'s `part`, `time` seconds into the song under the
    /// pointer: it is selected and held; the pointer may go `slop` seconds
    /// from there and change nothing.
    Hold {
        /// The word.
        word: WordAt,
        /// What of it.
        part: Part,
        /// Under the pointer.
        time: f64,
        /// How far it may tremble.
        slop: f64,
    },
    /// The pointer holding a word is `time` seconds into the song.
    Drag(f64),
    /// It let go of it.
    Drop,
    /// A press on the waveform off the words: the playhead goes to `time`
    /// seconds (the song playing, or paused).
    Seek(f64),
    /// Write the word selected's text, or its whole `line`'s.
    Write {
        /// Its line's.
        line: bool,
    },
    /// The text as written now.
    Draft(String),
    /// What was written kept.
    Keep,
    /// What was written left, the text as it was.
    Discard,
    /// The wheel `steps` up (in) or down (out) over the lane, the time `at`
    /// (seconds) under the pointer staying where it is.
    Zoom {
        /// Steps, in while positive.
        steps: i32,
        /// Under the pointer.
        at: f64,
    },
}

/// A change, as the app's action.
impl From<Change> for LyricsEdit {
    fn from(change: Change) -> LyricsEdit {
        LyricsEdit::Edit(Edit::Change(change))
    }
}

/// The lyrics editor, while it is open (its screen shows).
pub fn editor(state: &State) -> Option<&LyricEditor> {
    match &state.screen {
        Screen::Lyrics(editor) => Some(editor),
        _ => None,
    }
}

/// The lyrics editor, to change, while it is open.
fn editor_mut(state: &mut State) -> Option<&mut LyricEditor> {
    match &mut state.screen {
        Screen::Lyrics(editor) => Some(editor),
        _ => None,
    }
}

/// Carries out `what` for the app: a change shown at once on the song's
/// lyrics and kept ([`Effect::SaveLyricEdits`]).
pub(crate) fn act(state: &mut State, what: LyricsEdit, fx: &mut Vec<Effect>) {
    let Some(ctx) = Ctx::of(state) else {
        return;
    };
    // A press anywhere on the lane while a text is written keeps it.
    let writing = editor(state).is_some_and(|e| e.screen.writing());
    if writing && matches!(what, LyricsEdit::Hold { .. } | LyricsEdit::Seek(_)) {
        return act(state, LyricsEdit::Keep, fx);
    }
    let Some(editor) = editor_mut(state) else {
        return;
    };
    // Anything else calls the question of forgetting every edit off.
    if !matches!(what, LyricsEdit::AskRevert(_) | LyricsEdit::Revert) {
        editor.screen.asking = false;
    }
    match what {
        LyricsEdit::Close => state.screen = Screen::Main,
        LyricsEdit::AskRevert(on) => editor.screen.asking = on,
        LyricsEdit::Revert => revert(state, fx),
        LyricsEdit::Edit(edit) => {
            let before = editor.apply(edit);
            editor.reveal(&ctx);
            if let Some(before) = before {
                changed(state, before, fx);
            }
        }
        LyricsEdit::Hold {
            word,
            part,
            time,
            slop,
        } => {
            editor.screen.hold_view(&ctx);
            editor.apply(Edit::Select(Selection::Word(word)));
            if editor.selected == Some(word) {
                editor.screen.held = Some(Held {
                    part,
                    from: editor.lyrics.clone(),
                    time,
                    slop,
                    moved: false,
                });
            }
        }
        LyricsEdit::Drag(time) => {
            let Some(held) = &mut editor.screen.held else {
                return;
            };
            let by = time - held.time;
            if !held.moved && by.abs() < held.slop {
                return;
            }
            held.moved = true;
            let (change, from) = (Change::nudge(held.part, by), held.from.clone());
            // Where the pointer leads nowhere it may go (it is not timed),
            // the drag changes nothing.
            editor.drag(&from, change);
        }
        LyricsEdit::Drop => {
            let Some(held) = editor.screen.held.take() else {
                return;
            };
            if held.moved {
                if editor.lyrics != held.from {
                    changed(state, held.from, fx);
                }
                return;
            }
            // A click: a second one on the word soon after writes it.
            let clicked = editor
                .selected
                .is_some_and(|w| editor.screen.clicked.press(w, ctx.now));
            if clicked {
                act(state, LyricsEdit::Write { line: false }, fx);
            }
        }
        LyricsEdit::Seek(time) => {
            if ctx.playhead.is_some() {
                let t = time.max(0.0);
                state.playing.position = t;
                fx.push(Effect::Engine(jodel_playback::Command::Seek(t)));
            }
        }
        LyricsEdit::Write { line } => {
            let Some(at) = editor.selected else {
                return;
            };
            let text = if line {
                editor.lyrics.lines[at.line].text()
            } else {
                editor.lyrics[at].text.clone()
            };
            editor.screen.draft = Some(Draft { line, text });
        }
        LyricsEdit::Draft(text) => {
            if let Some(draft) = &mut editor.screen.draft {
                draft.text = text;
            }
        }
        LyricsEdit::Keep => {
            let Some(draft) = editor.screen.draft.take() else {
                return;
            };
            let change = if draft.line {
                Change::ReplaceLine(draft.text)
            } else {
                Change::ReplaceWord(draft.text)
            };
            act(state, change.into(), fx);
        }
        LyricsEdit::Discard => editor.screen.draft = None,
        LyricsEdit::Zoom { steps, at } => editor.screen.zoom(&ctx, steps, at),
    }
}

/// What the secondary button does to the editor's view (open); as any
/// action there, it calls the question of forgetting every edit off.
pub(crate) fn pan(state: &mut State, input: PanInput) {
    let Some(ctx) = Ctx::of(state) else {
        return;
    };
    if let Some(editor) = editor_mut(state) {
        editor.screen.asking = false;
        editor.screen.pan(&ctx, input);
    }
}

/// Opens the editor on the song karaoke is about, as the screen, where its
/// lyrics are found.
pub(crate) fn open(state: &mut State) {
    let Some(path) = karaoke::song_index(state).and_then(|i| state.queue.paths.get(i)) else {
        return state.info("No song to edit the lyrics of");
    };
    match state.karaoke.lyrics.get(path) {
        Some(SongLyrics::Found { shown, .. }) => {
            let editor = LyricEditor::open(path.clone(), shown);
            state.screen = Screen::Lyrics(Box::new(editor));
        }
        _ => {
            let title = super::shown_title(state, path);
            state.info(format!("No lyrics of {title} to edit yet"));
        }
    }
}

/// Whether `a` and `b` have the same words, in order: their text and what
/// is set on each by hand, not their times (which the aligner moves) nor
/// their lines. Times set by hand within [`jodel_lyrics::PIN_STEP`] are
/// the same (as kept in a file; `Word::pin_to` keeps them to that step).
pub(crate) fn same_words(a: &Lyrics, b: &Lyrics) -> bool {
    let near = |p: f64, q: f64| (p - q).abs() <= jodel_lyrics::PIN_STEP;
    let pins = |p: Option<(f64, f64)>, q: Option<(f64, f64)>| match (p, q) {
        (Some(p), Some(q)) => near(p.0, q.0) && near(p.1, q.1),
        (p, q) => p.is_none() && q.is_none(),
    };
    let same = |(_, v): (WordAt, &Word), (_, w): (WordAt, &Word)| {
        let (e, f) = (v.edit, w.edit);
        v.text == w.text
            && pins(e.pin, f.pin)
            && e.not_sung == f.not_sung
            && e.voice_db == f.voice_db
    };
    a.words().count() == b.words().count() && a.words().zip(b.words()).all(|(v, w)| same(v, w))
}

/// The text as found of the song at `path`, where it is at hand.
fn found_text<'a>(state: &'a State, path: &Path) -> Option<&'a Arc<Lyrics>> {
    match state.karaoke.lyrics.get(path) {
        Some(SongLyrics::Found { found, .. }) => found.as_ref(),
        _ => None,
    }
}

/// Whether `editor`'s lyrics are known to be as found: the song's text as
/// found is at hand, theirs is the same, and no word is set by hand or
/// marked. Only then are no edits written: what is not known is edited.
/// The lines put in where a recogniser heard them are the timing's of the
/// text as found, not the text's: as found, each is there as the lyrics
/// it opened on had it (one taken out or written otherwise is an edit, or
/// the timing would put it back in).
fn as_found(state: &State, editor: &LyricEditor) -> bool {
    let texts = |l: &Lyrics| -> Vec<String> {
        (l.lines.iter())
            .filter(|l| !l.words.is_empty() && !l.is_put_in())
            .map(Line::text)
            .collect()
    };
    let marked = editor.lyrics.words().any(|(_, w)| w.edit.is_set());
    let found = found_text(state, &editor.path);
    !marked
        && found.is_some_and(|f| texts(f) == texts(&editor.lyrics))
        && put_in(&editor.lyrics) == editor.put_in
}

/// Whether `editor`'s lyrics are edited by hand, as its header says: not
/// known to be as found ([`as_found`]: a word set by hand or marked, a text
/// other than the one found, or the text found not at hand).
pub fn edited(state: &State, editor: &LyricEditor) -> bool {
    !as_found(state, editor)
}
/// The editor's lyrics changed from `before` (an edit, a drag let go of,
/// Revert): the one place every change of them passes through. Noted in
/// the history (the action's step, [`crate::core::history::History::note`];
/// its start shares the last step's end where they are the same), shown at
/// once as the song's, and kept.
fn changed(state: &mut State, before: Lyrics, fx: &mut Vec<Effect>) {
    let Some(editor) = editor_mut(state) else {
        return;
    };
    let before = match editor.noted.take() {
        Some(noted) if *noted == before => noted,
        _ => Arc::new(before),
    };
    let after = Arc::new(editor.lyrics.clone());
    editor.noted = Some(Arc::clone(&after));
    let path = editor.path.clone();
    let snapshot = |lyrics| Snapshot::Lyrics {
        path: path.clone(),
        lyrics,
    };
    state
        .history
        .note(snapshot(before), snapshot(Arc::clone(&after)));
    kept(state, after, fx);
}

/// Revert: every edit of the song forgotten and the editor closed. Where
/// the text as found is at hand, it takes the place of the editor's lyrics,
/// a change as any other (undone, the edits come back), written as no
/// edits; else no edits are written, nothing is noted and the song's steps
/// are forgotten (there is nothing to put in their place, nor to undo to).
fn revert(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(editor) = editor(state) else {
        return;
    };
    let path = editor.path.clone();
    let found = found_text(state, &path).map(|f| Lyrics::clone(f));
    let Some(editor) = editor_mut(state) else {
        return;
    };
    editor.screen.asking = false;
    let said = match found {
        Some(found) => {
            // As found: timed again, its lines put in are the timing's.
            editor.put_in.clear();
            let before = std::mem::replace(&mut editor.lyrics, found);
            changed(state, before, fx);
            "Every edit forgotten: the lyrics as found, timed again (undo in the editor brings them back)"
        }
        None => {
            // Nothing to undo to: the song's steps would put the edits
            // forgotten back over the lyrics found again.
            state.history.forgot(&Item::Lyrics(path.clone()));
            state.karaoke.written.insert(path.clone(), Written::AsFound);
            fx.push(Effect::SaveLyricEdits(path, None));
            "Every edit forgotten: the lyrics as found, timed again"
        }
    };
    state.screen = Screen::Main;
    state.info(said);
}
/// An undo or a redo ([`crate::core::history::restore`]): `lyrics` put back
/// as the song at `path`'s, in place of `from` (the step's other end), not
/// a step of their own. The editor on that song (opened on `from` where it
/// shows another), the first word they changed selected and brought into
/// view; then shown and kept as any change. Not for a song whose lyrics
/// are not at hand (karaoke no longer about it: its answers would be
/// dropped), passed over: whether it was put back.
pub(crate) fn put_back(
    state: &mut State,
    path: &Path,
    (lyrics, from): (&Arc<Lyrics>, &Arc<Lyrics>),
    fx: &mut Vec<Effect>,
) -> bool {
    if editor(state).is_none_or(|e| e.path != path) {
        if !matches!(
            state.karaoke.lyrics.get(path),
            Some(SongLyrics::Found { .. })
        ) {
            return false;
        }
        let editor = LyricEditor::open(path.to_owned(), from);
        state.screen = Screen::Lyrics(Box::new(editor));
    }
    let ctx = Ctx::of(state);
    let Some(editor) = editor_mut(state) else {
        return false;
    };
    // Undo and redo never come while a text is written: the field has the
    // keys and the header's buttons are not lit.
    debug_assert!(editor.screen.draft.is_none(), "a text being written");
    editor.put(lyrics);
    editor.noted = Some(Arc::clone(lyrics));
    editor.screen.asking = false;
    if let Some(ctx) = ctx {
        editor.reveal(&ctx);
    }
    kept(state, Arc::clone(lyrics), fx);
    true
}

/// Whether there is a change to undo, and one undone to redo, in the
/// editor (of any song: the editor's history is one).
pub fn can_step(state: &State) -> (bool, bool) {
    let (back, on) = state.history.depth(Scope::Lyrics);
    (back > 0, on > 0)
}

/// The editor's lyrics changed, now `lyrics`: shown at once as the song's,
/// and kept: no edits only where they are known to be as found
/// ([`as_found`]), else their edits. What is written is noted
/// (`KaraokeState::written`), so an answer for other edits is not shown.
fn kept(state: &mut State, lyrics: Arc<Lyrics>, fx: &mut Vec<Effect>) {
    let Some(editor) = editor(state) else {
        return;
    };
    let path = editor.path.clone();
    let edits = (!as_found(state, editor)).then(|| lyrics.edits());
    let k = &mut state.karaoke;
    let written = edits.clone().map_or(Written::AsFound, Written::Edits);
    k.written.insert(path.clone(), written);
    if let Some(SongLyrics::Found { shown, .. }) = k.lyrics.get_mut(&path) {
        *shown = lyrics;
    }
    fx.push(Effect::SaveLyricEdits(path, edits));
}

/// A song's lyrics arrived: the editor on it takes them when they are its
/// lyrics timed again ([`LyricEditor::timed_again`]).
pub(crate) fn arrived(state: &mut State, path: &std::path::Path) {
    let Some(SongLyrics::Found { shown, .. }) = state.karaoke.lyrics.get(path) else {
        return;
    };
    let shown = Arc::clone(shown);
    if let Some(editor) = editor_mut(state).filter(|e| e.path == path) {
        editor.timed_again(&shown);
    }
}
#[cfg(test)]
mod tests;
