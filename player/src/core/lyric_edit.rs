//! A song's lyrics as Karaoke mode's Edit Mode edits them
//! ([`crate::core::karaoke::edit`]): the edits ([`LyricEditor`]: the lyrics
//! as edited, a draft until saved, and as last saved), a word selected,
//! moved, made longer or shorter, its pitch set, its text or its line's
//! written, taken out. It is pure: what the app does with it (the history,
//! the song's lyrics as shown, saving) is the mode's.
//!
//! - **Times:** a word moved or made longer or shorter is set by hand
//!   ([`jodel_lyrics::WordEdit::pin`]): never across a word set by hand
//!   before it or after it, never shorter than [`SHORTEST`]; the words
//!   not set by hand that it now covers make room at once (the aligner fits
//!   them around it when it times the song again). Its letters keep their
//!   places in it, stretched with it.
//! - **Pitch:** a word's pitch at its start and its end set by hand
//!   ([`jodel_lyrics::WordEdit::pitch`]): one note, or a slide.
//! - **Text:** a word or a line replaced (several words where the text has
//!   several, none taking it out), or a word taken out. A word replaced
//!   keeps its times and what is set on it; words put in are timed between
//!   their neighbours until the song is timed again; a line replaced by as
//!   many words keeps their times, else its new words are spread over its
//!   time.
//! - **Lines put in:** the timing of the text as found may put lines in
//!   where a recogniser heard them sung ([`Line::is_put_in`]). They are the
//!   lyrics as found, no edit, and come into edits begun before that timing
//!   ([`LyricEditor::timed_again`]); one taken out or written otherwise is an
//!   edit, even where what is left is the text as found
//!   ([`LyricEditor::as_found`]), and the edits keep the others as lines of
//!   the text.

use std::path::PathBuf;
use std::sync::Arc;

use jodel_lyrics::{Line, Lyrics, Word, WordAt};

/// The shortest a word can be made by hand, in seconds.
pub const SHORTEST: f64 = 0.05;

/// What a press on a word holds: its start, its middle (all of it) or its
/// end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// Its start: dragged across, its start moves; up or down, its pitch
    /// there.
    Start,
    /// All of it: dragged across, it moves; up or down, all its pitch.
    Middle,
    /// Its end: dragged across, its end moves; up or down, its pitch there.
    End,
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
    /// Sets its pitch at its start and its end, hundredths of a MIDI note
    /// in the song's own key (none: the melody's again).
    Pitch(Option<(f64, f64)>),
    /// Replaces its text (several words where there are several; none takes
    /// it out).
    ReplaceWord(String),
    /// Takes it out (its line too, when it was the last word).
    DeleteWord,
    /// Replaces its line's words with those of a text (none takes the line
    /// out).
    ReplaceLine(String),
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

/// One song's lyrics being edited: as edited (the draft the song shows and
/// is sung by) and as saved.
#[derive(Clone, Debug, PartialEq)]
pub struct LyricEditor {
    /// The song.
    pub path: PathBuf,
    /// Its lyrics as edited, timed as shown.
    pub lyrics: Lyrics,
    /// Its lyrics as last saved (or as the edits began): what the draft is
    /// told unsaved against ([`LyricEditor::unsaved`]) and Discard puts
    /// back.
    pub saved: Lyrics,
    /// The word selected.
    pub selected: Option<WordAt>,
    /// Its lyrics as the history's last step left them: the next step's
    /// start shares them while they are the same.
    pub(crate) noted: Option<Arc<Lyrics>>,
    /// The text of the lines the timing of the text as found put in where a
    /// recogniser heard them ([`put_in`]), as the edits had that timing
    /// (begun on it, or taken since: [`LyricEditor::timed_again`]): its
    /// lyrics are as found only with each of them as it was
    /// ([`LyricEditor::as_found`]).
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

/// The line of `lyrics` that is its `sung`th with words (as the game and
/// the stage count them: the sung lines), if there is one.
pub fn sung_line(lyrics: &Lyrics, sung: usize) -> Option<usize> {
    (lyrics.lines.iter().enumerate())
        .filter(|(_, l)| !l.words.is_empty())
        .nth(sung)
        .map(|(k, _)| k)
}

impl LyricEditor {
    /// The edits of the song at `path` begun on `lyrics` (as it shows
    /// them), nothing selected, nothing unsaved.
    pub fn open(path: PathBuf, lyrics: &Lyrics) -> LyricEditor {
        LyricEditor {
            path,
            selected: None,
            lyrics: lyrics.clone(),
            saved: lyrics.clone(),
            noted: None,
            put_in: put_in(lyrics),
        }
    }

    /// Whether the lyrics as edited differ from those last saved: their
    /// words, or what is set on them by hand ([`same_words`]).
    pub fn unsaved(&self) -> bool {
        !same_words(&self.lyrics, &self.saved)
    }

    /// The lyrics as edited are saved now.
    pub fn saved_now(&mut self) {
        self.saved = self.lyrics.clone();
    }

    /// Word `word` of the `sung`th line with words, where it is.
    pub fn sung_word(&self, sung: usize, word: usize) -> Option<WordAt> {
        let line = sung_line(&self.lyrics, sung)?;
        let at = WordAt { line, word };
        self.lyrics.word(at).is_some().then_some(at)
    }

    /// Takes the song as timed again with its words (`timed`): their text
    /// and marks kept as they were ([`same_words`]), the times the aligner
    /// fitted around them in place of those shown, the same word selected;
    /// as saved too where nothing was unsaved. Not when they are other
    /// words (edits made since). The timing of the text as found may put
    /// lines in where a recogniser heard them: they come with it where the
    /// edits have none (begun before that timing came), as found from then
    /// on ([`LyricEditor::as_found`]).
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
        let unsaved = self.unsaved();
        let k = (self.selected).and_then(|s| places(&self.lyrics).iter().position(|w| *w == s));
        self.lyrics = timed.clone();
        if !unsaved {
            self.saved_now();
        }
        self.selected = k.and_then(|k| to.get(k).copied());
        true
    }

    /// Carries out `change`: the lyrics as they were where it changed them
    /// (one that cannot be made, or makes them as they were, leaves them and
    /// the selection as they were).
    pub fn apply(&mut self, change: Change) -> Option<Lyrics> {
        let before = (self.lyrics.clone(), self.selected);
        if self.change(change) && self.lyrics != before.0 {
            Some(before.0)
        } else {
            (self.lyrics, self.selected) = before;
            None
        }
    }

    /// Selects the word at `at`, where there is one.
    pub fn select(&mut self, at: WordAt) {
        if self.lyrics.word(at).is_some() {
            self.selected = Some(at);
        }
    }

    /// While a word is dragged: `change` (a nudge, a move or a pitch of the
    /// word selected) made to `from` (the lyrics as the drag found them) in
    /// place of what is shown, out of the history until the drag ends (one
    /// change from `from`). Whether it could be made; where it could not,
    /// the lyrics are `from`.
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
    pub fn put(&mut self, lyrics: &Lyrics) {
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

    /// Whether its lyrics are known to be as found (`found`: the song's
    /// text as found, where at hand): theirs is the same and no word is set
    /// by hand or marked. Only then are no edits written: what is not known
    /// is edited. The lines put in where a recogniser heard them are the
    /// timing's of the text as found, not the text's: as found, each is
    /// there as the edits began on it (one taken out or written otherwise
    /// is an edit, or the timing would put it back in).
    pub fn as_found(&self, found: Option<&Lyrics>) -> bool {
        let texts = |l: &Lyrics| -> Vec<String> {
            (l.lines.iter())
                .filter(|l| !l.words.is_empty() && !l.is_put_in())
                .map(Line::text)
                .collect()
        };
        let marked = self.lyrics.words().any(|(_, w)| w.edit.is_set());
        !marked
            && found.is_some_and(|f| texts(f) == texts(&self.lyrics))
            && put_in(&self.lyrics) == self.put_in
    }

    /// Every edit forgotten: `found` (the song's text as found) in place of
    /// the lyrics, saved, its lines put in the timing's from now on (it is
    /// timed again). What the lyrics were.
    pub fn revert(&mut self, found: Lyrics) -> Lyrics {
        self.put_in.clear();
        self.selected = None;
        self.saved = found.clone();
        std::mem::replace(&mut self.lyrics, found)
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
            Change::Pitch(pitch) => {
                let finite = pitch.is_none_or(|(a, b)| a.is_finite() && b.is_finite());
                if finite {
                    self.lyrics[at].edit.pitch = pitch;
                }
                finite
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
                    self.lyrics.lines.remove(at.line);
                    let all = places(&self.lyrics);
                    self.selected = (all.iter().find(|w| w.line >= at.line))
                        .or(all.last())
                        .copied();
                    return true;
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
            && e.pitch == f.pitch
            && e.not_sung == f.not_sung
            && e.voice_db == f.voice_db
    };
    a.words().count() == b.words().count() && a.words().zip(b.words()).all(|(v, w)| same(v, w))
}

#[cfg(test)]
mod tests;
