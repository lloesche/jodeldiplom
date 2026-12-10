//! The lyrics editor as the window shows it ([`crate::gui`]'s lyrics
//! screen): its header (the song, whether its lyrics are edited by hand,
//! undo and redo, Revert and Done), the time across the view, the words in
//! view over the voice's waveform as boxes ([`WordBox`]: a line put in
//! where a recogniser heard it sung with a sign of it), the stretches where
//! words were heard that no line has ([`Missing`], what was heard a hint),
//! the word selected ([`Selected`]) and its line ([`LineWord`]), the text
//! being written, and the keys. Its outline ([`Editor`]'s `Display`) is
//! what the shots write beside the picture.

use std::fmt;
use std::sync::Arc;

use jodel_lyrics::WordAt;
use jodel_playback::Stem;
use jodel_rhythm::waveform::Waveform;

use super::karaoke::Hint;
use crate::core::desk::taper;
use crate::core::keymap::{self, Context, Op};
use crate::core::lanes::Lane;
use crate::core::lyric_edit::screen::{self, Draft};
use crate::core::lyric_edit::{can_step, edited, editor, Part};
use crate::core::text::{clock_exact, clock_mark};
use crate::core::timeview::FIT_LYRICS;
use crate::core::voice_curve::{self, VoiceLevel};
use crate::core::{sliders, Rhythm, State};

/// The button that closes the editor.
pub const DONE: &str = "Done";
/// The button that forgets every edit.
pub const REVERT: &str = "Revert";
/// What the editor asks before it forgets every edit.
pub const ASK: &str = "Forget every edit of this song: its text as found, timed again?";
/// What a line put in where it was heard says it is.
pub const PUT_IN: &str = "put in: heard sung here";
/// What a stretch of words missing says it is.
pub const MISSING: &str = "words missing";

/// What was heard over a stretch of words missing, as the editor shows it:
/// a hint in quotes, never lyrics.
pub fn heard_hint(heard: &str) -> String {
    format!("heard: “{heard}”")
}

/// A word in view, as a box over the waveform.
#[derive(Clone, Debug, PartialEq)]
pub struct WordBox {
    /// The word.
    pub at: WordAt,
    /// Its text.
    pub text: String,
    /// When it starts and ends, in seconds into the song.
    pub start: f64,
    /// Ends.
    pub end: f64,
    /// It is selected.
    pub selected: bool,
    /// The pointer holds it, by this part.
    pub held: Option<Part>,
    /// Its times were set by hand.
    pub pinned: bool,
    /// It is not to be sung.
    pub not_sung: bool,
    /// It is heard now (the playhead in it).
    pub heard: bool,
    /// The voice's level over it in Karaoke mode, in dB against the voice
    /// as recorded.
    pub level: f64,
    /// That level is its own (set over it, or raised as it is not sung),
    /// not the slider's.
    pub own: bool,
    /// Its line was put in where a recogniser heard it sung, its text
    /// having it once less ([`jodel_lyrics::Line::is_put_in`]).
    pub put_in: bool,
}

/// A stretch in view where a recogniser heard words sung that no line has
/// ([`jodel_lyrics::Line::missing`]), as the editor marks it over the lane.
#[derive(Clone, Debug, PartialEq)]
pub struct Missing {
    /// From, in seconds into the song.
    pub start: f64,
    /// To.
    pub end: f64,
    /// What was heard there: a hint, never lyrics.
    pub heard: String,
}

/// The word selected, as the panel under the waveform says it.
#[derive(Clone, Debug, PartialEq)]
pub struct Selected {
    /// Its text.
    pub text: String,
    /// Its times, as `1:23.45`, and its length (`0.62 s`).
    pub times: String,
    /// Its times were set by hand.
    pub pinned: bool,
    /// It is not to be sung.
    pub not_sung: bool,
    /// The voice over it in Karaoke mode: `−6 dB, set here`.
    pub level: String,
    /// A level is set over it.
    pub own_level: bool,
    /// Its line was put in where it was heard ([`WordBox::put_in`]).
    pub put_in: bool,
}

/// A word of the selected word's line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineWord {
    /// The word.
    pub at: WordAt,
    /// Its text.
    pub text: String,
    /// It is the one selected.
    pub selected: bool,
    /// It is not to be sung.
    pub not_sung: bool,
}

/// The voice's waveform under the words: the track's waveform and which
/// lane of it (the whole song where it has no stems).
#[derive(Clone, Debug)]
pub struct Wave {
    /// The waveform.
    pub waveform: Arc<Waveform>,
    /// Its lane.
    pub lane: Lane,
    /// The bars' first beats, in seconds.
    pub downbeats: Vec<f64>,
}

/// The editor's screen as it is now.
#[derive(Clone, Debug, PartialEq)]
pub struct Editor {
    /// The song's title.
    pub title: String,
    /// Its artist.
    pub artist: String,
    /// Its lyrics are edited by hand.
    pub edited: bool,
    /// There is a change to undo, one undone to redo (in the editor's
    /// history, of any song), and no text is being written.
    pub undo: bool,
    /// Redo.
    pub redo: bool,
    /// Whether every edit is to be forgotten is asked.
    pub asking: bool,
    /// The seconds in view.
    pub window: (f64, f64),
    /// The playhead, while the song is played.
    pub playhead: Option<f64>,
    /// The time across the view: where, and what.
    pub ticks: Vec<(f64, String)>,
    /// The words in view.
    pub words: Vec<WordBox>,
    /// The stretches in view where words were heard that no line has.
    pub missing: Vec<Missing>,
    /// The word selected.
    pub selected: Option<Selected>,
    /// Its line's words.
    pub line: Vec<LineWord>,
    /// The text being written.
    pub draft: Option<Draft>,
    /// What stands in for the voice's waveform while there is none, or says
    /// it is the whole song's.
    pub note: Option<&'static str>,
    /// The keys, for the foot.
    pub keys: Vec<Hint>,
}

/// The keys of `ops` in the editor, doing `what`.
fn hint(ops: &[Op], what: &'static str) -> Hint {
    Hint::new(keymap::keys(Context::LyricsEditor, ops), what)
}

/// The editor's keys, for its foot (the text field's while writing).
fn keys(writing: bool) -> Vec<Hint> {
    if writing {
        let key = |op, what| Hint::new(keymap::hint(Context::LyricsText, op), what);
        return vec![key(Op::Accept, "keep"), key(Op::Back, "leave as it was")];
    }
    vec![
        hint(&[Op::LyricsPrevious, Op::LyricsNext], "word"),
        hint(
            &[
                Op::LyricsNudge(Part::Start, -1),
                Op::LyricsNudge(Part::Start, 1),
            ],
            "start",
        ),
        hint(
            &[
                Op::LyricsNudge(Part::End, -1),
                Op::LyricsNudge(Part::End, 1),
            ],
            "end",
        ),
        hint(&[Op::LyricsPlay], "play"),
        hint(&[Op::FitLyrics], FIT_LYRICS),
        hint(&[Op::Follow], "follow"),
        hint(&[Op::LyricsNotSung], "not sung"),
        hint(&[Op::LyricsLevel(1), Op::LyricsLevel(-1)], "voice"),
        hint(&[Op::LyricsWrite], "text"),
        hint(&[Op::Undo], "undo"),
        hint(&[Op::Back], "done"),
    ]
}

/// The step between the time's marks for a view `span` seconds across:
/// eight or more marks.
fn tick_step(span: f64) -> f64 {
    const STEPS: [f64; 10] = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0];
    STEPS
        .iter()
        .copied()
        .rev()
        .find(|&s| span / s >= 8.0)
        .unwrap_or(STEPS[0])
}

/// `db` as the editor writes a level: `−6 dB`, `+3 dB`, `off`.
pub fn db_text(db: f64) -> String {
    if !db.is_finite() || db <= f64::from(screen::LEVEL_LEAST) {
        return "off".to_owned();
    }
    format!("{} dB", taper::number(db, 0, true))
}

/// What the panel says of the voice's level over a word: `−6 dB, set here`.
fn level_text(level: VoiceLevel) -> String {
    let db = db_text(level.db());
    match level {
        VoiceLevel::Set(_) => format!("{db}, set here"),
        VoiceLevel::Raised(_) => format!("{db}, raised: not sung"),
        VoiceLevel::Slider(_) => format!("{db}, as the Voice slider"),
    }
}

/// The voice's waveform for the editor's song, where its analysis is in:
/// its vocals' lane, else (no stems) the whole song's.
pub fn wave(state: &State) -> Option<Wave> {
    let editor = editor(state)?;
    let Some(Rhythm::Ready(r)) = state.rhythm.get(&editor.path) else {
        return None;
    };
    let waveform = r.waveform.clone()?;
    let lane = if waveform.stems.is_some() {
        Lane::Stem(Stem::Vocals)
    } else {
        Lane::Song
    };
    let a = &r.analysis;
    let downbeats = a
        .downbeats
        .iter()
        .filter_map(|&d| a.beats.get(d).copied())
        .collect();
    Some(Wave {
        waveform,
        lane,
        downbeats,
    })
}

/// Whether the word `at` of `editor`'s lyrics is of a line put in where it
/// was heard.
fn put_in(editor: &crate::core::lyric_edit::LyricEditor, at: WordAt) -> bool {
    editor
        .lyrics
        .lines
        .get(at.line)
        .is_some_and(jodel_lyrics::Line::is_put_in)
}

impl Editor {
    /// The screen for `state`, while the editor is open.
    pub fn of(state: &State) -> Option<Editor> {
        let editor = editor(state)?;
        let window = screen::window(state)?;
        let playhead = screen::playhead(state);
        let slider = sliders::voice_db(state.config.karaoke_voice);
        let s = &editor.screen;
        let held = s.held.as_ref().map(|h| h.part);
        // Not while a text is written: undo and redo are the field's then.
        let (undo, redo) = can_step(state);
        let (undo, redo) = (undo && !s.writing(), redo && !s.writing());
        let mut words = Vec::new();
        for (at, w) in editor.lyrics.words() {
            let (Some(start), Some(end)) = (w.start, w.end) else {
                continue;
            };
            if end < window.0 || start > window.1 {
                continue;
            }
            let selected = editor.selected == Some(at);
            let level = voice_curve::voice_level(w, slider);
            words.push(WordBox {
                at,
                text: w.text.clone(),
                start,
                end,
                selected,
                held: held.filter(|_| selected),
                pinned: w.edit.pin.is_some(),
                not_sung: w.edit.not_sung,
                heard: playhead.is_some_and(|p| p >= start && p < end),
                level: level.db(),
                own: level.is_own(),
                put_in: put_in(editor, at),
            });
        }
        let missing = (editor.lyrics.lines.iter())
            .filter_map(jodel_lyrics::Line::missing)
            .filter(|m| m.end >= window.0 && m.start <= window.1)
            .map(|m| Missing {
                start: m.start,
                end: m.end,
                heard: m.text.clone(),
            })
            .collect();
        let selected = editor.word().map(|w| {
            let times = match (w.start, w.end) {
                (Some(a), Some(b)) => {
                    format!("{} – {}  ·  {:.2} s", clock_exact(a), clock_exact(b), b - a)
                }
                _ => "not timed".to_owned(),
            };
            let level = voice_curve::voice_level(w, slider);
            Selected {
                text: w.text.clone(),
                times,
                pinned: w.edit.pin.is_some(),
                not_sung: w.edit.not_sung,
                level: level_text(level),
                own_level: matches!(level, VoiceLevel::Set(_)),
                put_in: editor.selected.is_some_and(|at| put_in(editor, at)),
            }
        });
        let line = editor
            .selected
            .and_then(|at| editor.lyrics.lines.get(at.line).map(|l| (at, l)))
            .map(|(at, l)| {
                l.words
                    .iter()
                    .enumerate()
                    .map(|(word, w)| LineWord {
                        at: WordAt {
                            line: at.line,
                            word,
                        },
                        text: w.text.clone(),
                        selected: word == at.word,
                        not_sung: w.edit.not_sung,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let step = tick_step(window.1 - window.0);
        let first = (window.0 / step).ceil() as i64;
        let ticks = (first..)
            .map(|k| k as f64 * step)
            .take_while(|&t| t <= window.1)
            .map(|t| (t, clock_mark(t, step)))
            .collect();
        let note = match wave(state) {
            None => Some("the voice's waveform comes once the song is analysed"),
            Some(w) if w.lane == Lane::Song => {
                Some("no stems for this song: the whole song's waveform")
            }
            Some(_) => None,
        };
        Some(Editor {
            title: crate::core::shown_title(state, &editor.path),
            artist: state
                .details
                .get(&editor.path)
                .and_then(|d| d.artist.clone())
                .unwrap_or_default(),
            edited: edited(state, editor),
            undo,
            redo,
            asking: s.asking,
            window,
            playhead,
            ticks,
            words,
            missing,
            selected,
            line,
            draft: s.draft.clone(),
            note,
            keys: keys(s.draft.is_some()),
        })
    }
}

/// An outline of the screen, a line a piece: for the shots.
impl fmt::Display for Editor {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let was = if self.edited {
            "edited by hand"
        } else {
            "as found"
        };
        writeln!(f, "[title] Lyrics · {}  [chip] {was}", self.title)?;
        if !self.artist.is_empty() {
            writeln!(f, "[dim] {}", self.artist)?;
        }
        let on = |b: bool| if b { "" } else { " (greyed)" };
        writeln!(
            f,
            "[buttons] undo{} · redo{} · {REVERT} · {DONE}",
            on(self.undo),
            on(self.redo)
        )?;
        if self.asking {
            writeln!(f, "[ask] {ASK}")?;
        }
        let (a, b) = self.window;
        writeln!(f, "[view] {} – {}", clock_exact(a), clock_exact(b))?;
        if let Some(p) = self.playhead {
            writeln!(f, "[playhead] {}", clock_exact(p))?;
        }
        if let Some(note) = self.note {
            writeln!(f, "[note] {note}")?;
        }
        for w in &self.words {
            let mut tone = String::from("word");
            for (on, said) in [
                (w.selected, " selected"),
                (w.held.is_some(), " held"),
                (w.pinned, " set"),
                (w.not_sung, " not-sung"),
                (w.heard, " heard"),
                (w.put_in, " put-in"),
            ] {
                if on {
                    tone.push_str(said);
                }
            }
            let level = if w.own {
                format!("  voice {}", db_text(w.level))
            } else {
                String::new()
            };
            writeln!(
                f,
                "[{tone}] {} {}–{}{level}",
                w.text,
                clock_exact(w.start),
                clock_exact(w.end)
            )?;
        }
        for m in &self.missing {
            writeln!(
                f,
                "[missing] {}–{} {MISSING}, {}",
                clock_exact(m.start),
                clock_exact(m.end),
                heard_hint(&m.heard)
            )?;
        }
        if let Some(s) = &self.selected {
            let put_in = if s.put_in {
                format!("  {PUT_IN}")
            } else {
                String::new()
            };
            writeln!(
                f,
                "[selected] {}  {}  voice {}{put_in}",
                s.text, s.times, s.level
            )?;
        }
        let line: Vec<String> = self
            .line
            .iter()
            .map(|w| {
                if w.selected {
                    format!("[{}]", w.text)
                } else {
                    w.text.clone()
                }
            })
            .collect();
        writeln!(f, "[line] {}", line.join(" "))?;
        if let Some(d) = &self.draft {
            let what = if d.line { "line" } else { "word" };
            writeln!(f, "[writing {what}] {}", d.text)?;
        }
        writeln!(f, "[keys] {}", super::karaoke::keys_line(&self.keys))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The time's marks come eight or more to a view, at a round step, said
    /// with tenths only where they are closer than a second.
    #[test]
    fn the_times_marks_come_at_a_round_step() {
        assert_eq!(tick_step(10.0), 1.0);
        assert_eq!(tick_step(3.0), 0.2);
        assert_eq!(tick_step(240.0), 30.0);
        assert_eq!(clock_mark(83.0, 1.0), "1:23");
        assert_eq!(clock_mark(83.4, 0.2), "1:23.4");
        assert_eq!(clock_exact(83.456), "1:23.46");
        assert_eq!(db_text(-6.2), "−6 dB");
        assert_eq!(db_text(3.0), "+3 dB");
        assert_eq!(db_text(0.0), "0 dB");
        assert_eq!(db_text(-0.4), "0 dB");
        assert_eq!(db_text(f64::NEG_INFINITY), "off");
    }
}
