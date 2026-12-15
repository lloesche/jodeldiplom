//! What was set on a word by hand ([`WordEdit`]), and a song's edits: its
//! whole text as edited, each word with only what was set on it
//! ([`Lyrics::edits`]), put back on a timing of that text
//! ([`Lyrics::with_edits`]), and what names such a timing
//! ([`Lyrics::edits_stamp`]).

use std::fmt::Write as _;

use crate::{Line, Lyrics, Timing, Word};

/// What was set on a word by hand. Its default is nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WordEdit {
    /// Its start and end set by hand, in seconds: the aligner keeps them,
    /// and fits the other words around it ([`crate::ctc`]). The word's own
    /// times are these ([`Word::keep_pin`]).
    pub pin: Option<(f64, f64)>,
    /// It is marked as not to be sung (a backing vocal, an ad-lib the
    /// singer leaves to the record): shown, but given no notes, so the
    /// game neither asks for it nor scores it.
    pub not_sung: bool,
    /// The voice stem's level over it, in dB against the voice as
    /// recorded; `None`: as the karaoke's voice level has it.
    pub voice_db: Option<f32>,
    /// Its pitch set by hand: at its start and at its end, in hundredths
    /// of a MIDI note, in the song's own key (not as a key setting moves
    /// it). The game's notes for it are these in place of the melody's: one
    /// note where the two are the same, else a slide from the first to the
    /// second. It does not change the word's timing ([`Lyrics::edits_stamp`]).
    pub pitch: Option<(f64, f64)>,
}

impl WordEdit {
    /// Whether anything was set.
    pub fn is_set(&self) -> bool {
        *self != WordEdit::default()
    }
}

/// A word as the user confirms it by hand ([`Word::confirmed`]): what a
/// record of a song's lyrics keeps of it, and nothing an aligner noted.
#[derive(Clone, Debug, PartialEq)]
pub struct Confirmed {
    /// As written.
    pub text: String,
    /// Its start and end ([`Word::span`]).
    pub span: Option<(f64, f64)>,
    /// Whether it is a backing word.
    pub backing: bool,
    /// Whether it is marked as not to be sung.
    pub not_sung: bool,
    /// Whether its times were set by hand.
    pub pinned: bool,
    /// Its pitch set by hand, at its start and its end, where finite.
    pub pitch: Option<(f64, f64)>,
    /// The voice's level over it set by hand, where finite.
    pub voice_db: Option<f32>,
    /// When each character is sung after its start, where it is timed
    /// and they are all finite (for the display only).
    pub letters: Vec<f32>,
}

/// A line as the user confirms it: a break in the singing, or its words.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfirmedLine {
    /// Whether it is a break.
    pub is_break: bool,
    /// Its words.
    pub words: Vec<Confirmed>,
}

impl Word {
    /// Its times, as one rule says wherever lyrics confirmed by hand are
    /// checked or kept: those set by hand where they were, else its own;
    /// both there, finite, its end after its start. None for a word left
    /// out ([`Word::omitted`]) whose times were not set by hand.
    pub fn span(&self) -> Option<(f64, f64)> {
        if self.omitted && self.edit.pin.is_none() {
            return None;
        }
        (self.edit.pin.or(self.start.zip(self.end)))
            .filter(|(a, b)| a.is_finite() && b.is_finite() && b > a)
    }

    /// Whether it is sung and not timed ([`Word::span`]): neither marked
    /// not to be sung nor a backing word. An audit has none.
    pub fn lacks_times(&self) -> bool {
        self.span().is_none() && !self.edit.not_sung && !self.backing
    }

    /// It as the user confirms it.
    pub fn confirmed(&self) -> Confirmed {
        let span = self.span();
        let letters = match span {
            Some(_) if self.letters.iter().all(|t| t.is_finite()) => self.letters.clone(),
            _ => Vec::new(),
        };
        Confirmed {
            text: self.text.clone(),
            span,
            backing: self.backing,
            not_sung: self.edit.not_sung,
            pinned: self.edit.pin.is_some() && span.is_some(),
            pitch: (self.edit.pitch).filter(|(a, b)| a.is_finite() && b.is_finite()),
            voice_db: self.edit.voice_db.filter(|v| v.is_finite()),
            letters,
        }
    }
}

impl Lyrics {
    /// What is kept of these lyrics (a song's as shown, edited): every line
    /// and word, each word with only what was set on it by hand (its times
    /// when it was moved, [`Word::keep_pin`]); a line put in where a
    /// recogniser heard it as any other, and no mark of words missing
    /// ([`Line::heard`]).
    pub fn edits(&self) -> Lyrics {
        let mut out = Lyrics {
            lines: Vec::with_capacity(self.lines.len()),
            source: self.source.clone(),
            timing: Timing::default(),
        };
        for line in self.lines.iter().filter(|l| l.missing().is_none()) {
            let words = line
                .words
                .iter()
                .map(|w| {
                    let mut kept = Word::new(w.text.clone());
                    kept.edit = w.edit;
                    kept.keep_pin();
                    kept
                })
                .collect();
            let mut kept = Line {
                words,
                is_break: line.is_break,
                ..Line::default()
            };
            kept.mark_backing();
            out.lines.push(kept);
        }
        out
    }

    /// These lyrics (a timing of the text of `edits`) with what was set by
    /// hand on each word of `edits` put back on them: its marks, its times.
    /// `None` when the two are not the same words.
    pub fn with_edits(&self, edits: &Lyrics) -> Option<Lyrics> {
        let same = self.lines.len() == edits.lines.len()
            && self.lines.iter().zip(&edits.lines).all(|(a, b)| {
                a.words.len() == b.words.len()
                    && a.words.iter().zip(&b.words).all(|(x, y)| x.text == y.text)
            });
        if !same {
            return None;
        }
        let mut out = self.clone();
        for (line, by) in out.lines.iter_mut().zip(&edits.lines) {
            for (w, e) in line.words.iter_mut().zip(&by.words) {
                w.edit = e.edit;
                w.keep_pin();
            }
        }
        Some(out)
    }

    /// These lyrics as the user confirms them: every line with words and
    /// every break, each word as [`Word::confirmed`].
    pub fn confirmed(&self) -> Vec<ConfirmedLine> {
        (self.lines.iter())
            .filter(|l| !l.words.is_empty() || l.is_break)
            .map(|l| ConfirmedLine {
                is_break: l.is_break,
                words: l.words.iter().map(Word::confirmed).collect(),
            })
            .collect()
    }

    /// How many words an audit of these lyrics lacks: sung and not timed
    /// ([`Word::lacks_times`]).
    pub fn untimed(&self) -> usize {
        self.words().filter(|(_, w)| w.lacks_times()).count()
    }

    /// What names a timing made with these edits: a hash of their words
    /// and the times set by hand (not the marks nor the pitches, which do
    /// not change the timing).
    pub fn edits_stamp(&self) -> u64 {
        let mut text = String::new();
        for line in &self.lines {
            text.push(if line.is_break { 'b' } else { 'l' });
            for w in &line.words {
                let pin = w.edit.pin.map(|(a, b)| (a.to_bits(), b.to_bits()));
                let _ = write!(text, " {}|{pin:?}", w.text);
            }
            text.push('\n');
        }
        jodel_dsp::fnv1a(text.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Source, GIVEN};

    /// Edits as the editor leaves them: a word moved, one not to be sung,
    /// one with the voice set over it, a break.
    fn sample() -> Lyrics {
        let mut l = Lyrics::parse_text("Hold me (close)\n♪\nNever let go\n", Source::Lrclib);
        l.lines[0].words[1].pin_to(12.34, 12.9);
        l.lines[0].words[2].edit.not_sung = true;
        let w = &mut l.lines[2].words[0];
        w.pin_to(20.0, 20.5);
        (w.edit.not_sung, w.edit.voice_db) = (true, Some(-3.0));
        l.lines[2].words[2].edit.pitch = Some((6400.0, 6100.0));
        l.edits()
    }

    #[test]
    fn what_is_kept_of_edits_is_what_they_are() {
        let edits = sample();
        assert!(edits.lines[1].is_break);
        assert!(edits.lines[0].words[2].backing);
        let moved = &edits.lines[0].words[1];
        assert_eq!((moved.start, moved.end), (Some(12.34), Some(12.9)));
        assert_eq!(moved.confidence, GIVEN);
        assert_eq!(edits.edits(), edits);
    }

    #[test]
    fn a_line_put_in_is_kept_as_any_other_and_a_mark_of_words_missing_not() {
        let mut timed = Lyrics::parse_text("Hold me\nNever let go\n", Source::Lrclib);
        let heard = |text: &str| crate::Heard {
            start: 10.0,
            end: 12.0,
            text: text.into(),
        };
        timed.lines[1].heard = Some(heard("never let go"));
        timed
            .lines
            .insert(1, Line::missing_words(heard("words we lack")));
        let edits = timed.edits();
        assert_eq!(edits.lines.len(), 2);
        assert_eq!(edits.lines[1].text(), "Never let go");
        assert!(edits.lines.iter().all(|l| l.heard.is_none()));
    }

    #[test]
    fn a_timing_is_named_by_the_words_and_their_times_not_the_marks() {
        let edits = sample();
        let mut marked_only = edits.clone();
        marked_only.lines[2].words[1].edit.not_sung = true;
        marked_only.lines[2].words[2].edit.pitch = Some((6000.0, 6200.0));
        assert_eq!(edits.edits_stamp(), marked_only.edits_stamp());
        let mut moved = edits.clone();
        moved.lines[0].words[1].pin_to(12.34, 13.0);
        assert_ne!(edits.edits_stamp(), moved.edits_stamp());
        let mut reworded = edits.clone();
        reworded.lines[2].words[2].text = "go!".into();
        assert_ne!(edits.edits_stamp(), reworded.edits_stamp());
    }

    /// One rule says whether a word is timed: its times set by hand, else
    /// its own, lasting; a word left out, or of no length, is not; an audit
    /// lacks a sung one so, never one not to be sung or a backing word.
    #[test]
    fn a_word_is_timed_by_one_rule() {
        let mut w = Word::new("la");
        assert_eq!(w.span(), None);
        (w.start, w.end) = (Some(1.0), Some(1.0));
        assert_eq!(w.span(), None, "no length");
        w.end = Some(1.5);
        assert_eq!(w.span(), Some((1.0, 1.5)));
        w.omitted = true;
        assert_eq!(w.span(), None, "left out");
        w.pin_to(2.0, 2.25);
        assert_eq!(w.span(), Some((2.0, 2.25)));
        let mut lost = Word::new("go");
        assert!(lost.lacks_times());
        lost.edit.not_sung = true;
        assert!(!lost.lacks_times());
        let mut backing = Word::new("(oh)");
        backing.backing = true;
        assert!(!backing.lacks_times());
        assert!(!w.lacks_times() && w.confirmed().pinned);
    }
    #[test]
    fn a_kept_timing_gets_the_marks_back_and_only_for_the_same_words() {
        let edits = sample();
        let mut timed = edits.clone();
        for (k, w) in timed
            .lines
            .iter_mut()
            .flat_map(|l| &mut l.words)
            .enumerate()
        {
            (w.start, w.end) = (Some(k as f64), Some(k as f64 + 0.5));
            w.edit = WordEdit::default();
        }
        let back = timed.with_edits(&edits).unwrap();
        assert_eq!(back.edits(), edits);
        assert_eq!(back.lines[0].words[0].start, Some(0.0));
        assert_eq!(back.lines[0].words[1].start, Some(12.34));
        timed.lines[0].words.pop();
        assert_eq!(timed.with_edits(&edits), None);
    }

    #[test]
    fn reversed_or_non_finite_pins_never_produce_reversed_times() {
        let mut lyrics = Lyrics::parse_text("Hold me\n", Source::Lrclib);
        lyrics.lines[0].words[0].pin_to(5.0, 2.0);
        lyrics.lines[0].words[1].pin_to(f64::NAN, 3.0);
        for w in &lyrics.lines[0].words {
            assert_eq!(w.span(), None);
            assert!(!w.is_timed());
            assert!(w.lacks_times());
            assert_eq!(w.confirmed().span, None);
            assert!(!w.confirmed().pinned);
        }
        let edits = lyrics.edits();
        let mut timed = Lyrics::parse_text("Hold me\n", Source::Lrclib);
        timed.lines[0].words[0].start = Some(1.0);
        timed.lines[0].words[0].end = Some(1.5);
        let applied = timed.with_edits(&edits).unwrap();
        assert_eq!(applied.lines[0].words[0].span(), None);
        assert!(!applied.lines[0].words[0].is_timed());
    }
}
