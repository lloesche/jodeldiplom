//! A word placed by hand over a stretch of the song (Edit Mode's mark
//! dragged into the pill lane: [`crate::core::karaoke::edit::stretch`]):
//! which line it joins and where in it ([`place`]), the words it overlaps
//! trimmed back to its edges, and the text it is written with first
//! ([`prefill`]). Pure: the mode keeps the draft and its history.

use jodel_lyrics::{Line, Lyrics, Word, WordAt};

use super::{as_guide, guide, places, SHORTEST};

/// How long `(a, b)` and `(c, d)` overlap, in seconds (none: 0).
fn overlap((a, b): (f64, f64), (c, d): (f64, f64)) -> f64 {
    (b.min(d) - a.max(c)).max(0.0)
}

/// What a word placed over a stretch is written with first ([`prefill`]):
/// its text, and the word left out whose guide it was, where it was one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prefill {
    /// The text.
    pub text: String,
    /// The word left out (by the aligner) it is: placed, that word is
    /// timed there rather than a new one put in.
    pub guide: Option<WordAt>,
}

/// The text a word placed over `(a, b)` is written with first, in order:
/// `clicked` (the word of an aligner's row the stretch was marked from);
/// else the word of `take` (the take shown's aligner's) overlapping it
/// most; else a word left out of `shown` whose guide overlaps it most
/// ([`guide`]: that word itself is placed); else none.
pub fn prefill(
    clicked: Option<&str>,
    take: Option<&Lyrics>,
    shown: &Lyrics,
    span: (f64, f64),
) -> Prefill {
    if let Some(text) = clicked {
        return Prefill {
            text: text.to_owned(),
            guide: None,
        };
    }
    let most = |found: &mut Option<(f64, String, Option<WordAt>)>, by, text: &str, at| {
        if by > 0.0 && found.as_ref().is_none_or(|(m, ..)| by > *m) {
            *found = Some((by, text.to_owned(), at));
        }
    };
    let mut found = None;
    for (_, w) in take.iter().flat_map(|t| t.words()) {
        if let Some(times) = w.start.zip(w.end).filter(|_| !w.omitted) {
            most(&mut found, overlap(times, span), &w.text, None);
        }
    }
    if found.is_none() {
        for (at, w) in shown.words() {
            if let Some(times) = guide(&shown.lines[at.line], at.word) {
                most(&mut found, overlap(times, span), &w.text, Some(at));
            }
        }
    }
    let (_, text, guide) = found.unwrap_or_default();
    Prefill { text, guide }
}

/// `lyrics` with a word of `text` placed from `a` to `b` seconds, set by
/// hand ([`Word::pin_to`]), and where it is: the word left out `guide`
/// itself where it is given (and is one), else a new word in the line whose
/// span holds the stretch's middle (in a gap between lines, the nearer;
/// [`line_for`]), between its neighbours by time ([`slot`]). Every other word
/// it overlaps is trimmed back to its edges ([`trim`]). None where the
/// stretch is not one, or no line is timed to join.
pub fn place(
    lyrics: &Lyrics,
    (a, b): (f64, f64),
    text: &str,
    guide: Option<WordAt>,
) -> Option<(Lyrics, WordAt)> {
    if !(a.is_finite() && b.is_finite() && a >= 0.0 && b - a >= SHORTEST - 1e-9) {
        return None;
    }
    let mut out = lyrics.clone();
    let at = match guide.filter(|at| lyrics.word(*at).is_some_and(|w| w.omitted)) {
        Some(at) => at,
        None => {
            let line = line_for(lyrics, (a + b) / 2.0)?;
            let word = slot(&lyrics.lines[line], (a + b) / 2.0);
            out.lines[line].words.insert(word, Word::new(text));
            WordAt { line, word }
        }
    };
    let w = &mut out[at];
    w.letters.clear();
    w.pin_to(a, b);
    out.lines[at.line].mark_backing();
    trim(&mut out, at, (a, b));
    Some((out, at))
}

/// The line of `lyrics` a word placed with its middle at `mid` joins: the
/// first whose span (its timed words', first start to last end) holds it,
/// else the nearest; none where no line has a timed word.
fn line_for(lyrics: &Lyrics, mid: f64) -> Option<usize> {
    let spans = lyrics.lines.iter().enumerate().filter_map(|(k, l)| {
        let mut times = l.words.iter().filter_map(|w| w.start.zip(w.end));
        let first = times.next()?;
        let (s, e) = times.fold(first, |(s, e), (x, y)| (s.min(x), e.max(y)));
        Some((k, s, e))
    });
    let away = |&(_, s, e): &(usize, f64, f64)| (s - mid).max(mid - e).max(0.0);
    spans
        .min_by(|x, y| away(x).total_cmp(&away(y)))
        .map(|(k, ..)| k)
}

/// Where in `line` a word with its middle at `mid` goes: after every timed
/// word whose middle is not later.
fn slot(line: &Line, mid: f64) -> usize {
    (line.words.iter().enumerate())
        .filter(|(_, w)| {
            w.start
                .zip(w.end)
                .is_some_and(|(s, e)| (s + e) / 2.0 <= mid)
        })
        .map(|(k, _)| k + 1)
        .max()
        .unwrap_or(0)
}

/// Every word of `lyrics` but `keep` that overlaps `(a, b)` trimmed back to
/// its edges: to the side where more of it lies outside (its letters kept
/// where they were sung, within it; one set by hand stays so); one left
/// shorter than [`SHORTEST`] (or covered whole) becomes a guide, as a word
/// the aligner left out.
fn trim(lyrics: &mut Lyrics, keep: WordAt, (a, b): (f64, f64)) {
    for at in places(lyrics) {
        let w = &mut lyrics[at];
        let Some((s, e)) = w.start.zip(w.end).filter(|_| at != keep) else {
            continue;
        };
        if e <= a || s >= b {
            continue;
        }
        let (before, after) = (a - s, e - b);
        if before.max(after) < SHORTEST - 1e-9 {
            w.edit.pin = None;
            as_guide(w);
            continue;
        }
        let to = if before >= after { (s, a) } else { (b, e) };
        // Its letters as far after its new start as they were sung.
        let later = (to.0 - s) as f32;
        for t in &mut w.letters {
            *t = (*t - later).max(0.0);
        }
        if w.edit.pin.is_some() {
            w.pin_to(to.0, to.1);
        } else {
            (w.start, w.end) = (Some(to.0), Some(to.1));
        }
        w.clip_letters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jodel_lyrics::Source;

    /// "one two three / four five", each word a second from 0 s, half a
    /// second long.
    fn song() -> Lyrics {
        let mut l = Lyrics::parse_text("one two three\nfour five\n", Source::Lrclib);
        for (k, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
            (w.start, w.end) = (Some(k as f64), Some(k as f64 + 0.5));
        }
        l
    }

    fn at(line: usize, word: usize) -> WordAt {
        WordAt { line, word }
    }

    fn texts(l: &Lyrics) -> Vec<String> {
        l.lines.iter().map(Line::text).collect()
    }

    fn times(l: &Lyrics, at: WordAt) -> Option<(f64, f64)> {
        l[at].start.zip(l[at].end)
    }

    /// A word placed in a line's span joins it between its neighbours by
    /// time, set by hand exactly over the stretch; in the gap between two
    /// lines, the nearer; before every line, the first.
    #[test]
    fn a_word_placed_joins_the_line_that_holds_it_between_its_neighbours() {
        let (l, new) = place(&song(), (1.55, 1.9), "and", None).unwrap();
        assert_eq!(new, at(0, 2));
        assert_eq!(texts(&l), ["one two and three", "four five"]);
        assert_eq!(l[new].edit.pin, Some((1.55, 1.9)));
        assert_eq!(times(&l, new), Some((1.55, 1.9)));
        // "three" ends at 2.5, "four" starts at 3: 2.6 is nearer the first.
        let (l, new) = place(&song(), (2.55, 2.65), "x", None).unwrap();
        assert_eq!((new, texts(&l)[0].as_str()), (at(0, 3), "one two three x"));
        let (l, new) = place(&song(), (2.8, 2.95), "y", None).unwrap();
        assert_eq!((new, texts(&l)[1].as_str()), (at(1, 0), "y four five"));
        let (l, new) = place(&song(), (0.0, 0.2), "", None).unwrap();
        assert_eq!(new, at(0, 0));
        assert_eq!(l[new].text, "");
        assert_eq!(place(&song(), (1.0, 1.01), "z", None), None, "too short");
        let empty = Lyrics::parse_text("", Source::Lrclib);
        assert_eq!(place(&empty, (1.0, 2.0), "z", None), None);
    }

    /// The words it overlaps are trimmed back to its edges, each to the side
    /// where more of it lies; one covered whole (or left too short) becomes
    /// a guide; one set by hand stays set by hand; words it does not reach
    /// are as they were.
    #[test]
    fn the_words_it_overlaps_are_trimmed_back_to_its_edges() {
        let mut l = song();
        l.lines[0].words[2].pin_to(2.0, 2.5);
        // Over the end of "two" (1–1.5) and the start of "three" (2–2.5).
        let (out, new) = place(&l, (1.3, 2.2), "and", None).unwrap();
        assert_eq!(times(&out, at(0, 1)), Some((1.0, 1.3)));
        assert_eq!(times(&out, at(0, 3)), Some((2.2, 2.5)));
        assert_eq!(out[at(0, 3)].edit.pin, Some((2.2, 2.5)), "still by hand");
        assert_eq!(times(&out, new), Some((1.3, 2.2)));
        assert_eq!(times(&out, at(0, 0)), times(&l, at(0, 0)));
        // "two" covered whole: a guide where it was.
        let (out, _) = place(&song(), (0.9, 1.6), "and", None).unwrap();
        let two = &out[at(0, 1)];
        assert!(two.omitted && two.start.is_none());
        assert_eq!(two.raw, Some((1.0, 1.5)));
        // Inside "two": before it, its longer side kept.
        let (out, new) = place(&song(), (1.1, 1.2), "and", None).unwrap();
        assert_eq!((new, times(&out, at(0, 2))), (at(0, 1), Some((1.2, 1.5))));
    }

    /// A word left out placed over its guide is that word timed there: no
    /// new word, the text as it was.
    #[test]
    fn a_word_left_out_is_placed_itself() {
        let mut l = song();
        let w = &mut l.lines[0].words[1];
        (w.start, w.end, w.omitted) = (None, None, true);
        let p = prefill(None, None, &l, (0.6, 0.9));
        assert_eq!(p.guide, Some(at(0, 1)));
        assert_eq!(p.text, "two");
        let (out, new) = place(&l, (0.6, 0.9), &p.text, p.guide).unwrap();
        assert_eq!(new, at(0, 1));
        assert_eq!(texts(&out), texts(&l));
        assert!(!out[new].omitted);
        assert_eq!(times(&out, new), Some((0.6, 0.9)));
    }

    /// The text written first: the word clicked; else the take's word
    /// overlapping most; else a guide's; else none.
    #[test]
    fn the_text_is_the_word_clicked_else_the_take_s_else_a_guide_s() {
        // "two" left out: its guide from 0.5 s (after "one") to 0.9 s.
        let mut shown = song();
        let w = &mut shown.lines[0].words[1];
        (w.start, w.end, w.omitted) = (None, None, true);
        let mut take = song();
        take.lines[0].words[1].text = "too".into();
        let span = (0.4, 1.3);
        assert_eq!(prefill(Some("hey"), Some(&take), &shown, span).text, "hey");
        let p = prefill(None, Some(&take), &shown, span);
        assert_eq!(
            (p.text.as_str(), p.guide),
            ("too", None),
            "0.3 s over 0.1 s"
        );
        let p = prefill(None, None, &shown, span);
        assert_eq!((p.text.as_str(), p.guide), ("two", Some(at(0, 1))));
        assert_eq!(
            prefill(None, Some(&take), &song(), (5.0, 6.0)),
            Prefill::default()
        );
    }
}
