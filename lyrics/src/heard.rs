//! What a recogniser heard, word by word, and about when: its transcript's
//! words ([`crate::asr::Part`]s of 20 to 30 s, each heard with all around
//! it: its surest words), each timed by a glimpse ([`crate::glimpses`],
//! 3 s each: its surest times) that heard it too, the others between the
//! words around them. The repeats ([`crate::repeats`]) compare a text with
//! these, near where its lines are sung.

use crate::asr::Part;
use crate::words::{common_nearest, looped, words};

/// A word a recogniser heard, as compared ([`words`]), and about when.
#[derive(Clone, Debug, PartialEq)]
pub struct HeardWord {
    /// The word.
    pub word: String,
    /// About when it was sung, in seconds: the middle of the glimpse that
    /// heard it, else between the words around it a glimpse heard, by its
    /// place (else spread over its part).
    pub at: f64,
    /// The earliest it was sung: the start of the glimpse that heard it, or
    /// of the one that heard the word before it (else its part's start).
    pub from: f64,
    /// The latest: the end of the glimpse that heard it, or of the one that
    /// heard the word after it (else its part's end).
    pub to: f64,
    /// Whether a glimpse heard it: its times are then that glimpse's.
    pub glimpsed: bool,
}

/// About how long a word is sung, in seconds: before the first word a
/// glimpse heard in a part (and after the last), the words are this far
/// apart.
pub const WORD_SECONDS: f64 = 0.4;

/// The words of the transcript's `parts` (not those where the recogniser
/// fell into a loop, [`looped`]), each timed by the `glimpses` within its
/// part: a word matched (in order, [`common_nearest`]: a phrase sung again
/// in the part taken where it was sung nearest the glimpse) to one a
/// glimpse heard was sung then; the others between the words matched
/// around them. Without glimpses, a part's words spread evenly over it.
pub fn heard_words(parts: &[Part], glimpses: &[Part]) -> Vec<HeardWord> {
    let mut out = Vec::new();
    for part in parts.iter().filter(|p| !looped(p)) {
        let said = words(&part.text);
        if said.is_empty() {
            continue;
        }
        let (mut seen, mut seen_in) = (Vec::new(), Vec::new());
        for g in glimpses
            .iter()
            .filter(|g| g.start < part.end && g.end > part.start)
        {
            for w in words(&g.text) {
                seen.push(w);
                seen_in.push(g);
            }
        }
        // A phrase sung again in the part: each glimpse's words taken for
        // the time it was sung nearest the glimpse, by their place in it.
        let n = said.len();
        let guess = |i: usize| part.start + (i as f64 + 0.5) / n as f64 * (part.end - part.start);
        let middle = |g: &Part| (g.start + g.end) / 2.0;
        let mut by: Vec<Option<&Part>> = vec![None; n];
        for (i, j) in common_nearest(
            &said,
            &seen,
            |_, _| true,
            |i, j| (guess(i) - middle(seen_in[j])).abs(),
        ) {
            by[i] = Some(seen_in[j]);
        }
        let glimpsed: Vec<usize> = (0..n).filter(|&i| by[i].is_some()).collect();
        let mid = |k: usize| by[k].map_or(0.0, middle);
        for (i, word) in said.into_iter().enumerate() {
            let before = glimpsed.iter().rev().find(|&&k| k < i).copied();
            let after = glimpsed.iter().find(|&&k| k > i).copied();
            let from = before.and_then(|k| by[k]).map_or(part.start, |g| g.start);
            let to = after.and_then(|k| by[k]).map_or(part.end, |g| g.end);
            let (at, from, to) = match (by[i], before, after) {
                (Some(g), _, _) => ((g.start + g.end) / 2.0, g.start, g.end),
                (None, Some(a), Some(b)) => {
                    let share = (i - a) as f64 / (b - a) as f64;
                    (mid(a) + share * (mid(b) - mid(a)), from, to)
                }
                (None, Some(a), None) => (mid(a) + (i - a) as f64 * WORD_SECONDS, from, to),
                (None, None, Some(b)) => (mid(b) - (b - i) as f64 * WORD_SECONDS, from, to),
                (None, None, None) => {
                    let share = (i as f64 + 0.5) / n as f64;
                    (part.start + share * (part.end - part.start), from, to)
                }
            };
            out.push(HeardWord {
                word,
                at: at.clamp(part.start, part.end),
                from,
                to,
                glimpsed: by[i].is_some(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(start: f64, end: f64, text: &str) -> Part {
        Part {
            start,
            end,
            text: text.to_owned(),
        }
    }

    #[test]
    fn a_word_is_timed_by_the_glimpse_that_heard_it() {
        let parts = [part(10.0, 30.0, "Hold me close, never let me go")];
        let glimpses = [
            part(10.5, 13.5, "Hold me close."),
            part(12.0, 15.0, "Close."),
            part(18.0, 21.0, "Let me go."),
        ];
        let heard = heard_words(&parts, &glimpses);
        let words: Vec<&str> = heard.iter().map(|h| h.word.as_str()).collect();
        assert_eq!(words, ["hold", "me", "close", "never", "let", "me", "go"]);
        // Heard by a glimpse: its middle, within it.
        let hold = &heard[0];
        assert_eq!((hold.at, hold.from, hold.to), (12.0, 10.5, 13.5));
        assert!(hold.glimpsed);
        assert_eq!(heard[6].at, 19.5);
        // "never", heard by none: between "close" and "let", by its place,
        // somewhere from the one glimpse's start to the other's end ("close"
        // heard by two, the later one nearer its place in the part).
        let never = &heard[3];
        assert!(
            heard[2].at < never.at && never.at < heard[4].at,
            "{never:?}"
        );
        assert_eq!((never.from, never.to, never.glimpsed), (12.0, 21.0, false));
        // Without glimpses: spread over the part.
        let spread = heard_words(&parts, &[]);
        assert!(spread.windows(2).all(|w| w[0].at < w[1].at));
        assert!(spread.iter().all(|h| (h.from, h.to) == (10.0, 30.0)));
    }

    #[test]
    fn a_phrase_sung_again_is_timed_where_the_glimpse_heard_it() {
        // Sung twice in the part, heard by a glimpse the first time: that
        // time is timed by it, not the second.
        let parts = [part(0.0, 20.0, "Hold me close, hold me close")];
        let heard = heard_words(&parts, &[part(2.0, 5.0, "Hold me close")]);
        assert!(
            heard[..3].iter().all(|h| h.glimpsed && h.at == 3.5),
            "{heard:?}"
        );
        assert!(heard[3..].iter().all(|h| !h.glimpsed && h.at > 3.5));
    }
}
