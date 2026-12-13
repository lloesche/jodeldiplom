//! A repeated section the first pass sang compressed: a weak path can hold
//! one vowel through several lines, squeezing a repeat into the time of
//! its first half. Two renditions sung one after the other are compared
//! on the same clock before the second pass, and the weaker given the
//! timing of the stronger where both take the same time and open alike
//! ([`add`], where the policy says: [`crate::policy::Policy::cadence`]).

use super::{path::token_state, Costs, Job, Path};
use std::ops::Range;

/// The fewest seconds a word of a rendition must take on the path for
/// the two renditions ending with it to be compared.
const HELD_WORD_SECONDS: f64 = 3.;

/// The fewest words a rendition has.
const FEWEST_WORDS: usize = 8;

/// The most words a rendition has.
const MOST_WORDS: usize = 96;

/// The fewest seconds the second rendition starts after the first.
const APART: f64 = 4.;

/// How much surer the stronger take's letters are heard than the
/// other's, summed over the words, for each word.
const TAKE_STRONGER: f32 = 0.1;

/// How far, in seconds, the second rendition may end off the first's end
/// moved by how far apart they start.
const SAME_LENGTH: f64 = 1.25;

/// How far, in seconds, the second and third words may start off the
/// first rendition's moved so: the opening rhythm matches.
const SAME_OPENING: f64 = 0.5;

/// How long, in seconds, a proposed onset window ([`WINDOW`] either side)
/// takes of the last word of the second rendition at least: an extra word
/// in the repeat may follow the part they share.
const LAST_WORD_ROOM: f64 = 0.4;

/// How far, in seconds, the last word of the second rendition must start
/// before where the first's moved would: the drift explained.
const REPEAT_DRIFT: f64 = 2.;

/// That drift, at least, as a share of how far apart they start.
const REPEAT_DRIFT_SHARE: f64 = 0.2;

/// The longest a word of a rendition takes on the path, in seconds.
const TAKE_WORD_LONGEST: f64 = 3.;

/// How much later than where the path has it, in seconds, a word's start
/// moved so must be for it to be held.
const LATER: f64 = 0.5;

/// How far either side of a moved start, in seconds, the voice must sing
/// for it to be held.
const SUNG_AROUND_SECONDS: f64 = 0.2;

/// How far either side of a moved start, in seconds, its word may start
/// without cost.
const WINDOW: f64 = 0.4;

/// What starting outside that window costs, as a share of the cost of a
/// word starting outside where a recogniser heard it
/// ([`super::CtcSettings::window_penalty`]).
const WEIGHT: f32 = 0.5;

/// A word of a rendition as the path sang it.
struct Beat<'a> {
    text: &'a str,
    /// Its first token.
    token: usize,
    start: f64,
    end: f64,
    /// The mean probability of its letters on their first frames.
    strength: f32,
}

/// The words `range` (of the lyrics' tokens' words) as the path (`spans`)
/// sang them; `None` where one is a backing word, set by hand, not spelt
/// or not on the path.
fn performance<'a>(
    job: &'a Job,
    spans: &[Option<Range<usize>>],
    range: Range<usize>,
) -> Option<Vec<Beat<'a>>> {
    job.tokens.words[range]
        .iter()
        .map(|tw| {
            let word = &job.lyrics[tw.at];
            if word.backing
                || word.edit.pin.is_some()
                || word.edit.not_sung
                || word.edit.pitch.is_some()
            {
                return None;
            }
            let tokens = tw.tokens.clone()?;
            let start = job.clock.time(spans[tokens.start].as_ref()?.start);
            let end = job.clock.time(spans[tokens.end - 1].as_ref()?.end);
            let mut sum = 0.;
            for k in tokens.clone() {
                let f = spans[k].as_ref()?.start;
                sum += job.emissions.at(f, job.tokens.ids[k]).exp();
            }
            Some(Beat {
                text: &word.text,
                token: tokens.start,
                start,
                end,
                strength: sum / tokens.len() as f32,
            })
        })
        .collect()
}

/// How far after `a` the rendition `b` (the same words) starts, where `a`
/// is heard surer ([`TAKE_STRONGER`]), both take the same time
/// ([`SAME_LENGTH`]) and open alike ([`SAME_OPENING`]), and `b` drifts
/// from `a` by its end more than it could by ending sooner ([`REPEAT_DRIFT`],
/// [`REPEAT_DRIFT_SHARE`]), no word of either long ([`TAKE_WORD_LONGEST`]).
fn transfer(a: &[Beat], b: &[Beat]) -> Option<f64> {
    let n = a.len();
    let shift = b[0].start - a[0].start;
    let last = n - 1;
    let gain: f32 = a.iter().zip(b).map(|(x, y)| x.strength - y.strength).sum();
    let drift = |i: usize| a[i].start + shift - b[i].start;
    (shift >= APART
        && gain > TAKE_STRONGER * n as f32
        && (b[last].end - a[last].end - shift).abs() < SAME_LENGTH
        && drift(1).abs() < SAME_OPENING
        && drift(2).abs() < SAME_OPENING
        // A shared prefix can end before an extra lyric in the repeat.
        // Leave the entire proposed onset window inside that prefix.
        && a[last].start + shift + LAST_WORD_ROOM <= b[last].end
        && drift(last) > REPEAT_DRIFT
        && drift(last) > REPEAT_DRIFT_SHARE * shift
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.text.eq_ignore_ascii_case(y.text) && x.end - x.start < TAKE_WORD_LONGEST))
    .then_some(shift)
}

/// For each word the path holds long ([`HELD_WORD_SECONDS`]) that ends a line and
/// a rendition of [`FEWEST_WORDS`] to [`MOST_WORDS`] whose first rendition (the same words, also
/// whole lines) comes just before it, the second rendition's words cost to
/// start off the first's timing moved to it ([`transfer`], [`WINDOW`]),
/// where that is later than the path has them, sung, and within where a
/// recogniser heard them. None where the singing is not known. Whether
/// any does.
pub(super) fn add(job: &Job, costs: &mut Costs, path: &Path) -> bool {
    let weight = job.settings.window_penalty;
    if weight <= 0. || job.hints.singing.0.is_empty() {
        return false;
    }
    let words = &job.tokens.words;
    let spans = path.token_frames(job.tokens.ids.len());
    let mut used = 0;
    for (i, w) in words.iter().enumerate() {
        let Some(t) = &w.tokens else { continue };
        let (Some(first), Some(last)) = (&spans[t.start], &spans[t.end - 1]) else {
            continue;
        };
        if job.clock.time(last.end - first.start) < HELD_WORD_SECONDS {
            continue;
        }
        let end = i + 1;
        for len in (FEWEST_WORDS..=(end / 2).min(MOST_WORDS)).rev() {
            let mid = end - len;
            let begin = mid - len;
            if mid < used
                || words[mid - 1].at.line == words[mid].at.line
                || begin > 0 && words[begin - 1].at.line == words[begin].at.line
                || !job.lyrics[words[mid - 1].at]
                    .text
                    .eq_ignore_ascii_case(&job.lyrics[w.at].text)
            {
                continue;
            }
            let (Some(a), Some(b)) = (
                performance(job, &spans, begin..mid),
                performance(job, &spans, mid..end),
            ) else {
                continue;
            };
            let Some(shift) = transfer(&a, &b) else {
                continue;
            };
            for (k, (x, y)) in a.iter().zip(&b).enumerate() {
                let time = x.start + shift;
                if time - y.start < LATER
                    || job
                        .hints
                        .singing
                        .silent(time - SUNG_AROUND_SECONDS, time + SUNG_AROUND_SECONDS)
                    || job
                        .heard_window(mid + k)
                        .is_some_and(|(lo, hi)| time < lo || time > hi)
                {
                    continue;
                }
                let window = job.clock.entry_window(time - WINDOW, time + WINDOW);
                costs.entry[token_state(y.token)].push((window, weight * WEIGHT));
                used = end;
            }
            break;
        }
    }
    used > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_compressed_repeat_with_matching_edges_borrows_tempo() {
        let take = |start: f64, strength| {
            (0..10)
                .map(|i| Beat {
                    text: "word",
                    token: i,
                    start: start + i as f64,
                    end: start + i as f64 + 1.,
                    strength,
                })
                .collect::<Vec<_>>()
        };
        let a = take(0., 0.8);
        let mut b = take(10., 0.2);
        assert_eq!(transfer(&a, &b), None);
        for (i, w) in b.iter_mut().enumerate().skip(3) {
            w.start -= 0.5 * (i - 2) as f64;
        }
        for i in 0..9 {
            b[i].end = b[i + 1].start;
        }
        assert_eq!(transfer(&a, &b), Some(10.));
        b[9].end = 18.9;
        assert_eq!(transfer(&a, &b), None);
        b[9].end = 20.;
        b[9].end += 3.;
        assert_eq!(transfer(&a, &b), None);
        b[9].end -= 3.;
        b[4].text = "other";
        assert_eq!(transfer(&a, &b), None);
    }
}
