//! The voice returning after a pause in a line: the pause says which word
//! starts the singing after it, but not where two vowels sung together
//! before it part. Where the path put one word too few before such a pause
//! in a line all its other renditions agree on, its next word costs to
//! start before the pause ends ([`add`]).

use super::{path::token_state, Costs, Job, Path};
use std::ops::Range;

/// How long after a pause ends, in seconds, the voice's first sound is
/// looked for.
const RETURN: f64 = 0.18;

/// The fewest renditions of a line, its pause where the others have it,
/// for one to be given it.
const RENDITIONS: usize = 3;

/// A line as the path sang it, with one pause inside it.
struct Rendition {
    /// Its words' tokens.
    tokens: Vec<Range<usize>>,
    /// The pause, in frames.
    pause: Range<usize>,
    /// How many of its words the path sang before the pause.
    after: usize,
}

/// The line of `words` as the path (`spans`) sang it, where it has one
/// pause (a run of paused frames) inside it with words either side, none
/// across it; `None` where a word is of the backing, set by hand, left out
/// or not spelt.
fn rendition(
    job: &Job,
    words: &[crate::tokens::TokenWord],
    spans: &[Option<Range<usize>>],
) -> Option<Rendition> {
    let tokens = words
        .iter()
        .map(|tw| {
            let w = &job.lyrics[tw.at];
            if w.backing
                || w.edit.pin.is_some()
                || w.edit.pitch.is_some()
                || w.edit.not_sung
                || w.omitted
            {
                return None;
            }
            tw.tokens.clone()
        })
        .collect::<Option<Vec<_>>>()?;
    let first = spans[tokens.first()?.start].as_ref()?.start;
    let last = spans[tokens.last()?.end - 1].as_ref()?.end;
    let paused = job.hints.pauses.get(first..last)?;
    let start = first + paused.iter().position(|&x| x)?;
    let end = first + paused.iter().rposition(|&x| x)? + 1;
    if !job.hints.pauses[start..end].iter().all(|&x| x) {
        return None;
    }
    let mut after = 0;
    for r in &tokens {
        if spans[r.end - 1].as_ref()?.end <= start {
            after += 1
        } else if spans[r.start].as_ref()?.start < end {
            return None;
        }
    }
    (after > 0 && after < tokens.len()).then_some(Rendition {
        tokens,
        pause: start..end,
        after,
    })
}

/// For each line sung with a pause in it whose other renditions
/// ([`RENDITIONS`] in all, the same tokens) all sing one more word before
/// the pause than it does, where the model hears the first letter of the
/// word they sing after it where the voice returns ([`RETURN`]) better
/// than the one the path put there (and better than chance): that one
/// more word costs to have its last letter start after the pause starts,
/// at most what holding a word over the pause would
/// ([`super::CtcSettings::inside_word`]) and never more than a word
/// outside where a recogniser heard it. Nothing where the pauses are not
/// known. Whether any does.
pub(super) fn add(job: &Job, costs: &mut Costs, path: &Path) -> bool {
    if job.hints.pauses.is_empty() || job.settings.inside_word <= 0. {
        return false;
    }
    let spans = path.token_frames(job.tokens.ids.len());
    let mut groups = std::collections::BTreeMap::new();
    for line in job.tokens.words.chunk_by(|x, y| x.at.line == y.at.line) {
        if let Some(r) = rendition(job, line, &spans) {
            let key: Vec<_> = r
                .tokens
                .iter()
                .map(|t| &job.tokens.ids[t.clone()])
                .collect();
            groups.entry(key).or_insert_with(Vec::new).push(r);
        }
    }
    let mut changed = false;
    for group in groups.values().filter(|g| g.len() >= RENDITIONS) {
        for (i, r) in group.iter().enumerate() {
            // The other renditions must agree on exactly one more word
            // before the pause. Don't transfer their tempo or duration.
            let k = r.after + 1;
            if k >= r.tokens.len()
                || !group
                    .iter()
                    .enumerate()
                    .all(|(j, x)| i == j || x.after == k)
            {
                continue;
            }
            let prior = &r.tokens[k - 1];
            let next = r.tokens[k].start;
            let at = job.clock.time(r.pause.end);
            let window = job.clock.entry_window(at, at + RETURN);
            let peak = |i: usize| {
                window
                    .clone()
                    .take_while(|&f| f < job.clock.frames)
                    .map(|f| job.emissions.at(f, job.tokens.ids[i]))
                    .fold(f32::NEG_INFINITY, f32::max)
            };
            // Only if this take independently favours the suggested
            // initial sound over the one the path placed here.
            let support = peak(next);
            if support <= peak(prior.start) || support.exp() <= 1. / job.emissions.tokens as f32 {
                continue;
            }
            // Missing this break can cost at most what the ordinary
            // pause model would charge for holding one word through it.
            // Even a long interlude cannot outweigh a recognition window.
            let cost = (job.settings.inside_word * job.clock.time(r.pause.len()) as f32)
                .min(job.settings.window_penalty.max(0.));
            if cost == 0. {
                continue;
            }
            costs.entry[token_state(prior.end - 1)].push((0..r.pause.start, cost));
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ctc::{
            tests::{lyrics, planted},
            CtcSettings, Hints,
        },
        tokens::WAV2VEC2_960H,
    };
    fn probe(lines: usize, initial: char, pinned: bool, extra_pause: bool) -> usize {
        let mut l = lyrics(&vec!["sing a tune"; lines]);
        if pinned {
            l.lines[0].words[1].pin_to(1., 1.3);
        }
        let v = &WAV2VEC2_960H;
        let e = planted(300, &[(55, v.id(initial).unwrap())], 0.95);
        let mut hints = Hints {
            pauses: vec![false; 300],
            ..Default::default()
        };
        for i in 0..lines {
            hints.pauses[i * 100 + 25..i * 100 + 55].fill(true);
        }
        if extra_pause {
            hints.pauses[115..118].fill(true)
        }
        let s = CtcSettings::default();
        let job = Job::new(&e, &l, v, &s, &hints);
        let mut path = Path {
            states: vec![0; 300],
            score: 0.,
        };
        for tw in &job.tokens.words {
            let i = tw.at.line;
            let f = i * 100
                + match tw.at.word {
                    0 => 3,
                    1 if i == 0 => 55,
                    1 => 19,
                    _ => 67,
                };
            for (j, k) in tw.tokens.clone().unwrap().enumerate() {
                path.states[f + j] = token_state(k) as u32;
            }
        }
        let mut costs = Costs {
            stay: Vec::new(),
            entry: vec![Vec::new(); job.states()],
        };
        add(&job, &mut costs, &path);
        costs.entry.iter().map(Vec::len).sum()
    }
    #[test]
    fn both_other_takes_and_the_return_must_agree() {
        assert_eq!(probe(3, 'T', false, false), 1);
        assert_eq!(probe(3, 'A', false, false), 0);
        assert_eq!(probe(2, 'T', false, false), 0);
        assert_eq!(probe(3, 'T', true, false), 0);
        assert_eq!(probe(3, 'T', false, true), 0);
    }
}
