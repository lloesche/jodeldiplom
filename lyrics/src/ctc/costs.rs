//! What the path pays besides the model's log-probabilities, one source of
//! cost a function, each added to the [`Costs`] of an alignment's
//! [`Job`] in the order [`super::align_path`] puts them in.

use super::path::{blank_before, states_of, token_at, token_state};
use super::{Costs, Job, LineHold, Path, StayCost, PINNED};
use crate::policy::Supplied;
use crate::singing::FPS;

/// How far either side of a frame, in frames of the singing's grid
/// (50 ms), the singing is looked at for whether a letter may be there.
const SUNG_AROUND_FRAMES: usize = 5;

/// How far, in seconds, the path's start of a word may be from its
/// supplied start, beyond the median of how far they are apart, for the
/// two to agree.
const SUPPLIED_AGREE: f64 = 0.5;

/// How far, in seconds, the path's start of a word may be from its
/// supplied start, beyond that median, for the supplied start to hold it.
const SUPPLIED_NEAR: f64 = 1.5;

/// How far either side of a supplied start (moved by the median), in
/// seconds, its word may start without cost.
const SUPPLIED_WINDOW: f64 = 0.18;

/// What a word costs to start outside the window of its supplied start.
const SUPPLIED_PENALTY: f32 = 3.0;

/// A letter costs where nothing is sung near its frame
/// ([`SUNG_AROUND_FRAMES`]): the square of how surely nothing is. The blanks and
/// word breaks cost nothing there: breaths, instruments and singing the
/// text does not have. A quiet pitched frame counts as sung
/// ([`crate::singing::Frame::active`]). A word set by hand costs nothing.
pub(super) fn singing(job: &Job, costs: &mut Costs) {
    let track = &job.hints.singing.0;
    if track.is_empty() {
        return;
    }
    let signal = (0..job.clock.frames)
        .map(|f| {
            let i = (job.clock.time(f) * FPS).round() as usize;
            let around = i.saturating_sub(SUNG_AROUND_FRAMES).min(track.len())
                ..(i + SUNG_AROUND_FRAMES + 1).min(track.len());
            let active = track[around].iter().map(|x| x.active).fold(0., f32::max);
            (1. - active).powi(2)
        })
        .collect();
    let mut weights = vec![0.; job.states()];
    for w in &job.tokens.words {
        if job.lyrics[w.at].edit.pin.is_some() {
            continue;
        }
        for k in w.tokens.clone().into_iter().flatten() {
            weights[token_state(k)] = 1.;
        }
    }
    costs.stay.push(StayCost::Acoustic { weights, signal });
}

/// The blanks inside a word (the blank before its letter i, between its
/// letters i - 1 and i) cost where the voice pauses
/// ([`super::CtcSettings::inside_word`]); nothing when the pauses are not
/// known.
pub(super) fn pauses(job: &Job, costs: &mut Costs) {
    if job.hints.pauses.is_empty() {
        return;
    }
    let ids = &job.tokens.ids;
    let sep = job.vocab.separator;
    let inside = job.settings.inside_word * job.clock.frame_seconds as f32;
    let by_state = (0..job.states())
        .map(|s| {
            let between = blank_before(s)
                .is_some_and(|i| i > 0 && i < ids.len() && ids[i - 1] != sep && ids[i] != sep);
            if between {
                inside
            } else {
                0.0
            }
        })
        .collect();
    costs.stay.push(StayCost::Marked {
        by_state,
        frames: Some(job.hints.pauses.clone()),
    });
}

/// Of `pairs` (a word's first token, its supplied start and how far the
/// path's start is from it), the longest run in order of their starts
/// (each later than the one before), those with no time passed over: a
/// start copied, a clock reset or one far out costs only its own place.
fn ordered_hints(mut pairs: Vec<(usize, f64, f64)>) -> Vec<(usize, f64, f64)> {
    pairs.retain(|(_, t, d)| t.is_finite() && *t >= 0. && d.is_finite());
    let mut tails: Vec<usize> = vec![];
    let mut prev = vec![None; pairs.len()];
    for (i, &(_, t, _)) in pairs.iter().enumerate() {
        let n = tails.partition_point(|&k| pairs[k].1 < t);
        prev[i] = n.checked_sub(1).map(|p| tails[p]);
        if n == tails.len() {
            tails.push(i);
        } else if pairs[tails[n]].1 > t {
            tails[n] = i;
        }
    }
    let mut out = Vec::with_capacity(tails.len());
    let mut next = tails.last().copied();
    while let Some(k) = next {
        out.push(pairs[k]);
        next = prev[k];
    }
    out.reverse();
    out
}

/// The starts the source supplied for the words ([`crate::Word::source_start`],
/// none for a word set by hand), each moved by the median of how far
/// `path` (the first pass) is off them, held as hints where the path
/// agrees ([`SUPPLIED_AGREE`], two thirds of them, three at least): a word costs [`SUPPLIED_PENALTY`] to start outside the
/// [`SUPPLIED_WINDOW`] around its own, where the path is near it and the
/// voice does not pause there. Out of order, they are taken as the
/// policy says ([`Supplied`]). Whether
/// any is held.
pub(super) fn supplied(job: &Job, costs: &mut Costs, path: &Path) -> bool {
    if !job.lyrics.words().any(|(_, w)| w.source_start.is_some()) {
        return false;
    }
    let spans = path.token_frames(job.tokens.ids.len());
    let mut pairs = Vec::new();
    for tw in &job.tokens.words {
        let w = &job.lyrics[tw.at];
        if w.edit.pin.is_some() {
            continue;
        }
        if let (Some(t), Some(range)) = (w.source_start, tw.tokens.as_ref()) {
            if let Some(span) = &spans[range.start] {
                pairs.push((range.start, t, job.clock.time(span.start) - t));
            }
        }
    }
    let pairs = match job.settings.policy.supplied {
        Supplied::LongestRun => ordered_hints(pairs),
        Supplied::AllInOrder if pairs.windows(2).any(|p| p[1].1 <= p[0].1) => return false,
        Supplied::AllInOrder => pairs,
    };
    if pairs.len() < 3 {
        return false;
    }
    let mut d: Vec<_> = pairs.iter().map(|p| p.2).collect();
    d.sort_by(f64::total_cmp);
    let offset = d[d.len() / 2];
    if d.iter()
        .filter(|x| (**x - offset).abs() < SUPPLIED_AGREE)
        .count()
        * 3
        < d.len() * 2
    {
        return false;
    }
    for (k, t, delta) in pairs {
        let at = t + offset;
        if (delta - offset).abs() < SUPPLIED_NEAR
            && !job
                .hints
                .pauses
                .get(job.clock.nearest(at))
                .copied()
                .unwrap_or(false)
        {
            let window = job
                .clock
                .entry_window(at - SUPPLIED_WINDOW, at + SUPPLIED_WINDOW);
            costs.entry[token_state(k)].push((window, SUPPLIED_PENALTY));
        }
    }
    true
}

/// Each word set by hand ([`crate::WordEdit::pin`]) holds the path: its
/// letters cost [`PINNED`] a frame outside its times, and on its frames
/// every state but its own and the word breaks either side of it costs as
/// much (a break may fall on its first or last frame, so two words set end
/// to end still fit).
pub(super) fn pinned(job: &Job, costs: &mut Costs) {
    let mut letters = vec![None; job.states()];
    let mut holds = vec![None; job.clock.frames];
    let mut any = false;
    for w in &job.tokens.words {
        let (Some(range), Some((a, b))) = (&w.tokens, job.pin(w)) else {
            continue;
        };
        let within = job.clock.outward(a, b);
        let own = states_of(range.clone());
        for slot in &mut letters[own.clone()] {
            *slot = Some((within.clone(), PINNED));
        }
        let around = own.start.saturating_sub(2)..(own.end + 2).min(job.states());
        for hold in &mut holds[within] {
            *hold = Some((around.clone(), PINNED));
        }
        any = true;
    }
    if any {
        costs.stay.push(StayCost::Outside(letters));
        costs.stay.push(StayCost::Held(holds));
    }
}

/// A word a recogniser heard costs to start outside where it heard it
/// ([`super::CtcSettings::window_penalty`]).
pub(super) fn heard_windows(job: &Job, costs: &mut Costs) {
    let penalty = job.settings.window_penalty;
    if penalty <= 0.0 {
        return;
    }
    for (k, w) in job.tokens.words.iter().enumerate() {
        if let (Some(range), Some(Some((a, b)))) = (&w.tokens, job.hints.sections.get(w.at.line)) {
            let word = &job.lyrics[w.at];
            if !word.backing && word.edit.pin.is_none() && job.heard_window(k).is_none() {
                costs.entry[token_state(range.start)]
                    .push((job.clock.entry_window(*a, *b), penalty));
            }
        }
        let (Some(range), Some((a, b))) = (&w.tokens, job.heard_window(k)) else {
            continue;
        };
        costs.entry[token_state(range.start)].push((job.clock.entry_window(a, b), penalty));
    }
}

/// How far before a precise synced line start, in seconds, the line's first
/// word may start without penalty.
const PRECISE_START_BEFORE: f64 = 0.30;

/// How far after a precise synced line start, in seconds, the line's first
/// word may start without penalty.
const PRECISE_START_AFTER: f64 = 0.35;

/// Soft log-probability penalty for a line's first word starting outside the
/// precise synced start window: strong enough to defeat swallowed/overlapping
/// weak syllables, soft enough that a high-confidence consonant attack wins.
const PRECISE_START_PENALTY: f32 = 15.0;

/// A line's words cost to start outside its window in `holds`, and its
/// letters (and the blanks between them) to be there
/// ([`super::CtcSettings::scaffold`]). When a held line also carries a
/// precise synced start, its opening word (`w.at.word == 0`, when spelt,
/// non-backing, and not pinned by hand) pays a soft entry cost outside
/// `[t - PRECISE_START_BEFORE, t + PRECISE_START_AFTER]`. Lines that open
/// with a backing vocal (e.g. `(Ooh) baby`) intentionally skip the prior:
/// the LRC line timestamp marks the backing vocal rather than the following
/// lead word, so pulling word 1 back to it would misplace the lead.
pub(super) fn scaffold(job: &Job, costs: &mut Costs, holds: &[Option<LineHold>]) {
    let penalty = job.settings.scaffold;
    if penalty <= 0.0 || holds.is_empty() {
        return;
    }
    let line_window = |l: usize| {
        let (from, to) = holds.get(l)?.as_ref()?.window;
        Some(job.clock.entry_window(from, to))
    };
    let per_frame = penalty * job.clock.frame_seconds as f32;
    let mut outside = vec![None; job.states()];
    for (l, tokens) in &job.lines {
        if let Some(within) = line_window(*l) {
            for c in &mut outside[states_of(tokens.clone())] {
                *c = Some((within.clone(), per_frame));
            }
        }
    }
    costs.stay.push(StayCost::Outside(outside));
    for w in &job.tokens.words {
        let Some(range) = &w.tokens else {
            continue;
        };
        let Some(hold) = holds.get(w.at.line).copied().flatten() else {
            continue;
        };
        let within = job.clock.entry_window(hold.window.0, hold.window.1);
        costs.entry[token_state(range.start)].push((within, penalty));
        if w.at.word == 0 {
            let word = &job.lyrics[w.at];
            if !word.backing && word.edit.pin.is_none() {
                if let Some(at) = hold.start {
                    let window = job
                        .clock
                        .entry_window(at - PRECISE_START_BEFORE, at + PRECISE_START_AFTER);
                    costs.entry[token_state(range.start)].push((window, PRECISE_START_PENALTY));
                }
            }
        }
    }
}

/// A line costs over a stretch where the glimpses heard no words
/// ([`super::CtcSettings::unheard`]).
pub(super) fn unheard(job: &Job, costs: &mut Costs) {
    if job.settings.unheard <= 0.0 || job.hints.glimpses.is_empty() {
        return;
    }
    let cost = job.settings.unheard * job.clock.frame_seconds as f32;
    costs.stay.push(StayCost::Marked {
        by_state: job.spanned(cost),
        frames: Some(crate::glimpses::unheard(&job.hints.glimpses, job.clock)),
    });
}

/// Each line's first word costs to start outside where the glimpses near
/// where `path` put it heard it start, within the part the transcript has
/// it in when it has it ([`super::CtcSettings::glimpse_penalty`]). Whether
/// any does.
pub(super) fn glimpsed(job: &Job, costs: &mut Costs, path: &Path) -> bool {
    let penalty = job.settings.glimpse_penalty;
    if penalty <= 0.0 || job.hints.glimpses.is_empty() {
        return false;
    }
    let spans = path.token_frames(job.tokens.ids.len());
    let mut first = vec![None; job.lyrics.lines.len()];
    for (l, tokens) in &job.lines {
        first[*l] = spans[tokens.start]
            .as_ref()
            .map(|r| job.clock.time(r.start));
    }
    let starts = crate::glimpses::line_starts(job.lyrics, &job.hints.glimpses, &first);
    let mut any = false;
    let firsts = job.tokens.words.iter().enumerate();
    for (k, w) in firsts.filter(|(_, w)| w.at.word == 0) {
        let (Some(range), Some(start)) = (&w.tokens, starts[w.at.line]) else {
            continue;
        };
        let (c, d) = job
            .heard_window(k)
            .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        let (a, b) = (start.from.max(c), start.to.min(d));
        if a < b {
            costs.entry[token_state(range.start)].push((job.clock.entry_window(a, b), penalty));
            any = true;
        }
    }
    any
}

/// The opening, from the first word to the first island `path` hears,
/// pulled together: every frame off the letters between costs
/// ([`super::CtcSettings::opening_pull`]). Whether there is one.
pub(super) fn opening(job: &Job, costs: &mut Costs, path: &Path) -> bool {
    if job.settings.opening_pull <= 0.0 {
        return false;
    }
    let Some((first, island)) = job.first_island(path) else {
        return false;
    };
    let ids = &job.tokens.ids;
    let sep = job.vocab.separator;
    let pull = job.settings.opening_pull * job.clock.frame_seconds as f32;
    let by_state = (0..job.states())
        .map(|s| {
            let inside = s > token_state(first) && s < token_state(island);
            let on_letter = token_at(s).is_some_and(|k| ids[k] != sep);
            if inside && !on_letter {
                pull
            } else {
                0.0
            }
        })
        .collect();
    costs.stay.push(StayCost::Marked {
        by_state,
        frames: None,
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_bad_stamp_does_not_remove_other_hints() {
        let stamps = [0., 1., 1., 98., 2., 3., f64::NAN, 4.];
        let ids: Vec<_> = ordered_hints(
            stamps
                .into_iter()
                .enumerate()
                .map(|(i, t)| (i, t, 0.))
                .collect(),
        )
        .into_iter()
        .map(|p| p.0)
        .collect();
        assert_eq!(ids, [0, 1, 4, 5, 7]);
    }
}
