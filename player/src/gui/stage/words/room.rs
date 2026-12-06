//! Room for the words' pills ([`make_room`]): where on the song's time each
//! word's pill starts, and where the lane runs faster for them. The song is
//! cut into sections at its breaks ([`SECTION_BREAK`]), and each section's
//! words are laid one after another in the order they start, whichever
//! line each is in (so the last word of a line and the first of the next
//! share the room between them like any two neighbours). A word sung too
//! short for its smallest pill at the lane's usual speed borrows time from
//! its neighbours, as little as it can: its pill starts a little earlier,
//! the next ones a little later, none more than [`SHIFT_MOST`] from when it
//! is sung. Only a run of words that cannot fit so runs faster, all
//! through at the one speed it needs, never more than [`FASTEST`] times
//! the usual (runs close together joined into one): a run denser than
//! that keeps that speed and its pills start as near their singing as they
//! then can. A song dense all through is one such run, at one steady
//! speed; a slow song's fast verse runs faster alone. So the lane never
//! runs faster than
//! [`FASTEST`] times its usual speed, and every pill fits before the next
//! one starts, in the order they are sung, whatever the song. Laid once
//! with the song's layout, never changed as it plays.

use std::ops::Range;

use crate::core::singing::SECTION_BREAK;

/// The furthest a pill starts from when its word is sung (seconds), either
/// way, wherever the lane is fast enough for that. A one-letter word at the
/// aligner's shortest right before the next word needs a circle's room,
/// about 0.19 s at the usual speed in any 16:9 window, so ~0.09 s each way
/// when it and the next share the shift: this covers that; and a pill this
/// far off its singing is still within the ~125 ms a picture may lag or
/// lead what is heard before it reads as late or early, and shorter than a
/// syllable at a fast rap's ten a second.
pub(super) const SHIFT_MOST: f64 = 0.1;
/// The fastest the lane ever runs, times its usual speed: any faster and
/// the words go by too fast to read.
pub(super) const FASTEST: f64 = 2.0;
/// How much more room than its least a word is given, a share of it, so
/// that rounding never leaves its pill a hair too long.
pub(super) const ROOM_SLACK: f64 = 1e-4;
/// How many halvings find the speed a run needs.
const HALVINGS: usize = 48;
/// Two faster stretches nearer than this (seconds) run as one, at the
/// faster's speed: the lane never slows down for a moment between them.
const JOIN: f64 = 1.0;

/// A stretch the lane runs faster through: from, to (seconds into the
/// song), the least speed (pixels a second).
type Stretch = (f64, f64, f64);

/// Where each word's pill starts (seconds into the song, the words' own
/// order) and the stretches the lane runs faster through:
/// [`super::LaneMap::new`]'s.
#[derive(Debug, PartialEq)]
pub(super) struct Room {
    pub starts: Vec<f64>,
    pub stretches: Vec<Stretch>,
}

/// Room for `words` (each when it is sung and the pixels its smallest pill
/// and the gap after it need, in the order they start) on a lane at `base`
/// pixels a second ([`Room`]): each section's starts moved as little as
/// they can (the largest move the least it can be) so each pill fits
/// before the next word's ([`lay`]). A section whose first pill
/// would start before the last one of the section before it has room is
/// laid together with that one.
pub(super) fn make_room(words: &[(f64, f32)], base: f32) -> Room {
    let base = f64::from(base);
    let mut starts: Vec<f64> = words.iter().map(|w| w.0).collect();
    // Each section laid: its words, its faster stretches.
    let mut laid: Vec<(Range<usize>, Vec<Stretch>)> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let mut j = i + 1;
        while j < words.len() && words[j].0 - words[j - 1].0 < SECTION_BREAK {
            j += 1;
        }
        let mut words_of = i..j;
        let mut fitted = lay(&words[words_of.clone()], base);
        // The section before's last pill must fit before this one's first.
        // (After its section the lane runs at least its usual speed.)
        while let Some((before, _)) = laid.last() {
            let last = before.end - 1;
            let room = (fitted.0[0] - starts[last]) * base;
            if room >= f64::from(words[last].1) * (1.0 + ROOM_SLACK) {
                break;
            }
            words_of = before.start..j;
            laid.pop();
            fitted = lay(&words[words_of.clone()], base);
        }
        starts[words_of.clone()].copy_from_slice(&fitted.0);
        laid.push((words_of, fitted.1));
        i = j;
    }
    let stretches = laid.iter().flat_map(|(_, s)| slack(s)).collect();
    Room { starts, stretches }
}

/// One section's `run` laid on a lane at `base`: its starts, and the
/// stretches the lane runs faster through. Each run of words moved
/// together more than [`SHIFT_MOST`] at `base` runs at the speed it needs
/// ([`fast_enough`]), stretches nearer than [`JOIN`] joined at the faster
/// one's speed; should a run then not fit before the next one, the whole
/// section runs at the speed it needs instead.
fn lay(run: &[(f64, f32)], base: f64) -> (Vec<f64>, Vec<Stretch>) {
    let (mut moved, pools) = fit(run, base);
    let mut stretches: Vec<Stretch> = Vec::new();
    for pool in pools {
        let most = (pool.clone())
            .map(|k| (moved[k] - run[k].0).abs())
            .fold(0.0, f64::max);
        if most <= SHIFT_MOST {
            continue;
        }
        let (v, fitted) = fast_enough(&run[pool.clone()], base);
        // Faster only from the first pill that does not fit at `base`
        // before the next to the last such pill's next: the words around
        // fit at `base` as they are.
        let need = |k: usize| f64::from(run[pool.start + k].1) * (1.0 + ROOM_SLACK) / base;
        let short = |&k: &usize| fitted[k + 1] - fitted[k] < need(k);
        let first = (0..fitted.len() - 1).find(short);
        let last = (0..fitted.len() - 1).rev().find(short);
        moved[pool].copy_from_slice(&fitted);
        let (Some(first), Some(last)) = (first, last) else {
            continue;
        };
        let (from, to) = (fitted[first], fitted[last + 1]);
        match stretches.last_mut() {
            Some(last) if from - last.1 < JOIN => *last = (last.0, to, last.2.max(v)),
            _ => stretches.push((from, to, v)),
        }
    }
    if stretches.is_empty() {
        return (moved, stretches);
    }
    let map = super::super::LaneMap::new(base as f32, &slack(&stretches));
    let fits = (1..run.len()).all(|k| {
        f64::from(map.span(moved[k - 1], moved[k])) >= f64::from(run[k - 1].1) * (1.0 - 1e-6)
    });
    if fits {
        return (moved, stretches);
    }
    let (v, moved) = fast_enough(run, base);
    let whole = vec![(moved[0], moved[moved.len() - 1], v)];
    (moved, whole)
}

/// `stretches` each a hair faster, so rounding never leaves a pill short.
fn slack(stretches: &[Stretch]) -> Vec<Stretch> {
    (stretches.iter())
        .map(|&(a, b, v)| (a, b, v * (1.0 + ROOM_SLACK)))
        .collect()
}

/// The least speed at least `base` at which `run`'s words fit with none
/// moved more than [`SHIFT_MOST`], up to [`FASTEST`] times `base`, and
/// their starts at it; at that most, if even it is not enough, their
/// starts as near their singing as they can then be.
fn fast_enough(run: &[(f64, f32)], base: f64) -> (f64, Vec<f64>) {
    let fits = |v: f64| {
        let (moved, _) = fit(run, v);
        let ok = (moved.iter().zip(run)).all(|(a, w)| (a - w.0).abs() <= SHIFT_MOST);
        ok.then_some(moved)
    };
    let most = base * FASTEST;
    let Some(mut best) = fits(most) else {
        return (most, fit(run, most).0);
    };
    let (mut lo, mut hi) = (base, most);
    for _ in 0..HALVINGS {
        let mid = 0.5 * (lo + hi);
        match fits(mid) {
            Some(moved) => (hi, best) = (mid, moved),
            None => lo = mid,
        }
    }
    (hi, best)
}

/// `run`'s starts moved as little as they can for each pill to fit at `v`
/// pixels a second before the next. Each word's start less the room all
/// before it in the run need is what must never fall from one word to the
/// next; where it does, the words around are pooled at the middle of their
/// highest and lowest (the largest move the least it can be), pooling on
/// back while a pool lies above the next.
fn fit(run: &[(f64, f32)], v: f64) -> (Vec<f64>, Vec<Range<usize>>) {
    let mut before = Vec::with_capacity(run.len());
    let mut sum = 0.0;
    for w in run {
        before.push(sum);
        sum += f64::from(w.1) * (1.0 + ROOM_SLACK) / v;
    }
    // Each pool: its words, its highest and lowest.
    let mut pools: Vec<(Range<usize>, f64, f64)> = Vec::new();
    let mid = |p: &(Range<usize>, f64, f64)| 0.5 * (p.1 + p.2);
    for (k, w) in run.iter().enumerate() {
        let c = w.0 - before[k];
        pools.push((k..k + 1, c, c));
        while let [.., prev, last] = &mut pools[..] {
            if mid(prev) <= mid(last) {
                break;
            }
            *prev = (
                prev.0.start..last.0.end,
                prev.1.max(last.1),
                prev.2.min(last.2),
            );
            pools.pop();
        }
    }
    let mut moved: Vec<f64> = run.iter().map(|w| w.0).collect();
    for pool in pools.iter().filter(|p| p.0.len() > 1) {
        let m = mid(pool);
        for k in pool.0.clone() {
            moved[k] = m + before[k];
        }
    }
    (moved, pools.into_iter().map(|p| p.0).collect())
}

#[cfg(test)]
mod tests;
