//! Room for tiny words ([`make_room`]): where on the song's time each
//! word's pill starts, and where the lane must run faster for them. A word
//! sung too short for its smallest pill at the lane's usual speed (the
//! aligner's shortest, a "I" of 20 ms with the next word right after it)
//! borrows the time from its neighbours in its line, as little as it can:
//! its pill starts a little earlier, the next ones a little later, none
//! more than [`SHIFT_MOST`] from when it is sung. Only a run of words that
//! cannot fit so makes the lane run faster, all through the run at the one
//! speed the run needs. Laid once with the song's layout, never changed as
//! it plays.

use std::ops::Range;

/// The furthest a pill starts from when its word is sung (seconds), either
/// way. A one-letter word at the aligner's shortest right before the next
/// word needs a circle's room, about 0.19 s at the usual speed in any 16:9
/// window, so ~0.09 s each way when it and the next share the shift: this
/// covers that; and a pill this far off its singing is still within the
/// ~125 ms a picture may lag or lead what is heard before it reads as late
/// or early, and shorter than a syllable at a fast rap's ten a second.
pub(super) const SHIFT_MOST: f64 = 0.1;
/// How much more room than its least a word is given, a share of it, so
/// that rounding never leaves its pill a hair too long.
pub(super) const ROOM_SLACK: f64 = 1e-4;
/// How many halvings find the speed a run needs.
const HALVINGS: usize = 48;

/// Where each word's pill starts (seconds into the song, the words' own
/// order) and the stretches the lane runs faster through (from, to, the
/// least speed in pixels a second): [`super::LaneMap::new`]'s.
#[derive(Debug, PartialEq)]
pub(super) struct Room {
    pub starts: Vec<f64>,
    pub stretches: Vec<(f64, f64, f64)>,
}

/// Room for `words` (each its line, when it is sung and the pixels its
/// smallest pill and the gap after it need, in the order they are sung) on
/// a lane at `base` pixels a second ([`Room`]). Within a line, the words'
/// starts are moved as little as they can (the largest move in each run of
/// words moved together the least it can be) so each pill fits at `base`
/// before the next word's; a run that would move a pill more than
/// [`SHIFT_MOST`] gets the least speed at which none moves more, all
/// through it. Wherever a pill still does not fit before the next start
/// (two lines' words in between each other), the lane runs as fast as that
/// pill needs from its start to the next's.
pub(super) fn make_room(words: &[(usize, f64, f32)], base: f32) -> Room {
    let base = f64::from(base);
    let mut starts: Vec<f64> = words.iter().map(|w| w.1).collect();
    let mut stretches = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let mut j = i + 1;
        while j < words.len() && words[j].0 == words[i].0 {
            j += 1;
        }
        let run = &words[i..j];
        let (moved, pools) = fit(run, base);
        starts[i..j].copy_from_slice(&moved);
        for pool in pools {
            let most = (pool.clone())
                .map(|k| (moved[k] - run[k].1).abs())
                .fold(0.0, f64::max);
            if most <= SHIFT_MOST {
                continue;
            }
            let (v, fitted) = fast_enough(&run[pool.clone()], base);
            let (first, last) = (fitted[0], fitted[fitted.len() - 1]);
            starts[i + pool.start..i + pool.end].copy_from_slice(&fitted);
            stretches.push((first, last, v * (1.0 + ROOM_SLACK)));
        }
        i = j;
    }
    // Every pill against the next one to start, whichever its line.
    let mut order: Vec<usize> = (0..words.len()).collect();
    order.sort_by(|&a, &b| starts[a].total_cmp(&starts[b]));
    for k in order.windows(2) {
        let (from, to) = (starts[k[0]], starts[k[1]]);
        if to > from {
            let need = f64::from(words[k[0]].2) / (to - from);
            if need > base {
                stretches.push((from, to, need * (1.0 + ROOM_SLACK)));
            }
        }
    }
    Room { starts, stretches }
}

/// The least speed (at least `base`) at which `run`'s words fit with none
/// moved more than [`SHIFT_MOST`], and their starts at it.
fn fast_enough(run: &[(usize, f64, f32)], base: f64) -> (f64, Vec<f64>) {
    let fits = |v: f64| {
        let (moved, _) = fit(run, v);
        let ok = (moved.iter().zip(run)).all(|(a, w)| (a - w.1).abs() <= SHIFT_MOST);
        ok.then_some(moved)
    };
    let (mut lo, mut hi) = (base, base * 2.0);
    let mut best = loop {
        match fits(hi) {
            Some(moved) => break moved,
            None => (lo, hi) = (hi, hi * 2.0),
        }
    };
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
/// pixels a second before the next, and the runs of words moved together.
/// Each word's start less the room all before it in the run need is what
/// must never fall from one word to the next; where it does, the words
/// around are pooled at the middle of their highest and lowest (the
/// largest move the least it can be), pooling on back while a pool lies
/// above the next.
fn fit(run: &[(usize, f64, f32)], v: f64) -> (Vec<f64>, Vec<Range<usize>>) {
    let mut before = Vec::with_capacity(run.len());
    let mut sum = 0.0;
    for w in run {
        before.push(sum);
        sum += f64::from(w.2) * (1.0 + ROOM_SLACK) / v;
    }
    // Each pool: its words, its highest and lowest.
    let mut pools: Vec<(Range<usize>, f64, f64)> = Vec::new();
    let mid = |p: &(Range<usize>, f64, f64)| 0.5 * (p.1 + p.2);
    for (k, w) in run.iter().enumerate() {
        let c = w.1 - before[k];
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
    let mut moved: Vec<f64> = run.iter().map(|w| w.1).collect();
    for pool in pools.iter().filter(|p| p.0.len() > 1) {
        let m = mid(pool);
        for k in pool.0.clone() {
            moved[k] = run[k].1 + (m - (run[k].1 - before[k]));
        }
    }
    (moved, pools.into_iter().map(|p| p.0).collect())
}

#[cfg(test)]
mod tests {
    use super::{make_room, SHIFT_MOST};

    /// The usual speed, a window 1600 across (pixels a second).
    const BASE: f32 = 278.0;
    /// A circle's room and a short word's (pixels).
    const CIRCLE: f32 = 54.0;
    const SHORT: f32 = 70.0;

    /// Whether each of `words`' pills fits before the next to start at the
    /// speeds `room` gives (each pair at the least of its stretches over it,
    /// or the usual speed).
    fn fits(words: &[(usize, f64, f32)], room: &super::Room) -> bool {
        let map = crate::gui::stage::LaneMap::new(BASE, &room.stretches);
        let mut order: Vec<usize> = (0..words.len()).collect();
        order.sort_by(|&a, &b| room.starts[a].total_cmp(&room.starts[b]));
        order.windows(2).all(|k| {
            let (a, b) = (room.starts[k[0]], room.starts[k[1]]);
            f64::from(map.span(a, b)) >= f64::from(words[k[0]].2) - 1e-3
        })
    }

    /// A line shaped like a real one: words 0.35 s long, 0.15 s apart, and
    /// a one-letter word at the aligner's shortest (20 ms) with the next
    /// word right after it.
    fn tiny_line() -> Vec<(usize, f64, f32)> {
        let mut words = Vec::new();
        let mut t = 1.0;
        for k in 0..8 {
            words.push((0, t, SHORT));
            t += 0.5;
            if k == 3 {
                words.push((0, t, CIRCLE));
                t += 0.02;
            }
        }
        words
    }

    /// The tiny word borrows time from its neighbours: the lane keeps its
    /// usual speed, every pill fits, none moves more than [`SHIFT_MOST`].
    #[test]
    fn a_tiny_word_gets_room_at_the_usual_speed() {
        let words = tiny_line();
        let room = make_room(&words, BASE);
        assert!(room.stretches.is_empty(), "{:?}", room.stretches);
        assert!(fits(&words, &room));
        let most = (room.starts.iter().zip(&words))
            .map(|(a, w)| (a - w.1).abs())
            .fold(0.0, f64::max);
        assert!(most > 0.0 && most <= SHIFT_MOST, "{most}");
        // Only the tiny word and the one after it move.
        for (k, (a, w)) in room.starts.iter().zip(&words).enumerate() {
            assert!(k == 4 || k == 5 || *a == w.1, "{k}: {a} for {}", w.1);
        }
    }

    /// A run of words too dense to fit within [`SHIFT_MOST`] runs faster,
    /// all through at the one speed the run needs: no faster than its
    /// densest pair alone would, every pill fitting.
    #[test]
    fn a_dense_run_speeds_up_by_its_need() {
        let words: Vec<_> = (0..10)
            .map(|k| (0, 1.0 + 0.12 * f64::from(k), SHORT))
            .collect();
        let room = make_room(&words, BASE);
        assert!(fits(&words, &room));
        let run = (room.stretches.iter()).map(|s| s.2).fold(0.0, f64::max);
        let per_pair = f64::from(SHORT) / 0.12;
        assert!(
            run > f64::from(BASE) && run <= per_pair,
            "{run} for {per_pair}"
        );
        for (a, w) in room.starts.iter().zip(&words) {
            assert!((a - w.1).abs() <= SHIFT_MOST + 1e-9);
        }
    }

    /// Words that fit already stay where they are sung, the lane at its
    /// usual speed.
    #[test]
    fn words_that_fit_are_unchanged() {
        let words: Vec<_> = (0..10)
            .map(|k: u32| (k as usize / 4, 1.0 + 0.5 * f64::from(k), SHORT))
            .collect();
        let room = make_room(&words, BASE);
        assert!(room.stretches.is_empty());
        assert!(room.starts.iter().zip(&words).all(|(a, w)| *a == w.1));
    }
}
