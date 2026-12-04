//! Where each track goes when the queue is given anew
//! ([`crate::Command::Arrange`]): the new queue and, for every index of
//! the old one, the index the same track has in it (none: it is gone).
//!
//! The rules, so that what is heard never stops and no track the engine
//! plays is left with an index that names another:
//!
//! - **The track heard is found in the new list by its path.** A path can
//!   be in a queue more than once: the occurrence nearest its old index is
//!   it (of two as near, the earlier).
//! - **The track heard, left out of the new list, stays in the queue,**
//!   where its old index falls in the new list (clamped to its end): what
//!   follows it are the new list's tracks from there on. The queue is then
//!   the new list with it put back there, and is reported so.
//! - **A track that will be heard after it whatever the list says** (a
//!   transition's next track once it is handed over to, or being handed
//!   over to) always goes right after the track before it: taken from where
//!   the list has it (the occurrence nearest its old index), or put back
//!   there when the list leaves it out. The queue then says what plays.
//! - **The track after the one heard keeps its place** when the new list
//!   has the same path right after it (what is decoded or prepared for it
//!   stays good).
//! - **Every other track** is matched by path, in order: the first of a
//!   path left in the old queue to the first of it left in the new list.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

/// A queue given anew, as the engine takes it.
pub(super) struct Arrangement {
    /// The queue from now on.
    pub(super) queue: Vec<PathBuf>,
    /// Each old index's new one (`None`: that track is gone).
    pub(super) map: Vec<Option<usize>>,
}

impl Arrangement {
    /// The new index of the track at old index `index`.
    pub(super) fn to(&self, index: usize) -> Option<usize> {
        self.map.get(index).copied().flatten()
    }
}

/// The queue `old` given as `new` (the module's rules): `pinned` the old
/// indices of the tracks kept whatever the list says, the track heard
/// first, then those committed to follow it, in the order they are heard;
/// `after` the index of the one decoded or prepared to follow the track
/// heard (its successor when nothing is).
pub(super) fn arrange(
    old: &[PathBuf],
    mut new: Vec<PathBuf>,
    pinned: &[usize],
    after: Option<usize>,
) -> Arrangement {
    let mut map: Vec<Option<usize>> = vec![None; old.len()];
    // The old index of the track pinned last (its new one is in `map`).
    let mut before: Option<usize> = None;
    for &c in pinned.iter().filter(|&&c| c < old.len()) {
        if map[c].is_some() {
            continue;
        }
        let found = new
            .iter()
            .enumerate()
            .filter(|(j, p)| **p == old[c] && !map.contains(&Some(*j)))
            .min_by_key(|(j, _)| j.abs_diff(c))
            .map(|(j, _)| j);
        let placed_before = |map: &[Option<usize>]| before.and_then(|b| map[b]);
        let at = match (placed_before(&map), found) {
            // The track heard: where it is.
            (None, Some(j)) => j,
            // One committed to follow, there already.
            (Some(b), Some(j)) if j == b + 1 => j,
            (_, found) => {
                // Elsewhere: taken from there, and put right after the
                // track before it (the heard one, left out: where its old
                // index falls).
                if let Some(j) = found {
                    new.remove(j);
                    for k in map.iter_mut().flatten().filter(|k| **k > j) {
                        *k -= 1;
                    }
                }
                let at = placed_before(&map).map_or(c.min(new.len()), |b| b + 1);
                new.insert(at, old[c].clone());
                for k in map.iter_mut().flatten().filter(|k| **k >= at) {
                    *k += 1;
                }
                at
            }
        };
        map[c] = Some(at);
        before = Some(c);
    }
    let mut taken = vec![false; new.len()];
    for &j in map.iter().flatten() {
        taken[j] = true;
    }
    if let Some(&heard) = pinned.first().filter(|&&c| c < old.len()) {
        let j = map[heard].expect("placed");
        let after = after.unwrap_or(heard + 1);
        let free = taken.get(j + 1) == Some(&false);
        if after < old.len() && map[after].is_none() && free && new[j + 1] == old[after] {
            map[after] = Some(j + 1);
            taken[j + 1] = true;
        }
    }
    let mut free: HashMap<&Path, VecDeque<usize>> = HashMap::new();
    for (j, path) in new.iter().enumerate().filter(|(j, _)| !taken[*j]) {
        free.entry(path.as_path()).or_default().push_back(j);
    }
    for (i, path) in old.iter().enumerate() {
        if map[i].is_none() {
            map[i] = free.get_mut(path.as_path()).and_then(VecDeque::pop_front);
        }
    }
    Arrangement { queue: new, map }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths(names: &str) -> Vec<PathBuf> {
        names
            .chars()
            .map(|c| PathBuf::from(c.to_string()))
            .collect()
    }

    fn names(queue: &[PathBuf]) -> String {
        queue.iter().map(|p| p.to_string_lossy()).collect()
    }

    /// The new queue (as letters) and the old indices' new ones.
    fn run(old: &str, new: &str, current: Option<usize>) -> (String, Vec<Option<usize>>) {
        let a = arrange(&paths(old), paths(new), current.as_slice(), None);
        (names(&a.queue), a.map)
    }

    #[test]
    fn the_same_order_maps_every_track_to_itself() {
        let (queue, map) = run("abcd", "abcd", Some(1));
        assert_eq!(queue, "abcd");
        assert_eq!(map, [Some(0), Some(1), Some(2), Some(3)]);
    }

    #[test]
    fn tracks_follow_their_paths() {
        let (queue, map) = run("abcd", "dcab", Some(0));
        assert_eq!(queue, "dcab");
        assert_eq!(map, [Some(2), Some(3), Some(1), Some(0)]);
        // Gone, and new ones that were never there.
        let (queue, map) = run("abcd", "axd", Some(0));
        assert_eq!(queue, "axd");
        assert_eq!(map, [Some(0), None, None, Some(2)]);
    }

    #[test]
    fn the_track_heard_left_out_stays_where_its_index_falls() {
        assert_eq!(run("abcd", "dca", Some(1)).0, "dbca");
        assert_eq!(run("abcd", "d", Some(2)).0, "dc");
        assert_eq!(
            run("abc", "", Some(1)),
            ("b".into(), vec![None, Some(0), None])
        );
        // Nothing heard: the new list as it is.
        assert_eq!(run("abc", "", None), (String::new(), vec![None; 3]));
    }

    #[test]
    fn of_repeated_paths_the_nearest_is_the_track_heard() {
        // The second "a" heard (index 2): it is the one at 3 now, nearer
        // than the one at 0.
        let (queue, map) = run("abac", "abca", Some(2));
        assert_eq!(queue, "abca");
        assert_eq!(map, [Some(0), Some(1), Some(3), Some(2)]);
        // Of two as near, the earlier.
        let (_, map) = run("xay", "aya", Some(1));
        assert_eq!(map[1], Some(0));
        // The others of its path, in order.
        let (_, map) = run("abaca", "aaabc", Some(2));
        assert_eq!(map, [Some(0), Some(3), Some(2), Some(4), Some(1)]);
    }

    #[test]
    fn the_track_after_keeps_its_place_when_its_path_is_still_next() {
        // "b" twice: the one after the track heard (index 1) is the one
        // right after it again, the other the later one.
        let old = paths("abxb");
        let a = arrange(&old, paths("abbx"), &[0], Some(1));
        assert_eq!(a.map, [Some(0), Some(1), Some(3), Some(2)]);
        // Decoded ahead past a track that failed (index 3 after 1).
        let a = arrange(&paths("abzc"), paths("acbz"), &[0], Some(3));
        assert_eq!(a.to(3), Some(1));
    }

    #[test]
    fn a_track_committed_to_follow_is_kept_after_the_one_before_it() {
        let pinned = |old: &str, new: &str, pinned: &[usize]| {
            let a = arrange(&paths(old), paths(new), pinned, None);
            (names(&a.queue), a.map)
        };
        // "a" heard, "b" committed to follow it, both left out.
        assert_eq!(
            pinned("abc", "c", &[0, 1]),
            ("abc".into(), vec![Some(0), Some(1), Some(2)])
        );
        // In the list elsewhere: taken from there, right after "a".
        assert_eq!(
            pinned("abc", "bca", &[0, 1]),
            ("cab".into(), vec![Some(1), Some(2), Some(0)])
        );
        // There already: left where it is.
        assert_eq!(pinned("abc", "cab", &[0, 1]).0, "cab");
        // Left out after the heard one that is left out too.
        assert_eq!(pinned("abcd", "d", &[1, 2]).0, "dbc");
        // Not the heard one's place: "b" taken by the one committed.
        assert_eq!(pinned("abb", "ab", &[0, 2]).1, [Some(0), None, Some(1)]);
    }
}
