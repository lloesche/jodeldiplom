//! Where each track goes when the queue is given anew
//! ([`crate::Command::Arrange`]): the new queue and, for every index of
//! the old one, the index the same track has in it (none: it is gone).
//!
//! The rules, so that the track heard never stops:
//!
//! - **The track heard is found in the new list by its path.** A path can
//!   be in a queue more than once: the occurrence nearest its old index is
//!   it (of two as near, the earlier).
//! - **One the new list leaves out stays in the queue,** where its old
//!   index falls in the new list (clamped to its end): what follows it are
//!   the new list's tracks from there on. The queue is then the new list
//!   with it put back there, and is reported so.
//! - **The track after it keeps its place** when the new list has the same
//!   path right after the track heard (what is decoded or prepared for it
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

/// The queue `old` given as `new`, the track at `current` heard (the
/// module's rules), and `after` the index of the one decoded or prepared to
/// follow it (its successor when nothing is).
pub(super) fn arrange(
    old: &[PathBuf],
    mut new: Vec<PathBuf>,
    current: Option<usize>,
    after: Option<usize>,
) -> Arrangement {
    let mut map = vec![None; old.len()];
    let place = current.filter(|&c| c < old.len()).map(|c| {
        let found = new
            .iter()
            .enumerate()
            .filter(|(_, p)| **p == old[c])
            .min_by_key(|(j, _)| j.abs_diff(c))
            .map(|(j, _)| j);
        let j = found.unwrap_or_else(|| {
            let at = c.min(new.len());
            new.insert(at, old[c].clone());
            at
        });
        (c, j)
    });
    let mut taken = vec![false; new.len()];
    if let Some((c, j)) = place {
        map[c] = Some(j);
        taken[j] = true;
        let after = after.unwrap_or(c + 1);
        if after != c && after < old.len() && new.get(j + 1) == Some(&old[after]) {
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

/// The queue `queue` given as `paths` while track `current` is heard, as
/// [`crate::Command::Arrange`] makes it: the queue the engine will report
/// and where the track heard is in it. A frontend that mirrors the queue
/// can show it at once, before the engine says so.
pub fn arranged(
    queue: &[PathBuf],
    paths: Vec<PathBuf>,
    current: Option<usize>,
) -> (Vec<PathBuf>, Option<usize>) {
    let a = arrange(queue, paths, current, None);
    let current = current.and_then(|c| a.to(c));
    (a.queue, current)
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
        let a = arrange(&paths(old), paths(new), current, None);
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
        let a = arrange(&old, paths("abbx"), Some(0), Some(1));
        assert_eq!(a.map, [Some(0), Some(1), Some(3), Some(2)]);
        // Decoded ahead past a track that failed (index 3 after 1).
        let a = arrange(&paths("abzc"), paths("acbz"), Some(0), Some(3));
        assert_eq!(a.to(3), Some(1));
    }

    #[test]
    fn arranged_says_the_queue_and_the_track_heard() {
        assert_eq!(
            arranged(&paths("abcd"), paths("dca"), Some(1)),
            (paths("dbca"), Some(1))
        );
        assert_eq!(
            arranged(&paths("abc"), paths("cab"), Some(0)),
            (paths("cab"), Some(1))
        );
        assert_eq!(
            arranged(&paths("abc"), paths("cab"), None),
            (paths("cab"), None)
        );
    }
}
