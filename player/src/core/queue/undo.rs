//! The queue an undo or a redo asks the engine for ([`put_back`]): a queue
//! as the history kept it, laid over the queue as it plays now, so that
//! playback is never touched and what was to come is still to come.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;

/// The queue that puts `was` back (a queue as it was, the song heard then
/// at `was_at`) over `now` (the queue now, the song heard at `at`; none:
/// nothing is heard):
///
/// - Nothing heard now, or the song heard then still the one heard
///   (nothing played since): `was` as it was. The engine finds the song
///   heard in it and plays on.
/// - Else the songs before the one heard stay before it, as they are now
///   (played); a song that was played then and is no longer among them
///   (taken out since) comes back at its place among them. The song heard
///   stays, whether `was` holds it or not. Every other song of `was`
///   follows it, in `was`'s order: one that was to come then is to come
///   still, even if songs around it played since; where its place is now
///   behind the song heard, it goes right after it, so an undone removal
///   is heard, not skipped.
///
/// The songs are told apart by their paths: of a path there more than
/// once, each song now before the one heard is taken for the first of
/// `was`'s not yet taken, and the song heard for the one heard then if it
/// can be, else for the first that was to come then, else the first left.
/// A song now that `was` does not hold and that is not yet played goes
/// (that is the undo).
pub(crate) fn put_back(
    was: &[PathBuf],
    was_at: Option<usize>,
    now: &[PathBuf],
    at: Option<usize>,
) -> Vec<PathBuf> {
    let Some(at) = at.filter(|&at| at < now.len()) else {
        return was.to_vec();
    };
    // Each of `was`'s places by path, first first.
    let mut places: HashMap<&PathBuf, VecDeque<usize>> = HashMap::new();
    for (i, path) in was.iter().enumerate() {
        places.entry(path).or_default().push_back(i);
    }
    // The row now of each of `was`'s songs played now (before the one heard).
    let mut played = vec![None; was.len()];
    for (k, path) in now[..at].iter().enumerate() {
        if let Some(i) = places.get_mut(path).and_then(VecDeque::pop_front) {
            played[i] = Some(k);
        }
    }
    let heard = places.get_mut(&now[at]).and_then(|left| {
        let then = left.iter().position(|&i| Some(i) == was_at);
        let to_come = || left.iter().position(|&i| was_at.is_none_or(|w| i > w));
        left.remove(then.or_else(to_come).unwrap_or(0))
    });
    if heard.is_some() && heard == was_at {
        return was.to_vec();
    }
    // Played then: before the song heard then (and before the one heard
    // now, where `was` holds it).
    let played_then = |i: usize| was_at.is_some_and(|w| i <= w) && heard.is_none_or(|h| i < h);
    // What goes before the songs played now, what after each of them, what
    // after the song heard.
    let mut front = Vec::new();
    let mut after: Vec<Vec<usize>> = vec![Vec::new(); at];
    let mut to_come = Vec::new();
    // The row now of the last of `was`'s songs played now, so far.
    let mut last = None;
    for (i, &row) in played.iter().enumerate() {
        if row.is_some() {
            last = row;
        } else if Some(i) == heard {
            // The song heard: in its place below.
            continue;
        } else if played_then(i) {
            match last {
                Some(k) => after[k].push(i),
                None => front.push(i),
            }
        } else {
            to_come.push(i);
        }
    }
    let song = |&i: &usize| was[i].clone();
    let mut list: Vec<PathBuf> = front.iter().map(song).collect();
    for (k, path) in now[..at].iter().enumerate() {
        list.push(path.clone());
        list.extend(after[k].iter().map(song));
    }
    list.push(now[at].clone());
    list.extend(to_come.iter().map(song));
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The songs named by the letters of `songs`.
    fn q(songs: &str) -> Vec<PathBuf> {
        songs
            .chars()
            .map(|c| PathBuf::from(format!("/m/{c}.flac")))
            .collect()
    }

    /// `put_back` of the queue `was` (the song heard then at `was_at`) over
    /// `now` (the one heard at `at`), as letters.
    fn back(was: &str, was_at: Option<usize>, now: &str, at: Option<usize>) -> String {
        put_back(&q(was), was_at, &q(now), at)
            .iter()
            .map(|p| {
                let name = p.file_stem().unwrap().to_string_lossy();
                name.chars().next().unwrap()
            })
            .collect()
    }

    /// Nothing heard now (or the queue empty): the queue as it was.
    #[test]
    fn nothing_heard_puts_the_queue_back_as_it_was() {
        assert_eq!(back("abcd", Some(1), "abd", None), "abcd");
        assert_eq!(back("abcd", None, "", None), "abcd");
        assert_eq!(back("", None, "", None), "");
        assert_eq!(back("", Some(0), "ab", None), "");
        // A row heard past the queue's end is none heard.
        assert_eq!(back("abc", Some(0), "ab", Some(5)), "abc");
    }

    /// The song heard then still heard: the queue as it was, the song
    /// heard where it was (a song taken out back, moves undone, songs
    /// enqueued gone), even the song heard moved since.
    #[test]
    fn nothing_played_since_puts_the_queue_back_as_it_was() {
        assert_eq!(back("abcde", Some(1), "abce", Some(1)), "abcde");
        assert_eq!(back("abcd", Some(1), "abdc", Some(1)), "abcd");
        assert_eq!(back("abc", Some(1), "abcxy", Some(1)), "abc");
        assert_eq!(back("abc", Some(1), "acb", Some(2)), "abc");
        assert_eq!(back("abc", Some(1), "bac", Some(0)), "abc");
        // A played song taken out comes back before the one heard.
        assert_eq!(back("abc", Some(1), "bc", Some(0)), "abc");
    }

    /// A song taken out, songs played since past where it was: it comes
    /// back right after the song heard, to be heard; songs still to come
    /// stay after it, in their order.
    #[test]
    fn a_song_to_come_whose_place_was_played_comes_right_after_the_one_heard() {
        // e taken out while b played; d then f played since.
        assert_eq!(back("abdef", Some(1), "abdf", Some(3)), "abdfe");
        assert_eq!(back("abdefg", Some(1), "abdfg", Some(3)), "abdfeg");
        // Its place still to come: where it was.
        assert_eq!(back("abcdef", Some(1), "abcdf", Some(2)), "abcdef");
    }

    /// A song played since stays before the one heard, wherever it was to
    /// come (moved up and played); songs played then and played still stay
    /// as they are now.
    #[test]
    fn songs_played_since_stay_before_the_one_heard() {
        // e moved above d while b played, then e and d played: d heard.
        assert_eq!(back("abde", Some(1), "abed", Some(3)), "abed");
        // The played songs moved among themselves: as they are now.
        assert_eq!(back("abcd", Some(1), "bacd", Some(2)), "bacd");
    }

    /// A song played then and taken out since comes back among the played
    /// songs, after the one it followed then (first, if none).
    #[test]
    fn a_played_song_taken_out_comes_back_where_it_was() {
        assert_eq!(back("abcd", Some(2), "bcd", Some(2)), "abcd");
        assert_eq!(back("abcde", Some(3), "abde", Some(3)), "abcde");
    }

    /// The song heard now not in the queue as it was (enqueued since,
    /// another queue played in its place): it stays heard; the songs played
    /// then before it, those to come after it.
    #[test]
    fn the_song_heard_stays_when_the_old_queue_lacks_it() {
        // z enqueued, then played to: undone, it plays on.
        assert_eq!(back("abc", Some(1), "abcz", Some(3)), "abcz");
        // Another queue in place of b's (x then y played): the played ones
        // first, the old ones to come after y.
        assert_eq!(back("abc", Some(1), "xyz", Some(1)), "abxyc");
        // Nothing heard then: all of it to come.
        assert_eq!(back("abc", None, "xyz", Some(1)), "xyabc");
        // Nothing then: only what is played and heard.
        assert_eq!(back("", None, "xyz", Some(1)), "xy");
    }

    /// Songs there more than once are told apart by their order: the
    /// copies played stay played, a copy taken out comes back as one.
    #[test]
    fn copies_of_a_song_are_told_apart() {
        // The second x heard, a (between them) taken out meanwhile: a after.
        assert_eq!(back("xax", Some(0), "xx", Some(1)), "xxa");
        // A copy to come taken out while the first plays: back.
        assert_eq!(back("xbx", Some(0), "xb", Some(0)), "xbx");
        // A copy played taken out, the other heard since.
        assert_eq!(back("xpx", Some(1), "px", Some(1)), "xpx");
        // The same song all along.
        assert_eq!(back("xxx", Some(1), "xx", Some(1)), "xxx");
    }
}
