//! The queue an undo or a redo asks the engine for ([`put_back`]): a queue
//! as the history kept it, laid over the queue as it plays now, so that
//! playback is never touched and what was to come is still to come.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;

/// A queue and the row heard in it (none: nothing heard).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Order<'a> {
    /// The songs.
    pub songs: &'a [PathBuf],
    /// The row heard.
    pub heard: Option<usize>,
}

/// Each song's rows by its path, first first, as they are taken.
struct Places<'a>(HashMap<&'a PathBuf, VecDeque<usize>>);

impl<'a> Places<'a> {
    fn of(songs: &'a [PathBuf]) -> Places<'a> {
        let mut places: HashMap<&PathBuf, VecDeque<usize>> = HashMap::new();
        for (i, path) in songs.iter().enumerate() {
            places.entry(path).or_default().push_back(i);
        }
        Places(places)
    }

    /// A row of `path` not yet taken, taken: the first `like` says, else
    /// the first.
    fn take(&mut self, path: &PathBuf, like: impl Fn(usize) -> bool) -> Option<usize> {
        let left = self.0.get_mut(path)?;
        let at = left.iter().position(|&i| like(i)).unwrap_or(0);
        left.remove(at)
    }
}

/// The queue that puts `was` back over `now`, `from` being the step's other
/// end (the queue as the step left it, when undoing; as it found it, when
/// redoing); and the row heard in it.
///
/// - Nothing heard now: `was` as it was.
/// - Else the songs played since the step (those before the song heard now
///   that were not before the song heard in `from`, and that song itself
///   once another is heard) stay just before the song heard, as they are
///   now. The song heard stays, whether `was` holds it or not. `was`'s
///   songs up to its song heard come before them (played then), its others
///   after the song heard (to come, in its order), but for those played
///   since. A song that was to come is so to come still: where its place
///   has been played since, it goes right after the song heard, so an
///   undone removal is heard, not skipped. A song before the song heard in
///   `from` that `was` does not hold goes: it was the step's (the folder
///   played in place of the queue, before the file it was played from).
/// - Nothing played since and the song heard where `was` heard it: `was`
///   as it was.
///
/// Songs are told apart by their paths; of a path there more than once,
/// the songs played since are taken for `was`'s from its song heard on
/// first, and the song heard for `was`'s song heard while it is still the
/// one heard then, else for one to come.
pub(crate) fn put_back(was: Order, from: Order, now: Order) -> (Vec<PathBuf>, Option<usize>) {
    let Some(at) = now.heard.filter(|&at| at < now.songs.len()) else {
        return (was.songs.to_vec(), None);
    };
    let p = &now.songs[at];
    // The songs played since: before the song heard now, but for those
    // before the song heard in `from`; that one too, once another is heard
    // (unless the step itself went from it to the song heard now: a queue
    // played in place of another, redone).
    let heard_then = from.heard.and_then(|h| from.songs.get(h));
    let was_heard = was.heard.and_then(|w| was.songs.get(w));
    let stepped_to = heard_then != was_heard && was_heard == Some(p);
    let end = from.heard.map_or(0, |h| h + usize::from(stepped_to));
    let mut before = Places::of(&from.songs[..end.min(from.songs.len())]);
    let mut moved_on = false;
    let mut since = Vec::new();
    for path in &now.songs[..at] {
        if before.take(path, |_| true).is_some() {
            continue;
        }
        if !moved_on && Some(path) == heard_then {
            moved_on = true;
        }
        since.push(path);
    }
    // Those of `was`'s songs, then the song heard.
    let mut places = Places::of(was.songs);
    let mut taken = vec![false; was.songs.len()];
    let from_heard = |i: usize| was.heard.is_none_or(|w| i >= w);
    for path in &since {
        if let Some(i) = places.take(path, from_heard) {
            taken[i] = true;
        }
    }
    let heard = match was.heard {
        Some(w) if !moved_on && was.songs.get(w) == Some(p) && !taken[w] => {
            places.take(p, |i| i == w)
        }
        _ => places.take(p, |i| was.heard.is_none_or(|w| i > w)),
    };
    if since.is_empty() && heard.is_some() && heard == was.heard {
        return (was.songs.to_vec(), was.heard);
    }
    if let Some(h) = heard {
        taken[h] = true;
    }
    let played_then = |i: usize| was.heard.is_some_and(|w| i <= w);
    let taken = &taken;
    let left = |then: bool| {
        (was.songs.iter().enumerate())
            .filter(move |&(i, _)| !taken[i] && played_then(i) == then)
            .map(|(_, path)| path.clone())
    };
    let mut list: Vec<PathBuf> = left(true).collect();
    list.extend(since.into_iter().cloned());
    let row = list.len();
    list.push(p.clone());
    list.extend(left(false));
    (list, Some(row))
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

    /// As letters.
    fn letters(songs: &[PathBuf]) -> String {
        (songs.iter())
            .map(|p| {
                p.file_stem()
                    .unwrap()
                    .to_string_lossy()
                    .chars()
                    .next()
                    .unwrap()
            })
            .collect()
    }

    /// `put_back` of the queue `was` (its song heard at the row given),
    /// `from` the step's other end, over `now`, as letters; the row heard
    /// in it is the song heard now's.
    fn back(
        (was, was_at): (&str, Option<usize>),
        (from, from_at): (&str, Option<usize>),
        (now, at): (&str, Option<usize>),
    ) -> String {
        let (was, from, now) = (q(was), q(from), q(now));
        let order = |songs, heard| Order { songs, heard };
        let (list, row) = put_back(order(&was, was_at), order(&from, from_at), order(&now, at));
        match at.filter(|&at| at < now.len()) {
            Some(at) => assert_eq!(list[row.expect("a row heard")], now[at]),
            None => assert_eq!(row, None),
        }
        letters(&list)
    }

    /// Nothing heard now (or the queue empty): the queue as it was.
    #[test]
    fn nothing_heard_puts_the_queue_back_as_it_was() {
        assert_eq!(
            back(("abcd", Some(1)), ("abd", Some(1)), ("abd", None)),
            "abcd"
        );
        assert_eq!(back(("abcd", None), ("", None), ("", None)), "abcd");
        assert_eq!(back(("", None), ("ab", None), ("", None)), "");
        assert_eq!(back(("", Some(0)), ("ab", None), ("ab", None)), "");
        // A row heard past the queue's end is none heard.
        assert_eq!(
            back(("abc", Some(0)), ("ab", Some(0)), ("ab", Some(5))),
            "abc"
        );
    }

    /// Nothing played since: the queue as it was, the song heard where it
    /// was (a song taken out back, moves undone, songs enqueued gone), even
    /// the song heard moved by the step.
    #[test]
    fn nothing_played_since_puts_the_queue_back_as_it_was() {
        let same = |was: (&str, usize), now: (&str, usize)| {
            back(
                (was.0, Some(was.1)),
                (now.0, Some(now.1)),
                (now.0, Some(now.1)),
            )
        };
        assert_eq!(same(("abcde", 1), ("abce", 1)), "abcde");
        assert_eq!(same(("abcd", 1), ("abdc", 1)), "abcd");
        assert_eq!(same(("abc", 1), ("abcxy", 1)), "abc");
        assert_eq!(same(("abc", 1), ("acb", 2)), "abc");
        assert_eq!(same(("abc", 1), ("bac", 0)), "abc");
        // A played song taken out comes back before the one heard.
        assert_eq!(same(("abc", 1), ("bc", 0)), "abc");
        // The song heard taken out (the next heard at its row): back where
        // it was, the next playing on after it.
        assert_eq!(
            back(("abc", Some(1)), ("ac", Some(1)), ("ac", Some(1))),
            "abc"
        );
    }

    /// A song taken out, songs played since past where it was: it comes
    /// back right after the song heard, to be heard; songs still to come
    /// stay after it, in their order.
    #[test]
    fn a_song_to_come_whose_place_was_played_comes_right_after_the_one_heard() {
        // e taken out while b played; d then f played since.
        let b = Some(1);
        assert_eq!(back(("abdef", b), ("abdf", b), ("abdf", Some(3))), "abdfe");
        assert_eq!(
            back(("abdefg", b), ("abdfg", b), ("abdfg", Some(3))),
            "abdfeg"
        );
        // Its place still to come: where it was.
        assert_eq!(
            back(("abcdef", b), ("abcdf", b), ("abcdf", Some(2))),
            "abcdef"
        );
    }

    /// A song played since stays before the one heard, wherever it was to
    /// come (moved up and played); played songs moved by the step and
    /// played on from stay as they are now.
    #[test]
    fn songs_played_since_stay_before_the_one_heard() {
        // e moved above d while b played, then e and d played: d heard.
        let b = Some(1);
        assert_eq!(back(("abde", b), ("abed", b), ("abed", Some(3))), "abed");
        // b moved above a, then a played: c heard.
        assert_eq!(
            back(("abcd", b), ("bacd", Some(0)), ("bacd", Some(2))),
            "bacd"
        );
    }

    /// A song played then and taken out since comes back among the played
    /// songs, in its place.
    #[test]
    fn a_played_song_taken_out_comes_back_where_it_was() {
        let c = Some(2);
        assert_eq!(back(("abcd", c), ("bcd", Some(1)), ("bcd", c)), "abcd");
        assert_eq!(
            back(("abcde", Some(3)), ("abde", c), ("abde", Some(3))),
            "abcde"
        );
    }

    /// The song heard now not in the queue as it was (enqueued since, or a
    /// folder played in its place): it stays heard; the songs played then
    /// before it, those to come after it.
    #[test]
    fn the_song_heard_stays_when_the_old_queue_lacks_it() {
        let b = Some(1);
        // z enqueued, then played to: undone, it plays on.
        assert_eq!(back(("abc", b), ("abcz", b), ("abcz", Some(3))), "abcz");
        // Nothing heard then: all of it to come.
        assert_eq!(back(("abc", None), ("xyz", b), ("xyz", b)), "yabc");
        // Nothing then: only the song heard.
        assert_eq!(back(("", None), ("xyz", b), ("xyz", b)), "y");
    }

    /// A folder played in place of the queue from its 5th file (alt+enter),
    /// undone: the folder's first four files, never heard, go; the song
    /// heard plays on between the old queue's played songs and those to
    /// come. Played on to its 7th: the 5th and 6th stay, played. Redone:
    /// the folder as it was, the 5th heard.
    #[test]
    fn a_folder_played_in_place_of_the_queue_is_undone_and_redone() {
        let (old, folder) = ("abcde", "fghijklm");
        let b = Some(1);
        assert_eq!(
            back((old, b), (folder, Some(4)), (folder, Some(4))),
            "abjcde"
        );
        assert_eq!(
            back((old, b), (folder, Some(4)), (folder, Some(6))),
            "abjklcde"
        );
        // Redone over the undo's queue, the 5th still heard.
        let undone = "abjcde";
        assert_eq!(back((folder, Some(4)), (old, b), (undone, Some(2))), folder);
        // Played on from the 5th first.
        assert_eq!(
            back((old, b), (folder, Some(4)), (folder, Some(5))),
            "abjkcde"
        );
    }

    /// Songs there more than once are told apart by their order: the
    /// copies played stay played, a copy taken out comes back as one.
    #[test]
    fn copies_of_a_song_are_told_apart() {
        // The second x heard, a (between them) taken out meanwhile: a after.
        assert_eq!(
            back(("xax", Some(0)), ("xx", Some(0)), ("xx", Some(1))),
            "xxa"
        );
        // A copy to come taken out while the first plays: back.
        assert_eq!(
            back(("xbx", Some(0)), ("xb", Some(0)), ("xb", Some(0))),
            "xbx"
        );
        // A copy played taken out, the other heard since.
        assert_eq!(
            back(("xpx", Some(1)), ("px", Some(0)), ("px", Some(1))),
            "xpx"
        );
        // The same song all along.
        assert_eq!(
            back(("xxx", Some(1)), ("xx", Some(1)), ("xx", Some(1))),
            "xxx"
        );
    }
}
