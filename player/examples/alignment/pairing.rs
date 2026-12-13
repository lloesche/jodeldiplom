//! Two timings of a song's lyrics paired word by word, for the scoring
//! ([`crate::score`]): the reference's lead words with the take's, by text
//! alone.
use crate::score::{span, Pair, Reference};
use jodel_lyrics::{Lyrics, Word};

/// A lead word's valid timing ([`span`]): none for a backing word, one not
/// sung, or one left out.
pub fn timed(w: &Word) -> Option<(f64, f64)> {
    (!w.omitted && !w.backing && !w.edit.not_sung)
        .then(|| span(w.start, w.end))
        .flatten()
}

/// The lead words of `l` (not backing, sung), timed or not, in order.
pub fn lead(l: &Lyrics) -> Vec<&Word> {
    l.words()
        .map(|(_, w)| w)
        .filter(|w| !w.backing && !w.edit.not_sung)
        .collect()
}

/// The words of `a` and `b` paired by text alone (the longest common
/// sequence, ignoring case), as positions in each. Never by how near their
/// times are: that would pick the occurrence an error is about, or count a
/// replaced word as a better timing.
pub fn pairs(a: &[&Word], b: &[&Word]) -> Vec<(usize, usize)> {
    let key = |w: &&Word| w.text.to_lowercase();
    let (x, y): (Vec<_>, Vec<_>) = (a.iter().map(key).collect(), b.iter().map(key).collect());
    if x == y {
        return (0..x.len()).map(|i| (i, i)).collect();
    }
    jodel_lyrics::words::common_where(&x, &y, |i, j| x[i] == y[j])
}

/// A reference and a take paired ([`against`]): the scored pairs, and how
/// many lead words each has and the two share by text.
pub struct Paired {
    /// The reference's timed lead words, each with the take's timing of it.
    pub pairs: Vec<Pair>,
    /// The lead words of the reference.
    pub reference: usize,
    /// The lead words of the take.
    pub take: usize,
    /// The lead words the two share, paired by text ([`pairs`]).
    pub shared: usize,
}

impl Paired {
    /// The reference's lead words the take lacks.
    pub fn removed(&self) -> usize {
        self.reference - self.shared
    }

    /// The take's lead words the reference lacks.
    pub fn added(&self) -> usize {
        self.take - self.shared
    }
}

/// The timed lead words of `reference` (its marks) paired with those of
/// `take` by text ([`pairs`]): a word the take lacks, or has untimed, is
/// missing.
pub fn against(reference: &Lyrics, take: &Lyrics) -> Paired {
    against_by(reference, take, |w, (start, end)| {
        Some(Reference::marked(&w.text, start, Some(end)))
    })
}

/// [`against`], each timed reference word's mark made by `mark` from the
/// word and its timing (none: the word is not scored).
pub fn against_by(
    reference: &Lyrics,
    take: &Lyrics,
    mark: impl Fn(&Word, (f64, f64)) -> Option<Reference>,
) -> Paired {
    let (a, b) = (lead(reference), lead(take));
    let common = pairs(&a, &b);
    let mut predicted = vec![None; a.len()];
    for &(i, j) in &common {
        predicted[i] = timed(b[j]);
    }
    Paired {
        pairs: a
            .iter()
            .zip(predicted)
            .filter_map(|(w, predicted)| {
                Some(Pair {
                    reference: mark(w, timed(w)?)?,
                    predicted,
                })
            })
            .collect(),
        reference: a.len(),
        take: b.len(),
        shared: common.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::{Score, Within};
    use jodel_lyrics::Source;

    #[test]
    fn untimed_and_unmatched_words_are_misses() {
        let mut a = Lyrics::parse(
            "[00:01.00]<00:01.00>red <00:02.00>green <00:03.00>blue<00:03.50>",
            Source::Unknown,
        );
        let mut b = a.clone();
        a.lines[0].words[0].omitted = true;
        b.lines[0].words.remove(1);
        let paired = against(&a, &b);
        assert_eq!((paired.removed(), paired.added()), (1, 0));
        let s = Score::of(&paired.pairs);
        assert_eq!(
            (s.words, s.matched, s.start.count(Within::Ms100)),
            (2, 1, 1)
        );
        assert_eq!(s.misses, 1);
        b.lines[0].words[1].start = Some(2.);
        let s = Score::of(&against(&a, &b).pairs);
        assert_eq!((s.start.gross, s.missing(), s.misses), (1, 1, 2));
        assert!(
            (s.start.spread.unwrap().median + 1.).abs() < 1e-9,
            "a second early"
        );
        let mut w = a.lines[0].words[1].clone();
        w.end = w.start;
        assert_eq!(timed(&w), None);
    }
}
