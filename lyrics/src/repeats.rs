//! Repeats a text leaves out: a chorus or hook written once and sung more
//! often. The aligner has nothing for the times it is not written, so it
//! stretches the words around them over them, and the lines after drift
//! (DMX's "Ruff Ryders' Anthem" opens with its hook twice, its text has it
//! once; LRCLIB's "Cherish" leaves out two whole choruses Kool & the Gang
//! sing).
//!
//! What a recogniser heard says where ([`crate::heard`]: its transcript's
//! words, timed by its glimpses). The text decides which words are sung;
//! what was heard only where:
//!
//! 1. **Near where they are sung.** The text's words are matched to the
//!    heard ones in order, a line's words only to those heard near its
//!    synced time ([`crate::Line::synced`]: from [`BEFORE`] before it to
//!    [`AFTER`] after its end, moved by the offset most lines were heard
//!    at, [`START_WORDS`] of their first words in a row), and of the ways
//!    to match as many, the one nearest the lines' own times
//!    ([`common_nearest`]: a line sung again just after it is matched where
//!    it starts, the second time is the repeat). A chorus sung four times
//!    is so matched where it is written, not wherever it was heard. The
//!    text's own lines left between two words matched are then matched to
//!    the words heard between those, wherever there, each where it was
//!    heard ([`heard_as_line`]): the source's times are off for them (a
//!    last chorus synced in three seconds). A text without synced times
//!    (or glimpses, or whose times no offset fits) is matched anywhere, in
//!    order ([`common`]).
//! 2. **A stretch the text has nothing for**: heard words between two
//!    matched, sung in one go (no pause over [`SILENCE`]), at least [`GAP`]
//!    of them not sounds without words ([`vocable`]), where the text has
//!    under half as many words between the two, and its own lines there
//!    account for it no better than any others ([`Written::own_lines`]:
//!    they were sung there, misheard).
//! 3. **Lines of the text again**: the run of whole lines (not those
//!    between the two) that best accounts for the stretch, sung up to
//!    [`TIMES`] times in a row (at least [`LEAST`] words in common,
//!    [`OF_BLOCK`] of those lines' sung words, [`OF_GAP`] of the stretch's;
//!    their backing parts heard count toward the best, so the version with
//!    them wins). Of it, a line goes in only where it was heard
//!    ([`heard_as_line`]: in the transcript where the glimpses say when, a
//!    word of it known within [`PLACED`], else in the glimpses between the
//!    lines around it, after those the line before was heard in; most
//!    of its sung words in order, two in a row at least, so a single "the"
//!    or "love" does not count), its backing parts only where they were
//!    heard too, each line marked as put in where it was heard
//!    ([`crate::Line::heard`]: the aligner holds it there), after the text's
//!    own lines between the two that the source has sung before it. A line
//!    of it heard nowhere between two of it heard goes in between them
//!    where words were heard there that no line accounts for, misheard
//!    ([`between_heard`]).
//! 4. **Else words missing**: what of the stretch no line put in accounts
//!    for is marked so ([`crate::Line::missing`]), what was heard kept as a
//!    hint, never made lyrics; only where glimpses heard it, and say when,
//!    and only more words than the text's own lines between the two could
//!    be, misheard ([`GAP`] and twice their sung words).
//! 5. **A second opinion** ([`align`]): a line put in that the speech model
//!    does not hear where it was held ([`SURELY`]) and that lacks
//!    corroboration from adjacent lines comes out again, its
//!    stretch marked as words missing, and the song is aligned again.

mod continuation;
use std::ops::Range;

use crate::asr::Part;
use crate::ctc::{CtcSettings, Emissions, Hints};
use crate::glimpses::{vocable, GLIMPSE};
use crate::heard::{heard_words, HeardWord};
use crate::tokens::Vocab;
use crate::words::{common, common_nearest, words, Compared};
use crate::{scaffold, Heard, Line, Lyrics};

/// Heard words in a stretch the text has nothing for, at least (sounds
/// without words not counted).
pub const GAP: usize = 6;
/// Words of the lines put in heard in the stretch, at least.
pub const LEAST: usize = 5;
/// The share of the lines' sung words heard in the stretch, at least.
pub const OF_BLOCK: f32 = 0.6;
/// The share of the stretch the lines account for, at least.
pub const OF_GAP: f32 = 0.5;
/// Lines put in as one repeat, at most (a chorus with its backing lines).
pub const MOST_LINES: usize = 12;
/// Times in a row the lines are put in, at most (a hook sung twice, an
/// outro's line sung over and over).
pub const TIMES: usize = 8;
/// How long before its synced time (with the offset) a line's words may
/// have been heard, in seconds: the source's times are a second or two
/// off, and a heard word's time is its glimpse's middle.
pub const BEFORE: f64 = 3.0;
/// How long after its synced end (with the offset) a line's words may have
/// been heard, in seconds.
pub const AFTER: f64 = 3.0;
/// The longest pause between two heard words of one stretch, in seconds.
pub const SILENCE: f64 = 5.0;
/// How many of a line's first words heard in a row tell when it was heard,
/// for the offset.
pub const START_WORDS: usize = 3;
/// How far from the offset a line heard agrees with it, in seconds.
pub const AGREE: f64 = 2.0;
/// The fewest lines (and at least half of those heard) that must agree on
/// an offset for the synced times to tell where lines are sung.
pub const AGREE_LINES: usize = 4;
/// The least mean confidence ([`crate::Word::confidence`] of its sung
/// words) a line put in must be timed with where it was held, for the
/// speech model to agree it is sung there.
pub const SURELY: f32 = 0.3;

/// `lyrics` with the repeats the recogniser heard (its transcript's `parts`,
/// timed by its `glimpses`) and the text leaves out put in, each line as
/// written but for the backing parts not heard, untimed and unsynced,
/// marked where it was heard ([`Line::heard`]); and, where glimpses heard
/// them, the stretches of heard words no line accounts for marked as words
/// missing ([`Line::missing`]). Unchanged when none.
pub fn with_repeats(lyrics: &Lyrics, parts: &[Part], glimpses: &[Part]) -> Lyrics {
    let heard = heard_words(parts, glimpses);
    let said: Vec<String> = heard.iter().map(|h| h.word.clone()).collect();
    let text = Written::of(lyrics);
    let written = &text.words;
    let count = written.words.len();
    let offset = (!glimpses.is_empty())
        .then(|| offset(lyrics, written, &heard))
        .flatten();
    let near = offset.map(|o| near_lines(lyrics, o));
    let pairs = in_runs(&match (&near, offset) {
        // Where a line is sung again near it, the time nearest its own
        // ([`expected`]), the earliest of those as near.
        (Some(near), Some(o)) => {
            let expected = expected(lyrics, o, near);
            common_nearest(
                &written.words,
                &said,
                |i, j| {
                    let (lo, hi) = near[written.line[i]];
                    lo <= heard[j].at && heard[j].at <= hi
                },
                |i, j| {
                    let at = heard[j].at;
                    expected[written.line[i]].map_or(0.0, |(a, b)| (a - at).max(at - b).max(0.0))
                },
            )
        }
        _ => common(&written.words, &said),
    });
    let pairs = text.own_matched(&said, pairs);
    // The heard words between two matched (or an end), and the text's.
    let mut bounds = vec![(None, None)];
    bounds.extend(pairs.iter().map(|&(i, j)| (Some(i), Some(j))));
    bounds.push((None, None));
    let mut inserts = Vec::new();
    for k in 0..bounds.len() - 1 {
        let ((ti, hi), (tn, hn)) = (bounds[k], bounds[k + 1]);
        let (a, b) = (hi.map_or(0, |h| h + 1), hn.unwrap_or(heard.len()));
        let (t, next) = (ti.map_or(0, |t| t + 1), tn.unwrap_or(count));
        if b < a + GAP || 2 * (next - t) > b - a {
            continue;
        }
        // At the first boundary between lines after the last word matched
        // (the rest of its line perhaps not heard), before the next one.
        let mut at = t;
        if at < count && written.first_of(written.line[at]) != at {
            at = written.first_of(written.line[at] + 1);
            if at > next {
                continue;
            }
        }
        let line_of = |w: usize| {
            if w < count {
                written.line[w]
            } else {
                written.lines()
            }
        };
        let (at, last) = (line_of(at), line_of(next));
        // The text's own lines between the two are not a repeat.
        let own = text.lines_within(t..next);
        // Each line put in (or mark) after those of the text's own lines
        // between the two that the source has sung before it was begun
        // (the middle of the first glimpse that heard it).
        let sung_before = |l: usize, heard: f64| {
            offset.is_some_and(|o| (lyrics.lines[l].synced).is_some_and(|s| s.start + o < heard))
        };
        let begun = |h: &Heard| h.start + (GLIMPSE / 2.0).min((h.end - h.start) / 2.0);
        let mut at = at;
        for run in stretches(&heard[a..b]) {
            let mut group = Vec::new();
            for line in text.lines_for(run, glimpses, &own) {
                let start = line.heard.as_ref().map_or(run[0].at, begun);
                let mut after = at;
                while after < last && sung_before(after, start) {
                    after += 1;
                }
                if after != at && !group.is_empty() {
                    inserts.push((at, std::mem::take(&mut group)));
                }
                at = after;
                group.push(line);
            }
            if !group.is_empty() {
                inserts.push((at, group));
            }
        }
    }
    let mut out = lyrics.clone();
    for (at, new) in inserts.into_iter().rev() {
        out.lines.splice(at..at, new);
    }
    out
}

/// Of `pairs` (words matched in order), those in a run of two or more
/// matched one after the other on both sides: a word matched alone ("the"
/// of a line sung later taken for one in a repeat) says nothing of where
/// its line was sung.
fn in_runs(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let follows = |a: (usize, usize), b: (usize, usize)| b.0 == a.0 + 1 && b.1 == a.1 + 1;
    (0..pairs.len())
        .filter(|&k| {
            (k > 0 && follows(pairs[k - 1], pairs[k]))
                || (k + 1 < pairs.len() && follows(pairs[k], pairs[k + 1]))
        })
        .map(|k| pairs[k])
        .collect()
}

/// The runs of `heard` sung in one go (no pause over [`SILENCE`]) with at
/// least [`GAP`] words that are not sounds without words.
fn stretches(heard: &[HeardWord]) -> Vec<&[HeardWord]> {
    let mut out = Vec::new();
    let mut a = 0;
    for b in 1..=heard.len() {
        if b == heard.len() || heard[b].at - heard[b - 1].at > SILENCE {
            let run = &heard[a..b];
            if run.iter().filter(|h| !vocable(&h.word)).count() >= GAP {
                out.push(run);
            }
            a = b;
        }
    }
    out
}

/// How much later the recording has the lines of `lyrics` (their words
/// `text`) than their synced times, by the `heard` words: of the lines
/// whose first [`START_WORDS`] words were heard in a row (each time they
/// were), the offset the most lines agree on ([`AGREE`]), the median of
/// theirs; `None` when fewer than [`AGREE_LINES`] lines, or half of those
/// heard, do.
fn offset(lyrics: &Lyrics, text: &Compared, heard: &[HeardWord]) -> Option<f64> {
    let mut samples: Vec<(usize, f64)> = Vec::new();
    for (l, line) in lyrics.lines.iter().enumerate() {
        let (Some(synced), Some(first)) = (line.synced, text.of_line(l).get(..START_WORDS)) else {
            continue;
        };
        for run in heard.windows(START_WORDS) {
            if run.iter().zip(first).all(|(h, w)| h.word == *w) {
                samples.push((l, run[0].at - synced.start));
            }
        }
    }
    let lines_near = |o: f64| {
        let mut lines: Vec<usize> = (samples.iter())
            .filter(|(_, p)| (p - o).abs() <= AGREE)
            .map(|(l, _)| *l)
            .collect();
        lines.dedup();
        lines.len()
    };
    let (agree, o) = samples
        .iter()
        .map(|&(_, o)| (lines_near(o), o))
        .fold(None, |best: Option<(usize, f64)>, (n, o)| {
            Some(best.filter(|b| b.0 >= n).unwrap_or((n, o)))
        })?;
    let mut heard_lines: Vec<usize> = samples.iter().map(|(l, _)| *l).collect();
    heard_lines.dedup();
    if agree < AGREE_LINES || 2 * agree < heard_lines.len() {
        return None;
    }
    let mut near: Vec<f64> = (samples.iter())
        .map(|(_, p)| *p)
        .filter(|p| (p - o).abs() <= AGREE)
        .collect();
    near.sort_by(f64::total_cmp);
    Some(near[near.len() / 2])
}

/// For each line of `lyrics`, the seconds its words may have been heard
/// in: its synced time moved by `offset`, from [`BEFORE`] before it to
/// [`AFTER`] after its end ([`scaffold::line_end`]); a line without one
/// from the window before it to the window after it.
fn near_lines(lyrics: &Lyrics, offset: f64) -> Vec<(f64, f64)> {
    let lines = &lyrics.lines;
    let own: Vec<Option<(f64, f64)>> = (0..lines.len())
        .map(|k| {
            let start = lines[k].synced?.start;
            let end = scaffold::line_end(lines, k).unwrap_or(f64::INFINITY);
            Some((start + offset - BEFORE, end + offset + AFTER))
        })
        .collect();
    let mut lo = f64::NEG_INFINITY;
    (0..lines.len())
        .map(|k| match own[k] {
            Some(w) => {
                lo = w.0;
                w
            }
            None => {
                let hi = (own[k + 1..].iter().flatten())
                    .next()
                    .map_or(f64::INFINITY, |w| w.1);
                (lo, hi)
            }
        })
        .collect()
}

/// For each line of `lyrics`, when it is sung by the source's times moved
/// by `offset`: from its synced start to its end ([`scaffold::line_end`],
/// else on); a line without one the middle of where its words may be heard
/// (`near`), none where that has no end.
fn expected(lyrics: &Lyrics, offset: f64, near: &[(f64, f64)]) -> Vec<Option<(f64, f64)>> {
    (0..lyrics.lines.len())
        .map(|k| match lyrics.lines[k].synced {
            Some(s) => {
                let end = scaffold::line_end(&lyrics.lines, k).unwrap_or(f64::INFINITY);
                Some((s.start + offset, end + offset))
            }
            None => {
                let (lo, hi) = near[k];
                let middle = (lo + hi) / 2.0;
                middle.is_finite().then_some((middle, middle))
            }
        })
        .collect()
}

/// Whether the words of a line (`n` of them, or of one of its backing
/// parts) were heard, by `pairs` matching their places (in order) to the
/// places of heard words: most of them, at least [`HEARD_LEAST`] (all of a
/// shorter line), two of them in a row. A single "the" or "love" heard
/// does not count, nor "cherish the" for "Cherish the life".
pub fn heard_as_line(n: usize, pairs: &[(usize, usize)]) -> bool {
    let in_a_row =
        n == 1 || (pairs.windows(2)).any(|p| p[1].0 == p[0].0 + 1 && p[1].1 == p[0].1 + 1);
    2 * pairs.len() > n && pairs.len() >= n.min(HEARD_LEAST) && in_a_row
}

/// How many of a line's words must be heard at least for it to be heard
/// ([`heard_as_line`]).
pub const HEARD_LEAST: usize = 3;

/// How closely, in seconds, the time of one of a line's words the
/// transcript heard must be known for the line to go in there: from its
/// earliest to its latest ([`HeardWord::from`] to [`HeardWord::to`]), four
/// glimpses' time. A word a glimpse heard is known within that glimpse;
/// one between words glimpses heard, within theirs; one with none heard
/// on a side, only within its part (Nena's "Tanz auf dem Vulkan", where
/// the glimpses heard another language: 23 s).
pub const PLACED: f64 = 4.0 * GLIMPSE;

/// The text's words as the repeats see them.
struct Written<'a> {
    lines: &'a [Line],
    /// Its words as compared.
    words: Compared,
    /// For each compared word, its word's place in its line.
    place: Vec<usize>,
    /// For each compared word, whether it is sung: not in a backing part
    /// (or in a line of nothing else).
    sung: Vec<bool>,
}

impl Written<'_> {
    fn of(lyrics: &Lyrics) -> Written<'_> {
        let words = Compared::of(lyrics);
        let mut first = Vec::with_capacity(lyrics.lines.len());
        let mut flat = 0;
        for line in &lyrics.lines {
            first.push(flat);
            flat += line.words.len();
        }
        let place: Vec<usize> = (0..words.words.len())
            .map(|i| words.word[i] - first[words.line[i]])
            .collect();
        let sung = (0..words.words.len())
            .map(|i| {
                let line = &lyrics.lines[words.line[i]];
                line.backing || !line.words[place[i]].backing
            })
            .collect();
        Written {
            lines: &lyrics.lines,
            words,
            place,
            sung,
        }
    }

    /// The compared words of line `l`.
    fn of_line(&self, l: usize) -> Range<usize> {
        self.words.first_of(l)..self.words.first_of(l + 1)
    }

    /// `pairs` (the text's words matched to the `said` ones near where
    /// they are sung, in order) with the text's lines left between two of
    /// them matched to the words heard between the two, wherever there:
    /// the source's times are off for them (a last chorus synced in three
    /// seconds). Each such line only where it was heard ([`heard_as_line`]).
    fn own_matched(&self, said: &[String], pairs: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        let count = self.words.words.len();
        let mut out = Vec::with_capacity(pairs.len());
        for k in 0..=pairs.len() {
            let (t, a) = k
                .checked_sub(1)
                .map_or((0, 0), |k| (pairs[k].0 + 1, pairs[k].1 + 1));
            let (next, b) = pairs.get(k).copied().unwrap_or((count, said.len()));
            let own = self.lines_within(t..next);
            if !own.is_empty() && a < b {
                let (lo, hi) = (self.of_line(own.start).start, self.of_line(own.end - 1).end);
                let found = in_runs(&common(&self.words.words[lo..hi], &said[a..b]));
                for l in own {
                    let words = self.of_line(l);
                    let line: Vec<(usize, usize)> = (found.iter())
                        .map(|&(x, y)| (lo + x, a + y))
                        .filter(|(x, _)| words.contains(x))
                        .collect();
                    if heard_as_line(words.len(), &line) {
                        out.extend(line);
                    }
                }
            }
            out.extend(pairs.get(k));
        }
        out
    }

    /// How many sung words the lines `own` have.
    fn sung_words(&self, own: &Range<usize>) -> usize {
        own.clone()
            .map(|l| self.of_line(l).filter(|&i| self.sung[i]).count())
            .sum()
    }

    /// The lines whose compared words are all within `range` (and have
    /// some).
    fn lines_within(&self, range: Range<usize>) -> Range<usize> {
        let Some(last) = range.end.checked_sub(1).filter(|&e| e >= range.start) else {
            return 0..0;
        };
        let (first, last) = (self.words.line[range.start], self.words.line[last]);
        let first = first + usize::from(self.words.first_of(first) < range.start);
        let last = last + usize::from(self.words.first_of(last + 1) <= range.end);
        first..last.max(first)
    }

    /// The lines put in, and the words marked missing, for the heard words
    /// `run` (a stretch sung in one go that the text has nothing for), in
    /// the order sung: the best block's lines heard there (not the text's
    /// `own` lines here), then what of it no line accounts for, where the
    /// `glimpses` heard it: more words than the text's own lines here could
    /// be, misheard (twice their sung words). None when its own lines
    /// account for it as well ([`Written::own_lines`]).
    fn lines_for(&self, run: &[HeardWord], glimpses: &[Part], own: &Range<usize>) -> Vec<Line> {
        let said: Vec<String> = run.iter().map(|h| h.word.clone()).collect();
        let best = self.best_block(&said, own);
        if self.own_lines(&said, own, best.map_or(0, |b| b.1)) {
            return Vec::new();
        }
        let mut used = vec![false; run.len()];
        let put = match best {
            Some((block, _)) => self.put_in(block, run, glimpses, &mut used),
            None => Vec::new(),
        };
        let missing = if glimpses.is_empty() {
            Vec::new()
        } else {
            missing(run, &used, GAP + 2 * self.sung_words(own))
        };
        // By when they were heard, the lines put in kept in their order.
        let start = |l: &Line| l.heard.as_ref().map_or(0.0, |h| h.start);
        let mut out = Vec::with_capacity(put.len() + missing.len());
        let mut missing = missing.into_iter().peekable();
        for line in put {
            while let Some(m) = missing.next_if(|m| start(m) < start(&line)) {
                out.push(m);
            }
            out.push(line);
        }
        out.extend(missing);
        out
    }

    /// Whether the heard words `gap` are better taken for the text's `own`
    /// lines there (between the words matched around it, not matched
    /// themselves: sung elsewhere than the source's times say): a run of
    /// lines from one of them, its first line heard in the gap
    /// ([`heard_as_line`]), has as many words in common with it as the
    /// `best` block, [`LEAST`] and [`OF_GAP`] of it at least.
    fn own_lines(&self, gap: &[String], own: &Range<usize>, best: usize) -> bool {
        let least = best
            .max(LEAST)
            .max((OF_GAP * gap.len() as f32).ceil() as usize);
        for l1 in own.clone() {
            let first = self.words.of_line(l1);
            if !heard_as_line(first.len(), &common(first, gap)) {
                continue;
            }
            let mut block: Vec<String> = Vec::new();
            for l2 in (l1..self.words.lines()).take(MOST_LINES) {
                block.extend(self.words.of_line(l2).iter().cloned());
                if common(&block, gap).len() >= least {
                    return true;
                }
            }
        }
        false
    }

    /// The run of whole lines (starting and ending on sung ones, at most
    /// [`MOST_LINES`], none of `own`), sung up to [`TIMES`] times in a row,
    /// that best accounts for the heard words `gap`, when one does well
    /// enough: its first and last line and how many times, and how many
    /// words it has in common with the gap. Its length is its sung words
    /// (backing parts may not be sung); what it has in common with the gap,
    /// its backing parts heard too.
    fn best_block(
        &self,
        gap: &[String],
        own: &Range<usize>,
    ) -> Option<((usize, usize, usize), usize)> {
        let mut best: Option<((usize, usize, usize), usize)> = None;
        let n = gap.len() as f32;
        let lines = self.words.lines();
        for (l1, line) in self.lines.iter().enumerate() {
            if line.is_break || self.of_line(l1).is_empty() || own.contains(&l1) {
                continue;
            }
            let mut block: Vec<String> = Vec::new();
            let mut sung = 0;
            for l2 in (l1..lines).take(MOST_LINES) {
                if own.contains(&l2) {
                    break;
                }
                let words = self.of_line(l2);
                block.extend(self.words.words[words.clone()].iter().cloned());
                sung += words.clone().filter(|&i| self.sung[i]).count();
                if sung as f32 > 1.5 * n {
                    break;
                }
                if words.is_empty() {
                    continue;
                }
                for times in 1..=TIMES {
                    let len = (sung * times) as f32;
                    if len > 1.5 * n {
                        break;
                    }
                    if len < 0.5 * n {
                        continue;
                    }
                    let repeated: Vec<String> =
                        (0..times).flat_map(|_| block.iter().cloned()).collect();
                    let c = common(&repeated, gap).len();
                    let good = c >= LEAST && c as f32 >= OF_BLOCK * len && c as f32 >= OF_GAP * n;
                    if good && best.is_none_or(|b| c > b.1) {
                        best = Some(((l1, l2, times), c));
                    }
                }
            }
        }
        best
    }

    /// The lines of `block` (its first and last line, times over) that were
    /// heard in `run` (or, where the transcript has too little of a line,
    /// in the `glimpses` between the lines around it), each without its
    /// backing parts not heard there, marked where it was heard; the heard
    /// words they account for marked in `used`.
    fn put_in(
        &self,
        (l1, l2, times): (usize, usize, usize),
        run: &[HeardWord],
        glimpses: &[Part],
        used: &mut [bool],
    ) -> Vec<Line> {
        let said: Vec<String> = run.iter().map(|h| h.word.clone()).collect();
        let lines: Vec<usize> = (0..times).flat_map(|_| l1..=l2).collect();
        // The block's compared words, each with its line's place in the
        // block and its own place in the text.
        let (mut block, mut of) = (Vec::new(), Vec::new());
        for (m, &l) in lines.iter().enumerate() {
            for i in self.of_line(l) {
                block.push(self.words.words[i].clone());
                of.push((m, i));
            }
        }
        let mut match_of = vec![None; block.len()];
        for (x, y) in common(&block, &said) {
            match_of[x] = Some(y);
        }
        let parts: Vec<Parts> = (0..lines.len()).map(|m| self.parts(m, &of)).collect();
        let heard_in_run = |xs: &[usize]| {
            let pairs: Vec<(usize, usize)> = (xs.iter().enumerate())
                .filter_map(|(k, &x)| Some((k, match_of[x]?)))
                .collect();
            heard_as_line(xs.len(), &pairs)
        };
        let matched =
            |xs: &[usize]| -> Vec<usize> { xs.iter().filter_map(|&x| match_of[x]).collect() };
        // First the lines the transcript heard where it is known when (the
        // transcript says what was sung, the glimpses when: one of their
        // words known within [`PLACED`]; with no glimpses at all, by the
        // transcript alone): the heard words they span.
        let found: Vec<Option<(usize, usize)>> = (parts.iter())
            .map(|p| {
                let ys = matched(&p.voice);
                let placed =
                    glimpses.is_empty() || ys.iter().any(|&y| run[y].to - run[y].from <= PLACED);
                (heard_in_run(&p.voice) && placed).then(|| (ys[0], ys[ys.len() - 1]))
            })
            .collect();
        let words_of =
            |xs: &[usize]| -> Vec<String> { xs.iter().map(|&x| block[x].clone()).collect() };
        // The middle of the last glimpse a line before was heard in: the
        // glimpses overlap, so one line sung is heard in two, and a line
        // after it is heard only in later ones.
        let mut floor = f64::NEG_INFINITY;
        let mut heard: Vec<Option<Placed>> = Vec::with_capacity(lines.len());
        for (m, p) in parts.iter().enumerate() {
            // Where the line was heard: in the transcript, else in the
            // glimpses between the lines around it it heard.
            heard.push(match found[m] {
                Some((a, b)) => {
                    used[a..=b].fill(true);
                    let from = run[a..=b]
                        .iter()
                        .map(|h| h.from)
                        .fold(f64::INFINITY, f64::min);
                    let to = run[a..=b]
                        .iter()
                        .map(|h| h.to)
                        .fold(f64::NEG_INFINITY, f64::max);
                    Some(Placed {
                        span: (from, to),
                        text: said[a..=b].join(" "),
                        words: Some((a, b)),
                    })
                }
                None => {
                    let lo = found[..m]
                        .iter()
                        .rev()
                        .flatten()
                        .next()
                        .map_or(run[0].from, |w| run[w.1].at);
                    let hi = (found[m + 1..].iter().flatten())
                        .next()
                        .map_or(run[run.len() - 1].to, |w| run[w.0].at);
                    glimpsed(&words_of(&p.voice), glimpses, (lo.max(floor), hi)).map(|seen| {
                        floor = seen.last;
                        // The transcript's words sung then, heard otherwise.
                        let mut words = None;
                        for (k, h) in run.iter().enumerate() {
                            if (seen.span.0..=seen.span.1).contains(&h.at) {
                                used[k] = true;
                                words = Some(words.map_or((k, k), |(a, _)| (a, k)));
                            }
                        }
                        Placed {
                            span: seen.span,
                            text: seen.text,
                            words,
                        }
                    })
                }
            });
        }
        let voice: Vec<usize> = parts.iter().map(|p| p.voice.len()).collect();
        between_heard(&mut heard, &voice, run, used);
        let mut out = Vec::new();
        for (m, &l) in lines.iter().enumerate() {
            let p = &parts[m];
            let Some(Placed { span, text, .. }) = &heard[m] else {
                continue;
            };
            let span = *span;
            let mut texts = vec![text.clone()];
            // Its backing parts heard there (sung with it, or just after).
            let mut keep = vec![true; self.lines[l].words.len()];
            let around = (span.0, span.1 + GLIMPSE);
            for part in &p.backing {
                if heard_in_run(part) {
                    for y in matched(part) {
                        used[y] = true;
                    }
                } else if let Some(Seen { text, .. }) = glimpsed(&words_of(part), glimpses, around)
                {
                    texts.push(text);
                } else {
                    for &x in part {
                        keep[self.place[of[x].1]] = false;
                    }
                }
            }
            let mut selected: Vec<_> = (self.lines[l].words.iter().zip(&keep))
                .filter(|(_, k)| **k)
                .map(|(w, _)| w.clone())
                .collect();
            let mut end = span.1;
            if let Some((extra, through)) = continuation::written_extension(
                self.lines,
                &selected,
                lines.get(m + 1).map(|&i| &self.lines[i]),
                span,
                glimpses,
            ) {
                texts.push(
                    extra
                        .iter()
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                );
                end = end.max(through);
                selected.extend(extra);
            }
            out.push(Line {
                words: selected,
                time: None,
                synced: None,
                heard: Some(Heard {
                    start: hundredths(span.0),
                    end: hundredths(end),
                    text: texts.join(" "),
                }),
                ..self.lines[l].clone()
            });
        }
        out
    }

    /// The `m`-th line's words of a block (`of`: each block word's line in
    /// the block and place in the text): its sung words and its backing
    /// parts, as places in the block.
    fn parts(&self, m: usize, of: &[(usize, usize)]) -> Parts {
        let mut p = Parts::default();
        for x in (0..of.len()).filter(|&x| of[x].0 == m) {
            let i = of[x].1;
            if self.sung[i] {
                p.voice.push(x);
                continue;
            }
            // A backing part goes on while its words follow one another.
            let goes_on = (p.backing.last())
                .and_then(|part| part.last())
                .is_some_and(|&y| self.place[i] <= self.place[of[y].1] + 1);
            match p.backing.last_mut() {
                Some(part) if goes_on => part.push(x),
                _ => p.backing.push(vec![x]),
            }
        }
        p
    }
}

/// A line's words in a block: its sung words, and each backing part.
#[derive(Default)]
struct Parts {
    voice: Vec<usize>,
    backing: Vec<Vec<usize>>,
}

/// Where a line of a block goes in ([`Written::put_in`]).
struct Placed {
    /// Where it was heard (or is held), in seconds.
    span: (f64, f64),
    /// What was heard there.
    text: String,
    /// The first and last of the run's heard words it accounts for, when
    /// any.
    words: Option<(usize, usize)>,
}

/// The lines of a block heard nowhere (`None` in `heard`, `voice` their
/// sung words), between two of it heard, put in between those where the
/// transcript heard words between them that no line accounts for (not
/// `used`, not sounds without words), at least half as many as theirs: sung
/// there in the block's order, misheard ("cherish the love" heard for
/// "Cherish the life"). Each is held from where the line before was heard
/// to where the one after was, for the aligner to find it within, the
/// words between kept as what was heard there and marked `used`. Nothing
/// heard between the two, the block was sung without them; before the
/// first line heard or after the last, nothing says it was sung that far.
fn between_heard(
    heard: &mut [Option<Placed>],
    voice: &[usize],
    run: &[HeardWord],
    used: &mut [bool],
) {
    let mut m = 0;
    while m < heard.len() {
        if heard[m].is_some() {
            m += 1;
            continue;
        }
        let end = (m..heard.len())
            .find(|&k| heard[k].is_some())
            .unwrap_or(heard.len());
        let (before, after) = (
            m.checked_sub(1).and_then(|k| heard[k].as_ref()),
            heard.get(end).and_then(Option::as_ref),
        );
        let fill = match (before, after) {
            (Some(b), Some(a)) => match (b.words, a.words) {
                (Some((_, from)), Some((to, _))) if from + 1 < to => {
                    let between: Vec<usize> = (from + 1..to)
                        .filter(|&k| !used[k] && !vocable(&run[k].word))
                        .collect();
                    let sung: usize = voice[m..end].iter().sum();
                    (2 * between.len() >= sung.max(1)).then_some((b.span.0, a.span.1, between))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((lo, hi, between)) = fill {
            let text: Vec<&str> = between.iter().map(|&k| run[k].word.as_str()).collect();
            for &k in &between {
                used[k] = true;
            }
            for slot in &mut heard[m..end] {
                *slot = Some(Placed {
                    span: (lo, hi),
                    text: text.join(" "),
                    words: None,
                });
            }
        }
        m = end;
    }
}

/// Where glimpses heard a line ([`glimpsed`]).
struct Seen {
    /// From the start of the first glimpse with a word of it to the end of
    /// the last, in seconds.
    span: (f64, f64),
    /// What they heard from the one to the other.
    text: String,
    /// The middle of the last.
    last: f64,
}

/// Where the glimpses whose middles are within `(lo, hi)` seconds heard
/// the words of `line` (a line's, or a backing part's, [`heard_as_line`]).
fn glimpsed(line: &[String], glimpses: &[Part], (lo, hi): (f64, f64)) -> Option<Seen> {
    let middle = |g: &Part| (g.start + g.end) / 2.0;
    let (mut seen, mut of) = (Vec::new(), Vec::new());
    for g in glimpses.iter().filter(|g| lo < middle(g) && middle(g) < hi) {
        for w in words(&g.text) {
            seen.push(w);
            of.push(g);
        }
    }
    let pairs = common(line, &seen);
    if !heard_as_line(line.len(), &pairs) {
        return None;
    }
    let (a, b) = (pairs[0].1, pairs[pairs.len() - 1].1);
    Some(Seen {
        span: (of[a].start, of[b].end),
        text: seen[a..=b].join(" "),
        last: middle(of[b]),
    })
}

/// The marks of the words of `run` no line accounts for (not `used`): each
/// stretch of them, from its first word a glimpse heard to its last, with
/// at least `least` words that are not sounds without words ([`GAP`] or
/// more); from the start of the one's glimpse to the end of the other's,
/// what was heard kept.
fn missing(run: &[HeardWord], used: &[bool], least: usize) -> Vec<Line> {
    let mut out = Vec::new();
    let mut a = 0;
    while a < run.len() {
        let b = (a..run.len()).find(|&k| used[k]).unwrap_or(run.len());
        let rest = &run[a..b];
        let first = rest.iter().position(|h| h.glimpsed);
        let last = rest.iter().rposition(|h| h.glimpsed);
        if let (Some(f), Some(l)) = (first, last) {
            let rest = &rest[f..=l];
            if rest.iter().filter(|h| !vocable(&h.word)).count() >= least {
                let text: Vec<&str> = rest.iter().map(|h| h.word.as_str()).collect();
                out.push(Line::missing_words(Heard {
                    start: hundredths(rest[0].from),
                    end: hundredths(rest[rest.len() - 1].to),
                    text: text.join(" "),
                }));
            }
        }
        a = b + 1;
    }
    out
}

/// `t` to the hundredth of a second, as a timed text keeps it.
fn hundredths(t: f64) -> f64 {
    (t * 100.0).round() / 100.0
}

/// The mean confidence of the sung words of `line` (all its words, when it
/// is all backing).
fn sureness(line: &Line) -> f32 {
    let sung: Vec<f32> = (line.words.iter())
        .filter(|w| line.backing || !w.backing)
        .map(|w| w.confidence)
        .collect();
    sung.iter().sum::<f32>() / sung.len().max(1) as f32
}

/// Whether `line`, put in where a recogniser heard it, is heard there by
/// the speech model too, if weakly: a run of [`HEARD_LEAST`] of its lead
/// words that the recogniser heard so, one of them on the path within
/// where it was heard at [`SURELY`] or more. A block of lines put in may
/// be heard well though every line has weak letters.
fn locally_supported(line: &Line) -> bool {
    let Some(h) = line
        .heard
        .as_ref()
        .filter(|_| line.is_put_in() && !line.backing)
    else {
        return false;
    };
    let heard = words(&h.text);
    let lead: Vec<_> = line.words.iter().filter(|w| !w.backing).collect();
    lead.windows(HEARD_LEAST).any(|run| {
        let text: Vec<_> = run.iter().flat_map(|w| words(&w.text)).collect();
        text.len() == HEARD_LEAST
            && heard.windows(HEARD_LEAST).any(|s| s == text)
            && run.iter().any(|w| {
                w.confidence >= SURELY && w.raw.is_some_and(|(a, b)| a < h.end && b > h.start)
            })
    })
}

/// For each of `lines`, whether it and a line beside it, both put in
/// where a recogniser heard them, one after the other ([`SILENCE`] apart
/// at most), are both heard there by the speech model
/// ([`locally_supported`]): each line of such a pair stays in.
fn supported_pairs(lines: &[Line]) -> Vec<bool> {
    let mut keep = vec![false; lines.len()];
    for (i, pair) in lines.windows(2).enumerate() {
        if let (Some(a), Some(b)) = (&pair[0].heard, &pair[1].heard) {
            if a.start < b.start && b.start - a.end <= SILENCE && pair.iter().all(locally_supported)
            {
                keep[i..=i + 1].fill(true);
            }
        }
    }
    keep
}

/// `lyrics` aligned to `emissions` ([`scaffold::align`]), with a second
/// opinion on the lines put in from what a recogniser heard
/// ([`Line::is_put_in`]): one the speech model times with its sung words'
/// mean confidence under [`SURELY`] where it was held is taken out again
/// unless supported by a neighbouring recognised line ([`supported_pairs`]),
/// its stretch marked as words missing ([`Line::missing`]), and the song
/// aligned again without it. `None` when no path fits.
pub fn align(
    emissions: &Emissions,
    lyrics: &Lyrics,
    vocab: &Vocab,
    settings: &CtcSettings,
    hints: &Hints,
) -> Option<Lyrics> {
    let timed = scaffold::align(emissions, lyrics, vocab, settings, hints)?;
    let supported = supported_pairs(&timed.lines);
    let unsure: Vec<usize> = (0..timed.lines.len())
        .filter(|&k| {
            !supported[k] && timed.lines[k].is_put_in() && sureness(&timed.lines[k]) < SURELY
        })
        .collect();
    if unsure.is_empty() {
        return Some(timed);
    }
    let mut again = lyrics.clone();
    let mut hints = hints.clone();
    // The words taken out take their pins with them ([`Hints::windows`]).
    if hints.windows.len() == lyrics.lines.iter().map(|l| l.words.len()).sum::<usize>() {
        let out: &[usize] = &unsure;
        let kept = (lyrics.lines.iter().enumerate())
            .flat_map(|(k, l)| l.words.iter().map(move |_| !out.contains(&k)));
        hints.windows = (hints.windows.iter().zip(kept))
            .filter(|(_, k)| *k)
            .map(|(w, _)| *w)
            .collect();
    }
    for &k in &unsure {
        if let Some(heard) = again.lines[k].heard.take() {
            again.lines[k] = Line::missing_words(heard);
        }
    }
    scaffold::align(emissions, &again, vocab, settings, &hints).or(Some(timed))
}

#[cfg(test)]
mod tests;
