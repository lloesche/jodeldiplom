//! Where a recogniser heard the lyrics' words: its transcript comes in
//! parts of 20 to 30 s ([`crate::asr::Part`]), so a word of the lyrics
//! matched to a word it heard was sung within that part, give or take
//! [`SLACK`]; and a word of the transcript a glimpse heard too
//! ([`crate::heard`], 3 s each) was sung within that glimpse, give or take
//! [`GLIMPSED_SLACK`]. The aligner takes these windows as soft pins
//! ([`crate::ctc::Hints::windows`]): each line's first word matched within
//! its glimpse, else its part; every other word matched within its glimpse.
//!
//! The words are matched in order ([`crate::words::common`], as
//! [`crate::fit`] counts them; a word misheard as one that sounds like it
//! matches too). Three things keep a window from being wrong:
//!
//! - Only runs of [`RUN`] words matched, heard together in one part,
//!   count: a single common word ("I", "the") matched anywhere does not. A
//!   run goes on over a word heard as another in its place ("find that
//!   fire" heard as "find the fire").
//! - A line whose pinned words (its first word matched, and the next
//!   heard with it) were also heard in another part (a chorus heard again,
//!   perhaps a different number of times than the text has it) may be
//!   matched to the wrong one, so it is not pinned.
//! - A part where the recogniser fell into a loop
//!   ([`crate::words::looped`]: one 26 s part of a song had "cry me a
//!   river" sixty times) is not used.
//!
//! On 138 songs, 4 % of lines pinned this way had LRCLIB's time outside
//! their window before the last two rules; with them, the pins (and the
//! opening pull) broke 5 lines that were right and fixed 42. The glimpses'
//! windows, on 20 English songs with every word's time marked by hand
//! (JamendoLyrics), took the mean error of a word's start from 0.256 s to
//! 0.250 s (10 songs looked at 0.282 to 0.279, 10 not 0.227 to 0.218), and
//! 2 more of 17 places an owner found wrong right; without the second rule
//! for them, the 10 songs looked at got better and the 10 not much worse.

use crate::asr::Part;
use crate::heard::heard_words;
use crate::words::{common, looped, words, Compared};
use crate::Lyrics;

/// How many words matched in a row make a run that counts.
pub const RUN: usize = 3;

/// The seconds a window reaches past its part on either side (a word cut
/// between parts, a part's edge).
pub const SLACK: f64 = 1.0;

/// The seconds a window from a glimpse reaches past it on either side.
pub const GLIMPSED_SLACK: f64 = 0.5;

/// For each word of `lyrics` (line after line), the seconds within which a
/// recogniser heard it start, by its transcript's `parts` and its
/// `glimpses` ([`heard_words`]): each word matched in a run that counts
/// and timed by a glimpse that heard it too, within that glimpse (give or
/// take [`GLIMPSED_SLACK`]); else, for each line, its first word so
/// matched within its part; never where what the run was heard with was
/// heard in another part too; `None` for the others.
pub fn windows(lyrics: &Lyrics, parts: &[Part], glimpses: &[Part]) -> Vec<Option<(f64, f64)>> {
    // The heard words, each with its part.
    let mut heard = Vec::new();
    let mut part_of = Vec::new();
    for (k, p) in parts.iter().enumerate() {
        if looped(p) {
            continue;
        }
        for w in words(&p.text) {
            heard.push(w);
            part_of.push(k);
        }
    }
    // The same words, timed (in the same order: each part's, loops left
    // out).
    let timed = heard_words(parts, glimpses);
    debug_assert_eq!(timed.len(), heard.len());
    let text = Compared::of(lyrics);
    let pairs = common(&text.words, &heard);
    // The heard words from `j` (at most RUN, within its run) heard in
    // another part too.
    let elsewhere = |j: usize, end: usize| {
        let phrase = &heard[j..end.min(j + RUN)];
        (0..=heard.len() - phrase.len()).any(|i| {
            part_of[i] != part_of[j]
                && part_of[i + phrase.len() - 1] == part_of[i]
                && heard[i..i + phrase.len()] == *phrase
        })
    };
    // The text words in a run (matched in a row, heard in a row in one
    // part): the heard word each is matched to, where the phrase from it
    // (or the run's last RUN) starts, and where its run ends.
    let mut good: Vec<Option<(usize, usize, usize)>> = vec![None; text.words.len()];
    let mut k = 0;
    while k < pairs.len() {
        let mut e = k;
        // Matched in a row, or with one word between heard as another.
        let step = |e: usize| {
            let (di, dj) = (pairs[e + 1].0 - pairs[e].0, pairs[e + 1].1 - pairs[e].1);
            di == dj && di <= 2
        };
        while e + 1 < pairs.len() && step(e) && part_of[pairs[e + 1].1] == part_of[pairs[k].1] {
            e += 1;
        }
        let end = pairs[e].1 + 1;
        if e + 1 - k >= RUN {
            for (n, &(i, j)) in pairs[k..=e].iter().enumerate() {
                // Each word with the phrase from it (or the run's last
                // RUN), so a phrase sung elsewhere too pins nothing.
                let from = if e - (k + n) + 1 >= RUN { j } else { end - RUN };
                good[i] = Some((j, from, end));
            }
        }
        k = e + 1;
    }
    let mut out = vec![None; lyrics.lines.iter().map(|l| l.words.len()).sum()];
    let mut done_line = None;
    for (i, g) in good.iter().enumerate() {
        let Some((j, from, end)) = *g else {
            continue;
        };
        let w = text.word[i];
        // A word's start is that of its first compared part.
        if i > 0 && text.word[i - 1] == w {
            continue;
        }
        let h = &timed[j];
        // A line's first word in a run: within its glimpse, else its part,
        // unless the line's run was heard elsewhere too; the others only
        // within their glimpses, unless the phrase from them was.
        let first = done_line != Some(text.line[i]);
        done_line = Some(text.line[i]);

        if elsewhere(if first { j } else { from }, end) {
            continue;
        }
        if h.glimpsed {
            out[w] = Some((h.from - GLIMPSED_SLACK, h.to + GLIMPSED_SLACK));
        } else if first {
            let p = &parts[part_of[j]];
            out[w] = Some((p.start - SLACK, p.end + SLACK));
        }
    }
    out
}

/// The most cells of the table matching the text's word pairs against
/// what was heard ([`sections`]): with more, no line gets a section.
const MOST_CELLS: usize = 4_000_000;

/// The fewest word pairs the best match loses without a line for the
/// line to get a section ([`sections`]); at least one pair for every
/// [`SECTION_SHARE`] of its words, too.
const SECTION_PAIRS: usize = 2;

/// At most this many of a line's words for each pair the best match
/// loses without it ([`SECTION_PAIRS`]).
const SECTION_SHARE: usize = 5;

/// [`SECTION_PAIRS`] for a line whose part is not the line's before.
const ALONE_PAIRS: usize = 3;

/// [`SECTION_SHARE`] for a line whose part is not the line's before.
const ALONE_SHARE: usize = 3;

/// For each line of `lyrics`, the seconds of the transcript's part it is
/// heard in ([`SLACK`] either side), from the best match in order of the
/// text's word pairs (two words of a line, both the lead's) with what was
/// heard (two words of one part, a part heard looping passed over),
/// matched across the whole transcript, so a repeat is told by what is
/// around it. Only a line whose matches every best match puts in one part,
/// its first pair and its last among them, and without which the best
/// match loses enough ([`SECTION_PAIRS`], [`ALONE_PAIRS`]); a line and the
/// one before in the same part both get it. A coarse window for a line,
/// never a word heard.
pub fn sections(lyrics: &Lyrics, parts: &[Part]) -> Vec<Option<(f64, f64)>> {
    let text = Compared::of(lyrics);
    let heard: Vec<_> = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| !looped(p))
        .flat_map(|(k, p)| words(&p.text).into_iter().map(move |w| (k, w)))
        .collect();
    // Single common words in distant ad libs can give a spurious tie.
    // Match overlapping pairs, never across either kind of boundary.
    let (n, m) = (text.words.len(), heard.len().saturating_sub(1));
    let lead: Vec<_> = lyrics
        .words()
        .map(|(_, w)| !w.backing && !w.edit.not_sung)
        .collect();
    let same = |i: usize, j: usize| {
        i + 1 < n
            && text.line[i] == text.line[i + 1]
            && lead[text.word[i]]
            && lead[text.word[i + 1]]
            && heard[j].0 == heard[j + 1].0
            && text.words[i] == heard[j].1
            && text.words[i + 1] == heard[j + 1].1
    };
    let mut result = vec![None; text.lines()];
    if m == 0 || n == 0 || n.saturating_mul(m) > MOST_CELLS {
        return result;
    }
    let stride = m + 1;
    let mut suffix = vec![0u32; (n + 1) * stride];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            let k = i * stride + j;
            suffix[k] = if same(i, j) {
                1 + suffix[k + stride + 1]
            } else {
                suffix[k + 1].max(suffix[k + stride])
            };
        }
    }
    let best = suffix[0];
    // Tie-break prefix scores by whether this same path matched the
    // opening pair. Two incompatible paths cannot supply opposite edges.
    let mut prefix = vec![(0u32, false); stride];
    let mut previous = None;
    for line in 0..text.lines() {
        let start = text.first_of(line);
        let end = text.first_of(line + 1);
        let without = (0..=m)
            .map(|j| prefix[j].0 + suffix[end * stride + j])
            .max()
            .unwrap_or(0);
        let mut part = None;
        let mut split = false;
        let mut covered = false;
        for score in &mut prefix {
            score.1 = false;
        }
        for i in start..end {
            let mut diagonal = (0, false);
            for (j, (p, _)) in heard.iter().take(m).enumerate() {
                let old = prefix[j + 1];
                let mut next = old.max(prefix[j]);
                if same(i, j) {
                    let matched = (diagonal.0 + 1, diagonal.1 || i == start);
                    if matched.0 + suffix[(i + 1) * stride + j + 1] == best {
                        split |= part.replace(*p).is_some_and(|prev| prev != *p);
                        covered |= matched.1 && i + 2 == end;
                    }
                    next = next.max(matched);
                }
                prefix[j + 1] = next;
                diagonal = old;
            }
        }
        let required = (best - without) as usize;
        // Two neighbouring lines can share some matching pairs. Leaving
        // either line out then loses less than the support for the pair.
        // Never extend a part across an unmatched prefix or suffix.
        let current = part.filter(|_| {
            covered
                && !split
                && required >= SECTION_PAIRS
                && required * SECTION_SHARE >= end - start
        });
        if let Some(k) = current {
            let p = &parts[k];
            let span = Some((p.start - SLACK, p.end + SLACK));
            if previous == current {
                result[line - 1] = span;
                result[line] = span;
            } else if required >= ALONE_PAIRS && required * ALONE_SHARE >= end - start {
                result[line] = span;
            }
        }
        previous = current;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Line, Source, Timing};

    fn lyrics(lines: &[&str]) -> Lyrics {
        Lyrics {
            lines: lines.iter().map(|t| Line::from_text(t)).collect(),
            source: Source::Unknown,
            timing: Timing::default(),
        }
    }

    fn part(start: f64, end: f64, text: &str) -> Part {
        Part {
            start,
            end,
            text: text.to_owned(),
        }
    }

    #[test]
    fn section_order_disambiguates_repeats_but_never_guesses_an_extra_copy() {
        assert_eq!(
            sections(
                &lyrics(&["one two three four five six seven eight"]),
                &[part(0., 20., "five six seven eight one two three four")]
            ),
            [None]
        );
        let line = "keep it off my wave";
        let parts = [part(0., 20., line), part(20., 40., line)];
        assert_eq!(
            sections(&lyrics(&[line, line]), &parts),
            [Some((-1., 21.)), Some((19., 41.))]
        );
        assert_eq!(sections(&lyrics(&[line]), &parts), [None]);
        assert_eq!(
            sections(
                &lyrics(&[line]),
                &[part(0., 20., "keep it off my"), part(20., 40., "wave")]
            ),
            [None]
        );
        let mut backing = lyrics(&[line]);
        for w in &mut backing.lines[0].words[1..] {
            w.backing = true;
        }
        assert_eq!(sections(&backing, &parts[..1]), [None]);
        let pair = lyrics(&["keep it off", "under my wave"]);
        assert_eq!(
            sections(&pair, &[part(0., 20., "keep it off under my wave")]),
            [Some((-1., 21.)); 2]
        );
        assert_eq!(
            sections(
                &pair,
                &[
                    part(0., 20., "keep it off"),
                    part(20., 40., "under my wave")
                ]
            ),
            [None; 2]
        );
        let partial = "keep it off again today my wave";
        assert_eq!(
            sections(
                &lyrics(&[line, partial]),
                &[part(0., 20., "keep it off my wave keep it off my wave")]
            ),
            [Some((-1., 21.)); 2]
        );
        assert_eq!(sections(&lyrics(&[line, line, line]), &parts), [None; 3]);
        assert_eq!(
            sections(
                &lyrics(&[line]),
                &[part(0., 20., "keep it off"), part(20., 40., "my wave")]
            ),
            [None]
        );
    }

    #[test]
    fn a_line_heard_in_a_part_is_pinned_to_it() {
        let text = lyrics(&[
            "Here we go down the river",
            "I",
            "Under the bridge, the water's cold",
        ]);
        let parts = [
            part(0.0, 25.0, "Here we go down the river."),
            part(25.0, 50.0, "Hi. Under the bridge the water's cold."),
        ];
        let w = windows(&text, &parts, &[]);
        // A window on each line's first word in a run; none on "I" (one
        // word), none on the rest of a line.
        let want = |a: f64, b: f64| Some((a - SLACK, b + SLACK));
        assert_eq!(w.len(), 6 + 1 + 6);
        assert_eq!(w[0], want(0.0, 25.0));
        assert!(w[1..7].iter().all(Option::is_none));
        assert_eq!(w[7], want(25.0, 50.0));
        assert!(w[8..].iter().all(Option::is_none));
    }

    /// Words a glimpse heard too are pinned within that glimpse, every
    /// one; a run goes on over a word heard as another in its place, and a
    /// word misheard as one that sounds like it is matched.
    #[test]
    fn a_word_a_glimpse_heard_is_pinned_within_it() {
        let text = lyrics(&["Find that fire, I'm paddling on"]);
        let parts = [part(0.0, 25.0, "Find the fire, I'm paling on.")];
        let glimpses = [
            part(10.0, 13.0, "Find the fire"),
            part(13.0, 16.0, "I'm paling on"),
        ];
        let w = windows(&text, &parts, &glimpses);
        let within = |a: f64, b: f64| Some((a - GLIMPSED_SLACK, b + GLIMPSED_SLACK));
        assert_eq!(w[0], within(10.0, 13.0), "find");
        assert_eq!(w[1], None, "that: heard as the");
        assert_eq!(w[2], within(10.0, 13.0), "fire");
        assert_eq!(w[3..], [within(13.0, 16.0); 3], "I'm paddling on");
        // Without glimpses: the line's first word within its part.
        let w = windows(&text, &parts, &[]);
        assert_eq!(w[0], Some((-SLACK, 25.0 + SLACK)));
        assert!(w[1..].iter().all(Option::is_none));
    }

    #[test]
    fn a_chorus_heard_in_two_parts_is_not_pinned() {
        let text = lyrics(&[
            "Keep it off my wave",
            "Keep it off my wave",
            "Gone away now",
        ]);
        let parts = [
            part(0.0, 25.0, "Keep it off my wave."),
            part(25.0, 50.0, "Keep it off my wave. Gone away now."),
        ];
        let w = windows(&text, &parts, &[]);
        assert!(w[..10].iter().all(Option::is_none), "{w:?}");
        assert_eq!(w[10], Some((25.0 - SLACK, 50.0 + SLACK)));
    }

    #[test]
    fn a_part_heard_in_a_loop_pins_nothing() {
        let looping = part(0.0, 10.0, &"cry me a river ".repeat(30));
        assert!(looped(&looping));
        let text = lyrics(&["Cry me a river"]);
        assert_eq!(windows(&text, &[looping], &[]), vec![None; 4]);
    }
}
