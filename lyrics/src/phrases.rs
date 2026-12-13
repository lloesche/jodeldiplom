//! Words timed as a sung phrase: their boundaries found together on the
//! singing's grid ([`crate::singing`]) by how long a syllable is sung and
//! where a new one starts ([`solve`]), a break taking no syllable's time
//! and a change of pitch a cue, never a split of its own. Where the
//! evidence says little, the path's times stay.
//!
//! - [`fit`]: a refrain of held vowels ("ooh ooh", "la la") on the
//!   singing where its source's synced times put it, timed alike in each
//!   rendition, and a line sung several times with the boundaries of its
//!   best heard rendition.
//! - [`multilingual`]: the words in a script the speech model cannot spell
//!   on where a recogniser heard them.

use std::ops::RangeInclusive;

use crate::{
    policy::Refrains,
    scaffold,
    singing::{Frame, Track, FPS},
    spread, Line, Lyrics, Word,
};

/// The words a line of a refrain, or a line compared with its other
/// renditions, has.
const PHRASE_WORDS: RangeInclusive<usize> = 3..=32;

/// How long, in seconds, a refrain line's window may be.
const PHRASE_SECONDS: RangeInclusive<f64> = 0.5..=18.;

/// How far before a refrain line's window, in seconds, a stretch of voice
/// may start and still be its; it starts this long before the window's
/// end at the latest, too.
const ONSET_SLACK: f64 = 0.35;

/// How far after a refrain line's window, in seconds, a stretch of its
/// voice may end.
const END_SLACK: f64 = 0.9;

/// The fewest pitched frames in a stretch of a refrain's voice.
const PITCHED_FRAMES: usize = 8;

/// The fewest frames of a refrain's voice for each of its words.
const FRAMES_A_WORD: usize = 8;

/// How far, in seconds, a refrain's voice may start from its line's
/// window.
const START_OFF: f64 = 1.6;

/// How far, in seconds, the words before and after a refrain may run into
/// its voice (unless they are a refrain too).
const NEIGHBOUR_OVERLAP: f64 = 0.1;

/// The frames a step of the comparison of two renditions ([`transfer`]):
/// 50 ms.
const STEP: usize = 5;

/// Two renditions are compared only where the longer is at most this
/// many times the other (3 to 2).
const LENGTHS_ALIKE: (usize, usize) = (3, 2);

/// How many steps either side of the straight match a comparison may go.
const BAND: usize = 8;

/// The most a comparison may cost a step for the renditions to be alike.
const UNLIKE: f32 = 1.5;

/// The fewest frames a syllable takes.
const SYLLABLE_FRAMES: usize = 6;

/// What a syllable's start costs a syllable's length off another
/// rendition's start for it.
const GUIDE: f32 = 0.6;

/// What a word's start costs a syllable's length off where the path heard
/// it, at full confidence.
const ACOUSTIC: f32 = 2.;

/// The longest a syllable is, in its mean lengths.
const LONGEST: f32 = 4.;

/// What a syllable's length costs, by the square of its log off its mean.
const DURATION: f32 = 0.75;

/// The fewest voiced frames a syllable has without costing [`NUCLEUS`].
const NUCLEUS_FRAMES: usize = 3;

/// What a syllable with fewer voiced frames than [`NUCLEUS_FRAMES`] costs.
const NUCLEUS: f32 = 3.;

/// How long, in frames, a line compared with its other renditions is sung.
const CHORUS_FRAMES: RangeInclusive<usize> = 50..=1600;

/// How much surer, in mean confidence, the best rendition of a line is
/// heard than one it retimes.
const CHORUS_STRONGER: f32 = 0.05;

/// The furthest, in seconds, a boundary is moved to another rendition's.
const SHIFT_MOST: f64 = 0.25;

/// The least, in seconds, a boundary is moved.
const SHIFT_LEAST: f64 = 0.01;

/// The most of the way to another rendition's boundary a word is moved by
/// how much surer that one is heard.
const GAIN_MOST: f32 = 0.65;

/// How close, in seconds, two words must join for their boundary to move.
const JOINED: f64 = 0.001;

/// The shortest, in seconds, a word is left either side of a moved
/// boundary.
const CHORUS_WORD_SHORTEST: f64 = 0.06;

/// How far, in seconds, a refrain's word may lie outside its voice before
/// it is misplaced.
const MISPLACED: f64 = 0.15;

/// How late, in seconds, a refrain's first word may start after its voice
/// before it is misplaced.
const LATE_START: f64 = 0.3;

/// How close, in seconds, a refrain's first start must be to the
/// phrase's for the path's own (finer) start to stay.
const EDGE: f64 = 0.04;

/// The words a recogniser heard in one glimpse that are timed together.
const GLIMPSE_WORDS: RangeInclusive<usize> = 2..=64;

/// A run of words so timed spans fewer words of the lyrics than this.
const SPAN_WORDS: usize = 32;

/// The most frames (6 s) such a glimpse may be.
const GLIMPSE_FRAMES: usize = 600;

/// How surely a frame is sung to be a word's in such a glimpse.
const GLIMPSE_SUNG: f32 = 0.25;

/// The longest gap, in frames, between two sung frames of such a glimpse
/// that is bridged.
const BRIDGE_FRAMES: usize = 10;

/// Whether `w` is sung as a held vowel: a vocable
/// ([`crate::glimpses::vocable`]) or an aspirated one ("hoo", "hooo"),
/// which has spellings too many to list.
fn held_vowel(w: &Word) -> bool {
    let Some(s) = crate::tokens::normalize(&w.text) else {
        return false;
    };
    crate::glimpses::vocable(&w.text)
        || (s.starts_with('H') && s.len() >= 3 && s[1..].chars().all(|c| c == 'O'))
}

/// Whether `l` is a line of a refrain: its words all held vowels, all the
/// lead's, none set by hand.
fn refrain(l: &Line) -> bool {
    PHRASE_WORDS.contains(&l.words.len())
        && l.words.iter().all(|w| {
            !w.backing
                && !w.edit.not_sung
                && w.edit.pin.is_none()
                && w.edit.pitch.is_none()
                && held_vowel(w)
        })
}

/// A line's sung phrase: the frames of its voice.
#[derive(Clone)]
struct Phrase {
    line: usize,
    /// Frames of the singing's grid, in order (with gaps at its breaks).
    frames: Vec<usize>,
}

/// The refrain lines of `lyrics` with their voice: where a synced source's
/// times fit the recording ([`scaffold::check`]), the stretches of voice
/// (`stretches`) starting in each refrain line's window (its synced times
/// with their local offset, [`scaffold::local_offsets`]), pitched enough,
/// where the words around it do not run into them.
fn candidates(lyrics: &Lyrics, track: &Track, stretches: &[(f64, f64)]) -> Vec<Phrase> {
    let Some(v) = scaffold::check(lyrics).filter(|v| v.trusted()) else {
        return Vec::new();
    };
    let offsets = scaffold::local_offsets(&lyrics.lines, v.offset);
    let mut out = Vec::new();
    for (i, line) in lyrics.lines.iter().enumerate().filter(|(_, l)| refrain(l)) {
        let (Some(sync), Some(end)) = (line.synced, scaffold::line_end(&lyrics.lines, i)) else {
            continue;
        };
        let (lo, hi) = (sync.start + offsets[i], end + offsets[i]);
        if !PHRASE_SECONDS.contains(&(hi - lo)) {
            continue;
        }
        // Select whole stretches by onset. A sustained run starting in an
        // earlier line is ambiguous and belongs to the unconstrained path.
        let mut frames = Vec::new();
        for &(a, b) in stretches {
            if a < lo - ONSET_SLACK || a >= hi - ONSET_SLACK || b > hi + END_SLACK {
                continue;
            }
            let start = track.index(a);
            let stop = track.index(b);
            let pitched = track.0[start..stop]
                .iter()
                .filter(|f| f.pitch.is_some())
                .count();
            if pitched < PITCHED_FRAMES {
                continue;
            }
            frames.extend(start..stop);
        }
        let Some((&a, &b)) = frames.first().zip(frames.last()) else {
            continue;
        };
        if frames.len() < line.words.len() * FRAMES_A_WORD
            || (a as f64 / FPS - lo).abs() > START_OFF
        {
            continue;
        }
        let before = lyrics.lines[..i]
            .iter()
            .rev()
            .flat_map(|l| l.words.iter().rev())
            .find_map(|w| w.end);
        let after = lyrics.lines[i + 1..]
            .iter()
            .flat_map(|l| &l.words)
            .find_map(|w| w.start);
        if before.is_some_and(|t| t > a as f64 / FPS + NEIGHBOUR_OVERLAP)
            && !lyrics.lines.get(i.wrapping_sub(1)).is_some_and(refrain)
        {
            continue;
        }
        if after.is_some_and(|t| t < b as f64 / FPS - NEIGHBOUR_OVERLAP)
            && !lyrics.lines.get(i + 1).is_some_and(refrain)
        {
            continue;
        }
        out.push(Phrase { line: i, frames });
    }
    out
}

/// `starts` (frames into `from`) mapped into `to`: the two renditions
/// matched in [`STEP`]s by dynamic time warping within a [`BAND`], by
/// their pitch and attacks. `None` where their lengths or contours are
/// unlike ([`UNLIKE`]).
fn transfer(track: &Track, from: &Phrase, to: &Phrase, starts: &[usize]) -> Option<Vec<usize>> {
    let (a, b) = (&from.frames, &to.frames);
    let (n, m) = (a.len().div_ceil(STEP), b.len().div_ceil(STEP));
    let (longer, shorter) = LENGTHS_ALIKE;
    if n * longer < m * shorter || m * longer < n * shorter {
        return None;
    }
    let mut table = vec![(f32::INFINITY, 0usize); (n + 1) * (m + 1)];
    table[0].0 = 0.;
    let at = |i: usize, j: usize| i * (m + 1) + j;
    for i in 1..=n {
        let centre = i * m / n;
        for j in centre.saturating_sub(BAND).max(1)..=(centre + BAND).min(m) {
            let (x, y) = (track.0[a[(i - 1) * STEP]], track.0[b[(j - 1) * STEP]]);
            // Pitches apart (to six semitones), both unvoiced a little,
            // voiced against unvoiced much; and the attacks apart.
            let distance = match (x.pitch, y.pitch) {
                (Some(p), Some(q)) => (p - q).abs().min(6.),
                (None, None) => 0.5,
                _ => 3.,
            } + (x.attack - y.attack).abs();
            let best = [at(i - 1, j - 1), at(i - 1, j), at(i, j - 1)]
                .into_iter()
                .min_by(|&p, &q| table[p].0.total_cmp(&table[q].0))?;
            table[at(i, j)] = (table[best].0 + distance, best);
        }
    }
    let mut k = at(n, m);
    if table[k].0 > UNLIKE * n.max(m) as f32 {
        return None;
    }
    let mut map = vec![0; n];
    while k > 0 {
        map[k / (m + 1) - 1] = (k % (m + 1) - 1) * STEP;
        k = table[k].1;
    }
    Some(starts.iter().map(|&s| map[(s / STEP).min(n - 1)]).collect())
}

/// How much frame `y` (after `x`) sounds like a syllable starting: the
/// voice rising, an attack, the pitch moving (a quarter a semitone, to
/// two) or starting.
fn onset(x: Frame, y: Frame) -> f32 {
    let pitch = match (x.pitch, y.pitch) {
        (Some(a), Some(b)) => (a - b).abs().min(2.) * 0.25,
        (None, Some(_)) => 0.4,
        _ => 0.,
    };
    (y.active - x.active).max(0.) + y.attack + pitch
}

/// The boundaries of `line`'s words in `phrase` (indices into its frames,
/// its first word's start to its last's end): each word a whole syllable
/// (its weight its syllables), which costs by how far its length is from
/// its mean ([`DURATION`]), without a voiced core ([`NUCLEUS`]), and less
/// where it starts on a cue ([`onset`], a break); none over a break; near
/// `prior` (another rendition's starts, [`GUIDE`]) and where the path
/// heard each word ([`ACOUSTIC`]). A break is a strong cue. `None`
/// where none fits.
fn solve(
    track: &Track,
    phrase: &Phrase,
    line: &Line,
    prior: Option<&[usize]>,
) -> Option<Vec<usize>> {
    let frames = &phrase.frames;
    let n = frames.len();
    let count = line.words.len();
    let weights: Vec<_> = line
        .words
        .iter()
        .map(|w| spread::syllables(&w.text).max(1) as f32)
        .collect();
    let unit = n as f32 / weights.iter().sum::<f32>();
    let mut cost = vec![f32::INFINITY; n + 1];
    let mut back = vec![vec![0usize; n + 1]; count];
    let mut breaks = vec![0; n + 1];
    let mut voiced = vec![0; n + 1];
    let mut cue = vec![0.; n];
    for i in 0..n {
        let f = frames[i];
        let gap = i > 0 && f > frames[i - 1] + 1;
        breaks[i + 1] = breaks[i] + usize::from(gap);
        voiced[i + 1] = voiced[i] + usize::from(track.0[f].pitch.is_some());
        if i > 0 {
            cue[i] = if gap {
                3.
            } else {
                onset(track.0[f - 1], track.0[f])
            };
        }
    }
    cost[0] = 0.;
    for (k, w) in line.words.iter().enumerate() {
        let mean = (weights[k] * unit).max(SYLLABLE_FRAMES as f32);
        let mut next = vec![f32::INFINITY; n + 1];
        for (a, &base) in cost
            .iter()
            .enumerate()
            .take(n)
            .filter(|(_, c)| c.is_finite())
        {
            let distance = |x: usize| (x.abs_diff(a) as f32 / mean).min(2.);
            let guide = prior.map_or(0., |p| GUIDE * distance(p[k]));
            let acoustic = w.raw.map_or(0., |(t, _)| {
                let raw = track.index(t);
                if raw < frames[0] || raw > frames[n - 1] {
                    return 0.;
                }
                distance(frames.partition_point(|&f| f < raw)) * w.confidence * ACOUSTIC
            });
            let enter = base + guide + acoustic - cue[a];
            let max =
                (n - (count - k - 1) * SYLLABLE_FRAMES).min(a + (mean * LONGEST).ceil() as usize);
            for b in a + SYLLABLE_FRAMES..=max {
                if k + 1 == count && b != n {
                    continue;
                }
                if breaks[b] != breaks[a + 1] {
                    break;
                }
                let length = (b - a) as f32 / mean;
                let duration = length.ln().powi(2) * DURATION;
                let nucleus = if voiced[b] - voiced[a] < NUCLEUS_FRAMES {
                    NUCLEUS
                } else {
                    0.
                };
                let score = enter + duration + nucleus;
                if score < next[b] {
                    next[b] = score;
                    back[k][b] = a;
                }
            }
        }
        cost = next;
    }
    if !cost[n].is_finite() {
        return None;
    }
    let mut boundaries = vec![n; count + 1];
    for k in (0..count).rev() {
        boundaries[k] = back[k][boundaries[k + 1]];
    }
    Some(boundaries)
}

/// Each line sung several times (the same words, all timed, pitched over
/// half its length) compared with its best heard rendition: in the others,
/// a boundary between two words that join moved part of the way to where
/// the best one has it ([`transfer`]), by how much surer that one heard
/// the word after it; the time sung in all stays the same. Every
/// comparison is with the renditions as the path timed them.
fn choruses(lyrics: &mut Lyrics, track: &Track) {
    let mut groups = std::collections::BTreeMap::new();
    for (i, line) in lyrics.lines.iter().enumerate() {
        if !PHRASE_WORDS.contains(&line.words.len())
            || refrain(line)
            || line.words.iter().any(|w| {
                !w.is_timed()
                    || w.omitted
                    || w.backing
                    || w.edit.pin.is_some()
                    || w.edit.pitch.is_some()
                    || w.edit.not_sung
            })
        {
            continue;
        }
        let key: Vec<_> = line
            .words
            .iter()
            .map(|w| crate::words::words(&w.text))
            .collect();
        let a = track.index(line.words[0].start.unwrap_or_default());
        let b = track.index(line.words.last().and_then(|w| w.end).unwrap_or_default());
        if !CHORUS_FRAMES.contains(&b.saturating_sub(a))
            || track.0[a..b].iter().filter(|x| x.pitch.is_some()).count() * 2 < b - a
        {
            continue;
        }
        let strength =
            line.words.iter().map(|w| w.confidence).sum::<f32>() / line.words.len() as f32;
        groups
            .entry(key)
            .or_insert_with(Vec::new)
            .push((strength, i, a, b));
    }
    for group in groups.values().filter(|g| g.len() > 1) {
        let Some(&(best, i, a, b)) = group.iter().max_by(|x, y| x.0.total_cmp(&y.0)) else {
            continue;
        };
        let source = Phrase {
            line: i,
            frames: (a..b).collect(),
        };
        let starts: Vec<_> = lyrics.lines[i]
            .words
            .iter()
            .map(|w| track.index(w.start.unwrap_or_default()).saturating_sub(a))
            .collect();
        for &(score, j, c, d) in group {
            if best - score < CHORUS_STRONGER {
                continue;
            }
            let target = Phrase {
                line: j,
                frames: (c..d).collect(),
            };
            let Some(prior) = transfer(track, &source, &target, &starts) else {
                continue;
            };
            for (k, &mapped) in prior.iter().enumerate().skip(1) {
                let reliability = lyrics.lines[i].words[k].confidence;
                let (left, right) = lyrics.lines[j].words.split_at_mut(k);
                let (prev, w) = (&mut left[k - 1], &mut right[0]);
                let (Some(p), Some(end), Some(t), Some(next)) =
                    (prev.start, prev.end, w.start, w.end)
                else {
                    continue;
                };
                let delta = (c + mapped) as f64 / FPS - t;
                let gain = (reliability - w.confidence).clamp(0., GAIN_MOST);
                let new = t + delta * f64::from(gain);
                if (end - t).abs() > JOINED
                    || delta.abs() > SHIFT_MOST
                    || (new - t).abs() < SHIFT_LEAST
                    || new < p + CHORUS_WORD_SHORTEST
                    || new > next - CHORUS_WORD_SHORTEST
                {
                    continue;
                }
                prev.end = Some(new);
                prev.clip_letters();
                w.start = Some(new);
                for l in &mut w.letters {
                    *l = (*l + (t - new) as f32).max(0.);
                }
                w.clip_letters();
            }
        }
    }
}

/// The lines of `lyrics` sung as phrases timed on `track`: the lines sung
/// several times ([`choruses`]); then each refrain on its voice
/// ([`candidates`], from the voice's `stretches`), as another rendition of
/// it is timed where one is ([`transfer`]): those `refrains` says, where
/// the path misplaced its words or wherever another rendition gives its
/// timing.
pub(crate) fn fit(
    lyrics: &mut Lyrics,
    track: &Track,
    stretches: &[(f64, f64)],
    refrains: Refrains,
) {
    choruses(lyrics, track);
    if !lyrics.lines.iter().any(refrain) {
        return;
    }
    let phrases = candidates(lyrics, track, stretches);
    for phrase in &phrases {
        let line = &lyrics.lines[phrase.line];
        let frames = &phrase.frames;
        let mut prior = None;
        for other in &phrases {
            if other.line == phrase.line || lyrics.lines[other.line].text() != line.text() {
                continue;
            }
            if let Some(template) = solve(track, other, &lyrics.lines[other.line], None) {
                prior = transfer(track, other, phrase, &template[..line.words.len()]);
                if prior.is_some() {
                    break;
                }
            }
        }
        let Some(bounds) = solve(track, phrase, line, prior.as_deref()) else {
            continue;
        };
        let first = frames[0] as f64 / FPS;
        let last = (frames[frames.len() - 1] + 1) as f64 / FPS;
        let misplaced = line.words.iter().any(|w| {
            w.start.is_none_or(|s| s < first - MISPLACED || s >= last)
                || w.end.is_none_or(|e| e > last + MISPLACED)
        }) || line.words[0].start.is_some_and(|t| t > first + LATE_START);
        let retimed = match refrains {
            Refrains::Misplaced => misplaced,
            Refrains::All => misplaced || prior.is_some(),
        };
        if !retimed {
            continue;
        }
        for (k, w) in lyrics.lines[phrase.line].words.iter_mut().enumerate() {
            let a = frames[bounds[k]];
            let b = frames[bounds[k + 1] - 1] + 1;
            // Keep the existing higher-resolution attack at a phrase edge.
            let start = a as f64 / FPS;
            w.start = Some(if k == 0 {
                w.start
                    .filter(|&s| (s - start).abs() <= EDGE)
                    .unwrap_or(start)
            } else {
                start
            });
            w.end = Some(b as f64 / FPS);
            w.letters.clear();
            w.omitted = false;
        }
    }
}

/// The words of `lyrics` in a script the speech model cannot spell, timed
/// where a recogniser heard them: each run of them heard whole in one
/// glimpse (`glimpses`; the transcript's `parts` too, for the words in
/// common), in order and only once in the text and in what was heard, its
/// words solved as a phrase ([`solve`]) on the voice sung within it.
/// Never a part of a glimpse, nor the first of several alike. Whether any
/// was.
pub(crate) fn multilingual(
    lyrics: &mut Lyrics,
    track: &Track,
    parts: &[crate::asr::Part],
    glimpses: &[crate::asr::Part],
) -> bool {
    use crate::{
        heard::heard_words,
        words::{common, Compared},
    };
    if !lyrics.words().any(|(_, w)| {
        crate::tokens::normalize(&w.text).is_none() && w.text.chars().any(|c| c.is_alphabetic())
    }) {
        return false;
    }
    let text = Compared::of(lyrics);
    let heard = heard_words(parts, glimpses);
    let transcript: Vec<_> = heard.iter().map(|h| h.word.clone()).collect();
    let mut matched = vec![None; heard.len()];
    for (i, j) in common(&text.words, &transcript) {
        matched[j] = Some(i);
    }
    let positions: Vec<_> = lyrics.words().map(|(at, _)| at).collect();
    let mut changed = false;
    let mut start = 0;
    while start < heard.len() {
        let j = start;
        let h = &heard[j];
        start += 1;
        if !h.glimpsed {
            continue;
        }
        while start < heard.len()
            && heard[start].glimpsed
            && (heard[start].from, heard[start].to) == (h.from, h.to)
        {
            start += 1;
        }
        let Some(i) = matched[j] else { continue };
        let count = start - j;
        if !GLIMPSE_WORDS.contains(&count)
            || !matched[j..start]
                .iter()
                .enumerate()
                .all(|(k, &m)| m == Some(i + k))
        {
            continue;
        }
        let last = i + count - 1;
        let (a, b) = (text.word[i], text.word[last]);
        if (i > 0 && text.word[i - 1] == a)
            || text.word.get(last + 1) == Some(&b)
            || b - a >= SPAN_WORDS
        {
            continue;
        }
        let sequence = &text.words[i..=last];
        if text
            .words
            .windows(count)
            .filter(|s| *s == sequence)
            .nth(1)
            .is_some()
            || transcript
                .windows(count)
                .filter(|s| *s == &transcript[j..start])
                .nth(1)
                .is_some()
        {
            continue;
        }
        let words: Vec<_> = positions[a..=b]
            .iter()
            .map(|&at| lyrics[at].clone())
            .collect();
        if words.iter().any(|w| {
            w.backing
                || w.edit.pin.is_some()
                || w.edit.pitch.is_some()
                || w.edit.not_sung
                || w.omitted
                || w.raw.is_some()
        }) || words
            .iter()
            .all(|w| crate::tokens::normalize(&w.text).is_some())
        {
            continue;
        }
        let line = Line {
            words,
            ..Line::default()
        };
        let lo = track.index(h.from);
        let hi = track.index(h.to);
        if hi <= lo || hi - lo > GLIMPSE_FRAMES {
            continue;
        }
        let mut frames = Vec::new();
        for (f, frame) in track.0.iter().enumerate().take(hi).skip(lo) {
            if frame.active < GLIMPSE_SUNG {
                continue;
            }
            if let Some(&prev) = frames.last() {
                if f - prev <= BRIDGE_FRAMES {
                    frames.extend(prev + 1..f);
                }
            }
            frames.push(f);
        }
        if frames.len() < line.words.len() * SYLLABLE_FRAMES {
            continue;
        }
        let phrase = Phrase {
            line: positions[a].line,
            frames,
        };
        let Some(bounds) = solve(track, &phrase, &line, None) else {
            continue;
        };
        for (k, &at) in positions[a..=b].iter().enumerate() {
            let w = &mut lyrics[at];
            w.start = Some(phrase.frames[bounds[k]] as f64 / FPS);
            w.end = Some((phrase.frames[bounds[k + 1] - 1] + 1) as f64 / FPS);
            w.letters.clear();
            w.confidence = 0.;
        }
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_repeated_line_shares_a_weak_boundary_only() {
        let mut lyrics = crate::ctc::tests::lyrics(&["look at me", "look at me"]);
        for (i, l) in lyrics.lines.iter_mut().enumerate() {
            let times = [0., 0.4 + i as f64 * 0.15, 0.8, 1.2];
            for (k, w) in l.words.iter_mut().enumerate() {
                w.start = Some(times[k] + 2. * i as f64);
                w.end = Some(times[k + 1] + 2. * i as f64);
                w.confidence = if k == 1 && i == 1 { 0.1 } else { 0.9 };
            }
        }
        let t = Track(vec![
            Frame {
                active: 1.,
                pitch: Some(62.),
                ..Frame::default()
            };
            400
        ]);
        choruses(&mut lyrics, &t);
        let w = &lyrics.lines[1].words;
        assert!(w[1].start.unwrap() < 2.55);
        assert_eq!(w[0].end, w[1].start);
        assert_eq!(w[2].start, Some(2.8));
    }
    #[test]
    fn unspellable_words_follow_the_recognised_voice() {
        let mut lyrics = crate::ctc::tests::lyrics(&["привет мир"]);
        let p = crate::asr::Part {
            start: 1.,
            end: 3.,
            text: "привет мир".into(),
        };
        let mut track = Track(vec![Frame::default(); 320]);
        for i in (120..170).chain(190..220) {
            track.0[i].active = 1.;
        }
        assert!(multilingual(
            &mut lyrics,
            &track,
            std::slice::from_ref(&p),
            std::slice::from_ref(&p)
        ));
        assert_eq!(lyrics.lines[0].words[0].start, Some(1.2));
        assert_eq!(lyrics.lines[0].words[1].start, Some(1.9));
        lyrics.lines[0].words[0].pin_to(1., 1.4);
        assert!(!multilingual(
            &mut lyrics,
            &track,
            std::slice::from_ref(&p),
            std::slice::from_ref(&p)
        ));
    }
    #[test]
    fn held_vowels_share_one_pitch_without_bridging_breaks() {
        let track = Track(vec![
            Frame {
                pitch: Some(65.),
                active: 1.,
                ..Frame::default()
            };
            400
        ]);
        let phrase = Phrase {
            line: 0,
            frames: (0..80).chain(200..360).collect(),
        };
        let mut line = Line::from_text("Ooh ooh hoo");
        assert!(refrain(&line));
        assert_eq!(
            solve(&track, &phrase, &line, None),
            Some(vec![0, 80, 160, 240])
        );
        assert_eq!(
            transfer(&track, &phrase, &phrase, &[0, 80, 160]),
            Some(vec![0, 80, 160])
        );
        line.words[1].pin_to(2., 2.8);
        assert!(!refrain(&line));
    }
}
