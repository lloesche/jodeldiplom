//! The source's line times as a scaffold for the aligner.
//!
//! LRCLIB's synced lyrics say when each line is sung, to a second or so,
//! but often for another version of the song (a live one, a longer one, a
//! radio edit with another intro), and a text's lines say nothing of its
//! words. Our own alignment places the words, and is right on most lines;
//! where it goes wrong, it goes far (a line put in an intro's chant, a
//! chorus taken for another, a word held on over a pause). So the source's
//! line times are a scaffold, not the timing:
//!
//! 1. **Laid on the text** ([`attach`]): a record's synced text and its
//!    plain one are matched word for word; a line of the text whose first
//!    word starts a synced line gets that line's time, and the time after
//!    it ([`crate::Synced`]). A synced text that is not the same text gets
//!    none.
//! 2. **Checked against the recording** ([`check`]): the song is aligned
//!    without them, and the lines' starts compared with theirs: the median
//!    of the differences is the offset between the versions, and the
//!    share of lines within [`AGREE`] of it says whether they fit
//!    ([`Verdict::trusted`]). One that does not fit is passed over, and the
//!    song timed as without.
//! 3. **Holding the words** ([`windows`], [`align`]): where they fit, the
//!    song is aligned again with each line's words costing
//!    ([`crate::ctc::CtcSettings::scaffold`]) to start, and for every
//!    frame, outside their line's window, from [`BEFORE`] before its time
//!    to [`AFTER`] after the next (both moved by the offset). Within the
//!    window the words go where they are heard, so the lines still switch
//!    on our words, not on the source's times.
//! 4. **Not where the voice says otherwise** ([`held`], [`HEARD_LESS`]):
//!    a fitting source still has lines wrong (an intro's lines all synced
//!    at its first second, a hook's four times synced in one), so a line
//!    gets no window where its source gives it less time than its words
//!    take ([`FASTEST`]), where the voice is heard less at its source's
//!    time than where we put it, or where the recogniser's glimpses heard
//!    it where we put it and not there; and a line the window moved to
//!    where the model no longer hears its words surely is let go again.
//!
//! What a recogniser heard holds lines too, whether the source's times fit
//! or not ([`heard_windows`]): a line put in where it was heard
//! ([`crate::repeats`]) is held there, and the lines sung either side of a
//! stretch where words were heard that no line has are held off it, so
//! neither is stretched over it. These hold in every alignment here, the
//! first one too.
//!
//! Measured on 153 songs (`research/lrcscaffold`): of the lines in songs
//! whose times fit, about one in twenty was over 2.5 s from its source's
//! time; where the recogniser's glimpses could tell, the source was right
//! about as often as we were, so it is no authority line by line.

use crate::ctc::{align_held, CtcSettings, Emissions, FrameClock, Hints, LineHold};
use crate::glimpses::GLIMPSE;
use crate::tokens::Vocab;
use crate::words::{common, words, Compared};
use crate::{Line, Lyrics, Synced};

/// The least share of a text's words, and of the synced text's, the two
/// must have in common, in order, for the synced times to be laid on it.
pub const SAME_WORDS: f32 = 0.8;

/// How far, in seconds, a line's start may be from the source's time (with
/// the offset) to agree.
pub const AGREE: f64 = 1.0;

/// The least share of lines that agree for the source's times to fit.
pub const AGREE_LEAST: f32 = 0.6;

/// The fewest lines with times, aligned, for the check to tell.
pub const LEAST_LINES: usize = 8;

/// How far before its source's time (with the offset) a line's window
/// opens, in seconds: the source's times are a second or two off.
pub const BEFORE: f64 = 2.5;

/// How far after the source's next time (with the offset) a line's window
/// closes, in seconds.
pub const AFTER: f64 = 2.0;

/// How far, in seconds, a line's start may be from the source's time (with
/// the offset) to count toward [`Verdict::tight_agree`].
pub const TIGHT_AGREE: f64 = 0.35;

/// The least share of lines within [`TIGHT_AGREE`] for the source's times
/// to count as precise ([`Verdict::precise`]).
pub const PRECISE_AGREE_LEAST: f32 = 0.80;

/// The fewest synced lines compared for [`Verdict::precise`].
pub const PRECISE_LEAST_LINES: usize = 12;

/// The largest median absolute deviation from the offset, in seconds, for
/// [`Verdict::precise`].
pub const PRECISE_MAD: f64 = 0.15;

/// The largest first-third to last-third median drift, in seconds, for
/// [`Verdict::precise`].
pub const PRECISE_DRIFT: f64 = 0.25;

/// How far before a precise source's time (with its offset) a line's window
/// opens, in seconds: tight enough to block reaching back onto an earlier
/// overlapping singer while preserving acoustic onset placement.
pub const PRECISE_BEFORE: f64 = 0.40;

/// How far after a precise source's next line start (with its offset) a line's
/// window closes, in seconds: prevents a line from spilling deep into the next
/// line while still allowing a short held tail.
pub const PRECISE_AFTER: f64 = 0.60;

/// Minimum share of voiced frames over a line's length at a precise source's
/// time for that line's precise window to be kept (guards against a single
/// typo'd timestamp falling on silence).
pub const PRECISE_MIN_VOICED: f64 = 0.10;

/// Lays the line times of `synced` (a synced text of the same song, read
/// with [`Lyrics::parse_text`]) on the lines of `text` as their
/// [`crate::Line::synced`]: the two texts' words matched in order (a
/// longest common subsequence), a line of `text` whose first word is
/// matched to the first of a synced line gets that line's start, and the
/// end of the synced line its last word matched is in. Only when at least
/// [`SAME_WORDS`] of either text's words are matched: otherwise (another
/// text, or one with its repeats written out) none. The number of lines
/// given a time.
pub fn attach(text: &mut Lyrics, synced: &Lyrics) -> usize {
    for line in &mut text.lines {
        line.synced = None;
    }
    let ours = Compared::of(text);
    let theirs = Compared::of(synced);
    let pairs = common(&ours.words, &theirs.words);
    let enough = |n: usize| n > 0 && pairs.len() as f32 >= SAME_WORDS * n as f32;
    if !enough(ours.words.len()) || !enough(theirs.words.len()) {
        return 0;
    }
    let from: Vec<_> = synced.words().map(|(_, w)| w.source_start).collect();
    let mut to: Vec<_> = text.lines.iter_mut().flat_map(|l| &mut l.words).collect();
    for &(i, j) in &pairs {
        if ours.words[i] == theirs.words[j] && to[ours.word[i]].source_start.is_none() {
            to[ours.word[i]].source_start = from[theirs.word[j]];
        }
    }
    let mut pair_of = vec![None; ours.words.len()];
    for &(i, j) in &pairs {
        pair_of[i] = Some(j);
    }
    let mut given = 0;
    let mut i = 0;
    while i < ours.words.len() {
        let line = ours.line[i];
        let next = ours.first_of(line + 1);
        let start = pair_of[i]
            .filter(|&j| theirs.first_of(theirs.line[j]) == j)
            .and_then(|j| synced.lines[theirs.line[j]].synced);
        let last = (i..next).rev().find_map(|k| pair_of[k]);
        if let (Some(start), Some(last)) = (start, last) {
            let end = synced.lines[theirs.line[last]]
                .synced
                .map_or(start.end, |s| s.end);
            text.lines[line].synced = Some(Synced {
                start: start.start,
                end,
            });
            given += 1;
        }
        i = next;
    }
    given
}

/// How a source's line times sit against a song aligned without them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    /// The median of our lines' starts less the source's times, in
    /// seconds: how much later the recording has its lines.
    pub offset: f64,
    /// The share of lines whose start is within [`AGREE`] of the source's
    /// time with the offset.
    pub agree: f32,
    /// The share of lines whose start is within [`TIGHT_AGREE`] of the
    /// source's time with the offset.
    pub tight_agree: f32,
    /// Median absolute deviation of `(ours - theirs) - offset`, in seconds.
    pub mad: f64,
    /// Absolute difference between the median residual of the last third of
    /// lines and the first third of lines, in seconds (0 when under 9 lines).
    pub drift: f64,
    /// How many lines were compared.
    pub lines: usize,
}

impl Verdict {
    /// Whether the source's times fit the recording: [`LEAST_LINES`] lines
    /// compared at least, [`AGREE_LEAST`] of them agreeing.
    pub fn trusted(&self) -> bool {
        self.lines >= LEAST_LINES && self.agree >= AGREE_LEAST
    }

    /// Whether the source's times tightly match this exact recording without
    /// tempo drift or edit mismatches: [`PRECISE_LEAST_LINES`] lines,
    /// [`PRECISE_AGREE_LEAST`] within [`TIGHT_AGREE`], [`Verdict::mad`] within
    /// [`PRECISE_MAD`], and [`Verdict::drift`] within [`PRECISE_DRIFT`].
    pub fn precise(&self) -> bool {
        self.lines >= PRECISE_LEAST_LINES
            && self.tight_agree >= PRECISE_AGREE_LEAST
            && self.mad <= PRECISE_MAD
            && self.drift <= PRECISE_DRIFT
    }
}

/// The median of a non-empty slice of finite numbers (copied and sorted).
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// How the source's line times ([`crate::Line::synced`]) of `free` (a
/// song aligned without them) sit against its lines' starts (each line's
/// first word's); `None` when no line has both.
pub fn check(free: &Lyrics) -> Option<Verdict> {
    let diffs: Vec<f64> = free
        .lines
        .iter()
        .filter_map(|l| Some(l.words.first()?.start? - l.synced?.start))
        .filter(|d| d.is_finite())
        .collect();
    if diffs.is_empty() {
        return None;
    }
    let n = diffs.len();
    let offset = median(&diffs);
    let residuals: Vec<f64> = diffs.iter().map(|d| d - offset).collect();
    let abs_res: Vec<f64> = residuals.iter().map(|r| r.abs()).collect();
    let agree = abs_res.iter().filter(|&&r| r <= AGREE).count();
    let tight_agree = abs_res.iter().filter(|&&r| r <= TIGHT_AGREE).count();
    let mad = median(&abs_res);
    let drift = if n >= 9 {
        let third = n / 3;
        (median(&residuals[n - third..]) - median(&residuals[..third])).abs()
    } else {
        0.0
    };
    Some(Verdict {
        offset,
        agree: agree as f32 / n as f32,
        tight_agree: tight_agree as f32 / n as f32,
        mad,
        drift,
        lines: n,
    })
}

/// When the source has line `k` of `lines` over: its own end, else the
/// next line's time; `None` when neither is known.
pub fn line_end(lines: &[Line], k: usize) -> Option<f64> {
    lines[k].synced?.end.or_else(|| {
        lines[k + 1..]
            .iter()
            .find_map(|l| l.synced)
            .map(|s| s.start)
    })
}

/// Candidate line windows `(lo, hi, theirs)` for `lyrics` on a recording
/// `seconds` long, shifted by [`local_offsets`] with `before` / `after` slack.
fn candidate_windows(
    lyrics: &Lyrics,
    verdict: &Verdict,
    seconds: f64,
    before: f64,
    after: f64,
) -> Vec<Option<(f64, f64, f64)>> {
    let lines = &lyrics.lines;
    let compared = Compared::of(lyrics);
    let offsets = local_offsets(lines, verdict.offset);
    (0..lines.len())
        .map(|k| {
            let synced = lines[k].synced?;
            let end = line_end(lines, k);
            let words = compared.of_line(k).len();
            if end.is_some_and(|e| e - synced.start < words as f64 / FASTEST) {
                return None;
            }
            let theirs = synced.start + offsets[k];
            let lo = theirs - before;
            let hi = end.map_or(f64::INFINITY, |e| e + offsets[k] + after);
            (lo < seconds && hi > 0.0).then_some((lo, hi, theirs))
        })
        .collect()
}

/// For each line of `lyrics` (a recording `seconds` long), the seconds its
/// words are held within by the source's times with `verdict`'s offset:
/// from [`BEFORE`] before its time to [`AFTER`] after its end
/// ([`line_end`]; else no end). `None` for a line the source has no time
/// for, one it gives less time than its words could be sung in
/// ([`FASTEST`]: a run of lines synced together, a second apart, is not
/// when they are sung), and one whose window lies outside the recording
/// (it would squeeze the line into its edge).
pub fn windows(lyrics: &Lyrics, verdict: &Verdict, seconds: f64) -> Vec<Option<(f64, f64)>> {
    candidate_windows(lyrics, verdict, seconds, BEFORE, AFTER)
        .into_iter()
        .map(|w| w.map(|(lo, hi, _)| (lo, hi)))
        .collect()
}

/// For each of `lines`, the offset of its source's synced times from the
/// recording: `global` (the whole song's, [`Verdict::offset`]), but where
/// the lines near it (three either side) that open with a word heard
/// surely ([`crate::CONFIDENT`], not set by hand) agree on another, four
/// of them within [`AGREE`] of their median (a different edit of the song
/// there), that; never moving a line before the line before it.
pub(crate) fn local_offsets(lines: &[Line], global: f64) -> Vec<f64> {
    let mut floor = f64::NEG_INFINITY;
    (0..lines.len())
        .map(|i| {
            let Some(sync) = lines[i].synced else {
                return global;
            };
            let mut offsets: Vec<_> = lines[i.saturating_sub(3)..(i + 4).min(lines.len())]
                .iter()
                .filter_map(|line| {
                    let w = line.words.first()?;
                    if w.confidence < crate::CONFIDENT || w.edit.pin.is_some() {
                        return None;
                    }
                    Some(w.start? - line.synced?.start)
                })
                .collect();
            offsets.sort_by(f64::total_cmp);
            let mut offset = global;
            if offsets.len() >= 4 {
                let median = offsets[offsets.len() / 2];
                if (median - global).abs() > AGREE
                    && offsets
                        .iter()
                        .filter(|x| (**x - median).abs() < AGREE)
                        .count()
                        >= 4
                {
                    offset = median;
                }
            }
            floor = floor.max(sync.start + offset);
            floor - sync.start
        })
        .collect()
}

/// The most words a second a line is sung at (fast rap is about six).
pub const FASTEST: f64 = 8.0;

/// Policy parameters for [`filter_held`]: one constant for coarse scaffolds
/// ([`Holding::COARSE`]) and one for precise scaffolds ([`Holding::PRECISE`]).
#[derive(Clone, Copy)]
struct Holding {
    before: f64,
    after: f64,
    /// Whether `ours` disagrees with `(lo, hi, theirs)`.
    disagree: fn(f64, f64, f64, f64) -> bool,
    /// Whether voice activity `(voice_at_ours, voice_at_theirs)` rejects the
    /// source's slot.
    voice_reject: fn(f64, f64) -> bool,
    /// Attach the shifted synced start to [`LineHold::start`].
    anchor_start: bool,
}

impl Holding {
    const COARSE: Self = Self {
        before: BEFORE,
        after: AFTER,
        disagree: |ours, lo, hi, _| !(lo..=hi).contains(&ours),
        voice_reject: |at_ours, at_theirs| at_theirs + VOICE_MORE < at_ours,
        anchor_start: false,
    };

    const PRECISE: Self = Self {
        before: PRECISE_BEFORE,
        after: PRECISE_AFTER,
        disagree: |ours, _, _, theirs| (ours - theirs).abs() > TIGHT_AGREE,
        voice_reject: |_, at_theirs| at_theirs < PRECISE_MIN_VOICED,
        anchor_start: true,
    };
}

/// Shared line-window filter for [`held`] (coarse) and [`precise_held`]
/// (precise): checks any line `free` placed outside `policy`'s agreement zone
/// against voice activity and recogniser glimpses, returning each kept line's
/// [`LineHold`].
fn filter_held(
    free: &Lyrics,
    verdict: &Verdict,
    hints: &Hints,
    clock: FrameClock,
    policy: Holding,
) -> Vec<Option<LineHold>> {
    let seconds = clock.seconds();
    let candidates = candidate_windows(free, verdict, seconds, policy.before, policy.after);
    let compared = Compared::of(free);
    free.lines
        .iter()
        .zip(candidates)
        .enumerate()
        .map(|(k, (line, cand))| {
            let (lo, hi, theirs) = cand?;
            if let (Some(ours), Some(end)) = (
                line.words.first().and_then(|w| w.start),
                line.words.iter().rev().find_map(|w| w.end),
            ) {
                if (policy.disagree)(ours, lo, hi, theirs) {
                    let length = (end - ours).max(0.5);
                    let voice_at = |at: f64| voiced(&hints.pauses, clock, at, at + length);
                    let voice_reject = (policy.voice_reject)(voice_at(ours), voice_at(theirs));
                    let first = compared.of_line(k);
                    let first = &first[..first.len().min(5)];
                    let heard = |at: f64| heard_near(first, &hints.glimpses, at) >= HEARD_WORDS;
                    let unheard = first.len() >= HEARD_WORDS && heard(ours) && !heard(theirs);
                    if voice_reject || unheard {
                        return None;
                    }
                }
            }
            let start = (policy.anchor_start && (0.0..seconds).contains(&theirs)).then_some(theirs);
            Some(LineHold {
                window: (lo, hi),
                start,
            })
        })
        .collect()
}

/// [`windows`] for the lines of `free` (the song aligned without them),
/// less those of the lines the voice says the source has wrong. A line
/// `free` puts outside its window is left where it is when the voice is
/// heard less where the source has it, over the line's length, than where
/// it was put (by [`VOICE_MORE`] of it, by `hints`' pauses of `clock`'s
/// frames), or when the recogniser's glimpses heard its first words
/// ([`HEARD_WORDS`] of them) near where it was put and not near the
/// source's time. The recording is `clock`'s frames.
pub fn held(
    free: &Lyrics,
    verdict: &Verdict,
    hints: &Hints,
    clock: FrameClock,
) -> Vec<Option<LineHold>> {
    filter_held(free, verdict, hints, clock, Holding::COARSE)
}

/// Tighter line windows and line-start anchors for a source that passes
/// [`Verdict::precise`]: each line's window opens [`PRECISE_BEFORE`] before
/// its synced start (shifted by [`local_offsets`]) and closes
/// [`PRECISE_AFTER`] after its end, and its shifted synced start (when inside
/// `0..seconds`) is kept on [`LineHold::start`] for soft first-word anchoring
/// and unsure-opening flooring. A line is only let go if the source's slot is
/// essentially silent ([`PRECISE_MIN_VOICED`]) or if the recogniser's glimpses
/// explicitly heard its opening words where `free` put it and not near the
/// source's time.
pub(crate) fn precise_held(
    free: &Lyrics,
    verdict: &Verdict,
    hints: &Hints,
    clock: FrameClock,
) -> Vec<Option<LineHold>> {
    filter_held(free, verdict, hints, clock, Holding::PRECISE)
}

/// How much more of a line's length the voice must be heard in where the
/// song aligned without the source's times puts it than where the source
/// has it, for the source's time of that line to be passed over.
pub const VOICE_MORE: f64 = 0.3;

/// How many of a line's first words (in order) a glimpse must hear for the
/// line to be heard there.
pub const HEARD_WORDS: usize = 2;

/// The share of the frames of `clock` from `a` to `b` seconds (rounded
/// outward, [`FrameClock::outward`], within those `pauses` covers) where
/// the voice is heard (not `pauses`); all of them when the pauses are not
/// known.
fn voiced(pauses: &[bool], clock: FrameClock, a: f64, b: f64) -> f64 {
    if pauses.is_empty() {
        return 1.0;
    }
    let frames = FrameClock {
        frames: pauses.len(),
        ..clock
    }
    .outward(a, b);
    if frames.is_empty() {
        return 0.0;
    }
    pauses[frames.clone()].iter().filter(|p| !**p).count() as f64 / frames.len() as f64
}

/// The most of `first` (a line's first words) a glimpse starting near `at`
/// (from a second after it to two before) heard, in order.
fn heard_near(first: &[String], glimpses: &[crate::asr::Part], at: f64) -> usize {
    glimpses
        .iter()
        .filter(|g| g.start - 1.0 <= at && at <= g.start + 2.0)
        .map(|g| common(first, &words(&g.text)).len())
        .max()
        .unwrap_or(0)
}

/// How much more of a line's words a line moved into its window may have
/// not heard surely ([`crate::CONFIDENT`]) than where it was, before it is
/// let go again: held where the model hears nothing of it, its words would
/// only be spread over whatever is there (silence, too).
pub const HEARD_LESS: f32 = 0.25;

/// The lines of `held` (aligned in their windows) moved from where `free`
/// had them and with [`HEARD_LESS`] more of their words not heard surely.
fn heard_less(free: &Lyrics, held: &Lyrics) -> Vec<usize> {
    let unsure = |l: &Line| {
        let n = l
            .words
            .iter()
            .filter(|w| w.confidence < crate::CONFIDENT)
            .count();
        n as f32 / l.words.len().max(1) as f32
    };
    let start = |l: &Line| l.words.first().and_then(|w| w.start);
    (0..free.lines.len())
        .filter(|&k| {
            let (a, b) = (&free.lines[k], &held.lines[k]);
            let moved = match (start(a), start(b)) {
                (Some(x), Some(y)) => (x - y).abs() > AGREE,
                _ => false,
            };
            moved && unsure(b) > unsure(a) + HEARD_LESS
        })
        .collect()
}

/// How far around where a recogniser heard it a line put in is held
/// ([`heard_windows`]), in seconds: a glimpse's edge cuts words.
pub const HEARD_SLACK: f64 = 0.5;

/// For each line of `lyrics`, the seconds what a recogniser heard holds it
/// within ([`crate::Line::heard`]): a line put in where it was heard, from
/// [`HEARD_SLACK`] before there to as long after; the lines sung next to a
/// stretch heard that no line has ([`crate::Line::missing`]), on their side
/// of where it was surely sung ([`heard_core`]), so they are not stretched
/// over it. `None` for the others.
pub fn heard_windows(lyrics: &Lyrics) -> Vec<Option<(f64, f64)>> {
    let lines = &lyrics.lines;
    let mut out: Vec<Option<(f64, f64)>> = (lines.iter())
        .map(|l| {
            let h = l.heard.as_ref().filter(|_| l.is_put_in())?;
            Some((h.start - HEARD_SLACK, h.end + HEARD_SLACK))
        })
        .collect();
    let sung = |l: &Line| !l.words.is_empty();
    for (k, line) in lines.iter().enumerate() {
        let Some(gap) = line.missing() else {
            continue;
        };
        let (from, to) = heard_core(gap);
        if let Some(before) = (0..k).rev().find(|&j| sung(&lines[j])) {
            out[before] = Some(within(out[before], (f64::NEG_INFINITY, from)));
        }
        if let Some(after) = (k + 1..lines.len()).find(|&j| sung(&lines[j])) {
            out[after] = Some(within(out[after], (to, f64::INFINITY)));
        }
    }
    out
}

/// Where the words of a stretch `heard` that no line has were surely sung:
/// from the middle of its first glimpse to the middle of its last (a word
/// heard in a glimpse may be anywhere in it), the middle of it all when it
/// is one.
fn heard_core(heard: &crate::Heard) -> (f64, f64) {
    let half = (GLIMPSE / 2.0).min((heard.end - heard.start) / 2.0);
    (heard.start + half, heard.end - half)
}

/// `window` within `bounds` too, where they meet; else as it was (`bounds`
/// when there was none).
fn within(window: Option<(f64, f64)>, bounds: (f64, f64)) -> (f64, f64) {
    let Some((lo, hi)) = window else {
        return bounds;
    };
    let meet = (lo.max(bounds.0), hi.min(bounds.1));
    if meet.0 < meet.1 {
        meet
    } else {
        (lo, hi)
    }
}

/// `lyrics` aligned to `emissions` ([`align_held`]), held to where a
/// recogniser heard what its lines put in and its marks of words missing
/// stand for ([`heard_windows`]), and to its source's line times where
/// they fit the recording: aligned once without these, checked
/// ([`check`]), and aligned again in their windows ([`held`]) when they fit
/// and `settings` cost anything outside them; the lines then heard less
/// surely than before ([`HEARD_LESS`]) let go, and aligned once more (as
/// without them when that finds no path). `None` when no path fits.
///
/// Where the transcript's sections hold lines ([`Hints::sections`]) and
/// enough lines are synced ([`LEAST_LINES`]), the song is aligned without
/// the sections for the check, and held without them too: a repeated
/// chorus can drag a section's line far enough to reject a source that is
/// right. Where the source's times do not fit, the song is aligned with the
/// sections after all.
pub fn align(
    emissions: &Emissions,
    lyrics: &Lyrics,
    vocab: &Vocab,
    settings: &CtcSettings,
    hints: &Hints,
) -> Option<Lyrics> {
    let heard = heard_windows(lyrics);
    let heard_holds: Vec<Option<LineHold>> =
        heard.iter().map(|w| w.map(LineHold::window)).collect();
    let independent = settings.scaffold > 0.
        && hints.sections.iter().any(Option::is_some)
        && lyrics.lines.iter().filter(|l| l.synced.is_some()).count() >= LEAST_LINES;
    let mut source;
    let checked = if independent {
        source = hints.clone();
        source.sections.clear();
        &source
    } else {
        hints
    };
    let free = align_held(emissions, lyrics, vocab, settings, checked, &heard_holds)?;
    let Some(v) = check(&free).filter(|v| v.trusted() && settings.scaffold > 0.0) else {
        if independent {
            return align_held(emissions, lyrics, vocab, settings, hints, &heard_holds)
                .or(Some(free));
        }
        return Some(free);
    };
    let hints = checked;
    let both = |lines: &[Option<LineHold>]| -> Vec<Option<LineHold>> {
        (lines.iter().zip(&heard))
            .map(|(hold, h)| match (hold, h) {
                (Some(mut hold), Some(h)) => {
                    hold.window = within(Some(hold.window), *h);
                    Some(hold)
                }
                (Some(hold), None) => Some(*hold),
                (None, Some(h)) => Some(LineHold::window(*h)),
                (None, None) => None,
            })
            .collect()
    };
    if settings.policy.precise_scaffold && v.precise() {
        // Precise mode intentionally skips `heard_less`: a swallowed opening
        // word often has lower acoustic confidence in its true slot than on
        // an earlier overlapping singer.
        let holds = precise_held(&free, &v, hints, emissions.clock());
        if holds.iter().all(Option::is_none) {
            return Some(free);
        }
        return Some(
            align_held(emissions, lyrics, vocab, settings, hints, &both(&holds)).unwrap_or(free),
        );
    }
    let mut lines = held(&free, &v, hints, emissions.clock());
    if lines.iter().all(Option::is_none) {
        return Some(free);
    }
    let Some(first) = align_held(emissions, lyrics, vocab, settings, hints, &both(&lines)) else {
        return Some(free);
    };
    let lost = heard_less(&free, &first);
    if lost.is_empty() {
        return Some(first);
    }
    for k in lost {
        lines[k] = None;
    }
    let again = align_held(emissions, lyrics, vocab, settings, hints, &both(&lines));
    Some(again.unwrap_or(free))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctc::tests::{plant_at, planted, FS};
    use crate::ctc::{align_emissions, align_held, align_path, heard, CtcSettings, Hints};
    use crate::tokens::WAV2VEC2_960H;
    use crate::{Line, Source, Timing};

    fn text(lrc: &str) -> Lyrics {
        Lyrics::parse_text(lrc, Source::Lrclib)
    }

    fn synced_of(l: &Lyrics) -> Vec<Option<(f64, Option<f64>)>> {
        l.lines
            .iter()
            .map(|l| l.synced.map(|s| (s.start, s.end)))
            .collect()
    }

    #[test]
    fn a_synced_text_lays_its_times_on_the_same_words() {
        let synced = text(
            "[00:10.00]Hold me close\n[00:14.00]Never let me go\n[00:20.00]\n\
             [00:30.00]Hold me close\n[00:34.50]And now I know\n",
        );
        // Its own lines: each to the next time, a break's too.
        assert_eq!(
            synced_of(&synced),
            [
                Some((10.0, Some(14.0))),
                Some((14.0, Some(20.0))),
                Some((20.0, Some(30.0))),
                Some((30.0, Some(34.5))),
                Some((34.5, None)),
            ]
        );
        // The same words written without times, a line split in two and
        // two joined: a line starting mid-way has none.
        let mut plain = text("Hold me close\nNever let me\ngo\nHold me close, and now I know\n");
        assert_eq!(attach(&mut plain, &synced), 3);
        assert_eq!(
            synced_of(&plain),
            [
                Some((10.0, Some(14.0))),
                Some((14.0, Some(20.0))),
                None,
                Some((30.0, None)),
            ]
        );
    }

    #[test]
    fn a_synced_text_of_other_words_lays_none() {
        let synced = text("[00:10.00]Hold me close\n[00:14.00]Never let me go\n");
        let mut other = text("Show me the way\nTo go home\n");
        assert_eq!(attach(&mut other, &synced), 0);
        assert!(other.lines.iter().all(|l| l.synced.is_none()));
        // Nor one with its chorus written out twice, where a line could be
        // given either time.
        let twice = text(
            "[00:10.00]Hold me close\n[00:14.00]Never let me go\n\
             [00:40.00]Hold me close\n[00:44.00]Never let me go\n",
        );
        let mut once = text("Hold me close\nNever let me go\n");
        assert_eq!(attach(&mut once, &twice), 0);
    }

    /// Lines of one word each: our start and the source's time.
    fn aligned(starts: &[(f64, f64)]) -> Lyrics {
        Lyrics {
            lines: starts
                .iter()
                .map(|&(ours, theirs)| {
                    let mut line = Line::from_text("la");
                    line.words[0].start = Some(ours);
                    line.words[0].end = Some(ours + 0.5);
                    line.synced = Some(Synced {
                        start: theirs,
                        end: None,
                    });
                    line
                })
                .collect(),
            source: Source::Lrclib,
            timing: Timing::default(),
        }
    }

    #[test]
    fn times_that_fit_the_recording_are_trusted_with_their_offset() {
        // A version 2 s later, a line put elsewhere by our timing.
        let mut lines: Vec<(f64, f64)> = (0..10)
            .map(|k| {
                let t = 10.0 + 4.0 * f64::from(k);
                (t + 2.0 + 0.1 * f64::from(k % 3), t)
            })
            .collect();
        lines[6].0 += 15.0;
        let v = check(&aligned(&lines)).unwrap();
        assert!((v.offset - 2.1).abs() < 1e-9, "{v:?}");
        assert_eq!((v.agree, v.lines), (0.9, 10));
        assert!(v.trusted());
    }

    #[test]
    fn times_of_another_version_are_not_trusted() {
        // Its second verse 30 s later than ours, its last chorus 50 s.
        let lines: Vec<(f64, f64)> = (0..12)
            .map(|k| {
                let t = 10.0 + 4.0 * f64::from(k);
                let shift = match k {
                    0..4 => 0.0,
                    4..8 => 30.0,
                    _ => 50.0,
                };
                (t, t + shift)
            })
            .collect();
        let v = check(&aligned(&lines)).unwrap();
        assert!(!v.trusted(), "{v:?}");
        // Too few lines to tell, however well they agree.
        let few: Vec<(f64, f64)> = (0..5).map(|k| (f64::from(k), f64::from(k))).collect();
        let v = check(&aligned(&few)).unwrap();
        assert_eq!(v.agree, 1.0);
        assert!(!v.trusted());
        // Nothing to compare.
        assert_eq!(check(&text("la\nla\n")), None);
    }

    #[test]
    fn a_window_runs_from_before_a_line_to_after_its_end() {
        let mut lyrics = text("[00:10.00]one\n[00:14.00]two\n[00:20.00]three\n");
        lyrics.lines[1].synced = Some(Synced {
            start: 14.0,
            end: None,
        });
        lyrics.lines.push(Line::from_text("four"));
        let v = Verdict {
            offset: 2.0,
            agree: 1.0,
            tight_agree: 1.0,
            mad: 0.0,
            drift: 0.0,
            lines: 10,
        };
        let w = windows(&lyrics, &v, 100.0);
        assert_eq!(w[0], Some((12.0 - BEFORE, 16.0 + AFTER)));
        // No end of its own: the next line's time.
        assert_eq!(w[1], Some((16.0 - BEFORE, 22.0 + AFTER)));
        assert_eq!(w[2], Some((22.0 - BEFORE, f64::INFINITY)));
        assert_eq!(w[3], None);
        // Five words synced to 0.3 s: not when they are sung.
        let squashed = text("[00:10.00]one two three four five\n[00:10.30]six\n[00:12.00]seven\n");
        let w = windows(&squashed, &v, 100.0);
        assert_eq!(w[0], None);
        let (a, b) = w[1].unwrap();
        assert!((a - (12.3 - BEFORE)).abs() < 1e-9 && (b - (14.0 + AFTER)).abs() < 1e-9);
        // Past the recording's end, or all before its start: none.
        let w = windows(&lyrics, &v, 18.0);
        assert!(w[0].is_some() && w[1].is_some());
        assert_eq!(w[2], None, "opens at 19.5 s");
        let early = Verdict { offset: -30.0, ..v };
        assert!(windows(&lyrics, &early, 100.0)[..2]
            .iter()
            .all(Option::is_none));
    }

    #[test]
    fn a_line_put_in_is_held_where_it_was_heard_and_none_over_words_missing() {
        let heard = |start: f64, end: f64| crate::Heard {
            start,
            end,
            text: "what was heard".into(),
        };
        let mut lyrics = text("one\ntwo\n♪\nthree\nfour\n");
        lyrics.lines[1].heard = Some(heard(10.0, 12.0));
        lyrics
            .lines
            .insert(3, Line::missing_words(heard(20.0, 30.0)));
        let w = heard_windows(&lyrics);
        let s = HEARD_SLACK;
        // The words missing surely sung from the middle of their first
        // glimpse to the middle of their last.
        let (from, to) = (20.0 + GLIMPSE / 2.0, 30.0 - GLIMPSE / 2.0);
        assert_eq!(w[0], None);
        // Put in: where it was heard; and, the last line sung before the
        // words missing, not after they surely started.
        assert_eq!(w[1], Some((10.0 - s, 12.0 + s)));
        assert_eq!((w[2], w[3]), (None, None), "a break, the mark");
        // The first line sung after them, not before they surely ended.
        assert_eq!(w[4], Some((to, f64::INFINITY)));
        assert_eq!(w[5], None);
        // A line put in just before them: where it was heard, up to them.
        lyrics.lines[1].heard = Some(heard(19.0, 21.0));
        assert_eq!(heard_windows(&lyrics)[1], Some((19.0 - s, from)));
        // A mark of one glimpse: its middle.
        assert_eq!(heard_core(&heard(20.0, 23.0)), (21.5, 21.5));
        // Nothing heard: no window.
        assert!(heard_windows(&text("one\ntwo\n"))
            .iter()
            .all(Option::is_none));
    }

    #[test]
    fn a_line_the_voice_says_the_source_has_wrong_is_left_free() {
        // Ten lines that agree, but the source has the last at 30 s,
        // where the voice is silent, and the one before it at 26 s, where
        // it is sung but the glimpses heard none of it (they heard it where
        // we put it, at 17 s).
        let mut lines: Vec<(f64, f64)> = (0..10)
            .map(|k| {
                let t = 1.0 + 2.0 * f64::from(k);
                (t, t)
            })
            .collect();
        lines[9].1 = 30.0;
        lines[8].1 = 26.0;
        let mut free = aligned(&lines);
        free.lines[8].words = Line::from_text("come home").words;
        free.lines[8].words[0].start = Some(17.0);
        free.lines[8].words[1].end = Some(17.8);
        let v = check(&free).unwrap();
        assert!(v.trusted(), "{v:?}");
        let mut pauses = vec![false; 2000];
        pauses[1425..1750].fill(true);
        let glimpse = |start: f64, text: &str| crate::asr::Part {
            start,
            end: start + 3.0,
            text: text.into(),
        };
        let hints = Hints {
            pauses,
            glimpses: vec![glimpse(16.5, "Come home."), glimpse(25.5, "Oh.")],
            ..Hints::default()
        };
        let clock = FrameClock {
            frame_seconds: FS,
            frames: 2000,
        };
        let all: Vec<_> = windows(&free, &v, clock.seconds())
            .into_iter()
            .map(|w| w.map(LineHold::window))
            .collect();
        let kept = held(&free, &v, &hints, clock);
        assert_eq!(kept[..8], all[..8]);
        assert!(all[8].is_some() && all[9].is_some());
        assert_eq!((kept[8], kept[9]), (None, None));
        // Nothing heard or measured against them: all kept.
        assert_eq!(held(&free, &v, &Hints::default(), clock), all);
    }

    /// One-word lines sung surely every 2 s from 1 s; the last, "ten",
    /// also heard (more surely than where it is sung, with its letters and
    /// the blanks under them at `weak`, at 19 s) in the outro's echo at
    /// 23 s.
    fn ten_lines(weak: (f32, f32)) -> (crate::ctc::Emissions, Lyrics) {
        const WORDS: [&str; 10] = [
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        ];
        let mut e = planted(1250, &[], 0.9);
        let mut lrc = String::new();
        for (k, word) in WORDS.iter().enumerate() {
            let at = 1.0 + 2.0 * k as f64;
            let frame = (at / FS).round() as usize;
            if k < 9 {
                plant_at(&mut e, word, frame, 0.95, 0.04);
            } else {
                plant_at(&mut e, word, frame, weak.0, weak.1);
            }
            lrc.push_str(&format!("[{}]{word}\n", crate::lrc::format_time(at)));
        }
        plant_at(&mut e, "ten", 1150, 0.7, 0.25);
        lrc.push_str("[00:20.50]\n");
        (e, text(&lrc))
    }

    #[test]
    fn a_word_dragged_into_the_outro_is_held_in_its_line() {
        let (e, lyrics) = ten_lines((0.5, 0.45));
        let settings = CtcSettings::default();
        let free =
            align_emissions(&e, &lyrics, &WAV2VEC2_960H, &settings, &Hints::default()).unwrap();
        assert_eq!(free.lines[9].words[0].start, Some(1150.0 * FS));
        let kept = align(&e, &lyrics, &WAV2VEC2_960H, &settings, &Hints::default()).unwrap();
        let verdict = check(&free).unwrap();
        assert!(
            verdict.trusted() && verdict.offset.abs() < 0.1,
            "{verdict:?}"
        );
        assert_eq!(kept.lines[9].words[0].start, Some(950.0 * FS));
        // The lines that were right stay where they were.
        for k in 0..9 {
            assert_eq!(kept.lines[k].words[0].start, free.lines[k].words[0].start);
        }
        // Without the scaffold's cost, as before.
        let off = CtcSettings {
            scaffold: 0.0,
            ..settings
        };
        let out = align(&e, &lyrics, &WAV2VEC2_960H, &off, &Hints::default()).unwrap();
        assert_eq!(out, free);
    }

    #[test]
    fn a_line_held_where_it_is_hardly_heard_is_let_go() {
        // "ten" barely heard at its source's time, and the scaffold's cost
        // high enough to hold it there all the same: it would not be heard
        // surely there, as it is in the echo.
        let (e, lyrics) = ten_lines((0.1, 0.2));
        let settings = CtcSettings {
            scaffold: 40.0,
            ..CtcSettings::default()
        };
        let free =
            align_emissions(&e, &lyrics, &WAV2VEC2_960H, &settings, &Hints::default()).unwrap();
        let v = check(&free).unwrap();
        let lines: Vec<_> = windows(&free, &v, 25.0)
            .into_iter()
            .map(|w| w.map(LineHold::window))
            .collect();
        let forced = align_held(
            &e,
            &lyrics,
            &WAV2VEC2_960H,
            &settings,
            &Hints::default(),
            &lines,
        )
        .unwrap();
        // Not heard surely, it is timed between its neighbours, in its
        // window.
        let word = &forced.lines[9].words[0];
        let (lo, hi) = lines[9].unwrap().window;
        assert!(word.confidence < crate::CONFIDENT, "{word:?}");
        assert!((lo..hi).contains(&word.start.unwrap()), "{word:?}");
        assert_eq!(heard_less(&free, &forced), [9]);
        let out = align(&e, &lyrics, &WAV2VEC2_960H, &settings, &Hints::default()).unwrap();
        assert_eq!(out.lines[9].words[0].start, Some(1150.0 * FS));
    }

    #[test]
    fn a_reliable_source_is_checked_without_coarse_section_costs() {
        let (e, lyrics) = ten_lines((0.5, 0.45));
        let settings = CtcSettings::default();
        let run = |hints: &Hints| align(&e, &lyrics, &WAV2VEC2_960H, &settings, hints).unwrap();
        let expected = run(&Hints::default());
        assert!(check(&expected).unwrap().trusted());
        let hints = Hints {
            sections: vec![Some((0., 2.)); lyrics.lines.len()],
            ..Hints::default()
        };
        assert_eq!(run(&hints), expected);
    }

    #[test]
    fn times_that_do_not_fit_leave_the_timing_as_it_was() {
        let (e, mut lyrics) = ten_lines((0.5, 0.45));
        // Another version's times: its lines everywhere but where they
        // are sung here.
        let shifts = [0.0, 7.0, 31.0, 3.0, 12.0, 45.0, 22.0, 5.0, 60.0, 0.0, 0.0];
        for (line, shift) in lyrics.lines.iter_mut().zip(shifts) {
            if let Some(s) = &mut line.synced {
                s.start += shift;
                s.end = None;
            }
        }
        let settings = CtcSettings::default();
        let free =
            align_emissions(&e, &lyrics, &WAV2VEC2_960H, &settings, &Hints::default()).unwrap();
        let out = align(&e, &lyrics, &WAV2VEC2_960H, &settings, &Hints::default()).unwrap();
        assert!(!check(&free).unwrap().trusted());
        assert_eq!(out, free);
    }

    #[test]
    fn a_held_note_stays_held_within_its_window() {
        // "go" held from 0.2 s (a sure G) to 4 s (its O), the voice
        // singing on throughout; its line's time 0.5 s, over at 5 s.
        let (g, o) = (
            WAV2VEC2_960H.id('G').unwrap(),
            WAV2VEC2_960H.id('O').unwrap(),
        );
        let e = planted(300, &[(10, g), (200, o)], 0.9);
        let lyrics = text("[00:00.50]go\n[00:05.00]\n");
        let hints = Hints {
            pauses: vec![false; 300],
            ..Hints::default()
        };
        let settings = CtcSettings::default();
        let free = align_emissions(&e, &lyrics, &WAV2VEC2_960H, &settings, &hints).unwrap();
        let verdict = Verdict {
            offset: 0.0,
            agree: 1.0,
            tight_agree: 1.0,
            mad: 0.0,
            drift: 0.0,
            lines: 10,
        };
        let lines: Vec<_> = windows(&lyrics, &verdict, 6.0)
            .into_iter()
            .map(|w| w.map(LineHold::window))
            .collect();
        let kept = align_held(&e, &lyrics, &WAV2VEC2_960H, &settings, &hints, &lines).unwrap();
        let word = &kept.lines[0].words[0];
        assert_eq!((word.start, word.end), (Some(10.0 * FS), Some(201.0 * FS)));
        assert_eq!(kept, free);
    }

    #[test]
    fn a_song_held_on_no_line_is_aligned_as_without_its_times() {
        // Every cost there is: pauses, pins, glimpses.
        let (e, lyrics) = ten_lines((0.5, 0.45));
        let settings = CtcSettings::default();
        let hints = Hints {
            pauses: (0..e.frames()).map(|f| f % 97 < 5).collect(),
            windows: vec![Some((0.0, 25.0)); 10],
            glimpses: vec![crate::asr::Part {
                start: 14.5,
                end: 17.5,
                text: "Seven, eight.".into(),
            }],
            ..Hints::default()
        };
        // Held nowhere, the alignment align skips is the one without the
        // source's times, to the bit.
        let free = align_path(&e, &lyrics, &WAV2VEC2_960H, &settings, &hints, &[]).unwrap();
        let nowhere = vec![None; lyrics.lines.len()];
        let again = align_path(&e, &lyrics, &WAV2VEC2_960H, &settings, &hints, &nowhere).unwrap();
        assert_eq!(again, free);
        let heard = |path| heard(&e, &lyrics, &WAV2VEC2_960H, path).to_bits();
        assert_eq!(heard(&again.1), heard(&free.1));
        // A source whose every line is synced too fast to be sung there
        // fits, holds no line, and leaves the song as without it.
        let mut squeezed = lyrics.clone();
        for line in &mut squeezed.lines {
            if line.is_break {
                line.synced = None;
            } else if let Some(s) = &mut line.synced {
                s.end = Some(s.start + 0.01);
            }
        }
        let free = align_held(&e, &squeezed, &WAV2VEC2_960H, &settings, &hints, &[]).unwrap();
        let v = check(&free).unwrap();
        assert!(v.trusted(), "{v:?}");
        assert!(held(&free, &v, &hints, e.clock())
            .iter()
            .all(Option::is_none));
        let out = align(&e, &squeezed, &WAV2VEC2_960H, &settings, &hints).unwrap();
        assert_eq!(out, free);
    }

    #[test]
    fn precise_verdict_requires_tight_agreement_low_mad_and_low_drift() {
        // 14 lines with constant +0.30 s offset, ±0.08 s jitter, and 2 outliers:
        // 12/14 = 85.7% <= 0.35 s, MAD ~ 0.08 s, drift ~ 0.0 s -> precise.
        let mut lines: Vec<(f64, f64)> = (0..14)
            .map(|k| {
                let t = 5.0 + 3.0 * f64::from(k);
                let jitter = if k % 2 == 0 { 0.08 } else { -0.08 };
                (t + 0.30 + jitter, t)
            })
            .collect();
        lines[5].0 -= 1.2;
        lines[11].0 -= 0.9;
        let v = check(&aligned(&lines)).unwrap();
        assert!(v.trusted() && v.precise(), "{v:?}");

        // Too few lines (< 12): trusted, not precise.
        let short = check(&aligned(&lines[..10])).unwrap();
        assert!(short.trusted() && !short.precise(), "{short:?}");

        // High MAD (~0.20 s) even with >= 80% <= 0.35 s: not precise.
        let noisy: Vec<(f64, f64)> = (0..14)
            .map(|k| {
                let t = 5.0 + 3.0 * f64::from(k);
                let jitter = if k % 2 == 0 { 0.20 } else { -0.20 };
                (t + jitter, t)
            })
            .collect();
        let v = check(&aligned(&noisy)).unwrap();
        assert!(v.trusted() && !v.precise(), "{v:?}");

        // Linear drift (+0.50 s from start to end): not precise.
        let drifting: Vec<(f64, f64)> = (0..15)
            .map(|k| {
                let t = 5.0 + 3.0 * f64::from(k);
                let shift = -0.25 + 0.50 * f64::from(k) / 14.0;
                (t + shift, t)
            })
            .collect();
        let v = check(&aligned(&drifting)).unwrap();
        assert!(v.trusted() && !v.precise(), "{v:?}");
    }

    #[test]
    fn precise_scaffold_pulls_weak_early_line_start_and_skips_silent_slot() {
        // 14 lines, 3 s apart. Lines 0..13 (except line 12) are heard cleanly
        // right at their synced times; line 12 has its weak first word ("but")
        // echoed 1.2 s early (inside coarse BEFORE = 2.5 s) while "now" is
        // sung at its synced time + 0.3 s.
        let n = 14usize;
        let frames = n * 150 + 200;
        let mut e = planted(frames, &[], 0.9);
        let mut lrc = String::new();
        for k in 0..n {
            let t = 2.0 + 3.0 * k as f64;
            let f = (t / FS).round() as usize;
            let mins = (t / 60.0).floor() as u32;
            let secs = t - f64::from(mins) * 60.0;
            if k == 12 {
                lrc.push_str(&format!("[{mins:02}:{secs:05.2}]but now\n"));
                // Decoy "but" 1.2 s early (above CONFIDENT so coarse keeps it),
                // strong "now" at t + 0.30 s.
                plant_at(&mut e, "but", f - 60, 0.50, 0.9);
                plant_at(&mut e, "now", f + 15, 0.90, 0.9);
            } else {
                lrc.push_str(&format!("[{mins:02}:{secs:05.2}]sing now\n"));
                plant_at(&mut e, "sing", f, 0.90, 0.9);
                plant_at(&mut e, "now", f + 20, 0.90, 0.9);
            }
        }
        let lyrics = text(&lrc);
        let hints = Hints {
            pauses: vec![false; frames],
            ..Hints::default()
        };

        // Coarse scaffold (v44): 1.2 s early sits inside BEFORE = 2.5 s, so
        // line 12 starts at the decoy (~36.8 s instead of 38.0 s).
        let mut coarse_settings = CtcSettings::default();
        coarse_settings.policy.precise_scaffold = false;
        let coarse = align(&e, &lyrics, &WAV2VEC2_960H, &coarse_settings, &hints).unwrap();
        let target = 2.0 + 3.0 * 12.0;
        let coarse_start = coarse.lines[12].words[0].start.unwrap();
        assert!(
            coarse_start < target - 0.8,
            "expected coarse to grab early decoy: {coarse_start}"
        );

        // Precise scaffold (v45): pulls line 12's start cleanly into the
        // synced slot near `target`.
        let precise_settings = CtcSettings::default();
        let precise = align(&e, &lyrics, &WAV2VEC2_960H, &precise_settings, &hints).unwrap();
        let precise_start = precise.lines[12].words[0].start.unwrap();
        assert!(
            (precise_start - target).abs() <= 0.35,
            "expected precise scaffold near {target}, got {precise_start}"
        );

        // When the synced slot is silent, precise_held drops that line's window.
        let mut silent_hints = hints.clone();
        let slot_start = (target / FS).round() as usize;
        for p in &mut silent_hints.pauses[slot_start..(slot_start + 80).min(frames)] {
            *p = true;
        }
        let v = check(&coarse).unwrap();
        assert!(v.precise(), "{v:?}");
        let holds = precise_held(&coarse, &v, &silent_hints, e.clock());
        assert_eq!(holds[12], None);
    }
}
