//! The words' times chosen jointly, on the singing's grid: for each word,
//! the times the steps after the path proposed for it (the notes, the
//! recogniser's phrases, the letters' boundaries, the refrains), each
//! judged on its own, never on another's choice; the best whole sequence
//! of them in order, words left out where nothing fits, is what the lyrics
//! keep ([`resolve`]).

use crate::policy::Policy;
use crate::singing::{Track, FPS};
use crate::{Lyrics, Word, WordAt};

/// A word's start and end, in seconds.
type Span = (f64, f64);

/// The shortest a word is, in seconds: a frame of the singing's grid.
const FRAME: f64 = 1. / FPS;

/// How much shorter than [`FRAME`], in seconds, a span may be: rounding.
const ROUNDING: f64 = 1e-8;

/// What a span costs that starts later than its proposal while the path
/// heard the word's letters start later still ([`Word::raw`]): an attack
/// cut.
const CLIPPED_ATTACK: f64 = 1.;

/// What a span costs that starts outside the window a recogniser heard
/// the word in, where its proposal started inside it.
const LEFT_HEARD: f64 = 1.;

/// What leaving a word out costs: more than any span that fits it.
const OMIT: f64 = 4.;

/// What leaving out a word a recogniser heard costs besides [`OMIT`].
const OMIT_HEARD: f64 = 1.;

/// What a word's own spans (as the steps fitted it, and as the path had
/// it) cost before any other's proposal for it.
const OWN_PRIOR: f64 = 1.;

/// The words in a row that make a run moved off its letters
/// ([`preserve_runs`]).
const RUN: usize = 4;

/// The longest a word of such a run is on the path, in seconds.
const RUN_WORD_LONGEST: f64 = 0.6;

/// How far, in seconds, the words of such a run are moved off where the
/// path heard them (all by about as much: within this of each other).
const RUN_DRIFT: f64 = 0.5;

/// The longest gap, in seconds, between two words of such a run.
const RUN_GAP: f64 = 0.25;

/// How far, in seconds, a word of such a run is held on to the next.
const RUN_HOLD: f64 = 0.08;

/// What a proposal costs besides for a word of such a run, when it is
/// [`RUN_DRIFT`] or more from where the path heard it.
const DRIFTED: f64 = 1.;

/// One proposal for a word's times.
#[derive(Clone, Copy)]
struct Candidate<'a> {
    /// Its start and end.
    span: Span,
    /// The word as its step timed it (its letters).
    word: &'a Word,
    /// What it costs before anything else.
    prior: f64,
    /// Whether it is where the path heard the word ([`Word::raw`]).
    raw: bool,
}

/// A word the choice times, with its proposals.
struct Row<'a> {
    at: WordAt,
    word: &'a Word,
    choices: Vec<Candidate<'a>>,
    /// Where a recogniser heard it start, if it did.
    anchor: Option<Span>,
    /// The latest it may end: the next word set by hand's start, or the
    /// end of the singing.
    ceiling: f64,
}

impl<'a> Row<'a> {
    /// `word`'s `span` among the proposals, at `prior`, where it is a frame
    /// long at least.
    fn add(&mut self, word: &'a Word, span: Option<Span>, prior: f64, raw: bool) {
        if let Some((a, b)) =
            span.filter(|(a, b)| a.is_finite() && b.is_finite() && b - a >= FRAME - ROUNDING)
        {
            self.choices.push(Candidate {
                span: (a, b),
                word,
                prior,
                raw,
            });
        }
    }

    /// Whether `t` is within where a recogniser heard the word start.
    fn heard(&self, t: f64) -> bool {
        self.anchor.is_some_and(|(a, b)| a <= t && t < b)
    }

    /// What `(a, b)`, proposal `c` cut to fit, costs; `None` where it may
    /// not be: shorter than a frame, or silent where no recogniser heard
    /// it. Relative costs, not probabilities: cutting into the letters
    /// costs more than trimming a held end nothing supports.
    fn cost(&self, track: &Track, c: Candidate, (a, b): Span) -> Option<f64> {
        if b - a < FRAME - ROUNDING || (track.silent(a, b) && !self.heard(a)) {
            return None;
        }
        let (start, end) = c.span;
        let trim = ((a - start) + (end - b)) / (end - start);
        let clipped_attack = if a > start && self.word.raw.is_some_and(|(lo, _)| lo > a) {
            CLIPPED_ATTACK
        } else {
            0.
        };
        let lost = self.word.raw.map_or(0., |(lo, hi)| {
            let retained = (hi.min(b) - lo.max(a)).max(0.);
            (1. - retained / (hi - lo).max(FRAME)).clamp(0., 1.)
        });
        let recognition = if self.heard(start) && !self.heard(a) {
            LEFT_HEARD
        } else {
            0.
        };
        Some(c.prior + trim + lost * f64::from(self.word.confidence) + recognition + clipped_attack)
    }
}

/// One step of the choice: a word's span (or none: left out), the step it
/// follows on from, where the words so far end, and their cost.
#[derive(Clone, Copy)]
struct Step<'a> {
    from: usize,
    end: f64,
    loss: f64,
    chosen: Option<(Candidate<'a>, Span)>,
}

/// The cheapest steps through `rows`, one a row. At a given end only the
/// cheapest of the words so far can win, so one is kept an end; the
/// earlier ones are kept for spans that overlap (cut to start after
/// them), leaving out a word among them. Past a gap, all the words so far
/// ending before every later start are alike.
fn search<'a>(rows: &[Row<'a>], track: &Track) -> Vec<Step<'a>> {
    let mut layers = vec![vec![Step {
        from: 0,
        end: 0.,
        loss: 0.,
        chosen: None,
    }]];
    let mut suffix = vec![f64::INFINITY; rows.len() + 1];
    for (i, row) in rows.iter().enumerate().rev() {
        suffix[i] = row
            .choices
            .iter()
            .map(|c| c.span.0)
            .fold(suffix[i + 1], f64::min);
    }
    for (i, row) in rows.iter().enumerate() {
        let mut next = Vec::new();
        // Any following row can be the next retained word. Suffix
        // minima let the scan stop as soon as no later start overlaps.
        let latest = row
            .choices
            .iter()
            .map(|c| c.span.1.min(row.ceiling))
            .fold(0., f64::max);
        let count = suffix[i + 1..].partition_point(|&start| start < latest);
        let following = rows[i + 1..]
            .iter()
            .take(count)
            .flat_map(|r| &r.choices)
            .map(|c| c.span.0);
        for (from, prev) in layers[i].iter().enumerate() {
            if let Some(pin) = row.word.edit.pin {
                let c = Candidate {
                    span: pin,
                    word: row.word,
                    prior: 0.,
                    raw: false,
                };
                next.push(Step {
                    from,
                    end: pin.1,
                    loss: prev.loss,
                    chosen: Some((c, pin)),
                });
                continue;
            }
            next.push(Step {
                from,
                end: prev.end,
                loss: prev.loss + OMIT + f64::from(row.anchor.is_some()) * OMIT_HEARD,
                chosen: None,
            });
            for &c in &row.choices {
                let start = c.span.0.max(prev.end);
                let end = c.span.1.min(row.ceiling);
                for stop in
                    std::iter::once(end).chain(following.clone().filter(|&t| start < t && t < end))
                {
                    let span = (start, stop);
                    if let Some(cost) = row.cost(track, c, span) {
                        next.push(Step {
                            from,
                            end: stop,
                            loss: prev.loss + cost,
                            chosen: Some((c, span)),
                        });
                    }
                }
            }
        }
        let key = |s: &Step| s.end.max(suffix[i + 1]);
        next.sort_by(|a, b| key(a).total_cmp(&key(b)).then(a.loss.total_cmp(&b.loss)));
        next.dedup_by(|a, b| key(a) == key(b));
        layers.push(next);
    }
    let mut at = 0;
    let mut path = vec![];
    for layer in layers[1..].iter().rev() {
        path.push(layer[at]);
        at = layer[at].from;
    }
    path.reverse();
    path
}

/// The filling-in between two sure words far apart can move a whole run
/// of short words off their own letters: each word of a run of [`RUN`]
/// such words, sung (short, not silent, where a recogniser heard it),
/// moved by about as much ([`RUN_DRIFT`]) and close together ([`RUN_GAP`]),
/// offered its own letters' span as a proposal at no cost, its other
/// proposals that far off costing [`DRIFTED`] more; the words set by hand
/// and the costs of overlapping kept as for any other.
fn preserve_runs(rows: &mut [Row], track: &Track) {
    if track.0.is_empty() {
        return;
    }
    let drift = |r: &Row| -> Option<f64> {
        let w = r.word;
        let (a, b) = w.raw?;
        if w.omitted
            || w.edit.pin.is_some()
            || w.edit.pitch.is_some()
            || !(FRAME..=RUN_WORD_LONGEST).contains(&(b - a))
            || track.silent(a, b)
            || r.anchor.is_some() && !r.heard(a)
        {
            return None;
        }
        let d = a - w.start?;
        (d.abs() >= RUN_DRIFT).then_some(d)
    };
    let mut supported = vec![false; rows.len()];
    for (i, seq) in rows.windows(RUN).enumerate() {
        let Some(first) = drift(&seq[0]) else {
            continue;
        };
        if seq
            .iter()
            .all(|r| drift(r).is_some_and(|d| (d - first).abs() < RUN_DRIFT))
            && seq.windows(2).all(|pair| {
                let gap = pair[1].word.raw.unwrap().0 - pair[0].word.raw.unwrap().1;
                (0.0..=RUN_GAP).contains(&gap)
            })
        {
            supported[i..i + RUN].fill(true);
        }
    }
    for (i, marked) in supported.into_iter().enumerate() {
        if !marked {
            continue;
        }
        let next = rows.get(i + 1).and_then(|r| r.word.raw);
        let row = &mut rows[i];
        let (a, b) = row.word.raw.unwrap();
        let end = next.map_or(b, |(t, _)| t.clamp(b, b + RUN_HOLD));
        row.add(row.word, Some((a, end)), 0., true);
        for choice in &mut row.choices {
            if (choice.span.0 - a).abs() >= RUN_DRIFT {
                choice.prior += DRIFTED;
            }
        }
    }
}

/// The lead words of `base` timed by the best whole sequence of spans in
/// order ([`search`]): for each word, its own spans (as the steps fitted
/// it, and as the path had it), and those `proposals` (other steps'
/// timings of the same lyrics) have for it where they differ, none for a
/// word whose pitch was set by hand; a word set by hand keeps its times,
/// and no word ends after the start of the next one set by hand or after
/// the singing (`track`'s end). A word a recogniser heard start within
/// `windows` (one a word of the lyrics) costs more to leave out or to move
/// out of it. A word no span fits is left out ([`Word::omitted`]). Where
/// `policy` keeps runs ([`Policy::keep_runs`]), a run of short words moved
/// off its letters is offered them back ([`preserve_runs`]).
pub(crate) fn resolve(
    base: &mut Lyrics,
    track: &Track,
    windows: &[Option<Span>],
    proposals: &[&Lyrics],
    policy: &Policy,
) {
    let limit = if track.0.is_empty() {
        f64::INFINITY
    } else {
        track.0.len() as f64 / FPS
    };
    let mut rows = vec![];
    for (i, (at, w)) in base.words().enumerate() {
        if w.backing || w.edit.not_sung {
            continue;
        }
        let mut row = Row {
            at,
            word: w,
            choices: vec![],
            anchor: windows.get(i).copied().flatten(),
            ceiling: limit,
        };
        if let Some(pin) = w.edit.pin {
            row.add(w, Some(pin), 0., false);
        } else {
            let fitted = w.start.zip(w.end);
            if w.edit.pitch.is_none() {
                for proposal in proposals {
                    let p = &proposal[at];
                    let span = p.start.zip(p.end);
                    if !p.omitted && span != fitted {
                        row.add(p, span, 0., false);
                    }
                }
            }
            if !w.omitted {
                let prior = if row.choices.is_empty() || track.0.is_empty() {
                    0.
                } else {
                    OWN_PRIOR
                };
                row.add(w, fitted, prior, false);
                row.add(w, w.raw, OWN_PRIOR, true);
            }
        }
        // Independent proposals must not acquire weight by repetition
        // or order. Prefer the fitted span on an otherwise exact tie.
        row.choices.sort_by(|a, b| {
            let key = |c: &Candidate| (c.raw, c.word.start != w.start || c.word.end != w.end);
            key(a)
                .cmp(&key(b))
                .then(a.span.0.total_cmp(&b.span.0))
                .then(a.span.1.total_cmp(&b.span.1))
        });
        row.choices.dedup_by(|a, b| a.span == b.span);
        rows.push(row);
    }
    if policy.keep_runs {
        preserve_runs(&mut rows, track);
    }
    let mut cap = limit;
    for row in rows.iter_mut().rev() {
        row.ceiling = cap;
        if let Some((a, _)) = row.word.edit.pin {
            cap = a;
        }
    }
    let path = search(&rows, track);
    let mut result = Vec::with_capacity(path.len());
    for (row, step) in rows.into_iter().zip(path) {
        let mut w = row.word.clone();
        if !w.keep_pin() {
            if let Some((c, (a, b))) = step.chosen {
                w.letters = c.word.letters.clone();
                if c.raw {
                    w.letters.clear();
                }
                for t in &mut w.letters {
                    *t = (*t - (a - c.span.0) as f32).max(0.);
                }
                w.start = Some(a);
                w.end = Some(b);
                w.omitted = false;
                w.clip_letters();
            } else {
                w.omitted = true;
                w.start = None;
                w.end = None;
                w.letters.clear();
            }
        }
        result.push((row.at, w));
    }
    for (at, w) in result {
        base[at] = w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctc::tests::lyrics;
    use crate::singing::Frame;

    /// `lyrics` resolved on `track` with nothing proposed but their own
    /// spans.
    fn alone(lyrics: &mut Lyrics, track: &Track, windows: &[Option<Span>]) {
        resolve(lyrics, track, windows, &[], &Policy::LATEST);
    }

    /// A track of `frames` frames, all sung.
    fn sung(frames: usize) -> Track {
        Track(vec![
            Frame {
                active: 1.,
                ..Frame::default()
            };
            frames
        ])
    }

    #[test]
    fn preserve_a_displaced_run_but_not_across_a_pin() {
        let mut text = lyrics(&["one two three four"]);
        for (i, w) in text.lines[0].words.iter_mut().enumerate() {
            let t = i as f64 * 0.2;
            w.start = Some(t);
            w.end = Some(t + 0.16);
            w.raw = Some((t + 1.2, t + 1.34));
        }
        let track = sung(300);
        let mut heard = text.clone();
        let mut pinned = text.clone();
        pinned.lines[0].words[1].pin_to(0.2, 0.36);
        alone(&mut text, &track, &[]);
        alone(&mut pinned, &track, &[]);
        alone(&mut heard, &track, &[None, Some((0., 0.4))]);
        for (i, w) in text.lines[0].words.iter().enumerate() {
            let t = i as f64 * 0.2;
            assert_eq!(w.start, Some(t + 1.2));
            assert_eq!(heard.lines[0].words[i].start, Some(t));
        }
        assert_eq!(pinned.lines[0].words[0].start, Some(0.));
    }

    #[test]
    fn a_skipped_row_does_not_block_clipping_a_sustain() {
        let mut l = lyrics(&["one two three"]);
        let w = &mut l.lines[0].words;
        w[0].start = Some(0.);
        w[0].end = Some(2.);
        w[1].omitted = true;
        w[2].start = Some(1.);
        w[2].end = Some(1.5);
        alone(&mut l, &Track::default(), &[]);
        let w = &l.lines[0].words;
        assert_eq!(w[0].end, Some(1.));
        assert!(w[1].omitted);
        assert_eq!(w[2].start, Some(1.));
    }

    #[test]
    fn no_evidence_keeps_the_fitted_span_in_either_order() {
        let line = |start| {
            let mut l = lyrics(&["one"]);
            l.lines[0].words[0].start = Some(start);
            l.lines[0].words[0].end = Some(3.);
            l
        };
        let (a, b) = (line(1.), line(2.));
        for proposals in [[&a, &b], [&b, &a]] {
            let mut l = line(0.);
            resolve(&mut l, &Track::default(), &[], &proposals, &Policy::LATEST);
            assert_eq!(l.lines[0].words[0].start, Some(0.));
        }
    }

    #[test]
    fn an_early_note_proposal_does_not_consume_a_supported_neighbour() {
        let mut l = lyrics(&["one two"]);
        let w = &mut l.lines[0].words[0];
        w.raw = Some((0.1, 0.2));
        w.start = Some(0.1);
        w.end = Some(0.25);
        w.confidence = 1.;
        let w = &mut l.lines[0].words[1];
        w.raw = Some((0.3, 0.45));
        w.start = Some(0.1);
        w.end = Some(0.45);
        w.confidence = 1.;
        alone(&mut l, &Track::default(), &[]);
        let w = &l.lines[0].words;
        assert!(w.iter().all(Word::is_timed));
        assert!(w[0].end <= w[1].start);
    }

    #[test]
    fn distinct_raw_intervals_can_rescue_a_collapsed_shared_attack() {
        let mut l = lyrics(&["we sing"]);
        let words = &mut l.lines[0].words;
        words[0].raw = Some((0.2, 0.26));
        words[1].raw = Some((0.28, 0.4));
        for w in words.iter_mut() {
            w.start = Some(0.1);
            w.end = Some(0.1);
        }
        words[1].end = Some(0.48);
        alone(&mut l, &sung(50), &[]);
        assert_eq!(l.lines[0].words[0].end, Some(0.26));
        assert_eq!(l.lines[0].words[1].start, Some(0.28));
    }

    #[test]
    fn retain_a_quiet_recognised_word_under_a_sustain() {
        let mut l = lyrics(&["one two"]);
        let words = &mut l.lines[0].words;
        words[0].start = Some(0.);
        words[0].end = Some(2.);
        words[1].raw = Some((1., 1.2));
        words[1].start = Some(1.);
        words[1].end = Some(1.);
        let mut track = Track(vec![Frame::default(); 200]);
        track.0[10].active = 1.;
        alone(&mut l, &track, &[None, Some((0.9, 1.3))]);
        let w = &l.lines[0].words;
        assert_eq!(w[0].end, Some(1.));
        assert_eq!(w[1].start.zip(w[1].end), w[1].raw);
        assert!(!w[1].omitted);
    }

    #[test]
    fn silence_and_pins_bound_lead_targets() {
        let mut l = lyrics(&["one two three four"]);
        for (i, w) in l.lines[0].words.iter_mut().enumerate() {
            w.start = Some(i as f64);
            w.end = Some(i as f64 + 1.);
        }
        l.lines[0].words[1].pin_to(0.75, 2.25);
        let mut track = Track(vec![Frame::default(); 400]);
        track.0[10].active = 1.;
        track.0[240].active = 1.;
        alone(&mut l, &track, &[]);
        let w = &l.lines[0].words;
        assert_eq!(w[0].end, Some(0.75));
        assert_eq!(w[1].start.zip(w[1].end), w[1].edit.pin);
        assert_eq!(w[2].start, Some(2.25));
        assert!(w[3].omitted && !w[3].is_timed());
    }
}
