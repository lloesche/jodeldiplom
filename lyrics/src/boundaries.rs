//! Where a word's boundaries may be, given where the path put it: every
//! way its letters fit between its lead neighbours summed, over its
//! pronunciations too ([`visit`]); the uncertainty of the word's edges
//! where the song-wide path chose to sing it, never of which rendition it
//! is. A word's start moved by it where the path was unsure ([`refine`]).
use std::ops::Range;

use crate::{
    ctc::Emissions,
    singing::{Frame, Track},
    tokens::{normalize, Vocab},
    Lyrics, Word, WordAt,
};

/// Where a word's boundary may be: a probability a frame of the
/// emissions, the frames in order.
#[derive(Debug)]
pub struct Distribution {
    /// When the first frame is, in seconds.
    pub first: f64,
    /// The seconds from one frame to the next.
    pub step: f64,
    /// Each frame's probability; they add up to one.
    pub mass: Vec<f32>,
}
impl Distribution {
    /// The earliest time by which the probability adds up to `q`.
    pub fn quantile(&self, q: f32) -> f64 {
        let mut left = q.clamp(f32::EPSILON, 1.);
        for (i, p) in self.mass.iter().enumerate() {
            left -= p;
            if left <= 0. || i + 1 == self.mass.len() {
                return self.first + i as f64 * self.step;
            }
        }
        self.first
    }
}

/// The log of the sum of the probabilities whose logs are `a` and `b`.
fn add(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

// Alternatives are written in the acoustic model's alphabet. Preserve the
// source spelling as the preferred path. Never rewrite displayed lyrics.
fn readings(s: &str) -> Vec<String> {
    let mut out = vec![s.to_owned()];
    let reduced = s.replace("PH", "F").replace("CK", "K").replace('\'', "");
    if reduced != s {
        out.push(reduced);
    }
    if let Some(root) = s.strip_suffix("ING").filter(|r| !r.is_empty()) {
        out.push(format!("{root}IN"));
    }
    if s.starts_with('H')
        && s.len() > 1
        && s[1..].chars().all(|c| matches!(c, 'A' | 'E' | 'O' | 'U'))
    {
        out.push(s[1..].into());
    }
    let mut held = String::new();
    for c in s.chars() {
        if !"AEIOU".contains(c) || !held.ends_with(c) {
            held.push(c);
        }
    }
    if held != s {
        out.push(held);
    }
    out
}

struct Observation {
    frame: usize,
    outside: f32,
    cue: f32,
    sustain: f32,
}

// Before entry and after exit a frame can belong to an instrumental
// interval (blank), or to an untranscribed singer (any nonblank).
fn observe(e: &Emissions, v: &Vocab, i: usize, x: Frame) -> Observation {
    let blank = e.at(i, v.blank);
    let voice = x.active * 0.15;
    let outside = add(
        blank + (1. - voice).ln(),
        voice.ln() + (-blank.exp_m1()).max(0.).ln(),
    );
    Observation {
        frame: i,
        outside,
        cue: 1.5 * x.attack - 3. * (1. - x.active),
        sustain: if x.pitch.is_some() { 0.9 } else { 0. },
    }
}

// Backward CTC recursion. At each frame, combine the suffix starting
// with token one with the exclusive outside prefix. Reverse both axes
// for the last token. Repeated adjacent tokens require a blank.
fn accumulate(
    e: &Emissions,
    v: &Vocab,
    obs: &[Observation],
    ids: &[u32],
    prior: f32,
    mass: &mut [f32],
) {
    let n = ids.len() * 2;
    let mut next = vec![f32::NEG_INFINITY; n + 1];
    let mut now = next.clone();
    next[n] = 0.;
    let mut prefix = vec![prior];
    for x in obs {
        prefix.push(prefix.last().unwrap() + x.outside);
    }
    let mut tail = 0.;
    for (i, x) in obs.iter().enumerate().rev() {
        for j in (0..n).rev() {
            let id = ids[j / 2];
            if j % 2 == 1 {
                now[j] = e.at(x.frame, v.blank) + add(next[j], next[j + 1]);
                continue;
            }
            let mut leave = if j + 2 == n { tail } else { next[j + 1] };
            if j + 2 < n && id != ids[j / 2 + 1] {
                leave = add(leave, next[j + 2]);
            }
            let token = e.at(x.frame, id) + x.cue;
            // Pitched vowel self-loops are less costly than consonant
            // self-loops. Every entry and exit still emits a real token.
            let stay = if matches!(v.tokens[id as usize], "A" | "E" | "I" | "O" | "U") {
                x.sustain
            } else {
                0.
            };
            now[j] = token + add(stay + next[j], leave);
            if j == 0 {
                mass[i] = add(mass[i], prefix[i] + now[j]);
            }
        }
        tail += x.outside;
        std::mem::swap(&mut now, &mut next);
    }
}

fn marginal(
    e: &Emissions,
    v: &Vocab,
    track: &Track,
    w: &Word,
    range: std::ops::Range<usize>,
    end: bool,
) -> Option<Distribution> {
    if range.is_empty() || range.len() > 400 {
        return None;
    }
    let mut frames: Vec<_> = range
        .clone()
        .map(|i| {
            let t = e.clock().time(i);
            observe(
                e,
                v,
                i,
                *track.0.get(track.index(t)).unwrap_or(&Frame::default()),
            )
        })
        .collect();
    if end {
        frames.reverse();
    }
    let mut mass = vec![f32::NEG_INFINITY; frames.len()];
    let spelling = normalize(&w.text)?;
    if spelling.len() > 64 {
        return None;
    }
    for (k, s) in readings(&spelling).iter().enumerate() {
        let Some(mut ids) = s.chars().map(|c| v.id(c)).collect::<Option<Vec<_>>>() else {
            continue;
        };
        if end {
            ids.reverse();
        }
        accumulate(
            e,
            v,
            &frames,
            &ids,
            if k == 0 { 0. } else { -2.5 },
            &mut mass,
        );
    }
    let z = mass.iter().copied().fold(f32::NEG_INFINITY, add);
    if !z.is_finite() {
        return None;
    }
    for p in &mut mass {
        *p = (*p - z).exp();
    }
    if end {
        mass.reverse();
    }
    Some(Distribution {
        first: e.clock().time(range.start + usize::from(end)),
        step: e.frame_seconds,
        mass,
    })
}

/// How far, in seconds, a word's boundaries are looked for past its times
/// (not past its lead neighbours').
const REACH: f64 = 0.18;

/// The furthest, in seconds, [`refine`] moves a word's start.
const MOVE_MOST: f64 = 0.12;

/// The least, in seconds, [`refine`] moves a word's start.
const MOVE_LEAST: f64 = 0.01;

/// How long, in seconds, a word [`refine`] moves the start of stays at
/// least, from its start's median on.
const KEEP_LEAST: f64 = 0.06;

/// The spread of a start's distribution (from its 5th to its 95th
/// percentile), in seconds, at which [`refine`] moves it by 1/e of what it
/// would were it sharp.
const SHARP: f64 = 0.08;

/// The lead words of `lyrics` timed on the path (not set by hand, nor left
/// out), each with the frames of `e` its boundaries are looked for in:
/// from the lead word before's end to the next one's start, [`REACH`]
/// past its own times at most.
fn edges<'a>(lyrics: &'a Lyrics, e: &Emissions) -> Vec<(WordAt, &'a Word, Range<usize>)> {
    let lead: Vec<_> = lyrics
        .words()
        .filter(|(_, w)| w.is_sung_lead() && w.is_timed())
        .collect();
    let mut out = Vec::new();
    for (i, &(at, w)) in lead.iter().enumerate() {
        if w.edit.pin.is_some() || w.raw.is_none() {
            continue;
        }
        let (Some(a), Some(b)) = (w.start, w.end) else {
            continue;
        };
        let lo = lead
            .get(i.wrapping_sub(1))
            .and_then(|(_, p)| p.end)
            .unwrap_or(0.)
            .max(a - REACH);
        let hi = lead
            .get(i + 1)
            .and_then(|(_, p)| p.start)
            .unwrap_or(b + REACH)
            .min(b + REACH);
        out.push((at, w, e.clock().nearest(lo)..e.clock().nearest(hi)));
    }
    out
}

/// For each lead word of `lyrics` timed on the path ([`edges`]), the
/// distributions of its first and of its last frame (each summed over
/// every way the word's letters, in each of its [`readings`], fit its
/// frames of `e`, on `track`'s singing), told to `report`. A word set by
/// hand, left out, or not spelt has none.
pub fn visit(
    lyrics: &Lyrics,
    track: &Track,
    e: &Emissions,
    v: &Vocab,
    mut report: impl FnMut(WordAt, Distribution, Distribution),
) {
    if e.tokens != v.len() || track.0.is_empty() {
        return;
    }
    for (at, w, range) in edges(lyrics, e) {
        if let (Some(start), Some(end)) = (
            marginal(e, v, track, w, range.clone(), false),
            marginal(e, v, track, w, range, true),
        ) {
            report(at, start, end);
        }
    }
}

/// The starts of the lead words of `lyrics` moved towards the median of
/// their first frame's distribution ([`visit`]), where that is near
/// ([`MOVE_MOST`]) and leaves the word long enough ([`KEEP_LEAST`]): by
/// how unsure the path was of the word, how little is sung over what is
/// passed, and how sharp the distribution is ([`SHARP`]). A speech
/// model's peak often lags a sung attack, so only the part of the word
/// before it that nothing supports is cut. A word whose pitch was set by
/// hand keeps its start. (Its last frame's is the same where its first's
/// is: a path that fits the word's frames one way fits them reversed.)
pub(crate) fn refine(lyrics: &mut Lyrics, track: &Track, e: &Emissions, v: &Vocab) {
    if e.tokens != v.len() || track.0.is_empty() {
        return;
    }
    let mut changes = Vec::new();
    for (at, w, range) in edges(lyrics, e) {
        let Some(start) = marginal(e, v, track, w, range, false) else {
            continue;
        };
        let (Some(a), Some(b)) = (w.start, w.end) else {
            continue;
        };
        let median = start.quantile(0.5);
        let width = start.quantile(0.95) - start.quantile(0.05);
        let skipped = track.index(a)..track.index(median);
        let support = if skipped.is_empty() {
            0.
        } else {
            track.0[skipped]
                .iter()
                .map(|x| f64::from(x.active))
                .sum::<f64>()
                / (track.index(median) - track.index(a)) as f64
        };
        let gain =
            (1. - support) * (1. - f64::from(w.confidence).clamp(0., 1.)) * (-width / SHARP).exp();
        let delta = median - a;
        if delta.abs() <= MOVE_MOST
            && delta.abs() * gain >= MOVE_LEAST
            && median + KEEP_LEAST < b
            && w.edit.pitch.is_none()
        {
            changes.push((at, a, delta * gain));
        }
    }
    for (at, a, delta) in changes {
        let w = &mut lyrics[at];
        w.start = Some(a + delta);
        for t in &mut w.letters {
            *t = (*t - delta as f32).max(0.);
        }
        w.clip_letters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ctc::tests::{emissions_of, lyrics, plant},
        tokens::WAV2VEC2_960H as V,
    };
    #[test]
    fn both_edges_of_a_planted_word() {
        let mut on = vec![V.blank; 80];
        let end = plant(&mut on, "phone", 20, 2);
        let e = emissions_of(&on, 0.999);
        let mut l = lyrics(&["phone"]);
        let w = &mut l.lines[0].words[0];
        w.start = Some(0.36);
        w.end = Some(0.72);
        w.raw = w.start.zip(w.end);
        let t = Track(vec![
            Frame {
                active: 1.,
                ..Frame::default()
            };
            160
        ]);
        let mut seen = false;
        visit(&l, &t, &e, &V, |_, a, b| {
            seen = true;
            assert!((a.mass.iter().sum::<f32>() - 1.).abs() < 1e-4);
            assert!((a.quantile(0.5) - 0.4).abs() < 0.001);
            assert!((b.quantile(0.5) - end as f64 * 0.02).abs() < 0.001);
        });
        assert!(seen);
    }
    /// [`refine`] reads only a word's first frame's distribution, where
    /// [`visit`] takes a word only where both its first and its last have
    /// one: they must have one in the same cases. On made-up emissions (a
    /// fixed pseudo-random sequence), for words of every kind of reading
    /// over frames too few for them and enough.
    #[test]
    fn a_first_frame_has_a_distribution_where_the_last_does() {
        let mut seed = 1u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 + 1e-3
        };
        let mut logp = Vec::new();
        for _ in 0..120 {
            let row: Vec<f32> = (0..V.len()).map(|_| next()).collect();
            let sum: f32 = row.iter().sum();
            logp.extend(row.iter().map(|p| (p / sum).ln()));
        }
        let e = Emissions {
            logp,
            tokens: V.len(),
            frame_seconds: 0.02,
        };
        let t = Track(vec![
            Frame {
                active: 0.5,
                attack: 0.1,
                pitch: Some(60.),
                ..Frame::default()
            };
            300
        ]);
        let words = ["a", "oh", "book", "phoning", "hooo", "don't", "aaah", "zz"];
        for w in words.map(Word::new) {
            for start in [0, 10, 50] {
                for frames in 0..30 {
                    let range = start..start + frames;
                    let first = marginal(&e, &V, &t, &w, range.clone(), false).is_some();
                    let last = marginal(&e, &V, &t, &w, range, true).is_some();
                    assert_eq!(first, last, "{} over {frames} frames", w.text);
                }
            }
        }
    }

    #[test]
    fn pronunciation_alternatives_preserve_text() {
        assert!(readings("PHONING").contains(&"FONING".to_owned()));
        assert!(readings("HOOOO").contains(&"HO".to_owned()));
    }
}
