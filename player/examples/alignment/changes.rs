//! Metamorphic decoder probes. The reference is the original decode,
//! transformed by a known time map. No claim about its absolute accuracy.
use super::{metrics::Row, Capture, Lyrics, Replay};
use crate::{pairing, score, Part};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub(super) struct Outcome {
    case: String,
    cut_s: Option<f64>,
    /// The changed decode against the original, mapped.
    score: score::Score,
}
#[derive(Clone, Copy)]
enum Change {
    Gap(f64, usize),
    Scale(f64),
    DropLine,
    ExtraLine,
    NoTimes,
    Offset,
    NoGlimpses,
    NoPitch,
}
impl Change {
    fn map(self, t: f64) -> f64 {
        match self {
            Self::Gap(p, n) if t >= p => t + n as f64 / 50.,
            Self::Scale(k) => k * t,
            _ => t,
        }
    }
    fn relevant(self, a: f64, b: f64) -> bool {
        !matches!(self,Self::Gap(p,_) if a<p+0.2 && b>p-0.2)
    }
}
fn quiet(c: &Capture, fraction: f64) -> f64 {
    let samples = c.voice.as_chunks::<320>().0.iter();
    let target = (samples.len() as f64 * fraction) as usize;
    let mut best = (f32::INFINITY, target);
    let power: Vec<f32> = samples.map(|s| s.iter().map(|x| x * x).sum()).collect();
    for i in target.saturating_sub(400).max(10)..(target + 400).min(power.len().saturating_sub(10))
    {
        let loss = power[i - 10..i + 10].iter().sum::<f32>() + (i.abs_diff(target) as f32) * 1e-8;
        if loss < best.0 {
            best = (loss, i);
        }
    }
    best.1 as f64 / 50.
}
fn gap<T: Copy>(v: &mut Vec<T>, at: usize, n: usize, value: T) {
    let k = at.min(v.len());
    v.splice(k..k, std::iter::repeat_n(value, n));
}
fn stretch<T: Copy>(v: &mut Vec<T>, width: usize, factor: f64) {
    let n = v.len() / width;
    let mut out = Vec::new();
    for i in 0..(n as f64 * factor).round() as usize {
        let j = ((i as f64 / factor).floor() as usize).min(n - 1) * width;
        out.extend_from_slice(&v[j..j + width]);
    }
    *v = out;
}
fn apply(c: &mut Capture, l: &mut Lyrics, change: Change) {
    match change {
        Change::Gap(p, n) => {
            let f = (p * 50.).round() as usize;
            gap(&mut c.voice, f * 320, n * 320, 0.);
            gap(&mut c.pitch.cents, f * 2, n * 2, 0);
            gap(&mut c.pitch.sure, f * 2, n * 2, 0);
            let k = f.min(c.emissions.frames()) * 32;
            gap(&mut c.emissions.logp, k, n * 32, -40.);
            for frame in c.emissions.logp[k..k + n * 32].as_chunks_mut::<32>().0 {
                frame[0] = 0.;
            }
        }
        Change::Scale(factor) => {
            stretch(&mut c.voice, 1, factor);
            stretch(&mut c.pitch.cents, 1, factor);
            stretch(&mut c.pitch.sure, 1, factor);
            stretch(&mut c.emissions.logp, 32, factor);
        }
        Change::NoGlimpses => c.glimpses.clear(),
        Change::NoPitch => c.pitch = Default::default(),
        Change::DropLine | Change::ExtraLine => {
            let mid = l.lines.len() / 2;
            if let Some(k) = (0..l.lines.len())
                .filter(|&i| !l.lines[i].words.is_empty())
                .min_by_key(|i| i.abs_diff(mid))
            {
                if matches!(change, Change::DropLine) {
                    l.lines.remove(k);
                } else {
                    let mut extra = l.lines[k].clone();
                    extra.synced = None;
                    l.lines.insert(k + 1, extra);
                }
            }
        }
        _ => {}
    }
    for p in c.transcript.parts.iter_mut().chain(&mut c.glimpses) {
        p.start = change.map(p.start);
        p.end = change.map(p.end);
    }
    map_times(l, change);
}
fn map_times(l: &mut Lyrics, change: Change) {
    for line in &mut l.lines {
        if let Some(h) = &mut line.heard {
            h.start = change.map(h.start);
            h.end = change.map(h.end);
        }
        if matches!(change, Change::NoTimes) {
            line.synced = None;
            line.time = None;
        }
        let offset = if matches!(change, Change::Offset) {
            1.5
        } else {
            0.
        };
        if let Some(s) = &mut line.synced {
            s.start = change.map(s.start) + offset;
            s.end = s.end.map(|t| change.map(t) + offset);
        }
        line.time = line.time.map(|t| change.map(t) + offset);
        for w in &mut line.words {
            w.source_start = w
                .source_start
                .filter(|_| !matches!(change, Change::NoTimes))
                .map(|t| change.map(t) + offset);
        }
    }
}
/// The decode under `change`, `new`, scored against the original one,
/// `old`, its times mapped by the change; words near a cut are left out.
fn compare(label: &str, change: Change, old: &Lyrics, new: &Lyrics) -> Outcome {
    let paired = pairing::against_by(old, new, |w, (x, y)| {
        change
            .relevant(x, y)
            .then(|| score::Reference::marked(&w.text, change.map(x), Some(change.map(y))))
    });
    Outcome {
        case: label.into(),
        cut_s: if let Change::Gap(p, _) = change {
            Some(p)
        } else {
            None
        },
        score: score::Score::of(&paired.pairs),
    }
}
pub(super) fn evaluate(
    c: &Capture,
    prepared: &Lyrics,
    obs: &[Part],
    original: &Lyrics,
) -> Vec<Outcome> {
    use Change::*;
    let cases = [
        ("lead-in 1 s", Gap(0., 50)),
        ("early pause 760 ms", Gap(quiet(c, 0.33), 38)),
        ("late pause 2 s", Gap(quiet(c, 0.67), 100)),
        ("5% longer", Scale(1.05)),
        ("5% shorter", Scale(0.95)),
        ("remove line", DropLine),
        ("duplicate line", ExtraLine),
        ("remove source times", NoTimes),
        ("source 1.5 s late", Offset),
        ("remove short ASR", NoGlimpses),
        ("remove pitch", NoPitch),
    ];
    cases
        .into_iter()
        .map(|(name, change)| {
            let mut clone = c.clone();
            clone.glimpses = obs.to_vec();
            let mut lyrics = prepared.clone();
            apply(&mut clone, &mut lyrics, change);
            let aligned = clone.decode(&lyrics, &clone.glimpses);
            compare(name, change, original, &aligned)
        })
        .collect()
}
pub(super) fn table(rows: &[Row]) -> String {
    let mut totals = std::collections::BTreeMap::new();
    for r in rows {
        for o in &r.transforms {
            let s = &o.score;
            let t = totals
                .entry(&o.case)
                .or_insert((0usize, 0usize, 0usize, 0usize, 0usize, 0.));
            t.0 += 1;
            t.1 += s.matched;
            t.2 += s.missing();
            t.3 += s.start.beyond(score::Within::Ms200);
            t.4 += s.start.gross;
            t.5 += s.start.spread.map_or(0., |p| p.mean * p.n as f64);
        }
    }
    if totals.is_empty() {
        return String::new();
    }
    let mut s=String::from("\n## Decoder stability\n\nComparison to mapped original output. Removed words count as unmatched. These probes reuse acoustic observations.\n\n| Change | Songs | Paired | Unmatched | >200 ms | ≥1 s | Mean shift (ms, + later) |\n|---|---:|---:|---:|---:|---:|---:|\n");
    for (name, (n, m, u, a, b, sum)) in totals {
        s += &format!(
            "| {name} | {n} | {m} | {u} | {a} | {b} | {} |\n",
            score::ms(sum / m.max(1) as f64)
        );
    }
    s
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shift_does_not_change_the_prefix() {
        let f = Change::Gap(3., 38);
        let mut l = Lyrics::parse_text("one", jodel_lyrics::Source::Unknown);
        l.lines[0].heard = Some(jodel_lyrics::Heard {
            start: 2.,
            end: 4.,
            text: "one".into(),
        });
        map_times(&mut l, f);
        map_times(&mut l, Change::Offset);
        let h = l.lines[0].heard.as_ref().unwrap();
        assert_eq!((h.start, h.end), (2., f.map(4.)));
        assert_eq!(f.map(2.), 2.);
        assert!((f.map(4.) - 4.76).abs() < 0.0001);
        assert!(!f.relevant(2.9, 3.8));
        let mut v = vec![0, 1, 2, 3];
        stretch(&mut v, 2, 2.);
        assert_eq!(v, [0, 1, 0, 1, 2, 3, 2, 3]);
    }
}
