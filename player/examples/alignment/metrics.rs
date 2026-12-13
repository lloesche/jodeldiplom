//! Both timing files use the same detectors, zoom and scoring rules.
//! These are regression indicators, never substitutes for labels.
use super::{changes, write, Capture, Entry, Lyrics, Result, Run};
use crate::{diagnose, pairing, score};
use jodel_lyrics::{anchors, singing::Track, spread};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Summary {
    words: usize,
    missing: usize,
    omitted: usize,
    omitted_with_anchor: usize,
    invalid: usize,
    overlaps: usize,
    gaps: usize,
    silent: usize,
    short: usize,
    long: usize,
    uncovered_s: f64,
    asr_anchors: usize,
    outside_asr: usize,
    late_labels: usize,
    worst_delay_ms: u32,
    unsupported_pitch: usize,
    masked_frames: usize,
    repeats: usize,
    repeat_outliers: usize,
    /// The median of each word's start minus the nearest strong attack in
    /// the voice (ms): positive where words start after their attacks.
    median_attack_offset_ms: Option<i32>,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Row {
    pub id: String,
    title: String,
    artist: String,
    language: String,
    bpm: Option<u32>,
    words_per_minute: f64,
    fit: Option<u8>,
    baseline_maker: Option<String>,
    candidate_maker: Option<String>,
    pub reference: String,
    pub output: String,
    old: Summary,
    new: Summary,
    /// The lead words the two timings share by text.
    shared: usize,
    removed: usize,
    added: usize,
    /// The candidate's timing scored against the baseline's (+ later).
    change: score::Score,
    pub transforms: Vec<changes::Outcome>,
}

/// Milliseconds, rounded.
fn ms(s: f64) -> i32 {
    (s * 1000.).round() as i32
}

fn contour(voice: &[f32]) -> Vec<f64> {
    voice
        .chunks(320)
        .map(|samples| {
            let power =
                samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / samples.len() as f64;
            power.max(1e-10).ln()
        })
        .collect()
}
fn corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let x = a.iter().sum::<f64>() / n;
    let y = b.iter().sum::<f64>() / n;
    let (mut aa, mut bb, mut ab) = (0., 0., 0.);
    for (&l, &r) in a.iter().zip(b) {
        aa += (l - x).powi(2);
        bb += (r - y).powi(2);
        ab += (l - x) * (r - y);
    }
    if aa < n * 0.25 || bb < n * 0.25 {
        return -1.;
    }
    ab / (aa * bb).sqrt()
}
// Independent of the decoder's pitch DTW. Look for an unambiguous
// match of a 1.2 s log-energy neighbourhood in a different rendition.
fn offset(energy: &[f64], a: f64, b: f64) -> Option<i32> {
    let window = |centre: i64| {
        energy.get(usize::try_from(centre - 30).ok()?..usize::try_from(centre + 30).ok()?)
    };
    let reference = window((a * 50.).round() as i64)?;
    let scores: Vec<_> = (-35i32..=35)
        .filter_map(|lag| {
            Some((
                lag,
                corr(
                    reference,
                    window((b * 50.).round() as i64 + i64::from(lag))?,
                ),
            ))
        })
        .collect();
    let &(lag, best) = scores.iter().max_by(|x, y| x.1.total_cmp(&y.1))?;
    (best > 0.72
        && lag.abs() < 35
        && !scores
            .iter()
            .any(|&(i, s)| (lag - i).abs() > 5 && s > best - 0.08))
    .then_some(lag * 20)
}

fn measure(l: &Lyrics, c: &Capture, t: &Track, energy: &[f64]) -> Summary {
    let mut s = Summary::default();
    let stretches = spread::vocal_stretches(&c.voice);
    let windows = anchors::windows(l, &c.transcript.parts, &c.glimpses);
    let mut intervals = Vec::new();
    let mut end = 0f64;
    let mut attack = Vec::new();
    let attacks: Vec<_> =
        t.0.iter()
            .enumerate()
            .filter(|(_, f)| f.attack > 0.32 && f.active > 0.3)
            .map(|(i, _)| i as f64 / 100.)
            .collect();
    for ((_, w), win) in l.words().zip(windows) {
        if w.backing || w.edit.not_sung {
            continue;
        }
        s.words += 1;
        s.omitted += usize::from(w.omitted);
        s.omitted_with_anchor += usize::from(w.omitted && win.is_some());
        let Some((a, b)) = w.start.zip(w.end) else {
            s.missing += 1;
            continue;
        };
        if score::span(Some(a), Some(b)).is_none() || b > c.voice.len() as f64 / 16000. + 0.021 {
            s.invalid += 1;
            continue;
        }
        s.overlaps += usize::from(a + 1e-6 < end);
        end = end.max(b);
        intervals.push((a, b));
        s.short += usize::from(b - a < 0.05);
        s.long += usize::from(b - a > 4.);
        s.gaps += usize::from(!stretches.iter().any(|&(x, y)| a < y && b > x));
        s.silent += usize::from(t.silent(a, b));
        if let Some((x, y)) = win {
            s.asr_anchors += 1;
            s.outside_asr += usize::from(a < x || a > y);
        }
        let k = attacks.partition_point(|&x| x < a);
        if let Some(&nearest) = attacks[k.saturating_sub(1)..(k + 1).min(attacks.len())]
            .iter()
            .min_by(|x, y| (*x - a).abs().total_cmp(&(*y - a).abs()))
        {
            attack.push(a - nearest);
        }
    }
    attack.sort_by(f64::total_cmp);
    s.median_attack_offset_ms = (!attack.is_empty()).then(|| ms(score::quantile(&attack, 0.5)));
    s.uncovered_s = diagnose::uncovered(&stretches, intervals);
    let (late, worst) = diagnose::late_labels(l);
    s.late_labels = late;
    s.worst_delay_ms = ms(worst) as u32;
    let frames = diagnose::pitch_frames(l, c);
    s.masked_frames = frames.masked;
    s.unsupported_pitch = frames.unsupported;
    let mut first = std::collections::BTreeMap::new();
    for line in &l.lines {
        if line.words.len() < 3 || line.words.iter().any(|w| w.backing || w.edit.not_sung) {
            continue;
        }
        let prior = first.entry(line.text().to_lowercase()).or_insert(line);
        if std::ptr::eq(*prior, line) {
            continue;
        }
        for (a, b) in prior.words.iter().zip(&line.words) {
            if let Some((x, y)) = a.start.zip(b.start) {
                if let Some(delta) = offset(energy, x, y) {
                    s.repeats += 1;
                    s.repeat_outliers += usize::from(delta.abs() > 200);
                }
            }
        }
    }
    s
}

pub(super) fn compare(
    e: &Entry,
    c: &Capture,
    old: &Lyrics,
    new: &Lyrics,
    fit: Option<u8>,
    output: String,
    reference: String,
) -> Row {
    let track = Track::analyse(&c.voice, &c.pitch);
    let energy = contour(&c.voice);
    let paired = pairing::against(old, new);
    let maker =
        |l: &Lyrics| (l.timing.origin.aligner()).map(|m| format!("{} {}", m.name, m.version));
    Row {
        id: e.id.clone(),
        title: e.title.clone(),
        artist: e.artist.clone(),
        language: e.language.clone(),
        bpm: e.bpm,
        words_per_minute: e.words as f64 * 60. / e.seconds,
        fit,
        output,
        reference,
        baseline_maker: maker(old),
        candidate_maker: maker(new),
        old: measure(old, c, &track, &energy),
        new: measure(new, c, &track, &energy),
        shared: paired.shared,
        removed: paired.removed(),
        added: paired.added(),
        change: score::Score::of(&paired.pairs),
        transforms: vec![],
    }
}
pub(super) fn report(dir: &Path, run: &Run, mut rows: Vec<Row>) -> Result<()> {
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    let mut text=format!("# Alignment comparison\n\nRevision `{}`, timing maker {}, baseline `{}`, {} recordings. Values show baseline → candidate. These are diagnostics, not human timing errors.\n\n",run.revision,run.timing,run.baseline,rows.len());
    let mut totals = [0; 6];
    for r in &rows {
        for (sum, n) in totals.iter_mut().zip([
            r.old.missing,
            r.new.missing,
            r.old.omitted,
            r.new.omitted,
            r.old.omitted_with_anchor,
            r.new.omitted_with_anchor,
        ]) {
            *sum += n;
        }
    }
    let [a, b, c, d, e, f] = totals;
    text+=&format!("Lead words lacking intervals {a} → {b}. Explicit omissions {c} → {d}, including {e} → {f} with recognition anchors. Added and removed words are counted separately in report.json.\n\n");
    text.push_str("| Track | Words | Missing | Omitted | Omitted with anchor | Invalid | Overlaps | In silence | Activity outside words (s) | Labels >100 ms late | Start after attack (median ms) | Moved >200 ms | Moved (median ms, + later) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &rows {
        let (a, b) = (&r.old, &r.new);
        let attack = |s: &Summary| {
            s.median_attack_offset_ms
                .map_or("–".into(), |m| format!("{m:+}"))
        };
        let moved = r
            .change
            .start
            .spread
            .map_or("–".into(), |s| score::ms(s.median));
        text+=&format!("| {} | {} → {} | {} → {} | {} → {} | {} → {} | {} → {} | {} → {} | {} → {} | {:.2} → {:.2} | {} → {} | {} → {} | {} | {moved} |\n",r.title.replace('|',"/"),a.words,b.words,a.missing,b.missing,a.omitted,b.omitted,a.omitted_with_anchor,b.omitted_with_anchor,a.invalid,b.invalid,a.overlaps,b.overlaps,a.silent,b.silent,a.uncovered_s,b.uncovered_s,a.late_labels,b.late_labels,attack(a),attack(b),r.change.start.beyond(score::Within::Ms200));
    }
    text += &changes::table(&rows);
    durable::write_atomic(&dir.join("report.md"), text.as_bytes())?;
    write(&dir.join("report.json"), &rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delay_is_independent_of_pitch() {
        let mut x: Vec<_> = (0..400)
            .map(|i| ((i as f64 * 3.13).sin() * 442.).fract() * 9.)
            .collect();
        let src = x[70..130].to_vec();
        x[280..340].copy_from_slice(&src);
        assert_eq!(offset(&x, 2., 6.), Some(200));
        assert_eq!(offset(&[0.; 400], 2., 6.), None);
    }
}
