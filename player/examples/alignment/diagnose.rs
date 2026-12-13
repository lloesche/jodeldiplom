//! What the replay and the benchmark measure of a timing on its evidence
//! without a reference: where the Karaoke lane shows each word's label,
//! the pitch frames the game masks, and the voice's activity no word
//! covers. One computation for both, so their numbers agree.
use jodel_lyrics::Lyrics;
use jodel_rhythm::waveform::Melody;
use jodeldiplom::core::{lanes, singing::Notes};
use jodeldiplom::work::lyrics::evidence::Capture;

/// A label shown more than this (s) after its word starts is late.
pub const LATE: f64 = 0.1;

/// Where the Karaoke lane shows the label of each of `l`'s timed words
/// ([`lanes::timed_words`], in that order), in seconds: one row, every word
/// kept, at the lane's automatic zoom, eight units a character. `None` for
/// a word it lays out nowhere.
pub fn labels(l: &Lyrics) -> Vec<Option<f64>> {
    let words = lanes::timed_words(l);
    let per = lanes::karaoke_speed(l).unwrap_or(6.) * 8.;
    let mut shown = vec![None; words.len()];
    lanes::lay_out_words(
        &words,
        &|s| (s * per).floor(),
        per,
        8.,
        lanes::WordLines::KARAOKE,
        &mut |i, x, _, _| {
            shown[i] = Some(x / per);
            true
        },
    );
    shown
}

/// How many of `l`'s labels the lane shows late ([`LATE`]), and the most
/// one is shown after its word starts (s, never below zero).
pub fn late_labels(l: &Lyrics) -> (usize, f64) {
    let delays: Vec<f64> = lanes::timed_words(l)
        .iter()
        .zip(labels(l))
        .filter_map(|(w, shown)| Some(shown? - w.start?))
        .collect();
    (
        delays.iter().filter(|&&d| d > LATE).count(),
        delays.iter().fold(0f64, |a, &d| a.max(d)),
    )
}

/// The voice's pitch frames (10 ms) as the game reads them against a
/// timing.
pub struct Frames {
    /// Inside a note but masked from its target.
    pub masked: usize,
    /// Pitched (scored).
    pub pitched: usize,
    /// Pitched where the tracker found no sure pitch.
    pub unsupported: usize,
}

/// The pitch frames of `c` against `l`'s notes.
pub fn pitch_frames(l: &Lyrics, c: &Capture) -> Frames {
    let melody = Melody {
        cents: c.pitch.cents.clone(),
        sure: c.pitch.sure.clone(),
    };
    let notes = Notes::new(l, &melody);
    let mut f = Frames {
        masked: 0,
        pitched: 0,
        unsupported: 0,
    };
    for i in 0..melody.cents.len() {
        let t = i as f64 / 100.;
        f.masked += usize::from(notes.note_at(t).is_some() && notes.target_at(t).is_none());
        if notes.pitched_at(t).is_some() {
            f.pitched += 1;
            f.unsupported += usize::from(melody.cents[i] == 0 || melody.sure[i] < Melody::SURE);
        }
    }
    f
}

/// The time (s) inside `stretches` of voice activity that no interval of
/// `intervals` covers: breaths, backing vocals and unwritten singing among it.
pub fn uncovered(stretches: &[(f64, f64)], mut intervals: Vec<(f64, f64)>) -> f64 {
    intervals.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut sum = 0.;
    for &(a, b) in stretches {
        let mut at = a;
        for &(x, y) in intervals.iter().take_while(|i| i.0 < b) {
            sum += (x - at).max(0.);
            at = at.max(y).min(b);
        }
        sum += b - at;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncovered_time_is_outside_the_union_of_intervals() {
        let gaps = uncovered(
            &[(0., 10.), (20., 21.)],
            vec![(8., 12.), (2., 3.), (1., 4.)],
        );
        assert!((gaps - (1. + 4. + 1.)).abs() < 1e-9);
        assert_eq!(uncovered(&[(0., 1.)], vec![]), 1.);
    }
}
