//! The one scoring of word timings against references, for every tool that
//! holds timings against them (the hand marks, saved audits, a listener's
//! marks, a decoder's own earlier output): each reference word paired with
//! the timing predicted for it, or with none ([`Pair`]), summed up the same
//! way ([`Score`]). Errors are signed, the prediction minus the reference:
//! positive is late. How a tool pairs its words is its own (the alignment
//! tools pair lyrics by text, `pairing.rs`); this is numbers only.
//!
//! Every word counts in the shares within a threshold, a missing or invalid
//! prediction as a miss; the spread of the errors is over the words with a
//! prediction. A quantile is the sorted value at the rounded index
//! ([`quantile`]).

use serde::{Deserialize, Serialize};
use std::fmt;

/// An error this large (s) or larger, either way, is a gross miss.
pub const GROSS: f64 = 1.;
/// The slack at a threshold: a word exactly on it counts as within.
const SLACK: f64 = 1e-9;

/// A threshold the words within are counted at, either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Within {
    Ms50,
    Ms100,
    Ms200,
}

impl Within {
    /// Every threshold, the tightest first.
    pub const ALL: [Within; 3] = [Within::Ms50, Within::Ms100, Within::Ms200];

    /// The threshold (s).
    pub fn seconds(self) -> f64 {
        match self {
            Within::Ms50 => 0.05,
            Within::Ms100 => 0.1,
            Within::Ms200 => 0.2,
        }
    }
}

/// A word's first sound, as its first letters spell it: a proxy for how
/// sharp its onset is to hear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sound {
    /// A vowel (a e i o u, accented too).
    Vowel,
    /// A plosive: p b t d k g, c not before e i y, q.
    Plosive,
    /// A fricative or sibilant: f v s z h j x; sh th ch ph; c before e i y.
    Fricative,
    /// A nasal or liquid: m n l r w y; kn gn (their first letter silent).
    Nasal,
    /// Anything else (no letter, another script).
    Other,
}

impl Sound {
    /// Every sound, in the order reports list them.
    pub const ALL: [Sound; 5] = [
        Sound::Vowel,
        Sound::Plosive,
        Sound::Fricative,
        Sound::Nasal,
        Sound::Other,
    ];

    /// The first sound of `word`: its first letter (after any quote or
    /// other mark), and the second where the two spell one sound.
    pub fn of(word: &str) -> Sound {
        let mut letters = word
            .chars()
            .skip_while(|c| !c.is_alphabetic())
            .flat_map(char::to_lowercase);
        let Some(first) = letters.next() else {
            return Sound::Other;
        };
        match (first, letters.next()) {
            ('s' | 't' | 'c' | 'p', Some('h')) | ('c', Some('e' | 'i' | 'y')) => Sound::Fricative,
            ('k' | 'g', Some('n')) => Sound::Nasal,
            ('p' | 'b' | 't' | 'd' | 'k' | 'g' | 'c' | 'q', _) => Sound::Plosive,
            ('f' | 'v' | 's' | 'z' | 'h' | 'j' | 'x', _) => Sound::Fricative,
            ('m' | 'n' | 'l' | 'r' | 'w' | 'y', _) => Sound::Nasal,
            (c, _) if "aeiouàáâãäåæèéêëìíîïòóôõöøœùúûü".contains(c) => {
                Sound::Vowel
            }
            _ => Sound::Other,
        }
    }

    /// Its name in a report.
    pub fn name(self) -> &'static str {
        match self {
            Sound::Vowel => "vowel",
            Sound::Plosive => "plosive",
            Sound::Fricative => "fricative",
            Sound::Nasal => "nasal/liquid",
            Sound::Other => "other",
        }
    }
}

/// A reference word: its first sound, where it starts (a range a start in
/// is exact: one instant for a point mark, a listener's span for a start
/// heard somewhere in it) and where it ends, if the reference marks that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reference {
    /// Its first sound.
    pub sound: Sound,
    /// The earliest and latest exact start (s).
    pub start: [f64; 2],
    /// Its end (s), where the reference has one.
    pub end: Option<f64>,
}

impl Reference {
    /// The reference word `text` marked from `start` to `end` (s).
    pub fn marked(text: &str, start: f64, end: Option<f64>) -> Reference {
        Reference {
            sound: Sound::of(text),
            start: [start, start],
            end,
        }
    }
}

/// A reference word and the timing predicted for it: its start and end
/// (s), `None` where none was or it is invalid ([`span`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    /// The reference.
    pub reference: Reference,
    /// The prediction.
    pub predicted: Option<(f64, f64)>,
}

impl Pair {
    /// The signed start error (s), where there is a prediction: none inside
    /// the reference's range, else the distance to its nearer end.
    pub fn start_error(&self) -> Option<f64> {
        let t = self.predicted?.0;
        let [lo, hi] = self.reference.start;
        Some(t - t.clamp(lo, hi))
    }

    /// The signed end error (s), where both mark one.
    pub fn end_error(&self) -> Option<f64> {
        Some(self.predicted?.1 - self.reference.end?)
    }

    /// Whether it counts as a primary miss: no prediction, or one a
    /// second or more off.
    pub fn miss(&self) -> bool {
        self.start_error().is_none_or(gross)
    }
}

/// A valid timing from `start` to `end`: both known and finite, not before
/// the recording, of a positive length.
pub fn span(start: Option<f64>, end: Option<f64>) -> Option<(f64, f64)> {
    let (a, b) = start.zip(end)?;
    (a.is_finite() && b.is_finite() && a >= 0. && a < b).then_some((a, b))
}

/// The value at quantile `q` of `sorted` (ascending, not empty): the one at
/// index round((n − 1) q), no interpolation. The median of an even count is
/// the upper of the middle two.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Whether an error is within `t` (s) either way.
fn within(e: f64, t: f64) -> bool {
    e.abs() <= t + SLACK
}

/// Whether an error is a gross miss ([`GROSS`]).
fn gross(e: f64) -> bool {
    e.abs() + SLACK >= GROSS
}

/// The spread of some signed errors (s).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spread {
    /// How many.
    pub n: usize,
    /// Their mean.
    pub mean: f64,
    /// Their 5th, 25th, 50th, 75th and 95th percentiles ([`quantile`]).
    pub p5: f64,
    pub p25: f64,
    pub median: f64,
    pub p75: f64,
    pub p95: f64,
}

impl Spread {
    /// The spread of `errors`; `None` for none.
    pub fn of(mut errors: Vec<f64>) -> Option<Spread> {
        if errors.is_empty() {
            return None;
        }
        errors.sort_by(f64::total_cmp);
        let q = |q| quantile(&errors, q);
        Some(Spread {
            n: errors.len(),
            mean: errors.iter().sum::<f64>() / errors.len() as f64,
            p5: q(0.05),
            p25: q(0.25),
            median: q(0.5),
            p75: q(0.75),
            p95: q(0.95),
        })
    }
}

/// The errors of one edge (start or end) over the words that mark it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Errors {
    /// The words that mark it: missing and invalid predictions among them.
    pub words: usize,
    /// How many are within each of [`Within::ALL`] ([`Errors::count`]).
    within: [usize; 3],
    /// How many are a second or more off ([`GROSS`]).
    pub gross: usize,
    /// The spread of the errors there are; `None` for none.
    pub spread: Option<Spread>,
}

impl Errors {
    /// The `errors` of `words` words (the rest missing).
    fn of(errors: Vec<f64>, words: usize) -> Errors {
        Errors {
            words,
            within: Within::ALL.map(|t| errors.iter().filter(|&&e| within(e, t.seconds())).count()),
            gross: errors.iter().filter(|&&e| gross(e)).count(),
            spread: Spread::of(errors),
        }
    }

    /// The words within `t`.
    pub fn count(&self, t: Within) -> usize {
        self.within[t as usize]
    }

    /// The words with an error (a valid prediction) beyond `t`.
    #[allow(
        dead_code,
        reason = "the alignment tools count these; the hand-mark scorer gives shares"
    )]
    pub fn beyond(&self, t: Within) -> usize {
        self.spread.map_or(0, |s| s.n) - self.count(t)
    }

    /// The share (%) of all the words within `t`.
    pub fn share(&self, t: Within) -> f64 {
        100. * self.count(t) as f64 / self.words.max(1) as f64
    }
}

/// Reference words against their predictions, summed up.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Score {
    /// The reference words.
    pub words: usize,
    /// Those with a valid prediction.
    pub matched: usize,
    /// The primary misses: missing, or a second or more off ([`Pair::miss`]).
    pub misses: usize,
    /// The start errors.
    pub start: Errors,
    /// The end errors, where the reference marks ends.
    pub end: Option<Errors>,
    /// The start errors by the word's first sound, in [`Sound::ALL`]'s order.
    pub by_sound: [Option<Spread>; 5],
}

impl Score {
    /// The score of `pairs`.
    pub fn of(pairs: &[Pair]) -> Score {
        let starts = || pairs.iter().filter_map(Pair::start_error);
        let ends = pairs.iter().filter(|p| p.reference.end.is_some()).count();
        Score {
            words: pairs.len(),
            matched: starts().count(),
            misses: pairs.iter().filter(|p| p.miss()).count(),
            start: Errors::of(starts().collect(), pairs.len()),
            end: (ends > 0)
                .then(|| Errors::of(pairs.iter().filter_map(Pair::end_error).collect(), ends)),
            by_sound: Sound::ALL.map(|s| {
                Spread::of(
                    pairs
                        .iter()
                        .filter(|p| p.reference.sound == s)
                        .filter_map(Pair::start_error)
                        .collect(),
                )
            }),
        }
    }

    /// The words with no valid prediction.
    pub fn missing(&self) -> usize {
        self.words - self.matched
    }
}

/// Signed milliseconds, as reports show them.
pub fn ms(s: f64) -> String {
    format!("{:+.0}", s * 1000.)
}

impl fmt::Display for Errors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.spread {
            None => write!(f, "none timed")?,
            Some(s) => write!(
                f,
                "median {} ms, mean {} ms, p5/p25/p75/p95 {}/{}/{}/{} ms",
                ms(s.median),
                ms(s.mean),
                ms(s.p5),
                ms(s.p25),
                ms(s.p75),
                ms(s.p95)
            )?,
        }
        write!(
            f,
            ", within 50/100/200 ms {:.1}/{:.1}/{:.1} %, ≥1 s {}",
            self.share(Within::Ms50),
            self.share(Within::Ms100),
            self.share(Within::Ms200),
            self.gross
        )
    }
}

/// The score on a few lines: the counts, the start, the end and the start
/// by first sound.
impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{} words, {} timed, {} missing or invalid, {} primary misses",
            self.words,
            self.matched,
            self.missing(),
            self.misses
        )?;
        writeln!(f, "start (signed, + late): {}", self.start)?;
        if let Some(end) = &self.end {
            writeln!(f, "end (signed, + late): {end}")?;
        }
        write!(f, "start by first sound:")?;
        for (sound, spread) in Sound::ALL.iter().zip(&self.by_sound) {
            if let Some(s) = spread {
                write!(
                    f,
                    " {} {} ms (mean {}, n {})",
                    sound.name(),
                    ms(s.median),
                    ms(s.mean),
                    s.n
                )?;
            }
        }
        writeln!(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(text: &str, start: f64, predicted: Option<f64>) -> Pair {
        Pair {
            reference: Reference::marked(text, start, Some(start + 0.5)),
            predicted: predicted.map(|p| (p, p + 0.4)),
        }
    }

    #[test]
    fn errors_are_signed_late_positive() {
        let pairs = [
            pair("ten", 1., Some(1.2)),
            pair("aye", 2., Some(1.9)),
            pair("so", 3., Some(3.05)),
            pair("me", 4., Some(5.5)),
            pair("no", 5., None),
        ];
        let s = Score::of(&pairs);
        assert_eq!((s.words, s.matched, s.missing()), (5, 4, 1));
        assert_eq!(Within::ALL.map(|t| s.start.count(t)), [1, 2, 3]);
        assert_eq!(s.start.beyond(Within::Ms200), 1);
        assert_eq!((s.start.gross, s.misses), (1, 2));
        let spread = s.start.spread.unwrap();
        assert!(
            (spread.median - 0.2).abs() < 1e-9,
            "rounded index: round(3 × 0.5) = 2 of the sorted four"
        );
        assert!((spread.mean - (0.2 - 0.1 + 0.05 + 1.5) / 4.).abs() < 1e-9);
        assert!((spread.p5 + 0.1).abs() < 1e-9 && (spread.p95 - 1.5).abs() < 1e-9);
        let end = s.end.unwrap();
        assert_eq!(end.words, 5);
        assert!((end.spread.unwrap().median - 0.1).abs() < 1e-9);
        assert_eq!(s.by_sound[1].unwrap().n, 1, "ten: a plosive");
        assert!((s.by_sound[1].unwrap().median - 0.2).abs() < 1e-9);
        assert_eq!(s.by_sound[0].unwrap().n, 1, "aye: a vowel");
        assert!(s.by_sound[4].is_none());
        // A missing word is a miss in the shares, not in the spread.
        assert!((s.start.share(Within::Ms200) - 60.).abs() < 1e-9);
    }

    #[test]
    fn a_start_inside_a_marked_range_is_exact() {
        let mut p = pair("a", 1., Some(1.05));
        p.reference.start = [1., 1.1];
        assert_eq!(p.start_error(), Some(0.));
        p.predicted = Some((0.9, 1.));
        assert!((p.start_error().unwrap() + 0.1).abs() < 1e-9);
        p.predicted = Some((1.3, 2.));
        assert!((p.start_error().unwrap() - 0.2).abs() < 1e-9);
        // Exactly a second off is a gross miss; just within it is not.
        assert!(pair("a", 1., Some(2.)).miss());
        assert!(!pair("a", 1., Some(1.999)).miss());
        assert!(pair("a", 1., None).miss());
        assert_eq!(span(Some(-0.1), Some(1.)), None);
        assert_eq!(span(Some(1.), Some(1.)), None);
    }

    #[test]
    fn first_sounds_are_read_from_the_spelling() {
        let of = |w| Sound::of(w).name();
        assert_eq!(
            ["'cause", "city", "chain", "the", "shine", "phone", "queen"].map(of),
            [
                "plosive",
                "fricative",
                "fricative",
                "fricative",
                "fricative",
                "fricative",
                "plosive"
            ]
        );
        assert_eq!(
            ["know", "gnaw", "go", "kiss", "xylophone"].map(of),
            [
                "nasal/liquid",
                "nasal/liquid",
                "plosive",
                "plosive",
                "fricative"
            ]
        );
        assert_eq!(
            ["Over", "élan", "yes", "Night", "jump", "", "1999", "доброе"].map(of),
            [
                "vowel",
                "vowel",
                "nasal/liquid",
                "nasal/liquid",
                "fricative",
                "other",
                "other",
                "other"
            ]
        );
    }

    #[test]
    fn the_quantile_is_the_rounded_index() {
        let v = [1., 2., 3., 4.];
        assert_eq!(
            [0., 0.05, 0.25, 0.5, 0.75, 0.95, 1.].map(|q| quantile(&v, q)),
            [1., 1., 2., 3., 3., 4., 4.]
        );
    }
}
