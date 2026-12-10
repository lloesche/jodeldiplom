//! How high each note is drawn on the game's lane: the song cut into
//! sections at its breaks, and in each a scale that drifts with the
//! singing around the note ([`scales`]).

use super::notes::LineNotes;

/// A silence this long or longer between sung notes ends a section: a
/// section's scales never look past it. The lane is about empty there, so
/// starting afresh does not show.
pub const SECTION_BREAK: f64 = 2.5;
/// Seconds each way around a note (in its section) whose notes make its
/// scale.
pub const SCALE_WINDOW: f64 = 6.0;
/// Seconds each way the scales are smoothed over, so they drift with the
/// singing and never jump within a section.
pub const SCALE_SMOOTH: f64 = 3.0;
/// The share of a window's singing (by time) under its scale's bottom,
/// and the share over its top.
pub const SCALE_TAIL: f64 = 0.05;
/// How far past those a scale reaches (hundredths of a semitone): a note
/// a little over a high passage is still drawn over it, one far out (a
/// stray pitch) is pinned to the lane's edge.
pub const SCALE_MARGIN: f64 = 200.0;
/// The least span of a scale (hundredths of a semitone), about its
/// window's median: singing that barely moves keeps its steps small.
pub const SCALE_LEAST_SPAN: f64 = 700.0;

/// How pitches are spread down the game's lane: `low` at its bottom,
/// `high` at its top (hundredths of a MIDI note).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Scale {
    /// The pitch at the lane's bottom.
    pub low: f64,
    /// The pitch at its top.
    pub high: f64,
}

impl Scale {
    /// The scale of the notes `notes` (pitch, how long): from
    /// [`SCALE_TAIL`] of their singing to as much from the top, each
    /// [`SCALE_MARGIN`] further, at least [`SCALE_LEAST_SPAN`] about their
    /// median.
    fn of(notes: &[(f64, f64)]) -> Scale {
        let mut by = notes.to_vec();
        by.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = by.iter().map(|n| n.1).sum();
        let at = |share: f64| {
            let mut sum = 0.0;
            for &(c, d) in &by {
                sum += d;
                if sum >= share * total {
                    return c;
                }
            }
            by.last().map_or(0.0, |n| n.0)
        };
        let low = at(SCALE_TAIL) - SCALE_MARGIN;
        let high = at(1.0 - SCALE_TAIL) + SCALE_MARGIN;
        if high - low < SCALE_LEAST_SPAN {
            let (mid, half) = (at(0.5), SCALE_LEAST_SPAN / 2.0);
            return Scale {
                low: mid - half,
                high: mid + half,
            };
        }
        Scale { low, high }
    }

    /// How high `cents` is on the lane: -1 its bottom, 1 its top, further
    /// out pinned to the edge.
    pub fn height(&self, cents: f64) -> f32 {
        let span = (self.high - self.low).max(1.0);
        (2.0 * (cents - self.low) / span - 1.0).clamp(-1.0, 1.0) as f32
    }
}

/// Each note's scale (by its line and index there) for the notes `order`
/// in time (start, end, line, note) of `lines`: the song cut into sections
/// at its breaks ([`SECTION_BREAK`]); each note's scale from its section's
/// notes within [`SCALE_WINDOW`] of it ([`Scale::of`]), smoothed over
/// [`SCALE_SMOOTH`] within its section.
pub(super) fn scales(lines: &[LineNotes], order: &[(f64, f64, usize, usize)]) -> Vec<Vec<Scale>> {
    let mut out: Vec<Vec<Scale>> = (lines.iter())
        .map(|l| vec![Scale::default(); l.notes.len()])
        .collect();
    let mut sections: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for &(start, stop, l, k) in order {
        if start - end >= SECTION_BREAK || sections.is_empty() {
            sections.push(Vec::new());
        }
        sections.last_mut().expect("one").push((l, k));
        end = end.max(stop);
    }
    for section in sections {
        // Each note: its middle in time, pitch and how long.
        let notes: Vec<(f64, f64, f64)> = (section.iter())
            .map(|&(l, k)| {
                let n = &lines[l].notes[k];
                (
                    (n.start + n.end) / 2.0,
                    n.cents,
                    (n.end - n.start).max(1e-3),
                )
            })
            .collect();
        let raw: Vec<Scale> = (notes.iter())
            .map(|&(t, ..)| {
                let near: Vec<(f64, f64)> = (notes.iter())
                    .filter(|n| (n.0 - t).abs() <= SCALE_WINDOW)
                    .map(|n| (n.1, n.2))
                    .collect();
                Scale::of(&near)
            })
            .collect();
        for (&(t, ..), &(l, k)) in notes.iter().zip(&section) {
            let (mut low, mut high, mut sum) = (0.0, 0.0, 0.0);
            for (n, s) in notes.iter().zip(&raw) {
                let w = (1.0 - (n.0 - t).abs() / SCALE_SMOOTH).max(0.0);
                (low, high, sum) = (low + w * s.low, high + w * s.high, sum + w);
            }
            out[l][k] = Scale {
                low: low / sum,
                high: high / sum,
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::notes::Note;
    use super::*;

    /// Every note in time: start, end, line, note.
    type Order = Vec<(f64, f64, usize, usize)>;

    /// Lines of notes (start, end, pitch), one word a note.
    fn lines(of: &[Vec<(f64, f64, f64)>]) -> (Vec<LineNotes>, Order) {
        let lines: Vec<LineNotes> = (of.iter())
            .map(|notes| LineNotes {
                notes: (notes.iter().enumerate())
                    .map(|(k, &(start, end, cents))| Note {
                        from: k as f32,
                        to: k as f32 + 1.0,
                        height: 0.0,
                        start,
                        end,
                        cents,
                        word: k,
                        any_pitch: false,
                    })
                    .collect(),
                ..LineNotes::default()
            })
            .collect();
        let mut order: Vec<_> = (lines.iter().enumerate())
            .flat_map(|(l, ln)| {
                (ln.notes.iter().enumerate()).map(move |(k, n)| (n.start, n.end, l, k))
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        (lines, order)
    }

    /// Every note's height on the lane, line by line.
    fn heights(of: &[Vec<(f64, f64, f64)>]) -> Vec<Vec<f32>> {
        let (lines, order) = lines(of);
        let s = scales(&lines, &order);
        (lines.iter().zip(&s))
            .map(|(l, s)| {
                (l.notes.iter().zip(s))
                    .map(|(n, s)| s.height(n.cents))
                    .collect()
            })
            .collect()
    }

    /// Notes half a second long from `t`, one after another, at `pitches`.
    fn run(t: f64, pitches: &[f64]) -> Vec<(f64, f64, f64)> {
        (pitches.iter().enumerate())
            .map(|(k, &c)| (t + 0.5 * k as f64, t + 0.5 * (k + 1) as f64, c))
            .collect()
    }

    #[test]
    fn heights_follow_the_pitches_across_lines() {
        let a = run(0.0, &[6000.0, 6400.0, 5800.0, 6700.0]);
        let b = run(2.5, &[6200.0, 5600.0, 6900.0, 6500.0]);
        let h = heights(&[a.clone(), b.clone()]);
        let all: Vec<(f64, f32)> = (a.iter().chain(&b).map(|n| n.2))
            .zip(h.iter().flatten().copied())
            .collect();
        for x in &all {
            for y in &all {
                if x.0 < y.0 {
                    assert!(x.1 < y.1, "{x:?} under {y:?}");
                }
            }
        }
    }

    #[test]
    fn a_higher_word_after_a_high_passage_is_drawn_higher() {
        let passage = [6000.0, 7000.0, 6500.0, 7000.0, 6200.0, 7000.0];
        let mut notes = run(0.0, &[passage.as_slice(), &passage].concat());
        notes.extend(run(6.0, &[7200.0]));
        let h = heights(&[notes]);
        let word = *h[0].last().expect("the word");
        let passage_top = h[0][..12].iter().copied().fold(f32::MIN, f32::max);
        assert!(word > passage_top, "{word} over {passage_top}");
    }

    #[test]
    fn the_scale_drifts_without_jumps_within_a_section() {
        // Fifteen seconds low, fifteen two octaves higher, no break.
        let low: Vec<f64> = (0..30).map(|k| 5000.0 + 400.0 * f64::from(k % 2)).collect();
        let high: Vec<f64> = low.iter().map(|c| c + 2400.0).collect();
        let (lines, order) = lines(&[run(0.0, &[low, high].concat())]);
        let s = &scales(&lines, &order)[0];
        let moved = s.last().expect("notes").low - s[0].low;
        assert!(moved > 2000.0, "it follows the singing: {moved}");
        for pair in s.windows(2) {
            for d in [pair[1].low - pair[0].low, pair[1].high - pair[0].high] {
                assert!(d.abs() < moved / 4.0, "a step of {d} in {moved}");
            }
        }
    }

    #[test]
    fn a_break_starts_the_scale_afresh() {
        let after = run(20.0, &[6000.0, 6300.0, 6600.0, 5900.0]);
        let alone = heights(std::slice::from_ref(&after));
        // Before the break (SECTION_BREAK of silence), far higher.
        let before = run(10.0, &[8000.0, 8400.0, 8800.0, 9000.0, 8200.0]);
        assert!(20.0 - before.last().expect("notes").1 >= SECTION_BREAK);
        let both = heights(&[before, after]);
        assert_eq!(both[1], alone[0]);
    }

    #[test]
    fn a_near_flat_stretch_stays_compact() {
        let h = heights(&[run(0.0, &[6000.0, 6100.0, 6000.0, 6050.0, 6100.0, 6000.0])]);
        // Over the least span, a semitone is under a third of the lane.
        for &x in &h[0] {
            assert!(x.abs() <= 0.3, "{:?}", h[0]);
        }
        let (lines, order) = lines(&[run(0.0, &[6000.0, 6100.0, 6000.0])]);
        let s = scales(&lines, &order)[0][0];
        assert!((s.high - s.low - SCALE_LEAST_SPAN).abs() < 1e-6);
    }

    #[test]
    fn a_stray_note_is_pinned_to_the_edge_without_squeezing_the_rest() {
        let tune: Vec<f64> = (0..16)
            .map(|k| [5700.0, 5900.0, 6100.0, 6400.0][k % 4])
            .collect();
        let without = run(0.0, &tune);
        // "I" a short note an octave and a fourth under the rest.
        let mut with = without.clone();
        for n in &mut with[8..] {
            (n.0, n.1) = (n.0 + 0.3, n.1 + 0.3);
        }
        with.insert(8, (4.0, 4.3, 4000.0));
        let (h0, h1) = (heights(&[without])[0].clone(), heights(&[with])[0].clone());
        assert_eq!(h1[8], -1.0, "at the bottom");
        let rest: Vec<f32> = (h1[..8].iter().chain(&h1[9..])).copied().collect();
        for (a, b) in h0.iter().zip(&rest) {
            assert!((a - b).abs() < 0.05, "{h0:?} against {rest:?}");
        }
    }
}
