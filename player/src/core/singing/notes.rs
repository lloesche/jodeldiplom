//! A song's notes, line by line: from the voice's melody, under the
//! words' letters ([`notes_of`]); a word without a pitch of its own on one
//! any-pitch note.

use jodel_rhythm::waveform::Melody;

use super::scale::{scales, Scale};

/// A note sung in a line: under which of its characters (from `from` to
/// `to`, fractions of a character where a letter is sung through it), when
/// (`start` to `end`, seconds into the song), its pitch (hundredths of a
/// MIDI note, as the melody has it), how high that is against the line's
/// middle, from -1 (its lowest) to 1 (its highest), and whether any pitch
/// counts on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// Where it starts, in characters of the line's text.
    pub from: f32,
    /// Where it ends.
    pub to: f32,
    /// How high: -1 to 1, 0 the line's middle.
    pub height: f32,
    /// When it starts, in seconds into the song.
    pub start: f64,
    /// When it ends.
    pub end: f64,
    /// Its pitch, in hundredths of a MIDI note.
    pub cents: f64,
    /// Which of the line's words it is of.
    pub word: usize,
    /// Whether any sound counts on it, at any pitch or none: the note of
    /// a word with no pitch of its own the melody is sure of (a rapped,
    /// spoken or screamed word), at the line's middle.
    pub any_pitch: bool,
}

/// A line's notes, and the pitch its heights are measured from and over.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineNotes {
    /// Its notes, in order.
    pub notes: Vec<Note>,
    /// The middle (height 0), in hundredths of a MIDI note.
    pub mid: f64,
    /// How far from the middle height 1 is.
    pub range: f64,
}

impl LineNotes {
    /// How high `cents` is against the line's middle (-1 to 1).
    pub fn height(&self, cents: f64) -> f32 {
        ((cents - self.mid) / self.range.max(1.0)).clamp(-1.0, 1.0) as f32
    }

    /// How high its notes `notes` are together: their heights' mean over
    /// their time (0 for none).
    pub fn word_height(&self, notes: std::ops::Range<usize>) -> f32 {
        let notes = self.notes.get(notes).unwrap_or_default();
        let long = |n: &Note| (n.end - n.start).max(1e-3);
        let time: f64 = notes.iter().map(long).sum();
        let sum: f64 = notes.iter().map(|n| f64::from(n.height) * long(n)).sum();
        (sum / time.max(1e-9)) as f32
    }
}

/// The least range, in hundredths of a semitone, a line's notes are spread
/// over each way from its middle: a line that stays closer keeps its notes
/// nearer the middle (4 semitones each way to the top).
const NOTE_RANGE: f64 = 400.0;
/// The most: notes further out (an octave each way) stay at the edge.
const NOTE_RANGE_MOST: f64 = 1200.0;
/// Keep sustained notes even when several share a single written vowel.
const NOTE_SECONDS: f64 = Melody::LEAST_NOTE as f64 / jodel_rhythm::waveform::FPS;

/// Where in `w` (in characters, a fraction through one) the voice is at
/// `t`: by its letters' times where it has them (each letter from its
/// time to the next's), else spread evenly over the word.
fn char_at(w: &jodel_lyrics::Word, t: f64) -> f32 {
    let n = w.text.chars().count();
    let (Some(start), Some(end)) = (w.start, w.end) else {
        return 0.0;
    };
    if n == 0 {
        return 0.0;
    }
    let times: Option<Vec<f64>> = (w.letters.len() == n)
        .then(|| (0..n).map(|i| w.letter_at(i)).collect())
        .flatten();
    let Some(times) = times else {
        return (n as f64 * ((t - start) / (end - start).max(1e-3)).clamp(0.0, 1.0)) as f32;
    };
    for i in 0..n {
        let from = times[i];
        let to = if i + 1 < n { times[i + 1] } else { end };
        if t < to || i + 1 == n {
            let share = ((t - from) / (to - from).max(1e-3)).clamp(0.0, 1.0);
            return (i as f64 + share) as f32;
        }
    }
    n as f32
}

/// Where a line's notes sit when no pitch is heard on it nor anywhere in
/// the song (hundredths of a MIDI note: middle C). Only any-pitch notes
/// are there, and their pitch is never judged; it only places them.
const NO_PITCH_MIDDLE: f64 = 6000.0;

/// The middle of `notes` (pitch, how long): half the singing below it,
/// half above; none for none.
fn middle(notes: &[(f64, f64)]) -> Option<f64> {
    let mut by = notes.to_vec();
    by.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = by.iter().map(|n| n.1).sum::<f64>() / 2.0;
    let mut sum = 0.0;
    for (c, d) in &by {
        sum += d;
        if sum >= half {
            return Some(*c);
        }
    }
    by.last().map(|n| n.0)
}

/// The notes of word `k` whose pitch was set by hand, `(from, to)`
/// (hundredths of a MIDI note at its start and its end: [`jodel_lyrics::WordEdit::pitch`]),
/// under its letters from `at` on (`n` of them) and over its time `(start,
/// end)`, each with how long it is heard: one note under all of it where
/// the two are the same, else a slide, the first half of it on the first,
/// the second on the second (its string an S from one to the other).
fn by_hand(
    (from, to): (f64, f64),
    (at, n): (f32, f32),
    (start, end): (f64, f64),
    k: usize,
) -> Vec<(Note, f64)> {
    let note = |(a, b): (f32, f32), (s, e): (f64, f64), cents: f64| {
        let note = Note {
            from: a,
            to: b,
            height: 0.0,
            start: s,
            end: e,
            cents,
            word: k,
            any_pitch: false,
        };
        (note, e - s)
    };
    if (to - from).abs() < 1.0 {
        return vec![note((at, at + n), (start, end), from)];
    }
    let (half, mid) = (at + n / 2.0, (start + end) / 2.0);
    vec![
        note((at, half), (start, mid), from),
        note((half, at + n), (mid, end), to),
    ]
}

/// A word of a line as [`notes_of`] places it.
struct Placed {
    /// Where it starts in the line's text, in characters.
    from: f32,
    /// Where it ends.
    to: f32,
    /// When it starts, in seconds into the song.
    start: f64,
    /// When it ends.
    end: f64,
    /// Whether it gets notes: a lead word.
    lead: bool,
    /// Its notes, each with how long it is heard (0: not heard, placed).
    notes: Vec<(Note, f64)>,
}

/// The notes `melody` sings `line` on ([`Melody::notes_between`] of each
/// lead word, not a backing one nor one marked as not to be sung
/// ([`jodel_lyrics::Word::not_sung`]), what is not a note taken out), each
/// under the letters sung then; its height its pitch against the line's
/// middle (the median over its notes' length), spread over the line's own
/// range ([`NOTE_RANGE`] to [`NOTE_RANGE_MOST`]), one further out at its
/// edge: never folded by an octave, so the line keeps the melody's shape.
/// A word's notes go under all of it, end to end, and over all its time.
/// Every lead word gets a note: one without a pitch of its own one flat
/// any-pitch note ([`Note::any_pitch`]) under all of it at the line's
/// middle. A word whose pitch was set by hand ([`jodel_lyrics::WordEdit::pitch`])
/// is sung on that instead of the melody ([`by_hand`]). A line with no note heard has its middle where the melody is
/// over it, else anywhere in the song, else [`NO_PITCH_MIDDLE`]. None where
/// it has no lead word.
///
/// Whether `w` is a timed lead word that produces notes in [`notes_of`].
fn is_lead_word(w: &jodel_lyrics::Word) -> bool {
    !w.omitted && w.start.zip(w.end).is_some_and(|(a, b)| b > a) && !w.backing && !w.edit.not_sung
}

/// Zero-allocation iterator over the sung-line spans
/// `(first_note_start, last_note_end)` of `lyrics`: exact match with
/// [`Notes::new`] whenever a melody is present (independent of the melody's
/// pitches, because every lead word gets at least one note spanning its full
/// `(start, end)`).
pub fn sung_lines_iter(lyrics: &jodel_lyrics::Lyrics) -> impl Iterator<Item = (f64, f64)> + '_ {
    lyrics
        .lines
        .iter()
        .filter(|l| !l.words.is_empty())
        .filter_map(|l| {
            let first = l.words.iter().find(|w| is_lead_word(w))?;
            let last = l.words.iter().rev().find(|w| is_lead_word(w))?;
            Some((first.start?, last.end?))
        })
}

/// Owned [`sung_lines_iter`].
pub fn sung_lines_of(lyrics: &jodel_lyrics::Lyrics) -> Vec<(f64, f64)> {
    sung_lines_iter(lyrics).collect()
}

/// [`Melody::notes_between`]: jodel_rhythm::waveform::Melody::notes_between
pub fn notes_of(line: &jodel_lyrics::Line, melody: &Melody) -> LineNotes {
    let mut at = 0.0f32;
    let mut words: Vec<Placed> = Vec::new();
    for (k, w) in line.words.iter().enumerate() {
        if k > 0 {
            at += 1.0;
        }
        let n = w.text.chars().count() as f32;
        // Only the lead's words: a backing part in parentheses (an echo) is
        // quieter under it, its pitch unsure and its time squeezed between
        // the lead's. A lead word heard weakly is timed between its
        // neighbours, close enough for the melody sung there. Not a word
        // marked as not to be sung: the record sings it.
        let lead = is_lead_word(w);
        let (ws, we) = (w.start.unwrap_or(0.0), w.end.unwrap_or(0.0));
        let mut own: Vec<(Note, f64)> = Vec::new();
        if let (true, Some(pitch)) = (lead, w.edit.pitch) {
            own = by_hand(pitch, (at, n), (ws, we), k);
        } else if lead {
            for (a, b, c) in melody.notes_between(ws, we) {
                let (from, to) = (at + char_at(w, a), at + char_at(w, b));
                // The melody already rejects unstable short runs. Keep a
                // fragment clipped by a word boundary when it fills most
                // of that word, including quick sung syllables.
                if b - a + 1e-8 >= NOTE_SECONDS.min((we - ws) * 0.5) {
                    let note = Note {
                        from,
                        to,
                        height: 0.0,
                        start: a,
                        end: b,
                        cents: c,
                        word: k,
                        any_pitch: false,
                    };
                    own.push((note, b - a));
                }
            }
        }
        // Under the whole word, end to end and over all its time: its
        // first note from its first letter, its last to its last, each on
        // to the next.
        if let Some(first) = own.first_mut() {
            first.0.from = at;
            first.0.start = ws;
        }
        if let Some(last) = own.last_mut() {
            last.0.to = at + n;
            last.0.end = we;
        }
        // So a word's notes lie end to end, in order, none overlapping
        // another (what a word's bubble drawn through them counts on).
        for i in 1..own.len() {
            own[i - 1].0.to = own[i].0.from;
            own[i - 1].0.end = own[i].0.start;
        }
        words.push(Placed {
            from: at,
            to: at + n,
            start: ws,
            end: we,
            lead,
            notes: own,
        });
        at += n;
    }
    let heard: Vec<(f64, f64)> = (words.iter())
        .flat_map(|w| w.notes.iter().map(|(n, d)| (n.cents, *d)))
        .collect();
    // The middle: half the singing below it, half above. A line with no
    // note heard: where the melody is over it, or anywhere in the song.
    let mid = match middle(&heard) {
        Some(mid) => mid,
        None if words.iter().any(|w| w.lead) => {
            let span = (words.iter().filter(|w| w.lead)).fold((f64::INFINITY, 0.0f64), |s, w| {
                (s.0.min(w.start), s.1.max(w.end))
            });
            let over = |(a, b): (f64, f64)| -> Vec<(f64, f64)> {
                (melody.notes_between(a, b).into_iter())
                    .map(|(a, b, c)| (c, b - a))
                    .collect()
            };
            middle(&over(span))
                .or_else(|| middle(&over((0.0, f64::MAX))))
                .unwrap_or(NO_PITCH_MIDDLE)
        }
        None => return LineNotes::default(),
    };
    // No note is folded by an octave towards the middle: one far below its
    // neighbours stays below them, as the melody runs (the judging is
    // octaves aside anyway). The range is the typical notes' spread, one
    // further out than [`NOTE_RANGE_MOST`] left out of it and pinned to
    // the edge, so it does not squeeze the rest together.
    let range = heard
        .iter()
        .map(|n| (n.0 - mid).abs())
        .filter(|&d| d <= NOTE_RANGE_MOST)
        .fold(NOTE_RANGE, f64::max);
    // Every lead word gets a note: one without a pitch of its own, one
    // any-pitch note under all of it at the line's middle.
    for (k, w) in words.iter_mut().enumerate() {
        if !w.lead || !w.notes.is_empty() {
            continue;
        }
        let note = Note {
            from: w.from,
            to: w.to,
            height: 0.0,
            start: w.start,
            end: w.end,
            cents: mid,
            word: k,
            any_pitch: true,
        };
        w.notes.push((note, 0.0));
    }
    let mut out = LineNotes {
        notes: Vec::new(),
        mid,
        range,
    };
    for w in words {
        for (mut n, _) in w.notes {
            n.height = out.height(n.cents);
            out.notes.push(n);
        }
    }
    out
}
/// A song's notes as the game holds the singing to them: each sung line's
/// ([`notes_of`]), and in time every note, every word (by when it ends) and
/// every line with notes (by when it ends); moved into the key the song is
/// heard in ([`Notes::set_key`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Notes {
    /// Each sung line's notes, by its index among the song's sung lines.
    pub lines: Vec<LineNotes>,
    /// Every note in time: start, end, line, note.
    order: Vec<(f64, f64, usize, usize)>,
    /// Every word with notes, by when it ends: its line, word and end.
    words: Vec<(usize, usize, f64)>,
    /// Each of those words' place among them, by its line and word.
    word_order: std::collections::HashMap<(usize, usize), usize>,
    /// Every line with notes, by when it ends: its line and end.
    phrases: Vec<(usize, f64)>,
    /// The key they are in, in semitones from the song's own.
    shift: i8,
    /// Each note's scale on the game's lane (that of its section), by its
    /// line and index there.
    scales: Vec<Vec<Scale>>,
    /// The original voice's pitched frames, independent of how far
    /// adjacent notes are extended to carry their labels.
    supported: Vec<bool>,
    /// Manual pitches remain scorable even if the tracker missed them.
    manual: std::collections::HashSet<(usize, usize)>,
}

impl Notes {
    /// The notes `melody` sings `lyrics`' sung lines (those with words) on,
    /// in the song's own key.
    pub fn new(lyrics: &jodel_lyrics::Lyrics, melody: &Melody) -> Notes {
        let lines: Vec<LineNotes> = lyrics
            .lines
            .iter()
            .filter(|l| !l.words.is_empty())
            .map(|l| notes_of(l, melody))
            .collect();
        let mut order: Vec<(f64, f64, usize, usize)> = lines
            .iter()
            .enumerate()
            .flat_map(|(l, ln)| {
                ln.notes
                    .iter()
                    .enumerate()
                    .map(move |(k, n)| (n.start, n.end, l, k))
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ends: std::collections::HashMap<(usize, usize), f64> = Default::default();
        for (l, ln) in lines.iter().enumerate() {
            for n in &ln.notes {
                let e = ends.entry((l, n.word)).or_insert(n.end);
                *e = e.max(n.end);
            }
        }
        let mut words: Vec<(usize, usize, f64)> =
            ends.into_iter().map(|((l, w), e)| (l, w, e)).collect();
        words.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        let mut phrases: Vec<(usize, f64)> = (lines.iter().enumerate())
            .filter_map(|(l, ln)| Some((l, ln.notes.last()?.end)))
            .collect();
        phrases.sort_by(|a, b| a.1.total_cmp(&b.1));
        let word_order = (words.iter().enumerate())
            .map(|(k, &(l, w, _))| ((l, w), k))
            .collect();
        let scales = scales(&lines, &order);
        let supported = melody
            .cents
            .iter()
            .zip(&melody.sure)
            .map(|(&c, &s)| c > 0 && s >= Melody::SURE)
            .collect();
        let manual = lyrics
            .lines
            .iter()
            .filter(|l| !l.words.is_empty())
            .enumerate()
            .flat_map(|(l, line)| {
                line.words
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.edit.pitch.is_some())
                    .map(move |(k, _)| (l, k))
            })
            .collect();
        Notes {
            lines,
            order,
            words,
            word_order,
            phrases,
            shift: 0,
            scales,
            supported,
            manual,
        }
    }

    /// Into the key `semitones` from the song's own: every note moved by
    /// the change, their heights in their lines as they were. How far they
    /// moved, in hundredths of a semitone.
    pub fn set_key(&mut self, semitones: i8) -> f64 {
        let by = 100.0 * f64::from(i32::from(semitones) - i32::from(self.shift));
        self.shift = semitones;
        for line in &mut self.lines {
            line.mid += by;
            for note in &mut line.notes {
                note.cents += by;
            }
        }
        for s in self.scales.iter_mut().flatten() {
            s.low += by;
            s.high += by;
        }
        by
    }

    /// How high `cents` is on the game's lane by line `l`'s note `k`'s
    /// scale (its section's, drifting with the singing around it); none
    /// for no such note.
    pub fn lane_height(&self, l: usize, k: usize, cents: f64) -> Option<f32> {
        Some(self.scales.get(l)?.get(k)?.height(cents))
    }

    /// How many hundredths of a semitone line `l`'s note `k`'s scale on the
    /// game's lane puts between the lane's middle and its top (what a drag
    /// up or down the lane is worth); none for no such note.
    pub fn lane_reach(&self, l: usize, k: usize) -> Option<f64> {
        let s = self.scales.get(l)?.get(k)?;
        Some((s.high - s.low).max(1.0) / 2.0)
    }

    /// The key they are in, in semitones from the song's own.
    pub fn shift(&self) -> i8 {
        self.shift
    }

    /// The note sung at `t` (none between the notes): its line and index.
    pub fn note_at(&self, t: f64) -> Option<(usize, usize)> {
        let i = self.order.partition_point(|n| n.0 <= t);
        let n = self.order.get(i.checked_sub(1)?)?;
        (t < n.1).then_some((n.2, n.3))
    }

    /// A target for this microphone frame. A drawn note can extend over
    /// a consonant or breath that should contribute neither a hit nor a miss.
    pub fn target_at(&self, t: f64) -> Option<(usize, usize)> {
        let (l, k) = self.note_at(t)?;
        let n = &self.lines[l].notes[k];
        let f = (t * jodel_rhythm::waveform::FPS + 1e-7).floor() as usize;
        (n.any_pitch || self.supported.get(f) == Some(&true) || self.manual.contains(&(l, n.word)))
            .then_some((l, k))
    }

    /// The note sung at `t` seconds into the song (none between the
    /// notes): the word it is of (its line and its index there) and its
    /// pitch, in hundredths of a MIDI note.
    pub fn word_at(&self, t: f64) -> Option<((usize, usize), f64)> {
        let (l, k) = self.note_at(t)?;
        let n = &self.lines[l].notes[k];
        Some(((l, n.word), n.cents))
    }

    /// The note sung at `t`, as [`Notes::word_at`], if it has a pitch to
    /// hold a voice to (not an any-pitch note: [`Note::any_pitch`]).
    pub fn pitched_at(&self, t: f64) -> Option<((usize, usize), f64)> {
        let (l, k) = self.target_at(t)?;
        let n = &self.lines[l].notes[k];
        (!n.any_pitch).then_some(((l, n.word), n.cents))
    }

    /// Every word with notes, by when it ends: its line, word and end.
    pub fn words(&self) -> &[(usize, usize, f64)] {
        &self.words
    }

    /// Line `l`'s word `w`'s place among [`Notes::words`].
    pub fn word_order(&self, l: usize, w: usize) -> Option<usize> {
        self.word_order.get(&(l, w)).copied()
    }

    /// Every line with notes, by when it ends: its line and end.
    pub fn phrases(&self) -> &[(usize, f64)] {
        &self.phrases
    }
}
