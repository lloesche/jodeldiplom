//! The words settled on the voice's notes.
//!
//! The path ([`crate::ctc`]) puts each word where the model hears its
//! letters. On a held note it hears the consonants and little of the
//! vowel, so a held vowel is left as a gap between two words and the word
//! put at its last consonants ("away · all": the held "aaall" a gap, "all"
//! at its "ll"); a line's last word ends long before its voice does; a word
//! runs on past the dip where its voice ends, into breaths and backing
//! sounds. Nothing in the path pulls a word onto its held vowel: a gap
//! between words costs nothing, nor does a blank inside a word where the
//! voice sings.
//!
//! So once the path is read, the words are settled on the voice
//! ([`settle`]), by its level and its pitch ([`Voice`]; the pitch as the
//! player's melody has it, [`Pitch`]) and the letters the model hears
//! surely ([`heard_letters`]), mapped on the model's frames ([`Map`]):
//! where the voice breaks (a pause, or a dip well under the singing around
//! it, [`DIP`]), and its notes (runs of one sung pitch; a new one where the
//! pitch moves by over half a semitone and stays, [`STEP`], or where the
//! voice starts again after a break or an unvoiced consonant, which goes
//! with the note it leads into, [`LEAD`]).
//!
//! - **A dip ends a word**: a word ends at a long break after it starts
//!   ([`LONG_BREAK`]: a new sound after it belongs to something else), or
//!   at any break after its last letter.
//! - **No held voice left between words**: within a line, a stretch of
//!   singing between two sure words goes to the second, from the first
//!   note after the first one's last (the first holds its note to its
//!   end), but not back over a break (what is sung before a dip is not the
//!   word heard after it); a sure word after unsure ones, a sure one before
//!   them, starts where the note it starts on does.
//! - **Unsure words on the notes**: words under the confidence threshold
//!   go onto the notes between their sure neighbours in the line, each on
//!   the one nearest where the path put it; by syllables where there are
//!   fewer notes than words, or no sure neighbour on a side
//!   ([`spread::interpolate`]).
//! - **A held vowel across a line boundary**: when a weak final syllable
//!   moves back across a pause, its original note can belong to the next
//!   line's opening vocalisation.
//! - **Held to the end**: a word lasts until the next one starts, or until
//!   the voice breaks ([`HOLD_MOST`] at most); a line's last word holds on
//!   until the voice does.
//! - **Letters say whose singing it is**: no word is held, and no start
//!   moved back, over a letter heard that is not the word's own (another
//!   word's, sung where the text has none: a chorus repeat it leaves out).
//!
//! Words set by hand keep their times; only times change, never a word.
//! Where the pitch is not known there are no notes, and where the level is
//! not known the breaks are the pauses alone and no word is held.

use crate::ctc::{Emissions, FrameClock};
use crate::spread::{self, Pacing};
use crate::tokens::Vocab;
#[cfg(test)]
use crate::VOCALS_RATE;
use crate::{Line, Word};

/// The pitch's frames a second.
pub const PITCH_FPS: f64 = 100.0;

/// How sure the tracker must be of a frame's pitch for it to count (out of
/// 255): as the player's melody counts its notes.
pub const SURE: u8 = 128;

/// How sure the model must be of a letter on a frame for it to be heard
/// there ([`heard_letters`]): more likely than everything else together.
pub const HEARD: f32 = 0.5;

/// How far under the loudest of the voice within [`AROUND`] either side a
/// frame is a dip, in dB. An unvoiced consonant between two notes ("away ·
/// all"'s break, "him"'s "h") is 6 to 10 dB under them; where a word's
/// voice ends ("lovers do", before the breaths after it) it falls 12 to 20
/// dB and more.
pub const DIP: f32 = 12.0;

/// How far either side, in seconds, a frame is held against the loudest of
/// the voice for a dip ([`DIP`]).
pub const AROUND: f64 = 0.5;

/// The fewest frames in a row a dip is (a single quieter frame is no
/// break).
pub const LEAST_DIP: usize = 2;

/// How long a break must be, in seconds, to end a word even before its
/// last letter: past a stop consonant's closure (a tenth of a second or
/// so), a new sound after it is another one ("lovers do": its "o" heard in
/// the breaths after the voice ended).
pub const LONG_BREAK: f64 = 0.2;

/// How far, in semitones, the pitch moves from a note's for a new note to
/// start, where it stays ([`HOLD`]): "through · all" slides from 69 to 68.2
/// into "all", where 0.75 missed it; a vibrato swings less from its note
/// over a tenth of a second. Against 0.75, it found 3 to 10 % more notes
/// in a song.
pub const STEP: f32 = 0.6;

/// How long, in seconds, the pitch stays where it moved for a new note.
pub const HOLD: f64 = 0.1;

/// The most unvoiced frames before a note that go with it (its consonant),
/// in seconds.
pub const LEAD: f64 = 0.2;

/// Unvoiced frames in a row that end a note (an unvoiced consonant, a
/// breath); one alone is the tracker's slip.
pub const UNVOICED: usize = 2;

/// The most, in seconds, a word is held on past where the path ends it:
/// the evidence songs' longest held note ran 1.7 s past it ("all of me"'s
/// "me"). A hold stops at a break and at another word's letters anyway;
/// this bounds it where the voice sings on without either.
pub const HOLD_MOST: f64 = 3.0;

/// The voice's pitch, frame by frame ([`PITCH_FPS`]), as a pitch tracker
/// heard it: the player's melody, as plain data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pitch {
    /// The pitch in hundredths of a MIDI note (6900 is A4), 0 where there
    /// is none.
    pub cents: Vec<u16>,
    /// How sure the tracker was there is a pitch, 0 to 255.
    pub sure: Vec<u8>,
}

/// The voice on the model's frames: its level, and its pitch where it has
/// one. Empty when not known.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Voice {
    /// Each frame's level, in dB.
    pub level: Vec<f32>,
    /// Each frame's pitch, in MIDI notes with their fraction: the median of
    /// the tracker's sure frames on it and one either side, where at least
    /// two are; `None` where it has none.
    pub pitch: Vec<Option<f32>>,
}

/// For each of `emissions`' frames, the letter (of `vocab`, upper case) the
/// model hears there at [`HEARD`] or more; `None` where it hears a blank, a
/// word break, or nothing surely.
pub fn heard_letters(emissions: &Emissions, vocab: &Vocab) -> Vec<Option<char>> {
    (0..emissions.frames())
        .map(|f| {
            let token = (0..vocab.len() as u32)
                .max_by(|&a, &b| emissions.at(f, a).total_cmp(&emissions.at(f, b)))?;
            let letter = vocab.tokens[token as usize].chars().next()?;
            let heard = emissions.at(f, token).exp() >= HEARD;
            (heard && letter.is_ascii_alphabetic() && token != vocab.blank).then_some(letter)
        })
        .collect()
}

/// One note, in frames.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Note {
    /// Where it starts: its consonant, else its first voiced frame.
    onset: usize,
    /// Its first voiced frame.
    from: usize,
    /// The frame after its last.
    end: usize,
}

/// The voice mapped for the words, on the model's frames: where it breaks,
/// its notes, and the letters heard.
#[derive(Clone, Debug)]
pub struct Map {
    clock: FrameClock,
    /// Each frame: whether the voice breaks there (a pause, or a dip).
    broken: Vec<bool>,
    /// Each frame: whether it is in a break of [`LONG_BREAK`] at least, or
    /// a pause.
    long: Vec<bool>,
    /// The notes, in order.
    notes: Vec<Note>,
    /// Each frame: the letter heard there ([`heard_letters`]).
    letters: Vec<Option<char>>,
    /// Whether the voice's level is known.
    heard: bool,
}

impl Map {
    /// The map of `voice`, with its `pauses` and the `letters` heard in it
    /// (each a frame of `clock`; any empty when not known).
    pub fn new(
        voice: &Voice,
        pauses: &[bool],
        letters: Vec<Option<char>>,
        clock: FrameClock,
    ) -> Map {
        let n = clock.frames;
        let paused = |f: usize| pauses.get(f).copied().unwrap_or(false);
        let around = (AROUND / clock.frame_seconds).round() as usize;
        let level = &voice.level;
        let mut dip: Vec<bool> = (0..n)
            .map(|f| {
                let Some(&here) = level.get(f) else {
                    return false;
                };
                let near = &level[f.saturating_sub(around)..(f + around + 1).min(level.len())];
                let loudest = near.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                here < loudest - DIP
            })
            .collect();
        for run in runs(&dip) {
            if run.len() < LEAST_DIP {
                dip[run].fill(false);
            }
        }
        let broken: Vec<bool> = (0..n).map(|f| paused(f) || dip[f]).collect();
        let least_long = (LONG_BREAK / clock.frame_seconds).round() as usize;
        let mut long = vec![false; n];
        for run in runs(&broken) {
            if run.len() >= least_long || run.clone().any(paused) {
                long[run].fill(true);
            }
        }
        let notes = notes_of(voice, &broken, clock);
        Map {
            clock,
            broken,
            long,
            notes,
            letters,
            heard: !level.is_empty(),
        }
    }

    /// The frame starting nearest `t` seconds.
    fn frame(&self, t: f64) -> usize {
        self.clock.nearest(t).min(self.broken.len())
    }

    /// Whether frame `f` is in a break.
    fn broken_at(&self, f: usize) -> bool {
        self.broken.get(f).copied().unwrap_or(false)
    }

    /// Whether a letter not among `own` is heard on frame `f`.
    fn foreign(&self, f: usize, own: &[char]) -> bool {
        self.letters
            .get(f)
            .copied()
            .flatten()
            .is_some_and(|c| !own.contains(&c))
    }

    /// The note sounding at frame `f` (its voiced frames), if one is.
    fn note_at(&self, f: usize) -> Option<&Note> {
        let k = self.notes.partition_point(|n| n.end <= f);
        self.notes.get(k).filter(|n| n.from <= f)
    }

    /// `w`'s end cut at a long break after its first sounding frame, or at
    /// any break after its last letter: a dip ends a word.
    fn cut(&self, w: &mut Word) {
        let (Some(start), Some(end)) = (w.start, w.end) else {
            return;
        };
        let (a, b) = (self.frame(start), self.frame(end));
        let Some(sounding) = (a..b).find(|&f| !self.broken[f]) else {
            return;
        };
        let last = start + f64::from(w.letters.iter().copied().fold(0.0f32, f32::max));
        let after_last = self.frame(last).max(sounding) + 1;
        let long = (sounding..b).find(|&f| self.long[f]);
        let any = (after_last..b).find(|&f| self.broken[f]);
        let Some(cut) = [long, any].into_iter().flatten().min() else {
            return;
        };
        w.end = Some(self.clock.time(cut).max(start + self.clock.frame_seconds));
        w.clip_letters();
    }

    /// `w`'s start moved back to frame `onset`, where that is before it
    /// with no break and no letter of another word heard between: what is
    /// sung before a dip is not the word heard after it.
    fn start_at(&self, w: &mut Word, onset: usize) {
        let Some(start) = w.start else {
            return;
        };
        let to = self.frame(start);
        let own = spelt(&w.text);
        let clear = (onset..to).all(|f| !self.broken[f] && !self.foreign(f, &own));
        if onset < to && clear {
            move_start(w, self.clock.time(onset));
        }
    }

    /// The start of `b`, the word after `a` in a line, moved back to the
    /// first note after `a`'s last (from its consonant, not before `a`'s
    /// end, nor before a break or a letter heard there that is not `b`'s):
    /// the singing between them is `b`'s, but what is sung before a dip is
    /// not the word heard after it.
    fn close_gap(&self, a: &Word, b: &mut Word) {
        let (Some(a_end), Some(b_start)) = (a.end, b.start) else {
            return;
        };
        let (from, to) = (self.frame(a_end), self.frame(b_start));
        if to <= from + 1 {
            return;
        }
        let own = spelt(&b.text);
        let floor = (from..to)
            .rev()
            .find(|&f| self.broken[f] || self.foreign(f, &own))
            .map_or(from, |f| f + 1);
        let after = match self.note_at(from.saturating_sub(1)) {
            Some(n) => n.end.max(floor),
            None => floor,
        };
        if let Some(note) = self.notes.iter().find(|n| n.from >= after && n.from < to) {
            self.start_at(b, note.onset.max(floor));
        }
    }

    /// The start of `w`, a sure word after unsure ones, moved back to the
    /// onset of the note it starts on (not before `floor` seconds, the end
    /// of the sure word before them): the unsure ones go on the notes
    /// before it.
    fn onto_its_note(&self, w: &mut Word, floor: f64) {
        let Some(start) = w.start else {
            return;
        };
        if let Some(note) = self.note_at(self.frame(start)) {
            self.start_at(w, note.onset.max(self.frame(floor)));
        }
    }

    /// The note onsets from frame `a` to before `b`, in seconds.
    fn onsets(&self, a: usize, b: usize) -> Vec<f64> {
        (self.notes.iter())
            .map(|n| n.onset)
            .filter(|&o| o >= a && o < b)
            .map(|o| self.clock.time(o))
            .collect()
    }

    /// The words of `line` under the confidence threshold (`sure` says
    /// which are not) with a sure neighbour on each side, put onto the
    /// notes between them: each on the onset nearest where the path put it
    /// (`heard`, each word's start on the path, else its start now), in
    /// order, one a word, each ending at the next or a break, the word
    /// before them by the first. Where the notes are fewer than the words,
    /// they are left as they are. Only the words `pacing` paces go on the
    /// notes.
    fn place_unsure(&self, line: &mut Line, sure: &[bool], heard: &[Option<f64>], pacing: Pacing) {
        let words = &mut line.words;
        let mut i = 0;
        while i < words.len() {
            if sure[i] {
                i += 1;
                continue;
            }
            let a = i;
            while i < words.len() && !sure[i] {
                i += 1;
            }
            let b = i;
            if a == 0 || b == words.len() {
                continue;
            }
            let (Some(left), Some(right)) = (words[a - 1].start, words[b].start) else {
                continue;
            };
            let onsets = self.onsets(self.frame(left) + 1, self.frame(right));
            let lead: Vec<_> = (a..b).filter(|&k| pacing.paces(&words[k])).collect();
            if lead.is_empty() || onsets.len() < lead.len() {
                continue;
            }
            let priors: Vec<_> = lead
                .iter()
                .map(|&k| heard[k].or(words[k].start).unwrap_or(left))
                .collect();
            let starts = nearest_in_order(&onsets, &priors);
            for (i, &k) in lead.iter().enumerate() {
                let start = starts[i];
                let next = starts.get(i + 1).copied().unwrap_or(right);
                let broken = (self.frame(start) + 1..self.frame(next)).find(|&f| self.broken_at(f));
                let end = broken.map_or(next, |f| self.clock.time(f));
                words[k].start = Some(start);
                words[k].end = Some(end.max(start + self.clock.frame_seconds));
            }
            let first = words[lead[0]].start;
            let before = &mut words[a - 1];
            if let (Some(end), Some(first), None) = (before.end, first, before.edit.pin) {
                before.end = Some(end.min(first));
                before.clip_letters();
            }
        }
    }

    /// Each word's end held on until the next word starts (the next line's
    /// first, for a line's last word), the voice breaks, or a letter is
    /// heard that is not of its sung part (its letters from its first
    /// vowel), at most [`HOLD_MOST`] past it; none where the voice's level
    /// is not known (the pauses alone do not say it sings).
    fn hold(&self, lines: &mut [Line]) {
        if !self.heard {
            return;
        }
        let mut next_start = f64::INFINITY;
        for w in lines
            .iter_mut()
            .rev()
            .flat_map(|l| l.words.iter_mut().rev())
        {
            if let (Some(end), None) = (w.end, w.edit.pin) {
                if end < next_start {
                    let limit = next_start.min(end + HOLD_MOST);
                    let letters = spelt(&w.text);
                    let own = &letters[first_vowel(&letters).unwrap_or(0)..];
                    let mut f = self.frame(end);
                    while f < self.broken.len()
                        && !self.broken[f]
                        && !self.foreign(f, own)
                        && self.clock.time(f + 1) <= limit
                    {
                        f += 1;
                    }
                    w.end = Some(self.clock.time(f).clamp(end, limit.max(end)));
                }
            }
            if let Some(start) = w.start {
                next_start = start;
            }
        }
    }
}

/// `lines`, as the path timed them, settled on the voice `map` has: each
/// word's end cut at a dip; the singing between two sure words (at
/// `confident` or more, or set by hand) in a line given to the second, and
/// a sure word after unsure ones started where its note does; the words
/// under it timed between their neighbours ([`spread::interpolate`]) and
/// put on the notes there; and each word held on until the next starts or
/// the voice breaks. No start moves, and no word is held, over a break or
/// another word's letters. Words set by hand keep their times. A word
/// under `confident` is sure all the same where it is held over a voiced
/// note longer than its letters need. The unsure words are given the time
/// as `pacing` says.
pub fn settle(lines: &mut [Line], map: &Map, confident: f32, pacing: Pacing) {
    settle_with_holds(lines, map, confident, pacing, &[]);
}

/// [`settle`], with optional per-line [`crate::ctc::LineHold`]s whose
/// [`crate::ctc::LineHold::start`] anchors act as start floors in
/// [`spread::interpolate_with`] for unsure opening words.
pub(crate) fn settle_with_holds(
    lines: &mut [Line],
    map: &Map,
    confident: f32,
    pacing: Pacing,
    holds: &[Option<crate::ctc::LineHold>],
) {
    let is_sure = |w: &Word| {
        let Some((a, b)) = w.start.zip(w.end) else {
            return false;
        };
        if w.edit.pin.is_some() || w.confidence >= confident {
            return true;
        }
        // Singing can support a sustained interval even when the English
        // spelling is a poor description of it. Require a real voiced core,
        // beyond the frames needed simply to walk the CTC token sequence.
        let (from, to) = (map.frame(a), map.frame(b));
        let letters = spelt(&w.text).len();
        let least = letters.max(3) + 2;
        if to < from + least || !map.heard {
            return false;
        }
        let first = map.notes.partition_point(|n| n.end <= from);
        let voiced: usize = map.notes[first..]
            .iter()
            .take_while(|n| n.from < to)
            .map(|n| n.end.min(to) - n.from.max(from))
            .sum();
        voiced >= least && voiced * 2 >= to - from
    };
    let sure: Vec<Vec<bool>> = (lines.iter())
        .map(|l| l.words.iter().map(is_sure).collect())
        .collect();
    for (line, sure) in lines.iter_mut().zip(&sure) {
        for w in line.words.iter_mut().filter(|w| w.edit.pin.is_none()) {
            map.cut(w);
        }
        // The end of the last sure word before each, if there is one: the
        // unsure words opening a line have no notes of their own to go on
        // (they go at a sung pace before the first sure one), so that one
        // keeps its start.
        let mut floor = None;
        for k in 1..line.words.len() {
            if sure[k - 1] {
                floor = line.words[k - 1].end.or(floor);
            }
            if !sure[k] || line.words[k].edit.pin.is_some() {
                continue;
            }
            let (before, after) = line.words.split_at_mut(k);
            if sure[k - 1] {
                map.close_gap(&before[k - 1], &mut after[0]);
            } else if let Some(floor) = floor {
                // Leave a frame per intervening word. When the path found
                // a short syllable there, don't take its entire interval
                // for the next word just because both share a pitch.
                let weak = sure[..k]
                    .iter()
                    .zip(before.iter())
                    .rev()
                    .take_while(|(s, _)| !**s)
                    .filter(|(_, w)| pacing.paces(w))
                    .count();
                let reserve = floor + weak as f64 * map.clock.frame_seconds;
                let occupied = before[k - 1].raw.filter(|&(a, b)| {
                    a >= floor
                        && b - a <= 0.16
                        && before[k - 1].confidence >= 0.15
                        && !before[k - 1].backing
                });
                map.onto_its_note(
                    &mut after[0],
                    occupied.map_or(reserve, |(_, b)| reserve.max(b)),
                );
            }
        }
    }
    let heard: Vec<Vec<Option<f64>>> = (lines.iter().zip(&sure))
        .map(|(l, sure)| {
            (l.words.iter().zip(sure))
                .map(|(w, &s)| if s { None } else { w.start })
                .collect()
        })
        .collect();
    spread::interpolate_with(lines, pacing, holds, |l, i, _| sure[l][i]);
    for ((line, sure), heard) in lines.iter_mut().zip(&sure).zip(&heard) {
        map.place_unsure(line, sure, heard, pacing);
    }
    // Interpolation can pull a weak final syllable back across a pause.
    // Its raw start can still locate the next line's opening vocalisation.
    for i in 1..lines.len() {
        let (before, after) = lines.split_at_mut(i);
        let (Some(last), Some(first), Some(&Some(raw))) = (
            before[i - 1].words.last(),
            after[0].words.first_mut(),
            heard[i - 1].last(),
        ) else {
            continue;
        };
        if !sure[i][0]
            || first.edit.pin.is_some()
            || first.backing
            || last.backing
            || first.edit.not_sung
            || last.edit.not_sung
            || !crate::glimpses::vocable(&first.text)
        {
            continue;
        }
        let (Some(end), Some(start), Some(note)) =
            (last.end, first.start, map.note_at(map.frame(raw)))
        else {
            continue;
        };
        let from = map.frame(end);
        if raw < start
            && start - map.clock.time(note.onset) <= HOLD_MOST
            && from < note.onset
            && map.long[from..note.onset].contains(&true)
        {
            map.start_at(first, note.onset);
        }
    }
    map.hold(lines);
}

/// The letters of `text` as the model spells them (upper case).
fn spelt(text: &str) -> Vec<char> {
    crate::tokens::normalize(text)
        .map(|s| s.chars().filter(char::is_ascii_alphabetic).collect())
        .unwrap_or_default()
}

/// Where the first vowel of `letters` (upper case) is: a "y" where there is
/// no other ("my").
fn first_vowel(letters: &[char]) -> Option<usize> {
    let at = |vowels: &[char]| letters.iter().position(|c| vowels.contains(c));
    at(&['A', 'E', 'I', 'O', 'U']).or_else(|| at(&['Y']))
}

/// `w`'s start moved back to `t` seconds, its letters with it: those up to
/// its first vowel from its new start as they were from its old one (its
/// consonants, then the vowel held), the rest where they were heard.
fn move_start(w: &mut Word, t: f64) {
    let Some(old) = w.start else {
        return;
    };
    // The vowel as the text has it, a letter of the word's own per
    // character (punctuation none).
    let letters: Vec<char> = (w.text.chars())
        .map(|c| {
            crate::tokens::latin(c)
                .and_then(|l| l.chars().next())
                .unwrap_or(' ')
        })
        .collect();
    let vowel = first_vowel(&letters).unwrap_or(0);
    let shift = (old - t) as f32;
    let mut before = 0.0f32;
    for (i, letter) in w.letters.iter_mut().enumerate() {
        if i > vowel {
            *letter += shift;
        }
        *letter = letter.max(before);
        before = *letter;
    }
    w.start = Some(t);
}

/// For each of `priors` (in order), one of `onsets` (in order): each a
/// different one, in order, as near its prior as can be (the least sum of
/// the distances). There are at least as many onsets as priors.
fn nearest_in_order(onsets: &[f64], priors: &[f64]) -> Vec<f64> {
    let (k, m) = (priors.len(), onsets.len());
    // cost[i][j]: the least sum for the first i + 1 priors, the last on
    // onset j; from[i][j]: the onset of the one before.
    let mut cost = vec![vec![f64::INFINITY; m]; k];
    let mut from = vec![vec![0usize; m]; k];
    for (i, &p) in priors.iter().enumerate() {
        let mut best = (f64::INFINITY, 0);
        for j in i..m {
            let here = (onsets[j] - p).abs();
            if i == 0 {
                cost[i][j] = here;
                continue;
            }
            if cost[i - 1][j - 1] < best.0 {
                best = (cost[i - 1][j - 1], j - 1);
            }
            cost[i][j] = best.0 + here;
            from[i][j] = best.1;
        }
    }
    let mut j = (k - 1..m)
        .min_by(|&x, &y| cost[k - 1][x].total_cmp(&cost[k - 1][y]))
        .unwrap_or(k - 1);
    let mut out = vec![0.0; k];
    for i in (0..k).rev() {
        out[i] = onsets[j];
        j = from[i][j];
    }
    out
}

/// The runs of `true` in `marks`, as ranges.
fn runs(marks: &[bool]) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut f = 0;
    while f < marks.len() {
        if !marks[f] {
            f += 1;
            continue;
        }
        let start = f;
        while f < marks.len() && marks[f] {
            f += 1;
        }
        out.push(start..f);
    }
    out
}

/// The notes of `voice` on `clock`'s frames, none over a `broken` frame:
/// runs of voiced frames, split where the pitch moves [`STEP`] from the
/// note's and stays there [`HOLD`], or where [`UNVOICED`] frames in a row
/// have no pitch; each with the unvoiced frames before it (not a break,
/// not another note's, [`LEAD`] at most) as its consonant.
fn notes_of(voice: &Voice, broken: &[bool], clock: FrameClock) -> Vec<Note> {
    let n = clock.frames.min(voice.pitch.len()).min(broken.len());
    let pitch = |f: usize| voice.pitch[f].filter(|_| !broken[f]);
    let hold = ((HOLD / clock.frame_seconds).round() as usize).max(1);
    let lead = (LEAD / clock.frame_seconds).round() as usize;
    // The pitch a note starting at `f` is at: the median of its first
    // voiced frames ([`HOLD`] of them at most); and whether it stays there,
    // all of them voiced and within half a semitone of it.
    let settles = |f: usize| -> (f32, bool) {
        let mut near: Vec<f32> = (f..(f + hold).min(n)).map_while(pitch).collect();
        let whole = near.len() == hold;
        near.sort_by(f32::total_cmp);
        let at = near.get(near.len() / 2).copied().unwrap_or(0.0);
        (at, whole && near.iter().all(|p| (p - at).abs() <= 0.5))
    };
    let mut notes: Vec<Note> = Vec::new();
    // The note being read: its onset, its first voiced frame, its pitch.
    let mut open: Option<(usize, usize, f32)> = None;
    let mut unvoiced = 0;
    for f in 0..n {
        let Some(p) = pitch(f) else {
            unvoiced += 1;
            if let Some((onset, from, _)) = open {
                if broken[f] || unvoiced >= UNVOICED {
                    let end = f + 1 - unvoiced;
                    notes.push(Note { onset, from, end });
                    open = None;
                }
            }
            continue;
        };
        unvoiced = 0;
        match open {
            None => {
                // Its consonant: the unvoiced frames before it, back to the
                // last note's end or a break.
                let floor = notes.last().map_or(0, |last| last.end);
                let mut onset = f;
                while onset > floor && f - onset < lead && !broken[onset - 1] {
                    onset -= 1;
                }
                open = Some((onset, f, settles(f).0));
            }
            Some((onset, from, at)) if (p - at).abs() > STEP => {
                let (moved, stays) = settles(f);
                if stays && (moved - at).abs() > STEP {
                    notes.push(Note {
                        onset,
                        from,
                        end: f,
                    });
                    open = Some((f, f, moved));
                }
            }
            Some(_) => {}
        }
    }
    if let Some((onset, from, _)) = open {
        notes.push(Note {
            onset,
            from,
            end: n - unvoiced,
        });
    }
    notes
}

#[cfg(test)]
mod tests;
