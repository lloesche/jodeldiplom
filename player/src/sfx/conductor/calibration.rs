//! The game's sounds kept under the song: each sound's level follows the
//! loudness of the music it is heard over, one for one, so the sounds keep
//! the same distance under the music in a quiet verse as in a loud
//! chorus, and in a quiet song as in a loud one. They support the song and
//! never overtake it: too quiet is never a problem, too loud always is, so
//! every choice here goes down.
//!
//! The music's loudness is what the karaoke plays of the song (its stems,
//! the voice at the Karaoke tab's default level: ITU-R BS.1770, LUFS,
//! [`crate::work::loudness`]), measured as the song is prepared: its
//! integrated loudness over the whole song and its short-term loudness
//! over time (EBU Tech 3341: a window of 3 s, every 100 ms).
//!
//! The rule ([`level`]): a passage at [`REFERENCE`] or louder takes the
//! sounds at [`super::LEVEL`] (0 dB, their full level, never more); a
//! quieter one takes them as many dB down as it is LU quieter, down to
//! [`FLOOR`]. The reference is set from the songs whose sounds sat right
//! (pop and dance masters around -11.5 LUFS short-term as played): there
//! a word's pop (about -21.9 LUFS momentary at 0 dB, its clinks with it)
//! sits about 11 LU under the music, and so it does over every passage the
//! rule reaches; louder passages take the sounds no higher, so there they
//! sit further under. The floor is a safety net for near silence (a break,
//! a fade's tail, a line sung over nothing): never quieter than that, so a
//! sound is still there, and never louder than the rule (silence is not
//! held up to the song's quieter passages: that would lift the sounds
//! over the music where it is quietest).
//!
//! A sound takes its level as it starts and keeps it while it sounds
//! ([`super::Conductor::set_level`], carried on each of its notes, the
//! synth's compressor hearing it as at 0 dB so the level lands in full on
//! loud sounds and soft ones alike). The music it sits on is the passage
//! around it ([`Course::of`]): the quietest of the short-term windows
//! ending from its start to [`AHEAD`] later, so the 3 s before it and the
//! 3 s after it both count and a sound at a sudden drop (a chorus into a
//! quiet bridge) is already down for the quiet part, while one at a sudden
//! rise waits for the loud part to be under way. The Effects strip's fader
//! is the user's own on top (a bus level): at 0 dB, as set here.
//!
//! A sound is given the course's level at the moment of the song it is
//! heard at (`crate::sfx`: a seek too, the course read where the song is
//! then); the result after the song takes the song's whole level (its
//! integrated loudness by the same rule).

use jodel_rhythm::loudness::{SHORT_TERM, STEP};

/// The music's loudness at which (and over which) the sounds play at their
/// full level, LUFS short-term as played.
pub const REFERENCE: f64 = -11.0;

/// The lowest the sounds go, dB from [`super::LEVEL`]: music 20 LU under
/// the reference (-31 LUFS) or quieter, and silence.
pub const FLOOR: f32 = -20.0;

/// How far after a sound's start the music it sits on is read, seconds: a
/// short-term window's length, so the passage read spans the 3 s before
/// the sound and the 3 s after it.
pub const AHEAD: f64 = SHORT_TERM;

/// The sounds' level over music of loudness `lufs` (LUFS; minus infinity:
/// silence), dB from [`super::LEVEL`]: as far under 0 as the music is
/// under [`REFERENCE`], never over 0, never under [`FLOOR`] (not a number:
/// the floor).
pub fn level(lufs: f64) -> f32 {
    if lufs.is_nan() {
        return FLOOR;
    }
    ((lufs - REFERENCE).min(0.0) as f32).max(FLOOR)
}

/// The sounds' level over a song as it plays, dB from [`super::LEVEL`]: a
/// value a short-term window ([`STEP`] apart), each from the moment its
/// window ends; its level as a whole where there is none.
#[derive(Clone, Debug, PartialEq)]
pub struct Course {
    /// The song's level as a whole.
    whole: f32,
    /// The level as each window ends, in order.
    levels: Vec<f32>,
}

impl Course {
    /// The course of a song of integrated loudness `lufs` (none: silent)
    /// and short-term loudness `short` (LUFS, one a [`STEP`] from its
    /// start, [`jodel_rhythm::loudness::Meter::short_term`]; minus
    /// infinity: silence): at each window's end the [`level`] of the
    /// quietest window ending from then to [`AHEAD`] later (the last ones,
    /// of those there are). With no short-term values: the whole's
    /// throughout.
    pub fn of(lufs: Option<f64>, short: &[f64]) -> Course {
        let whole = lufs.map_or(FLOOR, level);
        let each: Vec<f32> = short.iter().map(|&l| level(l)).collect();
        let ahead = (AHEAD / STEP).round() as usize;
        let levels = (0..each.len())
            .map(|k| {
                let end = (k + ahead + 1).min(each.len());
                each[k..end].iter().copied().fold(0.0, f32::min)
            })
            .collect();
        Course { whole, levels }
    }

    /// The song's level as a whole, dB ([`level`] of its integrated
    /// loudness; silent: the floor): after it, and where it has no
    /// short-term values.
    pub fn whole(&self) -> f32 {
        self.whole
    }

    /// The level `t` seconds into the song, dB: the last window's ended by
    /// then (the first's before it ends, the last's after the song; a time
    /// not a number: the whole's).
    pub fn at(&self, t: f64) -> f32 {
        let (Some(&first), Some(&last)) = (self.levels.first(), self.levels.last()) else {
            return self.whole;
        };
        if t.is_nan() {
            return self.whole;
        }
        // A little over a step's rounding, so a window's own end is its.
        let x = ((t - SHORT_TERM) / STEP + 1e-9).floor();
        if x <= 0.0 {
            return first;
        }
        self.levels.get(x as usize).copied().unwrap_or(last)
    }

    /// The level as each window ends, dB, in order (none: the whole's
    /// throughout).
    pub fn levels(&self) -> &[f32] {
        &self.levels
    }
}

#[cfg(test)]
mod tests;
