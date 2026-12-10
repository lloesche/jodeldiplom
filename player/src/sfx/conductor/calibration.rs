//! The game's sounds calibrated to the song's loudness: a loud song
//! takes them a little higher, a quiet one a little lower, so they sit
//! the same over each; and within a song, a quiet passage takes them a
//! little lower than the loud ones, by the same law ([`Course`]).
//!
//! The song's loudness is what the karaoke plays of it (ITU-R BS.1770,
//! LUFS: [`crate::work::loudness`]), integrated over the whole song and,
//! passage by passage, its short-term loudness (EBU Tech 3341: a window
//! of 3 s, every 100 ms). The sounds' level is [`super::LEVEL`] at
//! [`REFERENCE`], and moves by [`SLOPE`] dB for each LU the song (or the
//! passage) is louder or quieter, at most [`MOST`] dB either way; a song
//! not measured yet (or silent) is taken as at the reference. Each sound
//! takes its level as it starts and keeps it while it sounds
//! ([`super::Conductor::set_level`]). The Effects strip's fader is the
//! user's own on top (a bus level): at 0 dB, as calibrated.
//!
//! Fitted by ear: six songs set to sound right over them on the Effects
//! strip (at the old bus level, 8 dB), from -22.2 to -9.4 LUFS as played
//! (their instrumentals), the strip from -7 to -3 dB. [`REFERENCE`] is
//! their mean; the level there (their settings' mean, -4.67 dB) is folded
//! into [`super::LEVEL`]. [`SLOPE`] is their least-squares slope (0.05 its
//! standard error, R² 0.87; against the full mixes' loudness 0.28, R²
//! 0.84): the sounds follow a little over a quarter of the song's change.
//! One line fits them all, the quietest (a dynamic master 8 LU under the
//! reference) within 0.1 dB of its setting; the one song off it, by 0.9
//! dB, is a loud one set higher; the six off it by [`UP`] dB as a root
//! mean square. They were set as a bus level after the synth's
//! compressor; a sound's own level comes before it, the same step for all
//! but the biggest sounds, which its knee takes a little of
//! ([`super::LEVEL`]).
//!
//! Within a song the same line holds (one law across and within songs:
//! a passage is heard against its music as a song is), on its short-term
//! loudness ([`Course::of`]):
//!
//! - At a moment, the short-term loudness then: the window of the 3 s
//!   up to it, as a meter reads it live. A 3 s window is smooth by itself
//!   (a beat or a breath moves it little), and a sound takes it once, as
//!   it starts, so nothing smooths it further.
//! - Held to the song's own range: a window is taken no quieter than the
//!   low end of the song's loudness range and no louder than its high
//!   end (EBU Tech 3342, [`jodel_rhythm::loudness::range`]: the 10th and
//!   95th percentiles of the windows over its gate, -70 LUFS and 20 LU
//!   under their mean). Silence and near silence (a break, a silent
//!   start, a fade's tail) are under that gate, not the programme: they
//!   take the low end's level, the song's quietest passages', never the
//!   clamp's; so does the quietest tenth, which Tech 3342 counts as
//!   outliers.
//! - Up, the level is never more than [`UP`] over the song's whole one
//!   ([`trim`]): the loud passages already sounded right when the songs
//!   were set by ear (each set over the whole song, its loud parts heard
//!   the most, and the integrated loudness gates its quiet ones out), so
//!   they rise no further than the fit's own scatter. Down, the law's
//!   numbers hold to [`MOST`], the clamp across songs.
//!
//! A sound is given the course's level at the moment of the song it is
//! heard at (`crate::sfx`: a seek too, the course read where the song is
//! then); the result after the song, the song's whole level.

use jodel_rhythm::loudness::{range, SHORT_TERM, STEP};

/// The loudness the sounds' level is set for, LUFS as played.
pub const REFERENCE: f64 = -13.81;

/// How far the sounds' level follows the song's loudness, dB a LU.
pub const SLOPE: f64 = 0.27;

/// The most the level moves either way, dB: a song 15 LU from the
/// reference (-29 or 1 LUFS, a quiet classical track or one past any a
/// master gets to) is as far as it goes.
pub const MOST: f64 = 4.0;

/// How far over the song's whole level a loud passage takes the sounds,
/// dB: the six songs set by ear sit off the fitted line by 0.45 dB as a
/// root mean square (`the_songs_set_by_ear_land_near_their_settings_in_order`
/// works it out), so a passage up to that much higher is within what the
/// fit itself cannot tell apart.
pub const UP: f64 = 0.45;

/// The sounds' level for a song of loudness `lufs` (none: not measured, or
/// silent), dB from [`super::LEVEL`].
pub fn trim(lufs: Option<f64>) -> f32 {
    let Some(l) = lufs.filter(|l| l.is_finite()) else {
        return 0.0;
    };
    law(l, MOST) as f32
}

/// The law: the level for loudness `l`, LUFS, at most `up` dB and at
/// least [`MOST`] down, dB from [`super::LEVEL`].
fn law(l: f64, up: f64) -> f64 {
    (SLOPE * (l - REFERENCE)).clamp(-MOST, up)
}

/// The sounds' level over a song as it plays, dB from [`super::LEVEL`]: a
/// value a short-term window ([`STEP`] apart), each from the moment its
/// window ends; its level as a whole ([`trim`]) where there is none.
#[derive(Clone, Debug, PartialEq)]
pub struct Course {
    /// The song's level as a whole.
    whole: f32,
    /// The level as each window ends, in order.
    levels: Vec<f32>,
}

impl Course {
    /// A course at the level of a song of loudness `lufs` throughout (none:
    /// not measured, or silent: at the reference).
    pub fn flat(lufs: Option<f64>) -> Course {
        Course {
            whole: trim(lufs),
            levels: Vec::new(),
        }
    }

    /// The course of a song of integrated loudness `lufs` (none: silent)
    /// and short-term loudness `short` (LUFS, one a [`STEP`] from its
    /// start, [`jodel_rhythm::loudness::Meter::short_term`]); flat where it
    /// has no short-term value over the gates.
    pub fn of(lufs: Option<f64>, short: &[f64]) -> Course {
        if lufs.is_none_or(|l| !l.is_finite()) {
            return Course::flat(lufs);
        }
        let Some((low, high)) = range(short) else {
            return Course::flat(lufs);
        };
        let whole = trim(lufs);
        let up = (f64::from(whole) + UP).min(MOST);
        // Silence (minus infinity) and all under the range's gate are
        // under its low end: taken at it.
        let levels = (short.iter())
            .map(|&l| law(l.clamp(low, high), up) as f32)
            .collect();
        Course { whole, levels }
    }

    /// The song's level as a whole, dB ([`trim`]): after it, and where it
    /// was not measured over time.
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

    /// The level as each window ends, dB, in order (none: flat).
    pub fn levels(&self) -> &[f32] {
        &self.levels
    }
}

#[cfg(test)]
mod tests;
