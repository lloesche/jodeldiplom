//! A song's moods as the Story tab shows them ([`Panel`]): its energy and
//! brightness over time, its sections' best words, and the song's wheel of
//! moods. Made from the moods kept and where the song's sections start
//! (the backdrop's, from its bars), read off the window's thread.

use super::{Moods, Summary};

/// The words a section names.
pub const SECTION_WORDS: usize = 3;
/// The spokes of the song's wheel: its best words.
pub const SPOKES: usize = 8;

/// A stretch of the song between two section starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    /// Where it starts, seconds.
    pub from: f32,
    /// Where it ends, seconds.
    pub to: f32,
    /// Its energy, -1..1.
    pub energy: f32,
    /// Its brightness, -1..1.
    pub brightness: f32,
    /// Its best words with their lifts, the best first.
    pub top: Vec<(&'static str, f32)>,
}

/// A song's moods, ready to draw.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    /// How long the song is, seconds (the end of its last window).
    pub seconds: f32,
    /// Each window's middle (seconds), energy and brightness, in order.
    pub points: Vec<(f32, f32, f32)>,
    /// Its sections, in order (one, the whole song, where none are known).
    pub sections: Vec<Section>,
    /// The whole song's energy and brightness.
    pub song: (f32, f32),
    /// The wheel's spokes: the song's best words with their lifts, the best
    /// first (the middle's word).
    pub wheel: Vec<(&'static str, f32)>,
}

impl Panel {
    /// The panel of `moods`, its sections starting at `starts` (seconds;
    /// those past its end or within a second of either end left out).
    /// None without a window.
    pub fn of(moods: &Moods, starts: &[f64]) -> Option<Panel> {
        let song = moods.song()?;
        let last = moods.windows.last()?;
        let seconds = last.start + last.seconds;
        let points = (moods.windows.iter())
            .map(|w| {
                let s = moods.window(w);
                (w.start + w.seconds / 2.0, s.energy, s.brightness)
            })
            .collect();
        let mut edges = vec![0.0f32];
        edges.extend((starts.iter().map(|&s| s as f32)).filter(|&s| s > 1.0 && s < seconds - 1.0));
        edges.push(seconds);
        let sections = (edges.windows(2))
            .filter_map(|e| {
                let s: Summary = moods.summary(e[0], e[1])?;
                Some(Section {
                    from: e[0],
                    to: e[1],
                    energy: s.energy,
                    brightness: s.brightness,
                    top: s.top(SECTION_WORDS),
                })
            })
            .collect();
        Some(Panel {
            seconds,
            points,
            sections,
            song: (song.energy, song.brightness),
            wheel: song.top(SPOKES),
        })
    }

    /// The word in the wheel's middle: the song's best.
    pub fn middle(&self) -> &'static str {
        self.wheel.first().map_or("", |(w, _)| w)
    }
}
