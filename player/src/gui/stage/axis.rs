//! Edit Mode's one time map ([`Axis`]): the song's own lane as Karaoke mode
//! lays it ([`SongMap`]: the [`LaneMap`] made once with its words' layout,
//! faster through a dense passage, by [`super::Stage::song_lane`]), zoomed
//! by Inspect about the time it holds at the usual playhead ([`Zoom`]: the
//! one thing Edit Mode changes of the lane). The stage lays its lane by it,
//! the same code as in Karaoke mode (at 1×, following the playhead, the
//! lane is Karaoke mode's exactly); the window lays the waveform, the
//! spectrogram and Inspect's rows by it (their grids in its lane seconds,
//! [`Axis::warp`], so they stretch where the lane runs faster, as the
//! pills do) and takes its presses through it (on words, on labels, a kind
//! dropped from the palette, a pan), and draws the guides by it; so a
//! word's pill, its marks in the rows, the spectrogram and the waveform are
//! where one another are.

use super::lane_map::{LaneMap, Warp};
use crate::core::karaoke::edit::inspect::Zoom;

/// A song's lane as Karaoke mode lays it, in the stage's pixels: its map
/// (at the zoom of none: [`super::Lane::map`] is it zoomed), its usual
/// playhead across, and which way it runs (1: later to the right; -1: a
/// right-to-left song's).
#[derive(Clone, Debug, PartialEq)]
pub struct SongMap {
    /// Where each moment lies on it.
    pub map: LaneMap,
    /// The usual playhead, across.
    pub head: f32,
    /// Which way the song runs across.
    pub dir: f32,
}

#[cfg(test)]
impl SongMap {
    /// A lane at the usual speed all through in a window `(w, h)`, left to
    /// right, as a song with nothing dense has it.
    pub(crate) fn usual((w, h): (f32, f32)) -> SongMap {
        let lane = super::Lane::new((0.0, 0.0, w, h), 0.0);
        SongMap {
            map: lane.map,
            head: lane.head,
            dir: 1.0,
        }
    }
}

/// A song's lane zoomed (`by` times as wide about the time `at` the usual
/// playhead), in units `unit` of the stage's pixels each (1: the stage's
/// own; the window's scale: its points).
#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    song: SongMap,
    by: f64,
    at: f64,
    unit: f32,
}

impl Axis {
    /// `song`'s lane as `zoom` has it, `heard` seconds into the song (the
    /// time at the playhead while it follows it), in the stage's pixels.
    pub fn of(song: &SongMap, zoom: Zoom, heard: f64) -> Axis {
        Axis {
            song: song.clone(),
            by: zoom.by,
            at: zoom.focus(heard),
            unit: 1.0,
        }
    }

    /// The same map in units `unit` of the stage's pixels each (the window's
    /// points: its scale).
    pub fn in_units(self, unit: f32) -> Axis {
        Axis { unit, ..self }
    }

    /// Where `time` is across.
    pub fn x(&self, time: f64) -> f32 {
        let s = &self.song;
        let along = self.by * (s.map.at(time) - s.map.at(self.at));
        (f64::from(s.head) + f64::from(s.dir) * along) as f32 / self.unit
    }

    /// The time at `x` across: the inverse of [`Axis::x`].
    pub fn time(&self, x: f32) -> f64 {
        let s = &self.song;
        let along = f64::from(s.dir) * f64::from(x * self.unit - s.head) / self.by;
        s.map.time(s.map.at(self.at) + along)
    }

    /// The time held at the usual playhead.
    pub fn focus(&self) -> f64 {
        self.at
    }

    /// The usual playhead, across.
    pub fn head(&self) -> f32 {
        self.song.head / self.unit
    }

    /// The map a grid lays time by, where the lane runs faster somewhere
    /// (none: at one speed all through, a grid's seconds the song's own).
    pub fn warp(&self) -> Option<Warp> {
        Warp::of(&self.song.map, self.song.dir)
    }

    /// What a grid ([`Axis::warp`]'s lane seconds, else seconds) shows from
    /// `x0` to `x1` across, left to right: each moment where the lane has it,
    /// on a lane running right to left too.
    pub fn grid(&self, (x0, x1): (f32, f32)) -> (f64, f64) {
        let s = &self.song;
        let focus = self.warp().map_or(self.at, |w| w.on(self.at));
        let per = self.by * f64::from(s.map.base()) / f64::from(self.unit);
        let at = |x: f32| focus + f64::from(x - self.head()) / per;
        (at(x0), at(x1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song() -> SongMap {
        SongMap {
            map: LaneMap::new(300.0, &[(10.0, 10.5, 900.0)]),
            head: 400.0,
            dir: 1.0,
        }
    }

    /// The time held lies at the usual playhead at any zoom; zoomed twice,
    /// twice as far from it; in points, the scale times nearer; the map
    /// its own inverse; and a grid laid by its warp puts each time where
    /// the map does.
    #[test]
    fn an_axis_zooms_the_song_s_lane_about_the_time_held() {
        let s = song();
        for by in [0.5, 1.0, 2.0, 8.0] {
            let a = Axis::of(
                &s,
                Zoom {
                    by,
                    held: Some(9.9),
                },
                0.0,
            );
            assert!((a.x(9.9) - 400.0).abs() < 1e-3);
            for t in [3.0, 10.1, 10.4, 12.0] {
                let far = f64::from(a.x(t) - 400.0);
                assert!(
                    (far - by * (s.map.at(t) - s.map.at(9.9))).abs() < 1e-2,
                    "{t}"
                );
                assert!((a.time(a.x(t)) - t).abs() < 1e-4, "{t}");
                let p = a.clone().in_units(2.0);
                assert!((p.x(t) - a.x(t) / 2.0).abs() < 1e-3);
                let (u0, u1) = p.grid((0.0, 1000.0));
                let w = p.warp().unwrap();
                let on = (w.on(t) - u0) / (u1 - u0) * 1000.0;
                assert!((on as f32 - p.x(t)).abs() < 1e-2, "{t}: {on}");
            }
        }
    }
}
