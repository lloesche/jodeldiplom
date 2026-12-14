//! Alignment tracks in the voice lane's scrolling tiles.
use super::{paint::Columns, Pen, TILE};
use crate::core::karaoke::edit::inspect::Track;
use crate::gui::pixels::{mix, Target};
use std::sync::Arc;

/// Inspect's rows over the seconds shown: the time scale they share with
/// the waveform, with no mutable playback or editing state.
#[derive(Clone, Debug)]
pub struct Plot {
    /// The seconds shown, and the follow of the waveform's tiles.
    pub(crate) span: (f64, f64, Option<f64>),
    /// The playhead, where it shows.
    pub(crate) head: Option<f64>,
    /// The map its seconds are lane seconds of, where the lane runs faster
    /// somewhere ([`Columns::warp`]).
    pub(crate) warp: Option<crate::gui::stage::lane_map::Warp>,
    /// The rows, top to bottom.
    pub(crate) rows: Vec<Track>,
}
impl Plot {
    /// Whether `b` paints as it does: the same rows (made afresh each frame
    /// from the state: compared by what they hold) at the same follow.
    pub(super) fn same(&self, b: &Self) -> bool {
        self.span.2 == b.span.2
            && self.warp == b.warp
            && self.rows.len() == b.rows.len()
            && (self.rows.iter().zip(&b.rows)).all(|(a, b)| {
                a.kind == b.kind
                    && (Arc::ptr_eq(&a.marks, &b.marks) || a.marks == b.marks)
                    && match (&a.spectrum, &b.spectrum) {
                        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
                        (x, y) => x.is_none() && y.is_none(),
                    }
            })
    }
}
pub(super) fn paint(target: &mut Target, pen: &mut Pen, p: &Plot, cols: &Columns, h: usize) {
    let (ink, dim, accent, base) = (pen.ink(), pen.dim(), pen.accent(), pen.ruler());
    let line = pen.metrics.line();
    let font = pen.metrics.font_px;
    let face = pen.faces.get(super::NUMBERS);
    let units: usize = p.rows.iter().map(Track::units).sum();
    let mut offset = 0;
    for (i, r) in p.rows.iter().enumerate() {
        let top = offset * h / units;
        offset += r.units();
        let bottom = offset * h / units;
        let height = bottom - top;
        if height < 4 * line {
            continue;
        }
        if let Some(spectrum) = &r.spectrum {
            let palette: [[u8; 3]; 256] = std::array::from_fn(|i| {
                let t = i as f32 / 255.;
                if t < 0.6 {
                    mix(base, [39, 166, 193], t / 0.6)
                } else {
                    mix([39, 166, 193], accent, (t - 0.6) / 0.4)
                }
            });
            for x in 0..TILE {
                let (t0, t1) = cols.span(x as f64);
                let levels = spectrum.column(t0, t1);
                for (k, &level) in levels.iter().enumerate() {
                    let y = |i: usize| bottom - i * height / levels.len();
                    target.fill(x, y(k + 1), x + 1, y(k), palette[level as usize]);
                }
            }
            continue;
        }
        let size = font.min(height as f32 * 0.68);
        let (a, b) = face.ink_band("Ag", size);
        let y = top as f32 + ((height as f32 - (b - a)) / 2. - a).round();
        let tint = if i % 2 == 0 { accent } else { dim };
        target.fill(0, top, TILE, bottom, mix(base, tint, 0.07));
        // On a lane running right to left a mark's start is its right
        // edge, its end and the next mark left of it.
        let fwd = cols.forward();
        let tile = TILE as i64;
        let line_i = line as i64;
        for (k, m) in r.marks.iter().enumerate() {
            let x = cols.of(m.start);
            if (fwd && x >= tile) || (!fwd && x < 0) {
                break;
            }
            let none = if fwd { i64::MAX } else { i64::MIN };
            let next = r.marks.get(k + 1).map_or(none, |n| cols.of(n.start));
            let end = cols.of(m.end);
            // Its columns, left and right: from its start to its end, from
            // its start to the next one's, its start's tick, and its
            // underline (a tick's width at least).
            let (to_end, to_next, tick, under) = if fwd {
                let under = (x, end.max(x.saturating_add(line_i)));
                ((x, end), (x, next), x, under)
            } else {
                let under = ((end + 1).min(x + 1 - line_i), x + 1);
                (
                    (end + 1, x + 1),
                    (next.saturating_add(1), x + 1),
                    x + 1 - line_i,
                    under,
                )
            };
            let cut = |(a, b): (i64, i64)| (a.clamp(0, tile) as usize, b.clamp(0, tile) as usize);
            let shows = (0..tile).contains(&x);
            if r.kind.transcript() {
                // A single row split at each new observation. The overlay
                // owns the text, including clips starting outside the view.
                let (left, right) = cut((to_end.0.max(to_next.0), to_end.1.min(to_next.1)));
                if right > left {
                    let shade = if k % 2 == 0 { 0.13 } else { 0.22 };
                    target.fill(left, top, right, bottom, mix(base, tint, shade));
                    target.fill(left, bottom - line, right, bottom, tint);
                    if shows {
                        let (a, b) = cut((tick, tick + line_i));
                        target.fill(a.max(left), top, b.min(right), bottom, tint);
                    }
                }
                continue;
            }
            if to_end.1.max(to_next.1) <= 0 || to_end.0.min(to_next.0) >= tile {
                continue;
            }
            let color = mix(base, tint, 0.25 + 0.75 * m.strength);
            let (u0, u1) = cut(under);
            target.fill(u0, bottom - 2 * line, u1, bottom, color);
            if shows {
                let (a, b) = cut((tick, tick + line_i));
                target.fill(a, top, b, bottom, color);
            }
            let (left, right) = cut(to_next);
            let room = to_next.1.saturating_sub(to_next.0);
            if right > left && room as f32 > size * 0.55 {
                let c = mix(dim, ink, m.strength);
                let at = if fwd {
                    x as f32 + line as f32 * 2.
                } else {
                    (x + 1) as f32 - line as f32 * 2. - face.measure(&m.text, size)
                };
                face.draw(
                    target,
                    &m.text,
                    size,
                    size,
                    (at, y),
                    f32::MAX,
                    (c, c),
                    1.,
                    (left, top, right - left, height),
                );
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrolling_keeps_the_start_tick_on_the_grid_across_tile_edges() {
        use crate::core::karaoke::edit::inspect::{Mark, TrackKind};
        use crate::gui::lanes::{LaneSpot, LaneSpots, Lanes, Metrics, Part, Ui};
        let mut lanes = Lanes::default();
        let track = Track {
            kind: TrackKind::Audit,
            spectrum: None,
            marks: Arc::new(vec![Mark {
                start: 5.,
                end: 6.,
                text: "test".into(),
                strength: 1.,
            }]),
        };
        let plot = Plot {
            span: (0., 10., Some(0.25)),
            head: Some(2.5),
            warp: None,
            rows: vec![track],
        };
        lanes.show(
            LaneSpots {
                metrics: Metrics::at(1.),
                spots: vec![LaneSpot {
                    rect: (0, 0, 1000, 24),
                    part: Part::Inspect(plot),
                }],
            },
            1.,
            true,
            &Ui::PLAIN,
        );
        lanes.frame(2.5);
        let first = lanes.picture(1000, 24);
        assert_ne!(first[500], first[499]);
        assert_eq!(first[512], first[499]);
        lanes.frame(3.5);
        let second = lanes.picture(1000, 24);
        assert_eq!(first[500], second[400]);
        assert_eq!(first[499], second[399]);
        assert_eq!(first[250], second[250]);
    }

    /// On a lane running right to left a row's mark runs from its start
    /// leftwards to its end: its underline left of its start's column, none
    /// right of it; left to right, the other way.
    #[test]
    fn a_mark_runs_the_way_its_lane_does() {
        use crate::core::karaoke::edit::inspect::{Mark, TrackKind};
        use crate::gui::lanes::{LaneSpot, LaneSpots, Lanes, Metrics, Part, Ui};
        use crate::gui::stage::{lane_map::Warp, LaneMap};
        let track = Track {
            kind: TrackKind::Audit,
            spectrum: None,
            marks: Arc::new(vec![Mark {
                start: 5.,
                end: 6.,
                text: String::new(),
                strength: 1.,
            }]),
        };
        // 0 s to 10 s across 1000 pixels, either way.
        let picture = |span: (f64, f64), dir: f32| {
            let mut lanes = Lanes::default();
            let plot = Plot {
                span: (span.0, span.1, None),
                head: None,
                warp: Warp::of(&LaneMap::steady(100.), dir),
                rows: vec![track.clone()],
            };
            let spot = LaneSpot {
                rect: (0, 0, 1000, 24),
                part: Part::Inspect(plot),
            };
            let spots = LaneSpots {
                metrics: Metrics::at(1.),
                spots: vec![spot],
            };
            lanes.show(spots, 1., true, &Ui::PLAIN);
            lanes.frame(0.);
            lanes.picture(1000, 24)
        };
        let row = 23 * 1000;
        let ltr = picture((0., 10.), 1.);
        assert_ne!(ltr[row + 550], ltr[row + 450], "underlined to its right");
        assert_eq!(ltr[row + 450], ltr[row + 300]);
        let rtl = picture((-10., 0.), -1.);
        assert_ne!(rtl[row + 550], rtl[row + 450], "underlined to its left");
        assert_eq!(rtl[row + 550], rtl[row + 700]);
        assert_eq!(rtl[row + 450], ltr[row + 550]);
    }
}
