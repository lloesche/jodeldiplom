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
    /// The rows, top to bottom.
    pub(crate) rows: Vec<Track>,
}
impl Plot {
    /// Whether `b` paints as it does: the same rows (made afresh each frame
    /// from the state: compared by what they hold) at the same follow.
    pub(super) fn same(&self, b: &Self) -> bool {
        self.span.2 == b.span.2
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
pub(super) fn paint(target: &mut Target, pen: &mut Pen, p: &Plot, cols: Columns, h: usize) {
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
                let levels = spectrum.column(cols.time(x as f64), cols.time((x + 1) as f64));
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
        for (k, m) in r.marks.iter().enumerate() {
            let x = cols.of(m.start);
            if x >= TILE as i64 {
                break;
            }
            let next = r.marks.get(k + 1).map_or(i64::MAX, |n| cols.of(n.start));
            let end = cols.of(m.end);
            if r.kind.transcript() {
                // A single row split at each new observation. The overlay
                // owns the text, including clips starting outside the view.
                let left = x.clamp(0, TILE as i64) as usize;
                let right = end.min(next).clamp(0, TILE as i64) as usize;
                if right > left {
                    let shade = if k % 2 == 0 { 0.13 } else { 0.22 };
                    target.fill(left, top, right, bottom, mix(base, tint, shade));
                    target.fill(left, bottom - line, right, bottom, tint);
                    if x >= 0 {
                        target.fill(left, top, (left + line).min(right), bottom, tint);
                    }
                }
                continue;
            }
            if end.max(next) <= 0 {
                continue;
            }
            let left = x.max(0) as usize;
            let right = next.clamp(0, TILE as i64) as usize;
            let color = mix(base, tint, 0.25 + 0.75 * m.strength);
            let stop = end.max(x.saturating_add(line as i64)).max(0) as usize;
            target.fill(left, bottom - 2 * line, stop, bottom, color);
            if x >= 0 {
                target.fill(left, top, left + line, bottom, color);
            }
            if right > left && next.saturating_sub(x) as f32 > size * 0.55 {
                let c = mix(dim, ink, m.strength);
                face.draw(
                    target,
                    &m.text,
                    size,
                    size,
                    (x as f32 + line as f32 * 2., y),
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
}
