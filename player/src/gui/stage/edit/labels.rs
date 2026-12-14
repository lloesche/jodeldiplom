//! Edit Mode's labels on the stage ([`crate::core::karaoke::edit::labels`]):
//! a band of rows under the words, the lane's glass reaching further down
//! for it ([`label_band`]: the room [`label_foot`] adds there, the words'
//! band as Karaoke mode lays it), each label a pill in its
//! kind's colour with its kind's name, laid by the lane's time map as the
//! words are, so their edges line up; in the row [`labels::stack`] gives it.
//! Each is taken by the pointer as a word's bubble is: by its start, its
//! middle or its end ([`hit`]). While a take is shown in the draft's place
//! they show, and take no press.

use super::super::gpu::Instance;
use super::super::palette::ui_rgba;
use super::super::{clip, pill, Lane, LaneBox, Song, Stage, GLASS_OVER};
use super::{part_along, Hit, REACH};
use crate::core::karaoke::edit::labels::{self, Label, Rows};
use crate::gui::big_text::{Face, COVER_PAD};

/// How many rows of labels show at their full height: more share their
/// room, which is kept whatever the labels ([`label_foot`]).
const ROWS: usize = 3;
/// The labels' band's height at most, a share of a pill's.
pub const LABEL_ROOM: f32 = 1.2;
/// The air kept between the glass and what is under it (the lines' felt,
/// the progress bar), a share of a pill.
pub const LABEL_AIR: f32 = 0.05;
/// A label's half height, a share of its row's.
const HALF: f32 = 0.42;

/// A label as it can be pressed: its place among the song's labels, where
/// its start and its end are across, its middle line down and its half
/// height (pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct LabelTarget {
    /// Its place.
    pub label: usize,
    /// Its start and its end across (its start right of its end on a lane
    /// running right to left).
    pub x: (f32, f32),
    /// Its middle line down.
    pub y: f32,
    /// Its half height.
    pub radius: f32,
}

/// The rows of the labels last drawn, kept while they are the same: the
/// labels are stacked again only as they change ([`labels::stack`]).
#[derive(Debug, Default)]
pub struct Stacked {
    /// The labels, and how many of them the song was read with.
    of: (Vec<Label>, usize),
    /// Their rows.
    rows: Rows,
}

impl Stacked {
    /// The rows of `labels`, the first `base` of them read with the song.
    fn rows(&mut self, labels: &[Label], base: usize) -> &Rows {
        if self.of.0 != labels || self.of.1 != base {
            self.of = (labels.to_vec(), base);
            self.rows = labels::stack(labels, base);
        }
        &self.rows
    }
}

/// How much further down `song`'s `lane` reaches its glass for the labels'
/// band under the words' ([`Lane::foot`]): in Edit Mode, the room left
/// under the glass in the window's `area` (a little air kept) down to the
/// felt the lyric lines lie on, or while Inspect is open (the lines not
/// drawn) to the progress bar's ring; [`LABEL_ROOM`] of a pill at most,
/// whatever labels there are (the words' band, and every pill on it, as
/// they are); else none.
pub fn label_foot(song: &Song, lane: &Lane, area: (f32, f32, f32, f32)) -> f32 {
    if song.editing().is_none() {
        return 0.0;
    }
    let floor = match song.under {
        Some(_) => crate::gui::stage::meter::ring_top(area),
        None => crate::gui::stage::lines::felt_top(area),
    };
    label_room(lane, floor)
}

/// The labels' band's room under `lane`'s glass down to `floor` (pixels
/// down), [`LABEL_AIR`] of a pill over it, [`LABEL_ROOM`] of a pill at most.
fn label_room(lane: &Lane, floor: f32) -> f32 {
    let glass = lane.band.1 + lane.pill * GLASS_OVER;
    let floor = floor - lane.pill * LABEL_AIR;
    (floor - glass).clamp(0.0, lane.pill * LABEL_ROOM)
}
/// The labels' band's top and bottom on `lane`: under the words' band and
/// the glass's air under it, [`Lane::foot`] high, at the glass's foot.
pub fn label_band(lane: &Lane) -> (f32, f32) {
    let top = lane.band.1 + lane.pill * GLASS_OVER;
    (top, top + lane.foot)
}

/// What a press at `(x, y)` in the labels' band is on, of `labels`: the
/// label there (within a little of its ends, as a bubble is reached; the
/// newest where two are) and what of it ([`part_along`]); else the band.
pub(super) fn hit(labels: &[LabelTarget], (x, y): (f32, f32)) -> Hit {
    let on = (labels.iter().rev())
        .filter(|t| (y - t.y).abs() <= t.radius)
        .find(|t| {
            let reach = t.radius * REACH;
            let (x0, x1) = (t.x.0.min(t.x.1), t.x.0.max(t.x.1));
            x >= x0 - reach && x <= x1 + reach
        });
    Hit::Label(on.map(|t| (t.label, part_along(x, t.x, t.radius))))
}

impl Stage {
    /// In Edit Mode, `song`'s labels in their band on `lane` (inside its
    /// `glass`), each a pill in its kind's colour with its name in its row,
    /// the one selected ringed in the accent (held: brighter), into `out`;
    /// kept for the pointer, but while a take is shown in the draft's place;
    /// out of it, none.
    pub(in crate::gui::stage) fn edit_labels(
        &mut self,
        song: &Song,
        (lane, glass): (&Lane, &LaneBox),
        out: &mut Vec<Instance>,
    ) {
        self.edit.labels.clear();
        self.edit.band = None;
        let Some(edit) = song.edit.as_ref().filter(|_| self.edit.on) else {
            return;
        };
        let (top, bottom) = label_band(lane);
        if bottom <= top {
            return;
        }
        let [gx0, _, gx1, _] = glass.rect();
        let pressed = !edit.preview;
        if pressed {
            self.edit.band = Some([gx0, top, gx1, bottom]);
        }
        let shown = &edit.labels;
        // Taken out while it lends its rows, and put back after.
        let mut stacked = std::mem::take(&mut self.stacked);
        let rows = stacked.rows(&shown.list, shown.base);
        let row = lane.foot / rows.count.max(ROWS) as f32;
        let radius = (row * HALF).max(1.0);
        let px = ((radius * 1.3) / 2.0).floor().max(4.0) * 2.0;
        let (left, right) = Stage::lane_inside(lane, glass);
        let a = edit.shown;
        let ui = &song.theme.ui;
        let from = out.len();
        for (k, (label, &r)) in shown.list.iter().zip(&rows.of).enumerate() {
            // Its start and its end (its start right of its end on a lane
            // running right to left), and its left and right.
            let ends = (lane.x(label.start), lane.x(label.end));
            let (x0, x1) = (ends.0.min(ends.1), ends.0.max(ends.1));
            if x1 < left || x0 > right {
                continue;
            }
            let y = top + (r as f32 + 0.5) * row;
            if pressed {
                self.edit.labels.push(LabelTarget {
                    label: k,
                    x: ends,
                    y,
                    radius,
                });
            }
            let colour = crate::gui::look::label(label.kind);
            let half = (((x1 - x0) / 2.0).max(1.0), radius);
            let c = ((x0 + x1) / 2.0, y);
            let body = ui_rgba(colour, 0.92 * a);
            let edge = ui_rgba(ui.ground, 0.55 * a);
            out.push(pill(c, half, body, edge, 0.0, 1.0, radius.min(half.0)));
            let held = shown.held == Some(k);
            if held || shown.selected == Some(k) {
                let ring = ui_rgba(ui.accent, if held { 0.9 } else { 0.55 } * a);
                let thick = (radius * 0.18).max(1.5);
                let round = (half.0 + thick, half.1 + thick);
                out.push(pill(c, round, [0.0; 4], ring, 0.0, thick, radius + thick));
            }
            let pad = radius * 0.6;
            let at = (
                x0 + pad,
                y - self.cap_middle(Face::BUBBLE, px) + COVER_PAD as f32,
            );
            let name = labels::kind_name(label.kind);
            let ink = ui_rgba(crate::gui::look::label_ink(label.kind), 0.95 * a);
            let written = out.len();
            self.text(
                out,
                Face::BUBBLE,
                name,
                (px, 1.0),
                at,
                f32::INFINITY,
                (ink, ink),
            );
            clip(
                out,
                written,
                [x0 + pad / 2.0, y - radius, x1 - pad / 2.0, y + radius],
            );
        }
        clip(out, from, [left, top, right, bottom]);
        self.stacked = stacked;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::lyric_edit::Part;

    fn target(label: usize, x: (f32, f32), y: f32) -> LabelTarget {
        LabelTarget {
            label,
            x,
            y,
            radius: 10.0,
        }
    }

    /// A press on a label takes its start, its middle or its end as a
    /// word's bubble's are taken; of two overlapping in a row's reach, the
    /// newer; off them, the band.
    #[test]
    fn a_press_takes_a_label_s_end_or_middle_or_the_band() {
        let labels = [
            target(0, (100.0, 300.0), 20.0),
            target(1, (250.0, 400.0), 40.0),
        ];
        let at = |x, y| hit(&labels, (x, y));
        let on = |label, part| Hit::Label(Some((label, part)));
        assert_eq!(at(104.0, 20.0), on(0, Part::Start));
        assert_eq!(at(200.0, 25.0), on(0, Part::Middle));
        assert_eq!(at(297.0, 14.0), on(0, Part::End));
        assert_eq!(at(98.0, 20.0), on(0, Part::Start), "just before it");
        assert_eq!(at(260.0, 40.0), on(1, Part::Start));
        assert_eq!(at(350.0, 20.0), Hit::Label(None), "past it in its row");
        assert_eq!(at(200.0, 32.0), Hit::Label(None), "between the rows");
        // On a lane running right to left: its start on its right.
        let rtl = [target(0, (300.0, 100.0), 20.0)];
        let at = |x, y| hit(&rtl, (x, y));
        assert_eq!(at(297.0, 20.0), on(0, Part::Start));
        assert_eq!(at(104.0, 20.0), on(0, Part::End));
        assert_eq!(at(98.0, 20.0), on(0, Part::End), "just past its end");
        assert_eq!(at(200.0, 20.0), on(0, Part::Middle));
    }

    /// The labels' band reaches the glass down into the room Karaoke mode
    /// leaves over the lines' felt, never onto it, at every window size,
    /// a good share of a pill high.
    #[test]
    fn the_label_band_stops_over_the_lines_felt() {
        use crate::gui::stage::{lines, SIZES};
        for (w, h) in SIZES
            .into_iter()
            .chain([(1280.0, 1000.0), (2000.0, 1125.0)])
        {
            let area = (0.0, 0.0, w, h);
            let mut lane = Lane::new(area, 0.0);
            lane.foot = label_room(&lane, lines::felt_top(area));
            let bottom = lane.glass(area).rect()[3];
            assert!(bottom < lines::felt_top(area), "{w}x{h}: {bottom}");
            assert!(lane.foot >= lane.pill * 0.8, "{w}x{h}: {}", lane.foot);
        }
    }

    /// The labels are stacked again only as they change.
    #[test]
    fn rows_are_kept_while_the_labels_are_the_same() {
        let breath = |a, b| Label {
            kind: labels::LabelKind::Breath,
            start: a,
            end: b,
        };
        let mut stacked = Stacked::default();
        let list = [breath(0.0, 2.0), breath(1.0, 3.0)];
        assert_eq!(stacked.rows(&list, 0).of, [0, 1]);
        stacked.rows = Rows::default();
        assert_eq!(stacked.rows(&list, 0), &Rows::default(), "kept");
        assert_eq!(stacked.rows(&list[..1], 0).of, [0], "made again");
        stacked.rows = Rows::default();
        assert_eq!(
            stacked.rows(&list[..1], 1).of,
            [0],
            "and as the base changes"
        );
    }
}
