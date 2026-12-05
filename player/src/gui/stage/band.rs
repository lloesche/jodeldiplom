//! The lane on the stage in felt ([`Stage::lane_felt`]): a see-through
//! band of the theme's panel felt ([`SHOWS`]: the story's picture shows
//! through it, as under the lyrics' pill) over the lane's glass
//! ([`Lane::glass`], what the effects round the lane are placed by),
//! standing a little and stitched
//! round in the theme's thread (whole: the stitches, the grooves and the
//! words on it stay opaque), the pitches' rows pressed into it as
//! grooves, and the playhead a peg of the accent's clay across it. The
//! words lie on it, cut where its edges are ([`Stage::lane_inside`]).

use iced::Color;

use super::gpu::Instance;
use super::shapes::made::{self, role};
use super::{Lane, LaneBox, Stage};
use crate::gui::style::mix;
use crate::theme::Ui;

/// The pitches' rows pressed into the lane: their heights (-1 to 1, as
/// [`Lane::y`] takes them).
const ROWS: [f32; 4] = [-0.75, -0.25, 0.25, 0.75];
/// How much of the lane's felt shows over the picture behind it: very
/// see-through, lighter than the lyrics' pill (0.84 of the ground), so the
/// story's scenes read through the lane.
pub(crate) const SHOWS: f32 = 0.55;

/// How far in from the lane's ends its grooves and the words keep, in
/// pills.
const INSIDE: f32 = 0.55;

impl Stage {
    /// Where the words on `lane` show across, its `glass` round them: from
    /// a little in from its left end to a little in from its right.
    pub(super) fn lane_inside(lane: &Lane, glass: &LaneBox) -> (f32, f32) {
        let [l, _, r, _] = glass.rect();
        let inset = lane.pill * INSIDE;
        (l + inset, r - inset)
    }

    /// The lane's felt over `glass` round `lane`, its grooves and the
    /// playhead's peg into `out`, in the felts and the accent of `ui`, at
    /// `unit` pixels a point.
    pub(super) fn lane_felt(
        out: &mut Vec<Instance>,
        (lane, glass): (&Lane, &LaneBox),
        ui: &Ui,
        unit: f32,
    ) {
        let p = lane.pill;
        let fill = Color {
            a: SHOWS,
            ..ui.panel
        };
        let felt = made::felt_at(glass.middle, glass.half, p * 0.7, fill, unit)
            .height(0.9)
            .stitch(ui.stitch)
            .seed(role::LANE);
        out.push(made::instance(&felt.piece(), unit));
        let (left, right) = Stage::lane_inside(lane, glass);
        let half = ((right - left) / 2.0, (1.5 * unit).max(1.5));
        for (k, &h) in ROWS.iter().enumerate() {
            let at = ((left + right) / 2.0, lane.y(h));
            let groove = made::felt_at(at, half, half.1, ui.ground, unit)
                .height(-0.5)
                .seed(role::GROOVE)
                .salt(k as u32);
            out.push(made::instance(&groove.piece(), unit));
        }
        let (top, bottom) = (lane.band.0 - p * 0.45, lane.band.1 + p * 0.45);
        let peg = made::clay_at(
            (lane.head, (top + bottom) / 2.0),
            ((4.5 * unit).max(3.0), (bottom - top) / 2.0),
            mix(ui.accent, ui.ground, 0.15),
            unit,
        )
        .height(0.5)
        .emit(0.2)
        .glow(Color { a: 0.25, ..ui.glow })
        .seed(role::PEG);
        out.push(made::instance(&peg.piece(), unit));
    }
}
