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
use crate::gui::widgets::plate::Felt;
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
/// How round the lane's felt's corners are, in pills.
const CORNER: f32 = 0.7;
/// How high the lane's felt stands off the picture.
const STANDS: f32 = 0.9;

/// The pill box's felt, as the stage makes it: how round its corners are
/// and how far in its stitches run (in the stage's units: [`made::unit`]
/// pixels each), and that unit. Edit Mode's Inspect panels are cut from it
/// on the stage too ([`Stage::panels_felt`]), so they are the pill box's
/// felt, stitched alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cloth {
    /// Its corners' radius, in units.
    radius: f32,
    /// How far in from its edge its stitches run, in units.
    inset: f32,
    /// The stage's pixels a unit.
    unit: f32,
}

impl Cloth {
    /// The felt round pills `pill` pixels high on a stage of `unit`
    /// pixels a unit.
    pub fn by(pill: f32, unit: f32) -> Cloth {
        Cloth {
            radius: pill * CORNER / unit,
            inset: crate::gui::widgets::plate::inset::WIDE,
            unit,
        }
    }

    /// How far in from its edge its stitches' thread reaches, in pixels
    /// (their line, the thread's half width and soft edge, its standing
    /// outline's wobble: [`made::reach`]) and a pixel's air: what is laid
    /// on it keeps that far in, clear of them.
    pub fn stitched(&self) -> f32 {
        use crate::gui::widgets::plate::STANDING_WOBBLE;
        self.inset * self.unit + made::reach(self.unit, STANDING_WOBBLE) + 1.0
    }

    /// The felt in the dress `ui` (see-through, standing a little,
    /// stitched round in the theme's thread, casting its shade in black)
    /// over `rect` (pixels), made by its own hand `salt` (none: the
    /// lane's), as the stage draws it.
    fn piece(&self, ui: &Ui, rect: iced::Rectangle, salt: u32) -> Instance {
        let fill = Color {
            a: SHOWS,
            ..ui.panel
        };
        let u = self.unit;
        let at = iced::Rectangle::new(
            iced::Point::new(rect.x / u, rect.y / u),
            iced::Size::new(rect.width / u, rect.height / u),
        );
        let felt = Felt::new(at, self.radius, fill)
            .height(STANDS)
            .stitch(ui.stitch)
            .inset(self.inset)
            .seed(role::LANE)
            .salt(salt)
            .shade_in(Color::BLACK);
        made::instance(&felt.piece(), u)
    }
}

/// The pill box in a stage's area, in its pixels (or, [`PillBox::in_units`],
/// in units of some pixels each): its sides ([`Lane::glass`]), where its
/// words keep between ([`Stage::lane_inside`]) and its felt. Only the
/// area's size makes it (moving the lane down, as Inspect does, moves
/// none of it across): what Edit Mode's Inspect panels are as wide as and
/// made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PillBox {
    /// Its left and right.
    pub sides: (f32, f32),
    /// Where its words keep between, across.
    pub inside: (f32, f32),
    /// Its felt.
    pub cloth: Cloth,
}

impl PillBox {
    /// The pill box the stage lays in its `area` (pixels).
    pub fn in_area(area: (f32, f32, f32, f32)) -> PillBox {
        let lane = Lane::new(area, 0.0);
        let glass = lane.glass(area);
        let [left, _, right, _] = glass.rect();
        PillBox {
            sides: (left, right),
            inside: Stage::lane_inside(&lane, &glass),
            cloth: Cloth::by(lane.pill, made::unit(area.3)),
        }
    }

    /// Its sides in units of `unit` pixels (the window's points: its
    /// scale); its felt as the stage has it.
    pub fn in_units(self, unit: f32) -> PillBox {
        let u = |(a, z): (f32, f32)| (a / unit, z / unit);
        PillBox {
            sides: u(self.sides),
            inside: u(self.inside),
            ..self
        }
    }
}

impl Stage {
    /// Edit Mode's Inspect panels (`felt`: the pill box's felt and where
    /// they lie, pixels: [`super::Song::felt`]) into `out`, each a piece of
    /// that felt in the dress `ui` made by a hand of its own.
    pub(super) fn panels_felt(
        out: &mut Vec<Instance>,
        felt: Option<&(Cloth, [iced::Rectangle; 2])>,
        ui: &Ui,
    ) {
        let Some((cloth, rects)) = felt else {
            return;
        };
        for (k, &rect) in (1..).zip(rects) {
            out.push(cloth.piece(ui, rect, k));
        }
    }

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
        let ((cx, cy), (hx, hy)) = (glass.middle, glass.half);
        let rect = iced::Rectangle::new(
            iced::Point::new(cx - hx, cy - hy),
            iced::Size::new(2.0 * hx, 2.0 * hy),
        );
        out.push(Cloth::by(p, unit).piece(ui, rect, 0));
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
