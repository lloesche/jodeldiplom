//! Edit Mode's labels on the stage ([`crate::core::karaoke::edit::labels`]):
//! rows under the words, each label a pill in its kind's colour with its
//! kind's name, laid by the lane's time map as the words are, so their
//! edges line up; in the row the labels give it
//! ([`crate::core::karaoke::edit::labels::Labels::rows`]).
//!
//! The words' band and every pill on it are Karaoke mode's. In Edit Mode
//! the lane's glass reaches further down into the room under it
//! ([`label_foot`]: the same with Inspect open or closed), and the rows lie
//! under the words, set apart by a groove ([`label_band`]). Every row is as
//! high as a chip on the palette, its name at the palette's size, however
//! many there are; two show (one in a window under about 720 points
//! high), and past them the rows scroll (the wheel over
//! them, a row a step: [`crate::gui::pointer::WheelOn::LabelRows`]), a slim bar at their right saying where, the
//! rows cut clean over the glass's stitching; the label held, carried or
//! last let go of is kept in view. Each label is taken by the pointer as a
//! word's bubble is: by its start, its middle or its end, anywhere on it as
//! drawn and a little round it, the nearest where two are near ([`hit`]).
//! While a take is shown in the draft's place they show, and take no
//! press. A kind carried from the palette lies where it would land, laid
//! as the others are, and the glass is stitched in the accent: what takes
//! the drop.
use super::super::gpu::Instance;
use super::super::palette::ui_rgba;
use super::super::shapes::made;
use super::super::{clip, pill, Lane, LaneBox, Song, Stage, GLASS_OVER};
use super::{part_along, Hit};
use crate::core::karaoke::edit::labels::{self, Label};
use crate::gui::big_text::{Face, COVER_PAD};

/// A label's height, in points: a chip's on the palette.
const CHIP: f32 = crate::gui::look::height::LABEL_CHIP;
/// The air over and under a label in its row, in points.
const ROW_AIR: f32 = 1.0;
/// A row's height, in points: a label as high as a chip on the palette
/// and a little air over and under it, however many rows there are.
pub const ROW: f32 = CHIP + 2.0 * ROW_AIR;
/// How far over the glass's stitches (as far in from its edge as they run
/// at most: [`crate::gui::widgets::plate::inset::WIDE`]) the rows end, in
/// points: the stitches' thread and the ring of a label selected.
const THREAD: f32 = 2.5;
/// The room Inspect keeps under the lane's band for the labels' rows and
/// the glass's foot, a share of a pill's ([`crate::gui::stage::LOWEST_GLASS`]).
pub const LABEL_ROOM: f32 = 1.2;
/// The air kept between the glass and what is under it (the lines' felt,
/// the progress bar), a share of a pill.
pub const LABEL_AIR: f32 = 0.05;
/// Where under the words' band its timing rail runs, the divider lies and
/// the labels' rows start, shares of a pill.
const RAIL: f32 = 0.07;
const DIVIDER: f32 = 0.14;
const TOP: f32 = 0.2;
/// How far round a label as drawn a press still takes it, a share of its
/// half height (a few points).
const SLACK: f32 = 0.35;
/// The scroll bar's width, in points.
const BAR: f32 = 4.0;

/// A label as it can be pressed: its place among the song's labels, where
/// its start and its end are across, its middle line down and its half
/// height (pixels), as drawn.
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

impl LabelTarget {
    /// How far `(x, y)` is from it as drawn (none on it).
    fn off(&self, (x, y): (f32, f32)) -> f32 {
        let (x0, x1) = (self.x.0.min(self.x.1), self.x.0.max(self.x.1));
        let dx = (x0 - x).max(x - x1).max(0.0);
        let dy = ((y - self.y).abs() - self.radius).max(0.0);
        dx.hypot(dy)
    }
}

/// How the band's rows show as drawn last: how many at once (the core is
/// told: [`crate::core::karaoke::edit::labels::Seen::Rows`]), the first
/// shown, and the most it can be (none: they all show).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scroll {
    /// How many rows show at once: none where there is room for no whole
    /// row (nothing of them is drawn); not known out of Edit Mode.
    pub showing: Option<usize>,
    /// The first row shown.
    pub first: usize,
    /// The most the first can be.
    pub most: usize,
}

/// How much further down `song`'s `lane` reaches its glass in Edit Mode
/// ([`Lane::foot`]), for the labels' rows under the words: as far as the
/// room under Karaoke mode's glass in the window's `area` goes, a little
/// air kept, down to the felt the lyric lines lie on, or as far as the room
/// over the progress bar's ring goes with the lane at its lowest under
/// Inspect ([`crate::gui::stage::LOWEST_GLASS`]): the smaller, so the glass
/// is as high with Inspect open as closed (opening it only moves it). Out
/// of Edit Mode none. The words' band, and every pill on it, as they are.
pub fn label_foot(song: &Song, lane: &Lane, area: (f32, f32, f32, f32)) -> f32 {
    if song.editing().is_none() {
        return 0.0;
    }
    let (_, y, _, h) = area;
    let air = lane.pill * LABEL_AIR;
    // Karaoke mode's lane, its glass's foot over the lines' felt.
    let karaoke = Lane {
        band: (lane.band.0 - lane.down, lane.band.1 - lane.down),
        down: 0.0,
        foot: 0.0,
        ..lane.clone()
    };
    let closed = crate::gui::stage::lines::felt_top(area) - air - karaoke.glass(area).rect()[3];
    // At its lowest under Inspect, its glass's foot over the ring.
    let lowest = karaoke.lowered(y + h * crate::gui::stage::LOWEST_GLASS);
    let open = crate::gui::stage::meter::ring_top(area) - air - lowest.glass(area).rect()[3];
    closed.min(open).max(0.0)
}

/// How far in from the glass's foot the labels' rows end, at `unit` pixels
/// a point: as far in as its stitches run at most and [`THREAD`], so no
/// label lies on them.
fn stitched(unit: f32) -> f32 {
    (crate::gui::widgets::plate::inset::WIDE + THREAD) * unit
}

/// The labels' rows' top and bottom on `lane`, at `unit` pixels a point:
/// under the words' band, its timing rail and the divider ([`label_top`]),
/// down to the glass's stitching ([`stitched`]).
pub fn label_band(lane: &Lane, unit: f32) -> (f32, f32) {
    let top = label_top(lane);
    let foot = lane.band.1 + lane.pill * GLASS_OVER + lane.foot;
    (top, (foot - stitched(unit)).max(top))
}

/// The labels' rows' top on `lane`: under the words' band, Edit Mode's
/// timing rail ([`rail_y`]) and the divider between them.
pub fn label_top(lane: &Lane) -> f32 {
    lane.band.1 + lane.pill * TOP
}

/// Where Edit Mode's timing rail runs on `lane`: just under the words'
/// band, over the labels' divider.
pub fn rail_y(lane: &Lane) -> f32 {
    lane.band.1 + lane.pill * RAIL
}

/// The divider's place under the words' band on `lane`.
fn divider_y(lane: &Lane) -> f32 {
    lane.band.1 + lane.pill * DIVIDER
}
/// What a press at `(x, y)` in the labels' band is on, of `labels`: the
/// label there, anywhere on it as drawn or within [`SLACK`] of it, the
/// nearest where two are near (the newer where they are as near), and
/// what of it ([`part_along`]); else the band.
pub(super) fn hit(labels: &[LabelTarget], at: (f32, f32)) -> Hit {
    let near = (labels.iter().rev())
        .map(|t| (t, t.off(at)))
        .filter(|(t, off)| *off <= t.radius * SLACK)
        .min_by(|a, b| a.1.total_cmp(&b.1));
    Hit::Label(near.map(|(t, _)| (t.label, part_along(at.0, t.x, t.radius))))
}

/// A label to draw: what it is, its row, whether it is ringed (and how
/// brightly).
struct Drawn {
    label: Label,
    row: usize,
    ring: Option<f32>,
    /// Its place among the song's labels (none: the one carried).
    at: Option<usize>,
}

impl Stage {
    /// In Edit Mode, `song`'s labels in their band on `lane` (inside its
    /// `glass`), each a pill in its kind's colour with its name in its row,
    /// the one selected ringed in the accent (held: brighter), the one
    /// carried from the palette where it would land (ringed brightly, the
    /// glass stitched in the accent), the rows scrolled to show the one
    /// held or carried, into `out` (at `unit` pixels a point); kept for the
    /// pointer, but while a take is shown in the draft's place; out of it,
    /// none.
    pub(in crate::gui::stage) fn edit_labels(
        &mut self,
        song: &Song,
        (lane, glass): (&Lane, &LaneBox),
        unit: f32,
        out: &mut Vec<Instance>,
    ) {
        self.edit.labels.clear();
        self.edit.band = None;
        self.edit.scroll = Scroll::default();
        let Some(edit) = song.edit.as_ref().filter(|_| self.edit.on) else {
            return;
        };
        let ui = &song.theme.ui;
        let a = edit.shown;
        let shown = &edit.labels;
        if shown.carrying.is_some() {
            // The glass's own stitches again, in the accent, over nothing.
            let none = iced::Color { a: 0.0, ..ui.panel };
            let zone = made::felt_at(glass.middle, glass.half, lane.pill * 0.7, none, unit)
                .height(0.0)
                .stitch(ui.accent)
                .seed(made::role::LANE);
            out.push(made::instance(&zone.piece(), unit));
        }
        // Whole rows show, none half: the rest of the room is air, and
        // with room for no whole row, nothing of them shows.
        let (top, room) = label_band(lane, unit);
        let row = ROW * unit;
        let showing = ((room - top) / row + 1e-3).floor().max(0.0) as usize;
        if showing == 0 {
            self.edit.scroll.showing = Some(0);
            return;
        }
        let bottom = (top + showing as f32 * row).min(room);
        let [gx0, _, gx1, _] = glass.rect();
        let pressed = edit.take.is_none();
        if pressed {
            self.edit.band = Some([gx0, top, gx1, bottom]);
        }
        let count = shown.row_count();
        let most = count.saturating_sub(showing);
        // The core's (as many showing as told); within what there is.
        let first = shown.first.min(most);
        self.edit.scroll = Scroll {
            showing: Some(showing),
            first,
            most,
        };
        let radius = CHIP / 2.0 * unit;
        // The palette's size: its rows (the stage's text is sized by them).
        let caption = crate::gui::look::size::CAPTION * crate::gui::big_text::LINE;
        let px = (caption * unit / 2.0).round() * 2.0;
        let (left, right) = Stage::lane_inside(lane, glass);
        // The labels' rows set apart from the words' lanes: a groove pressed
        // into the glass's felt, as the pitches' are, a little deeper.
        let half = ((right - left) / 2.0, (1.5 * unit).max(1.5));
        let at = ((left + right) / 2.0, divider_y(lane));
        let ground = iced::Color {
            a: ui.ground.a * a,
            ..ui.ground
        };
        let divider = made::felt_at(at, half, half.1, ground, unit)
            .height(-0.8)
            .seed(made::role::GROOVE);
        out.push(made::instance(&divider.piece(), unit));
        let from = out.len();
        let placed = (shown.list.iter().zip(&shown.rows).enumerate()).map(|(k, (&label, &row))| {
            let held = shown.held == Some(k);
            let ring = (held || shown.selected == Some(k)).then_some(if held { 0.9 } else { 0.55 });
            Drawn {
                label,
                row,
                ring,
                at: Some(k),
            }
        });
        let carried = shown.carried.map(|(label, row)| Drawn {
            label,
            row,
            ring: Some(0.9),
            at: None,
        });
        for d in placed.chain(carried) {
            // Its start and its end (its start right of its end on a lane
            // running right to left), and its left and right.
            let ends = (lane.x(d.label.start), lane.x(d.label.end));
            let (x0, x1) = (ends.0.min(ends.1), ends.0.max(ends.1));
            let y = top + ((d.row as f32) - first as f32 + 0.5) * row;
            if x1 < left || x0 > right || y + radius < top || y - radius > bottom {
                continue;
            }
            if let (true, Some(label)) = (pressed, d.at) {
                self.edit.labels.push(LabelTarget {
                    label,
                    x: ends,
                    y,
                    radius,
                });
            }
            let colour = crate::gui::look::label(d.label.kind);
            let half = (((x1 - x0) / 2.0).max(1.0), radius);
            let c = ((x0 + x1) / 2.0, y);
            let body = ui_rgba(colour, 0.92 * a);
            let edge = ui_rgba(ui.ground, 0.55 * a);
            out.push(pill(c, half, body, edge, 0.0, 1.0, radius.min(half.0)));
            if let Some(glow) = d.ring {
                let ring = ui_rgba(ui.accent, glow * a);
                let thick = (radius * 0.18).max(1.5);
                let round = (half.0 + thick, half.1 + thick);
                out.push(pill(c, round, [0.0; 4], ring, 0.0, thick, radius + thick));
            }
            let pad = radius * 0.6;
            let at = (
                x0 + pad,
                y - self.cap_middle(Face::BUBBLE, px) + COVER_PAD as f32,
            );
            let name = labels::kind_name(d.label.kind);
            let ink = ui_rgba(crate::gui::look::label_ink(d.label.kind), 0.95 * a);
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
        if most > 0 {
            // Where the rows shown are among them all: a slim bar at the
            // band's right, its thumb as long as they are of them all.
            let w = BAR * unit;
            let (t0, t1) = (top + w, bottom - w);
            let x = right - w;
            let track = ui_rgba(ui.ink, 0.14 * a);
            let mid = ((t0 + t1) / 2.0, (t1 - t0) / 2.0);
            out.push(pill(
                (x, mid.0),
                (w / 2.0, mid.1),
                track,
                [0.0; 4],
                0.0,
                0.0,
                w / 2.0,
            ));
            let share = |r: usize| r as f32 / count as f32 * (t1 - t0);
            let (h0, h1) = (t0 + share(first), t0 + share(first + showing));
            let thumb = ui_rgba(ui.ink, 0.6 * a);
            let c = (x, (h0 + h1) / 2.0);
            out.push(pill(
                c,
                (w / 2.0, (h1 - h0) / 2.0),
                thumb,
                [0.0; 4],
                0.0,
                0.0,
                w / 2.0,
            ));
        }
        clip(out, from, [left, top, right, bottom]);
    }
}

#[cfg(test)]
mod tests;
