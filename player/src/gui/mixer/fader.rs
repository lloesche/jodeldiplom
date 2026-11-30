//! A strip's tall section: the scale (a canvas: its ticks and numbers,
//! drawn once into a cache, again only when the size or the dress worn
//! changes, [`look::worn`]), and on the felt, as plates
//! ([`crate::gui::widgets::plate`]): the fader's slot sunk into it (lit
//! in the accent's felt up to the cap while selected), its cap a knob of
//! clay (pale, the accent's while selected; it lifts under the pointer,
//! its line pressed into it), and the meters, each a column of clay LEDs
//! in a well (lit in the status colours, the accent their middle zone, the
//! peak held a bead brighter), the master's clip lamps LEDs too. The
//! scale's ticks lie under the cap, its numbers over everything. Edges
//! fall on whole points, so it stays crisp.
//!
//! The mouse: a press on the cap takes it where it is, elsewhere on the
//! slot brings it to the pointer; held, it follows the pointer anywhere
//! (a detent at 0 dB). Each is the core's [`DeskAction`], so the double
//! click to 0 dB and the taper are the core's; the window lets go of a cap
//! held on any release (whatever became of this widget meanwhile), and
//! turns the wheel over the strip into steps.

use std::cell::Cell;

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer::{self as advanced, Quad};
use iced::advanced::widget::{tree, Operation, Tree, Widget};
use iced::advanced::{Renderer as _, Shell};
use iced::alignment::Vertical;
use iced::mouse::{self, Cursor, Interaction};
use iced::widget::canvas::{self, Cache, Canvas, Event, Frame, Geometry, Program, Text};
use iced::widget::text::Alignment;
use iced::{
    Background, Border, Color, Element, Fill, Length, Point, Rectangle, Renderer, Size, Theme,
};

use crate::core::desk::meter::{Meter, ZONES};
use crate::core::desk::{taper, Channel, DeskAction};
use crate::core::Action;
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::plate::{self, Clay, Felt, Piece};
use crate::gui::window::Message;
use crate::theme::Ui;

/// A meter as shown: its level and its peak held (dBFS), its clip lamp.
#[derive(Clone, Copy, Debug)]
pub struct MeterLook {
    pub db: f32,
    pub peak_db: f32,
    pub clipped: bool,
}

/// The ruler the meters are read on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// The fader's taper, up to +6 dB at the top (the overs).
    Taper,
    /// −60 to 0 dBFS, linear in dB.
    Dbfs60,
}

/// A strip's tall section.
#[derive(Clone, Copy, Debug)]
pub struct Fader {
    /// Whose.
    pub channel: Channel,
    /// The cap's position (0 to 1); none: meters only.
    pub cap: Option<f32>,
    pub selected: bool,
    pub meters: [MeterLook; 2],
    pub scale: Scale,
    /// The scale's numbers beside it.
    pub labels: bool,
    /// The master's wide bars, with clip lamps and their names.
    pub wide: bool,
}

/// The section as a widget: its scale's canvas, and its plates over the
/// scale's ticks and under its numbers ([`Section`]).
pub fn view(f: Fader) -> Element<'static, Message> {
    iced::Widget::boxed(Section {
        scale: Canvas::new(f).width(Fill).height(Fill),
        fader: f,
    })
}

/// The widget's own state: the static layer and the dress it was drawn in,
/// a held cap.
#[derive(Default)]
pub struct Held {
    cache: Cache,
    worn: Cell<Option<Ui>>,
    /// How far the cap's middle is below the pointer, in points, while held.
    drag: Option<f32>,
}

/// The cap's size, in points; the travel ends a little past its half.
const CAP_H: f32 = 22.0;
const CAP_W: f32 = 30.0;
const END: f32 = CAP_H / 2.0 + 4.0;
/// Within this many points of 0 dB a held cap is at 0 dB exactly.
const DETENT: f32 = 5.0;
/// The scale's numbers' column, and a meter's width, in points.
const SCALE_W: f32 = 26.0;
const METER_W: f32 = 6.0;
/// The slot's width.
const SLOT: f32 = 6.0;
/// A wide meter's room for its clip lamp above it and its name below.
const LAMP_ROOM: f32 = 16.0;
/// A meter's LEDs: how far apart they stand at most (their pitch, in
/// points), and the gap between two.
const PITCH: f32 = 9.0;
const BEAD_GAP: f32 = 2.0;

/// The meters' and the slot's wells: the ground, darker.
fn well() -> Color {
    look::lit(look::ground(), -0.45)
}
/// Where things are across and down.
struct Geo {
    top: f32,
    bottom: f32,
    /// The scale's right edge.
    scale_x: f32,
    /// The slot's middle.
    slot_x: f32,
    /// The meters' left edges and width.
    meters: [f32; 2],
    meter_w: f32,
}

impl Fader {
    fn geo(&self, size: Size) -> Geo {
        let (top, bottom) = if self.wide {
            (END + LAMP_ROOM, size.height - END - LAMP_ROOM)
        } else {
            (END, size.height - END)
        };
        let scale_w = if self.labels { SCALE_W } else { 0.0 };
        let (meter_w, apart) = if self.wide {
            (
                ((size.width - scale_w - 40.0) / 2.0)
                    .clamp(10.0, 24.0)
                    .floor(),
                12.0,
            )
        } else {
            (METER_W, 2.0)
        };
        let slot_w = if self.cap.is_some() { CAP_W + 6.0 } else { 8.0 };
        let group = scale_w + slot_w + meter_w * 2.0 + apart;
        let x0 = ((size.width - group) / 2.0).max(0.0).floor();
        let scale_x = x0 + scale_w;
        let slot_x = scale_x + slot_w / 2.0;
        let m0 = scale_x + slot_w;
        Geo {
            top: top.round(),
            bottom: bottom.round(),
            scale_x,
            slot_x,
            meters: [m0, m0 + meter_w + apart],
            meter_w,
        }
    }

    /// The y of a share of the travel (0: the bottom, 1: the top).
    fn y(g: &Geo, share: f32) -> f32 {
        g.bottom - (g.bottom - g.top) * share.clamp(0.0, 1.0)
    }

    /// The share of the meters' height lit by `db` (dBFS).
    fn share(&self, db: f32) -> f32 {
        if db == f32::NEG_INFINITY {
            return 0.0;
        }
        match self.scale {
            Scale::Taper => taper::position_of(f64::from(db)) as f32,
            Scale::Dbfs60 => Meter::share(db),
        }
    }

    /// The marks: where, and what they say.
    fn marks(&self) -> Vec<(f32, String, bool)> {
        match self.scale {
            Scale::Taper => {
                let mut m: Vec<(f32, String, bool)> = taper::MARKS
                    .iter()
                    .map(|&(p, db)| (p as f32, taper::number(db, 0, true), db == 0.0))
                    .collect();
                m.push((0.0, "−∞".into(), false));
                m
            }
            Scale::Dbfs60 => [0.0, -6.0, -12.0, -18.0, -30.0, -40.0, -60.0]
                .iter()
                .map(|&db| {
                    (
                        Meter::share(db),
                        taper::number(f64::from(db), 0, true),
                        db == 0.0,
                    )
                })
                .collect(),
        }
    }

    fn position_at(&self, g: &Geo, y: f32) -> f64 {
        let unity = Self::y(g, taper::UNITY as f32);
        if (y - unity).abs() < DETENT {
            return taper::UNITY;
        }
        f64::from(((g.bottom - y) / (g.bottom - g.top)).clamp(0.0, 1.0))
    }

    fn draw_static(&self, frame: &mut Frame, g: &Geo) {
        // The ticks, and the numbers where they do not crowd each other
        // (0 dB's first).
        let mut marks = self.marks();
        marks.sort_by_key(|&(_, _, unity)| !unity);
        let mut numbered: Vec<f32> = Vec::new();
        for (share, label, unity) in marks {
            let y = Self::y(g, share).round();
            let (from, to) = if self.cap.is_some() {
                (g.slot_x - CAP_W / 2.0 + 3.0, g.slot_x + CAP_W / 2.0 - 3.0)
            } else {
                (g.slot_x - 3.0, g.slot_x + 3.0)
            };
            frame.fill_rectangle(
                Point::new(from.round(), y - 0.5),
                Size::new((to - from).round(), 1.0),
                if unity {
                    look::faint_ink()
                } else {
                    look::thread()
                },
            );
            if self.labels && numbered.iter().all(|&at| (at - y).abs() > size::CAPTION) {
                numbered.push(y);
                frame.fill_text(Text {
                    content: label,
                    position: Point::new(g.scale_x - 2.0, y),
                    color: if unity {
                        look::dim_ink()
                    } else {
                        look::faint_ink()
                    },
                    size: size::CAPTION.into(),
                    font: look::font::numbers(),
                    align_x: Alignment::Right,
                    align_y: Vertical::Center,
                    ..Text::default()
                });
            }
        }
        if self.wide {
            for (x, name) in g.meters.iter().zip(["L", "R"]) {
                frame.fill_text(Text {
                    content: name.into(),
                    position: Point::new(x + g.meter_w / 2.0, g.bottom + LAMP_ROOM / 2.0 + 2.0),
                    color: look::faint_ink(),
                    size: size::CAPTION.into(),
                    font: look::font::label(),
                    align_x: Alignment::Center,
                    align_y: Vertical::Center,
                    ..Text::default()
                });
            }
        }
    }

    /// The LEDs a meter `h` points tall has: as many as stand [`PITCH`]
    /// apart, one at least.
    fn beads(h: f32) -> usize {
        ((h + BEAD_GAP) / PITCH).floor().max(1.0) as usize
    }

    /// The plates over `bounds` (in the window), the cap lifted where
    /// `hover`: the slot and its lit part, the meters' wells and their
    /// LEDs, the clip lamps, the cap.
    fn pieces(&self, bounds: Rectangle, hover: bool) -> Vec<Piece> {
        let g = self.geo(bounds.size());
        let at = |x: f32, y: f32, w: f32, h: f32| {
            Rectangle::new(Point::new(bounds.x + x, bounds.y + y), Size::new(w, h))
        };
        let mut out = Vec::new();
        let travel = g.bottom - g.top;
        if self.cap.is_some() {
            let slot = at((g.slot_x - SLOT / 2.0).round(), g.top, SLOT, travel);
            out.push(plate::well(slot, radius::PILL, well()));
        }
        if let (Some(p), true) = (self.cap, self.selected) {
            let y = Self::y(&g, p).round();
            if y < g.bottom {
                let lit = at(
                    (g.slot_x - SLOT / 2.0).round() + 1.0,
                    y,
                    SLOT - 2.0,
                    g.bottom - y,
                );
                out.push(
                    Felt::new(lit, radius::PILL, look::accent())
                        .height(0.2)
                        .piece(),
                );
            }
        }
        let n = Self::beads(travel);
        let pitch = (travel + BEAD_GAP) / n as f32;
        for (k, (m, &x)) in self.meters.iter().zip(&g.meters).enumerate() {
            let hole = at(x - 2.0, g.top - 2.0, g.meter_w + 4.0, travel + 4.0);
            out.push(plate::well(hole, 3.0, well()));
            let lit = self.share(m.db) * n as f32;
            let peak = (m.peak_db > m.db && m.peak_db != f32::NEG_INFINITY)
                .then(|| (self.share(m.peak_db) * n as f32).ceil() as usize);
            for i in 0..n {
                let y = g.bottom - (i + 1) as f32 * pitch + BEAD_GAP;
                let middle = (i as f32 + 0.5) / n as f32;
                let tone = self.zone_at(middle);
                let on = (lit - i as f32).clamp(0.0, 1.0);
                let on = if peak == Some(i + 1) { on.max(1.0) } else { on };
                let bead = at(x, y, g.meter_w, pitch - BEAD_GAP);
                let salt = (k * 131 + i) as u32;
                out.push(plate::led(bead, tone, on, salt));
            }
            if self.wide {
                let c = (x + g.meter_w / 2.0, g.top - LAMP_ROOM / 2.0 - 2.0);
                let lamp = at(c.0 - 5.0, c.1 - 5.0, 10.0, 10.0);
                let on = if m.clipped { 1.0 } else { 0.0 };
                out.push(plate::led(lamp, look::FAIL, on, 7 + k as u32));
            }
        }
        if let Some(r) = self.cap_rect(&g) {
            let fill = if self.selected {
                look::accent()
            } else {
                look::thumb()
            };
            let r = at(r.x.round(), r.y.round(), r.width, r.height);
            out.push(
                Clay::new(r, radius::CONTROL, fill)
                    .hover(if hover { 1.0 } else { 0.0 })
                    .piece(),
            );
        }
        out
    }

    /// The meters' zone colour at `share` of their height.
    fn zone_at(&self, share: f32) -> Color {
        let (a, b) = (self.share(ZONES.0), self.share(ZONES.1));
        if share < a {
            look::GOOD
        } else if share < b {
            look::accent()
        } else {
            look::FAIL
        }
    }

    /// The line the cap is read by, pressed into it: where it is in
    /// `bounds` (the window's), lifted with the cap where `hover`.
    fn line(&self, bounds: Rectangle, hover: bool) -> Option<(Rectangle, Color)> {
        let g = self.geo(bounds.size());
        let r = self.cap_rect(&g)?;
        let body = Clay::new(
            Rectangle::new(
                Point::new(bounds.x + r.x.round(), bounds.y + r.y.round()),
                r.size(),
            ),
            radius::CONTROL,
            look::thumb(),
        )
        .hover(if hover { 1.0 } else { 0.0 })
        .body();
        let ink = if self.selected {
            look::accent_ink()
        } else {
            look::clay_ink()
        };
        Some((
            Rectangle::new(
                Point::new(body.x + 6.0, body.center_y() - 1.0),
                Size::new(body.width - 12.0, 2.0),
            ),
            look::alpha(ink, 0.8),
        ))
    }
    fn cap_rect(&self, g: &Geo) -> Option<Rectangle> {
        let p = self.cap?;
        let y = Self::y(g, p);
        Some(Rectangle::new(
            Point::new(g.slot_x - CAP_W / 2.0, y - CAP_H / 2.0),
            Size::new(CAP_W, CAP_H),
        ))
    }
}

impl Program<Message> for Fader {
    type State = Held;

    fn update(
        &self,
        held: &mut Held,
        event: &Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<canvas::Action<Message>> {
        let g = self.geo(bounds.size());
        let Event::Mouse(event) = event else {
            return None;
        };
        let strip = match self.channel {
            Channel::Strip(kind) => Some(kind),
            _ => None,
        };
        // Where the pointer is, in the widget, even outside it (a held cap
        // follows it anywhere).
        let at = cursor
            .position()
            .map(|p| Point::new(p.x - bounds.x, p.y - bounds.y));
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                let kind = strip?;
                let offset = match self.cap_rect(&g) {
                    Some(r) if r.contains(at) => r.center_y() - at.y,
                    _ => 0.0,
                };
                held.drag = Some(offset);
                let position = self.position_at(&g, at.y + offset);
                Some(
                    canvas::Action::publish(Message::Act(Action::Desk(DeskAction::Grab {
                        strip: kind,
                        position,
                    })))
                    .and_capture(),
                )
            }
            mouse::Event::CursorMoved { .. } => {
                let offset = held.drag?;
                let at = at?;
                Some(
                    canvas::Action::publish(Message::Act(Action::Desk(DeskAction::Slide(
                        self.position_at(&g, at.y + offset),
                    ))))
                    .and_capture(),
                )
            }
            // The window sends the release (it hears every one); here the
            // cap is no longer held.
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                held.drag = None;
                None
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        held: &Held,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let g = self.geo(bounds.size());
        let worn = *look::worn();
        if held.worn.replace(Some(worn)) != Some(worn) {
            held.cache.clear();
        }
        let still = held
            .cache
            .draw(renderer, bounds.size(), |frame| self.draw_static(frame, &g));
        vec![still]
    }

    fn mouse_interaction(&self, held: &Held, bounds: Rectangle, cursor: Cursor) -> Interaction {
        if held.drag.is_some() {
            return Interaction::Grabbing;
        }
        let g = self.geo(bounds.size());
        match (cursor.position_in(bounds), self.cap_rect(&g)) {
            (Some(p), Some(r)) if r.contains(p) => Interaction::Grab,
            (Some(_), Some(_)) => Interaction::Pointer,
            _ => Interaction::default(),
        }
    }
}

/// The section as one widget: the scale's canvas laid out, taking the
/// pointer and drawn first; the plates in the same layer after it (over
/// the ticks, under the numbers: a layer draws its primitives after its
/// triangles and before its text); the cap's line in a layer over them.
struct Section {
    scale: Canvas<Fader, Message>,
    fader: Fader,
}

impl Section {
    /// Whether the pointer is on the cap (or holds it).
    fn hover(&self, tree: &Tree, bounds: Rectangle, cursor: Cursor) -> bool {
        let held = tree.state.downcast_ref::<Held>().drag.is_some();
        let g = self.fader.geo(bounds.size());
        held || cursor
            .position_in(bounds)
            .zip(self.fader.cap_rect(&g))
            .is_some_and(|(p, r)| r.contains(p))
    }
}

impl iced::advanced::widget::Meta for Section {}

impl Widget<Message, Theme, Renderer> for Section {
    fn tag(&self) -> tree::Tag {
        self.scale.tag()
    }

    fn state(&self) -> tree::State {
        self.scale.state()
    }

    fn size(&self) -> Size<Length> {
        self.scale.size()
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        self.scale.layout(tree, renderer, limits);
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.scale
            .operate(tree, layout, viewport, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &iced::Event,
        layout: Layout,
        cursor: Cursor,
        renderer: &Renderer,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        let was = self.hover(tree, layout.bounds(), cursor);
        self.scale
            .update(tree, event, layout, cursor, renderer, shell, viewport);
        if was != self.hover(tree, layout.bounds(), cursor) {
            shell.request_redraw();
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &advanced::Style,
        layout: Layout,
        cursor: Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        if bounds.intersection(viewport).is_none() {
            return;
        }
        let hover = self.hover(tree, bounds, cursor);
        self.scale
            .draw(tree, renderer, theme, style, layout, cursor, viewport);
        plate::draw(renderer, viewport, &self.fader.pieces(bounds, hover));
        if let Some((line, ink)) = self.fader.line(bounds, hover) {
            plate::over(renderer, viewport, |renderer| {
                renderer.fill_quad(
                    Quad {
                        bounds: line,
                        border: Border {
                            radius: 1.0.into(),
                            ..Border::default()
                        },
                        ..Quad::default()
                    },
                    Background::Color(ink),
                );
            });
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout,
        cursor: Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> Interaction {
        self.scale
            .mouse_interaction(tree, layout, cursor, viewport, renderer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::desk::StripKind;

    fn fader() -> Fader {
        let silent = MeterLook {
            db: f32::NEG_INFINITY,
            peak_db: f32::NEG_INFINITY,
            clipped: false,
        };
        Fader {
            channel: Channel::Strip(StripKind::Player),
            cap: Some(taper::UNITY as f32),
            selected: false,
            meters: [silent; 2],
            scale: Scale::Taper,
            labels: true,
            wide: false,
        }
    }

    /// The cap goes where the pointer puts it, to the point, the ends
    /// beyond the travel; within [`DETENT`] of 0 dB it is at 0 dB exactly,
    /// the detent unity gain depends on landing in.
    #[test]
    fn the_cap_is_where_the_pointer_puts_it_with_a_detent_at_unity() {
        let f = fader();
        let g = f.geo(Size::new(120.0, 400.0));
        assert_eq!(f.position_at(&g, g.top), 1.0);
        assert_eq!(f.position_at(&g, g.bottom), 0.0);
        assert_eq!(f.position_at(&g, g.bottom + 300.0), 0.0);
        assert_eq!(f.position_at(&g, -50.0), 1.0);
        for p in [0.0, 0.25, 0.5, 1.0] {
            let at = f.position_at(&g, Fader::y(&g, p));
            assert!((at - f64::from(p)).abs() < 1e-5, "{p}: {at}");
        }
        let unity = Fader::y(&g, taper::UNITY as f32);
        for dy in [-4.9, -2.0, 0.0, 3.0, 4.9] {
            let at = f.position_at(&g, unity + dy);
            assert_eq!(taper::db_at(at), 0.0, "{dy}");
        }
        assert!(taper::db_at(f.position_at(&g, unity + 5.1)) < 0.0);
        assert!(taper::db_at(f.position_at(&g, unity - 5.1)) > 0.0);
    }
}
