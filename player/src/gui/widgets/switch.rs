//! A setting's state at a glance: a switch ([`switch`]: a groove sunk into
//! the felt, a bead of clay in it at the right and the groove lit in the
//! accent while on) and a check ([`check`]: a dimple sunk into the felt, a
//! bead of the accent's clay in it while on, square-ish for a box, round
//! for one of a few). They take no click themselves: the row they are on
//! does.

use iced::mouse::Cursor;
use iced::widget::{container, space};
use iced::{Alignment, Element, Length, Point, Rectangle, Size, Widget as _};

use super::felt::plated;
use super::plate::{self, Clay, Felt};
use crate::gui::look::{self, radius};
use crate::gui::widgets::{icon, Icon};

/// A switch's width and height, in points.
const SWITCH: (f32, f32) = (40.0, 22.0);
/// Its knob's, across.
const KNOB: f32 = 16.0;
/// A check's, across.
const CHECK: f32 = 20.0;

/// A switch, `on` or off; dimmed where it cannot be turned on
/// (`usable` false).
pub fn switch<'a, Message: 'a>(on: bool, usable: bool) -> Element<'a, Message> {
    let parts = move |b: Rectangle, _: Cursor| {
        let (groove, knob) = match (on, usable) {
            (true, _) => (
                look::tint(look::accent(), look::ground(), 0.45),
                look::accent(),
            ),
            (false, true) => (look::thread(), look::clay()),
            (false, false) => (
                look::alpha(look::thread(), 0.5),
                look::alpha(look::clay(), 0.35),
            ),
        };
        let pad = (SWITCH.1 - KNOB) / 2.0;
        let x = if on {
            b.x + b.width - pad - KNOB
        } else {
            b.x + pad
        };
        let bead = Rectangle::new(
            Point::new(x, b.center_y() - KNOB / 2.0),
            Size::new(KNOB, KNOB),
        );
        vec![
            Felt::new(b, radius::PILL, groove).height(-0.6).piece(),
            Clay::new(bead, radius::PILL, knob)
                .height(if usable { 0.7 } else { 0.35 })
                .piece(),
        ]
    };
    plated(space().width(SWITCH.0).height(SWITCH.1), parts).into()
}

/// A check, `on` or off: round where it is one of a few (`round`), a soft
/// box otherwise.
pub fn check<'a, Message: 'a>(on: bool, round_: bool) -> Element<'a, Message> {
    let corner = if round_ { radius::PILL } else { 6.0 };
    let mark: Element<'a, Message> = match (on, round_) {
        (false, _) | (true, true) => space().boxed(),
        (true, false) => icon(Icon::Check)
            .size(14.0)
            .color(look::accent_ink())
            .boxed(),
    };
    // Off, its dimple's shade is that of what it lies on (a selected row's
    // cream too): read as it is drawn. On, a bead of the accent's clay in
    // it, the check pressed into it.
    let well = container(mark)
        .center_x(Length::Fixed(CHECK))
        .center_y(Length::Fixed(CHECK))
        .align_x(Alignment::Center);
    let parts = move |b: Rectangle, _: Cursor| {
        let dimple = plate::well(corner, look::alpha(look::Tone::Ink.color(), 0.08));
        let mut pieces = vec![dimple.at(b).piece()];
        if on {
            let inset = if round_ { 4.0 } else { 1.5 };
            pieces.push(
                Clay::new(b.shrink(inset), corner, look::accent())
                    .height(0.6)
                    .piece(),
            );
        }
        pieces
    };
    plated(well, parts).into()
}
