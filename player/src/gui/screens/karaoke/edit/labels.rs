//! Edit Mode's labels' palette, just over the pill box where the labels
//! lie (the stage draws them in their band under the words and takes the
//! presses on them: [`crate::gui::stage::edit`]): "Labels", then a chip of
//! each kind ([`chip`]). A chip picked up is carried ([`Grab::LabelKind`]):
//! over the pill box the stage lays the label it would place there (the
//! glass stitched in the accent, which takes it), anywhere else a faded
//! chip of its kind follows the pointer, which says nothing takes it
//! there ([`carried`]); let go of over the pill box, that label is placed,
//! anywhere else nothing is. The only way a label comes to be.

use iced::widget::{container, opaque, pin, row, text, Row};
use iced::{Alignment, Element, Fill, Size, Widget as _};

use super::{inspect, lifted};
use crate::core::karaoke::edit::labels::LabelKind;
use crate::core::karaoke::edit::{self, labels::kind_name};
use crate::core::State;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Carried;
use crate::gui::pointer::Grab;
use crate::gui::stage_view::StageView;
use crate::gui::widgets;
use crate::gui::window::Message;

/// The palette's height, in points: a chip and its air.
pub const PALETTE: f32 = look::height::SMALL_CONTROL + 6.;
/// How much of a chip carried off the pill box shows.
const FADED: f32 = 0.5;

/// The palette in a window of `size` over the stage (`stage`: where its
/// pill box was drawn last, what a kind is dropped on), as far in as Edit
/// Mode is, under its panels and from their names as `panels` lays them
/// ([`inspect::Panels`]). Its chips are picked up
/// only while a label can be placed: the labels known, the draft shown
/// (not a take in its place), the pill box drawn; else they show faded.
pub(super) fn palette<'a>(
    state: &State,
    (stage, panels): (&StageView, &inspect::Panels),
    size: Size,
) -> Option<Element<'a, Message>> {
    let e = edit::edit_mode(state)?;
    let takes =
        e.labels.editable() && e.showing() == edit::Showing::Draft && stage.label_drop().is_some();
    let mut chips = Row::<Element<'a, Message>>::new()
        .spacing(space::XS)
        .align_y(Alignment::Center);
    for kind in LabelKind::ALL {
        let face = face(kind, if takes { 1.0 } else { FADED });
        let held = match takes {
            true => widgets::area()
                .interaction(iced::mouse::Interaction::Grab)
                .on_press(move |chip, from| {
                    Message::Grab(Grab::LabelKind { kind, chip, from }, from)
                }),
            false => widgets::area(),
        };
        chips = chips.push(iced::widget::stack![face, Element::from(held)].boxed());
    }
    let caption = text("Labels")
        .font(look::font::label())
        .size(size::CAPTION)
        .color(look::accent());
    let strip = row![container(caption).width(inspect::gutter(state)), chips]
        .align_y(Alignment::Center)
        .height(PALETTE);
    let y = panels.bottom() - lifted(size.height, edit::shown(state));
    Some(pin(strip).x(panels.names()).y(y).boxed())
}

/// While a chip is carried from the palette (`chip`, as the pointer has
/// it), over the
/// whole window: where the core would not land it (off the pill box: its
/// [`edit::LabelsShown::carried`]) a faded chip of its kind where the
/// pointer has it, and the pointer saying nothing takes it there; where it
/// would, the closed hand (the stage lays the label it would place).
pub(super) fn carried<'a>(state: &State, chip: Carried) -> Option<Element<'a, Message>> {
    let Carried { kind, chip } = chip;
    let over = edit::view(state).is_some_and(|v| v.labels.carried.is_some());
    let look = match over {
        true => iced::mouse::Interaction::Grabbing,
        false => iced::mouse::Interaction::NotAllowed,
    };
    let pointer: Element<'a, Message> = widgets::area().interaction(look).into();
    let mut layers = vec![pointer];
    if !over {
        let faded = container(face(kind, FADED))
            .width(chip.width)
            .height(chip.height);
        layers.push(pin(faded).x(chip.x).y(chip.y).boxed());
    }
    let all = iced::widget::Stack::with_children(layers)
        .width(Fill)
        .height(Fill);
    Some(opaque(all).boxed())
}

/// A chip of `kind` as the palette shows it, `shown` of it: its name on its
/// kind's colour ([`chip`]).
fn face<'a>(kind: LabelKind, shown: f32) -> Element<'a, Message> {
    let ink = look::label_ink(kind);
    container(
        text(kind_name(kind))
            .size(size::CAPTION)
            .font(look::font::body())
            .color(look::alpha(ink, ink.a * shown))
            .wrapping(text::Wrapping::None),
    )
    .padding([0., space::S])
    .height(look::height::LABEL_CHIP)
    .align_y(Alignment::Center)
    .style(move |_| chip(kind, shown))
    .boxed()
}

/// A chip of `kind` on the palette, `shown` of it: its kind's colour (as
/// its labels in the pill box are) edged in thread.
fn chip(kind: LabelKind, shown: f32) -> container::Style {
    let (fill, edge) = (look::label(kind), look::thread());
    container::Style::default()
        .background(look::alpha(fill, fill.a * shown))
        .border(iced::Border {
            color: look::alpha(edge, edge.a * shown),
            width: 1.,
            radius: look::radius::CONTROL.into(),
        })
}
