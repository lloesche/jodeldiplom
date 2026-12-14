//! Edit Mode's labels' palette, just over the pill box where the labels
//! lie (the stage draws them in their band under the words and takes the
//! presses on them: [`crate::gui::stage::edit`]): "Labels", then each kind
//! with its number key, the one picked turned over ([`chip`]). A kind
//! pressed is picked; dragged and let go of over the pill box, a label of
//! it is placed there ([`Grab::LabelKind`]).

use iced::widget::{container, pin, row, text, Row};
use iced::{Alignment, Element, Size, Widget as _};

use super::{act, inspect, lifted};
use crate::core::karaoke::edit::labels::LabelKind;
use crate::core::karaoke::edit::{self, labels::kind_name, labels::LabelAct, EditAct};
use crate::core::State;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::stage_view::StageView;
use crate::gui::widgets;
use crate::gui::window::Message;

/// The palette's height, in points: a chip and its air.
pub const PALETTE: f32 = look::height::SMALL_CONTROL + 6.;

/// The palette in a window of `size` over the stage (`stage`: where its
/// pill box was drawn last, what a kind is dropped on), as far in as Edit
/// Mode is, under its panels ([`inspect::bottom`]).
pub(super) fn palette<'a>(
    state: &State,
    stage: &StageView,
    size: Size,
) -> Option<Element<'a, Message>> {
    let e = edit::edit_mode(state)?;
    let picked = e.labels.kind;
    let drop = stage.label_drop();
    let mut chips = Row::<Element<'a, Message>>::new()
        .spacing(space::XS)
        .align_y(Alignment::Center);
    for (k, kind) in LabelKind::ALL.into_iter().enumerate() {
        let key = (k + 1) % 10;
        let chosen = kind == picked;
        let face = container(
            text(format!("{key} {}", kind_name(kind)))
                .size(size::CAPTION)
                .font(look::font::body())
                .color(chip_ink(kind, chosen))
                .wrapping(text::Wrapping::None),
        )
        .padding([2., space::S])
        .style(move |_| chip(kind, chosen));
        let drop = drop.clone();
        let held = widgets::area()
            .interaction(iced::mouse::Interaction::Grab)
            .on_press(move |_, at| match &drop {
                Some((glass, axis)) => {
                    let (axis, glass) = (axis.clone(), *glass);
                    Message::Grab(Grab::LabelKind { kind, axis, glass }, at)
                }
                None => act(EditAct::Label(LabelAct::Kind(kind))),
            });
        chips = chips.push(iced::widget::stack![face, Element::from(held)].boxed());
    }
    let caption = text("Labels")
        .font(look::font::label())
        .size(size::CAPTION)
        .color(look::accent());
    let strip = row![container(caption).width(inspect::gutter(state)), chips]
        .align_y(Alignment::Center)
        .height(PALETTE);
    let y = inspect::bottom(state, size) - lifted(size.height, edit::shown(state));
    Some(pin(strip).x(space::XL).y(y).boxed())
}

/// A chip of `kind` on the palette: its kind's colour (as its labels in the
/// pill box are) edged in thread; the kind picked turned over: dark ink
/// edged in its kind's colour, its words in that colour ([`chip_ink`]).
fn chip(kind: LabelKind, picked: bool) -> container::Style {
    let (fill, edge, width) = if picked {
        (look::clay_ink(), look::label(kind), 2.)
    } else {
        (look::label(kind), look::thread(), 1.)
    };
    container::Style::default()
        .background(fill)
        .border(iced::Border {
            color: edge,
            width,
            radius: look::radius::CONTROL.into(),
        })
}

/// The words on a chip of `kind` ([`chip`]): the ink its labels are
/// written in ([`look::label_ink`]), or (picked) its kind's colour.
fn chip_ink(kind: LabelKind, picked: bool) -> iced::Color {
    if picked {
        look::label(kind)
    } else {
        look::label_ink(kind)
    }
}
