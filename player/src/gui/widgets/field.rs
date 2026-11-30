//! A text field ([`field`]): iced's text input in the look, in a well sunk
//! into the felt it lies on ([`sunk`] puts it there), the accent's ring
//! while it has the keys, the selection in a faint accent.

use iced::widget::text_input::{self, Status, TextInput};
use iced::{Background, Border, Color, Element};

use super::felt::plated;
use super::plate;
use crate::gui::look::{self, radius, size, space};

/// A field showing `value` (`placeholder` while it is empty); it takes
/// text once it is given what to send ([`TextInput::on_input`]). It goes
/// into its well with [`sunk`].
pub fn field<'a, Message: Clone + 'a>(
    placeholder: impl Into<String>,
    value: impl Into<String>,
) -> TextInput<'a, Message> {
    TextInput::new(placeholder.into(), value.into())
        .size(size::BODY)
        .font(look::font::body())
        .padding([space::S, space::M])
        .style(style)
}

/// `content` (a field, a search's words) in a well sunk into the felt it
/// lies on: the ground's colour, its corners soft.
pub fn sunk<'a, Message: 'a>(content: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    plated(content.into(), |bounds, _| {
        vec![plate::well(bounds, radius::CONTROL, look::ground())]
    })
    .into()
}

/// `content` (what is typed into a search or a filter, drawn as words) in
/// a well sunk into the felt, ringed by a running stitch in the accent's
/// thread while it is typed into (`editing`).
pub fn search_well<'a, W>(content: W, editing: bool) -> super::felt::Felt<'a, W> {
    plated(content, move |b, _| {
        let mut well = plate::well(b, radius::CONTROL, look::ground());
        if editing {
            well.thread = look::alpha(look::accent(), 0.8);
            well.inset = 2.5;
        }
        vec![well]
    })
}

/// The field's look by its status: clear over its well, ringed in the
/// accent while it has the keys.
fn style(_theme: &iced::Theme, status: Status) -> text_input::Style {
    let (edge, width) = match status {
        Status::Focused { .. } => (look::accent(), look::line::FOCUS),
        Status::Hovered => (look::alpha(look::faint_ink(), 0.5), look::line::EDGE),
        Status::Active | Status::Disabled => (Color::TRANSPARENT, 0.0),
    };
    text_input::Style {
        background: Background::Color(Color::TRANSPARENT),
        border: Border {
            color: edge,
            width,
            radius: radius::CONTROL.into(),
        },
        placeholder: look::faint_ink(),
        value: if status == Status::Disabled {
            look::dim_ink()
        } else {
            look::ink()
        },
        selection: look::alpha(look::accent(), 0.35),
    }
}
