//! A text field ([`field`]): iced's text input in the look, in a well sunk
//! into the felt it lies on ([`sunk`] puts it there), the accent's ring
//! while it has the keys, the selection in a faint accent.

use iced::widget::text::LineHeight;
use iced::widget::text_input::{self, Status, TextInput};
use iced::{Background, Border, Color, Element, Padding};

use super::felt::plated;
use super::plate;
use crate::gui::look::{self, height, radius, size, space};

/// A field's height, its well's: a small control's, so it lines up with
/// the chips and small buttons in a row and its line sits whole inside it.
pub const HEIGHT: f32 = height::SMALL_CONTROL;

/// What is left of [`HEIGHT`] above and under the field's line (its
/// height set, [`look::LINE_HEIGHT`], so this is worked out from it):
/// split evenly, so the line sits in the middle of the well.
const OVER: f32 = (HEIGHT - size::BODY * look::LINE_HEIGHT) / 2.0;

// The field's line has at least a small space above and under it.
const _: () = assert!(OVER >= space::S);

/// The padding round the field's line: [`OVER`] above and under it.
const PADDING: Padding = Padding {
    top: OVER,
    bottom: OVER,
    left: space::M,
    right: space::M,
};

/// A field showing `value` (`placeholder` while it is empty); it takes
/// text once it is given what to send ([`TextInput::on_input`]). It goes
/// into its well with [`sunk`]; it is [`HEIGHT`] high, so what it lies in
/// leaves it that much.
pub fn field<'a, Message: Clone + 'a>(
    placeholder: impl Into<String>,
    value: impl Into<String>,
) -> TextInput<'a, Message> {
    TextInput::new(placeholder.into(), value.into())
        .size(size::BODY)
        .line_height(LineHeight::Relative(look::LINE_HEIGHT))
        .font(look::font::body())
        .padding(PADDING)
        .style(style)
}

/// `field` (a [`field`] as it is put together) in a well sunk into the
/// felt it lies on: the ground's colour, its corners soft.
pub fn sunk<'a, Message: Clone + 'a>(field: TextInput<'a, Message>) -> Element<'a, Message> {
    plated(field, plate::well(radius::CONTROL, look::ground())).into()
}

/// `content` (what is typed into a search or a filter, drawn as words) in
/// a well sunk into the felt, ringed by a running stitch in the accent's
/// thread while it is typed into (`editing`).
pub fn search_well<'a, W>(content: W, editing: bool) -> super::felt::Felt<'a, W> {
    let well = plate::well(radius::CONTROL, look::ground());
    let well = if editing {
        well.stitch(look::alpha(look::accent(), 0.8))
            .inset(plate::inset::CLOSE)
    } else {
        well
    };
    plated(content, well)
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
