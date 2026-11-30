//! A progress bar: a groove sunk into the felt, filled from the left with
//! a tone's felt ([`plate::groove`]).

use iced::widget::space;
use iced::{Color, Element, Fill};

use super::felt::plated;
use super::plate;
use crate::gui::look::height;

/// `share` (0 to 1) of a bar across its width, filled in `tone` (the
/// accent for what is under way, [`crate::gui::look::GOOD`] for the
/// whole).
pub fn progress<'a, Message: 'a>(share: f64, tone: Color) -> Element<'a, Message> {
    let share = share.clamp(0.0, 1.0) as f32;
    plated(space().width(Fill).height(height::BAR), move |bounds, _| {
        plate::groove(bounds, share, tone)
    })
    .width(Fill)
    .into()
}
