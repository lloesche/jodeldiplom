//! What the Synth tab still names of the moments, which are the Themes
//! tab's now ([`crate::gui::screens::themes::seq`]): the tab lists its
//! sounds alone (no switch over its left column), and the rest is the
//! Themes tab's own, kept here until the Synth tab's rewrite drops it.

use iced::widget::{row, Space};
use iced::{Element, Fill, Length, Widget as _};

use super::patch;
use crate::core::sequencer::Mode;
use crate::gui::look::space;
use crate::gui::window::Message;
use crate::view::sequencer::SeqView;
use crate::view::synth::Synth;

pub use crate::gui::screens::themes::seq::{list, moment_id, CHOSEN, MOMENTS, TRACKS};

/// The patch's column beside the sequencer.
const PATCH: f32 = 400.0;

/// No switch over the left column: the Synth tab lists its sounds alone.
pub fn modes<'a>(_: Mode) -> Element<'a, Message> {
    Space::new().boxed()
}

/// The Themes tab's sequencer, the patch shown beside it.
pub fn middle<'a>(m: &Synth, s: &SeqView) -> Element<'a, Message> {
    row![
        crate::gui::screens::themes::seq::editor(s),
        iced::widget::container(patch::editor(&m.patch, patch::Columns::One, !s.keys))
            .width(Length::Fixed(PATCH))
            .height(Fill),
    ]
    .spacing(space::L)
    .height(Fill)
    .boxed()
}
