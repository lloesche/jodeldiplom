//! The Synth tab's list a layer is chosen from, floating over the patch's
//! right on a card of raised felt, as the Themes tab's list does: what it
//! chooses and Close, the search in a well (the keys type it), then what it
//! finds (a new layer first), a swap's layer shown lit, each choosing
//! itself, scrolled.

use iced::widget::{row, scrollable, text, Column};
use iced::{Alignment, Element, Fill, Length, Padding, Widget as _};

use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::look::{self, size, space};
use crate::gui::screens::themes::picker::search;
use crate::gui::widgets::{self, choices};
use crate::gui::window::Message;
use crate::view::synth::LayerPicker;

/// The id of the list's scrollable.
pub const LIST: &str = "synth-picker";
/// The id prefix of its entries (`synth-pick-<k>`).
pub const PICK: &str = "synth-pick";
/// The id of its Close.
pub const CLOSE: &str = "synth-picker-close";

/// The id of the list's entry `k`.
pub fn pick_id(k: usize) -> String {
    format!("{PICK}-{k}")
}

fn act(a: SynthAction) -> Message {
    Message::Act(Action::Synth(a))
}

/// The list `p`, `height` points high at most.
pub fn view<'a>(p: &LayerPicker, height: f32) -> Element<'a, Message> {
    let list = choices::list(&p.list, 0.0, PICK, |e| match p.choices.get(e.index) {
        Some(c) => act(SynthAction::LayerChoose(c.clone())),
        None => act(SynthAction::LayerClose),
    });
    let head = row![
        text(p.title.clone())
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::dim_ink())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .width(Fill),
        Element::from(
            widgets::ghost("Close")
                .small()
                .id(CLOSE)
                .on_press(act(SynthAction::LayerClose)),
        ),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .padding(Padding::from([0.0, space::M]));
    let body = Column::<Element<'a, Message>>::new()
        .push(head.boxed())
        .push(search(&p.search))
        .push(scrollable(list).id(LIST).height(Length::Fill).boxed())
        .spacing(space::XS)
        .height(height);
    choices::floating(body.boxed()).boxed()
}
