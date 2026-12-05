//! The Themes tab's list open, floating over the table's right on a card
//! of raised felt: what it chooses and Close, the search in a well (the
//! keys type it, its caret after it), then what it finds, the value its
//! row has lit, each choosing itself, scrolled.

use iced::widget::{container, row, scrollable, text, Column, Space};
use iced::{Alignment, Background, Element, Fill, Length, Padding, Widget as _};

use super::act;
use crate::core::themes_tab::ThemesAction;
use crate::gui::look::{self, size, space};
use crate::gui::widgets::{self, choices};
use crate::gui::window::Message;
use crate::view::themes::Picker;

/// The id of the list's scrollable.
pub const LIST: &str = "themes-picker";
/// The id prefix of its entries (`themes-pick-<k>`).
pub const PICK: &str = "themes-pick";
/// The id of its Close.
pub const CLOSE: &str = "themes-picker-close";

/// The id of the list's entry `k`.
pub fn pick_id(k: usize) -> String {
    format!("{PICK}-{k}")
}

/// The list `p`, `height` points high at most.
pub fn view<'a>(p: &Picker, height: f32) -> Element<'a, Message> {
    let list = choices::list(&p.list, 0.0, PICK, |e| {
        act(ThemesAction::Choose(e.name.clone()))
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
                .on_press(act(ThemesAction::Close)),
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

/// The search in a well ringed in the accent: what is typed, the caret
/// after it; nothing typed, the caret and what typing does (the Synth
/// tab's list of layers has it too).
pub(crate) fn search<'a>(typed: &str) -> Element<'a, Message> {
    let caret = container(Space::new())
        .width(2.0)
        .height(size::BODY + 4.0)
        .style(|_| container::Style {
            background: Some(Background::Color(look::accent())),
            ..container::Style::default()
        });
    let glass = widgets::icon(widgets::Icon::Search)
        .size(14.0)
        .color(look::accent());
    let words = if typed.is_empty() {
        let hint = text("type to search")
            .size(size::LABEL)
            .color(look::faint_ink());
        row![glass, caret, hint]
    } else {
        let typed = text(typed.to_owned()).size(size::BODY).color(look::ink());
        row![glass, typed, caret]
    };
    let words = words.spacing(space::S).align_y(Alignment::Center);
    container(
        widgets::search_well(words, true)
            .width(Fill)
            .center_y(widgets::field::HEIGHT)
            .padding(Padding::from([0.0, space::M])),
    )
    .padding(Padding::from([0.0, space::M]))
    .boxed()
}
