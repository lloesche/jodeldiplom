//! The Sequencer tab's jingles' library: the search over the list (`/`, or
//! a click on it, types it), then a row a jingle, the selected one with the
//! accent's bar: an edited built-in one and the user's own each marked with
//! a tag, one with edits not saved with the accent's dot, and a ▶ that
//! plays it; a click loads one into the sequencer.

use iced::widget::{column, container, mouse_area, row, scrollable, text, Column, Space};
use iced::{Alignment, Background, Element, Fill, Padding, Widget as _};

use super::act;
use crate::core::sequencer::preview::Listen;
use crate::core::sequencer::SeqAction;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::library::Origin;
use crate::view::header::origin_said;
use crate::view::sequencer::{JingleRow, SequencerView};

/// The id of the scrollable the jingles are in.
pub const LIST: &str = "sequencer-jingles";
/// The id of the search's field.
pub const SEARCH: &str = "sequencer-search";

/// The id of the jingle `name`'s row.
pub fn id(name: &str) -> String {
    format!("sequencer-jingle-{name}")
}

/// The id of the jingle `name`'s ▶.
pub fn play_id(name: &str) -> String {
    format!("sequencer-play-{name}")
}

/// The search over the jingles in a scrollable panel.
pub fn view<'a>(m: &SequencerView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    for r in &m.rows {
        list = list.push(jingle_row(r));
    }
    if m.rows.is_empty() {
        list = list.push(
            container(
                text("No jingle's name holds it")
                    .size(size::LABEL)
                    .color(look::faint_ink()),
            )
            .padding(Padding::from([space::S, space::M]))
            .boxed(),
        );
    }
    let panel = widgets::panel(
        scrollable(list.padding(Padding::from([space::XS, 0.0])))
            .id(LIST)
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill);
    column![search(m), panel]
        .spacing(space::S)
        .height(Fill)
        .boxed()
}

/// The search as a field: what is typed (the caret while it is), how
/// many of the library's jingles it lists; a click types it.
fn search<'a>(m: &SequencerView) -> Element<'a, Message> {
    let (typed, editing) = m.search.clone().unwrap_or_default();
    let said = if typed.is_empty() && !editing {
        text("/ to search the jingles")
            .size(size::LABEL)
            .color(look::faint_ink())
    } else {
        text(typed).size(size::BODY).color(look::ink())
    };
    let mut words = row![
        widgets::icon(Icon::Search).size(14.0).color(look::accent()),
        said,
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    if editing {
        words = words.push(
            container(Space::new())
                .width(2.0)
                .height(size::BODY + 4.0)
                .style(|_| container::Style {
                    background: Some(Background::Color(look::accent())),
                    ..container::Style::default()
                })
                .boxed(),
        );
    }
    let field = row![
        words,
        Space::new().width(Fill),
        text(format!("{} of {}", m.rows.len(), m.total))
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(look::faint_ink()),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center);
    let well: Element<'a, Message> = widgets::search_well(field, editing)
        .width(Fill)
        .center_y(widgets::field::HEIGHT)
        .padding(Padding::from([0.0, space::M]))
        .into();
    mouse_area(container(well).id(SEARCH))
        .on_press(act(SeqAction::Search))
        .interaction(iced::mouse::Interaction::Text)
        .boxed()
}

/// A jingle's row: its ▶, its name, its marks, the dot of edits not
/// saved.
fn jingle_row<'a>(r: &JingleRow) -> Element<'a, Message> {
    let dot: Element<'a, Message> = if r.unsaved {
        widgets::badge(
            Space::new(),
            6.0,
            look::accent(),
            look::alpha(look::accent(), 0.0),
        )
        .boxed()
    } else {
        Space::new().width(6.0).boxed()
    };
    let play = widgets::button::icon(Icon::Play)
        .small()
        .id(play_id(&r.name))
        .on_press(act(SeqAction::Listen(Listen::Jingle(r.name.clone()))));
    let name = text(r.name.clone())
        .size(size::BODY)
        .style(if r.selected { Tone::Ink } else { Tone::Dim }.text())
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .width(Fill);
    let mut line = row![Element::from(play), name]
        .spacing(space::S)
        .align_y(Alignment::Center);
    if let Some(said) = origin_said(r.origin) {
        let tone = match r.origin {
            Origin::Own => Tone::Good,
            _ => Tone::Accent,
        };
        line = line.push(widgets::tag(said, tone));
    }
    let line = line.push(dot).padding(Padding::from([0.0, space::S]));
    let row = widgets::list_row(line.boxed())
        .selected(r.selected)
        .on_press(act(SeqAction::Jingle(r.name.clone())));
    container(row).id(id(&r.name)).boxed()
}
