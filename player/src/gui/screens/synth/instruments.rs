//! The Synth tab's instrument library: the search over the list (`/`, or a
//! click on it, types it), then a row an instrument, the selected one with the
//! accent's bar: a layered instrument, an edited built-in one and the user's
//! own each marked with a tag, one with edits not saved with the accent's
//! dot, ▶ last to hear it once; a click loads one into the editor.

use iced::widget::{column, container, row, scrollable, text, Column, Space};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::screens::header;
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::instruments::Kind;
use crate::library::Origin;
use crate::view::header::origin_said;
use crate::view::synth::{InstrumentRow, SynthView};

/// The id of the scrollable the instruments are in.
pub const SCROLLED: &str = "synth-instruments";
/// The id of the search's field.
pub const SEARCH: &str = "synth-search";

/// The id of the instrument `name`'s row.
pub fn id(name: &str) -> String {
    format!("synth-instrument-{name}")
}

/// The id of the instrument `name`'s ▶.
pub fn hear_id(name: &str) -> String {
    format!("synth-hear-{name}")
}

/// The search over the instruments in a scrollable panel.
pub fn view<'a>(m: &SynthView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    for r in &m.rows {
        list = list.push(instrument_row(r));
    }
    if m.rows.is_empty() {
        list = list.push(
            container(
                text("No instrument's name holds it")
                    .size(size::LABEL)
                    .color(look::faint_ink()),
            )
            .padding(Padding::from([space::S, space::M]))
            .boxed(),
        );
    }
    let panel = widgets::panel(
        scrollable(list.padding(Padding::from([space::XS, 0.0])))
            .id(SCROLLED)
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

/// The search as a field ([`header::search_field`]); a click types it.
fn search<'a>(m: &SynthView) -> Element<'a, Message> {
    let typed = m.search.clone().unwrap_or_default();
    let press = Message::Act(Action::Synth(SynthAction::Search));
    let counts = (m.rows.len(), m.total);
    header::search_field(SEARCH, "/ to search the instruments", typed, counts, press)
}

/// An instrument's row: its name, its marks, the dot of edits not saved.
fn instrument_row<'a>(r: &InstrumentRow) -> Element<'a, Message> {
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
    let name = text(r.name.clone())
        .size(size::BODY)
        .style(if r.selected { Tone::Ink } else { Tone::Dim }.text())
        .wrapping(text::Wrapping::None)
        .width(Fill);
    let mut line = row![name].spacing(space::S).align_y(Alignment::Center);
    if r.kind == Kind::Layered {
        line = line.push(widgets::tag("layered", Tone::Faint));
    }
    if let Some(said) = origin_said(r.origin) {
        let tone = match r.origin {
            Origin::Own => Tone::Good,
            _ => Tone::Accent,
        };
        line = line.push(widgets::tag(said, tone));
    }
    let line = line
        .push(dot)
        .push(hear(r))
        .padding(Padding::from([0.0, space::M]));
    let row = widgets::list_row(line.boxed())
        .selected(r.selected)
        .on_press(Message::Act(Action::Synth(SynthAction::Pick(
            r.name.clone(),
        ))));
    container(row).id(id(&r.name)).boxed()
}

/// The row's ▶, the Themes tab's own (a small icon button): a press plays
/// the instrument once, selected or not (the row's own press does not
/// come with it).
fn hear<'a>(r: &InstrumentRow) -> Element<'a, Message> {
    let play = SynthAction::Hear(r.name.clone());
    widgets::button::icon(Icon::Play)
        .small()
        .id(hear_id(&r.name))
        .on_press(Message::Act(Action::Synth(play)))
        .into()
}
