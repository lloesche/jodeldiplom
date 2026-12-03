//! The Synth tab's instrument library: the search over the list (`/`, or a
//! click on it, types it), then a row an instrument, the selected one with the
//! accent's bar: a layered instrument, an edited built-in one and the user's
//! own each marked with a tag, one with edits not saved with the accent's
//! dot, ▶ last to hear it once; a click loads one into the editor.

use iced::widget::{column, container, mouse_area, row, scrollable, text, Column, Space};
use iced::{Alignment, Background, Element, Fill, Padding, Widget as _};

use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::instruments::Kind;
use crate::library::Origin;
use crate::view::synth::{origin_said, SoundRow, SynthView};

/// The id of the scrollable the instruments are in.
pub const SCROLLED: &str = "synth-sounds";
/// The id of the search's field.
pub const SEARCH: &str = "synth-search";

/// The ▶'s square on a row, in points.
const HEAR: f32 = 22.0;

/// The id of the instrument `name`'s row.
pub fn id(name: &str) -> String {
    format!("synth-sound-{name}")
}

/// The id of the instrument `name`'s ▶.
pub fn hear_id(name: &str) -> String {
    format!("synth-hear-{name}")
}

/// The search over the instruments in a scrollable panel.
pub fn view<'a>(m: &SynthView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    for r in &m.rows {
        list = list.push(sound_row(r));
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

/// The search as a field: what is typed (the caret while it is), how
/// many of the library's instruments it lists; a click types it.
fn search<'a>(m: &SynthView) -> Element<'a, Message> {
    let (typed, editing) = m.search.clone().unwrap_or_default();
    let said = if typed.is_empty() && !editing {
        text("/ to search")
            .size(size::LABEL)
            .color(look::faint_ink())
    } else {
        text(typed).size(size::BODY).color(look::ink())
    };
    let mut words = row![
        widgets::icon(widgets::Icon::Search)
            .size(14.0)
            .color(look::accent()),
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
        .on_press(Message::Act(Action::Synth(SynthAction::Search)))
        .interaction(iced::mouse::Interaction::Text)
        .boxed()
}

/// An instrument's row: its name, its marks, the dot of edits not saved.
fn sound_row<'a>(r: &SoundRow) -> Element<'a, Message> {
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

/// The row's ▶, small enough for the row: a press plays the instrument
/// once, selected or not (the row's own press does not come with it).
fn hear<'a>(r: &SoundRow) -> Element<'a, Message> {
    let tone = if r.selected {
        Tone::Accent
    } else {
        Tone::Faint
    };
    let mark = container(widgets::icon(Icon::Play).size(11.0).color(tone))
        .center(HEAR)
        .id(hear_id(&r.name));
    mouse_area(mark)
        .on_press(Message::Act(Action::Synth(SynthAction::Hear(
            r.name.clone(),
        ))))
        .interaction(iced::mouse::Interaction::Pointer)
        .boxed()
}
