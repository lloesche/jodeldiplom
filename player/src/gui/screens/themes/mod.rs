//! The Themes tab in iced's widgets ([`crate::core::themes_tab`]), drawn
//! from its model ([`crate::view::themes::ThemesView`]) in the side pane
//! under the tabs, on its panel: across the top the switch between the
//! theme's events and its swaps and the theme selected (its title, its
//! base, what it is); under it on the left the themes (each by its title,
//! its name and base under it, the one selected with the accent's bar);
//! on the right the table shown: the events and the jingles they play
//! ([`events`]), or the swaps and the row that adds one ([`swaps`]); the
//! list open floating over its right ([`picker`]).

pub mod events;
pub mod picker;
/// Stage 2 shim (the Themes tab's rebuild): the sequencer's view, drawn by
/// no tab until its own takes it.
pub mod seq;
pub mod swaps;

use iced::widget::{column, container, opaque, row, stack, text, Column, Space};
use iced::{Alignment, Element, Fill, Length, Padding, Size, Widget as _};

use super::list;
use crate::core::themes_tab::{self, Section, SwapRow, ThemesAction};
use crate::core::{Action, State};
use crate::gui::look::{self, height, size, space, Tone};
use crate::gui::widgets::{self, Reveal};
use crate::gui::window::Message;
use crate::view::themes::{ThemeRow, ThemesView};

/// The left column's width, in points.
const LEFT: f32 = 260.0;
/// The list's width and how much of the table's height it takes at most.
const PICKER_WIDTH: f32 = 400.0;
const PICKER_HEIGHT: f32 = 520.0;
/// The id of the themes' list.
pub const THEMES: &str = "themes-list";

/// The id of theme `name`'s row.
pub fn theme_id(name: &str) -> String {
    format!("theme-{name}")
}

/// The id of a section's segment.
pub fn section_id(section: Section) -> &'static str {
    match section {
        Section::Events => "themes-section-events",
        Section::Swaps => "themes-section-swaps",
    }
}

fn act(a: ThemesAction) -> Message {
    Message::Act(Action::Themes(a))
}

/// What keeps what the keys are on in view: the entry of the list while
/// it is open, else the row selected of the table shown.
pub fn reveal(state: &State) -> Reveal {
    let tab = &state.themes_tab;
    if let Some(p) = &tab.picking {
        return Reveal::new(picker::LIST, picker::pick_id(p.cursor));
    }
    match tab.section {
        Section::Events => {
            let k = themes_tab::event_place(state).unwrap_or(0);
            Reveal::new(events::ROWS, events::row_id(k))
        }
        Section::Swaps => match themes_tab::swap_row(state) {
            SwapRow::Swap(_) => {
                Reveal::new(swaps::ROWS, swaps::row_id(themes_tab::swap_place(state)))
            }
            SwapRow::Add => Reveal::new(swaps::ROWS, swaps::ADD),
        },
    }
}

/// The tab in a pane of `size`: its panel, and on it the header, the
/// themes and the table shown; the list floating over it while open.
pub fn view<'a>(state: &State, size: Size) -> Element<'a, Message> {
    let m = ThemesView::of(state);
    let main = match m.section {
        Section::Events => events::view(&m),
        Section::Swaps => swaps::view(&m),
    };
    let body = column![
        header(&m),
        row![
            container(themes(&m)).width(LEFT).height(Fill),
            container(main).width(Fill).height(Fill),
        ]
        .spacing(space::L)
        .height(Fill),
    ]
    .spacing(space::M);
    let body = container(body)
        .padding(space::L)
        .width(size.width)
        .height(size.height);
    let mut layers = stack![list::ground(), body]
        .width(size.width)
        .height(size.height);
    // Over the table's right, under the header: the list while open.
    if let Some(p) = &m.picker {
        let top = space::L + height::CONTROL + space::M;
        // Its card's own margin round it, inside the panel's.
        let room = size.height - top - space::L - 2.0 * space::S;
        let h = PICKER_HEIGHT.min(room).max(160.0);
        let w = PICKER_WIDTH.min(size.width);
        layers = layers.push(
            container(row![
                Space::new().width(Fill),
                opaque(container(picker::view(p, h)).width(w))
            ])
            .padding(Padding {
                top,
                right: space::L,
                ..Padding::ZERO
            })
            .width(size.width)
            .boxed(),
        );
    }
    opaque(layers).boxed()
}

/// The header: the switch between the events and the swaps, and the
/// theme selected (its title, its base, what it is).
fn header<'a>(m: &ThemesView) -> Element<'a, Message> {
    let segments = [Section::Events, Section::Swaps].map(|section| {
        widgets::segment(section.title())
            .selected(section == m.section)
            .id(section_id(section))
            .on_press(act(ThemesAction::Section(section)))
    });
    let switch = container(widgets::segmented(segments)).width(LEFT);
    let mut said = vec![m.name.clone()];
    if let Some(base) = &m.base {
        said.push(format!("based on {base}"));
    }
    if !m.played {
        said.push("not played by the game yet".to_owned());
    }
    let about = if m.about.is_empty() {
        said.join(" · ")
    } else {
        format!("{} · {}", said.join(" · "), m.about)
    };
    let mut line = row![
        switch,
        column![
            widgets::title(m.title.clone(), size::TITLE, look::ink()),
            text(about)
                .size(size::CAPTION)
                .color(look::faint_ink())
                .wrapping(text::Wrapping::None)
                .ellipsis(text::Ellipsis::End),
        ]
        .spacing(2.0)
        .width(Fill),
    ]
    .spacing(space::L)
    .height(height::CONTROL)
    .align_y(Alignment::Center);
    if m.read_only {
        line = line.push(
            text("Nothing is written this session")
                .size(size::CAPTION)
                .color(look::accent())
                .boxed(),
        );
    }
    line.boxed()
}

/// The themes on a panel, a row each: its title, its name and base.
fn themes<'a>(m: &ThemesView) -> Element<'a, Message> {
    let rows = m.themes.iter().fold(
        Column::<Element<'a, Message>>::new().spacing(2.0),
        |c, t| c.push(theme_row(t)),
    );
    widgets::panel(
        container(rows)
            .id(THEMES)
            .padding(Padding::from([space::XS, 0.0])),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .boxed()
}

/// A theme's row: its title, and in faint words its name, its base and
/// whose it is.
fn theme_row<'a>(t: &ThemeRow) -> Element<'a, Message> {
    let mut detail = Vec::new();
    if !t.title.eq_ignore_ascii_case(&t.name) {
        detail.push(t.name.clone());
    }
    if let Some(base) = &t.base {
        detail.push(format!("on {base}"));
    }
    if t.mine && !t.built_in {
        detail.push("yours".to_owned());
    } else if t.mine {
        detail.push("changed".to_owned());
    }
    let tone = if t.selected { Tone::Ink } else { Tone::Dim };
    let line = row![
        text(t.title.clone())
            .size(size::BODY)
            .style(tone.text())
            .wrapping(text::Wrapping::None)
            .width(Fill),
        text(detail.join(" · "))
            .size(size::CAPTION)
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .padding(Padding::from([0.0, space::M]));
    let r = widgets::list_row(line.boxed())
        .selected(t.selected)
        .on_press(act(ThemesAction::Theme(t.name.clone())));
    container(r).id(theme_id(&t.name)).boxed()
}

/// The parts every row of a table has: the selected one's bead, and its
/// name in its column (`width`), the selected one's in the label's font.
fn lead<'a>(selected: bool, name: String, width: impl Into<Length>) -> [Element<'a, Message>; 2] {
    let bead: Element<'a, Message> = if selected {
        widgets::led(8.0, look::accent(), 1.0)
    } else {
        Space::new().width(8.0).boxed()
    };
    let name = text(name)
        .size(size::BODY)
        .font(if selected {
            look::font::label()
        } else {
            look::font::body()
        })
        .style(if selected { Tone::Ink } else { Tone::Dim }.text())
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .width(width);
    [bead, name.boxed()]
}

/// Where a row's value comes from in faint words, a broken one's fallback
/// after it in the accent's.
fn from<'a>(from: &str, broken: Option<&str>) -> Element<'a, Message> {
    let (said, color) = match broken {
        Some(b) => (format!("{from} · {b}"), look::accent()),
        None => (from.to_owned(), look::faint_ink()),
    };
    text(said)
        .size(size::CAPTION)
        .color(color)
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .width(Fill)
        .boxed()
}

/// A heading over a group of rows.
fn heading<'a>(said: String, first: bool) -> Element<'a, Message> {
    container(
        text(said)
            .size(size::CAPTION)
            .font(look::font::label())
            .color(look::faint_ink()),
    )
    .padding(Padding {
        top: if first { space::XS } else { space::M },
        bottom: space::XS,
        left: space::M,
        right: 0.0,
    })
    .boxed()
}
