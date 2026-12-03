//! The Themes tab's swaps: every swap in effect in the theme a row on a
//! scrolled panel ([`table`]), each the instrument swapped (a layered one
//! marked), what it is swapped for on its chip (the list of its kind), ▶
//! to hear the instrument and then what it is swapped for, the user's own
//! line set back (or, with none beneath it, deleted), where the swap
//! comes from; last the row that adds a swap.

use iced::widget::{container, mouse_area, row, text, Column};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::act;
use super::table::{self, TableRow};
use crate::core::themes_tab::{Pick, Section, SwapRow, ThemesAction};
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::view::themes::{SwapView, ThemesView};

/// The id of the scrollable the swaps are in.
pub const ROWS: &str = "themes-swaps";
/// The id of the row that adds a swap.
pub const ADD: &str = "swap-add";
/// The id of its button.
pub const ADD_BUTTON: &str = "swap-add-button";

/// The swaps and the row that adds one, in a scrolled panel.
pub fn view<'a>(m: &ThemesView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    list = list.push(table::heading(
        "INSTRUMENTS THIS THEME SWAPS".to_owned(),
        true,
    ));
    for r in &m.swaps {
        list = list.push(swap_row(r));
    }
    if m.swaps.is_empty() {
        list = list.push(
            container(
                text("It swaps none: its jingles play their own instruments")
                    .size(size::LABEL)
                    .color(look::faint_ink()),
            )
            .padding(Padding::from([space::S, space::M]))
            .boxed(),
        );
    }
    list = list.push(add_row(m.add_selected));
    table::panel(list, ROWS)
}

/// A swap's row: the instrument (layered marked), the arrow, what it is
/// swapped for, ▶, its set-back, where it comes from.
fn swap_row<'a>(r: &SwapView) -> Element<'a, Message> {
    let section = Section::Swaps;
    let mut name = row![table::name(r.selected, r.instrument.clone(), Fill)]
        .spacing(space::XS)
        .align_y(Alignment::Center);
    if r.layered {
        name = name.push(widgets::tag("layered", Tone::Faint));
    }
    let key = r.instrument.clone();
    table::view(TableRow {
        table: section,
        k: r.k,
        selected: r.selected,
        name: name.boxed(),
        arrow: true,
        value: r.to.clone(),
        pick: act(ThemesAction::Pick(Pick::To(key.clone()))),
        hear: Some(act(ThemesAction::Hear {
            section,
            key: key.clone(),
        })),
        reset: r.reset.map(|title| {
            let back = ThemesAction::Set {
                section,
                key: key.clone(),
                to: None,
            };
            (title, act(back))
        }),
        from: r.from.clone(),
        broken: r.broken.clone(),
    })
}

/// The row that adds a swap: its button opens the list of the instruments
/// the game plays that the theme does not swap.
fn add_row<'a>(selected: bool) -> Element<'a, Message> {
    let add = widgets::secondary("Add a swap…")
        .small()
        .id(ADD_BUTTON)
        .on_press(act(ThemesAction::Pick(Pick::From)));
    let line = row![
        table::bead(selected),
        Element::from(add),
        text("an instrument the game plays, swapped for another of its kind")
            .size(size::CAPTION)
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .width(Fill),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let line = mouse_area(container(line.padding(Padding::from([0.0, space::M]))))
        .on_press(act(ThemesAction::Swap(SwapRow::Add)));
    container(line)
        .id(ADD)
        .height(table::ROW)
        .center_y(table::ROW)
        .width(Fill)
        .boxed()
}
