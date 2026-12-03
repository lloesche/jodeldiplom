//! The Themes tab's swaps: every swap in effect in the theme a row on a
//! scrolled panel, each the instrument swapped (a layered one marked),
//! what it is swapped for on a chip of the muted clay that opens the list
//! of its kind, ▶ to hear the instrument and then what it is swapped for,
//! where the swap comes from, and the user's own line set back (or, with
//! none beneath it, deleted); last the row that adds a swap.

use iced::widget::{container, mouse_area, row, scrollable, text, Column, Space};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::{act, from, heading, lead};
use crate::core::themes_tab::{Pick, SwapRow, ThemesAction};
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets::{self, choices, Icon};
use crate::gui::window::Message;
use crate::view::themes::{SwapView, ThemesView};

/// The id of the scrollable the swaps are in.
pub const ROWS: &str = "themes-swaps";
/// The id of the row that adds a swap.
pub const ADD: &str = "swap-add";
/// The id of its button.
pub const ADD_BUTTON: &str = "swap-add-button";

/// A swap's row, in points: a small button's height and a little.
const ROW: f32 = 46.0;
/// The instrument's column.
const NAME: f32 = 150.0;
/// The chip's column.
const TO: f32 = 230.0;

/// The id of swap `k`'s row.
pub fn row_id(k: usize) -> String {
    format!("swap-{k}")
}

/// The id of swap `k`'s chip (it opens the list).
pub fn to_id(k: usize) -> String {
    format!("swap-to-{k}")
}

/// The id of swap `k`'s ▶.
pub fn hear_id(k: usize) -> String {
    format!("swap-hear-{k}")
}

/// The id of swap `k`'s set-back.
pub fn reset_id(k: usize) -> String {
    format!("swap-reset-{k}")
}

/// The swaps and the row that adds one, in a scrolled panel.
pub fn view<'a>(m: &ThemesView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    list = list.push(heading("INSTRUMENTS THIS THEME SWAPS".to_owned(), true));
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
    widgets::panel(
        scrollable(list.padding(Padding::from([space::XS, 0.0])))
            .id(ROWS)
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// A swap's row: the selected one's bead, the instrument (layered
/// marked), what it is swapped for on its chip, ▶, where it comes from,
/// its set-back.
fn swap_row<'a>(r: &SwapView) -> Element<'a, Message> {
    let k = r.k;
    let [bead, name] = lead(r.selected, r.instrument.clone(), Fill);
    let mut name = row![name].spacing(space::XS).align_y(Alignment::Center);
    if r.layered {
        name = name.push(widgets::tag("layered", Tone::Faint));
    }
    let name = container(name).width(NAME);
    let arrow = text("→").size(size::BODY).color(look::faint_ink());
    let chip = mouse_area(choices::opener::<Message>(
        r.to.clone(),
        text::Ellipsis::End,
    ))
    .on_press(act(ThemesAction::Pick(Pick::To(r.instrument.clone()))))
    .interaction(iced::mouse::Interaction::Pointer);
    let chip = container(container(chip).id(to_id(k))).width(TO);
    let hear = widgets::button::icon(Icon::Play)
        .small()
        .id(hear_id(k))
        .on_press(act(ThemesAction::HearSwap(r.instrument.clone())));
    let mut line = row![
        bead,
        name,
        arrow,
        chip,
        Element::from(hear),
        from(&r.from, r.broken.as_deref())
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    if let Some(reset) = r.reset {
        line = line.push(Element::from(
            widgets::ghost(reset)
                .small()
                .id(reset_id(k))
                .on_press(act(ThemesAction::SetSwap {
                    instrument: r.instrument.clone(),
                    to: None,
                })),
        ));
    }
    container(line.padding(Padding::from([0.0, space::M])))
        .id(row_id(k))
        .height(ROW)
        .center_y(ROW)
        .width(Fill)
        .boxed()
}

/// The row that adds a swap: its button opens the list of the instruments
/// the game plays that the theme does not swap.
fn add_row<'a>(selected: bool) -> Element<'a, Message> {
    let bead: Element<'a, Message> = if selected {
        widgets::led(8.0, look::accent(), 1.0)
    } else {
        Space::new().width(8.0).boxed()
    };
    let add = widgets::secondary("Add a swap…")
        .small()
        .id(ADD_BUTTON)
        .on_press(act(ThemesAction::Pick(Pick::From)));
    let line = row![
        bead,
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
        .height(ROW)
        .center_y(ROW)
        .width(Fill)
        .boxed()
}
