//! The Themes tab's events: every event of the game a row on a scrolled
//! panel ([`table`]), in groups of a kind under its title, each what sets
//! it apart (its event's name under it in faint words), the jingle it
//! plays on its chip (a silent one's says so, its ▶ faded), its set-back
//! where the user's file maps it, and where it comes from.

use iced::widget::{column, text, Column};
use iced::{Element, Fill, Widget as _};

use super::act;
use super::table::{self, TableRow};
use crate::core::themes_tab::{Pick, Section, ThemesAction};
use crate::gui::look::{self, size};
use crate::gui::window::Message;
use crate::view::themes::{EventRow, ThemesView};

/// The id of the scrollable the events are in.
pub const ROWS: &str = "themes-events";

/// The events by kind, in a scrolled panel.
pub fn view<'a>(m: &ThemesView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    for (k, g) in m.events.iter().enumerate() {
        list = list.push(table::heading(g.title.to_uppercase(), k == 0));
        for r in &g.rows {
            list = list.push(event_row(r));
        }
    }
    table::panel(list, ROWS)
}

/// An event's row: its label over its name, its jingle, ▶, its set-back,
/// where it comes from.
fn event_row<'a>(r: &EventRow) -> Element<'a, Message> {
    let section = Section::Events;
    let name = column![
        table::name(r.selected, r.label.clone(), Fill),
        text(r.event.clone())
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None),
    ];
    let key = r.event.clone();
    table::view(TableRow {
        table: section,
        k: r.k,
        selected: r.selected,
        name: name.boxed(),
        arrow: false,
        value: r.jingle.clone().unwrap_or_else(|| "silent".to_owned()),
        pick: act(ThemesAction::Pick(Pick::Jingle(key.clone()))),
        hear: (r.jingle.is_some()).then(|| {
            act(ThemesAction::Hear {
                section,
                key: key.clone(),
            })
        }),
        reset: r.resettable.then(|| {
            let back = ThemesAction::Set {
                section,
                key: key.clone(),
                to: None,
            };
            ("Set back", act(back))
        }),
        from: r.from.clone(),
        broken: r.broken.clone(),
    })
}
