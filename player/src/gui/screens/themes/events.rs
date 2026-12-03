//! The Themes tab's events: every event of the game a row on a scrolled
//! panel, in groups of a kind under its title, each what sets it apart
//! (its event's name under it in faint words), the jingle it plays on a
//! chip of the muted clay that opens the jingles' list (a silent one's
//! says so), ▶ to hear it as the theme plays it, where it comes from, and
//! a set-back for the user's own line.

use iced::widget::{column, container, mouse_area, row, scrollable, text, Column};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::{act, from, heading, lead};
use crate::core::themes_tab::{Pick, ThemesAction};
use crate::gui::look::{self, size, space};
use crate::gui::widgets::{self, choices, Icon};
use crate::gui::window::Message;
use crate::view::themes::{EventRow, ThemesView};

/// The id of the scrollable the events are in.
pub const ROWS: &str = "themes-events";

/// An event's row, in points: a small button's height and a little.
const ROW: f32 = 46.0;
/// The event's label's column.
const LABEL: f32 = 150.0;
/// The jingle's chip's column.
const JINGLE: f32 = 230.0;

/// The id of event `k`'s row.
pub fn row_id(k: usize) -> String {
    format!("event-{k}")
}

/// The id of event `k`'s jingle chip (it opens the list).
pub fn jingle_id(k: usize) -> String {
    format!("event-jingle-{k}")
}

/// The id of event `k`'s ▶.
pub fn hear_id(k: usize) -> String {
    format!("event-hear-{k}")
}

/// The id of event `k`'s set-back.
pub fn reset_id(k: usize) -> String {
    format!("event-reset-{k}")
}

/// The events by kind, in a scrolled panel.
pub fn view<'a>(m: &ThemesView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    for (k, g) in m.events.iter().enumerate() {
        list = list.push(heading(g.title.to_uppercase(), k == 0));
        for r in &g.rows {
            list = list.push(event_row(r));
        }
    }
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

/// An event's row: the selected one's bead, its label over its name, its
/// jingle's chip, ▶, where it comes from, its set-back.
fn event_row<'a>(r: &EventRow) -> Element<'a, Message> {
    let k = r.k;
    let [bead, label] = lead(r.selected, r.label.clone(), LABEL);
    let label = column![
        label,
        text(r.event.clone())
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None),
    ]
    .width(LABEL);
    let plays = r.jingle.clone().unwrap_or_else(|| "silent".to_owned());
    let chip = mouse_area(choices::opener::<Message>(plays, text::Ellipsis::End))
        .on_press(act(ThemesAction::Pick(Pick::Jingle(r.event.clone()))))
        .interaction(iced::mouse::Interaction::Pointer);
    // Its id on the chip itself (a click on its middle opens it), the
    // column its own width.
    let chip = container(container(chip).id(jingle_id(k))).width(JINGLE);
    let mut hear = widgets::button::icon(Icon::Play).small().id(hear_id(k));
    if r.jingle.is_some() {
        hear = hear.on_press(act(ThemesAction::HearEvent(r.event.clone())));
    }
    let mut line = row![
        bead,
        label,
        chip,
        Element::from(hear),
        from(&r.from, r.broken.as_deref())
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    if r.resettable {
        line = line.push(Element::from(
            widgets::ghost("Set back")
                .small()
                .id(reset_id(k))
                .on_press(act(ThemesAction::SetEvent {
                    event: r.event.clone(),
                    jingle: None,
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
