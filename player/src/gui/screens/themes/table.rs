//! A row of the Themes tab's tables, one for both ([`TableRow`]): the
//! selected one's bead, its name, a swap's arrow (an event's place of it
//! left empty, so both tables' columns line up), its value on a chip of
//! the muted clay that opens its list, ▶, its set-back right after it (its
//! column kept where there is none, so the rows line up), and where its
//! value comes from in faint words (a broken one's fallback in the
//! accent's); the headings over a group of rows, and the panel they are
//! scrolled in. Every part has its id ([`id`]).

use iced::widget::{container, mouse_area, row, scrollable, text, Column, Space};
use iced::{Alignment, Element, Fill, Length, Padding, Widget as _};

use crate::core::themes_tab::Section;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets::{self, choices, Icon};
use crate::gui::window::Message;

/// A row's height, in points: a chip's and a little.
pub const ROW: f32 = 46.0;
/// The name's column.
const NAME: f32 = 150.0;
/// The arrow's column (a swap's; an event's empty).
const ARROW: f32 = 16.0;
/// The chip's column.
const CHIP: f32 = 210.0;
/// The set-back's column.
const RESET: f32 = 92.0;

/// A part of a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The row itself.
    Row,
    /// Its chip (it opens the list).
    Chip,
    /// Its ▶.
    Hear,
    /// Its set-back.
    Reset,
}

/// The id of `part` of row `k` of the table `table` (`event-hear-3`).
pub fn id(table: Section, part: Part, k: usize) -> String {
    let table = match table {
        Section::Events => "event",
        Section::Swaps => "swap",
    };
    match part {
        Part::Row => format!("{table}-{k}"),
        Part::Chip => format!("{table}-chip-{k}"),
        Part::Hear => format!("{table}-hear-{k}"),
        Part::Reset => format!("{table}-reset-{k}"),
    }
}

/// A row as a table has it.
pub struct TableRow<'a> {
    /// Its table.
    pub table: Section,
    /// Its place in it.
    pub k: usize,
    /// Whether it is the one selected.
    pub selected: bool,
    /// Its name, as its table writes it ([`name`]).
    pub name: Element<'a, Message>,
    /// Whether an arrow leads from the name to the value (a swap's).
    pub arrow: bool,
    /// Its value, on the chip.
    pub value: String,
    /// What a press on the chip sends.
    pub pick: Message,
    /// What ▶ sends (none: it plays nothing, ▶ faded).
    pub hear: Option<Message>,
    /// Its set-back's title and what it sends, where it has one.
    pub reset: Option<(&'static str, Message)>,
    /// Where its value comes from, said.
    pub from: String,
    /// What went wrong with its lines, said.
    pub broken: Option<String>,
}

/// The row: its parts in their columns.
pub fn view<'a>(r: TableRow<'a>) -> Element<'a, Message> {
    let (table, k) = (r.table, r.k);
    let name = container(r.name).width(NAME);
    let arrow = container(if r.arrow {
        text("→").size(size::BODY).color(look::faint_ink()).boxed()
    } else {
        Space::new().boxed()
    })
    .width(ARROW);
    let chip = mouse_area(choices::opener::<Message>(r.value, text::Ellipsis::End))
        .on_press(r.pick)
        .interaction(iced::mouse::Interaction::Pointer);
    // Its id on the chip itself (a click on its middle opens it), the
    // column its own width.
    let chip = container(container(chip).id(id(table, Part::Chip, k))).width(CHIP);
    let mut hear = widgets::button::icon(Icon::Play)
        .small()
        .id(id(table, Part::Hear, k));
    if let Some(message) = r.hear {
        hear = hear.on_press(message);
    }
    let reset: Element<'a, Message> = match r.reset {
        Some((title, message)) => widgets::ghost(title)
            .small()
            .id(id(table, Part::Reset, k))
            .on_press(message)
            .into(),
        None => Space::new().boxed(),
    };
    let line = row![
        bead(r.selected),
        name,
        arrow,
        chip,
        Element::from(hear),
        container(reset).width(RESET),
        from(&r.from, r.broken.as_deref()),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    container(line.padding(Padding::from([0.0, space::M])))
        .id(id(table, Part::Row, k))
        .height(ROW)
        .center_y(ROW)
        .width(Fill)
        .boxed()
}

/// The selected row's bead (another's: its room).
pub fn bead<'a>(selected: bool) -> Element<'a, Message> {
    if selected {
        widgets::led(8.0, look::accent(), 1.0)
    } else {
        Space::new().width(8.0).boxed()
    }
}

/// A row's name, the selected one's in the label's font, shortened where
/// it does not fit `width`.
pub fn name<'a>(selected: bool, name: String, width: impl Into<Length>) -> Element<'a, Message> {
    text(name)
        .size(size::BODY)
        .font(if selected {
            look::font::label()
        } else {
            look::font::body()
        })
        .style(if selected { Tone::Ink } else { Tone::Dim }.text())
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .width(width)
        .boxed()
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
pub fn heading<'a>(said: String, first: bool) -> Element<'a, Message> {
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

/// `rows` scrolled in a panel, the scrollable's id `id`.
pub fn panel<'a>(rows: Column<Element<'a, Message>>, id: &'static str) -> Element<'a, Message> {
    widgets::panel(
        scrollable(rows.padding(Padding::from([space::XS, 0.0])))
            .id(id)
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill)
    .boxed()
}
