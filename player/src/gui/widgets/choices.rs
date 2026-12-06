//! A value that opens a list, and the list under it
//! ([`crate::view::choices`]): the value on a chip of the muted clay with
//! `▾` ([`opener`]: pressed, it opens the list; it lifts under the
//! pointer), the entries as a card's rows, each its mark (the chosen one's
//! a lit LED), name and detail, taking a click ([`list`]), set in under
//! the value or floating over what is under it on a card of raised felt
//! ([`floating`]). The settings' device, karaoke
//! theme and data folder set in; the microphone on the Karaoke tab and the
//! Mixer tab floating over everything beside its value ([`dropdown`]); a
//! role's sound on the Themes tab. A list searched as it is typed
//! floats over its tab whole ([picker]): the Themes tab's, the Synth
//! tab's list of layers.

use iced::mouse::Cursor;
use iced::widget::{container, row, scrollable, text, Column, Space};
use iced::Rectangle;
use iced::{Alignment, Background, Color, Element, Fill, Length, Padding, Widget as _};

use super::felt::{plated, Felt};
use super::plate::{self, Clay};
use super::{badge, ghost, icon, item, led, search_well, Icon};
use crate::gui::look::{self, radius, size, space, Tone};
use crate::view::choices::{Entry, List, Mark};

/// `value` on a chip of the muted clay with `▾`, shortened at `ellipsis`
/// where it does not fit (a path at its start, a name at its end); it
/// lifts under the pointer.
pub fn opener<'a, Message: 'a>(
    value: impl Into<String>,
    ellipsis: text::Ellipsis,
) -> Element<'a, Message> {
    let value = row![
        text(value.into())
            .size(size::BODY)
            .font(look::font::label())
            .color(look::clay_ink())
            .wrapping(text::Wrapping::None)
            .ellipsis(ellipsis),
        text("▾")
            .size(size::CAPTION)
            .color(look::alpha(look::clay_ink(), 0.75)),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let chip = |bounds: Rectangle, cursor: Cursor| {
        let over = if cursor.is_over(bounds) { 1.0 } else { 0.0 };
        vec![Clay::new(bounds, radius::CONTROL, look::clay())
            .height(0.75)
            .hover(over)
            .glow(look::glow(0.12 * over))
            .piece()]
    };
    plated(value, chip)
        .center_y(look::height::CHIP + 4.0)
        .padding(Padding::from([0.0, space::M]))
        .into()
}

/// `content` (a list) floating over what is under it, as the command
/// palette does: a card of raised felt, stitched round, standing high
/// with a long shade under it.
pub fn floating<'a, Message: 'a>(content: Element<'a, Message>) -> Felt<'a, Element<'a, Message>> {
    plated(content, floating_card(1.0)).padding(space::S)
}

/// A card of raised felt floating over what is under it (the palette, a
/// list opened over a screen, the sync's panel), `shown` (0 to 1) of the
/// way in: stitched round, its shade long and soft.
pub fn floating_card(shown: f32) -> plate::Felt {
    plate::Felt::cut(radius::PANEL, look::raised())
        .stitch(look::stitch())
        .floating(shown)
}
/// `list`'s entries set in `indent` points (and a little more), each
/// sending what `on` makes of it when clicked, its widget's id `id` and
/// its index; what shows while it is listed or empty.
pub fn list<'a, Message: Clone + 'a>(
    list: &List,
    indent: f32,
    id: &str,
    on: impl Fn(&Entry) -> Message,
) -> Element<'a, Message> {
    let mut all = Column::new().spacing(2.0).padding(Padding {
        left: indent + space::L,
        top: 2.0,
        ..Padding::ZERO
    });
    for e in &list.entries {
        all = all.push(entry(e, format!("{id}-{}", e.index), on(e)));
    }
    if let Some(note) = &list.note {
        all = all.push(
            container(
                text(note.clone())
                    .size(size::LABEL)
                    .font(look::font::body())
                    .color(look::dim_ink()),
            )
            .padding(Padding::from([space::S, space::M]))
            .boxed(),
        );
    }
    all.boxed()
}

/// `anchor` (an [`opener`]) and `list` (while open) floating over
/// everything beside it on a card of raised felt ([`floating`]), at least
/// `min_width` wide, scrolled where it does not all fit (its scrollable
/// `<id>-list`, its entries `<id>-<index>`), the entry the keys are on
/// kept in view; each sends what `on` makes of it.
pub fn dropdown<'a, Message: Clone + 'a>(
    anchor: impl Into<Element<'a, Message>>,
    list: Option<&List>,
    min_width: f32,
    id: &str,
    on: impl Fn(&Entry) -> Message,
) -> Element<'a, Message> {
    let open = list.map(|l| {
        let entries = scrollable(self::list(l, -space::L, id, on))
            .id(format!("{id}-list"))
            .height(Length::Shrink);
        floating(entries.boxed()).boxed()
    });
    let keep = list
        .and_then(|l| l.entries.iter().find(|e| e.selected))
        .map(|e| iced::widget::Id::from(format!("{id}-{}", e.index)));
    super::dropdown::dropdown(anchor, open, min_width, keep)
}

/// An entry of a list: its mark, name and detail, sending `press`.
fn entry<'a, Message: Clone + 'a>(e: &Entry, id: String, press: Message) -> Element<'a, Message> {
    let mark: Element<'a, Message> = match e.mark {
        Mark::Chosen => led(10.0, look::GOOD, 1.0),
        Mark::Other => badge(Space::new(), 9.0, Color::TRANSPARENT, look::faint_ink()).boxed(),
        Mark::Here => icon(Icon::Check).size(14.0).color(Tone::Good).boxed(),
        Mark::Up => text("↑").size(size::BODY).style(Tone::Dim.text()).boxed(),
        Mark::Folder => text("▸")
            .size(size::BODY)
            .style(Tone::Folder.text())
            .boxed(),
    };
    let name_color = match e.mark {
        Mark::Folder => Tone::Folder,
        Mark::Up => Tone::Dim,
        _ => Tone::Ink,
    };
    let mut line = row![
        container(mark).center_x(16.0),
        text(e.name.clone())
            .size(size::BODY)
            .font(if e.selected {
                look::font::label()
            } else {
                look::font::body()
            })
            .style(name_color.text())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    if !e.detail.is_empty() {
        line = line.push(
            text(e.detail.clone())
                .size(size::CAPTION)
                .font(look::font::numbers())
                .style(Tone::Faint.text())
                .wrapping(text::Wrapping::None)
                .ellipsis(text::Ellipsis::End)
                .boxed(),
        );
    }
    item(line.boxed())
        .padding(Padding::from([6.0, space::M]))
        .selected(e.selected)
        .id(id)
        .on_press(press)
        .boxed()
}

/// The ids of a [`picker`]'s parts: its scrollable, its entries' prefix
/// (`<pick>-<k>`), its Close.
#[derive(Clone, Copy, Debug)]
pub struct PickerIds {
    /// The scrollable of its entries.
    pub list: &'static str,
    /// The prefix of its entries' ids.
    pub pick: &'static str,
    /// Its Close.
    pub close: &'static str,
}

/// A list searched as it is typed, floating on a card of raised felt
/// ([`floating`]), `height` points high at most: what it chooses (`title`)
/// and Close (`on_close`), the search in a well (the keys type it, its
/// caret after it), then what it finds (`list`), each sending what
/// `on_choose` makes of it, scrolled.
pub fn picker<'a, Message: Clone + 'a>(
    title: String,
    search: &str,
    list: &List,
    ids: PickerIds,
    on_choose: impl Fn(&Entry) -> Message,
    on_close: Message,
    height: f32,
) -> Element<'a, Message> {
    let entries = self::list(list, 0.0, ids.pick, on_choose);
    let head = row![
        text(title)
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::dim_ink())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .width(Fill),
        Element::from(ghost("Close").small().id(ids.close).on_press(on_close)),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .padding(Padding::from([0.0, space::M]));
    let body = Column::<Element<'a, Message>>::new()
        .push(head.boxed())
        .push(search_field(search))
        .push(
            scrollable(entries)
                .id(ids.list)
                .height(Length::Fill)
                .boxed(),
        )
        .spacing(space::XS)
        .height(height);
    floating(body.boxed()).boxed()
}

/// A picker's search in a well ringed in the accent: what is typed, the
/// caret after it; nothing typed, the caret and what typing does.
fn search_field<'a, Message: 'a>(typed: &str) -> Element<'a, Message> {
    let caret = container(Space::new())
        .width(2.0)
        .height(size::BODY + 4.0)
        .style(|_| container::Style {
            background: Some(Background::Color(look::accent())),
            ..container::Style::default()
        });
    let glass = icon(Icon::Search).size(14.0).color(look::accent());
    let words = if typed.is_empty() {
        let hint = text("type to search")
            .size(size::LABEL)
            .color(look::faint_ink());
        row![glass, caret, hint]
    } else {
        let typed = text(typed.to_owned()).size(size::BODY).color(look::ink());
        // The caret right after the last letter, not spaced like the icon.
        row![
            glass,
            row![typed, caret].spacing(2.0).align_y(Alignment::Center)
        ]
    };
    let words = words.spacing(space::S).align_y(Alignment::Center);
    container(
        search_well(words, true)
            .width(Fill)
            .center_y(super::field::HEIGHT)
            .padding(Padding::from([0.0, space::M])),
    )
    .padding(Padding::from([0.0, space::M]))
    .boxed()
}
