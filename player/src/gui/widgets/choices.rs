//! A value that opens a list, and the list under it
//! ([`crate::view::choices`]): the value on a chip of the muted clay with
//! `▾` ([`opener`]: pressed, it opens the list; it lifts under the
//! pointer), the entries as a card's rows, each its mark (the chosen one's
//! a lit LED), name and detail, taking a click ([`list`]), set in under
//! the value or floating over what is under it on a card of raised felt
//! ([`floating`]). The settings' device, karaoke
//! theme and data folder, the microphone on the Karaoke tab and the Mixer
//! tab, the theme compared on the Synth tab.

use iced::widget::{container, row, text, Column, Space};
use iced::{Alignment, Color, Element, Padding, Widget as _};

use super::felt::{plated, Felt};
use super::plate::{self, Clay};
use super::{badge, icon, item, led, Icon};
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
    plated(value, |bounds, cursor| {
        let over = if cursor.is_over(bounds) { 1.0 } else { 0.0 };
        vec![Clay::new(bounds, radius::CONTROL, look::clay())
            .height(0.75)
            .hover(over)
            .glow(look::glow(0.12 * over))
            .piece()]
    })
    .center_y(look::height::CHIP + 4.0)
    .padding(Padding::from([0.0, space::M]))
    .into()
}

/// `content` (a list) floating over what is under it, as the command
/// palette does: a card of raised felt, stitched round, standing high
/// with a long shade under it.
pub fn floating<'a, Message: 'a>(content: Element<'a, Message>) -> Felt<'a, Element<'a, Message>> {
    plated(content, |bounds, _| vec![floating_card(bounds)]).padding(space::S)
}

/// A card of raised felt over `bounds` floating over what is under it
/// (the palette, a list opened over a screen): stitched round, its shade
/// long and soft.
pub fn floating_card(bounds: iced::Rectangle) -> plate::Piece {
    let mut card = plate::Felt::new(bounds, radius::PANEL, look::raised())
        .height(1.0)
        .stitch(look::stitch())
        .piece();
    card.shade = look::shade(0.7);
    card.blur = 14.0;
    card.drop = 8.0;
    card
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
