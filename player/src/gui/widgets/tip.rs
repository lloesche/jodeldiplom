//! A tip: a few words, or anything small, on a card beside what the
//! pointer rests on, shown while it is there (iced's tooltip, in the look
//! of [`super::card`]).

use iced::widget::{text, tooltip};
use iced::{Element, Length, Padding, Widget as _};

use crate::gui::look::{self, size, space};

/// The width of a tip of more than [`LINE`] characters: its words wrap.
const WIDEST: f32 = 360.0;
/// The most characters a tip says on one line, as wide as they are.
const LINE: usize = 48;

/// `content` saying `said` on a card under it while the pointer is over it
/// (kept in the window where there is no room below).
pub fn tip<'a, M: 'a>(content: impl Into<Element<'a, M>>, said: String) -> Element<'a, M> {
    tip_with(content, words(said))
}

/// `said` as a tip says it: wrapped past [`LINE`] characters.
pub fn words<'a, M: 'a>(said: String) -> Element<'a, M> {
    let width = if said.chars().count() > LINE {
        Length::Fixed(WIDEST)
    } else {
        Length::Shrink
    };
    text(said)
        .size(size::LABEL)
        .font(look::font::body())
        .color(look::ink())
        .width(width)
        .boxed()
}

/// `content` showing `shown` on a card under it while the pointer is over
/// it (kept in the window where there is no room below).
pub fn tip_with<'a, M: 'a>(
    content: impl Into<Element<'a, M>>,
    shown: Element<'a, M>,
) -> Element<'a, M> {
    let card = super::card(shown).padding(Padding::from([space::S, space::M]));
    tooltip(content.into(), Element::from(card))
        .position(tooltip::Position::Bottom)
        .gap(space::XS)
        .snap_within_viewport(true)
        .into()
}
