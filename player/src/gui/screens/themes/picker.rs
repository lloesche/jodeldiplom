//! The Themes tab's list open, floating over the table's right: the lists'
//! own picker ([`choices::picker`]), each entry choosing itself.

use iced::Element;

use super::act;
use crate::core::themes_tab::ThemesAction;
use crate::gui::widgets::choices::{self, PickerIds};
use crate::gui::window::Message;
use crate::view::themes::Picker;

/// The id of the list's scrollable.
pub const LIST: &str = "themes-picker";
/// The id prefix of its entries (`themes-pick-<k>`).
pub const PICK: &str = "themes-pick";
/// The id of its Close.
pub const CLOSE: &str = "themes-picker-close";

/// The id of the list's entry `k`.
pub fn pick_id(k: usize) -> String {
    format!("{PICK}-{k}")
}

/// The list `p`, `height` points high at most.
pub fn view<'a>(p: &Picker, height: f32) -> Element<'a, Message> {
    let ids = PickerIds {
        list: LIST,
        pick: PICK,
        close: CLOSE,
    };
    choices::picker(
        p.title.clone(),
        &p.search,
        &p.list,
        ids,
        |e| act(ThemesAction::Choose(e.name.clone())),
        act(ThemesAction::Close),
        height,
    )
}
