//! The Synth tab's list a layer is chosen from, floating over the patch's
//! right: the lists' own picker ([`choices::picker`]), a new layer first,
//! a swap's layer shown lit.

use iced::Element;

use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::widgets::choices::{self, PickerIds};
use crate::gui::window::Message;
use crate::view::synth::LayerPicker;

/// The id of the list's scrollable.
pub const LIST: &str = "synth-picker";
/// The id prefix of its entries (`synth-pick-<k>`).
pub const PICK: &str = "synth-pick";
/// The id of its Close.
pub const CLOSE: &str = "synth-picker-close";

/// The id of the list's entry `k`.
pub fn pick_id(k: usize) -> String {
    format!("{PICK}-{k}")
}

fn act(a: SynthAction) -> Message {
    Message::Act(Action::Synth(a))
}

/// The list `p`, `height` points high at most.
pub fn view<'a>(p: &LayerPicker, height: f32) -> Element<'a, Message> {
    let ids = PickerIds {
        list: LIST,
        pick: PICK,
        close: CLOSE,
    };
    let choose = |e: &crate::view::choices::Entry| match p.choices.get(e.index) {
        Some(c) => act(SynthAction::LayerChoose(c.clone())),
        None => act(SynthAction::LayerClose),
    };
    choices::picker(
        p.title.clone(),
        &p.search,
        &p.list,
        ids,
        choose,
        act(SynthAction::LayerClose),
        height,
    )
}
