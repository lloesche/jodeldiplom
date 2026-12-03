//! The Synth tab's header ([`crate::gui::screens::header`]): the sound
//! selected (its name, a layered one, an edited built-in one or the user's
//! own marked, edits not saved marked) and its actions, or the prompt in
//! their place.

use iced::widget::row;
use iced::{Alignment, Element, Widget as _};

use crate::core::keymap::Context;
use crate::core::synth_tab::{self, SynthAction};
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::screens::header::{self, Bar, Press};
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::instruments::Kind;
use crate::library::Origin;
use crate::view::synth::{origin_said, SynthView};

/// The prefix of the header's ids.
const ID: &str = "synth";
/// The id of the prompt's answer.
pub const PROMPT_OK: &str = "synth-prompt-ok";
/// The id of the prompt's Cancel.
pub const PROMPT_CANCEL: &str = "synth-prompt-cancel";

/// The id of a header's action's button, by its name in lower case
/// (`synth-save-as`).
pub fn action_id(name: &str) -> String {
    header::action_id(ID, name)
}

/// What a press on the header says.
fn press(p: Press) -> Message {
    Message::Act(Action::Synth(match p {
        Press::Ask(ask) => SynthAction::Ask(ask),
        Press::Confirm => SynthAction::Confirm,
        Press::Cancel => SynthAction::Cancel,
    }))
}

/// The header: the prompt while it is open, else the sound and its
/// actions.
pub fn view<'a>(m: &SynthView) -> Element<'a, Message> {
    let bar = Bar {
        id: ID,
        can: m.can,
        prompt: m.prompt.as_ref(),
        keys: Context::Synth,
        prompt_keys: Context::SynthName,
        op: synth_tab::op,
        press,
    };
    header::view(&bar, title(m))
}

/// The sound's name, and its marks.
fn title<'a>(m: &SynthView) -> Element<'a, Message> {
    let Some(s) = &m.sound else {
        let said = m.waiting.clone().unwrap_or_else(|| "No sound".to_owned());
        return widgets::title(said, size::TITLE, look::dim_ink());
    };
    let mut marks = row![].spacing(space::XS).align_y(Alignment::Center);
    if s.kind == Kind::Layered {
        marks = marks.push(widgets::tag("layered", Tone::Faint));
    }
    match (origin_said(s.origin), s.origin) {
        (Some(said), Origin::Own) => marks = marks.push(widgets::tag(said, Tone::Good)),
        (Some(said), _) => marks = marks.push(widgets::tag(said, Tone::Accent)),
        (None, _) => marks = marks.push(widgets::tag("built in", Tone::Faint)),
    }
    if s.unsaved {
        marks = marks.push(widgets::lit_tag("unsaved edits", look::accent()));
    }
    row![
        widgets::title(s.name.clone(), size::TITLE, look::ink()),
        marks
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}
