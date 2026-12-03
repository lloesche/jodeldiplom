//! The Synth tab's header ([`crate::gui::screens::header`]): the instrument
//! selected (its name, a layered one, an edited built-in one or the user's
//! own marked, edits not saved marked) and its actions, or the prompt in
//! their place.

use iced::Element;

use crate::core::header::Desk;
use crate::core::keymap::Context;
use crate::core::synth_tab::{InstrumentLibrary, SynthAction};
use crate::core::Action;
use crate::gui::screens::header::{self, Bar, Press};
use crate::gui::window::Message;
use crate::instruments::Kind;
use crate::view::synth::SynthView;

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

/// The header: the prompt while it is open, else the instrument and its
/// actions.
pub fn view<'a>(m: &SynthView) -> Element<'a, Message> {
    let bar = Bar {
        id: ID,
        can: m.can,
        prompt: m.prompt.as_ref(),
        keys: Context::Synth,
        prompt_keys: Context::SynthName,
        op: InstrumentLibrary::op,
        press,
    };
    header::view(&bar, title(m))
}

/// The instrument's name, and its marks (a layered one's too).
fn title<'a>(m: &SynthView) -> Element<'a, Message> {
    let item = (m.instrument.as_ref()).map(|s| (s.name.as_str(), s.origin, s.unsaved));
    let layered = m
        .instrument
        .as_ref()
        .is_some_and(|s| s.kind == Kind::Layered);
    let extra: &[&'static str] = if layered { &["layered"] } else { &[] };
    let none = m
        .waiting
        .clone()
        .unwrap_or_else(|| "No instrument".to_owned());
    header::title(item, extra, none)
}
