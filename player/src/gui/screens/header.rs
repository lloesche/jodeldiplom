//! A library tab's header (the Synth tab's, the Sequencer tab's:
//! [`crate::core::header`]): the item selected (the tab's own title) and
//! its actions (New, Save, Save as, As built, Undo edits, Rename, Delete),
//! each faded where it does nothing to this item; while a name is written
//! or a removal confirmed, the prompt in their place: the name in a well as
//! it is typed and why the library would refuse it, or what the removal
//! takes, with its answer and Cancel.

use iced::widget::{container, row, text, Space};
use iced::{Alignment, Background, Element, Fill, Length, Padding, Widget as _};

use crate::core::header::{Ask, Can};
use crate::core::keymap::{self, Context, Op};
use crate::gui::look::{self, height, size, space};
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::view::header::PromptView;

/// What a header's button asks of its tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// An action: done, or its prompt opened.
    Ask(Ask),
    /// The prompt's answer.
    Confirm,
    /// The prompt closed.
    Cancel,
}

/// A tab's header: its ids' prefix (`synth`), what it can do, its prompt,
/// where its keys are said (the tab's, the prompt's), the key of each
/// action, what a press says.
pub struct Bar<'v> {
    /// Its ids' prefix.
    pub id: &'static str,
    /// What it can do.
    pub can: Can,
    /// The prompt, while open.
    pub prompt: Option<&'v PromptView>,
    /// The tab's keys' context.
    pub keys: Context,
    /// The prompt's keys' context.
    pub prompt_keys: Context,
    /// The key's operation of each action.
    pub op: fn(Ask) -> Op,
    /// What a press says.
    pub press: fn(Press) -> Message,
}

/// The id of a header's action's button on the tab of ids `prefix`, by
/// its name in lower case (`synth-save-as`).
pub fn action_id(prefix: &str, name: &str) -> String {
    format!("{prefix}-{}", name.to_lowercase().replace(' ', "-"))
}

/// The id of the prompt's answer on the tab of ids `prefix`.
pub fn prompt_ok_id(prefix: &str) -> String {
    format!("{prefix}-prompt-ok")
}

/// The id of the prompt's Cancel on the tab of ids `prefix`.
pub fn prompt_cancel_id(prefix: &str) -> String {
    format!("{prefix}-prompt-cancel")
}

/// The header: the prompt while it is open, else `title` and the actions.
pub fn view<'a>(bar: &Bar<'_>, title: Element<'a, Message>) -> Element<'a, Message> {
    let line = match bar.prompt {
        Some(p) => prompt(bar, p),
        None => row![title, Space::new().width(Fill), actions(bar)]
            .spacing(space::L)
            .align_y(Alignment::Center)
            .boxed(),
    };
    container(line)
        .height(height::CONTROL + space::S)
        .align_y(Alignment::Center)
        .boxed()
}

/// One action's button: its title with its key (the keymap's), pressed
/// where it does something to the item; Save the primary one.
fn action<'a>(bar: &Bar<'_>, ask: Ask) -> Element<'a, Message> {
    let title = ask.title();
    let button = if ask == Ask::Save {
        widgets::primary(title)
    } else {
        widgets::secondary(title)
    };
    let key = keymap::hint(bar.keys, (bar.op)(ask));
    let id = action_id(bar.id, title.trim_end_matches('…'));
    let mut button = button.small().key(key).id(id);
    if bar.can.does(ask) {
        button = button.on_press((bar.press)(Press::Ask(ask)));
    }
    button.into()
}

/// The actions, each faded where it does nothing to the item selected.
fn actions<'a>(bar: &Bar<'_>) -> Element<'a, Message> {
    (Ask::ALL.into_iter())
        .fold(row![].spacing(space::S), |r, ask| r.push(action(bar, ask)))
        .align_y(Alignment::Center)
        .boxed()
}

/// The prompt: what it asks with the name typed (the caret after it) and
/// why the library would refuse it, or what the removal takes; its answer
/// (faded while the name would be refused) and Cancel.
fn prompt<'a>(bar: &Bar<'_>, p: &PromptView) -> Element<'a, Message> {
    let middle = if p.ask.names() {
        name_field(p)
    } else {
        text(p.question())
            .size(size::BODY)
            .color(look::ink())
            .boxed()
    };
    let why: Element<'a, Message> = match &p.problem {
        Some(why) => text(why.clone())
            .size(size::LABEL)
            .color(look::FAIL)
            .wrapping(text::Wrapping::WordOrGlyph)
            .boxed(),
        None => text("enter: do it · esc: leave it")
            .size(size::CAPTION)
            .color(look::faint_ink())
            .boxed(),
    };
    let key = |op| keymap::hint(bar.prompt_keys, op);
    let mut ok = (widgets::primary(p.ask.answer()).small())
        .key(key(Op::Accept))
        .id(prompt_ok_id(bar.id));
    if p.problem.is_none() {
        ok = ok.on_press((bar.press)(Press::Confirm));
    }
    let cancel = widgets::ghost("Cancel")
        .small()
        .key(key(Op::Back))
        .id(prompt_cancel_id(bar.id))
        .on_press((bar.press)(Press::Cancel));
    row![
        middle,
        container(why).width(Fill),
        Element::from(cancel),
        Element::from(ok),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}

/// The name as it is typed, in a well ringed in the accent, the caret
/// after it; what it names before it.
fn name_field<'a>(p: &PromptView) -> Element<'a, Message> {
    let caret = container(Space::new())
        .width(2.0)
        .height(size::BODY + 4.0)
        .style(|_| container::Style {
            background: Some(Background::Color(look::accent())),
            ..container::Style::default()
        });
    let typed = row![
        text(p.text.clone()).size(size::BODY).color(look::ink()),
        caret
    ]
    .spacing(2.0)
    .align_y(Alignment::Center);
    let well = widgets::search_well(typed, true)
        .width(Length::Fixed(300.0))
        .center_y(widgets::field::HEIGHT)
        .padding(Padding::from([0.0, space::M]));
    row![text(p.question()).size(size::BODY).color(look::ink()), well]
        .spacing(space::S)
        .align_y(Alignment::Center)
        .boxed()
}
