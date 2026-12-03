//! The Synth tab's header: the sound selected (its name, a layered one, an
//! edited built-in one or the user's own marked, edits not saved marked)
//! and its actions (New, Save, Save as, As built, Undo edits, Rename,
//! Delete), each faded where it does nothing to this sound; while a name
//! is written or a removal confirmed, the prompt in their place: the name
//! in a well as it is typed and why the library would refuse it, or what
//! the removal takes, with its answer and Cancel.

use iced::widget::{container, row, text, Space};
use iced::{Alignment, Background, Element, Fill, Length, Padding, Widget as _};

use crate::core::synth_tab::{Ask, SynthAction};
use crate::core::Action;
use crate::gui::look::{self, height, size, space, Tone};
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::sounds::{Kind, Origin};
use crate::view::synth::{origin_said, PromptView, SynthView};

/// The id of the prompt's answer.
pub const PROMPT_OK: &str = "synth-prompt-ok";
/// The id of the prompt's Cancel.
pub const PROMPT_CANCEL: &str = "synth-prompt-cancel";

/// The id of a header's action's button, by its name in lower case
/// (`synth-save-as`).
pub fn action_id(name: &str) -> String {
    format!("synth-{}", name.to_lowercase().replace(' ', "-"))
}

/// The header: the prompt while it is open, else the sound and its
/// actions.
pub fn view<'a>(m: &SynthView) -> Element<'a, Message> {
    let line = match &m.prompt {
        Some(p) => prompt(p),
        None => row![title(m), Space::new().width(Fill), actions(m)]
            .spacing(space::L)
            .align_y(Alignment::Center)
            .boxed(),
    };
    container(line)
        .height(height::CONTROL + space::S)
        .align_y(Alignment::Center)
        .boxed()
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

/// One action's button: `label` with its `key`, pressed `then` where it
/// does something.
fn action<'a>(
    label: &'static str,
    key: &'static str,
    primary: bool,
    then: Option<SynthAction>,
) -> Element<'a, Message> {
    let button = if primary {
        widgets::primary(label)
    } else {
        widgets::secondary(label)
    };
    let mut button = (button.small().key(key)).id(action_id(label.trim_end_matches('…')));
    if let Some(a) = then {
        button = button.on_press(Message::Act(Action::Synth(a)));
    }
    button.into()
}

/// The actions, each faded where it does nothing to the sound selected.
fn actions<'a>(m: &SynthView) -> Element<'a, Message> {
    let c = m.can;
    let when = |on: bool, a: SynthAction| on.then_some(a);
    row![
        action("New", "N", false, Some(SynthAction::Ask(Ask::New))),
        action("Save", "K", true, when(c.save, SynthAction::Save)),
        action(
            "Save as…",
            "A",
            false,
            when(c.save_as, SynthAction::Ask(Ask::SaveAs))
        ),
        action(
            "As built",
            "del",
            false,
            when(c.as_built, SynthAction::Ask(Ask::AsBuilt))
        ),
        action("Undo edits", "U", false, when(c.undo, SynthAction::Undo)),
        action(
            "Rename",
            "R",
            false,
            when(c.own, SynthAction::Ask(Ask::Rename))
        ),
        action(
            "Delete",
            "del",
            false,
            when(c.own, SynthAction::Ask(Ask::Delete))
        ),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .boxed()
}

/// The prompt: what it asks with the name typed (the caret after it) and why
/// the library would refuse it, or what the removal takes; its answer
/// (faded while the name would be refused) and Cancel.
fn prompt<'a>(p: &PromptView) -> Element<'a, Message> {
    let (middle, answer): (Element<'a, Message>, &'static str) = match p.ask {
        Ask::Delete => (
            said(format!("Delete {}? It cannot be undone.", p.sound)),
            "Delete",
        ),
        Ask::AsBuilt => (
            said(format!(
                "Set {} back as built? Your saved changes to it go.",
                p.sound
            )),
            "Set back",
        ),
        ask => (
            name_field(p),
            match ask {
                Ask::Rename => "Rename",
                Ask::New => "Make it",
                _ => "Save",
            },
        ),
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
    let mut ok = widgets::primary(answer).small().key("enter").id(PROMPT_OK);
    if p.problem.is_none() {
        ok = ok.on_press(Message::Act(Action::Synth(SynthAction::Confirm)));
    }
    let cancel = widgets::ghost("Cancel")
        .small()
        .key("esc")
        .id(PROMPT_CANCEL)
        .on_press(Message::Act(Action::Synth(SynthAction::Cancel)));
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

/// A question said plainly.
fn said<'a>(words: String) -> Element<'a, Message> {
    text(words).size(size::BODY).color(look::ink()).boxed()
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
    let of = match p.ask {
        Ask::New => "A new sound named".to_owned(),
        Ask::Rename => format!("Rename {} to", p.sound),
        _ => format!("Save {} as", p.sound),
    };
    row![text(of).size(size::BODY).color(look::ink()), well]
        .spacing(space::S)
        .align_y(Alignment::Center)
        .boxed()
}
