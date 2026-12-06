//! A library tab's header (the Synth tab's, the Sequencer tab's:
//! [`crate::core::header`]): the item selected (the tab's own title) and
//! its actions (New, Save, Save as, As built, Discard edits, Rename, Delete),
//! each faded where it does nothing to this item; while a name is written
//! or a removal confirmed, the prompt in their place: the name in a well as
//! it is typed and why the library would refuse it, or what the removal
//! takes, with its answer and Cancel.

use iced::widget::{container, mouse_area, row, text, Row, Space};
use iced::{Alignment, Background, Element, Fill, Length, Padding, Widget as _};

use crate::core::header::{Ask, Can};
use crate::core::keymap::{self, Context, Op};
use crate::gui::look::{self, height, size, space, Tone};
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::library::Origin;
use crate::view::header::{origin_said, PromptView};

/// What a header's button asks of its tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// An action: done, or its prompt opened.
    Ask(Ask),
    /// The prompt's answer.
    Confirm,
    /// The prompt's other answer, where it has one (Save asked first).
    Other,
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

/// The id of the prompt's other answer on the tab of ids `prefix`.
pub fn prompt_other_id(prefix: &str) -> String {
    format!("{prefix}-prompt-other")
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
/// why the library would refuse it, what the removal takes, or what a
/// save would update; its answer (faded while the name would be refused),
/// a save's other answer, and Cancel.
fn prompt<'a>(bar: &Bar<'_>, p: &PromptView) -> Element<'a, Message> {
    let middle = if p.ask.names() {
        name_field(p)
    } else if p.other().is_some() {
        // A save's question names what it would update: it takes the
        // room, wrapped, a size down; made to fit three lines (its lists
        // capped: `core::synth_tab::sync`), clipped to the header past them.
        let question = text(p.question())
            .size(size::LABEL)
            .color(look::ink())
            .width(Fill)
            .wrapping(text::Wrapping::WordOrGlyph);
        container(question)
            .width(Fill)
            .height(Fill)
            .align_y(Alignment::Center)
            .clip(true)
            .boxed()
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
    let mut ok = (widgets::primary(p.answer()).small())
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
    let mut line = Row::<Element<'a, Message>>::new().push(middle);
    if p.other().is_none() {
        line = line.push(container(why).width(Fill).boxed());
    }
    line = line.push(Element::from(cancel));
    if let Some(other) = p.other() {
        let other = widgets::secondary(other)
            .small()
            .key(key(Op::AcceptOther))
            .id(prompt_other_id(bar.id))
            .on_press((bar.press)(Press::Other));
        line = line.push(Element::from(other));
    }
    line.push(Element::from(ok))
        .spacing(space::M)
        .align_y(Alignment::Center)
        .boxed()
}

/// The item selected as a header's title: its name and its marks (`extra`
/// first, such as "layered"; then where it comes from: built in, edited,
/// yours; then edits not saved); none selected: `none` dimmed (the name
/// being written, or "No instrument").
pub fn title<'a>(
    item: Option<(&str, Origin, bool)>,
    extra: &[&'static str],
    none: String,
) -> Element<'a, Message> {
    let Some((name, origin, unsaved)) = item else {
        return widgets::title(none, size::TITLE, look::dim_ink());
    };
    let mut marks = row![].spacing(space::XS).align_y(Alignment::Center);
    for said in extra {
        marks = marks.push(widgets::tag(*said, Tone::Faint));
    }
    marks = marks.push(match (origin_said(origin), origin) {
        (Some(said), Origin::Own) => widgets::tag(said, Tone::Good),
        (Some(said), _) => widgets::tag(said, Tone::Accent),
        (None, _) => widgets::tag("built in", Tone::Faint),
    });
    if unsaved {
        marks = marks.push(widgets::lit_tag("unsaved edits", look::accent()));
    }
    row![
        widgets::title(name.to_owned(), size::TITLE, look::ink()),
        marks
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}

/// A library's list's search as a field (its id `id`): what is typed (the
/// caret while it is; nothing typed: `placeholder`), how many of the
/// library's `total` items it lists (`shown`); a click sends `press`.
pub fn search_field<'a>(
    id: &'static str,
    placeholder: &'static str,
    (typed, editing): (String, bool),
    (shown, total): (usize, usize),
    press: Message,
) -> Element<'a, Message> {
    let said = if typed.is_empty() && !editing {
        text(placeholder).size(size::LABEL).color(look::faint_ink())
    } else {
        text(typed).size(size::BODY).color(look::ink())
    };
    let said = said
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End);
    // The caret sits right after the last letter, as in the name field: it
    // is the typed text's own, not spaced like the icon.
    let mut typed = row![said].spacing(2.0).align_y(Alignment::Center);
    if editing {
        typed = typed.push(caret());
    }
    let words = row![
        widgets::icon(widgets::Icon::Search)
            .size(14.0)
            .color(look::accent()),
        typed,
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    // What is typed takes the room the count leaves, cut where it ends.
    let field = row![
        container(words).width(Fill).clip(true),
        text(format!("{shown} of {total}"))
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center);
    let well: Element<'a, Message> = widgets::search_well(field, editing)
        .width(Fill)
        .center_y(widgets::field::HEIGHT)
        .padding(Padding::from([0.0, space::M]))
        .into();
    mouse_area(container(well).id(id))
        .on_press(press)
        .interaction(iced::mouse::Interaction::Text)
        .boxed()
}

/// The caret after what is typed.
fn caret<'a>() -> Element<'a, Message> {
    container(Space::new())
        .width(2.0)
        .height(size::BODY + 4.0)
        .style(|_| container::Style {
            background: Some(Background::Color(look::accent())),
            ..container::Style::default()
        })
        .boxed()
}

/// The name as it is typed, in a well ringed in the accent, the caret
/// after it; what it names before it.
fn name_field<'a>(p: &PromptView) -> Element<'a, Message> {
    let typed = row![
        text(p.text.clone()).size(size::BODY).color(look::ink()),
        caret()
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
