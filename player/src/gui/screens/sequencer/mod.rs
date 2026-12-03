//! The Sequencer tab in iced's widgets ([`crate::core::sequencer`]), drawn
//! from its model ([`crate::view::sequencer::SequencerView`]) in the side
//! pane under the tabs: a panel, on it the header (the jingle's name and
//! marks, and its actions: [`crate::gui::screens::header`]; the prompt in
//! their place while a name is written or a removal confirmed), the
//! jingles' library down the left ([`list`]: the search over the list, a
//! click loads a jingle, its ▶ plays it), and the jingle in its sequencer
//! beside it ([`editor`]: what is heard and how across its top, its
//! tracks' overview, the track chosen's bar and roll or settings:
//! [`track`]). A setting's slider holds the pointer
//! ([`Grab::SeqKnob`](crate::gui::pointer::Grab::SeqKnob)).

pub mod editor;
pub mod list;
pub mod track;

pub use editor::{CHOSEN, OVERVIEW, PLAY, PLAY_FROM, ROLL, TRACKS};
pub use list::{id as jingle_id, play_id, LIST, SEARCH};

use iced::widget::{column, container, opaque, row, stack, text};
use iced::{Alignment, Element, Fill, Size, Widget as _};

use super::header::{self, Bar, Press};
use super::list as pane;
use crate::core::keymap::Context;
use crate::core::sequencer::{self, library, SeqAction};
use crate::core::{Action, State};
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets::{self, Reveal};
use crate::gui::window::Message;
use crate::library::Origin;
use crate::view::header::origin_said;
use crate::view::sequencer::SequencerView;

/// The jingles' column, in points.
const LIST_WIDTH: f32 = 280.0;
/// The prefix of the header's ids.
const ID: &str = "sequencer";

/// The id of a header's action's button, by its name in lower case
/// (`sequencer-save-as`).
pub fn action_id(name: &str) -> String {
    header::action_id(ID, name)
}

/// The id of the prompt's answer.
pub fn prompt_ok_id() -> String {
    header::prompt_ok_id(ID)
}

/// What the tab's action `a` says.
pub(crate) fn act(a: SeqAction) -> Message {
    Message::Act(Action::Sequencer(a))
}

/// What a press on the header says.
fn press(p: Press) -> Message {
    act(match p {
        Press::Ask(ask) => SeqAction::Ask(ask),
        Press::Confirm => SeqAction::Confirm,
        Press::Cancel => SeqAction::Cancel,
    })
}

/// What keeps what the keys are on in view: the track chosen's row in
/// the overview, else the jingle selected in the list.
pub fn reveal(state: &State) -> Reveal {
    if state.sequencer.track.is_some() {
        return Reveal::new(TRACKS, CHOSEN);
    }
    let name = sequencer::name(state).unwrap_or("");
    Reveal::new(LIST, list::id(name))
}

/// The tab in a pane of `size`: its panel, and on it the header, the
/// jingles and the sequencer.
pub fn view<'a>(state: &State, size: Size) -> Element<'a, Message> {
    let m = SequencerView::of(state);
    let bar = Bar {
        id: ID,
        can: m.can,
        prompt: m.prompt.as_ref(),
        keys: Context::Sequencer,
        prompt_keys: Context::SequencerName,
        op: library::op,
        press,
    };
    let main: Element<'a, Message> = match &m.seq {
        Some(s) => editor::view(s),
        None => container(
            text("No jingle selected")
                .size(size::BODY)
                .color(look::faint_ink()),
        )
        .padding(space::L)
        .boxed(),
    };
    let body = column![
        header::view(&bar, title(&m)),
        row![
            container(list::view(&m)).width(LIST_WIDTH).height(Fill),
            container(main).width(Fill).height(Fill),
        ]
        .spacing(space::L)
        .height(Fill),
    ]
    .spacing(space::M);
    let body = container(body)
        .padding(space::L)
        .width(size.width)
        .height(size.height);
    opaque(
        stack![pane::ground(), body]
            .width(size.width)
            .height(size.height),
    )
    .boxed()
}

/// The jingle's name, and its marks: where it comes from, edits not
/// saved.
fn title<'a>(m: &SequencerView) -> Element<'a, Message> {
    let Some(h) = &m.head else {
        let said = m.waiting.clone().unwrap_or_else(|| "No jingle".to_owned());
        return widgets::title(said, size::TITLE, look::dim_ink());
    };
    let mut marks = row![].spacing(space::XS).align_y(Alignment::Center);
    match (origin_said(h.origin), h.origin) {
        (Some(said), Origin::Own) => marks = marks.push(widgets::tag(said, Tone::Good)),
        (Some(said), _) => marks = marks.push(widgets::tag(said, Tone::Accent)),
        (None, _) => marks = marks.push(widgets::tag("built in", Tone::Faint)),
    }
    if h.status.is_edited() {
        marks = marks.push(widgets::lit_tag("unsaved edits", look::accent()));
    }
    row![
        widgets::title(h.name.clone(), size::TITLE, look::ink()),
        marks
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}
