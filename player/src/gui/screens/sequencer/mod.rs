//! The Sequencer tab in iced's widgets ([`crate::core::sequencer`]), drawn
//! from its model ([`crate::view::sequencer::SequencerView`]) in the side
//! pane under the tabs: a panel, on it the header (the jingle's name and
//! marks, and its actions: [`crate::gui::screens::header`]; the prompt in
//! their place while a name is written or a removal confirmed), the
//! jingles' library down the left ([`list`]: the search over the list, a
//! click loads a jingle, its ▶ plays it), and the jingle in its sequencer
//! beside it ([`editor`]: what is heard and how across its top, its
//! tracks a row each, the track chosen unfolded in its place into its
//! roll and its foot ([`foot`]) and its settings ([`settings`]):
//! [`track`]). A setting's slider holds the pointer
//! ([`Grab::SeqKnob`](crate::gui::pointer::Grab::SeqKnob)).

pub mod editor;
pub mod foot;
pub mod list;
pub mod settings;
pub mod track;

pub use editor::{row_id, PLAY, PLAY_FROM, ROLL, TRACKS};
pub use list::{id as jingle_id, play_id, LIST, SEARCH};

use std::rc::Rc;

use iced::widget::{column, container, opaque, row, stack, text};
use iced::{Element, Fill, Size, Widget as _};

use super::header::{self, Bar, Press};
use super::list as pane;
use crate::core::header::Desk;
use crate::core::keymap::Context;
use crate::core::sequencer::{self, JingleLibrary, SeqAction};
use crate::core::{Action, State};
use crate::gui::look::{self, size, space};
use crate::gui::widgets::Reveal;
use crate::gui::window::Message;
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
        // Never pressed: only a Save asked first has the other answer, and a
        // jingle's Save never asks first (the default `Desk::save_ask`).
        Press::Cancel | Press::Other => SeqAction::Cancel,
    })
}

/// What keeps what the keys are on in view: the cursor's track's row
/// while the grid has the keys or a track is unfolded (laid out as it is
/// once unfolded: [`editor::place`]; whole where it fits, else the
/// cursor's line in the roll), else the jingle selected in the list.
pub fn reveal(state: &State) -> Reveal {
    let tab = &state.sequencer;
    let grid = (tab.keys || tab.track.is_some())
        .then(|| sequencer::jingle(state))
        .flatten();
    if let Some(m) = grid {
        let (should, must) = editor::place(m, tab.track, tab.cursor);
        return Reveal::place(TRACKS, should, must);
    }
    let name = sequencer::name(state).unwrap_or("");
    Reveal::new(LIST, list::id(name))
}

/// The tab in a pane of `size`: its panel, and on it the header, the
/// jingles and the sequencer.
pub fn view<'a>(state: &State, size: Size) -> Element<'a, Message> {
    let mut m = SequencerView::of(state);
    let seq = m.seq.take();
    let bar = Bar {
        id: ID,
        can: m.can,
        prompt: m.prompt.as_ref(),
        keys: Context::Sequencer,
        prompt_keys: Context::SequencerName,
        op: JingleLibrary::op,
        press,
    };
    let main: Element<'a, Message> = match seq {
        Some(s) => editor::view(Rc::new(s)),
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
    let item = (m.head.as_ref()).map(|h| (h.name.as_str(), h.origin, h.status.is_edited()));
    let none = m.waiting.clone().unwrap_or_else(|| "No jingle".to_owned());
    header::title(item, &[], none)
}
