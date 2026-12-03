//! The Synth tab in iced's widgets ([`crate::core::synth_tab`]), drawn
//! from its model ([`crate::view::synth::SynthView`]) in the side pane
//! under the tabs: a panel, on it the header (the sound's name and marks,
//! and its actions: [`header`]; the prompt in their place while a name is
//! written or a removal confirmed), the sound library down the left
//! ([`sounds`]: the search over the list, a click loads a sound), the
//! sound's patch in the middle ([`patch`]: a layered sound's layers, the
//! shown one's engine, its envelope's curve and sliders, its parameters),
//! and the keyboard across the foot (two octaves from C4, the keys held
//! lit, the computer's keys written on theirs). A slider's press holds the
//! pointer ([`Grab::SynthKnob`]), and so does the keyboard's
//! ([`Grab::Piano`]): the key under it sounds while it is held.

mod header;
mod patch;
// The moments' sequencer's screen, shown on this tab no more: it moves to
// the Themes tab.
#[allow(dead_code)]
pub mod seq;
mod sounds;

pub use header::{action_id, PROMPT_CANCEL, PROMPT_OK};
pub use patch::{engine_id, knob_id, layer_id};
pub use sounds::{id as sound_id, SEARCH};

use iced::widget::{column, container, opaque, row, stack, text};
use iced::{Alignment, Element, Fill, Size, Widget as _};

use super::list;
use crate::core::synth_tab::{self, KEYS};
use crate::core::State;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets::{self, Reveal};
use crate::gui::window::Message;
use crate::view::synth::{Keyboard, SynthView};

/// The sounds' column, in points.
const SOUNDS_WIDTH: f32 = 280.0;
/// The keyboard's row.
const KEYBOARD: f32 = 104.0;
/// The id of the keyboard's area (the tests press it).
pub const PIANO: &str = "synth-piano";

/// What keeps what the keys are on in view: the sound selected in the
/// list.
pub fn reveal(state: &State) -> Reveal {
    let name = synth_tab::selected(state).map_or("", |e| e.name.as_str());
    Reveal::new(sounds::SCROLLED, sounds::id(name))
}

/// The tab in a pane of `size`: its panel, and on it the header, the
/// sounds, the patch and the keyboard.
pub fn view<'a>(state: &State, size: Size) -> Element<'a, Message> {
    let m = SynthView::of(state);
    let body = column![
        header::view(&m),
        row![
            container(sounds::view(&m)).width(SOUNDS_WIDTH).height(Fill),
            container(patch::view(&m)).width(Fill).height(Fill),
        ]
        .spacing(space::L)
        .height(Fill),
        keyboard(&m.keyboard),
    ]
    .spacing(space::M);
    let body = container(body)
        .padding(space::L)
        .width(size.width)
        .height(size.height);
    opaque(
        stack![list::ground(), body]
            .width(size.width)
            .height(size.height),
    )
    .boxed()
}

/// The keyboard across the foot: two octaves from C4, the keys held lit,
/// the computer's keys written on theirs; what it plays beside it.
fn keyboard<'a>(k: &Keyboard) -> Element<'a, Message> {
    let keys = stack![
        widgets::piano(KEYS / 12, k.lit.clone(), k.labels.clone()),
        widgets::area()
            .on_press(|bounds, at| Message::Grab(Grab::Piano(bounds), at))
            .id(PIANO)
            .boxed(),
    ]
    .width(Fill)
    .height(Fill);
    let plays = k.plays.clone().unwrap_or_else(|| "nothing".to_owned());
    let said = column![
        text("Keyboard")
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::dim_ink()),
        text(format!("plays {plays}"))
            .size(size::BODY)
            .color(look::ink())
            .wrapping(text::Wrapping::None),
        text(format!("keys from C{} · z x: octave", 4 + k.octave))
            .size(size::CAPTION)
            .color(look::faint_ink()),
    ]
    .spacing(space::XS)
    .width(SOUNDS_WIDTH - space::L)
    .clip(true);
    row![said, keys]
        .spacing(space::L)
        .height(KEYBOARD)
        .align_y(Alignment::Center)
        .boxed()
}
