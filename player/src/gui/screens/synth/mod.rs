//! The Synth tab in iced's widgets ([`crate::core::synth_tab`]), drawn
//! from its model ([`crate::view::synth::SynthView`]) in the side pane
//! under the tabs: a panel, on it the header (the instrument's name and marks,
//! and its actions: [`header`]; the prompt in their place while a name is
//! written or a removal confirmed), the instrument library down the left
//! ([`instruments`]: the search over the list, a click loads an instrument), the
//! instrument's patch in the middle ([`patch`]: the instrument's layers,
//! the shown one's engine, its envelope's curve and sliders, its parameters),
//! and the keyboard across the foot (two octaves from C4, shifted with the
//! computer's keys' octave, the keys held lit, the computer's keys written on theirs). A slider's press holds the
//! pointer ([`Grab::SynthKnob`]), and so does the keyboard's
//! ([`Grab::Piano`]): the key under it instruments while it is held.

mod header;
mod instruments;
mod patch;
pub mod picker;

pub use header::{action_id, PROMPT_CANCEL, PROMPT_OK};
pub use instruments::{hear_id, id as instrument_id, SEARCH};
pub use patch::{engine_id, knob_id, layer_ask_id, layer_id, LAYER_SOLO};
pub use picker::pick_id;

use iced::widget::{column, container, opaque, row, stack, text, Space};
use iced::{Alignment, Element, Fill, Padding, Size, Widget as _};

use super::list;
use crate::core::synth_tab::{self, KEYS};
use crate::core::State;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets::{self, Reveal};
use crate::gui::window::Message;
use crate::view::synth::{Keyboard, SynthView};

/// The instruments' column, in points.
const INSTRUMENTS_WIDTH: f32 = 280.0;
/// The keyboard's row.
const KEYBOARD: f32 = 104.0;
/// The id of the keyboard's area (the tests press it).
pub const PIANO: &str = "synth-piano";

/// The list a layer is chosen from: its width, and the most of the tab's
/// height it takes.
const PICKER_WIDTH: f32 = 400.0;
const PICKER_HEIGHT: f32 = 520.0;

/// What keeps what the keys are on in view: the entry of the list a layer
/// is chosen from while it is open, else the instrument selected in the
/// list.
pub fn reveal(state: &State) -> Reveal {
    if let Some(p) = &state.synth.picking {
        let k = p.list.at(synth_tab::layers::shown_options(state).len());
        return Reveal::new(picker::LIST, picker::pick_id(k));
    }
    let name = synth_tab::selected(state).map_or("", |e| e.name.as_str());
    Reveal::new(instruments::SCROLLED, instruments::id(name))
}

/// The tab in a pane of `size`: its panel, and on it the header, the
/// instruments, the patch and the keyboard.
pub fn view<'a>(state: &State, size: Size) -> Element<'a, Message> {
    let m = SynthView::of(state);
    let body = column![
        header::view(&m),
        row![
            container(instruments::view(&m))
                .width(INSTRUMENTS_WIDTH)
                .height(Fill),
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
    let mut layers = stack![list::ground(), body]
        .width(size.width)
        .height(size.height);
    // Over the patch's right, under the header: the list while open.
    if let Some(p) = &m.picker {
        let top = space::L + look::height::CONTROL + space::M;
        let room = size.height - top - space::L - KEYBOARD - 2.0 * space::S;
        let h = PICKER_HEIGHT.min(room).max(160.0);
        let w = PICKER_WIDTH.min(size.width);
        layers = layers.push(
            container(row![
                Space::new().width(Fill),
                opaque(container(picker::view(p, h)).width(w))
            ])
            .padding(Padding {
                top,
                right: space::L,
                ..Padding::ZERO
            })
            .width(size.width)
            .boxed(),
        );
    }
    opaque(layers).boxed()
}

/// The keyboard across the foot: two octaves from C4 (shifted with the
/// computer's keys' octave), the keys held lit, the computer's keys written
/// on theirs; what it plays beside it.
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
    .width(INSTRUMENTS_WIDTH - space::L)
    .clip(true);
    row![said, keys]
        .spacing(space::L)
        .height(KEYBOARD)
        .align_y(Alignment::Center)
        .boxed()
}
