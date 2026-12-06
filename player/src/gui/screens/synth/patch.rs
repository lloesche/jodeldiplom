//! The Synth tab's middle: the instrument's layers (the one shown lit,
//! one not as saved marked; a plain one's one; beside them a tag of where
//! the one shown comes from, where it is linked) and under them the layer
//! actions (add, swap, take out; each faded where it does
//! nothing, its key beside it) and a ▶ for the layer shown alone, and the
//! shown layer's patch: its
//! engine (a segmented choice), its envelope (the curve beside its four
//! sliders), its parameters in their groups (each a slider with its range,
//! a choice, a switch: from the patch's tables), a value off the patch
//! beneath (as built; the user's own: as saved) in the accent.

use iced::widget::{column, container, row, scrollable, text, Column, Row, Space};
use iced::{Alignment, Element, Fill, Length, Padding, Widget as _};
use jodel_synth::engines::AnyParams;
use jodel_synth::params::{Kind, Spec};

use crate::core::keymap::{self, Context};
use crate::core::synth_tab::{LayerAsk, PickFor, SynthAction};
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::pointer::Grab;
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::view::synth::{layer_ask_said, KnobRow, PatchView, SynthView};

/// A parameter's name, and its value, in points.
const NAME: f32 = 92.0;
const VALUE: f32 = 76.0;
/// A slider's row.
const ROW: f32 = 26.0;
/// The envelope's curve.
const CURVE: (f32, f32) = (220.0, 104.0);
/// The choices shown side by side (more: a step either way).
const SIDE_BY_SIDE: usize = 4;

/// The id of a parameter's track: its key's words joined by `-`.
pub fn knob_id(spec: &Spec) -> String {
    format!("synth-knob-{}", spec.key().replace(' ', "-"))
}

/// The id of a layer's chip.
pub fn layer_id(place: usize) -> String {
    format!("synth-layer-{place}")
}

/// The middle of the tab: the layers, the shown one's patch.
pub fn view<'a>(m: &SynthView) -> Element<'a, Message> {
    let Some(p) = &m.patch else {
        let said = match (&m.waiting, &m.instrument) {
            (Some(name), _) => format!("{name} is being written to the library…"),
            (None, Some(s)) => format!("{} plays no patch", s.name),
            (None, None) => "No instrument: make one with New".to_owned(),
        };
        return container(text(said).size(size::BODY).color(look::dim_ink()))
            .center(Fill)
            .boxed();
    };
    let mut middle = Column::new().spacing(space::M).width(Fill).height(Fill);
    if !m.layers.is_empty() {
        middle = middle.push(layers(m));
    }
    middle.push(editor(p)).boxed()
}

/// The id of a layer action's button (`synth-layer-add`).
pub fn layer_ask_id(ask: LayerAsk) -> &'static str {
    match ask {
        LayerAsk::Add => "synth-layer-add",
        LayerAsk::Replace => "synth-layer-replace",
        LayerAsk::Remove => "synth-layer-remove",
    }
}

/// The id of the ▶ that plays the layer shown alone.
pub const LAYER_SOLO: &str = "synth-layer-solo";

/// The instrument's layers (a plain one's one), the one shown lit; one not
/// as saved marked; under them the layer actions, each
/// faded where it does nothing, its key beside it, and the ▶ that plays the
/// layer shown alone.
fn layers<'a>(m: &SynthView) -> Element<'a, Message> {
    let chips = m.layers.iter().fold(
        Row::<Element<'a, Message>>::new().spacing(space::XS),
        |r, l| {
            let mark = if l.unsaved { " •" } else { "" };
            r.push(Element::from(
                widgets::chip(format!("{}{mark}", l.name))
                    .lit(l.shown.then_some(look::accent()))
                    .id(layer_id(l.place))
                    .on_press(Message::Act(Action::Synth(SynthAction::Layer(l.place)))),
            ))
        },
    );
    let open = m.picker.as_ref().map(|p| p.mode == PickFor::Replace);
    let actions = (LayerAsk::ALL.iter().zip(m.layer_can)).fold(
        Row::<Element<'a, Message>>::new()
            .spacing(space::XS)
            .align_y(Alignment::Center),
        |r, (ask, can)| {
            let key = keymap::keys_for(Context::Synth, ask.op())
                .first()
                .map(|k| k.label())
                .unwrap_or_default();
            let active = match ask {
                LayerAsk::Add => open == Some(false),
                LayerAsk::Replace => open == Some(true),
                _ => false,
            };
            let mut b = widgets::ghost(layer_ask_said(*ask))
                .small()
                .key(key)
                .active(active)
                .id(layer_ask_id(*ask));
            if can {
                b = b.on_press(Message::Act(Action::Synth(SynthAction::Layers(*ask))));
            }
            r.push(Element::from(b))
        },
    );
    let solo = widgets::button::icon(widgets::Icon::Play)
        .small()
        .id(LAYER_SOLO)
        .on_press(Message::Act(Action::Synth(SynthAction::LayerSolo)));
    let caption = if m.layers.len() > 1 {
        "struck together; ← → the one edited"
    } else {
        "one layer: add one to strike more together"
    };
    let mut strip = row![label("Layers"), chips.wrap()]
        .spacing(space::M)
        .align_y(Alignment::Center);
    if let Some(link) = &m.link {
        strip = strip.push(widgets::tag(link.clone(), Tone::Faint));
    }
    column![
        strip,
        row![
            Space::new().width(NAME - space::M),
            Element::from(solo),
            actions.wrap(),
            Space::new().width(Fill),
            text(caption)
                .size(size::CAPTION)
                .color(look::faint_ink())
                .wrapping(text::Wrapping::None),
        ]
        .spacing(space::M)
        .align_y(Alignment::Center),
    ]
    .spacing(space::XS)
    .boxed()
}

/// The patch `p` edited: its engine, its envelope, its parameters in two
/// columns.
fn editor<'a>(p: &PatchView) -> Element<'a, Message> {
    let groups = scrollable(params(p)).id("synth-params").height(Fill);
    column![engines(p.engine), envelope(p), groups]
        .spacing(space::M)
        .width(Fill)
        .height(Fill)
        .boxed()
}

/// The id of an engine's segment.
pub fn engine_id(name: &str) -> String {
    format!("synth-engine-{name}")
}

/// The engine, a segmented choice under its label, onto further lines
/// where the column is narrow: every engine shows whole.
fn engines<'a>(now: &'static str) -> Element<'a, Message> {
    let segments = AnyParams::ENGINES.map(|name| {
        widgets::segment(name)
            .selected(name == now)
            .id(engine_id(name))
            .on_press(Message::Act(Action::Synth(SynthAction::Engine(name))))
    });
    column![
        text("Engine")
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::dim_ink()),
        widgets::segmented_wrap(segments),
    ]
    .spacing(space::XS)
    .boxed()
}

/// A dim label at a row's left.
fn label<'a>(said: &'static str) -> Element<'a, Message> {
    text(said)
        .size(size::LABEL)
        .font(look::font::label())
        .color(look::dim_ink())
        .width(NAME - space::M)
        .boxed()
}

/// The envelope: its curve beside its four sliders.
fn envelope<'a>(p: &PatchView) -> Element<'a, Message> {
    let sliders = p.envelope().fold(
        Column::<Element<'a, Message>>::new().spacing(2.0),
        |c, r| c.push(knob(r, p.held)),
    );
    let curve = container(widgets::envelope(p.adsr))
        .width(CURVE.0)
        .height(CURVE.1);
    widgets::card(
        row![curve, container(sliders).width(Fill)]
            .spacing(space::L)
            .align_y(Alignment::Center),
    )
    .padding(Padding::from([space::S, space::M]))
    .width(Fill)
    .boxed()
}

/// The parameters that apply but the envelope's, in their groups (the
/// engine's first), in two columns.
fn params<'a>(p: &PatchView) -> Element<'a, Message> {
    // Into the columns, each group to the shortest.
    let mut columns: Vec<(usize, Column<Element<'a, Message>>)> = (0..2)
        .map(|_| (0, Column::new().spacing(space::M)))
        .collect();
    for (group, rows) in p.groups() {
        let n = rows.len();
        let card = rows.into_iter().fold(
            Column::<Element<'a, Message>>::new().spacing(2.0),
            |c, r| c.push(knob(r, p.held)),
        );
        let block = column![
            text(group.to_uppercase())
                .size(size::CAPTION)
                .font(look::font::label())
                .color(look::faint_ink()),
            // Clear of its stitches all round (a switch on its last row too).
            widgets::card(card)
                .padding(Padding::from([space::S, space::M]))
                .width(Fill),
        ]
        .spacing(space::XS);
        let Some((k, c)) = columns.iter_mut().min_by_key(|(k, _)| *k) else {
            continue;
        };
        *c = std::mem::replace(c, Column::new()).push(block.boxed());
        *k += n + 1;
    }
    let row = columns
        .into_iter()
        .fold(Row::new(), |r, (_, c)| r.push(c.width(Fill)));
    row.spacing(space::L)
        .padding(Padding {
            right: space::M,
            ..Padding::ZERO
        })
        .boxed()
}

/// A parameter's row: its name; a slider with its value, a choice, or a
/// switch; in the accent where it is off the built-in patch's.
fn knob<'a>(r: &KnobRow, held: Option<usize>) -> Element<'a, Message> {
    let (k, spec, v) = (r.knob.k, r.knob.spec, r.knob.value);
    let tone = if r.off { look::accent() } else { look::ink() };
    let set = |value: f32| Message::Act(Action::Synth(SynthAction::Set { knob: k, value }));
    let name = text(spec.name)
        .size(size::LABEL)
        .color(look::dim_ink())
        .wrapping(text::Wrapping::None)
        .width(NAME);
    let control: Element<'a, Message> = match spec.kind {
        Kind::Range { .. } => {
            let track = widgets::track(f64::from(spec.kind.share(v)))
                .held(held == Some(k))
                .id(knob_id(&spec))
                .on_press(move |bounds, at| Message::Grab(Grab::SynthKnob(k, bounds), at));
            row![
                container(track).width(Fill),
                text(r.text())
                    .size(size::LABEL)
                    .font(look::font::numbers())
                    .color(tone)
                    .wrapping(text::Wrapping::None)
                    .width(VALUE)
                    .align_x(Alignment::End),
            ]
            .spacing(space::M)
            .align_y(Alignment::Center)
            .boxed()
        }
        Kind::Choice(options) if options.len() <= SIDE_BY_SIDE => {
            let segments = options.iter().enumerate().map(|(i, o)| {
                widgets::segment(*o)
                    .selected(i as f32 == v)
                    .on_press(set(i as f32))
            });
            widgets::segmented(segments)
        }
        Kind::Choice(options) => {
            let n = options.len() as f32;
            row![
                Element::from(
                    widgets::ghost("‹")
                        .small()
                        .on_press(set((v - 1.0).rem_euclid(n)))
                ),
                text(r.text())
                    .size(size::LABEL)
                    .color(tone)
                    .wrapping(text::Wrapping::None)
                    .width(Length::Fill)
                    .align_x(Alignment::Center),
                Element::from(widgets::ghost("›").small().on_press(set((v + 1.0) % n))),
            ]
            .align_y(Alignment::Center)
            .boxed()
        }
        Kind::Toggle => Element::from(
            widgets::chip(r.text())
                .lit((v >= 0.5).then_some(tone))
                .struck(v < 0.5)
                .on_press(set(1.0 - v)),
        ),
    };
    row![name, container(control).width(Fill)]
        .spacing(space::S)
        .height(ROW)
        .align_y(Alignment::Center)
        .boxed()
}
