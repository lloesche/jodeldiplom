//! The Synth tab's middle: the selected sound (its name, its moment, the
//! layers its tier switches on, and Play), its atoms (one shown), and the
//! shown atom's patch: its engine (a segmented choice), its envelope (the
//! curve beside its four sliders), its parameters in their groups (each a
//! slider with its range, a choice, a switch: from the patch's tables),
//! a value off the built-in one in the accent; and where the patch stands
//! (as built, edited, kept) with Keep and Revert.

use iced::widget::{column, container, row, scrollable, text, Column, Row, Space};
use iced::{Alignment, Color, Element, Fill, Length, Padding, Widget as _};
use jodel_synth::engines::AnyParams;
use jodel_synth::params::{Kind, Spec};

use crate::core::sound_book::PatchStatus;
use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::view::synth::{KnobRow, PatchView, Synth};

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

/// The middle of the tab.
pub fn view<'a>(m: &Synth) -> Element<'a, Message> {
    column![title(m), atoms(m), editor(&m.patch, Columns::Two, true)]
        .spacing(space::M)
        .width(Fill)
        .height(Fill)
        .boxed()
}

/// How many columns the patch's parameter groups take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Columns {
    /// One: the sequencer's narrow patch column (a row's name, slider and
    /// value fit whole).
    One,
    /// Two: the middle of the tab with the sounds listed.
    Two,
}

/// The patch `p` edited: its engine, its envelope, its parameters, where
/// it stands with Keep and As built (the sequencer's track's instrument
/// shows in it too), its parameters' groups in `columns`; As built's key
/// said where `del` reverts the patch (`revert_key`: not while the
/// sequencer has the keys, whose `delete` takes a note away).
pub fn editor<'a>(p: &PatchView, columns: Columns, revert_key: bool) -> Element<'a, Message> {
    let groups = scrollable(params(p, columns))
        .id("synth-params")
        .height(Fill);

    column![
        engines(p.engine),
        envelope(p),
        groups,
        footer(p.status, revert_key)
    ]
    .spacing(space::M)
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// The sound's name and moment, the layers its tier switches on, Play.
fn title<'a>(m: &Synth) -> Element<'a, Message> {
    let sound = m.sound;
    let name = column![
        text(sound.moment.name())
            .size(size::CAPTION)
            .font(look::font::label())
            .color(look::faint_ink()),
        widgets::title(sound.name.clone(), size::TITLE, look::ink()),
    ]
    .spacing(2.0);
    let tone = sound.tier.map_or(look::dim_ink(), |t| {
        let [r, g, b] = m.theme.color(t);
        Color::from_rgb(r, g, b)
    });
    let layers = (sound.layers.iter())
        .fold(
            Row::<Element<'a, Message>>::new().spacing(space::XS),
            |r, l| r.push(widgets::tag(*l, tone)),
        )
        .wrap();
    let play = widgets::primary("Play")
        .leading(Icon::Play)
        .key("enter")
        .id("synth-play")
        .on_press(Message::Act(Action::Synth(SynthAction::Pick(m.selected))));
    row![
        name,
        container(layers)
            .width(Fill)
            .padding(Padding::from([0.0, space::M])),
        Element::from(play)
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}

/// The sound's atoms, the one shown lit; an edited one marked.
fn atoms<'a>(m: &Synth) -> Element<'a, Message> {
    let chips = m.atoms.iter().fold(
        Row::<Element<'a, Message>>::new().spacing(space::XS),
        |r, a| {
            let mark = if a.edited { " •" } else { "" };
            r.push(Element::from(
                widgets::chip(format!("{}{mark}", a.atom.name()))
                    .lit(a.shown.then_some(look::accent()))
                    .on_press(Message::Act(Action::Synth(SynthAction::Atom(a.place)))),
            ))
        },
    );
    row![label("Plays"), chips.wrap()]
        .spacing(space::M)
        .align_y(Alignment::Center)
        .boxed()
}

/// The id of an engine's segment.
pub fn engine_id(name: &str) -> String {
    format!("synth-engine-{name}")
}

/// The engine, a segmented choice under its label, onto further lines
/// where the column is narrow (the sequencer's patch column): every
/// engine shows whole.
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
/// engine's first), in `count` columns.
fn params<'a>(p: &PatchView, count: Columns) -> Element<'a, Message> {
    // Into the columns, each group to the shortest.
    let across = match count {
        Columns::One => 1,
        Columns::Two => 2,
    };
    let mut columns: Vec<(usize, Column<Element<'a, Message>>)> = (0..across)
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

/// Where the patch stands, and Keep and As built where they do something
/// (As built's key said where it is `del`).
fn footer<'a>(status: PatchStatus, del: bool) -> Element<'a, Message> {
    let act = |a: SynthAction| Message::Act(Action::Synth(a));
    let mut keep = widgets::secondary("Keep").key("K").id("synth-keep");
    if matches!(status, PatchStatus::Edited | PatchStatus::KeptEdited) {
        keep = keep.on_press(act(SynthAction::Keep));
    }
    let mut revert = widgets::secondary("As built").id("synth-revert");
    if del {
        revert = revert.key("del");
    }
    if status != PatchStatus::AsBuilt {
        revert = revert.on_press(act(SynthAction::Revert));
    }
    let tone = match status {
        PatchStatus::AsBuilt => look::faint_ink(),
        PatchStatus::Kept => look::GOOD,
        PatchStatus::Edited | PatchStatus::KeptEdited => look::accent(),
    };
    row![
        text(format!("The patch: {}", status.name()))
            .size(size::LABEL)
            .font(look::font::label())
            .color(tone),
        Space::new().width(Fill),
        Element::from(revert),
        Element::from(keep),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .boxed()
}
