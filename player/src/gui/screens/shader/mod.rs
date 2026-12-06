//! The Shader tab in iced's widgets ([`crate::core::shader_tab`]), in the
//! side pane under the tabs: the presets by family on the left (the
//! search over them), the stack in the middle (its passes, a click
//! selecting one; the selected pass's knobs, each a slider with its range
//! and meaning, its driver a step either way and how far it moves it; the
//! passes to add, by family), and on the right the song's pictures drawn
//! through the look as Karaoke mode draws them (its stage: the backdrop,
//! the look over it, the lyrics), what the guards measure under it
//! ([`readout`]), Discard edits, As built or Delete (asked first) and Keep. A look with edits not kept is
//! marked `•` in the list. A slider's press holds the
//! pointer ([`Grab::ShaderKnob`]).

pub mod readout;

use std::fmt::Write as _;

use iced::widget::{column, container, opaque, row, scrollable, stack, text, Column, Space};
use iced::{Alignment, Element, Fill, Padding, Size, Widget as _};
use jodel_looks::passes::PASSES;
use jodel_looks::{guard, Family};

use super::header::{self, Press};
use super::list;
use crate::core::header::{Ask, Can};
use crate::core::keymap::{self, Context, Op};
use crate::core::shader_tab::{self, KnobRef, Part, Search, ShaderAction};
use crate::core::{Action, State};
use crate::gui::look::{self, size, space, Tone};
use crate::gui::pointer::Grab;
use crate::gui::stage_view::StageView;
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::view::header::PromptView;

/// The presets' column and the stack's, in points.
const PRESETS_WIDTH: f32 = 260.0;
const STACK_WIDTH: f32 = 400.0;
/// A knob's name and value.
const NAME: f32 = 96.0;
const VALUE: f32 = 64.0;

/// The id of a slider's track: its part and slot (`shader-knob-0`,
/// `shader-amount-8`, ...).
pub fn knob_id(at: KnobRef) -> String {
    let part = match at.part {
        Part::Value => "knob",
        Part::Amount => "amount",
    };
    format!("shader-{part}-{}", at.slot)
}

/// What keeps the preset the keys are on in view.
pub fn reveal(state: &State) -> widgets::Reveal {
    widgets::Reveal::new(PRESETS, preset_id(shader_tab::cursor(state).unwrap_or(0)))
}

/// The id of the scrollable the presets are in.
const PRESETS: &str = "shader-presets";

/// The id of preset `k`'s row.
pub fn preset_id(k: usize) -> String {
    format!("shader-preset-{k}")
}

fn act(a: ShaderAction) -> Message {
    Message::Act(Action::Shader(a))
}

/// A caption over a group.
fn caption<'a>(s: String) -> Element<'a, Message> {
    text(s)
        .size(size::CAPTION)
        .font(look::font::label())
        .color(look::faint_ink())
        .boxed()
}

/// The tab in a pane of `size`: the presets, the stack, the picture.
pub fn view<'a>(state: &State, size: Size, stage: &StageView) -> Element<'a, Message> {
    let body = row![
        container(presets(state)).width(PRESETS_WIDTH).height(Fill),
        container(stack_view(state)).width(STACK_WIDTH).height(Fill),
        container(picture(state, stage)).width(Fill).height(Fill),
    ]
    .spacing(space::L);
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

/// The search, and the presets by family under it.
fn presets<'a>(state: &State) -> Element<'a, Message> {
    let listed = shader_tab::listed(state);
    let search = match &state.shader.search {
        Some(Search::Typing(s)) => format!("search: {s}▏"),
        Some(Search::Held(s)) => format!("search: {s}"),
        None => "/ to search".to_owned(),
    };
    let title = format!("Looks: {} by family, and every pass", listed.len());
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    let mut family = None;
    let cursor = shader_tab::cursor(state);
    for (k, (f, l)) in listed.iter().enumerate() {
        if family != Some(*f) {
            family = Some(*f);
            list = list.push(
                container(caption(f.to_uppercase()))
                    .padding(Padding {
                        top: if k == 0 { space::XS } else { space::M },
                        bottom: space::XS,
                        left: space::M,
                        right: 0.0,
                    })
                    .boxed(),
            );
        }
        let selected = Some(k) == cursor;
        let mark = if shader_tab::edited(state, &l.id) {
            " •"
        } else {
            ""
        };
        let line = text(format!("{}{mark}", l.title()))
            .size(size::BODY)
            .style(if selected { Tone::Ink } else { Tone::Dim }.text())
            .wrapping(text::Wrapping::None)
            .width(Fill);
        let r = widgets::list_row(
            container(line)
                .padding(Padding::from([0.0, space::M]))
                .boxed(),
        )
        .selected(selected)
        .on_press(act(ShaderAction::Pick(k)));
        list = list.push(container(r).id(preset_id(k)).boxed());
    }
    column![
        text(title)
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::ink()),
        text(search).size(size::LABEL).color(look::dim_ink()),
        widgets::panel(
            scrollable(list.padding(Padding::from([space::XS, 0.0])))
                .id(PRESETS)
                .height(Fill),
        )
        .padding(widgets::panel::ROWS_INSET)
        .width(Fill)
        .height(Fill),
    ]
    .spacing(space::S)
    .boxed()
}

/// The stack: its passes, the selected one's knobs, the passes to add.
fn stack_view<'a>(state: &State) -> Element<'a, Message> {
    let look = shader_tab::look(state);
    let mut passes = Column::<Element<'a, Message>>::new().spacing(2.0);
    let selected = shader_tab::layer(state).map(|(i, _, _)| i);
    for (i, l) in look.layers.iter().enumerate() {
        let known = jodel_looks::passes::named(&l.pass).is_some();
        let name = text(l.pass.clone())
            .size(size::BODY)
            .style(if known { Tone::Ink } else { Tone::Fail }.text())
            .width(Fill);
        let button = |label: &'static str, a: ShaderAction| {
            Element::from(widgets::ghost(label).small().on_press(act(a)))
        };
        let line = row![
            name,
            button("↑", ShaderAction::Move(i, -1)),
            button("↓", ShaderAction::Move(i, 1)),
            button("✕", ShaderAction::Remove(i)),
        ]
        .spacing(space::XS)
        .align_y(Alignment::Center)
        .padding(Padding::from([0.0, space::M]));
        let r = widgets::list_row(line.boxed())
            .selected(selected == Some(i))
            .on_press(act(ShaderAction::Layer(i)));
        passes = passes.push(container(r).boxed());
    }
    column![
        widgets::title(look.title().to_owned(), size::TITLE, look::ink()),
        widgets::panel(passes)
            .padding(widgets::panel::ROWS_INSET)
            .width(Fill),
        scrollable(knobs(state)).id("shader-knobs").height(Fill),
        caption("ADD A PASS".to_owned()),
        widgets::card(scrollable(adds()).id("shader-add").height(160.0))
            .padding(space::XS)
            .width(Fill),
    ]
    .spacing(space::M)
    .boxed()
}

/// The passes to add, by family, a click adding one after the selected.
fn adds<'a>() -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(space::XS);
    for family in Family::ALL {
        let mut names = iced::widget::Row::<Element<'a, Message>>::new().spacing(space::XS);
        for p in PASSES.iter().filter(|p| p.family == family) {
            names = names.push(Element::from(
                widgets::ghost(p.name)
                    .small()
                    .on_press(act(ShaderAction::Add(p.name))),
            ));
        }
        list = list.push(caption(family.name().to_uppercase()));
        list = list.push(container(names.wrap()).boxed());
    }
    list.padding(space::S).boxed()
}

/// The selected pass's knobs and its mix, each a slider; under each, its
/// driver and how far it moves it.
fn knobs<'a>(state: &State) -> Element<'a, Message> {
    let Some((_, layer, pass)) = shader_tab::layer(state) else {
        return text("No pass: add one below")
            .size(size::BODY)
            .color(look::faint_ink())
            .boxed();
    };
    let held = state.shader.dragging;
    let mut rows = Column::<Element<'a, Message>>::new().spacing(space::S);
    rows = rows.push(
        text(pass.about.to_owned())
            .size(size::CAPTION)
            .color(look::dim_ink())
            .boxed(),
    );
    for (slot, k) in pass.slots() {
        let (lo, hi) = (k.lo, k.hi);
        let v = shader_tab::value(layer, pass, slot);
        let name = k.name;
        let value = KnobRef {
            slot,
            part: Part::Value,
        };
        let share = f64::from((v - lo) / (hi - lo).max(1e-6));
        let track = widgets::track(share)
            .held(held == Some(value))
            .id(knob_id(value))
            .on_press(move |bounds, at| Message::Grab(Grab::ShaderKnob(value, bounds), at));
        let off = (v - k.default).abs() > 1e-4;
        rows = rows.push(
            row![
                text(name)
                    .size(size::LABEL)
                    .color(look::dim_ink())
                    .wrapping(text::Wrapping::None)
                    .width(NAME),
                container(track).width(Fill),
                text(format!("{v:.2}"))
                    .size(size::LABEL)
                    .font(look::font::numbers())
                    .color(if off { look::accent() } else { look::ink() })
                    .width(VALUE)
                    .align_x(Alignment::End),
            ]
            .spacing(space::M)
            .align_y(Alignment::Center)
            .boxed(),
        );
        let drive = shader_tab::drive(layer, pass, slot);
        let driver = drive.map_or("still".to_owned(), |(d, _)| d.name().to_owned());
        let step = |label: &'static str, by: i32| {
            Element::from(
                widgets::ghost(label)
                    .small()
                    .on_press(act(ShaderAction::Driver { slot, by })),
            )
        };
        let amount: Element<'a, Message> = match drive {
            Some((_, a)) => {
                let amount = KnobRef {
                    slot,
                    part: Part::Amount,
                };
                let t = widgets::track(f64::from((a + 1.0) / 2.0))
                    .held(held == Some(amount))
                    .id(knob_id(amount))
                    .on_press(move |bounds, at| {
                        Message::Grab(Grab::ShaderKnob(amount, bounds), at)
                    });
                row![
                    container(t).width(Fill),
                    text(format!("{a:+.2}"))
                        .size(size::CAPTION)
                        .font(look::font::numbers())
                        .color(look::dim_ink())
                        .width(VALUE)
                        .align_x(Alignment::End),
                ]
                .spacing(space::M)
                .align_y(Alignment::Center)
                .boxed()
            }
            None => Space::new().width(Fill).boxed(),
        };
        rows = rows.push(
            row![
                text(format!("{lo}–{hi} {}", k.unit.name()))
                    .size(size::CAPTION)
                    .color(look::faint_ink())
                    .wrapping(text::Wrapping::None)
                    .width(NAME),
                step("‹", -1),
                text(driver)
                    .size(size::CAPTION)
                    .color(if drive.is_some() {
                        look::accent()
                    } else {
                        look::faint_ink()
                    })
                    .wrapping(text::Wrapping::None)
                    .width(84.0)
                    .align_x(Alignment::Center),
                step("›", 1),
                amount,
            ]
            .spacing(space::XS)
            .align_y(Alignment::Center)
            .boxed(),
        );
        rows = rows.push(
            text(k.about.to_owned())
                .size(size::CAPTION)
                .color(look::faint_ink())
                .boxed(),
        );
    }
    rows.padding(Padding {
        right: space::M,
        ..Padding::ZERO
    })
    .boxed()
}

/// As built or Delete as asked, while the prompt is open.
fn prompt(state: &State) -> Option<PromptView> {
    let p = state.shader.prompt.as_ref()?;
    Some(PromptView {
        ask: p.ask,
        what: "look",
        item: p.item.clone(),
        text: String::new(),
        problem: None,
        loss: state.looks.loss(&p.item, None),
        save: None,
    })
}

/// The song's pictures through the look, what the guards measure, and
/// Discard edits, As built (a preset that is not as built) or Delete (one
/// of your own) and Keep, each lit where it does something; the prompt in
/// the readout's place while one is open.
fn picture<'a>(state: &State, stage: &StageView) -> Element<'a, Message> {
    let r = &state.shader.readout;
    let checked = shader_tab::look(state).check();
    let cost = checked.cost();
    let ok = |good: bool| if good { look::GOOD } else { look::WARN };
    let id = shader_tab::selected(state);
    let edited = shader_tab::edited(state, id);
    let key = |op| keymap::hint(Context::Shader, op);
    let mut discard =
        (widgets::ghost("Discard edits").key(key(Op::ShaderDiscard))).id("shader-discard");
    let mut keep = widgets::primary("Keep")
        .key(key(Op::ShaderKeep))
        .id("shader-keep");
    if edited {
        discard = discard.on_press(act(ShaderAction::Discard));
        keep = keep.on_press(act(ShaderAction::Keep));
    }
    let removal = shader_tab::removal(state);
    let title = match removal {
        Some(Ask::Delete) => "Delete",
        _ => "As built",
    };
    let mut revert = (widgets::ghost(title).key(key(Op::ShaderDelete))).id("shader-revert");
    if removal.is_some() {
        revert = revert.on_press(act(ShaderAction::Removal));
    }
    let readout = row![
        text(format!("flashes {} a second at most", r.flashes))
            .size(size::LABEL)
            .color(ok(r.flashes <= 3)),
        text(format!("lyrics {:.1} : 1", r.contrast))
            .size(size::LABEL)
            .color(ok(r.contrast >= 3.0)),
        text(format!("cost {cost:.1} of {}", guard::BUDGET))
            .size(size::LABEL)
            .color(ok(cost <= guard::BUDGET && checked.dropped.is_empty())),
        text(format!(
            "clipped {:.0} %, light {:.2}, strength {:.0} %",
            r.clipped * 100.0,
            r.mean,
            r.strength * 100.0
        ))
        .size(size::LABEL)
        .color(ok(r.strength >= 1.0)),
        Space::new().width(Fill),
        Element::from(discard),
        Element::from(revert),
        Element::from(keep),
    ]
    .spacing(space::L)
    .align_y(Alignment::Center);
    // As built or Delete asked to be confirmed: the prompt in the
    // readout's place.
    let readout: Element<'a, Message> = match prompt(state) {
        Some(p) => header::view(
            &header::Bar {
                id: "shader",
                can: Can::default(),
                prompt: Some(&p),
                keys: Context::Shader,
                prompt_keys: Context::ShaderConfirm,
                op: |_| Op::ShaderDelete,
                press: |p| match p {
                    Press::Confirm => act(ShaderAction::Confirm),
                    // Never pressed: a look's prompt (`save: None`) has no
                    // other answer.
                    Press::Cancel | Press::Other | Press::Ask(_) => act(ShaderAction::Cancel),
                },
            },
            Space::new().boxed(),
        ),
        None => readout.boxed(),
    };
    let dropped: Element<'a, Message> = if checked.dropped.is_empty() {
        Space::new().boxed()
    } else {
        text(format!(
            "dropped for the budget: {}",
            checked.dropped.join(", ")
        ))
        .size(size::CAPTION)
        .color(look::WARN)
        .boxed()
    };
    let shown = stage.view();
    column![
        container(shown).width(Fill).height(Fill).clip(true),
        readout,
        dropped
    ]
    .spacing(space::S)
    .boxed()
}

/// The tab as an outline: the presets listed (the selected marked), the
/// stack, the selected pass's knobs with their drivers, the readout.
pub fn outline(state: &State) -> String {
    let mut out = String::new();
    let cursor = shader_tab::cursor(state);
    for (k, (f, l)) in shader_tab::listed(state).iter().enumerate() {
        let mark = if Some(k) == cursor { ">" } else { " " };
        let _ = writeln!(out, "{mark} [{f}] {}", l.id);
    }
    let look = shader_tab::look(state);
    let _ = writeln!(out, "stack {}:", look.id);
    for l in &look.layers {
        let _ = writeln!(out, "  {}", l.pass);
    }
    if let Some((_, layer, pass)) = shader_tab::layer(state) {
        for (slot, k) in pass.slots() {
            let v = shader_tab::value(layer, pass, slot);
            let d = shader_tab::drive(layer, pass, slot)
                .map_or(String::new(), |(d, a)| format!(" by {} {a:+.2}", d.name()));
            let _ = writeln!(out, "  {} = {v:.3}{d}", k.name);
        }
    }
    out
}
