//! A track's settings in its row unfolded in the Sequencer tab ([`view`]):
//! off the grid a line saying what it does; then its lines of their own
//! ([`Track::lines`]: its timing, pitch, scale and transpose, a shower's
//! pouring, a coin's instruments and degrees, its keyless notes, the
//! jingle a jingle inside plays; its instrument is its head's), each its
//! choices side by side, its items a step either way and, of a list, one
//! added or the last taken away, every edit the line's own; then its
//! table's settings ([`knobs`]: a slider each, or its choices), two a
//! line. So every key a track's file may hold is set here, in its roll,
//! or in its head (a test holds it so: `jingle::reach`).

use iced::widget::{column, container, row, text, Column, Row, Space};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::editor::{grid, stepper};
use crate::core::sequencer::grid::GridAction;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets;
use crate::gui::widgets::sequencer::steps::summary;
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, TrackOp};
use crate::jingle::knobs::{knobs, Knob};
use crate::jingle::lines::{Choices, Line};
use crate::jingle::Track;
use crate::view::sequencer::SeqView;

/// The line saying what a track off the grid does, over its settings.
const SUMMARY: f32 = 20.0;
/// A setting's line, and between two.
const SETTING: f32 = 26.0;
const SETTING_GAP: f32 = 2.0;
/// The settings of a table side by side on a line.
const ACROSS: usize = 2;

/// The id of setting `k`'s slider.
pub fn knob_id(k: usize) -> String {
    format!("sequencer-knob-{k}")
}

/// `track`'s lines shown here: all but its instrument (its head's).
fn shown(track: &Track) -> Vec<Line<'_>> {
    let mut lines = track.lines();
    lines.retain(|l| !matches!(l, Line::Instrument(_)));
    lines
}

/// The settings' height for `track`: the line saying what it does (off
/// the grid), its lines of their own, its table's settings two a line.
pub fn height(track: &Track) -> f32 {
    let n = shown(track).len() + knobs(track).len().div_ceil(ACROSS);
    let rows = n as f32 * (SETTING + SETTING_GAP) - if n > 0 { SETTING_GAP } else { 0.0 };
    match track {
        Track::Notes(_) => rows,
        _ => SUMMARY + space::S + rows,
    }
}

/// The settings of the chosen track `t`.
pub fn view<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let mut rows = Column::<Element<'a, Message>>::new().spacing(SETTING_GAP);
    for line in shown(track) {
        rows = rows.push(named(line.name(), controls(s, t, &line)));
    }
    for pair in s.knobs.chunks(ACROSS).enumerate() {
        rows = rows.push(knob_pair(t, pair, s.dragging));
    }
    let body: Element<'a, Message> = match track {
        Track::Notes(_) => rows.boxed(),
        _ => {
            let said = text(summary(track))
                .size(size::BODY)
                .color(look::dim_ink())
                .height(SUMMARY)
                .wrapping(text::Wrapping::None)
                .ellipsis(text::Ellipsis::End);
            column![said, rows].spacing(space::S).boxed()
        }
    };
    container(body)
        .padding(Padding::from([0.0, space::M]))
        .width(Fill)
        .boxed()
}

/// A line's name before what it holds.
fn named<'a>(name: &'static str, control: Element<'a, Message>) -> Element<'a, Message> {
    let name = text(name)
        .size(size::LABEL)
        .color(look::dim_ink())
        .wrapping(text::Wrapping::None)
        .width(96.0);
    row![name, container(control).width(Fill).clip(true)]
        .spacing(space::S)
        .height(SETTING)
        .align_y(Alignment::Center)
        .boxed()
}

/// What a line's items step through, as `s` has them.
pub(super) fn choices(s: &SeqView) -> Choices<'_> {
    Choices {
        instruments: &s.instruments,
        jingles: &s.inside,
    }
}

/// Track `t`'s line `line`'s controls: its choices (segments, the one
/// chosen lit), its items (a step either way), a list's `+` and `−`;
/// each pressed makes the line's own edit.
fn controls<'a>(s: &SeqView, t: usize, line: &Line<'_>) -> Element<'a, Message> {
    let edit = |op: TrackOp| grid(GridAction::Edit(Edit::track(t, op)));
    let mut row: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    let picks = line.choices();
    if !picks.is_empty() {
        let segments = picks
            .into_iter()
            .map(|c| widgets::segment(c.word).selected(c.on).on_press(edit(c.op)));
        row = row.push(widgets::segmented(segments));
    }
    for item in line.items(choices(s)) {
        row = row.push(stepper(
            "",
            item.said,
            item.back.map(edit),
            item.on.map(edit),
        ));
    }
    if let Some((more, less)) = line.grow() {
        for (said, op) in [("+", more), ("−", less)] {
            let mut b = widgets::ghost(said).small();
            if let Some(op) = op {
                b = b.on_press(edit(op));
            }
            row = row.push(Element::from(b));
        }
    }
    row.boxed()
}
/// The `line`-th line of track `t`'s settings, `knobs` on it side by
/// side (the slider the pointer holds: `held`).
fn knob_pair<'a>(
    t: usize,
    (line, knobs): (usize, &[Knob]),
    held: Option<usize>,
) -> Element<'a, Message> {
    let cells = knobs.iter().enumerate().map(|(i, knob)| {
        let k = line * ACROSS + i;
        let cell = match knob.choices() {
            [] => knob_row(k, knob, held),
            _ => choice_row(t, knob),
        };
        container(cell).width(Fill).boxed()
    });
    let mut pair = Row::with_children(cells).spacing(space::L);
    for _ in knobs.len()..ACROSS {
        pair = pair.push(Space::new().width(Fill).boxed());
    }
    pair.height(SETTING).boxed()
}

/// A number setting: its name, its slider (held by the pointer) and its
/// value.
fn knob_row<'a>(k: usize, knob: &Knob, held: Option<usize>) -> Element<'a, Message> {
    let track = widgets::track(knob.share())
        .held(held == Some(k))
        .id(knob_id(k))
        .on_press(move |bounds, at| Message::Grab(Grab::SeqKnob(k, bounds), at));
    let control = row![
        container(track).width(Fill),
        text(knob.text())
            .size(size::LABEL)
            .font(look::font::numbers())
            .color(look::ink())
            .width(48.0)
            .align_x(Alignment::End),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed();
    named(knob.name(), control)
}

/// A choice setting: its name and its choices, the one it is lit.
fn choice_row<'a>(t: usize, knob: &Knob) -> Element<'a, Message> {
    let param = knob.param;
    let segments = knob.choices().iter().enumerate().map(|(i, c)| {
        widgets::segment(*c)
            .selected(i as f64 == knob.value)
            .on_press(grid(GridAction::Edit(Edit::track(
                t,
                TrackOp::Param {
                    param,
                    value: i as f64,
                },
            ))))
    });
    named(knob.name(), widgets::segmented(segments))
}
