//! A track's settings in its row unfolded in the Sequencer tab ([`view`]):
//! off the grid a line saying what it does; then what is not a number, a
//! line each ([`Line`]: its scale (a track of notes' is its foot's), its
//! instruments, a coin's degrees, its keyless notes, the jingle a jingle
//! inside plays), each item a step either way and, of a list, one added
//! or the last taken away; then its table's settings ([`knobs`]: a slider
//! each, or its choices), two a line. So every key a track's file may
//! hold is set here, in its roll, or in its head.

use iced::widget::{column, container, row, text, Column, Row, Space};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::editor::{grid, stepper};
use super::foot::scales;
use crate::core::sequencer::grid::GridAction;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets;
use crate::gui::widgets::sequencer::steps::summary;
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, TrackOp};
use crate::jingle::knobs::{knobs, Knob};
use crate::jingle::{Keyless, KeylessWord, Track};
use crate::view::sequencer::SeqView;

/// The line saying what a track off the grid does, over its settings.
const SUMMARY: f32 = 20.0;
/// A setting's line, and between two.
const SETTING: f32 = 26.0;
const SETTING_GAP: f32 = 2.0;
/// The settings of a table side by side on a line.
const ACROSS: usize = 2;
/// The most items a list grows to (a clink's degrees, keyless notes).
const MOST: usize = 8;
/// A keyless note turned on: the chord's lowest high note.
const KEYLESS_NOTE: f64 = 96.0;

/// The id of setting `k`'s slider.
pub fn knob_id(k: usize) -> String {
    format!("sequencer-knob-{k}")
}

/// What of a track is a line of its own, not a number or a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Line {
    /// Its scale (off the grid; a track of notes' is its foot's).
    Scale,
    /// A clink's or a shower's instruments.
    Instruments,
    /// A clink's or a shower's degrees.
    Degrees,
    /// What its notes play with no key known.
    Keyless,
    /// The jingle a jingle inside plays.
    Jingle,
}

/// `track`'s lines of their own, in their order. A climb goes up the
/// chord: its scale and its keyless notes are the chord's, none to choose
/// (the check holds it so).
fn lines(track: &Track) -> Vec<Line> {
    let notes = matches!(track, Track::Notes(_));
    let climb = matches!(track, Track::Climb(_));
    [
        (Line::Scale, !notes && !climb && track.scale().is_some()),
        (Line::Instruments, track.plays_many()),
        (Line::Degrees, track.degrees().is_some()),
        (Line::Keyless, !climb && track.keyless().is_some()),
        (Line::Jingle, matches!(track, Track::Jingle(_))),
    ]
    .into_iter()
    .filter_map(|(line, has)| has.then_some(line))
    .collect()
}

/// The settings' height for `track`: the line saying what it does (off
/// the grid), its lines of their own, its table's settings two a line.
pub fn height(track: &Track) -> f32 {
    let n = lines(track).len() + knobs(track).len().div_ceil(ACROSS);
    let rows = n as f32 * (SETTING + SETTING_GAP) - if n > 0 { SETTING_GAP } else { 0.0 };
    match track {
        Track::Notes(_) => rows,
        _ => SUMMARY + space::S + rows,
    }
}

/// The settings of the chosen track `t`.
pub fn view<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let mut rows = Column::<Element<'a, Message>>::new().spacing(SETTING_GAP);
    for which in lines(track) {
        rows = rows.push(line(s, t, track, which));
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

/// Track `t`'s line `which`.
fn line<'a>(s: &SeqView, t: usize, track: &Track, which: Line) -> Element<'a, Message> {
    let edit = move |op: TrackOp| grid(GridAction::Edit(Edit::track(t, op)));
    match which {
        Line::Scale => named("scale", scales(t, track.scale().unwrap_or_default())),
        Line::Instruments => {
            let now = track.instruments().to_vec();
            let first = s.instruments.get(..1).unwrap_or_default();
            let steps = (0..now.len()).map(|i| {
                let to = |by| {
                    let mut list = now.clone();
                    list[i] = stepped(&s.instruments, &now[i], by)?.clone();
                    Some(edit(TrackOp::Instruments(list)))
                };
                stepper("", now[i].clone(), to(-1), to(1))
            });
            let steps = steps.collect();
            let items = list(&now, first, steps, |list| edit(TrackOp::Instruments(list)));
            named("instruments", items)
        }
        Line::Degrees => {
            let now = track.degrees().unwrap_or_default().to_vec();
            let steps = (0..now.len()).map(|i| {
                let to = |by: i32| {
                    let mut list = now.clone();
                    list[i] += by;
                    Some(edit(TrackOp::Degrees(list)))
                };
                stepper("", now[i].to_string(), to(-1), to(1))
            });
            let steps = steps.collect();
            named(
                "degrees",
                list(&now, &[1], steps, |list| edit(TrackOp::Degrees(list))),
            )
        }
        Line::Keyless => named(
            "no key",
            keyless(t, track.keyless().cloned().unwrap_or_default()),
        ),
        Line::Jingle => {
            let Track::Jingle(sub) = track else {
                return named("plays", Space::new().boxed());
            };
            let to =
                |by| stepped(&s.inside, &sub.jingle, by).map(|j| edit(TrackOp::Jingle(j.clone())));
            named("plays", stepper("", sub.jingle.clone(), to(-1), to(1)))
        }
    }
}

/// The choice `by` steps from `now` among `choices` (round past either
/// end; one not among them steps to the first or the last).
pub(super) fn stepped<'c>(choices: &'c [String], now: &str, by: i32) -> Option<&'c String> {
    let n = choices.len() as i32;
    let k = match choices.iter().position(|c| c == now) {
        Some(at) => (at as i32 + by).rem_euclid(n.max(1)),
        None if by > 0 => 0,
        None => n - 1,
    };
    choices.get(usize::try_from(k).ok()?)
}

/// A list `now`, its items as `steps` shows them, then one added (its
/// last again, or `first` where it is empty; [`MOST`] at most) and its
/// last taken away (one left at least): each list made a message by
/// `edit`.
fn list<'a, T: Clone>(
    now: &[T],
    first: &[T],
    steps: Vec<Element<'a, Message>>,
    edit: impl Fn(Vec<T>) -> Message,
) -> Element<'a, Message> {
    let mut more = widgets::ghost("+").small();
    if let Some(last) = now.last().or(first.first()).filter(|_| now.len() < MOST) {
        more = more.on_press(edit([now, std::slice::from_ref(last)].concat()));
    }
    let mut less = widgets::ghost("−").small();
    if now.len() > 1 {
        less = less.on_press(edit(now[..now.len() - 1].to_vec()));
    }
    Row::with_children(steps)
        .push(Element::from(more))
        .push(Element::from(less))
        .spacing(space::S)
        .align_y(Alignment::Center)
        .boxed()
}

/// What track `t`'s notes play with no key known (`now`): nothing, the
/// chord's high notes, a note, or notes in turn (each a step either way,
/// one added or the last taken away).
fn keyless<'a>(t: usize, now: Keyless) -> Element<'a, Message> {
    let edit = move |k: Keyless| grid(GridAction::Edit(Edit::track(t, TrackOp::Keyless(k))));
    let notes = match &now {
        Keyless::Midi(m) => vec![*m],
        Keyless::Cycle(c) => c.clone(),
        Keyless::Word(_) => vec![KEYLESS_NOTE],
    };
    let kinds = [
        (Keyless::NONE, "nothing"),
        (Keyless::Word(KeylessWord::Chord), "the chord"),
        (Keyless::Midi(notes[0]), "a note"),
        (Keyless::Cycle(notes.clone()), "notes in turn"),
    ]
    .map(|(k, name)| {
        let same = kind(&k) == kind(&now);
        widgets::segment(name).selected(same).on_press(edit(k))
    });
    let mut line: Row<Element<'a, Message>> = Row::new()
        .spacing(space::M)
        .align_y(Alignment::Center)
        .push(widgets::segmented(kinds));
    let step = |i: usize, by: f64| {
        let mut to = notes.clone();
        to[i] = (to[i] + by).clamp(0.0, 127.0);
        to
    };
    match &now {
        Keyless::Midi(m) => {
            let to = |by| Some(edit(Keyless::Midi(step(0, by)[0])));
            line = line.push(stepper("", format!("{m}"), to(-1.0), to(1.0)));
        }
        Keyless::Cycle(c) => {
            let steps = (0..c.len()).map(|i| {
                let to = |by| Some(edit(Keyless::Cycle(step(i, by))));
                stepper("", format!("{}", c[i]), to(-1.0), to(1.0))
            });
            let steps = steps.collect();
            line = line.push(list(c, &[KEYLESS_NOTE], steps, |c| edit(Keyless::Cycle(c))));
        }
        Keyless::Word(_) => {}
    }
    line.boxed()
}

/// Which of the four kinds of keyless notes `k` is (nothing, the chord,
/// a note, notes in turn), by its place among them.
fn kind(k: &Keyless) -> usize {
    match k {
        Keyless::Word(KeylessWord::None) => 0,
        Keyless::Word(KeylessWord::Chord) => 1,
        Keyless::Midi(_) => 2,
        Keyless::Cycle(_) => 3,
    }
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
