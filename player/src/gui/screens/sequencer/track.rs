//! A track's row in the Sequencer tab ([`view`]): folded, its one line of
//! steps; the track chosen unfolds it in its place (easing over
//! [`motion::UNFOLD`], its felt stretched like clay, the rows below sliding
//! down; the one unfolded before easing shut at the same time, its roll
//! only drawn while it folds: a press there edits nothing). Unfolded, its head
//! keeps its name, `M`, `S` and level, and right of them its controls take
//! its steps' place (its instrument a step either way and the patches it
//! plays in the theme heard through; its name written by the keys; Play it
//! alone, and from the cursor); under its head, on the grid, its piano
//! roll ([`sequencer::piano_roll`], its columns the other rows') and its
//! foot (its scale and whether it follows a transpose, on a pitched track;
//! the note under the cursor: fixed or a range, held or as its patch holds
//! it, its velocity); off the grid its settings as sliders and choices. An
//! instrument's patch is the Synth tab's to edit.

use std::rc::Rc;

use iced::animation::Easing;
use iced::widget::{column, container, row, stack, text, Column, Row, Space};
use iced::{Alignment, Animation, Element, Fill, Padding, Widget as _};

use super::editor::{
    grid, hint, label, listen, play_from, row_id, widget_action, widget_view, ROLL,
};
use crate::core::keymap::Op;
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::preview::Listen;
use crate::gui::look::{self, height, motion, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets::sequencer::steps::{summary, ROW};
use crate::gui::widgets::sequencer::{self, roll, LABEL, PAD};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, NoteOp, TrackOp};
use crate::jingle::knobs::{knobs, Knob};
use crate::jingle::{Degree, Notes, Scale, Track};
use crate::view::sequencer::SeqView;

/// The roll's foot, one line: a segmented control's height, the tallest
/// on it.
const FOOT: f32 = height::CHIP + 6.0;
/// The line saying what a track off the grid does, over its settings.
const SUMMARY: f32 = 20.0;
/// A setting's row, and between two.
const SETTING: f32 = 26.0;
const SETTING_GAP: f32 = 2.0;
/// The room under what a row unfolded holds.
const BOTTOM: f32 = space::S;

/// The id of setting `k`'s slider.
pub fn knob_id(k: usize) -> String {
    format!("sequencer-knob-{k}")
}

/// The id of the chosen track's Play alone.
pub const PLAY_TRACK: &str = "sequencer-play-track";
/// The id of the chosen track's transposes switch.
pub const TRANSPOSES: &str = "sequencer-transposes";

/// Track `track`'s row's height unfolded, whole: its head, then on the
/// grid its roll and its foot, off it its settings.
pub fn height(track: &Track) -> f32 {
    let below = match track.grid() {
        Some(n) => roll::height(n) + space::S + FOOT,
        None => settings_height(knobs(track).len()),
    };
    ROW + below + BOTTOM
}

/// The settings' height for `n` of them, the line over them included.
fn settings_height(n: usize) -> f32 {
    let rows = n as f32 * (SETTING + SETTING_GAP) - if n > 0 { SETTING_GAP } else { 0.0 };
    SUMMARY + space::S + rows
}

/// Track `t`'s row: unfolded while it is the one chosen, folded else,
/// easing from one to the other as it changes. Anew, at rest, for another
/// jingle or a track added or taken away: the rows are told apart by their
/// places, and a place then holds another track.
pub fn view<'a>(s: Rc<SeqView>, t: usize) -> Element<'a, Message> {
    let open = f32::from(u8::from(s.track == Some(t)));
    let tracks = (s.jingle.name.clone(), s.jingle.tracks().len());
    iced::widget::transition(
        open,
        move || {
            Animation::new(open)
                .duration(motion::UNFOLD)
                .easing(Easing::EaseInOutCubic)
        },
        move |unfolded: &Animation<f32>, at| unfolding(&s, t, unfolded.interpolate(at)),
    )
    .key(tracks)
    .boxed()
}

/// Track `t`'s row `share` of the way unfolded (0 folded, 1 whole): its
/// felt and roll stretched so far; the head's controls the chosen track's
/// all the way, its foot or its settings once it is whole. Its widgets are
/// the same at every share (only their sizes change): what eases between
/// two frames swaps one for another only where its size changes too.
fn unfolding<'a>(s: &SeqView, t: usize, share: f32) -> Element<'a, Message> {
    let Some(track) = s.jingle.tracks().get(t) else {
        return Space::new().boxed();
    };
    let share = share.clamp(0.0, 1.0);
    let view = widget_view(s);
    let lane = sequencer::lane(s.jingle.clone(), t, view, share > 0.0, widget_action);
    let chosen = s.track == Some(t);
    // The foot or the settings: their height once whole, none before.
    let whole = |h: f32| if chosen && share >= 1.0 { h } else { 0.0 };
    let head: Element<'a, Message> = match chosen {
        true => row![Space::new().width(LABEL), controls(s, t, track)]
            .padding(Padding {
                right: PAD,
                ..Padding::ZERO
            })
            .height(ROW)
            .align_y(Alignment::Center)
            .boxed(),
        false => Space::new().height(ROW).boxed(),
    };
    let below: Element<'a, Message> = match track.grid() {
        Some(n) => {
            let roll = sequencer::piano_roll(s.jingle.clone(), t, view, widget_action);
            let roll = container(roll).height(roll::height(n) * share).clip(true);
            let roll = if chosen { roll.id(ROLL) } else { roll };
            let foot = match chosen {
                true => foot(s, t, n),
                false => Space::new().boxed(),
            };
            let foot = container(foot).height(whole(FOOT)).clip(true);
            column![roll, foot].spacing(space::S).boxed()
        }
        None => {
            let settings = match chosen {
                true => settings(s, t, track),
                false => Space::new().boxed(),
            };
            let tall = whole(settings_height(knobs(track).len()));
            container(settings).height(tall).clip(true).boxed()
        }
    };
    let tall = ROW + share * (height(track) - ROW);
    container(stack![lane, column![head, below]].height(tall))
        .id(row_id(t))
        .width(Fill)
        .height(tall)
        .boxed()
}

/// The chosen track's controls, in its head right of its name: its
/// instrument a step either way and the patches it plays in the theme
/// heard through; its name written by the keys (pressed: "Rename", or
/// "Name it" while it has none); Play it alone and from the cursor.
fn controls<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let edit = |op: TrackOp| grid(GridAction::Edit(Edit::track(t, op)));
    let mut line: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    let steps = matches!(track, Track::Notes(_) | Track::Trail(_) | Track::Climb(_));
    let now = track.instrument().filter(|_| steps);
    if let Some(now) = now {
        line = line.push(instrument(s, now, edit));
    }
    let plays = now
        .filter(|now| !s.plays.is_empty() && !(s.plays.len() == 1 && s.plays[0] == *now))
        .map(|_| format!("plays {}", s.plays.join(" + ")))
        .unwrap_or_default();
    line = line.push(
        label(plays)
            .width(Fill)
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .boxed(),
    );
    let named: Element<'a, Message> = match &s.naming {
        Some(draft) => text(format!("{draft}▏"))
            .size(size::BODY)
            .color(look::accent())
            .boxed(),
        None => Element::from(
            widgets::ghost(if track.name().is_some() {
                "Rename"
            } else {
                "Name it"
            })
            .small()
            .id("sequencer-name")
            .on_press(grid(GridAction::Name)),
        ),
    };
    let alone = widgets::secondary("Alone")
        .leading(Icon::Play)
        .small()
        .key(hint(Op::SeqPlayTrack))
        .id(PLAY_TRACK)
        .on_press(listen(Listen::Track(Some(t))));
    line.push(named)
        .push(Element::from(alone))
        .push(play_from())
        .boxed()
}

/// The track's instrument `now` a step either way among the library's
/// (one not among them, a file's own, steps to the first or the last).
fn instrument<'a>(
    s: &SeqView,
    now: &str,
    edit: impl Fn(TrackOp) -> Message,
) -> Element<'a, Message> {
    let choices = &s.instruments;
    let to = |by: i32| {
        let n = choices.len() as i32;
        let at = choices.iter().position(|i| i == now);
        let k = match (at, by > 0) {
            (Some(at), _) => (at as i32 + by).rem_euclid(n),
            (None, true) => 0,
            (None, false) => n - 1,
        };
        choices
            .get(k as usize)
            .map(|i| edit(TrackOp::Instrument(i.clone())))
    };
    let step = |said: &'static str, id: &'static str, by: i32| {
        let mut b = widgets::ghost(said).small().id(id);
        if let Some(m) = to(by) {
            b = b.on_press(m);
        }
        Element::from(b)
    };
    row![
        step("‹", "sequencer-instrument-back", -1),
        text(now.to_owned()).size(size::BODY).color(look::ink()),
        step("›", "sequencer-instrument-on", 1),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .boxed()
}

/// The roll's foot for the chosen track `t` (its notes `n`), one line: on
/// a pitched track its scale and whether it follows a transpose; the note
/// under the cursor (cut where the line ends). One height, a note shown or
/// not: nothing jumps.
fn foot<'a>(s: &SeqView, t: usize, n: &Notes) -> Element<'a, Message> {
    let edit = |op: TrackOp| grid(GridAction::Edit(Edit::track(t, op)));
    let mut line: Row<Element<'a, Message>> =
        Row::new().spacing(space::M).align_y(Alignment::Center);
    if n.drum.is_none() {
        let scales = [
            (Scale::Diatonic, "diatonic"),
            (Scale::Pentatonic, "pentatonic"),
            (Scale::Chord, "chord"),
        ]
        .map(|(scale, name)| {
            widgets::segment(name)
                .selected(n.scale == scale)
                .on_press(edit(TrackOp::Scale(scale)))
        });
        let follows = widgets::chip("follows transpose")
            .small()
            .lit(n.transposes.then_some(look::accent()))
            .id(TRANSPOSES)
            .on_press(edit(TrackOp::Transposes(!n.transposes)));
        line = line
            .push(widgets::segmented(scales))
            .push(Element::from(follows));
    }
    line.push(
        container(note_panel(s, t, n))
            .width(Fill)
            .clip(true)
            .boxed(),
    )
    .height(FOOT)
    .padding(Padding::from([0.0, space::M]))
    .boxed()
}

/// The note under the cursor in the roll of track `t` (its notes `n`):
/// fixed or a range (its lowest and highest a step either way, within its
/// scale's rows), held or as its patch holds it, its velocity a step
/// either way.
fn note_panel<'a>(s: &SeqView, t: usize, n: &Notes) -> Element<'a, Message> {
    let Some((k, note)) = s.note else {
        return text("A note under the cursor shows here: its pitch, how long, how hard")
            .size(size::CAPTION)
            .color(look::faint_ink())
            .boxed();
    };
    let edit = |op: NoteOp| grid(GridAction::Edit(Edit::note(t, k, op)));
    let mut bar: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    if let Some(d) = note.degree {
        let top = n.scale.top();
        let (low, high) = d.span();
        let range = matches!(d, Degree::Between(_));
        let to = |degree: Degree| edit(NoteOp::Degree(degree));
        let toggle = if range {
            to(Degree::Of(low))
        } else {
            to(Degree::Between([low, (low + 2).min(top)]))
        };
        bar = bar.push(Element::from(
            widgets::chip(if range { "range" } else { "fixed" })
                .small()
                .lit(range.then_some(look::accent()))
                .id("sequencer-note-range")
                .on_press(toggle),
        ));
        if range {
            bar = bar
                .push(degree_stepper("", low, |v| to(Degree::Between([v, high]))))
                .push(degree_stepper("–", high, |v| {
                    to(Degree::Between([low, v]))
                }));
        }
    }
    let held = Notes::held(&note);
    bar = bar.push(Element::from(
        widgets::chip(match held {
            Some(l) => format!("held {l}"),
            None => "one-shot".into(),
        })
        .small()
        .on_press(edit(NoteOp::Stretch(match held {
            Some(_) => None,
            None => Some(s.span.res),
        }))),
    ));
    let vel = |v: f64| edit(NoteOp::Vel((v * 20.0).round() / 20.0));
    bar = bar
        .push(Element::from(
            widgets::ghost("−").small().on_press(vel(note.vel - 0.05)),
        ))
        .push(
            text(format!("{:.2}", note.vel))
                .size(size::LABEL)
                .font(look::font::numbers())
                .boxed(),
        )
        .push(Element::from(
            widgets::ghost("+").small().on_press(vel(note.vel + 0.05)),
        ));
    container(bar.wrap()).boxed()
}

/// `name` and a degree `value` with a step either way.
fn degree_stepper<'a>(
    name: &'static str,
    value: i32,
    to: impl Fn(i32) -> Message,
) -> Element<'a, Message> {
    row![
        label(name),
        Element::from(widgets::ghost("‹").small().on_press(to(value - 1))),
        text(value.to_string())
            .size(size::LABEL)
            .font(look::font::numbers()),
        Element::from(widgets::ghost("›").small().on_press(to(value + 1))),
    ]
    .spacing(space::XS)
    .align_y(Alignment::Center)
    .boxed()
}

/// The chosen track `t` off the grid: what it does, and its settings (a
/// slider each, or its choices).
fn settings<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let rows = s.knobs.iter().enumerate().fold(
        Column::<Element<'a, Message>>::new().spacing(SETTING_GAP),
        |c, (k, knob)| {
            let row = match knob.choices() {
                [] => knob_row(k, knob, s.dragging),
                _ => choice_row(t, knob),
            };
            c.push(row)
        },
    );
    let said = text(summary(track))
        .size(size::BODY)
        .color(look::dim_ink())
        .height(SUMMARY)
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End);
    container(column![said, rows].spacing(space::S))
        .padding(Padding::from([0.0, space::M]))
        .width(Fill)
        .boxed()
}

/// A setting's name before its control.
fn named<'a>(knob: &Knob, control: Element<'a, Message>) -> Element<'a, Message> {
    let name = text(knob.name())
        .size(size::LABEL)
        .color(look::dim_ink())
        .wrapping(text::Wrapping::None)
        .width(96.0);
    row![name, container(control).width(Fill)]
        .spacing(space::S)
        .height(SETTING)
        .align_y(Alignment::Center)
        .boxed()
}

/// A number setting's row: its slider (held by the pointer) and value.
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
    named(knob, control)
}

/// A choice setting's row: its choices, the one it is lit.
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
    named(knob, widgets::segmented(segments))
}
