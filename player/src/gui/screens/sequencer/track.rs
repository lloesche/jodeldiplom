//! The Sequencer tab's track chosen: its bar (its name, written by the
//! keys; its instrument a step either way and the patches it plays in the
//! theme heard through; whether it follows a transpose; Play it alone, and
//! from the cursor; a track added; taken away; its scale and level), then
//! on the grid its piano roll ([`sequencer::piano_roll`], the rest of the
//! height) with the note under the cursor's panel (fixed or a range, held
//! or as its patch holds it, its velocity); off the grid its settings as
//! sliders and choices. An instrument's patch is the Synth tab's to edit.

use iced::widget::{column, container, row, text, Column, Row, Space};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::editor::{
    add_track, grid, hint, keys_said, label, listen, play_from, widget_action, ROLL,
};
use crate::core::keymap::Op;
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::preview::Listen;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::Grab;
use crate::gui::widgets::sequencer::{self, View};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, NoteOp, TrackOp};
use crate::jingle::knobs::{Knob, LEVEL};
use crate::jingle::{Degree, Notes, Scale, Track};
use crate::view::sequencer::SeqView;

/// The note's panel under the roll: its chips' line.
const NOTE_PANEL: f32 = crate::gui::look::height::SMALL_CONTROL;

/// The id of setting `k`'s slider.
pub fn knob_id(k: usize) -> String {
    format!("sequencer-knob-{k}")
}

/// The id of the chosen track's Play alone.
pub const PLAY_TRACK: &str = "sequencer-play-track";
/// The id of the chosen track's transposes switch.
pub const TRANSPOSES: &str = "sequencer-transposes";

/// The chosen track's bar: its name (written by the keys), its
/// instrument a step either way and the patches it plays in the theme
/// heard through, whether it follows a transpose, Play it alone and from
/// the cursor, a track added, taken away; under it its scale (on the
/// grid) and its level (a track of notes').
pub fn bar<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let edit = |op: TrackOp| grid(GridAction::Edit(Edit::track(t, op)));
    let named: Element<'a, Message> = match &s.naming {
        Some(draft) => text(format!("{draft}▏"))
            .size(size::BODY)
            .color(look::accent())
            .boxed(),
        None => {
            // Unnamed: a faint invitation, not a value said missing.
            let (said, faint) = match track.name() {
                Some(name) => (name.to_owned(), 1.0),
                None => ("Name this track".to_owned(), 0.55),
            };
            Element::from(
                widgets::ghost(said)
                    .small()
                    .opacity(faint)
                    .id("sequencer-name")
                    .on_press(grid(GridAction::Name)),
            )
        }
    };
    let mut first: Row<Element<'a, Message>> =
        row![named].spacing(space::S).align_y(Alignment::Center);
    let steps = matches!(track, Track::Notes(_) | Track::Trail(_) | Track::Climb(_));
    if let Some(now) = track.instrument().filter(|_| steps) {
        first = first.push(instrument(s, now, edit));
    }
    // A pitched track's: a drum has no degrees to move.
    if let Some(n) = track_notes(track).filter(|n| n.drum.is_none()) {
        first = first.push(Element::from(
            widgets::chip("follows transpose")
                .small()
                .lit(n.transposes.then_some(look::accent()))
                .id(TRANSPOSES)
                .on_press(edit(TrackOp::Transposes(!n.transposes))),
        ));
    }
    let alone = widgets::secondary("Alone")
        .leading(Icon::Play)
        .small()
        .key(hint(Op::SeqPlayTrack))
        .id(PLAY_TRACK)
        .on_press(listen(Listen::Track(Some(t))));
    first = first
        .push(Space::new().width(Fill).boxed())
        .push(Element::from(alone))
        .push(play_from())
        .push(add_track())
        .push(Element::from(
            widgets::ghost("Take away")
                .small()
                .id("sequencer-remove")
                .on_press(edit(TrackOp::Remove)),
        ));
    let mut second: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    if let Some(n) = track.grid().filter(|n| n.drum.is_none()) {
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
        second = second.push(widgets::segmented(scales));
    }
    if let Some(level) = s.knobs.get(LEVEL).filter(|_| track.grid().is_some()) {
        second = second.push(
            container(knob_row(LEVEL, level, s.dragging))
                .width(Fill)
                .boxed(),
        );
    }
    column![first, second].spacing(space::XS).boxed()
}

/// The track of notes `track` is, if it is one (on the grid or timed by
/// seconds).
fn track_notes(track: &Track) -> Option<&Notes> {
    match track {
        Track::Notes(n) => Some(n),
        _ => None,
    }
}

/// The track's instrument `now` a step either way among the library's
/// (one not among them, a file's own, steps to the first or the last),
/// and the patches it plays in the theme heard through.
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
    let mut line = row![
        step("‹", "sequencer-instrument-back", -1),
        text(now.to_owned()).size(size::BODY).color(look::ink()),
        step("›", "sequencer-instrument-on", 1),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let plays_itself = s.plays.len() == 1 && s.plays[0] == now;
    if !s.plays.is_empty() && !plays_itself {
        line = line.push(label(format!("plays {}", s.plays.join(" + "))).boxed());
    }
    line.boxed()
}

/// The chosen track: on the grid its roll (the rest of the height), the
/// note's panel and the keys said; off it its settings.
pub fn body<'a>(s: &SeqView, view: View, t: usize, track: &Track) -> Element<'a, Message> {
    match track.grid() {
        Some(_) => column![
            container(sequencer::piano_roll(
                s.jingle.clone(),
                t,
                view,
                widget_action
            ))
            .id(ROLL)
            .height(Fill),
            // One height, a note shown or not: the roll above never jumps.
            container(note_panel(s, t, track))
                .height(NOTE_PANEL)
                .align_y(Alignment::Center)
                .clip(true),
            keys_said(s),
        ]
        .spacing(space::S)
        .height(Fill)
        .boxed(),
        None => settings(s, t, track),
    }
}

/// The note under the cursor in the roll: fixed or a range (its lowest
/// and highest a step either way, within its scale's rows), held or as its
/// patch holds it, its velocity a step either way.
fn note_panel<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let Some((k, n)) = s.note else {
        return text("A note under the cursor shows here: its pitch, how long, how hard")
            .size(size::CAPTION)
            .color(look::faint_ink())
            .boxed();
    };
    let edit = |op: NoteOp| grid(GridAction::Edit(Edit::note(t, k, op)));
    let mut bar: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    if let (Some(d), Some(rows)) = (n.degree, track.grid()) {
        let top = rows.scale.top();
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
    let held = Notes::held(&n);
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
            widgets::ghost("−").small().on_press(vel(n.vel - 0.05)),
        ))
        .push(
            text(format!("{:.2}", n.vel))
                .size(size::LABEL)
                .font(look::font::numbers())
                .boxed(),
        )
        .push(Element::from(
            widgets::ghost("+").small().on_press(vel(n.vel + 0.05)),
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

/// A track off the grid: what it does, and its settings (a slider each,
/// or its choices).
fn settings<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let rows = s.knobs.iter().enumerate().fold(
        Column::<Element<'a, Message>>::new().spacing(2.0),
        |c, (k, knob)| {
            let row = match knob.choices() {
                [] => knob_row(k, knob, s.dragging),
                _ => choice_row(t, knob),
            };
            c.push(row)
        },
    );
    let card = widgets::card(rows)
        .padding(Padding::from([space::S, space::M]))
        .width(Fill);
    column![
        text(sequencer::steps::summary(track))
            .size(size::BODY)
            .color(look::dim_ink()),
        text("Its settings (not a grid of notes)")
            .size(size::CAPTION)
            .color(look::faint_ink()),
        card,
    ]
    .spacing(space::S)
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
        .height(26.0)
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
