//! A track of notes' foot under its roll in the Sequencer tab ([`view`]):
//! one line of the track's own (its scale and whether it follows a
//! transpose, on a pitched track), then the note under the cursor on two
//! (its pitch, fixed or a range, and its length: held or as its patch
//! holds it, on the grid in ticks or bars, timed by seconds in
//! milliseconds; then how hard, where across, its detune and its mono
//! patch's voice). One height, a note shown or not: nothing jumps.

use iced::widget::{column, container, text, Row, Space};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::editor::{grid, stepper};
use crate::core::sequencer::grid::GridAction;
use crate::gui::look::{self, height, size, space};
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, NoteOp, TrackOp};
use crate::jingle::{Degree, Len, Notes, Scale, Time};
use crate::view::sequencer::SeqView;

/// A line of the foot: a segmented control's height, the tallest on it.
pub const LINE: f32 = height::CHIP + 6.0;

/// The id of the chosen track's transposes switch.
pub const TRANSPOSES: &str = "sequencer-transposes";

/// The foot's height: its three lines, a little apart.
pub fn height() -> f32 {
    3.0 * LINE + 2.0 * space::XS
}

/// The foot of the chosen track `t` (its notes `n`).
pub fn view<'a>(s: &SeqView, t: usize, n: &Notes) -> Element<'a, Message> {
    let edit = |op: TrackOp| grid(GridAction::Edit(Edit::track(t, op)));
    let mut own: Row<Element<'a, Message>> =
        Row::new().spacing(space::M).align_y(Alignment::Center);
    if n.drum.is_none() {
        let follows = widgets::chip("follows transpose")
            .small()
            .lit(n.transposes.then_some(look::accent()))
            .id(TRANSPOSES)
            .on_press(edit(TrackOp::Transposes(!n.transposes)));
        own = own.push(scales(t, n.scale)).push(Element::from(follows));
    }
    let [pitch, how] = note_lines(s, t, n);
    column![line(own.boxed()), line(pitch), line(how)]
        .spacing(space::XS)
        .padding(Padding::from([0.0, space::M]))
        .boxed()
}

/// `content` a line of the foot, cut where it ends.
fn line<'a>(content: Element<'a, Message>) -> Element<'a, Message> {
    container(content)
        .width(Fill)
        .height(LINE)
        .align_y(Alignment::Center)
        .clip(true)
        .boxed()
}

/// Track `t`'s scale `now` among the three: one pressed is its scale.
pub fn scales<'a>(t: usize, now: Scale) -> Element<'a, Message> {
    let scales = [
        (Scale::Diatonic, "diatonic"),
        (Scale::Pentatonic, "pentatonic"),
        (Scale::Chord, "chord"),
    ]
    .map(|(scale, name)| {
        widgets::segment(name)
            .selected(now == scale)
            .on_press(grid(GridAction::Edit(Edit::track(
                t,
                TrackOp::Scale(scale),
            ))))
    });
    widgets::segmented(scales)
}

/// The note under the cursor in the roll of track `t` (its notes `n`), on
/// two lines: its pitch (fixed or a range, its lowest and highest a step
/// either way within its scale's rows) and its length; how hard, where
/// across, its detune and its voice, each a step either way.
fn note_lines<'a>(s: &SeqView, t: usize, n: &Notes) -> [Element<'a, Message>; 2] {
    let Some((k, note)) = s.note else {
        let said = text("A note under the cursor shows here: its pitch, how long, how hard")
            .size(size::CAPTION)
            .color(look::faint_ink());
        return [said.boxed(), Space::new().boxed()];
    };
    let edit = |op: NoteOp| grid(GridAction::Edit(Edit::note(t, k, op)));
    let mut pitch: Row<Element<'a, Message>> =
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
        pitch = pitch.push(Element::from(
            widgets::chip(if range { "range" } else { "fixed" })
                .small()
                .lit(range.then_some(look::accent()))
                .id("sequencer-note-range")
                .on_press(toggle),
        ));
        if range {
            let both = |a: i32, b: i32| Some(to(Degree::Between([a, b])));
            pitch = pitch
                .push(stepper(
                    "",
                    low.to_string(),
                    both(low - 1, high),
                    both(low + 1, high),
                ))
                .push(stepper(
                    "–",
                    high.to_string(),
                    both(low, high - 1),
                    both(low, high + 1),
                ));
        }
    }
    let span = s.span.on(n);
    let held = n.time.held(&note);
    let first = match n.time {
        Time::Grid => span.res,
        Time::Secs => span.beat(),
    };
    let said = match (held, n.time) {
        (Some(l), Time::Grid) => format!("held {l}"),
        (Some(l), Time::Secs) => format!("held {l} ms"),
        (None, _) => "one-shot".into(),
    };
    pitch = pitch.push(Element::from(
        widgets::chip(said)
            .small()
            .id("sequencer-note-held")
            .on_press(edit(NoteOp::Stretch(match held {
                Some(_) => None,
                None => Some(first),
            }))),
    ));
    if let (Some(_), Time::Grid) = (held, n.time) {
        let bars = matches!(note.len, Some(Len::Bars { .. }));
        pitch = pitch.push(Element::from(
            widgets::chip("in bars")
                .small()
                .lit(bars.then_some(look::accent()))
                .id("sequencer-note-bars")
                .on_press(edit(NoteOp::Bars(!bars))),
        ));
    }
    let by = |v: f64, step: f64, op: fn(f64) -> NoteOp| {
        let on = |v: f64| Some(edit(op((v / step).round() * step)));
        (on(v - step), on(v + step))
    };
    let (soft, hard) = by(note.vel, 0.05, NoteOp::Vel);
    let (left, right) = by(note.pan, 0.05, NoteOp::Pan);
    let (flat, sharp) = by(note.detune, 0.01, NoteOp::Detune);
    let voice = |v: u8| Some(edit(NoteOp::Line(v)));
    let how = Row::new()
        .spacing(space::L)
        .align_y(Alignment::Center)
        .push(stepper("vel", format!("{:.2}", note.vel), soft, hard))
        .push(stepper("pan", format!("{:+.2}", note.pan), left, right))
        .push(stepper(
            "detune",
            format!("{:+.2}", note.detune),
            flat,
            sharp,
        ))
        .push(stepper(
            "voice",
            note.line.to_string(),
            note.line.checked_sub(1).and_then(voice),
            note.line.checked_add(1).and_then(voice),
        ));
    [pitch.boxed(), how.boxed()]
}
