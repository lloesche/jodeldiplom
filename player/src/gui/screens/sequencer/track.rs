//! A track's row in the Sequencer tab ([`view`]): folded, its one line of
//! steps; the track chosen unfolds it in its place (easing over
//! [`motion::UNFOLD`], its felt stretched like clay, the rows below sliding
//! down; the one unfolded before easing shut at the same time, its roll
//! only drawn while it folds: a press there edits nothing). Unfolded, its head
//! keeps its name, `M`, `S` and level, and right of them its controls take
//! its steps' place (its instrument a step either way and the patches it
//! plays in the theme heard through; its name written by the keys; Play it
//! alone, and from the cursor); under its head, on a track of notes (on
//! the grid, or timed by seconds), its piano roll
//! ([`sequencer::piano_roll`]: its columns the other rows', or its own
//! seconds) and its foot ([`foot`]: its scale, whether it follows a
//! transpose, the note under the cursor); then every track's settings
//! ([`settings`]). An instrument's patch is the Synth tab's to edit.

use std::rc::Rc;

use iced::animation::Easing;
use iced::widget::{column, container, row, stack, text, Row, Space};
use iced::{Alignment, Animation, Element, Fill, Padding, Widget as _};

use super::editor::{
    grid, hint, label, listen, play_from, row_id, widget_action, widget_view, ROLL,
};
use super::{foot, settings};
use crate::core::keymap::Op;
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::preview::Listen;
use crate::gui::look::{self, motion, size, space};
use crate::gui::widgets::sequencer::steps::ROW;
use crate::gui::widgets::sequencer::{self, roll, LABEL, PAD};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, TrackOp};
use crate::jingle::Track;
use crate::view::sequencer::SeqView;

/// The room under what a row unfolded holds.
const BOTTOM: f32 = space::S;

/// The id of the chosen track's Play alone.
pub const PLAY_TRACK: &str = "sequencer-play-track";

/// Track `track`'s row's height unfolded, whole: its head, then on a
/// track of notes its roll and its foot, then its settings.
pub fn height(track: &Track) -> f32 {
    let notes = track.notes().map_or(0.0, |n| {
        roll::height(n) + space::S + foot::height() + space::S
    });
    ROW + notes + settings::height(track) + BOTTOM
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
/// all the way, its foot and its settings once it is whole. Its widgets
/// are the same at every share (only their sizes change): what eases
/// between two frames swaps one for another only where its size changes
/// too.
fn unfolding<'a>(s: &SeqView, t: usize, share: f32) -> Element<'a, Message> {
    let Some(track) = s.jingle.tracks().get(t) else {
        return Space::new().boxed();
    };
    let share = share.clamp(0.0, 1.0);
    let view = widget_view(s);
    let lane = sequencer::lane(s.jingle.clone(), t, view, share > 0.0, widget_action);
    let chosen = s.track == Some(t);
    // The foot and the settings: their height once whole, none before.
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
    let settings = match chosen {
        true => settings::view(s, t, track),
        false => Space::new().boxed(),
    };
    let settings = container(settings)
        .height(whole(settings::height(track)))
        .clip(true);
    let below: Element<'a, Message> = match track.notes() {
        Some(n) => {
            let roll = sequencer::piano_roll(s.jingle.clone(), t, view, widget_action);
            let roll = container(roll).height(roll::height(n) * share).clip(true);
            let roll = if chosen { roll.id(ROLL) } else { roll };
            let foot = match chosen {
                true => foot::view(s, t, n),
                false => Space::new().boxed(),
            };
            let foot = container(foot).height(whole(foot::height())).clip(true);
            column![roll, foot, settings].spacing(space::S).boxed()
        }
        None => settings.boxed(),
    };
    let tall = ROW + share * (height(track) - ROW);
    container(stack![lane, column![head, below]].height(tall))
        .id(row_id(t))
        .width(Fill)
        .height(tall)
        .boxed()
}

/// The chosen track's controls, in its head right of its name: its
/// instrument a step either way (a track of one) and the patches it plays
/// in the theme heard through; its name written by the keys (pressed:
/// "Rename", or "Name it" while it has none); Play it alone and from the
/// cursor.
fn controls<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let mut line: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    let now = track.instrument().filter(|_| !track.plays_many());
    if let Some(now) = now {
        line = line.push(instrument(s, t, now));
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

/// Track `t`'s one instrument `now` a step either way among the library's
/// (one not among them, a file's own, steps to the first or the last).
fn instrument<'a>(s: &SeqView, t: usize, now: &str) -> Element<'a, Message> {
    let to = |by: i32| {
        let next = settings::stepped(&s.instruments, now, by)?;
        let op = TrackOp::Instruments(vec![next.clone()]);
        Some(grid(GridAction::Edit(Edit::track(t, op))))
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
