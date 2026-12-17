//! Karaoke mode's Edit Mode in the window's own widgets, over the stage
//! ([`crate::core::karaoke::edit`]; the stage draws its fog and takes the
//! presses on the words and the lines: [`crate::gui::stage::edit`]):
//!
//! - along the top, a band of felt ([`bar`]): Inspect, the song's versions
//!   ([`versions`]: the draft or a take shown read only, their list under
//!   it) and what the draft is, Use this while a take shows, undo and redo,
//!   Revert, Save and Done, and where the playhead is (its time and bar);
//! - at its foot, over the waveform, the ruler ([`ruler`]: the bars'
//!   numbers and the times, Inspect open or not);
//! - under it, the voice's waveform with its melody and its words, scrolling
//!   with the song ([`strip`]: the Karaoke tab's voice lane, drawn by the
//!   window's lanes); both slide in from the top as it comes on and out as
//!   it goes ([`crate::core::karaoke::edit::shown`]);
//! - over the pill box, the labels' palette ([`labels`]); while a pill is
//!   held, dotted guides at its edges down Inspect ([`inspect::panel`]);
//! - the stretch marked over the waveform and Inspect's rows, a left drag
//!   there marking one or carrying it onto the pill lane ([`inspect::panel`]);
//! - a text field over the word or the line being written ([`FIELD`],
//!   where the stage drew it);
//! - its question on a card of felt in the middle ([`question`]): leaving
//!   with edits not saved (Save, Discard, Keep editing), or Revert.

use iced::mouse::Cursor;
pub(crate) mod inspect;
mod labels;
mod ruler;
use iced::widget::{column, container, mouse_area, opaque, pin, row, text, Row, Space, Stack};
use iced::{Alignment, Color, Element, Fill, Padding, Rectangle, Size, Widget as _};

use crate::core::karaoke::edit::{
    self, Ask, Current, EditAct, EditShown, Primary, Showing, ASK_LEAVE,
};
use crate::core::keymap::{self, Context, Op};
use crate::core::{Action, State};
use crate::gui::lanes::{LaneSpot, Metrics, Part, Rows};
use crate::gui::look::{self, size, space};
use crate::gui::stage::Axis;
use crate::gui::stage_view::StageView;
use crate::gui::widgets::{self, button, choices, Icon};
use crate::gui::window::Message;

/// The name the window focuses the text field by.
pub const FIELD: &str = "karaoke-edit-field";
/// The band's height, in points: a small button and its air.
pub const BAR: f32 = look::height::SMALL_CONTROL + 2.0 * space::S;
/// The air over the band and between it and the waveform, in points (the
/// ruler lies in it and over the foot of the band's felt: [`ruler::RULER`]).
const AIR: f32 = space::S;
/// How opaque the band's felt is.
const FELT: f32 = 0.9;
/// The lowest the waveform is, in points (in a window too short for it
/// over the lane, the palette under it reaches into the glass's air over
/// the words).
const LEAST_STRIP: f32 = 20.0;
/// The question's card's width, in points.
const CARD: f32 = 460.0;
/// The versions' list at least this wide, in points.
const VERSIONS: f32 = 220.0;
/// Under this width, in points, the band is short of room for its words:
/// Inspect shows as its icon, undo and redo are their keys alone, and Done
/// shows without its key.
const NARROW: f32 = 560.0;
/// The least width of the text field, in points.
const LEAST_FIELD: f32 = 140.0;

/// The waveform's place in a window `height` points high, in points: its
/// top and its height (Edit Mode all the way in). It and the labels'
/// palette under it fit over the lane's glass where Karaoke mode lays it
/// ([`crate::gui::stage::GLASS_TOP`]): with Inspect closed nothing of the
/// lane moves for them.
fn strip_place(height: f32) -> (f32, f32) {
    let top = AIR + BAR + AIR;
    let floor = height * crate::gui::stage::GLASS_TOP - labels::PALETTE - AIR;
    (top, (floor - top).max(LEAST_STRIP))
}

/// How far up the band and the waveform are, in points, Edit Mode
/// `shown` of the way in: all of them out of the window at 0.
fn lifted(height: f32, shown: f32) -> f32 {
    let (top, high) = strip_place(height);
    (1.0 - shown.clamp(0.0, 1.0)) * (top + high + AIR)
}

/// Edit Mode's waveform where `panels` lays it in a window at `scale`
/// pixels a point, painted at `metrics`, `heard` seconds into the song: the
/// voice's lane of the song Karaoke mode is about, its melody and its
/// words, as far in as Edit Mode is (its top cut off by the window's while
/// it slides in or out), laid by Edit Mode's time map `axis` (stretching
/// where the pill lane does). None while Edit Mode neither shows nor goes,
/// before the stage laid its lane, or the song has no stems to show.
pub fn strip(
    state: &State,
    (panels, scale): (&inspect::Panels, f32),
    metrics: Metrics,
    (heard, axis): (f64, Option<&Axis>),
) -> Option<LaneSpot> {
    let shown = edit::shown(state);
    if shown <= 0.0 || !crate::core::karaoke::in_mode(state) {
        return None;
    }
    let index = crate::core::karaoke::song_index(state)?;
    let (top, high) = panels.wave();
    let px = |points: f32| (points * scale).round().max(0.0) as usize;
    let lanes = panels.lanes();
    let (x0, x1) = (px(lanes.0), px(lanes.1));
    let full = px(high);
    let above = px((-top).max(0.0)).min(full);
    let y = px(top.max(0.0));
    if full <= above || x1 <= x0 {
        return None;
    }
    let rect = (x0, y, x1 - x0, full - above);
    let (cw, ch) = (metrics.cell.0.max(1), metrics.cell.1.max(1));
    let letters = (rect.2 / cw).min(usize::from(u16::MAX)) as u16;
    let rows = (full / ch).min(usize::from(u16::MAX)) as u16;
    let mut plot = crate::view::karaoke::voice_plot_of(state, index, (letters, rows), heard)?;
    if let Some(e) = edit::edit_mode(state) {
        plot.lyrics = Some(e.waveform.clone());
        if panels.is_open() {
            plot.lines = crate::core::lanes::WordLines::INSPECT;
        }
        let axis = axis?;
        (plot.start, plot.end) = axis.grid(lanes);
        plot.warp = axis.warp();
        plot.follow = None;
    }
    Some(LaneSpot {
        rect,
        part: Part::Wave(Box::new(plot), Rows { above, full }),
    })
}

/// What a press asks of Edit Mode.
fn act(what: EditAct) -> Message {
    Message::Act(Action::KaraokeEdit(what))
}

/// What a press does: `op`, as its key does.
fn op(op: Op) -> Message {
    Message::Act(Action::Op(op))
}

/// Edit Mode over the stage (`stage`, a window of `size` points), while it
/// shows: its band and the room for its waveform, the field over what is
/// written, its question.
pub fn view<'a>(
    state: &State,
    (stage, carried): (&StageView, Option<crate::gui::pointer::Carried>),
    size: Size,
) -> Element<'a, Message> {
    let Some(shown) = edit::view(state) else {
        return Space::new().boxed();
    };
    let axis = stage.axis();
    let rows = stage.inspect_rows(state);
    let panels = inspect::Panels::of(state, (size, stage.scale()), &rows);
    // The ruler under the band, over the waveform, Inspect open or not.
    let ruler =
        (axis.as_ref()).and_then(|a| ruler::ruler(state, &panels, a, (size.width, shown.shown)));
    let lane = stage.lane_glass();
    let panel =
        axis.and_then(|axis| inspect::panel(state, (&panels, size.width), &rows, (axis, lane)));
    let mut layers: Vec<Element<'a, Message>> = vec![bar(state, &shown, size, panels.is_open())];
    layers.extend(ruler);
    layers.extend(panel);
    layers.extend(labels::palette(state, (stage, &panels), size));
    if let Some(field) = field(&shown, stage, size) {
        layers.push(field);
    }
    if let Some(ask) = shown.asking {
        layers.push(question(ask, &shown, size));
    }
    layers.extend(carried.and_then(|c| labels::carried(state, c)));
    Stack::with_children(layers)
        .width(Fill)
        .height(Fill)
        .boxed()
}

/// The versions' button ([`choices::opener`]): what the song shows, the
/// draft or a take read only; pressed while Edit Mode waits (`idle`), it
/// opens their list ([`crate::view::choices::versions`]) over what is
/// under it, each entry showing its version.
fn versions<'a>(state: &State, shown: &EditShown, idle: bool) -> Element<'a, Message> {
    let value = match shown.take {
        Some(take) => format!("{} · read only", take.label()),
        None => edit::edit_mode(state).map_or_else(String::new, |e| e.draft_name()),
    };
    let chip = choices::opener::<Message>(value, text::Ellipsis::End);
    let anchor = if idle {
        mouse_area(chip)
            .on_press(act(EditAct::Versions))
            .interaction(iced::mouse::Interaction::Pointer)
            .boxed()
    } else {
        chip
    };
    let list = crate::view::choices::versions(state);
    choices::dropdown(anchor, list.as_ref(), VERSIONS, "edit-version", |e| {
        act(EditAct::Show(Showing::of_entry(e.index)))
    })
}

/// The band along the top, as far in as Edit Mode is: Inspect, the
/// versions' button ([`versions`]) and, the draft shown, what it is at its
/// left; at its right undo, redo, Revert and Save (a take shown: Use this
/// in their place) and Done.
fn bar<'a>(state: &State, shown: &EditShown, size: Size, inspecting: bool) -> Element<'a, Message> {
    let a = shown.shown;
    let tone = |c: Color| look::alpha(c, c.a * a);
    let key = |op: Op| keymap::hint(Context::KaraokeEdit, op);
    let said = match (shown.take, shown.current) {
        (Some(_), _) => String::new(),
        (None, Current::Draft) => "edits not saved".to_owned(),
        (None, Current::Unconfirmed) => "saving…".to_owned(),
        (None, Current::Take(take)) => take.label(),
    };
    let idle =
        shown.on && shown.held.is_none() && shown.writing.is_none() && shown.asking.is_none();
    // A narrow window: Inspect as its icon, no undo and redo buttons (their
    // keys still work) and Done without its key, so the versions' button
    // keeps its name.
    let narrow = size.width < NARROW;
    let inspect = match (narrow, inspecting) {
        (true, _) => button::icon(Icon::Search),
        (false, true) => widgets::secondary("Close inspector"),
        (false, false) => widgets::secondary("Inspect"),
    };
    let done = match narrow {
        true => widgets::secondary("Done"),
        false => widgets::secondary("Done").key(key(Op::KaraokeEdit)),
    };
    // What the draft is and where the playhead is (its time and its bar:
    // [`edit::ruler::playhead`]), both giving way first in a narrow window:
    // there the playhead in the place of what the draft is.
    let quiet = |s: String, font| {
        text(s)
            .size(size::CAPTION)
            .font(font)
            .color(tone(look::dim_ink()))
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
    };
    let playhead = edit::ruler::playhead(state);
    let (said, playhead) = match (narrow, playhead) {
        (true, Some(at)) => (quiet(at, look::font::numbers()), None),
        (_, at) => (quiet(said, look::font::body()), at),
    };
    let title = row![
        Element::from(
            inspect
                .small()
                .opacity(a)
                .id("edit-inspect")
                .on_press(act(EditAct::Inspect(edit::inspect::Act::Toggle)))
        ),
        versions(state, shown, idle),
        said.width(Fill),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center);
    let title = match playhead {
        Some(at) => title.push(quiet(at, look::font::numbers()).boxed()),
        None => title,
    };
    let (undo, redo) = (shown.steps.undo, shown.steps.redo);
    let small = |b: button::Button<'a, Message>, id: &'static str, then: Option<Message>| {
        let b = b.small().opacity(a).id(id);
        Element::from(match then {
            Some(m) => b.on_press(m),
            None => b,
        })
    };
    // A take shown read only: Use this in the place of the draft's own.
    let own = match shown.take {
        Some(_) => vec![small(
            widgets::secondary("Use this"),
            "edit-use-take",
            idle.then(|| act(EditAct::UseTake)),
        )],
        None => (!narrow)
            .then(|| {
                [
                    small(
                        button::icon(Icon::Undo),
                        "edit-undo",
                        (idle && undo).then(|| op(Op::Undo)),
                    ),
                    small(
                        button::icon(Icon::Redo),
                        "edit-redo",
                        (idle && redo).then(|| op(Op::Redo)),
                    ),
                ]
            })
            .into_iter()
            .flatten()
            .chain([
                small(
                    widgets::ghost("Revert"),
                    "edit-revert",
                    idle.then(|| act(EditAct::AskRevert)),
                ),
                small(
                    widgets::primary(match shown.primary {
                        Primary::Save => "Save",
                        Primary::Audit => "Audit",
                        Primary::Audited => "Audited",
                    })
                    .leading(Icon::Check),
                    "edit-save",
                    idle.then_some(shown.primary).and_then(|p| match p {
                        Primary::Save => Some(act(EditAct::Save)),
                        Primary::Audit => Some(act(EditAct::Audit)),
                        Primary::Audited => None,
                    }),
                ),
            ])
            .collect(),
    };
    let buttons = Row::with_children(own)
        .push(small(done, "edit-done", idle.then(|| act(EditAct::Toggle))))
        .spacing(space::S)
        .align_y(Alignment::Center);
    let body = widgets::plated(
        row![title.width(Fill), buttons]
            .spacing(space::M)
            .align_y(Alignment::Center),
        move |b: Rectangle, _: Cursor| {
            // Past the window's sides and top, so only its foot frays.
            let past = Rectangle {
                x: b.x - 8.0,
                y: b.y - 8.0 - AIR,
                width: b.width + 16.0,
                height: b.height + 8.0 + AIR,
            };
            let fill = look::alpha(look::panel(), FELT * a);
            vec![widgets::plate::Felt::new(past, 0.0, fill)
                .height(0.6 * a)
                .piece()]
        },
    )
    .padding(Padding::from([space::S, space::XL]))
    .height(BAR)
    .width(Fill)
    .align_y(Alignment::Center);
    pin(opaque(container(body).width(size.width)))
        .y(AIR - lifted(size.height, a))
        .boxed()
}

/// The text field over what is being written (a word's bubble, or a line
/// under the lane, where the stage drew it last), at least
/// [`LEAST_FIELD`] wide and a field high, its middle on its middle.
fn field<'a>(shown: &EditShown, stage: &StageView, size: Size) -> Option<Element<'a, Message>> {
    let (line, word, written) = {
        let w = shown.writing.as_ref()?;
        (w.line, w.word, w.text.clone())
    };
    // Where the stage drew it; where it drew none (no lane), over the
    // middle of the lines' place.
    let at = stage.edit_rect(line, word).unwrap_or(Rectangle {
        x: size.width * 0.3,
        y: size.height * 0.62,
        width: size.width * 0.4,
        height: widgets::field::HEIGHT,
    });
    let width = at.width.max(LEAST_FIELD).min(size.width);
    let height = widgets::field::HEIGHT;
    let x = (at.x + at.width / 2.0 - width / 2.0).clamp(0.0, (size.width - width).max(0.0));
    let y = at.y + at.height / 2.0 - height / 2.0;
    let what = if word.is_some() {
        "the word"
    } else {
        "the line"
    };
    let input = widgets::field(format!("{what}: none takes it out"), written)
        .id(FIELD)
        .on_input(|t| act(EditAct::Draft(t)))
        .width(Fill);
    Some(
        pin(container(widgets::sunk(input)).width(width).height(height))
            .x(x)
            .y(y)
            .boxed(),
    )
}

/// What the question before Revert says: every edit forgotten, and, where
/// the song has a record (`record`), what it holds besides set aside with
/// them: its audit where it holds one (`audit`), and any labels (whether
/// it holds them is not known before they are read).
fn revert_question(audit: bool, record: bool) -> String {
    let aside = match (audit, record) {
        (true, _) => " and set its audit and any labels aside",
        (false, true) => " and set any labels aside",
        (false, false) => "",
    };
    format!("Forget every edit of this song{aside}: the song as the player detected it?")
}

/// Edit Mode's question on a card of felt in the middle of a window of
/// `size`: leaving with edits not saved (Save, Discard, Keep editing), or
/// every edit forgotten (Revert, Keep editing; of a song whose record holds
/// an audit, its audit set aside too).
fn question<'a>(ask: Ask, shown: &EditShown, size: Size) -> Element<'a, Message> {
    let (said, first) = match ask {
        Ask::Leave => (ASK_LEAVE.to_owned(), "Leave Edit Mode?"),
        Ask::Revert => (
            revert_question(shown.audit_kept, shown.record_kept),
            "Revert?",
        ),
    };
    let line = |s: &str, size: f32, color: Color| {
        text(s.to_owned())
            .size(size)
            .color(color)
            .width(Fill)
            .align_x(Alignment::Center)
            .boxed()
    };
    let answer = |b: button::Button<'a, Message>, id: &'static str, m: Message| {
        Element::from(b.id(id).on_press(m))
    };
    let mut answers = Vec::new();
    match ask {
        Ask::Leave => {
            answers.push(answer(
                widgets::primary("Save"),
                "ask-save",
                act(EditAct::Save),
            ));
            let discard = widgets::secondary("Discard");
            answers.push(answer(discard, "ask-discard", act(EditAct::Discard)));
            let stay = widgets::ghost("Keep editing");
            answers.push(answer(stay, "ask-stay", act(EditAct::Stay)));
        }
        Ask::Revert => {
            let revert = widgets::primary("Revert");
            answers.push(answer(revert, "ask-revert", act(EditAct::Revert)));
            let stay = widgets::ghost("Keep editing");
            answers.push(answer(stay, "ask-stay", act(EditAct::Stay)));
        }
    }
    let buttons = Row::with_children(answers)
        .spacing(space::M)
        .align_y(Alignment::Center);
    let body = widgets::plated(
        column![
            line(first, size::TITLE, look::ink()),
            line(&said, size::BODY, look::dim_ink()),
            container(buttons).width(Fill).center_x(Fill),
        ]
        .spacing(space::M),
        |b: Rectangle, _: Cursor| {
            let fill = look::alpha(look::panel(), 0.95);
            vec![widgets::plate::Felt::new(b, look::radius::PANEL, fill)
                .height(0.6)
                .piece()]
        },
    )
    .padding(Padding::from([space::L, space::XL]))
    .width(CARD.min(size.width));
    container(opaque(body))
        .width(Fill)
        .height(Fill)
        .center_x(Fill)
        .center_y(Fill)
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The waveform stays clear of the lane's glass in every window, and
    /// Edit Mode all the way out lifts the band and the waveform out of the
    /// window whole.
    #[test]
    fn the_strip_stays_over_the_lane_and_goes_out_whole() {
        for (_, h) in crate::gui::stage::SIZES {
            let (top, high) = strip_place(h);
            assert!(top >= BAR + AIR && high >= LEAST_STRIP);
            if h >= 700.0 {
                assert!(top + high <= h * 0.15, "{h}: {top} {high}");
            }
            assert!(AIR + BAR - lifted(h, 0.0) <= 0.0);
            assert!(top + high - lifted(h, 0.0) <= 0.0);
            assert_eq!(lifted(h, 1.0), 0.0);
        }
    }
}
