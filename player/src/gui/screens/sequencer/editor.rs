//! The Sequencer tab's sequencer on the jingle selected: across its top
//! what is heard and how (Play, the transpose an event would pass, the
//! theme heard through), the tracks' own (a track added, the one chosen
//! taken away); under it its tracks, a row each under the bar numbers
//! ([`sequencer::lane`]: each row's `M` and `S` mute and solo it in the
//! previews), scrolled where they do not fit, the track chosen unfolded in
//! its place ([`super::track`]); at the foot where the keys are.

use std::rc::Rc;

use iced::widget::{column, container, row, scrollable, text, Column, Row};
use iced::{Alignment, Element, Fill, Padding, Widget as _};

use super::{act, track};
use crate::core::keymap::{self, Context, Op};
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::library::FIRST_INSTRUMENT;
use crate::core::sequencer::preview::{Listen, TRANSPOSE};
use crate::core::sequencer::SeqAction;
use crate::core::Action;
use crate::gui::look::{self, size, space};
use crate::gui::widgets::sequencer::steps::{GAP, HEADER, ROW};
use crate::gui::widgets::sequencer::{self, roll, By, Focus, View};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::jingle::edit::{Edit, TrackOp};
use crate::jingle::{Jingle, Track};
use crate::view::sequencer::SeqView;

/// The ids the tests press: Play.
pub const PLAY: &str = "sequencer-play";
/// Play from the cursor, in the row unfolded.
pub const PLAY_FROM: &str = "sequencer-play-from";
/// The roll, in the row unfolded.
pub const ROLL: &str = "sequencer-roll";
/// The tracks' scrollable.
pub const TRACKS: &str = "sequencer-tracks";

/// The id of track `t`'s row.
pub fn row_id(t: usize) -> String {
    format!("sequencer-track-{t}")
}

/// A grid's action as the tab's.
pub(super) fn grid(a: GridAction) -> Message {
    act(SeqAction::Grid(a))
}

/// A preview's as the tab's.
pub(super) fn listen(l: Listen) -> Message {
    act(SeqAction::Listen(l))
}

/// A word set small and faint before what it names.
pub(super) fn label<'a>(said: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(said)
        .size(size::LABEL)
        .font(look::font::label())
        .color(look::faint_ink())
}

/// The key the tab's `op` is on, as its buttons write it.
pub(super) fn hint(op: Op) -> String {
    keymap::hint(Context::Sequencer, op)
}

/// What the widgets show besides the jingle, as `s` has it.
pub(super) fn widget_view(s: &SeqView) -> View {
    View {
        selected: s.track,
        focus: Some(s.cursor),
        keys: s.keys,
        key: Some(s.key),
        span: s.span,
        muted: s.hearing.muted,
        soloed: s.hearing.soloed,
        silent: s.silent(),
    }
}

/// What the widgets' action is to the tab, said `by` a press (its gesture
/// begun first: [`Message::Press`]) or a drag.
pub(super) fn widget_action(a: sequencer::Action, by: By) -> Message {
    let said = match a {
        sequencer::Action::Select { track } => SeqAction::Grid(GridAction::Track(track)),
        sequencer::Action::Edit(e) => SeqAction::Grid(GridAction::Edit(e)),
        sequencer::Action::Press { focus, edit } => {
            SeqAction::Grid(GridAction::Press { focus, edit })
        }
        sequencer::Action::Mute { track } => SeqAction::Listen(Listen::Mute(track)),
        sequencer::Action::Solo { track } => SeqAction::Listen(Listen::Solo(track)),
    };
    let action = Action::Sequencer(said);
    match by {
        By::Press => Message::Press(action),
        By::Drag => Message::Act(action),
    }
}

/// The tracks' column, before its rows: the bar numbers, [`HEADER`] high,
/// then each row [`GAP`] apart ([`place`] reckons with both).
fn rows<'a>(view: View) -> Column<Element<'a, Message>> {
    Column::new().spacing(GAP).push(sequencer::header(view))
}

/// Where the cursor at `cursor` lies in the tracks' scrollable, laid out
/// as it is once the row `open` is unfolded (the others folded), each span
/// from the scrollable's start to its end: its track's whole row, which
/// should show; and what must: in the roll its row's line, else the row's
/// head. The keys' reveal keeps them in view.
pub fn place(jingle: &Jingle, open: Option<usize>, cursor: Focus) -> ((f32, f32), (f32, f32)) {
    let t = cursor.track;
    let unfolded = |k: usize| jingle.tracks().get(k).filter(|_| open == Some(k));
    let height = |k: usize| unfolded(k).map_or(ROW, track::height);
    let top = HEADER + GAP + (0..t).map(|k| height(k) + GAP).sum::<f32>();
    let line = unfolded(t).and_then(Track::notes).map_or((0.0, ROW), |n| {
        let (from, high) = roll::row_span(n, cursor.row);
        (ROW + from, high)
    });
    (
        (top, top + height(t)),
        (top + line.0, top + line.0 + line.1),
    )
}

/// The sequencer: what is heard across its top; under it the tracks, the
/// one chosen unfolded; at the foot where the keys are.
pub fn view<'a>(s: Rc<SeqView>) -> Element<'a, Message> {
    let rows = (0..s.jingle.tracks().len()).fold(rows(widget_view(&s)), |list, t| {
        list.push(track::view(Rc::clone(&s), t))
    });
    let tracks = scrollable(container(rows).padding(Padding {
        right: space::M,
        ..Padding::ZERO
    }))
    .id(TRACKS)
    .height(Fill);
    column![head(&s), tracks, keys_said(&s)]
        .spacing(space::M)
        .width(Fill)
        .height(Fill)
        .boxed()
}

/// What is heard across the top: Play, the transpose an event would pass
/// (the tracks that follow one), the theme heard through; the tracks'
/// own: one added, the one chosen taken away.
fn head<'a>(s: &SeqView) -> Element<'a, Message> {
    let play = widgets::primary("Play")
        .leading(Icon::Play)
        .small()
        .key(hint(Op::SeqPlay))
        .id(PLAY)
        .on_press(listen(Listen::Jingle(s.jingle.name.clone())));
    let t = s.hearing.transpose;
    let transpose = stepper(
        "transpose",
        format!("{t:+}"),
        (t > -TRANSPOSE).then(|| listen(Listen::Transpose(t - 1))),
        (t < TRANSPOSE).then(|| listen(Listen::Transpose(t + 1))),
    );
    let theme = stepper(
        "heard in",
        s.theme.clone(),
        Some(listen(Listen::Theme(-1))),
        Some(listen(Listen::Theme(1))),
    );
    let mut line: Row<Element<'a, Message>> = row![Element::from(play), transpose, theme];
    if s.stand_in {
        line = line.push(label("key: C major (no song)").boxed());
    }
    let mut take_away = widgets::ghost("Take away").small().id("sequencer-remove");
    if let Some(t) = s.track {
        take_away = take_away.on_press(grid(GridAction::Edit(Edit::track(t, TrackOp::Remove))));
    }
    line.push(
        label(silent_said(s))
            .width(Fill)
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .boxed(),
    )
    .push(add_track())
    .push(Element::from(take_away))
    .spacing(space::L)
    .align_y(Alignment::Center)
    .boxed()
}

/// The tracks the previews leave out, and why: "16 of 17 tracks silent:
/// 1 soloed" (the soloed ones alone heard), "2 muted"; nothing where every
/// track is heard.
fn silent_said(s: &SeqView) -> String {
    let n = s.jingle.tracks().len();
    let silent = s.silent().count_ones();
    let (soloed, muted) = (s.hearing.soloed.count_ones(), s.hearing.muted.count_ones());
    let tracks = if n == 1 { "track" } else { "tracks" };
    match (silent, soloed) {
        (0, _) => String::new(),
        (_, 0) => format!("{silent} of {n} {tracks} silent: {muted} muted"),
        (_, _) => format!("{silent} of {n} {tracks} silent: {soloed} soloed"),
    }
}

/// `name` and `value`, a step either way (none: that way it goes no
/// further).
pub(super) fn stepper<'a>(
    name: &'static str,
    value: String,
    back: Option<Message>,
    on: Option<Message>,
) -> Element<'a, Message> {
    let mut less = widgets::ghost("‹").small();
    if let Some(m) = back {
        less = less.on_press(m);
    }
    let mut more = widgets::ghost("›").small();
    if let Some(m) = on {
        more = more.on_press(m);
    }
    row![
        label(name),
        Element::from(less),
        text(value)
            .size(size::LABEL)
            .font(look::font::numbers())
            .color(look::ink()),
        Element::from(more),
    ]
    .spacing(space::XS)
    .align_y(Alignment::Center)
    .boxed()
}

/// A track added (on [`FIRST_INSTRUMENT`]).
fn add_track<'a>() -> Element<'a, Message> {
    Element::from(
        widgets::ghost("+ Track")
            .small()
            .id("sequencer-add")
            .on_press(grid(GridAction::Edit(Edit::Add {
                instrument: FIRST_INSTRUMENT.into(),
            }))),
    )
}

/// Play from the grid's cursor on.
pub(super) fn play_from<'a>() -> Element<'a, Message> {
    Element::from(
        widgets::secondary("From cursor")
            .leading(Icon::Play)
            .small()
            .key(keymap::hint(Context::SeqGrid, Op::SeqPlayFrom))
            .id(PLAY_FROM)
            .on_press(listen(Listen::FromCursor)),
    )
}

/// Where the keys are: the grid's (its keys said), or the list's.
fn keys_said<'a>(s: &SeqView) -> Element<'a, Message> {
    let (said, tone) = if s.keys {
        (
            "arrows cursor · enter note · alt ← → move · shift ↑ ↓ degree · + − length · del delete · r unfold · esc fold, then back",
            look::accent(),
        )
    } else {
        (
            "enter, or a press on the grid: the keys here · a track's name unfolds it",
            look::faint_ink(),
        )
    };
    text(said)
        .size(size::CAPTION)
        .color(tone)
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .boxed()
}
