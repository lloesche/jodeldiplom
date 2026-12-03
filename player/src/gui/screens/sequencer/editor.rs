//! The Sequencer tab's sequencer on the jingle selected: across its top
//! what is heard and how (Play, the transpose an event would pass, the
//! theme heard through); under it its tracks' overview
//! ([`sequencer::steps`]: the height there is; compact while a track is
//! chosen, three whole rows, scrolled past that; each row's `M` and `S`
//! mute and solo it in the previews), a track added and Play from the
//! cursor; then the track chosen ([`super::track`]).

use iced::widget::{column, container, row, scrollable, stack, text, Row, Space};
use iced::{Alignment, Element, Fill, Length, Padding, Widget as _};

use super::{act, track};
use crate::core::keymap::{self, Context, Op};
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::library::FIRST_INSTRUMENT;
use crate::core::sequencer::preview::{Listen, TRANSPOSE};
use crate::core::sequencer::SeqAction;
use crate::gui::look::{self, size, space};
use crate::gui::widgets::sequencer::{self, View};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::jingle::edit::Edit;
use crate::view::sequencer::SeqView;

/// The ids the tests press: Play.
pub const PLAY: &str = "sequencer-play";
/// Play from the cursor, under the overview.
pub const PLAY_FROM: &str = "sequencer-play-from";
/// The overview's canvas.
pub const OVERVIEW: &str = "sequencer-overview";
/// The roll.
pub const ROLL: &str = "sequencer-roll";
/// The overview's scrollable, and the chosen track's row in it.
pub const TRACKS: &str = "sequencer-tracks";
/// The chosen track's row.
pub const CHOSEN: &str = "sequencer-chosen";

/// The overview's rows shown at once with a track chosen (compact; more
/// scroll). With none chosen, it takes the height there is.
const ROWS: usize = 3;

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
        on: s.on,
        keys: s.keys,
        key: Some(s.key),
        span: s.span,
        compact: s.track.is_some(),
        muted: s.hearing.muted,
        soloed: s.hearing.soloed,
        silent: s.silent(),
    }
}

/// What the widgets' action is to the tab.
pub(super) fn widget_action(a: sequencer::Action) -> Message {
    match a {
        sequencer::Action::Select { track } => grid(GridAction::Track(Some(track))),
        sequencer::Action::Edit(e) => grid(GridAction::Edit(e)),
        sequencer::Action::Press { focus, on, edit } => grid(GridAction::Press { focus, on, edit }),
        sequencer::Action::Mute { track } => listen(Listen::Mute(track)),
        sequencer::Action::Solo { track } => listen(Listen::Solo(track)),
    }
}

/// The sequencer: what is heard across its top; under it the overview
/// and the track chosen.
pub fn view<'a>(s: &SeqView) -> Element<'a, Message> {
    let view = widget_view(s);
    let n = s.jingle.tracks().len();
    let tall = if view.compact {
        Length::Fixed(sequencer::steps::height(n.min(ROWS), true))
    } else {
        Length::Fill
    };
    // The chosen row marked by a widget of its own over the overview (the
    // overview the stack's base, so its size), for the keys' reveal to
    // keep it in view.
    let (top, h) = sequencer::steps::row_at(s.track.unwrap_or(0), view.compact);
    let mark = column![
        Space::new().height(top),
        container(Space::new()).id(CHOSEN).width(Fill).height(h),
    ];
    let steps = sequencer::steps(s.jingle.clone(), view, widget_action);
    let overview = scrollable(
        container(stack![steps, mark])
            .id(OVERVIEW)
            .padding(Padding {
                right: space::M,
                ..Padding::ZERO
            }),
    )
    .id(TRACKS)
    .height(tall);
    let chosen = s.track.and_then(|t| Some((t, s.jingle.tracks().get(t)?)));
    let below: Element<'a, Message> = match chosen {
        Some((t, tr)) => column![track::bar(s, t, tr), track::body(s, view, t, tr)]
            .spacing(space::S)
            .height(Fill)
            .boxed(),
        None => column![
            row![
                add_track(),
                play_from(),
                Space::new().width(Fill),
                keys_said(s)
            ]
            .spacing(space::S)
            .align_y(Alignment::Center),
            text("Choose a track: its roll opens here")
                .size(size::BODY)
                .color(look::faint_ink()),
        ]
        .spacing(space::M)
        .boxed(),
    };
    column![head(s), overview, below]
        .spacing(space::M)
        .width(Fill)
        .height(Fill)
        .boxed()
}

/// What is heard across the top: Play, the transpose an event would pass
/// (the tracks that follow one), the theme heard through.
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
    line.push(Space::new().width(Fill).boxed())
        .push(label(silent_said(s)).boxed())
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
pub(super) fn add_track<'a>() -> Element<'a, Message> {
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
pub(super) fn keys_said<'a>(s: &SeqView) -> Element<'a, Message> {
    let (said, tone) = if s.keys {
        (
            "arrows cursor · enter note · alt ← → move · shift ↑ ↓ degree · + − length · del delete · r roll · esc",
            look::accent(),
        )
    } else {
        (
            "enter, or a press on the grid: the keys here",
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
