//! The list pane ([`crate::view::list`]) in iced's widgets: the tabs in
//! the main screen's header (a segmented control whose pill slides to the
//! side shown, [`tabs`]), and on the browser's or the queue's side a
//! panel ([`view`]): where the browser is (or which track of the queue
//! plays), the rows in view, a note where there is nothing to list, and
//! the filter line at its foot.
//!
//! The rows are the core's page: only those in view are made, at a
//! fixed height, from the first in view; how many fit is what the window
//! tells the core ([`rows_in`]), so the keys page by what shows. A row's
//! press is the core's click ([`Action::ClickRow`]: two make a double
//! click), its right press queues it; a queue row's press holds the
//! pointer too ([`Grab::QueueRow`]): the track follows it to the row it
//! is over. With Ctrl held for a preview, the pointer over a browser row
//! selects it. A queue row being got ready says what its preparation
//! does, then for a moment what it found, before its spinner. The wheel
//! scrolls the list ([`Message::Wheel`]).

use std::path::PathBuf;

use iced::widget::{
    column, container, mouse_area, rich_text, row, span, stack, text, Column, Row, Space,
};
use iced::{
    Alignment, Background, Color, Element, Fill, Length, Padding, Point, Rectangle, Widget as _,
};
use jodel_playback::PlayState;

use crate::core::{Action, Readiness, State};
use crate::gui::look::{self, height, size, space, Tone};
use crate::gui::metrics;
use crate::gui::pointer::Grab;
use crate::gui::widgets::{self, list_row, Icon, Tab};
use crate::gui::window::Message;
use crate::view::list::{
    fact_id, queue_hint, Body, Browser, BrowserRow, Fact, FilterLine, Kind, Known, Note, Pane,
    Place, Queue, QueueRow, Tip, QUEUE_EMPTY,
};

/// The line at the panel's top saying where the browser is, in points.
const PLACE: f32 = 30.0;
/// Over the place line, inside the panel's top.
const HEAD: f32 = space::XS;
/// Under the last row, inside the panel's foot.
const FOOT: f32 = 6.0;
/// A row's content in from the panel's sides.
const INSET: f32 = 6.0;
/// The chip's column at a file row's right, in points: its chip ends at
/// the same place in every row.
const CHIP: f32 = 88.0;
/// The length's column, right of the chips: `1:23:45` in tabular figures.
const LENGTH: f32 = 48.0;
/// A row's icons.
const ICON: f32 = 16.0;
/// The icons of what is known of a queued track.
const FACT: f32 = 14.0;

/// The list's rows that fit a pane `height` points high: the core's page
/// (the filter line takes the last while the browser is filtered).
pub fn rows_in(height: f32) -> u16 {
    let room = height - HEAD - PLACE - FOOT;
    (room / height::ROW).floor().clamp(0.0, f32::from(u16::MAX)) as u16
}

/// The tabs for the main screen's header, `width` points wide, in a
/// window `window` points high ([`metrics::tabs`]): one a side, the pill on the side shown, the
/// queue's carrying its length.
pub fn tabs<'a>(state: &State, width: f32, window: f32) -> Element<'a, Message> {
    let pane = Pane::of(state, width);
    let shown = pane.tabs.iter().position(|t| t.shown).unwrap_or(0);
    let tabs: Vec<Tab<Message>> = pane
        .tabs
        .iter()
        .map(|t| Tab {
            label: t.label.to_owned(),
            count: t.count.map(|n| n.to_string()),
            on_press: Message::Act(Action::ShowSide(t.side)),
        })
        .collect();
    widgets::tabs(tabs, shown, metrics::tabs(window))
}

/// The browser's or the queue's pane for `state`, `width` points wide, on
/// its panel; nothing on a tab of its own's side.
pub fn view<'a>(state: &State, width: f32) -> Element<'a, Message> {
    let pane = Pane::of(state, width);
    let body: Element<'a, Message> = match &pane.body {
        Body::Tab => return Space::new().boxed(),
        Body::Browser(b) => browser(state, b, width - 2.0 * INSET),
        Body::Queue(q) => queue(state, q),
    };
    let body = container(body)
        .padding(Padding {
            top: HEAD,
            right: INSET,
            bottom: FOOT,
            left: INSET,
        })
        .width(Fill)
        .height(Fill);
    // The wheel scrolls the browser or the queue.
    mouse_area(stack![ground(), body].width(Fill).height(Fill))
        .on_scroll(Message::Wheel)
        .boxed()
}

/// The panel's felt under a pane (the Karaoke tab's too).
pub(super) fn ground<'a>() -> Element<'a, Message> {
    widgets::panel(Space::new())
        .padding(0.0)
        .width(Fill)
        .height(Fill)
        .into()
}

/// A line of the pane's own: an icon, then `content`, `trailing` at the
/// right.
fn line<'a>(
    icon: Icon,
    tone: Color,
    content: Element<'a, Message>,
    trailing: Option<Element<'a, Message>>,
) -> Element<'a, Message> {
    let mut parts = row![
        widgets::icon(icon).size(14.0).color(tone),
        container(content).width(Fill),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    if let Some(trailing) = trailing {
        parts = parts.push(trailing);
    }
    container(parts)
        .padding(Padding::from([0.0, space::M]))
        .height(PLACE)
        .center_y(PLACE)
        .boxed()
}

/// The spinner's turn now, from the clock the frame is drawn at.
pub(super) fn turn(state: &State) -> f32 {
    let ms = state.drawn_ms.unwrap_or(state.now_ms);
    (ms % 1000) as f32 / 1000.0
}

/// A busy arc, turning.
fn busy<'a>(state: &State, tone: impl Into<Tone>, size: f32) -> Element<'a, Message> {
    widgets::icon(Icon::Busy)
        .size(size)
        .color(tone)
        .turn(turn(state))
        .into()
}

/// How many of `crumbs`' first parts go so the rest fit `room` points
/// (an `…` in their place); measured by an average letter of the line's
/// size (iced's rich text does not shorten).
fn dropped(crumbs: &[String], room: f32) -> usize {
    const LETTER: f32 = 7.4;
    const BETWEEN: f32 = 22.0;
    let width = |parts: &[String]| -> f32 {
        parts
            .iter()
            .map(|p| p.chars().count() as f32 * LETTER + BETWEEN)
            .sum()
    };
    let mut from = 0;
    while from + 1 < crumbs.len()
        && width(&crumbs[from..]) + if from > 0 { BETWEEN } else { 0.0 } > room
    {
        from += 1;
    }
    from
}

/// Where the browser is, `width` points across: its folder's parts, the
/// last bright and each before it a link to its folder (shown with the
/// folder it was in selected); how many a search found, and whether it is
/// still listing or searching.
fn place_line<'a>(state: &State, place: &Place, width: f32) -> Element<'a, Message> {
    // A crumb's link: its folder, and the folder below it to select.
    type Link = (PathBuf, Option<PathBuf>);
    let mut spans = Vec::<text::Span<'a, Link>>::new();
    let busy_room = if place.found.is_some() || place.listing {
        150.0
    } else {
        0.0
    };
    let from = dropped(&place.crumbs, width - 60.0 - busy_room);
    if from > 0 {
        spans.push(span("…").color(look::dim_ink()));
    }
    let last = place.crumbs.len().saturating_sub(1);
    for (i, crumb) in place.crumbs.iter().enumerate().skip(from) {
        if i > 0 {
            spans.push(span("  ›  ").color(look::faint_ink()));
        }
        let crumb = span(crumb.clone());
        spans.push(if i == last {
            crumb.color(look::ink()).font(look::font::label())
        } else {
            let link = place
                .dirs
                .get(i)
                .map(|dir| (dir.clone(), place.dirs.get(i + 1).cloned()));
            crumb.color(look::dim_ink()).link_maybe(link)
        });
    }
    let crumbs = rich_text(spans)
        .on_link_click(|(dir, select)| Message::Act(Action::JumpTo { dir, select }))
        .size(size::LABEL)
        .font(look::font::body())
        .wrapping(text::Wrapping::None)
        .width(Fill);
    let caption = |s: String| {
        text(s)
            .size(size::CAPTION)
            .font(look::font::body())
            .color(look::dim_ink())
            .wrapping(text::Wrapping::None)
    };
    let status: Option<Element<'a, Message>> = match place.found {
        Some((n, true)) => Some(
            row![
                busy(state, look::accent(), 12.0),
                caption(format!("{n} found, searching…"))
            ]
            .spacing(space::XS)
            .align_y(Alignment::Center)
            .boxed(),
        ),
        Some((n, false)) => Some(caption(format!("{n} found below")).boxed()),
        None if place.listing => Some(
            row![busy(state, look::accent(), 12.0), caption("listing".into())]
                .spacing(space::XS)
                .align_y(Alignment::Center)
                .boxed(),
        ),
        None => None,
    };
    let icon = if place.found.is_some() {
        Icon::Search
    } else {
        Icon::Folder
    };
    line(icon, look::FOLDER, crumbs.boxed(), status)
}

/// A row's title in `tone`, shortened at its end (`bold`: the one that
/// stands out).
fn title<'a>(title: String, tone: Tone, bold: bool) -> Element<'a, Message> {
    text(title)
        .size(size::BODY)
        .font(if bold {
            look::font::row_strong()
        } else {
            look::font::row()
        })
        .style(tone.text())
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .width(Fill)
        .boxed()
}

/// A file's chip and length, in their columns at the row's right.
fn known<'a>(known: &Known) -> Element<'a, Message> {
    let (chip, length): (Element<'a, Message>, String) = match known {
        Known::Nothing => return Space::new().width(0).boxed(),
        Known::Pending => (
            text("…")
                .size(size::CAPTION)
                .style(Tone::Faint.text())
                .boxed(),
            String::new(),
        ),
        Known::Read(chip, length) => (
            widgets::tag(
                chip.text.clone(),
                if chip.failed {
                    Tone::Fail
                } else {
                    Tone::Source
                },
            ),
            length.clone().unwrap_or_default(),
        ),
    };
    row![
        container(chip).width(CHIP).align_x(Alignment::End),
        text(length)
            .size(size::LABEL)
            .font(look::font::numbers())
            .style(Tone::Dim.text())
            .wrapping(text::Wrapping::None)
            .width(LENGTH)
            .align_x(Alignment::End),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .boxed()
}

/// The browser's side: where it is, its rows, its note, its filter.
fn browser<'a>(state: &State, b: &Browser, width: f32) -> Element<'a, Message> {
    let preview = crate::core::preview::held(state);
    let mut rows = Column::<Element<'a, Message>>::new();
    for r in &b.rows {
        rows = rows.push(browser_row(r, preview));
    }
    if let Some(note) = &b.note {
        rows = rows.push(note_line(state, note));
    }
    let mut out = column![
        place_line(state, &b.place, width),
        container(rows).height(Fill)
    ];
    if let Some(filter) = &b.filter {
        out = out.push(filter_line(filter));
    }
    out.boxed()
}

/// A browser row.
fn browser_row<'a>(r: &BrowserRow, preview: bool) -> Element<'a, Message> {
    let (icon, tone) = match r.kind {
        Kind::Parent => (Icon::Up, Tone::Faint),
        Kind::Folder => (Icon::Folder, Tone::Folder),
        Kind::Playlist => (Icon::Playlist, Tone::Folder),
        Kind::File if r.playing => (Icon::Play, Tone::Accent),
        Kind::File => (Icon::Note, Tone::Faint),
        Kind::SearchBelow => (Icon::Search, Tone::Accent),
    };
    let lead = widgets::icon(icon).size(ICON).color(tone);
    let name_tone = if r.playing { Tone::Accent } else { Tone::Ink };
    let (name, trailing): (Element<'a, Message>, Element<'a, Message>) = match r.kind {
        Kind::Parent => (
            title("..".into(), Tone::Dim, false),
            text("up")
                .size(size::CAPTION)
                .style(Tone::Faint.text())
                .boxed(),
        ),
        Kind::Folder => (
            title(r.title.clone(), Tone::Ink, false),
            widgets::icon(Icon::Chevron)
                .size(14.0)
                .color(Tone::Faint)
                .into(),
        ),
        Kind::Playlist => (
            title(r.title.clone(), Tone::Ink, false),
            text("playlist")
                .size(size::CAPTION)
                .style(Tone::Faint.text())
                .boxed(),
        ),
        Kind::File => (
            title(r.title.clone(), name_tone, r.playing),
            known(&r.known),
        ),
        Kind::SearchBelow => (
            title(
                format!("Search all subfolders for “{}”", r.title),
                Tone::Accent,
                true,
            ),
            widgets::key("enter"),
        ),
    };
    let content = row![lead, name, trailing]
        .spacing(space::M)
        .align_y(Alignment::Center);
    let mut out = list_row(content.boxed())
        .selected(r.selected)
        .on_press(Message::Act(Action::ClickRow(r.index)))
        .on_right_press(Message::Act(Action::EnqueueRow(r.index)));
    if preview && !r.selected {
        out = out.on_move(Message::Act(Action::SelectRow(r.index)));
    }
    out.into()
}

/// What the browser says where there is nothing (else) to list.
fn note_line<'a>(state: &State, note: &Note) -> Element<'a, Message> {
    let (lead, tone): (Element<'a, Message>, Color) = match note {
        Note::Failed(_) => (
            widgets::icon(Icon::Alert)
                .size(ICON)
                .color(look::FAIL)
                .into(),
            look::FAIL,
        ),
        Note::Listing => (busy(state, look::accent(), ICON), look::dim_ink()),
        Note::NothingFound => (
            widgets::icon(Icon::Search)
                .size(ICON)
                .color(look::faint_ink())
                .into(),
            look::dim_ink(),
        ),
        Note::Empty => (
            widgets::icon(Icon::Folder)
                .size(ICON)
                .color(look::faint_ink())
                .into(),
            look::dim_ink(),
        ),
    };
    container(
        row![
            lead,
            text(note.text().to_owned())
                .size(size::BODY)
                .font(look::font::body())
                .color(tone)
        ]
        .spacing(space::M)
        .align_y(Alignment::Center),
    )
    .padding(Padding::from([space::M, space::M]))
    .boxed()
}

/// The filter line: what is typed (the caret while it is), and how many
/// rows it leaves.
fn filter_line<'a>(filter: &FilterLine) -> Element<'a, Message> {
    let typed: Element<'a, Message> = if filter.typed.is_empty() && filter.editing {
        text("type to filter")
            .size(size::BODY)
            .font(look::font::body())
            .color(look::faint_ink())
            .boxed()
    } else {
        text(filter.typed.clone())
            .size(size::BODY)
            .font(look::font::label())
            .color(look::ink())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::Start)
            .boxed()
    };
    let caret: Element<'a, Message> = if filter.editing {
        container(Space::new().width(2).height(16))
            .style(|_| container::Style {
                background: Some(Background::Color(look::accent())),
                ..container::Style::default()
            })
            .boxed()
    } else {
        Space::new().width(0).boxed()
    };
    let field = widgets::search_well(
        row![
            widgets::icon(Icon::Search).size(14.0).color(look::accent()),
            row![typed, caret].spacing(1).align_y(Alignment::Center),
            Space::new().width(Fill),
            text(format!("{} shown", filter.shown))
                .size(size::CAPTION)
                .font(look::font::numbers())
                .color(look::faint_ink())
                .wrapping(text::Wrapping::None),
        ]
        .spacing(space::S)
        .align_y(Alignment::Center),
        filter.editing,
    )
    .padding(Padding::from([0.0, space::M]))
    .center_y(height::ROW - space::XS)
    .width(Fill);
    container(field)
        .height(height::ROW)
        .align_y(Alignment::End)
        .boxed()
}

/// The queue's side: which track plays, the rows in view, or how to
/// fill it.
fn queue<'a>(state: &State, q: &Queue) -> Element<'a, Message> {
    let summary = line(
        Icon::Queue,
        look::dim_ink(),
        text(q.summary.clone())
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::dim_ink())
            .boxed(),
        None,
    );
    if q.rows.is_empty() {
        let empty = column![
            widgets::icon(Icon::Queue)
                .size(32.0)
                .color(look::faint_ink()),
            widgets::title(QUEUE_EMPTY, size::TITLE, look::dim_ink()),
            text(queue_hint())
                .size(size::LABEL)
                .font(look::font::body())
                .color(look::faint_ink())
                .align_x(Alignment::Center)
                .width(Length::Fixed(380.0)),
        ]
        .spacing(space::S)
        .align_x(Alignment::Center);
        return column![summary, container(empty).center(Fill)].boxed();
    }
    let shown = q.rows.len();
    let first = q.rows.first().map_or(0, |r| r.index);
    let mut rows = Column::<Element<'a, Message>>::new();
    for r in &q.rows {
        rows = rows.push(queue_row(state, r, r.index - first, shown));
    }
    column![summary, container(rows).height(Fill)].boxed()
}

/// A row's audit badge, in one column even when the preparation icons are
/// hidden: a check on the accent's gold where its lyrics are audited, else
/// a note on clay.
fn audit_badge(r: &QueueRow) -> Element<'static, Message> {
    let (icon, metal, ink, tip) = if r.audited {
        (
            Icon::Check,
            look::accent(),
            look::accent_ink(),
            "Lyrics audited by you",
        )
    } else {
        (
            Icon::Note,
            look::clay(),
            look::clay_ink(),
            "Lyrics not yet audited",
        )
    };
    let mark = widgets::badge(
        widgets::icon(icon).size(14.).color(ink),
        17.,
        metal,
        Color::TRANSPARENT,
    );
    widgets::tip::tip(
        container(mark)
            .id(format!("queue-audit-{}", r.index))
            .boxed(),
        tip.into(),
    )
}

/// A queue row, `slot` rows below the first of the `shown` in view.
fn queue_row<'a>(state: &State, r: &QueueRow, slot: usize, shown: usize) -> Element<'a, Message> {
    let lead: Element<'a, Message> = match r.current {
        Some(play) => widgets::icon(match play {
            PlayState::Playing => Icon::Play,
            PlayState::Paused => Icon::Pause,
            PlayState::Stopped => Icon::Stop,
        })
        .size(ICON)
        .color(Tone::Accent)
        .into(),
        None => text((r.index + 1).to_string())
            .size(size::LABEL)
            .font(look::font::numbers())
            .style(Tone::Faint.text())
            .wrapping(text::Wrapping::None)
            .boxed(),
    };
    let width = if state.queue.paths.len() >= 1000 {
        40.
    } else {
        28.
    };
    let lead = container(lead).width(width).align_x(Alignment::End);
    let tone = if r.current.is_some() {
        Tone::Accent
    } else {
        Tone::Ink
    };
    let ready: Element<'a, Message> = match r.readiness {
        Readiness::Working => busy(state, Tone::Accent, FACT),
        Readiness::Waiting => widgets::led(7.0, look::faint_ink(), 0.0),
        Readiness::Done => Space::new().width(0).boxed(),
    };
    let mut facts = Row::<Element<'a, Message>>::new()
        .spacing(space::XS + 2.0)
        .align_y(Alignment::Center);
    for s in &r.facts {
        let icon = match s.fact {
            Fact::Key => Icon::Key,
            Fact::Stems => Icon::Stems,
            Fact::Tempo => Icon::Tempo,
            Fact::Lyrics => Icon::Lyrics,
            Fact::Story => Icon::Story,
            Fact::Pictures => Icon::Pictures,
            Fact::Gaussians => Icon::Gaussians,
        };
        let color = match (s.lit, s.heard) {
            (true, true) => Tone::Warn,
            (true, false) => Tone::Accent,
            (false, _) => Tone::Faint,
        };
        let glyph = widgets::icon(icon).size(FACT).color(color);
        facts = facts.push(match &s.tip {
            Some(tip) => {
                let id = fact_id(s.fact, r.index);
                widgets::tip::tip_with(container(glyph).id(id).boxed(), tip_shown(tip))
            }
            None => glyph.into(),
        });
    }
    // What its preparation does, or found just now (with its tick).
    let caption: Element<'a, Message> = match &r.caption {
        Some(c) => text(c.text.clone())
            .size(size::CAPTION)
            .font(look::font::body())
            .style(if c.found { Tone::Accent } else { Tone::Faint }.text())
            .wrapping(text::Wrapping::None)
            .boxed(),
        None => Space::new().width(0).boxed(),
    };
    let content = row![
        lead,
        audit_badge(r),
        title(r.title.clone(), tone, r.current.is_some()),
        caption,
        container(ready).width(FACT).center_x(FACT),
        facts,
        known(&r.known),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center);
    list_row(content.boxed())
        .selected(r.selected)
        .on_press(Message::Act(Action::ClickRow(r.index)))
        .on_grab(move |bounds: Rectangle, at: Point| {
            let rows = Rectangle {
                x: bounds.x,
                y: bounds.y - slot as f32 * bounds.height,
                width: bounds.width,
                height: shown as f32 * bounds.height,
            };
            Message::Grab(
                Grab::QueueRow {
                    rows,
                    row: bounds.height,
                },
                at,
            )
        })
        .on_right_press(Message::Act(Action::EnqueueRow(r.index)))
        .into()
}

/// The id of what a queue icon's tip shows beside its words: the stems'
/// outlines, the story's pictures, the latest scene's Gaussians.
pub const TIP_ID: &str = "queue-tip";

/// How wide a stem's outline is drawn in its tip, and how high.
const OUTLINE: (f32, f32) = (240.0, 16.0);
/// How wide a story's picture is drawn in its tip, and how many a row.
const THUMB: (f32, usize) = (72.0, 4);
/// How wide the latest scene's Gaussians are drawn in their tip: a row of
/// the story's pictures' width.
const PREVIEW: f32 = THUMB.0 * THUMB.1 as f32;

/// What a queue icon's `tip` shows: its words; the stems' outlines, a row
/// each (vocals, drums, bass, other), "…" while they are read; the story's
/// pictures small, [`THUMB`] a row, each made ready for the GPU once
/// ([`widgets::thumbs`]); the latest scene's Gaussians [`PREVIEW`] wide,
/// its words under it.
fn tip_shown<'a>(tip: &Tip) -> Element<'a, Message> {
    match tip {
        Tip::Words(said) => widgets::tip::words(said.clone()),
        Tip::Outlines(None) => widgets::tip::words("…".to_owned()),
        Tip::Outlines(Some(outlines)) => {
            let rows = [(3, "vocals"), (1, "drums"), (0, "bass"), (2, "other")].map(|(k, name)| {
                let peaks = outlines.levels[k].iter().map(|&l| f32::from(l) / 255.0);
                let wave = widgets::wave(peaks.collect(), look::accent()).view(OUTLINE.1);
                row![
                    text(name)
                        .size(size::CAPTION)
                        .font(look::font::body())
                        .color(look::ink())
                        .width(48.0),
                    container(wave).width(OUTLINE.0),
                ]
                .spacing(space::S)
                .align_y(Alignment::Center)
                .boxed()
            });
            container(Column::with_children(rows).spacing(space::XS))
                .id(TIP_ID)
                .boxed()
        }
        Tip::Pictures(thumbs) => {
            let rows = thumbs.chunks(THUMB.1).map(|some| {
                let small = some.iter().map(|t| -> Element<'a, Message> {
                    iced::widget::Image::new(widgets::thumbs::handle(t))
                        .width(THUMB.0)
                        .boxed()
                });
                Row::<Element<'a, Message>>::with_children(small)
                    .spacing(space::XS)
                    .boxed()
            });
            container(Column::<Element<'a, Message>>::with_children(rows).spacing(space::XS))
                .id(TIP_ID)
                .boxed()
        }
        Tip::Preview { picture, said } => container(
            column![
                iced::widget::Image::new(widgets::thumbs::handle(picture)).width(PREVIEW),
                widgets::tip::words(said.clone()),
            ]
            .spacing(space::XS),
        )
        .id(TIP_ID)
        .boxed(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path too long for its line loses its first parts, an `…` in
    /// their place; the folder itself always stays.
    #[test]
    fn the_path_drops_its_first_parts_to_fit() {
        let crumbs: Vec<String> = ["F:", "Music", "A very long folder name", "Album"]
            .map(str::to_owned)
            .into();
        assert_eq!(dropped(&crumbs, 1000.0), 0);
        assert_eq!(dropped(&crumbs, 200.0), 3);
        let kept = dropped(&crumbs, 320.0);
        assert!((1..3).contains(&kept), "{kept}");
        assert_eq!(dropped(&crumbs, 10.0), 3);
    }

    /// The page is the whole rows that fit under the path line, above
    /// the panel's foot.
    #[test]
    fn the_page_is_the_rows_that_fit() {
        let over = HEAD + PLACE + FOOT;
        assert_eq!(rows_in(over + 10.0 * height::ROW), 10);
        assert_eq!(rows_in(over + 10.0 * height::ROW - 1.0), 9);
        assert_eq!(rows_in(10.0), 0);
    }
}
