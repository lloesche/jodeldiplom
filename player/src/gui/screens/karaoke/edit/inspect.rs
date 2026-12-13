//! Inspect in the window's own widgets, under Edit Mode's waveform: its
//! controls, the names of its rows (drawn by the window's lanes:
//! [`crate::gui::lanes::inspect`]) with the transcripts' text over them,
//! and the label lane with its palette.
//!
//! Everything Edit Mode draws and takes presses on goes by one time map
//! ([`Axis`]): the pill lane (the stage lays the lane by it in pixels:
//! [`crate::gui::stage::Stage::song_lane`]), the waveform, every row and
//! the label lane. The rows are made from the state by
//! [`crate::gui::stage_view::StageView::inspect_rows`] (the same rows
//! while what they are made from is the same) and handed down.
use super::*;
use crate::core::karaoke::edit::labels::{stack, Label, LabelAct, LabelKind};
use crate::core::lyric_edit::Selected;
use crate::gui::lanes::inspect::Plot;
use crate::gui::pointer::Grab;
use crate::gui::stage::Axis;
use crate::view::karaoke::inspect::shown;
use edit::inspect::{Act, Inspector, Track, TrackKind};
use iced::widget::{mouse_area, scrollable, Column};

/// The width of the rows' names at their left, in points.
const LABEL: f32 = 84.;
/// The height of the controls' band over the rows, in points.
const TOOLS: f32 = look::height::SMALL_CONTROL + 14.;
/// The height of the label lane's palette, in points.
const PALETTE: f32 = look::height::SMALL_CONTROL + 6.;
/// The height of a row of the label lane, in points.
const LANE_ROW: f32 = 18.;
/// How many rows of the label lane show at their full height: more share
/// their room. Their room is kept whatever the labels.
const LANE_ROWS: usize = 4;
/// How near a label's edge a press takes the edge, in points.
const EDGE: f32 = 6.;

fn open(state: &State) -> Option<&Inspector> {
    edit::edit_mode(state)
        .map(|e| &e.inspector)
        .filter(|i| i.open)
}

/// The width of the names left of the waveform and the rows while Edit
/// Mode is on.
pub(super) fn gutter(state: &State) -> f32 {
    if edit::on(state) {
        LABEL
    } else {
        0.
    }
}

/// The panel's top in a window `height` points high, and the room its
/// rows have (whatever their number).
fn place(height: f32) -> (f32, f32) {
    let (top, h) = strip_place(height);
    (top + h + AIR, (height * 0.24).max(24.))
}

/// Where Inspect's parts are in a window, in points.
struct Layout {
    /// The panel's top.
    top: f32,
    /// A row's height.
    step: f32,
    /// The rows shown.
    rows: Vec<Track>,
    /// Whether some do not fit (Next rows pages on).
    more: bool,
    /// The rows' height.
    height: f32,
    /// A row of the label lane's height.
    lane_row: f32,
    /// The label lane's rows.
    lane_rows: usize,
}

impl Layout {
    /// The label lane's height.
    fn lane(&self) -> f32 {
        self.lane_row * self.lane_rows as f32
    }
}

/// Inspect's layout in a window of `size`, its rows of `all` (every row
/// there is: [`crate::view::karaoke::inspect::rows`]).
fn layout(state: &State, size: Size, all: &[Track]) -> Layout {
    let (top, room) = place(size.height);
    let cap = (room / 21.).floor() as usize;
    let all = shown(state, all);
    let mut units = 0;
    let rows: Vec<Track> = (all.iter())
        .take_while(|r| {
            if units != 0 && units + r.units() > cap {
                return false;
            }
            units += r.units();
            true
        })
        .cloned()
        .collect();
    let step = (room / units.max(1) as f32).min(28.);
    let lane_rows = edit::edit_mode(state)
        .map_or(0, |e| stack(e.labels.list()).1)
        .max(1);
    let lane_row = LANE_ROW * (LANE_ROWS as f32 / lane_rows as f32).min(1.);
    Layout {
        top,
        step,
        height: step * units as f32,
        more: all.len() > rows.len(),
        rows,
        lane_row,
        lane_rows,
    }
}

/// Where, in points from the window's top, the stage's lane must start
/// below Inspect's panel while it is open (its glass's top: the stage
/// works out its band from it, [`crate::gui::stage::Lane::inset_for`]):
/// the room of the rows and of the label lane's rows, whatever is in them,
/// so the lane never moves as rows or labels come and go.
pub(crate) fn reserved(state: &State, size: Size) -> Option<f32> {
    open(state)?;
    let (top, room) = place(size.height);
    Some(top + TOOLS + room + PALETTE + LANE_ROW * LANE_ROWS as f32)
}

/// The seconds the waveform and the rows show in a window of `size`.
pub(super) fn window(i: &Inspector, size: Size, heard: f64) -> (f64, f64) {
    let axis = Axis::new(i, size, heard);
    (
        axis.time(space::XL + LABEL),
        axis.time((size.width - space::XL).max(space::XL + LABEL + 1.)),
    )
}

/// The rows of `all` for the window's lanes to draw in a window of `size`
/// at `scale` pixels a point, the waveform's spot `voice` the time they go
/// by.
pub(crate) fn spot(
    state: &State,
    size: Size,
    scale: f32,
    heard: f64,
    (voice, all): (Option<&LaneSpot>, &[Track]),
) -> Option<LaneSpot> {
    let i = open(state)?;
    let l = layout(state, size, all);
    if l.rows.is_empty() {
        return None;
    }
    let px = |v: f32| (v * scale).round().max(0.) as usize;
    let x = px(space::XL + LABEL);
    let w = px(size.width - space::XL).checked_sub(x)?;
    if w == 0 {
        return None;
    }
    let (span, head) = if let Some(LaneSpot {
        part: Part::Wave(p, _),
        ..
    }) = voice
    {
        ((p.start, p.end, p.follow), p.playhead)
    } else {
        crate::core::karaoke::song_index(state)?;
        let (a, b) = window(i, size, heard);
        ((a, b, None), Some(heard))
    };
    Some(LaneSpot {
        rect: (x, px(l.top + TOOLS), w, px(l.height)),
        part: Part::Inspect(Plot {
            span,
            head,
            rows: l.rows,
        }),
    })
}
/// A row's name, as the window says it.
fn name(kind: TrackKind) -> String {
    use crate::core::karaoke::TakeName;
    match kind {
        TrackKind::Spectrogram => "Spectrogram".into(),
        TrackKind::Source => "Source".into(),
        TrackKind::RawCtc => "Raw CTC".into(),
        TrackKind::Aligner(v) => super::super::take_name(TakeName::Aligner(v)),
        TrackKind::Letters => "Letters".into(),
        TrackKind::Windows => "Windows".into(),
        TrackKind::Asr => "ASR".into(),
        TrackKind::Audit => super::super::take_name(TakeName::Audited),
        TrackKind::Saved => super::super::take_name(TakeName::Saved),
    }
}

/// Keep each prefix visible even when the clip began before this viewport.
/// Only the label stops at the next start. The tip reports the full clip.
fn clip_boxes(
    track: &Track,
    (start, end): (f64, f64),
    width: f32,
) -> impl Iterator<Item = (f32, f32, &edit::inspect::Mark)> {
    let x = move |time: f64| ((time - start) / (end - start)).clamp(0., 1.) as f32 * width;
    track
        .marks
        .iter()
        .enumerate()
        .take_while(move |(_, m)| m.start < end)
        .filter_map(move |(k, m)| {
            let stop = track.marks.get(k + 1).map_or(m.end, |n| m.end.min(n.start));
            if stop <= start {
                return None;
            }
            let left = x(m.start);
            let right = x(stop);
            (right > left).then_some((left, right - left, m))
        })
}

/// The transcripts' text over their rows, each clip's whole text in its
/// tip.
fn transcripts<'a>(layout: &Layout, span: (f64, f64), width: f32) -> Element<'a, Message> {
    let mut layer = Stack::new().width(Fill).height(layout.height);
    let mut top = 0.;
    for track in &layout.rows {
        let height = layout.step * track.units() as f32;
        if track.kind.transcript() {
            for (left, w, m) in clip_boxes(track, span, width) {
                let full = if m.text.is_empty() {
                    "No words detected"
                } else {
                    &m.text
                };
                let tip = format!("{:.2}–{:.2} s\n{full}", m.start, m.end);
                let label = text(full.replace(['\n', '\r'], " "))
                    .size(size::CAPTION.min(height * 0.68))
                    .font(look::font::numbers())
                    .color(if m.text.is_empty() {
                        look::dim_ink()
                    } else {
                        look::ink()
                    })
                    .width(Fill)
                    .wrapping(text::Wrapping::None)
                    .ellipsis(text::Ellipsis::End);
                let cell = container(label)
                    .padding([0., 4_f32.min(w / 2.)])
                    .clip(true)
                    .width(w)
                    .height(height)
                    .align_y(Alignment::Center);
                layer = layer.push(
                    pin(widgets::tip(cell.boxed(), tip))
                        .x(LABEL + left)
                        .y(top)
                        .boxed(),
                );
            }
        }
        top += height;
    }
    layer.boxed()
}

/// Inspect over the stage in a window of `size`: the waveform's zoom
/// readout and its gestures, and while open the panel under it (its
/// controls, its rows' names and transcripts, the label lane).
pub(super) fn panel<'a>(state: &State, size: Size, all: &[Track]) -> Option<Element<'a, Message>> {
    let e = edit::edit_mode(state)?;
    let i = &e.inspector;
    let axis = Axis::new(i, size, state.heard());
    let gestures = move || {
        widgets::area()
            .on_right_press(move |_, at| Message::Grab(Grab::edit_pan(axis, at, None), at))
            .on_scroll(|_, _, delta| Message::Act(crate::gui::pointer::edit_zoom(delta)))
    };
    let msg = |a| act(EditAct::Inspect(a));
    let (top, height) = strip_place(size.height);
    let readout = container(
        text(format!("{:.2}×", i.magnification()))
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(look::dim_ink()),
    )
    .width(LABEL)
    .height(height)
    .align_y(Alignment::Center);
    let waveform = iced::widget::stack![readout, gestures().boxed()]
        .width((size.width - 2. * space::XL).max(1.))
        .height(height);
    let waveform = pin(waveform)
        .x(space::XL)
        .y(top - lifted(size.height, edit::shown(state)))
        .boxed();
    if !i.open {
        return Some(waveform);
    }
    let l = layout(state, size, all);
    let mut keys = Row::<Element<'a, Message>>::new()
        .spacing(space::XS)
        .align_y(Alignment::Center);
    if !all.is_empty() {
        keys = keys.push(tracks(i, all));
    }
    let solo = match crate::core::stems::solo_issue(state) {
        Some(why) if !i.solo => widgets::ghost(why),
        Some(_) => widgets::secondary("Cancel solo").on_press(msg(Act::Solo)),
        None => widgets::secondary(if i.solo { "Restore mix" } else { "Solo vocals" })
            .on_press(msg(Act::Solo)),
    };
    keys = keys.push(solo.small().id("inspect-solo").into());
    let note = |s: &'static str| text(s).size(size::CAPTION).color(look::dim_ink()).boxed();
    if i.pending.is_some() {
        keys = keys.push(note("Reading saved tracks…"));
    } else if i.failed {
        keys = keys.push(note("Vocal tracks unavailable"));
    }
    if l.more {
        keys = keys.push(
            widgets::secondary("Next rows")
                .small()
                .id("inspect-next-rows")
                .on_press(msg(Act::Page(l.rows.len())))
                .into(),
        );
    }
    if all.is_empty() && i.pending.is_none() && !i.failed {
        keys = keys.push(note("No timed comparison tracks available"));
    }
    let controls = container(keys)
        .width(Fill)
        .height(TOOLS)
        .align_y(Alignment::Center);
    let names = container(l.rows.iter().fold(Column::new(), |names, r| {
        let caption = |s: String| {
            text(s)
                .font(look::font::label())
                .size(size::CAPTION)
                .color(look::accent())
        };
        let label = if r.spectrum.is_some() && l.step >= 19. {
            iced::widget::column![
                caption("8 kHz".into()),
                Space::new().height(Fill),
                caption("1.6 kHz".into()),
                Space::new().height(Fill),
                caption("0 Hz".into())
            ]
            .boxed()
        } else {
            caption(name(r.kind)).boxed()
        };
        names.push(
            container(label)
                .width(LABEL)
                .height(l.step * r.units() as f32)
                .align_y(Alignment::Center),
        )
    }))
    .style(|_| container::Style::default().background(look::panel()));
    let width = (size.width - 2. * space::XL).max(1.);
    let lane_width = (width - LABEL).max(0.);
    let panel = iced::widget::column![
        container(controls).style(|_| container::Style::default().background(look::panel())),
        iced::widget::stack![
            container(names).width(Fill).height(l.height),
            transcripts(&l, window(i, size, state.heard()), lane_width),
            gestures().boxed()
        ]
        .height(l.height),
        palette(e),
        label_lane(e, &l, axis, lane_width),
    ]
    .width(width);
    let mut stack = Stack::<Element<'a, Message>>::new();
    if i.tracks {
        stack = stack.push(
            mouse_area(Space::new().width(Fill).height(Fill))
                .on_press(msg(Act::Tracks))
                .boxed(),
        );
    }
    Some(
        stack
            .push(waveform)
            .push(pin(opaque(panel)).x(space::XL).y(l.top).boxed())
            .width(Fill)
            .height(Fill)
            .boxed(),
    )
}

/// The Tracks menu over its button: every row of `all`, checked while it
/// shows.
fn tracks<'a>(i: &Inspector, all: &[Track]) -> Element<'a, Message> {
    let visible = all.iter().filter(|r| !i.hidden.contains(&r.kind)).count();
    let anchor = widgets::secondary(format!("Tracks · {visible} ▾"))
        .small()
        .id("inspect-tracks")
        .on_press(act(EditAct::Inspect(Act::Tracks)));
    let menu = i.tracks.then(|| {
        let mut list = Column::<Element<'a, Message>>::new();
        for r in all {
            let checked = !i.hidden.contains(&r.kind);
            let line = row![
                widgets::check(checked, false),
                text(name(r.kind)).size(size::BODY).color(look::ink())
            ]
            .spacing(space::M)
            .align_y(Alignment::Center);
            list = list.push(
                mouse_area(container(line).padding(space::S).width(Fill))
                    .interaction(iced::mouse::Interaction::Pointer)
                    .on_press(act(EditAct::Inspect(Act::Row(r.kind))))
                    .boxed(),
            );
        }
        let scroll = scrollable(list).width(Fill).height(iced::Length::Shrink);
        widgets::choices::floating(scroll.boxed()).boxed()
    });
    widgets::dropdown::dropdown(anchor, menu, 200., None)
}

/// A label kind as the label lane names it, short.
fn kind_name(kind: LabelKind) -> &'static str {
    match kind {
        LabelKind::Breath => "Breath",
        LabelKind::BackingVocals => "Backing",
        LabelKind::ExtraSinging => "Extra singing",
        LabelKind::Vocalise => "Vocalise",
        LabelKind::Spoken => "Spoken",
        LabelKind::ShoutOrLaugh => "Shout, laugh",
        LabelKind::TwoLeadVoices => "Two leads",
        LabelKind::HeavyEffect => "Heavy effect",
        LabelKind::Unclear => "Unclear",
        LabelKind::VoiceLikeInstrument => "Instrument",
    }
}

/// A label kind's colour: its own of the look's label colours, as clay.
fn kind_color(kind: LabelKind) -> iced::Color {
    look::tint(look::label(kind), look::clay(), 0.7)
}

/// The label lane's palette: "Labels", then each kind with its number key,
/// the one a drag places turned over ([`chip`]).
fn palette<'a>(e: &edit::EditMode) -> Element<'a, Message> {
    let picked = e.labels.kind;
    let mut chips = Row::<Element<'a, Message>>::new()
        .spacing(space::XS)
        .align_y(Alignment::Center);
    for (k, kind) in LabelKind::ALL.into_iter().enumerate() {
        let key = (k + 1) % 10;
        let chosen = kind == picked;
        let chip = container(
            text(format!("{key} {}", kind_name(kind)))
                .size(size::CAPTION)
                .font(look::font::body())
                .color(chip_ink(kind, chosen))
                .wrapping(text::Wrapping::None),
        )
        .padding([2., space::S])
        .style(move |_| chip(kind, chosen, look::radius::CONTROL));
        chips = chips.push(
            mouse_area(chip)
                .interaction(iced::mouse::Interaction::Pointer)
                .on_press(act(EditAct::Label(LabelAct::Kind(kind))))
                .boxed(),
        );
    }
    let caption = text("Labels")
        .font(look::font::label())
        .size(size::CAPTION)
        .color(look::accent());
    container(
        row![container(caption).width(LABEL), chips]
            .align_y(Alignment::Center)
            .height(PALETTE),
    )
    .width(Fill)
    .style(|_| container::Style::default().background(look::panel()))
    .boxed()
}

/// The label lane `lane_width` wide (after its name), as `l` lays it, by
/// `axis`: each label of `e` a piece of clay in its kind's colour in its
/// row (the one selected turned over: [`chip`]); a press on it holds it, by
/// an edge or its body, a press off every label places one, a right-click
/// takes one out, the wheel zooms.
fn label_lane<'a>(
    e: &edit::EditMode,
    l: &Layout,
    axis: Axis,
    lane_width: f32,
) -> Element<'a, Message> {
    let left = space::XL + LABEL;
    let list = e.labels.list();
    let (rows, _) = stack(list);
    let mut chips = Stack::new().width(lane_width).height(l.lane());
    for (k, (label, row)) in list.iter().zip(&rows).enumerate() {
        let Some((x, w)) = span(*label, axis, left, lane_width) else {
            continue;
        };
        let selected = e.editor.selected == Some(Selected::Label(k));
        let kind = label.kind;
        let chip = container(
            text(kind_name(kind))
                .size(size::CAPTION.min(l.lane_row * 0.75))
                .font(look::font::body())
                .color(chip_ink(kind, selected))
                .wrapping(text::Wrapping::None)
                .ellipsis(text::Ellipsis::End),
        )
        .padding([0., 3_f32.min(w / 2.)])
        .clip(true)
        .width(w)
        .height((l.lane_row - 2.).max(1.))
        .align_y(Alignment::Center)
        .style(move |_| chip(kind, selected, 4.0));
        chips = chips.push(pin(chip).x(x).y(*row as f32 * l.lane_row + 1.).boxed());
    }
    let row_height = l.lane_row;
    let gestures = widgets::area()
        .id("inspect-label-lane")
        .interaction(iced::mouse::Interaction::Crosshair)
        .on_press(move |b, at| {
            let grab = Grab::Label {
                axis,
                top: b.y,
                row: row_height,
                edge: EDGE,
            };
            Message::Grab(grab, at)
        })
        .on_right_press(move |b, at| {
            act(EditAct::Label(LabelAct::Remove {
                time: axis.time(at.x),
                row: ((at.y - b.y) / row_height).max(0.) as usize,
            }))
        })
        .on_scroll(|_, _, delta| Message::Act(crate::gui::pointer::edit_zoom(delta)));
    let name = text("Lane")
        .font(look::font::label())
        .size(size::CAPTION)
        .color(look::dim_ink());
    let lane = iced::widget::stack![chips, Element::from(gestures)];
    container(
        row![
            container(name)
                .width(LABEL)
                .height(l.lane())
                .align_y(Alignment::Center),
            container(lane)
                .width(lane_width)
                .height(l.lane())
                .clip(true)
        ]
        .height(l.lane()),
    )
    .width(Fill)
    .style(|_| container::Style::default().background(look::panel()))
    .boxed()
}

/// Where `label` is in the label lane `width` wide whose left is `left`
/// across the window, by `axis`: its left from the lane's and its width
/// (two points at least); none outside it.
fn span(label: Label, axis: Axis, left: f32, width: f32) -> Option<(f32, f32)> {
    let (a, b) = (axis.x(label.start) - left, axis.x(label.end) - left);
    if b < 0. || a > width {
        return None;
    }
    let (a, b) = (a.max(-2.), b.min(width + 2.));
    Some((a, (b - a).max(2.)))
}

/// A chip of `kind` (a label, a kind on the palette), `radius` round: its
/// kind's clay edged in thread; selected (the label selected, the kind a
/// drag places), turned over: dark ink edged in its kind's colour, its
/// words in that colour ([`chip_ink`]), to be seen on any kind's colour.
fn chip(kind: LabelKind, selected: bool, radius: f32) -> container::Style {
    let (fill, edge, width) = if selected {
        (look::clay_ink(), kind_color(kind), 2.)
    } else {
        (kind_color(kind), look::thread(), 1.)
    };
    container::Style::default()
        .background(fill)
        .border(iced::Border {
            color: edge,
            width,
            radius: radius.into(),
        })
}

/// The words on a chip of `kind` ([`chip`]): ink, or (selected) its kind's
/// colour.
fn chip_ink(kind: LabelKind, selected: bool) -> iced::Color {
    if selected {
        kind_color(kind)
    } else {
        look::clay_ink()
    }
}

#[cfg(test)]
mod tests;
