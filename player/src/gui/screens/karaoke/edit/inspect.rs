//! Inspect in the window's own widgets, under Edit Mode's waveform: its
//! controls, the names of its rows (drawn by the window's lanes:
//! [`crate::gui::lanes::inspect`]) with the transcripts' text over them.
//!
//! Everything Edit Mode draws and takes presses on goes by one time map
//! ([`Axis`]: the song's own lane as Karaoke mode lays it, zoomed): the
//! pill lane and its labels (the stage lays the lane: [`crate::gui::stage::Stage::song_lane`]),
//! the waveform and every row (their grids stretched where the lane runs
//! faster: [`Axis::warp`]), the transcripts' text and the guides. The rows are made from the state by
//! [`crate::gui::stage_view::StageView::inspect_rows`] (the same rows
//! while what they are made from is the same) and handed down.
use super::*;
use crate::gui::lanes::inspect::Plot;
use crate::gui::pointer::Grab;
use crate::gui::stage::Axis;
use crate::view::karaoke::inspect::shown;
use edit::inspect::{Act, Inspector, Track, TrackKind};
use iced::widget::{mouse_area, scrollable, Column};

/// The width of the rows' names at their left, in points.
const LABEL: f32 = 84.;
/// The most of the window's height Inspect's rows take.
const ROWS: f32 = 0.24;
/// The least room Inspect's rows take, in points.
const LEAST_ROWS: f32 = 24.;
/// The height of the controls' band over the rows, in points.
const TOOLS: f32 = look::height::SMALL_CONTROL + 14.;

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
/// rows have (whatever their number): [`ROWS`] of the height at most, and
/// no more than leaves the stage's lane, moved down under the panels and
/// the labels' palette, its whole height over the progress bar
/// ([`crate::gui::stage::LOWEST_GLASS`]); [`LEAST_ROWS`] at least.
fn place(height: f32) -> (f32, f32) {
    let (top, h) = strip_place(height);
    let panel = top + h + AIR;
    let lowest = height * crate::gui::stage::LOWEST_GLASS - super::labels::PALETTE;
    let room = (height * ROWS).min(lowest - panel - TOOLS).max(LEAST_ROWS);
    (panel, room)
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
    Layout {
        top,
        step,
        height: step * units as f32,
        more: all.len() > rows.len(),
        rows,
    }
}

/// Where, in points from the window's top, Edit Mode's panels over the
/// labels' palette end (Edit Mode all the way in): Inspect's while it is
/// open (the room of its rows, whatever is in them, so nothing under it
/// moves as rows come and go), else the waveform's.
pub(super) fn bottom(state: &State, size: Size) -> f32 {
    if open(state).is_some() {
        let (top, room) = place(size.height);
        top + TOOLS + room
    } else {
        let (top, high) = strip_place(size.height);
        top + high + AIR
    }
}

/// Where, in points from the window's top, the stage's lane's glass must
/// start while Inspect is open (the whole lane moved down so, laid as it
/// is: [`crate::gui::stage::Lane::lowered`]): under its panels and the
/// labels' palette ([`super::labels::PALETTE`]). None while it is closed:
/// the waveform and the palette fit over the lane where Karaoke mode lays
/// it ([`super::strip_place`]).
pub(crate) fn reserved(state: &State, size: Size) -> Option<f32> {
    open(state)?;
    Some(bottom(state, size) + super::labels::PALETTE)
}

/// What the waveform and the rows show in a window of `size` by `axis`:
/// their grid's span ([`Axis::grid`]).
pub(super) fn window(axis: &Axis, size: Size) -> (f64, f64) {
    let right = (size.width - space::XL).max(space::XL + LABEL + 1.);
    axis.grid((space::XL + LABEL, right))
}

/// The rows of `all` for the window's lanes to draw in a window of `size`
/// at `scale` pixels a point, the waveform's spot `voice` the time they go
/// by (else Edit Mode's time map `axis`).
pub(crate) fn spot(
    state: &State,
    (size, scale): (Size, f32),
    (heard, axis): (f64, Option<&Axis>),
    (voice, all): (Option<&LaneSpot>, &[Track]),
) -> Option<LaneSpot> {
    open(state)?;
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
    let (span, head, warp) = if let Some(LaneSpot {
        part: Part::Wave(p, _),
        ..
    }) = voice
    {
        ((p.start, p.end, p.follow), p.playhead, p.warp.clone())
    } else {
        crate::core::karaoke::song_index(state)?;
        let axis = axis?;
        let (a, b) = window(axis, size);
        ((a, b, None), Some(heard), axis.warp())
    };
    Some(LaneSpot {
        rect: (x, px(l.top + TOOLS), w, px(l.height)),
        part: Part::Inspect(Plot {
            span,
            head,
            warp,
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

/// Keep each prefix visible even when the clip began before this viewport
/// (`width` across from `left`, laid by `axis`: on a lane running right to
/// left, each clip from its right). Only the label stops at the next
/// start. The tip reports the full clip.
fn clip_boxes<'t>(
    track: &'t Track,
    axis: &'t Axis,
    (left, width): (f32, f32),
) -> impl Iterator<Item = (f32, f32, &'t edit::inspect::Mark)> {
    let x = move |time: f64| (axis.x(time) - left).clamp(0., width);
    // The latest time shown: at the right, or at the left where later is
    // further left.
    let end = axis.time(left + width).max(axis.time(left));
    track
        .marks
        .iter()
        .enumerate()
        .take_while(move |(_, m)| m.start < end)
        .filter_map(move |(k, m)| {
            let stop = track.marks.get(k + 1).map_or(m.end, |n| m.end.min(n.start));
            let (a, b) = (x(m.start), x(stop));
            let (left, right) = (a.min(b), a.max(b));
            (right > left).then_some((left, right - left, m))
        })
}
/// The transcripts' text over their rows (`width` across from `left`,
/// laid by `axis`), each clip's whole text in its tip.
fn transcripts<'a>(
    layout: &Layout,
    axis: &Axis,
    (left, width): (f32, f32),
) -> Element<'a, Message> {
    let mut layer = Stack::new().width(Fill).height(layout.height);
    let mut top = 0.;
    for track in &layout.rows {
        let height = layout.step * track.units() as f32;
        if track.kind.transcript() {
            for (at, w, m) in clip_boxes(track, axis, (left, width)) {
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
                        .x(LABEL + at)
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
/// controls, its rows' names and transcripts) with, while a pill is held,
/// the guides at its edges down both ([`guides`]).
pub(super) fn panel<'a>(
    state: &State,
    size: Size,
    all: &[Track],
    axis: Axis,
) -> Option<Element<'a, Message>> {
    let e = edit::edit_mode(state)?;
    let i = &e.inspector;
    let pan = axis.clone();
    let gestures = move || {
        let axis = pan.clone();
        widgets::area()
            .on_right_press(move |_, at| Message::Grab(Grab::edit_pan(axis.clone(), at, None), at))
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
    let top = top - lifted(size.height, edit::shown(state));
    let waveform = pin(waveform).x(space::XL).y(top).boxed();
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
            transcripts(&l, &axis, (space::XL + LABEL, lane_width)),
            gestures().boxed()
        ]
        .height(l.height),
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
    let stack = stack
        .push(waveform)
        .push(pin(opaque(panel)).x(space::XL).y(l.top).boxed());
    let (wave, rows) = (
        (top, top + height),
        (l.top + TOOLS, l.top + TOOLS + l.height),
    );
    let stack = match guides(e, &axis, (wave, rows), size.width) {
        Some(lines) => stack.push(lines),
        None => stack,
    };
    Some(stack.width(Fill).height(Fill).boxed())
}

/// The dots of a guide ([`guides`]): each this long, in points, with as
/// much between them.
const DOT: f32 = 3.;

/// Dotted lines down a canvas, each where across and from where to where
/// down (its own points).
struct Guides {
    /// Each line: across, and its top and bottom.
    lines: Vec<(f32, f32, f32)>,
}

impl iced::widget::canvas::Program<Message> for Guides {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &iced::Renderer,
        _theme: &iced::Theme,
        bounds: iced::Rectangle,
        _cursor: iced::mouse::Cursor,
    ) -> Vec<iced::widget::canvas::Geometry> {
        let mut frame = iced::widget::canvas::Frame::new(renderer, bounds.size());
        let ink = look::alpha(look::accent(), 0.9);
        for &(x, top, bottom) in &self.lines {
            let mut y = top;
            while y < bottom {
                let dot = Size::new(1.5, DOT.min(bottom - y));
                frame.fill_rectangle(iced::Point::new(x - 0.75, y), dot, ink);
                y += 2. * DOT;
            }
        }
        vec![frame.into_geometry()]
    }
}

/// While a pill of `e` is held (a word's or a label's, moved, made longer
/// or shorter, or being placed: [`edit::EditMode::held_span`]), dotted
/// lines at its start and its end down Inspect in a window `width` wide, by
/// the one time map `axis`, so where it lies is read against them as it
/// goes: down the waveform (`wave`, its top and bottom), across its whole
/// width, and down the rows (`rows`), right of their names; none while
/// nothing is held.
fn guides<'a>(
    e: &edit::EditMode,
    axis: &Axis,
    (wave, rows): ((f32, f32), (f32, f32)),
    width: f32,
) -> Option<Element<'a, Message>> {
    let (start, end) = e.held_span()?;
    let top = wave.0.min(rows.0);
    let right = width - space::XL;
    let mut lines = Vec::new();
    for x in [axis.x(start), axis.x(end)] {
        for ((from, to), left) in [(wave, space::XL), (rows, space::XL + LABEL)] {
            if (left..=right).contains(&x) && to > from {
                lines.push((x, from - top, to - top));
            }
        }
    }
    let bottom = wave.1.max(rows.1);
    if lines.is_empty() || bottom <= top {
        return None;
    }
    let lines = iced::widget::canvas(Guides { lines })
        .width(width)
        .height(bottom - top);
    Some(pin(lines).y(top).boxed())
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

#[cfg(test)]
mod tests;
