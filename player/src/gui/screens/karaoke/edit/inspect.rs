//! Inspect in the window's own widgets, under Edit Mode's waveform: its
//! controls, the names of its rows (drawn by the window's lanes:
//! [`crate::gui::lanes::inspect`]) with the transcripts' text over them.
//!
//! While it is open its parts lie on pieces of the pill box's felt, which
//! the stage lays under the window's lanes beside the pill box's own
//! ([`crate::gui::stage::Song::felt`]): one under the waveform, one under
//! the controls and the rows. Each is exactly as wide as the pill box as
//! the stage laid it ([`crate::gui::stage::PillBox`]), the names in a
//! gutter as wide in each, from where the pill box's words start, and the
//! lanes from right of the names to where its words end; what is on a
//! piece keeps clear of its stitches. Where everything lies is worked out
//! once ([`Panels::of`]) and read by all that lays it.
//!
//! Everything Edit Mode draws and takes presses on goes by one time map
//! ([`Axis`]: the song's own lane as Karaoke mode lays it, zoomed): the
//! pill lane and its labels (the stage lays the lane: [`crate::gui::stage::Stage::song_lane`]),
//! the waveform and every row (their grids stretched where the lane runs
//! faster: [`Axis::warp`], each lane's grid the span its own pixels show:
//! [`Panels::lanes`]), the transcripts' text and the guides. The rows are made from the state by
//! [`crate::gui::stage_view::StageView::inspect_rows`] (the same rows
//! while what they are made from is the same) and handed down.
use super::*;
use crate::gui::lanes::inspect::Plot;
use crate::gui::pointer::{Grab, StretchGrab};
use crate::gui::stage::Axis;
use crate::view::karaoke::inspect::shown;
use edit::inspect::{Act, Inspector, Track, TrackKind};
use edit::stretch::Grip;
use iced::widget::{mouse_area, scrollable, Column};
use iced::Point;
use std::sync::Arc;

/// The width of the rows' names at their left, in points.
const LABEL: f32 = 84.;
/// The most of the window's height Inspect's controls and rows take
/// (with the felt under them and the waveform's, the rows have that much
/// less).
const ROWS: f32 = 0.24;
/// The least room Inspect's controls and rows take, in points (with the
/// felt, the rows may have none).
const LEAST_ROWS: f32 = 24.;
/// The least height of a row, in points.
const LEAST_ROW: f32 = 21.;
/// The most height of a row, in points.
const MOST_ROW: f32 = 28.;
/// The height of the controls' band over the rows, in points.
const TOOLS: f32 = look::height::SMALL_CONTROL + 14.;
/// The air the controls' band keeps over and under its buttons, in points.
const TOOLS_AIR: f32 = (TOOLS - look::height::SMALL_CONTROL) / 2.;
/// The air between the waveform's felt and the rows', in points.
const GAP: f32 = space::XS;
/// The air between the controls' buttons and the rows, in points.
const TOOLS_UNDER: f32 = 2.;

/// Where Edit Mode's waveform and Inspect's parts lie in a window, in
/// points: worked out once ([`Panels::of`]) and read by all that lays them
/// (the waveform's lane, the rows' lane, the widgets over them, the labels'
/// palette, the felt the stage lays, the room kept over the stage's lane).
#[derive(Clone, Debug)]
pub struct Panels {
    /// The waveform's lane: its top (as far in as Edit Mode is) and its
    /// height.
    wave: (f32, f32),
    /// The ruler's top, over the waveform (and its felt), as far in as
    /// Edit Mode is ([`super::ruler`]).
    ruler: f32,
    /// Where the waveform's and the rows' lanes run across, on whole
    /// pixels: each shows its grid's span over them ([`Axis::grid`]), so
    /// each moment is where the time map has it.
    lanes: (f32, f32),
    /// Where the names start across: the zoom readout's, the rows', the
    /// labels' palette's.
    names: f32,
    /// Where the panels over the labels' palette end (Edit Mode all the
    /// way in).
    bottom: f32,
    /// Inspect's parts, while it is open.
    open: Option<Open>,
}

/// Where Inspect's parts lie while it is open, in points.
#[derive(Clone, Debug)]
struct Open {
    /// Its felt: the waveform's piece (as far in as Edit Mode is) and the
    /// controls' and the rows' piece, each from the pill box's left to its
    /// right.
    felt: [Rectangle; 2],
    /// The pill box's felt they are made of.
    cloth: crate::gui::stage::Cloth,
    /// The controls' band's top.
    tools_y: f32,
    /// The rows' top.
    rows_y: f32,
    /// The rows shown.
    shown: RowsShown,
    /// The zoom readout's box: in the names' gutter of the waveform's
    /// felt, its whole height inside the felt's stitches.
    readout: Rectangle,
}

/// The rows Inspect shows.
#[derive(Clone, Debug)]
struct RowsShown {
    /// A row's height.
    step: f32,
    /// The rows.
    rows: Vec<Track>,
    /// Whether some do not fit (Next rows pages on).
    more: bool,
    /// Their height.
    height: f32,
}

impl RowsShown {
    /// The rows of `all` (every row there is:
    /// [`crate::view::karaoke::inspect::rows`]) `state` shows, paged on,
    /// that fit in `room` points: none where not one does (and then none
    /// to page on to).
    fn of(state: &State, all: &[Track], room: f32) -> RowsShown {
        let cap = (room.max(0.) / LEAST_ROW).floor() as usize;
        let all = shown(state, all);
        let mut units = 0;
        let rows: Vec<Track> = (all.iter())
            .take_while(|r| {
                if units + r.units() > cap && (units != 0 || cap == 0) {
                    return false;
                }
                units += r.units();
                true
            })
            .cloned()
            .collect();
        let step = (room / units.max(1) as f32).min(MOST_ROW);
        RowsShown {
            step,
            height: step * units as f32,
            more: !rows.is_empty() && all.len() > rows.len(),
            rows,
        }
    }
}

/// `x` points on the nearest whole pixel at `scale` pixels a point.
fn whole(x: f32, scale: f32) -> f32 {
    (x * scale).round() / scale
}

impl Panels {
    /// Where everything lies for `state` in a window of `size` points at
    /// `scale` pixels a point, the rows of `all`: Inspect's parts while it
    /// is open ([`Open::of`]), else the waveform alone ([`Panels::closed`]).
    pub fn of(state: &State, (size, scale): (Size, f32), all: &[Track]) -> Panels {
        let scale = scale.max(0.1);
        let (top, high) = strip_place(size.height);
        let lift = lifted(size.height, edit::shown(state));
        let open = edit::edit_mode(state).is_some_and(|e| e.inspector.open);
        match open {
            true => Open::of(state, (size, scale), (top, high, lift), all),
            false => Panels::closed(state, (size, scale), (top, high, lift)),
        }
    }

    /// The waveform alone in a window of `size` at `scale`, all of Edit
    /// Mode in from `top`, `high` high, lifted by `lift`: right of the
    /// names' gutter to the window's air, the labels' palette under it.
    fn closed(state: &State, (size, scale): (Size, f32), (top, high, lift): Band) -> Panels {
        let x0 = whole(space::XL + gutter(state), scale);
        let x1 = whole(size.width - space::XL, scale).max(x0 + 1. / scale);
        Panels {
            wave: (top - lift, high),
            ruler: top - lift - super::ruler::RULER,
            lanes: (x0, x1),
            names: space::XL,
            bottom: top + high + AIR,
            open: None,
        }
    }

    /// Whether Inspect's parts are laid.
    pub(super) fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// The waveform's lane: its top and its height.
    pub(super) fn wave(&self) -> (f32, f32) {
        self.wave
    }

    /// The ruler's top, over the waveform.
    pub(super) fn ruler_y(&self) -> f32 {
        self.ruler
    }

    /// Where the waveform's and the rows' lanes run across.
    pub(super) fn lanes(&self) -> (f32, f32) {
        self.lanes
    }

    /// Where the labels' palette starts across.
    pub(super) fn names(&self) -> f32 {
        self.names
    }

    /// Where, in points from the window's top, Edit Mode's panels over the
    /// labels' palette end (Edit Mode all the way in): Inspect's while it
    /// is open (the room of its rows, whatever is in them, so nothing under
    /// it moves as rows come and go), else the waveform's.
    pub(super) fn bottom(&self) -> f32 {
        self.bottom
    }

    /// Where, in points from the window's top, the stage's lane's glass
    /// must start while Inspect is open (the whole lane moved down so, laid
    /// as it is: [`crate::gui::stage::Lane::lowered`]): under its panels and
    /// the labels' palette ([`super::labels::PALETTE`]). None while it is
    /// closed: the waveform and the palette fit over the lane where Karaoke
    /// mode lays it ([`super::strip_place`]).
    pub(crate) fn reserved(&self) -> Option<f32> {
        self.open
            .as_ref()
            .map(|_| self.bottom + super::labels::PALETTE)
    }

    /// The pill box's felt and where the stage lays it under Inspect's
    /// parts while it is open; nowhere else.
    pub(crate) fn felt(&self) -> Option<(crate::gui::stage::Cloth, [Rectangle; 2])> {
        self.open.as_ref().map(|o| (o.cloth, o.felt))
    }
}
/// The waveform's band: its top (Edit Mode all the way in), its height,
/// and how far up Edit Mode is lifted.
type Band = (f32, f32, f32);

impl Open {
    /// Inspect's parts in a window of `size` at `scale`, the waveform's
    /// band from `top`, `high` high, lifted by `lift`, its rows of `all`:
    /// on the pill box's felt, exactly as wide as the stage lays it in this
    /// window ([`crate::gui::stage::PillBox::in_area`]).
    ///
    /// Its controls and rows end where they did before they lay on felt
    /// (so the stage's lane goes no deeper): [`ROWS`] of the height at
    /// most, no more than leaves the stage's lane, moved down under them
    /// and the labels' palette, its whole height over the progress bar
    /// ([`crate::gui::stage::LOWEST_GLASS`]), [`LEAST_ROWS`] at least; the
    /// felt under the waveform and under them taken from the rows' room.
    fn of(
        state: &State,
        (size, scale): (Size, f32),
        (top, high, lift): Band,
        all: &[Track],
    ) -> Panels {
        let height = size.height;
        let area = (0., 0., size.width * scale, height * scale);
        let pill_box = crate::gui::stage::PillBox::in_area(area).in_units(scale);
        let pad = pill_box.cloth.stitched() / scale;
        let (left, right) = pill_box.sides;
        let names = pill_box.inside.0;
        let x0 = whole(names + LABEL, scale);
        let x1 = whole(pill_box.inside.1, scale).max(x0 + 1. / scale);
        // Where the controls and the rows started and ended before the felt.
        let before = top + high + AIR;
        let lowest = height * crate::gui::stage::LOWEST_GLASS - super::labels::PALETTE;
        let room = (height * ROWS).min(lowest - before - TOOLS).max(LEAST_ROWS);
        let bottom = before + TOOLS + room;
        // On the felt: the waveform's piece, then the controls' and the
        // rows' under it, the band's own air over its buttons part of its
        // pad and the rows close under them; the lanes inside their pads on
        // whole pixels (rounded in).
        let up = |y: f32| (y * scale).ceil() / scale;
        let down = |y: f32| (y * scale).floor() / scale;
        let panel = top + high + 2. * pad + GAP;
        let tools_y = panel + (pad - TOOLS_AIR).max(0.);
        let rows_y = up(tools_y + TOOLS_AIR + look::height::SMALL_CONTROL + TOOLS_UNDER);
        let rows = RowsShown::of(state, all, down(bottom - pad) - rows_y);
        let piece = |y: f32, h: f32| {
            Rectangle::new(
                iced::Point::new(left, y),
                Size::new(right - left, h.max(0.)),
            )
        };
        let lifted = top - lift;
        let felt = [
            piece(lifted, high + 2. * pad),
            piece(panel, (rows_y + rows.height + pad).min(bottom) - panel),
        ];
        let wave_y = up(lifted + pad);
        let wave_felt = felt[0];
        let inside = (wave_felt.y + pad, wave_felt.y + wave_felt.height - pad);
        let readout_x = names.max(left + pad);
        let readout = Rectangle::new(
            iced::Point::new(readout_x, inside.0),
            Size::new(
                LABEL.min(x0 - readout_x).max(0.),
                (inside.1 - inside.0).max(0.),
            ),
        );
        Panels {
            wave: (wave_y, down(lifted + pad + high) - wave_y),
            ruler: lifted - super::ruler::RULER,
            lanes: (x0, x1),
            names,
            bottom,
            open: Some(Open {
                felt,
                cloth: pill_box.cloth,
                tools_y,
                rows_y,
                shown: rows,
                readout,
            }),
        }
    }
}

/// Where the stage's lane's glass starts in a window of `size` at one pixel
/// a point: for the tests of what lies under Inspect.
#[cfg(test)]
pub(crate) fn reserved_usual(state: &State, size: Size) -> Option<f32> {
    Panels::of(state, (size, 1.), &[]).reserved()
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

/// Inspect's rows for the window's lanes to draw in a window at `scale`
/// pixels a point, as `panels` lays them, the waveform's spot `voice` the
/// time they go by (else Edit Mode's time map `axis`).
pub(crate) fn spot(
    state: &State,
    (panels, scale): (&Panels, f32),
    (heard, axis): (f64, Option<&Axis>),
    voice: Option<&LaneSpot>,
) -> Option<LaneSpot> {
    let o = panels.open.as_ref()?;
    if o.shown.rows.is_empty() {
        return None;
    }
    let px = |v: f32| (v * scale).round().max(0.) as usize;
    let lanes = panels.lanes;
    let x = px(lanes.0);
    let w = px(lanes.1).checked_sub(x)?;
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
        let (a, b) = axis.grid(lanes);
        ((a, b, None), Some(heard), axis.warp())
    };
    Some(LaneSpot {
        // Its height on whole pixels within the room it has.
        rect: (
            x,
            px(o.rows_y),
            w,
            (o.shown.height * scale).floor().max(0.) as usize,
        ),
        part: Part::Inspect(Plot {
            span,
            head,
            warp,
            rows: o.shown.rows.clone(),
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
        TrackKind::Aligner(v) => TakeName::Aligner(v).label(),
        TrackKind::Letters => "Letters".into(),
        TrackKind::Windows => "Windows".into(),
        TrackKind::Asr => "ASR".into(),
        TrackKind::Audit => TakeName::Audited.label(),
        TrackKind::Saved => TakeName::Saved.label(),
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
/// laid by `axis`; the layer's own left at `left`), each clip's whole text
/// in its tip.
fn transcripts<'a>(
    layout: &RowsShown,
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
                layer = layer.push(pin(widgets::tip(cell.boxed(), tip)).x(at).y(top).boxed());
            }
        }
        top += height;
    }
    layer.boxed()
}

/// Inspect over the stage as `panels` lays it (in a window `width` points
/// wide), its rows of `all`: the waveform's zoom readout and its gestures,
/// and while open the panel under it (its controls, its rows' names and
/// transcripts, on the felt the stage lays: [`Panels::felt`]) with the
/// stretch marked over both ([`marked`]) and, while a pill is held, the
/// guides at its edges down both ([`guides`]). A left press on them marks
/// a stretch or takes the one marked ([`stretch_press`]), its drag carried
/// onto the pill lane's glass `lane` (the window's points).
pub(super) fn panel<'a>(
    state: &State,
    (panels, width): (&Panels, f32),
    all: &[Track],
    (axis, lane): (Axis, Option<Rectangle>),
) -> Option<Element<'a, Message>> {
    let e = edit::edit_mode(state)?;
    let i = &e.inspector;
    let pan = axis.clone();
    // Where the words of the aligners' rows shown lie down the window.
    let words = aligned_rows(panels);
    let mark = e.stretch().map(|s| s.span());
    // With the Tracks menu open, a press anywhere closes it.
    let marks = !i.tracks;
    let gestures = move || {
        let axis = pan.clone();
        let area = widgets::area()
            .on_right_press({
                let axis = axis.clone();
                move |_, at| Message::Grab(Grab::edit_pan(axis.clone(), at, None), at)
            })
            .on_scroll(|_, _, delta| Message::Act(crate::gui::pointer::edit_zoom(delta)));
        if !marks {
            return area;
        }
        let (looks, words) = (axis.clone(), words.clone());
        area.looks(move |at| stretch_look(&looks, mark, at))
            .on_press(move |_, at| {
                let grab = stretch_press(&axis, (mark, &words), lane, at);
                Message::Grab(grab, at)
            })
    };
    let msg = |a| act(EditAct::Inspect(a));
    let (top, height) = panels.wave;
    // The zoom readout, `wide` by `high` points: one line, never taller.
    let readout = |(wide, high): (f32, f32)| {
        container(
            text(format!("{:.2}×", i.magnification()))
                .size(size::CAPTION.min(high * 0.8).max(1.))
                .font(look::font::numbers())
                .color(look::dim_ink())
                .wrapping(text::Wrapping::None),
        )
        .width(wide)
        .height(high)
        .clip(true)
        .align_y(Alignment::Center)
    };
    let band = |rows: Option<(f32, f32)>| {
        let spans = [Some((top, top + height)), rows].into_iter().flatten();
        marked(e, &axis, spans, (panels.lanes, width))
    };
    let Some(o) = &panels.open else {
        let waveform = iced::widget::stack![readout((LABEL, height)), gestures().boxed()]
            .width((width - 2. * space::XL).max(1.))
            .height(height);
        let waveform = pin(waveform).x(panels.names).y(top).boxed();
        let mut stack = Stack::<Element<'a, Message>>::new();
        if let Some(band) = band(None) {
            stack = stack.push(band);
        }
        return Some(stack.push(waveform).width(Fill).height(Fill).boxed());
    };
    let [wave_felt, felt] = o.felt;
    let left = felt.x;
    // The waveform's felt: its readout in the names' gutter, inside the
    // stitches ([`Open::readout`]), its gestures all over it.
    let r = o.readout;
    let readout = pin(readout((r.width, r.height)))
        .x(r.x - left)
        .y(r.y - wave_felt.y);
    let waveform = iced::widget::stack![readout, gestures().boxed()]
        .width(wave_felt.width)
        .height(wave_felt.height);
    let waveform = pin(waveform).x(left).y(wave_felt.y).boxed();
    let l = &o.shown;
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
    let note = |s: String| {
        (text(s).size(size::CAPTION).color(look::dim_ink()))
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .boxed()
    };
    use edit::inspect::Read;
    match &i.read {
        Read::Pending(_) => keys = keys.push(note("Reading saved tracks…".into())),
        Read::NotPrepared { why, gave_up } => {
            keys = keys.push(note(unprepared(state, why, gave_up.as_deref())))
        }
        Read::Unavailable => keys = keys.push(note("Vocal tracks unavailable".into())),
        Read::Unasked | Read::Shown(_) => {}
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
    if all.is_empty() && matches!(i.read, Read::Shown(_)) {
        keys = keys.push(note("No timed comparison tracks available".into()));
    }
    let (x0, x1) = panels.lanes;
    let controls = container(keys)
        .width(x1 - panels.names)
        .height(TOOLS)
        .align_y(Alignment::Center);
    let names = l.rows.iter().fold(Column::new(), |names, r| {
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
    });
    // The panel's felt (nothing under it takes a press): its controls, the
    // rows' names in the gutter, the transcripts over the rows and the
    // gestures all along them.
    let rows_at = o.rows_y - felt.y;
    let panel = iced::widget::stack![
        opaque(Space::new().width(Fill).height(Fill)),
        pin(controls).x(panels.names - left).y(o.tools_y - felt.y),
        pin(names).x(panels.names - left).y(rows_at),
        pin(transcripts(l, &axis, (x0, x1 - x0)))
            .x(x0 - left)
            .y(rows_at),
        pin(container(gestures()).width(felt.width).height(l.height)).y(rows_at),
    ]
    .width(felt.width)
    .height(felt.height);
    let mut stack = Stack::<Element<'a, Message>>::new();
    if i.tracks {
        stack = stack.push(
            mouse_area(Space::new().width(Fill).height(Fill))
                .on_press(msg(Act::Tracks))
                .boxed(),
        );
    }
    let (wave, rows) = ((top, top + height), (o.rows_y, o.rows_y + l.height));
    // The stretch marked over the waveform and the rows, their gestures
    // over it.
    let stack = match band(Some(rows)) {
        Some(band) => stack.push(band),
        None => stack,
    };
    let stack = stack
        .push(waveform)
        .push(pin(panel).x(left).y(felt.y).boxed());
    let stack = match guides(e, &axis, (wave, rows), (panels.lanes, width)) {
        Some(lines) => stack.push(lines),
        None => stack,
    };
    Some(stack.width(Fill).height(Fill).boxed())
}

/// What Inspect says of a song whose vocal tracks are not prepared (`why`),
/// and when they show: not this run where its preparation gave up on them
/// (`gave_up`, why); once its input is kept where one is not to be had;
/// else once prepared, and while Karaoke mode holds the GPU, after it lets
/// it go (preparation waits) where the GPU is needed.
fn unprepared(
    state: &State,
    why: &crate::work::lyrics::tracks::NotPrepared,
    gave_up: Option<&str>,
) -> String {
    use crate::work::lyrics::{evidence::Standing, tracks::NotPrepared};
    let when = match (gave_up, why) {
        (Some(gave_up), _) => format!("It won't be prepared this run: {gave_up}"),
        (None, NotPrepared::Evidence(Standing::Waiting(what))) => {
            format!("They show once its {what} is kept")
        }
        (None, NotPrepared::Evidence(_)) if crate::core::karaoke::holds_the_card(state) => {
            "They show once prepared, after Karaoke mode lets the GPU go".to_owned()
        }
        (None, _) => "They show once prepared".to_owned(),
    };
    format!("Not prepared: {why}. {when}")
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
/// goes: down the waveform (`wave`, its top and bottom) and down the rows
/// (`rows`), where their lanes run across (`lanes`: right of the names);
/// none while nothing is held.
fn guides<'a>(
    e: &edit::EditMode,
    axis: &Axis,
    (wave, rows): ((f32, f32), (f32, f32)),
    ((left, right), width): ((f32, f32), f32),
) -> Option<Element<'a, Message>> {
    let (start, end) = e.held_span()?;
    let top = wave.0.min(rows.0);
    let mut lines = Vec::new();
    for x in [axis.x(start), axis.x(end)] {
        for (from, to) in [wave, rows] {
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

/// An aligner's row as Inspect shows it: its top and bottom down the
/// window, and its marks.
type AlignedRow = (f32, f32, Arc<Vec<edit::inspect::Mark>>);

/// How far, in points, a press or the pointer still takes a stretch's edge.
const EDGE: f32 = 6.;

/// The aligners' rows Inspect shows as `panels` lays them (their words
/// clicked mark their stretches): each one's top and bottom down the
/// window, and its marks.
fn aligned_rows(panels: &Panels) -> Vec<AlignedRow> {
    let Some(o) = &panels.open else {
        return Vec::new();
    };
    let mut top = o.rows_y;
    let mut rows = Vec::new();
    for r in &o.shown.rows {
        let bottom = top + o.shown.step * r.units() as f32;
        if matches!(r.kind, TrackKind::RawCtc | TrackKind::Aligner(_)) {
            rows.push((top, bottom, Arc::clone(&r.marks)));
        }
        top = bottom;
    }
    rows
}

/// What of the stretch `mark` the pointer at `at` is on, by the time map
/// `axis`: an edge within [`EDGE`] points of it, inside, or off it.
fn grip_at(axis: &Axis, mark: Option<(f64, f64)>, at: Point) -> Grip {
    let time = axis.time(at.x);
    let reach = axis.time(at.x + EDGE) - time;
    mark.map_or(Grip::Outside, |m| edit::stretch::grip(m, time, reach))
}

/// How the pointer looks at `at` over the waveform and the rows: the
/// arrows across over an edge of the stretch `mark` (it is made longer or
/// shorter), the open hand inside it (it is carried), else as ever.
fn stretch_look(axis: &Axis, mark: Option<(f64, f64)>, at: Point) -> iced::mouse::Interaction {
    match grip_at(axis, mark, at) {
        Grip::Start | Grip::End => iced::mouse::Interaction::ResizingHorizontally,
        Grip::Inside => iced::mouse::Interaction::Grab,
        Grip::Outside => iced::mouse::Interaction::None,
    }
}

/// What a main press at `at` on the waveform or the rows holds, by the time
/// map `axis`: what of the stretch `mark` it is on, the edge's time, and
/// off it the word of an aligner's row under it (`rows`:
/// [`aligned_rows`]); the pill lane's glass `lane`, where a stretch carried
/// lands.
fn stretch_press(
    axis: &Axis,
    (mark, rows): (Option<(f64, f64)>, &[AlignedRow]),
    lane: Option<Rectangle>,
    at: Point,
) -> Grab {
    let grip = grip_at(axis, mark, at);
    let time = axis.time(at.x);
    let edge = match (grip, mark) {
        (Grip::Start, Some((a, _))) => a,
        (Grip::End, Some((_, b))) => b,
        _ => time,
    };
    let word = (grip == Grip::Outside)
        .then(|| {
            rows.iter()
                .find(|(top, bottom, _)| (*top..*bottom).contains(&at.y))
        })
        .flatten()
        .and_then(|(_, _, marks)| edit::stretch::mark_at(marks, time))
        .map(|m| ((m.start, m.end), m.text.clone()));
    Grab::Stretch(Box::new(StretchGrab {
        axis: axis.clone(),
        from: at,
        grip,
        edge,
        word,
        lane,
        hear: edit::Hear::Mix,
    }))
}

/// How much of the accent the stretch marked is filled with, and its
/// edges drawn in.
const MARK_FILL: f32 = 0.18;
const MARK_EDGE: f32 = 0.85;

/// The stretch marked, drawn: a band of the accent between its edges down
/// each of `spans` (its top and bottom), its edges in a line of it.
struct Marked {
    /// Where it lies across (its left and its right, cut to the lanes).
    x: (f32, f32),
    /// Its edges across, where they show.
    edges: Vec<f32>,
    /// Down which spans, from the canvas's top.
    spans: Vec<(f32, f32)>,
}

impl iced::widget::canvas::Program<Message> for Marked {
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
        let fill = look::alpha(look::accent(), MARK_FILL);
        let edge = look::alpha(look::accent(), MARK_EDGE);
        let (x0, x1) = self.x;
        for &(top, bottom) in &self.spans {
            let at = iced::Point::new(x0, top);
            frame.fill_rectangle(at, Size::new(x1 - x0, bottom - top), fill);
            for &x in &self.edges {
                let at = iced::Point::new(x - 0.75, top);
                frame.fill_rectangle(at, Size::new(1.5, bottom - top), edge);
            }
        }
        vec![frame.into_geometry()]
    }
}

/// The stretch `e` has marked ([`edit::stretch`]), by the one time map
/// `axis`, down each of `spans` (their tops and bottoms down the window)
/// where their lanes run across (`lanes`: right of the names), in a window
/// `width` wide; none while none is marked or it is out of view.
fn marked<'a>(
    e: &edit::EditMode,
    axis: &Axis,
    spans: impl Iterator<Item = (f32, f32)>,
    ((left, right), width): ((f32, f32), f32),
) -> Option<Element<'a, Message>> {
    let (start, end) = e.stretch()?.span();
    let (a, b) = (axis.x(start), axis.x(end));
    let x = (a.min(b).max(left), a.max(b).min(right));
    let spans: Vec<(f32, f32)> = spans.filter(|(t, b)| b > t).collect();
    let top = spans.iter().map(|s| s.0).fold(f32::INFINITY, f32::min);
    let bottom = spans.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
    if x.1 <= x.0 || bottom <= top {
        return None;
    }
    let edges = [a, b].into_iter().filter(|x| (left..=right).contains(x));
    let drawn = Marked {
        x,
        edges: edges.collect(),
        spans: spans.iter().map(|&(t, b)| (t - top, b - top)).collect(),
    };
    let canvas = iced::widget::canvas(drawn)
        .width(width)
        .height(bottom - top);
    Some(pin(canvas).y(top).boxed())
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
