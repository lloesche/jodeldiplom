//! What lies down Edit Mode's waveform and Inspect's rows, by the one time
//! map ([`overlay`]): the stretch marked ([`crate::core::karaoke::edit::stretch`]),
//! a band of the accent between solid edges, and while a pill is held the
//! dotted guides at its start and its end ([`edit::EditMode::held_span`]).
//! One canvas, drawn under the panel's text and over the rows' picture.

use super::*;

/// How much of the accent the stretch marked is filled with, and its edges
/// drawn in.
const MARK_FILL: f32 = 0.18;
const MARK_EDGE: f32 = 0.85;
/// How much of the accent a guide is drawn in.
const GUIDE: f32 = 0.9;
/// The dots of a guide: each this long, in points, with as much between
/// them.
const DOT: f32 = 3.;
/// A line's width, in points.
const LINE: f32 = 1.5;

/// A line down the overlay.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Line {
    /// Solid: a stretch's edge.
    Solid,
    /// Dotted: a guide at a pill held.
    Dotted,
}

/// Spans down Inspect, drawn: fills across between two places, lines down
/// at one, each from a top to a bottom (the canvas's own points).
#[derive(Debug, Default)]
struct Overlay {
    /// Each fill: its left and right, its top and bottom.
    fills: Vec<((f32, f32), (f32, f32))>,
    /// Each line: across, its top and bottom, how it is drawn.
    lines: Vec<(f32, (f32, f32), Line)>,
}

impl iced::widget::canvas::Program<Message> for Overlay {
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
        for &((x0, x1), (top, bottom)) in &self.fills {
            let at = iced::Point::new(x0, top);
            frame.fill_rectangle(at, Size::new(x1 - x0, bottom - top), fill);
        }
        for &(x, (top, bottom), line) in &self.lines {
            let (ink, dot) = match line {
                Line::Solid => (MARK_EDGE, bottom - top),
                Line::Dotted => (GUIDE, DOT),
            };
            let ink = look::alpha(look::accent(), ink);
            let mut y = top;
            while y < bottom {
                let at = iced::Point::new(x - LINE / 2., y);
                frame.fill_rectangle(at, Size::new(LINE, dot.min(bottom - y)), ink);
                y += 2. * dot;
            }
        }
        vec![frame.into_geometry()]
    }
}

/// What lies down the waveform (`wave`: its top and bottom down the
/// window) and, Inspect open, its rows (`rows`), where their lanes run
/// across (`lanes`: right of the names), by the one time map `axis`, in a
/// window `width` wide: the stretch `e` has marked, filled between solid
/// edges; while a pill is held (Inspect open), dotted guides at its start
/// and its end. None where nothing shows.
pub(super) fn overlay<'a>(
    e: &edit::EditMode,
    axis: &Axis,
    (wave, rows): ((f32, f32), Option<(f32, f32)>),
    ((left, right), width): ((f32, f32), f32),
) -> Option<Element<'a, Message>> {
    let spans: Vec<(f32, f32)> = [Some(wave), rows]
        .into_iter()
        .flatten()
        .filter(|(t, b)| b > t)
        .collect();
    let top = spans.iter().map(|s| s.0).fold(f32::INFINITY, f32::min);
    let bottom = spans.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
    if bottom <= top {
        return None;
    }
    let down = |(t, b): (f32, f32)| (t - top, b - top);
    let shows = |x: f32| (left..=right).contains(&x);
    let mut drawn = Overlay::default();
    if let Some((start, end)) = e.stretch().map(|s| s.span()) {
        let (a, b) = (axis.x(start), axis.x(end));
        let across = (a.min(b).max(left), a.max(b).min(right));
        if across.1 > across.0 {
            for &span in &spans {
                drawn.fills.push((across, down(span)));
                for x in [a, b].into_iter().filter(|&x| shows(x)) {
                    drawn.lines.push((x, down(span), Line::Solid));
                }
            }
        }
    }
    if let (Some((start, end)), Some(_)) = (e.held_span(), rows) {
        for x in [axis.x(start), axis.x(end)]
            .into_iter()
            .filter(|&x| shows(x))
        {
            for &span in &spans {
                drawn.lines.push((x, down(span), Line::Dotted));
            }
        }
    }
    if drawn.fills.is_empty() && drawn.lines.is_empty() {
        return None;
    }
    let canvas = iced::widget::canvas(drawn)
        .width(width)
        .height(bottom - top);
    Some(pin(canvas).y(top).boxed())
}
