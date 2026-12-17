//! Edit Mode's ruler, drawn: one line under the band, over the waveform's
//! lane (in Edit Mode and in Inspect alike, by the one time map, so each
//! mark is over its moment in the waveform, the rows and the pills), the
//! bars' numbers at their starts and the times between, as
//! [`crate::core::karaoke::edit::ruler::lay`] chose them. Small and quiet:
//! the bars in the accent, the times in dim ink, thin ticks up from its
//! foot.

use iced::alignment::Vertical;
use iced::widget::canvas::{Frame, Geometry, Program, Text};
use iced::widget::text::Alignment as TextAlign;
use iced::{Point, Size};

use super::*;
use crate::core::karaoke::edit::ruler::{self, Lane, Mark, Ruler};

/// The ruler's height, in points: the air between the band and the
/// waveform and the foot of the band's felt, under its buttons.
pub(super) const RULER: f32 = 12.0;
/// Its labels' size, in points.
const TEXT: f32 = 10.0;
/// Between a mark's tick and its label, in points.
const INSET: f32 = 3.0;
/// The least room between one label's end and the next one's start.
const LABEL_AIR: f32 = 16.0;
/// A labelled time's tick, and a small one's, in points up from the foot.
const TICKS: (f32, f32) = (5.0, 2.5);

/// How wide a label is, in points, its inset after its tick included: a
/// little more than the numbers' face gives its figures, so it is never
/// wider than this says.
fn width(text: &str) -> f32 {
    let em: f32 = text
        .chars()
        .map(|c| match c {
            ':' | '.' | ' ' | '·' => 0.34,
            _ => 0.64,
        })
        .sum();
    INSET + em * TEXT
}

/// The ruler, laid, to draw: its marks and how far in Edit Mode is.
struct Drawn {
    /// Its marks.
    ruler: Ruler,
    /// How far in Edit Mode is (its ink fades with it).
    shown: f32,
}

impl Program<Message> for Drawn {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &iced::Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let a = self.shown.clamp(0.0, 1.0);
        let foot = bounds.height;
        let tick = |frame: &mut Frame, x: f32, high: f32, color: Color| {
            let x = x.round() - 0.5;
            frame.fill_rectangle(Point::new(x, foot - high), Size::new(1.0, high), color);
        };
        let label = |frame: &mut Frame, m: &Mark, color: Color| {
            if let Some(text) = &m.label {
                frame.fill_text(Text {
                    content: text.clone(),
                    position: Point::new(m.x + INSET, foot / 2.0),
                    color,
                    size: TEXT.into(),
                    font: look::font::numbers(),
                    align_x: TextAlign::Left,
                    align_y: Vertical::Center,
                    ..Text::default()
                });
            }
        };
        for m in &self.ruler.times {
            match m.label {
                Some(_) => tick(
                    &mut frame,
                    m.x,
                    TICKS.0,
                    look::alpha(look::dim_ink(), 0.7 * a),
                ),
                None => tick(
                    &mut frame,
                    m.x,
                    TICKS.1,
                    look::alpha(look::faint_ink(), 0.8 * a),
                ),
            }
            label(&mut frame, m, look::alpha(look::dim_ink(), 0.85 * a));
        }
        for m in &self.ruler.bars {
            tick(&mut frame, m.x, foot, look::alpha(look::accent(), 0.6 * a));
            label(&mut frame, m, look::alpha(look::accent(), 0.9 * a));
        }
        vec![frame.into_geometry()]
    }
}

/// The ruler over Edit Mode's lanes as `panels` lays them, in a window
/// `width` points wide, by the time map `axis`, Edit Mode `shown` of the way
/// in: the bars and the times of the song Karaoke mode is about (times only
/// without its bars: [`ruler::bars`]). None before its length is known.
pub(super) fn ruler<'a>(
    state: &State,
    panels: &inspect::Panels,
    axis: &Axis,
    (width, shown): (f32, f32),
) -> Option<Element<'a, Message>> {
    let length = ruler::length(state)?;
    let bars = ruler::bars(state);
    let x = |t: f64| axis.x(t);
    let time = |x: f32| axis.time(x);
    let laid = ruler::lay(&Lane {
        across: panels.lanes(),
        length,
        bars: bars.as_deref(),
        x: &x,
        time: &time,
        width: &self::width,
        air: LABEL_AIR,
    });
    let drawn = iced::widget::canvas(Drawn { ruler: laid, shown })
        .width(width)
        .height(RULER);
    Some(pin(drawn).y(panels.ruler_y()).boxed())
}
