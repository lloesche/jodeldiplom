//! A song's moods drawn ([`curves`], [`wheel`]): its energy and brightness
//! over time as two lines about a middle line (the energy in the accent,
//! the brightness in the ink), its sections' starts as faint marks and a span
//! of it lit; and a wheel of mood words, each a spoke as long as the word
//! fits, the shape they make filled faintly, the best word in its middle.

use iced::mouse::Cursor;
use iced::widget::canvas::{self, path, Frame, Geometry, Path, Program, Stroke, Text};
use iced::widget::text::Alignment;
use iced::{
    alignment::Vertical, Color, Element, Fill, Length, Point, Rectangle, Renderer, Theme,
    Widget as _,
};

use crate::gui::look::{self, size};

/// The brightness line's colour: the ink, apart from the accent in every
/// theme.
pub fn bright() -> Color {
    look::alpha(look::ink(), 0.85)
}

/// Energy and brightness over time.
pub struct Curves {
    /// Each point's place across (0 to 1), energy and brightness (-1..1).
    points: Vec<(f32, f32, f32)>,
    /// The sections' starts, across (0 to 1).
    marks: Vec<f32>,
    /// A span lit, across (0 to 1).
    span: Option<(f32, f32)>,
}

/// The curves of `points` (each its place across, 0 to 1, its energy and
/// brightness, -1..1), `marks` across where sections start, `span` lit.
pub fn curves<'a, Message: 'a>(
    points: Vec<(f32, f32, f32)>,
    marks: Vec<f32>,
    span: Option<(f32, f32)>,
) -> Element<'a, Message> {
    canvas::Canvas::new(Curves {
        points,
        marks,
        span,
    })
    .width(Fill)
    .height(Length::Fill)
    .boxed()
}

/// A point at `x` across (0 to 1) and `y` (-1 at the bottom, 1 at the top)
/// in a box `w` by `h`, `pad` in from each edge.
fn place(x: f32, y: f32, w: f32, h: f32, pad: f32) -> Point {
    Point::new(
        pad + x.clamp(0.0, 1.0) * (w - 2.0 * pad),
        h / 2.0 - y.clamp(-1.0, 1.0) * (h / 2.0 - pad),
    )
}

impl<Message> Program<Message> for Curves {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let (w, h) = (bounds.width, bounds.height);
        let pad = 4.0;
        let at = |x, y| place(x, y, w, h, pad);
        if let Some((from, to)) = self.span {
            let (a, b) = (at(from, 1.0), at(to, -1.0));
            let lit = Path::rectangle(a, iced::Size::new((b.x - a.x).max(1.0), b.y - a.y));
            frame.fill(&lit, look::alpha(look::accent(), 0.10));
        }
        let thin = |c| Stroke::default().with_color(c).with_width(1.0);
        frame.stroke(
            &Path::line(at(0.0, 0.0), at(1.0, 0.0)),
            thin(look::faint_ink()),
        );
        for &m in &self.marks {
            let line = Path::line(at(m, 1.0), at(m, -1.0));
            frame.stroke(&line, thin(look::alpha(look::dim_ink(), 0.5)));
        }
        let line = |pick: fn(&(f32, f32, f32)) -> f32, color: Color| {
            let path = Path::new(|b: &mut path::Builder| {
                for (k, p) in self.points.iter().enumerate() {
                    let to = at(p.0, pick(p));
                    if k == 0 {
                        b.move_to(to);
                    } else {
                        b.line_to(to);
                    }
                }
            });
            (path, Stroke::default().with_color(color).with_width(2.0))
        };
        if self.points.len() > 1 {
            let (energy, stroke) = line(|p| p.1, look::accent());
            frame.stroke(&energy, stroke);
            let (brightness, stroke) = line(|p| p.2, bright());
            frame.stroke(&brightness, stroke);
        }
        vec![frame.into_geometry()]
    }
}

/// A wheel of mood words.
pub struct Wheel {
    /// Each spoke's word and how well it fits (its lift).
    spokes: Vec<(String, f32)>,
}

/// The wheel of `spokes` (each a word and how well it fits, the best
/// first: it is written in the middle).
pub fn wheel<'a, Message: 'a>(spokes: Vec<(String, f32)>) -> Element<'a, Message> {
    canvas::Canvas::new(Wheel { spokes })
        .width(Fill)
        .height(Length::Fill)
        .boxed()
}

/// The room left beside the wheel for a word, in captions' sizes.
const WORD_ROOM: f32 = 6.0;
/// The least a spoke is drawn at, a share of the wheel's radius.
const LEAST_SPOKE: f32 = 0.12;

impl Wheel {
    /// Each spoke's end about `centre` in a wheel of `radius`: the first
    /// straight up, the rest clockwise, each as long as its lift is of the
    /// best (never less than [`LEAST_SPOKE`]).
    fn corners(&self, centre: Point, radius: f32) -> Vec<Point> {
        let most = (self.spokes.iter())
            .map(|(_, l)| *l)
            .fold(f32::MIN, f32::max)
            .max(1e-6);
        let n = self.spokes.len().max(1) as f32;
        (self.spokes.iter().enumerate())
            .map(|(k, (_, lift))| {
                let r = radius * (lift / most).clamp(LEAST_SPOKE, 1.0);
                let a = std::f32::consts::TAU * k as f32 / n;
                Point::new(centre.x + r * a.sin(), centre.y - r * a.cos())
            })
            .collect()
    }
}

impl<Message> Program<Message> for Wheel {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let centre = Point::new(bounds.width / 2.0, bounds.height / 2.0);
        // Room round it for the words: a long word across, a line above
        // and below.
        let radius = (bounds.width / 2.0 - WORD_ROOM * size::CAPTION)
            .min(bounds.height / 2.0 - 1.6 * size::CAPTION)
            .max(8.0);
        let thin = |c| Stroke::default().with_color(c).with_width(1.0);
        for share in [0.5, 1.0] {
            frame.stroke(
                &Path::circle(centre, radius * share),
                thin(look::alpha(look::faint_ink(), 0.6)),
            );
        }
        if self.spokes.is_empty() {
            return vec![frame.into_geometry()];
        }
        let n = self.spokes.len() as f32;
        for (k, (word, _)) in self.spokes.iter().enumerate() {
            let a = std::f32::consts::TAU * k as f32 / n;
            let end = Point::new(centre.x + radius * a.sin(), centre.y - radius * a.cos());
            frame.stroke(&Path::line(centre, end), thin(look::faint_ink()));
            let out = radius + 0.4 * size::CAPTION;
            let (align_x, align_y) = match (a.sin(), a.cos()) {
                (s, _) if s > 0.3 => (Alignment::Left, Vertical::Center),
                (s, _) if s < -0.3 => (Alignment::Right, Vertical::Center),
                (_, c) if c > 0.0 => (Alignment::Center, Vertical::Bottom),
                _ => (Alignment::Center, Vertical::Top),
            };
            frame.fill_text(Text {
                content: word.clone(),
                position: Point::new(centre.x + out * a.sin(), centre.y - out * a.cos()),
                color: look::dim_ink(),
                size: size::CAPTION.into(),
                font: look::font::label(),
                align_x,
                align_y,
                ..Text::default()
            });
        }
        let corners = self.corners(centre, radius);
        let shape = Path::new(|b: &mut path::Builder| {
            b.move_to(corners[0]);
            for &c in &corners[1..] {
                b.line_to(c);
            }
            b.close();
        });
        frame.fill(&shape, look::alpha(look::accent(), 0.22));
        frame.stroke(
            &shape,
            Stroke::default().with_color(look::accent()).with_width(2.0),
        );
        frame.fill_text(Text {
            content: self.spokes[0].0.clone(),
            position: centre,
            color: look::ink(),
            size: size::TITLE.into(),
            font: look::font::title(),
            align_x: Alignment::Center,
            align_y: Vertical::Center,
            ..Text::default()
        });
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The best word's spoke reaches the rim straight up; the rest go
    /// clockwise, shorter for a smaller lift, never shorter than the least.
    #[test]
    fn the_wheel_s_spokes_are_as_long_as_their_words_fit() {
        let wheel = Wheel {
            spokes: vec![
                ("calm".into(), 0.04),
                ("soft".into(), 0.02),
                ("slow".into(), -0.01),
                ("sad".into(), 0.03),
            ],
        };
        let c = Point::new(50.0, 50.0);
        let p = wheel.corners(c, 40.0);
        assert!((p[0].x - 50.0).abs() < 1e-4 && (p[0].y - 10.0).abs() < 1e-4);
        assert!(
            (p[1].x - 70.0).abs() < 1e-3,
            "half the lift, half the way, to the right"
        );
        assert!(
            (p[2].y - (50.0 + 40.0 * LEAST_SPOKE)).abs() < 1e-3,
            "below: the least"
        );
        assert!(p[3].x < 50.0);
    }

    /// The curves' points lie in their box, the middle line at half its
    /// height, the ends held.
    #[test]
    fn the_curves_lie_in_their_box() {
        let (w, h, pad) = (200.0, 100.0, 4.0);
        assert_eq!(place(0.0, 0.0, w, h, pad), Point::new(4.0, 50.0));
        assert_eq!(place(1.0, 1.0, w, h, pad), Point::new(196.0, 4.0));
        assert_eq!(place(2.0, -3.0, w, h, pad), Point::new(196.0, 96.0));
    }
}
