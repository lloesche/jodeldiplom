//! A left press on Edit Mode's waveform or Inspect's rows, by the one time
//! map: what of the stretch marked it is on ([`press`],
//! [`crate::gui::pointer::Grab::Stretch`]: the pointer takes it from there)
//! and how the pointer looks there ([`look`]); the core says what comes of
//! it ([`crate::core::karaoke::edit::stretch`]).

use std::sync::Arc;

use iced::mouse::Interaction;
use iced::Point;

use crate::core::karaoke::edit::inspect::Mark;
use crate::core::karaoke::edit::stretch::{self, Grip};
use crate::core::lyric_edit::Part;
use crate::gui::pointer::{Grab, Pressed, StretchGrab};
use crate::gui::stage::Axis;
use crate::gui::widgets::area::Area;
use crate::gui::window::Message;

/// How far, in points, a press or the pointer still takes a stretch's edge.
const EDGE: f32 = 6.;

/// An aligner's row as Inspect shows it: its top and bottom down the
/// window, and its marks (its words, as its take timed them).
pub(super) type AlignedRow = (f32, f32, Arc<Vec<Mark>>);

/// What the pointer finds of the stretch marked where it is: the mark
/// (none: none marked), and whether it may be carried now
/// ([`stretch::carries`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct Marked {
    /// Its start and its end.
    pub span: Option<(f64, f64)>,
    /// Whether it may be carried.
    pub carries: bool,
}

/// `area` (over the waveform or the rows) taking a left press there by the
/// time map `axis` ([`press`]), the pointer looking as [`look`] says, the
/// aligners' rows shown `rows` (their words clicked mark their stretches).
pub(super) fn marking<'a>(
    area: Area<'a, Message>,
    axis: &Axis,
    marked: Marked,
    rows: &Arc<Vec<AlignedRow>>,
) -> Area<'a, Message> {
    let (looks, presses, rows) = (axis.clone(), axis.clone(), Arc::clone(rows));
    area.looks(move |at| look(&looks, marked, at))
        .on_press(move |_, at| Message::Grab(press(&presses, marked.span, &rows, at), at))
}

/// What of the stretch `mark` the pointer at `at` is on, by the time map
/// `axis`: an edge within [`EDGE`] points of it, inside, or off it.
fn grip_at(axis: &Axis, mark: Option<(f64, f64)>, at: Point) -> Grip {
    let time = axis.time(at.x);
    let reach = axis.time(at.x + EDGE) - time;
    mark.map_or(Grip::Outside, |m| stretch::grip(m, time, reach))
}

/// How the pointer looks at `at`: the arrows across over an edge of the
/// stretch marked (it is made longer or shorter), the open hand inside it
/// while it may be carried, else as ever.
pub(super) fn look(axis: &Axis, marked: Marked, at: Point) -> Interaction {
    match grip_at(axis, marked.span, at) {
        Grip::Start | Grip::End => Interaction::ResizingHorizontally,
        Grip::Inside if marked.carries => Interaction::Grab,
        Grip::Inside | Grip::Outside => Interaction::None,
    }
}

/// What a left press at `at` holds, by the time map `axis`: the time
/// there and what of the stretch `mark` it is on (an edge, and how far its
/// time is from the press's; inside; or off it, and the word of an
/// aligner's row of `rows` under it).
pub(super) fn press(axis: &Axis, mark: Option<(f64, f64)>, rows: &[AlignedRow], at: Point) -> Grab {
    let time = axis.time(at.x);
    let pressed = match (grip_at(axis, mark, at), mark) {
        (Grip::Start, Some((a, _))) => Pressed::Edge(Part::Start, a - time),
        (Grip::End, Some((_, b))) => Pressed::Edge(Part::End, b - time),
        (Grip::Inside, _) => Pressed::Inside,
        _ => Pressed::Outside(
            (rows.iter())
                .find(|(top, bottom, _)| (*top..*bottom).contains(&at.y))
                .and_then(|(_, _, marks)| stretch::mark_at(marks, time))
                .map(|m| ((m.start, m.end), m.text.clone())),
        ),
    };
    Grab::Stretch(Box::new(StretchGrab {
        from: at,
        at: time,
        pressed,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A left press on the waveform or a row takes what of the stretch
    /// marked is under it: an edge (the arrows across showing there, kept as
    /// far from the pointer as pressed), its inside (the open hand only while
    /// it may be carried), else off it, where on an aligner's row the word
    /// there is taken as that row timed it, and nothing elsewhere.
    #[test]
    fn a_press_takes_a_stretch_s_edge_its_inside_or_an_aligner_s_word() {
        // 200 points a second, 0 s at 0.
        let lane = crate::gui::stage::SongMap {
            map: crate::gui::stage::LaneMap::steady(200.),
            head: 0.,
            dir: 1.,
        };
        let axis = Axis::of(&lane, crate::gui::stage::Zoom { by: 1., held: None }, 0.);
        let marks = Arc::new(vec![Mark::new(2.0, 2.5, "hey".into())]);
        let rows = vec![(100., 120., marks)];
        let grab = |mark, at| match press(&axis, mark, &rows, at) {
            Grab::Stretch(g) => *g,
            _ => unreachable!(),
        };
        let x = |t: f64| axis.x(t);
        let g = grab(None, Point::new(x(2.2), 110.));
        let hey = Some(((2.0, 2.5), "hey".to_owned()));
        assert_eq!((g.pressed, g.at), (Pressed::Outside(hey), 2.2));
        let g = grab(None, Point::new(x(2.2), 130.));
        assert_eq!(g.pressed, Pressed::Outside(None), "off the row");
        let mark = Some((3.0, 4.0));
        let near = |a: Pressed, b: Pressed| match (a, b) {
            (Pressed::Edge(p, x), Pressed::Edge(q, y)) => p == q && (x - y).abs() < 1e-6,
            _ => false,
        };
        let g = grab(mark, Point::new(x(3.0) + 3., 50.));
        assert!(near(g.pressed, Pressed::Edge(Part::Start, -0.015)));
        let g = grab(mark, Point::new(x(4.0) - 4., 50.));
        assert!(near(g.pressed, Pressed::Edge(Part::End, 0.02)));
        assert_eq!(
            grab(mark, Point::new(x(3.5), 110.)).pressed,
            Pressed::Inside
        );
        let look = |at: f64, carries| {
            let marked = Marked {
                span: mark,
                carries,
            };
            look(&axis, marked, Point::new(x(at), 50.))
        };
        assert_eq!(look(3.01, false), Interaction::ResizingHorizontally);
        assert_eq!(look(3.5, true), Interaction::Grab);
        assert_eq!(look(3.5, false), Interaction::None, "a take shown");
        assert_eq!(look(5.0, true), Interaction::None);
    }
}
