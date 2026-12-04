//! Keeping what the keys are on in view: an operation ([`Reveal`]) that
//! scrolls a scrollable, where it must, so the widget found by an id
//! inside it shows whole (a little room round it), and leaves it where it
//! is otherwise. A place known beforehand ([`Reveal::place`]: a row about
//! to unfold, laid out as it will be) is a span that should show, whole
//! where it fits, and inside it one that must: where the whole does not
//! fit, the view scrolls as little as shows that one.
//!
//! It looks first (where the scrollable is and how far it is scrolled,
//! where the widget is in what it scrolls), then scrolls in a second pass
//! ([`Outcome::Chain`]): the widget's place is known only once the
//! scrollable has been passed.

use iced::advanced::widget::operation::scrollable::{self, AbsoluteOffset, Scrollable};
use iced::advanced::widget::operation::{Animation, Outcome};
use iced::advanced::widget::{Id, Operation};
use iced::{Rectangle, Size, Vector};

/// The room kept above and below the widget, in points.
const ROOM: f32 = 12.0;

/// What is kept in view.
enum Target {
    /// The widget of this id.
    Widget(Id),
    /// Spans of what the scrollable scrolls, from its start: one that
    /// should show, whole where it fits, and inside it one that must.
    Place {
        /// What should show: where it starts, where it ends.
        should: (f32, f32),
        /// What must show.
        must: (f32, f32),
    },
}

/// Scrolls the scrollable `scroller` so its target shows.
pub struct Reveal {
    scroller: Id,
    target: Target,
    /// The scrollable's bounds and how far it is scrolled.
    seen: Option<(Rectangle, Vector)>,
    /// Where what it scrolls starts.
    content: Option<f32>,
    /// Where the widget is, unscrolled.
    found: Option<Rectangle>,
}

impl Reveal {
    /// The operation keeping `target` in view in `scroller`.
    pub fn new(scroller: impl Into<Id>, target: impl Into<Id>) -> Reveal {
        Reveal::of(scroller.into(), Target::Widget(target.into()))
    }

    /// The operation keeping what `scroller` scrolls in view: the span
    /// `should` (where it starts and ends, from the start of what is
    /// scrolled) whole where it fits, else as little scrolled as shows
    /// the span `must`.
    pub fn place(scroller: impl Into<Id>, should: (f32, f32), must: (f32, f32)) -> Reveal {
        Reveal::of(scroller.into(), Target::Place { should, must })
    }

    fn of(scroller: Id, target: Target) -> Reveal {
        Reveal {
            scroller,
            target,
            seen: None,
            content: None,
            found: None,
        }
    }

    /// What is to show of what is scrolled, from its start and to its end,
    /// in a scrollable `high` (none: not found): the widget; the place's
    /// span that should show where it fits, else the one that must.
    fn span(&self, high: f32) -> Option<(f32, f32)> {
        match self.target {
            Target::Place { should, must } => {
                let fits = should.1 - should.0 + 2.0 * ROOM <= high;
                Some(if fits { should } else { must })
            }
            Target::Widget(_) => {
                let (top, found) = (self.content?, self.found?);
                Some((found.y - top, found.y - top + found.height))
            }
        }
    }

    /// The offset to scroll to (none: it shows already, or was not found).
    fn offset(&self) -> Option<f32> {
        let (bounds, scrolled) = self.seen?;
        let (from, to) = self.span(bounds.height)?;
        let (from, to) = (from - ROOM, to + ROOM);
        if from < scrolled.y {
            Some(from.max(0.0))
        } else if to > scrolled.y + bounds.height {
            Some(to - bounds.height)
        } else {
            None
        }
    }
}

impl<T: 'static> Operation<T> for Reveal {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation<T>)) {
        operate(self);
    }

    fn scrollable(
        &mut self,
        id: Option<&Id>,
        bounds: Rectangle,
        _content: Size,
        translation: Vector,
        _state: &mut dyn Scrollable,
    ) {
        if id == Some(&self.scroller) {
            self.seen = Some((bounds, translation));
        }
    }

    fn container(&mut self, id: Option<&Id>, bounds: Rectangle, _viewport: &Rectangle) {
        if id == Some(&self.scroller) {
            self.content.get_or_insert(bounds.y);
        } else if matches!(&self.target, Target::Widget(target) if id == Some(target)) {
            self.found = Some(bounds);
        }
    }

    fn finish(&self) -> Outcome<T> {
        match self.offset() {
            Some(y) => Outcome::Chain(Box::new(scrollable::scroll_to(
                self.scroller.clone(),
                AbsoluteOffset {
                    x: None,
                    y: Some(y),
                },
                Animation::Instant,
            ))),
            None => Outcome::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::{Point, Size};

    /// A reveal that has looked: its scrollable `high` points high,
    /// scrolled `by`.
    fn looked(mut reveal: Reveal, high: f32, by: f32) -> Reveal {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(400.0, high));
        reveal.seen = Some((bounds, Vector::new(0.0, by)));
        reveal
    }

    /// A place's whole span shows where it fits; where it does not, the
    /// view scrolls as little as shows the span that must show, from
    /// above or from below; a widget taller than the scrollable keeps
    /// being scrolled as little as shows its end.
    #[test]
    fn a_place_shows_whole_where_it_fits_else_what_must() {
        let place = |should, must| Reveal::place("list", should, must);
        let fits = looked(place((100.0, 250.0), (100.0, 150.0)), 300.0, 0.0);
        assert_eq!(fits.offset(), None);
        let below = looked(place((200.0, 400.0), (200.0, 250.0)), 300.0, 0.0);
        assert_eq!(below.offset(), Some(400.0 + ROOM - 300.0));
        let tall = looked(place((100.0, 700.0), (450.0, 465.0)), 300.0, 0.0);
        assert_eq!(tall.offset(), Some(465.0 + ROOM - 300.0));
        let shown = looked(place((100.0, 700.0), (450.0, 465.0)), 300.0, 200.0);
        assert_eq!(shown.offset(), None, "the line shows already");
        let above = looked(place((100.0, 700.0), (120.0, 135.0)), 300.0, 400.0);
        assert_eq!(above.offset(), Some(120.0 - ROOM));
        let mut widget = looked(Reveal::new("list", "row"), 300.0, 0.0);
        (widget.content, widget.found) = (
            Some(0.0),
            Some(Rectangle::new(
                Point::new(0.0, 100.0),
                Size::new(10.0, 500.0),
            )),
        );
        assert_eq!(widget.offset(), Some(600.0 + ROOM - 300.0));
    }
}
