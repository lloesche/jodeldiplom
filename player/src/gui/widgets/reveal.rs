//! Keeping what the keys are on in view: an operation ([`Reveal`]) that
//! scrolls a scrollable, where it must, so the widget found by an id
//! inside it shows whole (a little room round it), and leaves it where it
//! is otherwise. One taller than the scrollable shows from its top. A
//! place known beforehand ([`Reveal::place`]: a row about to unfold, laid
//! out as it will be) is kept in view as a widget is.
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
    /// The span of what the scrollable scrolls from `top` (from its
    /// start), `height` high.
    Place {
        /// Where it starts.
        top: f32,
        /// How high it is.
        height: f32,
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

    /// The operation keeping what `scroller` scrolls from `top` (from its
    /// start) `height` high in view.
    pub fn place(scroller: impl Into<Id>, top: f32, height: f32) -> Reveal {
        Reveal::of(scroller.into(), Target::Place { top, height })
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

    /// Where the target lies in what is scrolled, from its start and to
    /// its end (none: not found).
    fn span(&self) -> Option<(f32, f32)> {
        match self.target {
            Target::Place { top, height } => Some((top, top + height)),
            Target::Widget(_) => {
                let (top, found) = (self.content?, self.found?);
                Some((found.y - top, found.y - top + found.height))
            }
        }
    }

    /// The offset to scroll to (none: it shows already, or was not found).
    fn offset(&self) -> Option<f32> {
        let ((bounds, scrolled), (from, to)) = (self.seen?, self.span()?);
        let (from, to) = (from - ROOM, to + ROOM);
        if from < scrolled.y || to - from > bounds.height {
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
