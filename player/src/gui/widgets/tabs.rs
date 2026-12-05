//! Tabs as a segmented control ([`tabs`]): the tabs' names side by side
//! on a track of felt, the one shown on a raised patch of felt stitched in
//! the accent ([`super::plate`]) that slides to the next one shown (over
//! [`look::motion::PANEL`]); a tab can carry a count beside its name (in
//! its words' ink on the felt: not clay, it is not pressed). The names brighten as the patch comes; the one under the
//! pointer lights up on raised felt.

use std::time::Instant;

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer;
use iced::advanced::widget::{tree, Id, Operation, Tree, Widget};
use iced::advanced::{mouse, Shell};
use iced::animation::Easing;
use iced::widget::text;
use iced::{
    window, Animation, Element, Event, Length, Rectangle, Renderer, Size, Theme, Vector,
    Widget as _,
};

use super::plate::{self, Felt};
use crate::gui::look::{self, radius, size};
use crate::gui::style::mix;

/// The room each side of a tab's name, in points (half of it on compact
/// tabs, lower than [`look::height::TABS`]).
const PAD: f32 = 12.0;
/// Between a name and its count.
const GAP: f32 = 6.0;
/// Each side of a count.
const COUNT_PAD: f32 = 5.0;
/// The accent's pill inside the track's edge.
const INSET: f32 = 3.0;

/// One tab: its name, a count beside it, and what pressing it sends.
pub struct Tab<Message> {
    /// Its name.
    pub label: String,
    /// A count beside the name (the queue's length).
    pub count: Option<String>,
    /// What pressing it sends.
    pub on_press: Message,
}

/// `tabs` side by side, `shown` (an index) on the accent's pill,
/// `height` points high.
pub fn tabs<'a, Message: Clone + 'a>(
    tabs: Vec<Tab<Message>>,
    shown: usize,
    height: f32,
) -> Element<'a, Message> {
    let mut parts = Vec::new();
    let mut presses = Vec::new();
    let mut counted = Vec::new();
    let name_size = if height >= look::height::TABS {
        size::SMALL_BUTTON
    } else {
        size::LABEL
    };
    for tab in tabs {
        parts.push(
            text(tab.label)
                .size(name_size)
                .font(look::font::control())
                .wrapping(text::Wrapping::None)
                .boxed(),
        );
        counted.push(tab.count.is_some());
        if let Some(count) = tab.count {
            parts.push(
                text(count)
                    .size(size::CAPTION)
                    .font(look::font::numbers())
                    .wrapping(text::Wrapping::None)
                    .boxed(),
            );
        }
        presses.push(tab.on_press);
    }
    Tabs {
        parts,
        counted,
        presses,
        shown,
        height,
        id: Id::new("tabs"),
    }
    .boxed()
}

/// The widget.
struct Tabs<'a, Message> {
    /// Each tab's name, then its count where it has one.
    parts: Vec<Element<'a, Message>>,
    /// Which tabs have a count.
    counted: Vec<bool>,
    presses: Vec<Message>,
    shown: usize,
    height: f32,
    id: Id,
}

/// What the tabs keep between frames.
struct State {
    /// The accent's pill, as a tab's index (between two while it slides).
    pill: Animation<f32>,
    /// Each tab's span, from the left: where it starts and ends, and
    /// where its count's pill does.
    spans: Vec<Span>,
    /// The redraw being drawn.
    now: Instant,
}

/// Where a tab is across the track.
#[derive(Clone, Copy, Debug, Default)]
struct Span {
    from: f32,
    to: f32,
    /// Its count's pill: from and to.
    count: Option<(f32, f32)>,
}

impl<Message> Tabs<'_, Message> {
    /// The pill's span at `at` (a tab's index, or between two).
    fn pill(spans: &[Span], at: f32) -> (f32, f32) {
        let Some(last) = spans.len().checked_sub(1) else {
            return (0.0, 0.0);
        };
        let at = at.clamp(0.0, last as f32);
        let (a, b) = (at.floor() as usize, at.ceil() as usize);
        let t = at - a as f32;
        let (a, b) = (spans[a], spans[b]);
        (a.from + (b.from - a.from) * t, a.to + (b.to - a.to) * t)
    }

    /// The tab whose span is under `x` (from the track's left).
    fn at(spans: &[Span], x: f32) -> Option<usize> {
        spans.iter().position(|s| x >= s.from && x < s.to)
    }
}

impl<Message> iced::advanced::widget::Meta for Tabs<'_, Message> {}

impl<'a, Message: Clone + 'a> Widget<Message, Theme, Renderer> for Tabs<'a, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State {
            pill: Animation::new(self.shown as f32)
                .duration(look::motion::PANEL)
                .easing(Easing::EaseInOut),
            spans: Vec::new(),
            now: Instant::now(),
        })
    }

    /// Another tab shown: the pill sets off for it (the redraws that
    /// follow move it).
    fn diff(&mut self, tree: &mut Tree) {
        tree.diff_children(&mut self.parts);
        let state = tree.state.downcast_mut::<State>();
        let shown = self.shown as f32;
        if state.pill.value() != shown {
            state.pill.go_mut(shown, Instant::now());
        }
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Shrink, Length::Fixed(self.height))
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        let h = self.height;
        let pad = if h >= look::height::TABS {
            PAD
        } else {
            PAD / 2.0
        };
        let loose = layout::Limits::new(Size::ZERO, Size::new(f32::INFINITY, h));
        let mut spans = Vec::with_capacity(self.counted.len());
        let mut parts = self.parts.iter_mut().zip(tree.children.iter_mut());
        let mut x = 0.0;
        for &counted in &self.counted {
            let from = x;
            x += pad;
            let Some((name, at)) = parts.next() else {
                break;
            };
            name.layout(at, renderer, &loose);
            at.translation = Vector::new(x, ((h - at.size.height) / 2.0).round());
            x += at.size.width;
            let mut count = None;
            if counted {
                if let Some((number, at)) = parts.next() {
                    number.layout(at, renderer, &loose);
                    x += GAP;
                    let width = at.size.width + 2.0 * COUNT_PAD;
                    at.translation =
                        Vector::new(x + COUNT_PAD, ((h - at.size.height) / 2.0).round());
                    count = Some((x, x + width));
                    x += width;
                }
            }
            x += pad;
            spans.push(Span { from, to: x, count });
        }
        tree.size = limits.resolve(Length::Shrink, Length::Fixed(h), Size::new(x, h));
        tree.state.downcast_mut::<State>().spans = spans;
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        operation.container(Some(&self.id), layout.bounds(), viewport);
        operation.traverse(&mut |operation| {
            for (part, (layout, tree)) in self
                .parts
                .iter_mut()
                .zip(layout.iter_mut(&mut tree.children))
            {
                part.operate(tree, layout, viewport, renderer, operation);
            }
        });
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout,
        cursor: mouse::Cursor,
        _renderer: &Renderer,
        shell: &mut Shell<'_, Message>,
        _viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        let state = tree.state.downcast_mut::<State>();
        let event = crate::gui::touch::as_mouse(event);
        let event = &*event;
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                if let Some(at) = cursor.position_over(bounds) {
                    if let Some(message) =
                        Self::at(&state.spans, at.x - bounds.x).and_then(|i| self.presses.get(i))
                    {
                        shell.publish(message.clone());
                    }
                    shell.capture_event();
                }
            }
            Event::Mouse(mouse::Event::CursorMoved { .. }) => {
                // The tab under the pointer lights up.
                shell.request_redraw();
            }
            Event::Window(window::Event::RedrawRequested(at)) => {
                state.now = *at;
                if state.pill.is_animating(*at) {
                    shell.request_redraw();
                }
            }
            _ => {}
        }
        let shown = self.shown as f32;
        if state.pill.value() != shown {
            state.pill.go_mut(shown, Instant::now());
            shell.request_redraw();
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        _style: &renderer::Style,
        layout: Layout,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        let state = tree.state.downcast_ref::<State>();
        let span = |from: f32, to: f32, inset: f32| Rectangle {
            x: bounds.x + from + inset,
            y: bounds.y + inset,
            width: (to - from - 2.0 * inset).max(0.0),
            height: (bounds.height - 2.0 * inset).max(0.0),
        };
        // The track (felt), the tab under the pointer on raised felt, then
        // the shown tab's patch of raised felt stitched in the accent where
        // it is (a count is plain words beside its name: not clay, it is
        // not pressed).
        let mut pieces =
            vec![
                Felt::new(span(0.0, bounds.width, 0.0), radius::PANEL, look::panel())
                    .height(0.5)
                    .piece(),
            ];
        let (from, to) = Self::pill(&state.spans, state.pill.interpolate(state.now));
        let over = cursor
            .position_over(bounds)
            .and_then(|at| Self::at(&state.spans, at.x - bounds.x));
        if let Some(s) = over.and_then(|i| state.spans.get(i)) {
            pieces.push(
                Felt::new(
                    span(s.from, s.to, INSET),
                    radius::PANEL,
                    look::alpha(look::raised(), 0.6),
                )
                .piece(),
            );
        }
        pieces.push(
            Felt::new(span(from, to, INSET), radius::PANEL, look::raised())
                .height(0.75)
                .stitch(look::accent())
                .piece(),
        );
        let covered = |span: &Span| {
            ((to.min(span.to) - from.max(span.from)) / (span.to - span.from).max(1.0))
                .clamp(0.0, 1.0)
        };
        let ink = |i: usize, span: &Span| {
            let rest = if over == Some(i) {
                look::ink()
            } else {
                look::dim_ink()
            };
            mix(rest, look::ink(), covered(span))
        };
        plate::draw(renderer, viewport, &pieces);
        let mut parts = self.parts.iter().zip(layout.iter(&tree.children));
        for (i, span) in state.spans.iter().enumerate() {
            // How much of the tab the patch covers: its name and its
            // count take the ink as it comes.
            let style = renderer::Style {
                text_color: ink(i, span),
            };
            if let Some((name, (at, part))) = parts.next() {
                name.draw(part, renderer, theme, &style, at, cursor, viewport);
            }
            if span.count.is_some() {
                if let Some((number, (at, part))) = parts.next() {
                    number.draw(part, renderer, theme, &style, at, cursor, viewport);
                }
            }
        }
    }

    fn mouse_interaction(
        &self,
        _tree: &Tree,
        layout: Layout,
        cursor: mouse::Cursor,
        _viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        if cursor.is_over(layout.bounds()) {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::default()
        }
    }
}
