//! A value and the list it opens, the list floating over everything
//! ([`dropdown`]): set under the value, or over it where there is more
//! room above; never higher than the window leaves it, its entries
//! scrolled where they do not all fit. The entry the keys are on is kept
//! in view as they move.

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer;
use iced::advanced::widget::operation::scrollable::AbsoluteOffset;
use iced::advanced::widget::operation::{self, Animation, Operation};
use iced::advanced::widget::{tree, Id, Tree, Widget};
use iced::advanced::{mouse, overlay, Shell};
use iced::{Element, Event, Length, Point, Rectangle, Renderer, Size, Theme, Vector, Widget as _};

/// The gap between the value and its list, and the list and the window's
/// edge.
const GAP: f32 = 4.0;

/// `anchor`, and `list` (while open) floating over everything beside it,
/// at least `min_width` wide (as wide as `anchor` otherwise), the widget
/// of id `keep` (an entry the keys are on) scrolled into view whenever it
/// changes. `list` is to scroll itself (a scrollable shrunk to its
/// entries): the room it is given is what the window leaves.
pub fn dropdown<'a, Message: 'a>(
    anchor: impl Into<Element<'a, Message>>,
    list: Option<Element<'a, Message>>,
    min_width: f32,
    keep: Option<Id>,
) -> Element<'a, Message> {
    let mut items = vec![anchor.into()];
    items.extend(list);
    Dropdown {
        items,
        min_width,
        keep,
    }
    .boxed()
}

/// The value ([`Dropdown::items`]'s first), its list (the second, while
/// open), how wide the list is at least, the entry to keep in view.
struct Dropdown<'a, Message> {
    items: Vec<Element<'a, Message>>,
    min_width: f32,
    keep: Option<Id>,
}

/// The entry last kept in view (scrolled to once, then the wheel's).
#[derive(Default)]
struct Kept(Option<Id>);

impl<Message> iced::advanced::widget::Meta for Dropdown<'_, Message> {}

impl<Message> Widget<Message, Theme, Renderer> for Dropdown<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Kept>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Kept::default())
    }

    fn diff(&mut self, tree: &mut Tree) {
        if self.items.len() < 2 {
            *tree.state.downcast_mut::<Kept>() = Kept::default();
        }
        tree.diff_children(&mut self.items);
    }

    fn size(&self) -> Size<Length> {
        self.items[0].size()
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        self.items[0].layout(&mut tree.children[0], renderer, limits);
        tree.size = tree.children[0].size;
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let (layout, tree) = first(layout, tree);
        self.items[0].operate(tree, layout, viewport, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        let (layout, tree) = first(layout, tree);
        self.items[0].update(tree, event, layout, cursor, renderer, shell, viewport);
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let (layout, tree) = layout.iter(&tree.children).next().expect("the value");
        self.items[0].draw(tree, renderer, theme, style, layout, cursor, viewport);
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let (layout, tree) = layout.iter(&tree.children).next().expect("the value");
        self.items[0].mouse_interaction(tree, layout, cursor, viewport, renderer)
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
        window: Size,
    ) -> Vec<overlay::Element<'b, Message, Theme, Renderer>> {
        let anchor = layout.bounds() + translation;
        let Tree {
            state, children, ..
        } = tree;
        let kept = state.downcast_mut::<Kept>();
        let (value, rest) = self.items.split_first_mut().expect("the value");
        let (value_tree, list_tree) = children.split_first_mut().expect("the value's tree");
        let (value_layout, _) = layout
            .iter_mut(std::slice::from_mut(value_tree))
            .next()
            .expect("the value");
        let mut all = value.overlay(
            value_tree,
            value_layout,
            renderer,
            viewport,
            translation,
            window,
        );
        if let (Some(list), Some(list_tree)) = (rest.first_mut(), list_tree.first_mut()) {
            let mut open = Open::new(list, list_tree, anchor, window, self.min_width, renderer);
            if kept.0 != self.keep {
                if let Some(keep) = &self.keep {
                    open.keep_in_view(keep, renderer);
                }
                kept.0.clone_from(&self.keep);
            }
            all.push(overlay::Element::new(Box::new(open)));
        }
        all
    }
}

/// The value's layout and tree.
fn first(layout: Layout, tree: &mut Tree) -> (Layout, &mut Tree) {
    layout
        .iter_mut(&mut tree.children)
        .next()
        .expect("the value")
}

/// The list open, laid out where it floats.
struct Open<'b, 'a, Message> {
    list: &'b mut Element<'a, Message>,
    tree: &'b mut Tree,
    layout: Layout,
    window: Size,
}

impl<'b, 'a: 'b, Message> Open<'b, 'a, Message> {
    /// `list` beside `anchor` (window coordinates) in `window`: under it
    /// where it fits there or there is more room below, else over it; at
    /// most as high as that side leaves, as wide as `anchor` (at least
    /// `min_width`) and inside the window.
    fn new(
        list: &'b mut Element<'a, Message>,
        tree: &'b mut Tree,
        anchor: Rectangle,
        window: Size,
        min_width: f32,
        renderer: &Renderer,
    ) -> Self {
        let width = anchor
            .width
            .max(min_width)
            .min(window.width - 2.0 * GAP)
            .max(0.0);
        let x = anchor.x.min(window.width - GAP - width).max(GAP);
        let below = (window.height - anchor.y - anchor.height - 2.0 * GAP).max(0.0);
        let above = (anchor.y - 2.0 * GAP).max(0.0);
        let mut lay = |height: f32| {
            let limits = layout::Limits::new(Size::ZERO, Size::new(width, height)).width(width);
            list.layout(tree, renderer, &limits);
            tree.size
        };
        let whole = lay(f32::INFINITY);
        let down = whole.height <= below || below >= above;
        let room = if down { below } else { above };
        let size = if whole.height > room {
            lay(room)
        } else {
            whole
        };
        let y = if down {
            anchor.y + anchor.height + GAP
        } else {
            anchor.y - GAP - size.height
        };
        Open {
            list,
            tree,
            layout: Layout::new(size).move_to(Point::new(x, y)),
            window,
        }
    }

    /// Scrolls the list so the widget of id `keep` shows whole.
    fn keep_in_view(&mut self, keep: &Id, renderer: &Renderer) {
        let mut find = Find {
            want: keep,
            item: None,
            view: None,
        };
        self.operate_list(renderer, &mut find);
        let (Some(item), Some((view, scrolled))) = (find.item, find.view) else {
            return;
        };
        let top = view.y + scrolled.y;
        let y = if item.y < top {
            item.y - view.y
        } else if item.y + item.height > top + view.height {
            item.y + item.height - view.y - view.height
        } else {
            return;
        };
        self.operate_list(renderer, &mut ScrollTo(y));
    }

    fn operate_list(&mut self, renderer: &Renderer, operation: &mut dyn Operation) {
        let bounds = self.layout.bounds();
        self.list
            .operate(self.tree, self.layout, &bounds, renderer, operation);
    }
}

impl<Message> overlay::Overlay<Message, Theme, Renderer> for Open<'_, '_, Message> {
    fn draw(
        &self,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        cursor: mouse::Cursor,
    ) {
        use iced::advanced::Renderer as _;
        // The whole window, for the card's shade round it.
        let window = Rectangle::with_size(self.window);
        renderer.with_layer(window, |renderer| {
            self.list.draw(
                self.tree,
                renderer,
                theme,
                style,
                self.layout,
                cursor,
                &window,
            );
        });
    }

    fn operate(&mut self, renderer: &Renderer, operation: &mut dyn Operation) {
        self.operate_list(renderer, operation);
    }

    fn update(
        &mut self,
        event: &Event,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        shell: &mut Shell<'_, Message>,
    ) {
        let bounds = self.layout.bounds();
        self.list.update(
            self.tree,
            event,
            self.layout,
            cursor,
            renderer,
            shell,
            &bounds,
        );
    }

    fn mouse_interaction(&self, cursor: mouse::Cursor, renderer: &Renderer) -> mouse::Interaction {
        let window = Rectangle::with_size(self.window);
        let interaction =
            self.list
                .mouse_interaction(self.tree, self.layout, cursor, &window, renderer);
        if interaction == mouse::Interaction::None && cursor.is_over(self.layout.bounds()) {
            mouse::Interaction::Idle
        } else {
            interaction
        }
    }
}

/// Where the widget `want` is (as if not scrolled) and the scrollable's
/// bounds and how far it is scrolled.
struct Find<'a> {
    want: &'a Id,
    item: Option<Rectangle>,
    view: Option<(Rectangle, Vector)>,
}

impl Operation for Find<'_> {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }

    fn container(&mut self, id: Option<&Id>, bounds: Rectangle, _viewport: &Rectangle) {
        if id == Some(self.want) {
            self.item = Some(bounds);
        }
    }

    fn scrollable(
        &mut self,
        _id: Option<&Id>,
        bounds: Rectangle,
        _content: Size,
        translation: Vector,
        _state: &mut dyn operation::Scrollable,
    ) {
        self.view.get_or_insert((bounds, translation));
    }
}

/// Scrolls the scrollable to this many points down.
struct ScrollTo(f32);

impl Operation for ScrollTo {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }

    fn scrollable(
        &mut self,
        _id: Option<&Id>,
        bounds: Rectangle,
        content: Size,
        _translation: Vector,
        state: &mut dyn operation::Scrollable,
    ) {
        let offset = AbsoluteOffset {
            x: None,
            y: Some(self.0.max(0.0)),
        };
        state.scroll_to(offset, Animation::Instant, bounds, content);
    }
}
