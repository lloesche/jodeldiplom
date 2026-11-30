//! Content on a sheet of felt ([`Felt`]): the window's ground ([`ground`]),
//! a panel or a card on it ([`super::panel`], [`super::card`]), a bar along
//! an edge ([`bar`]); or on pieces of its own ([`plated`]: a tag's patch, a
//! meter's beads, a key of clay). The felt is a plate ([`super::plate`]);
//! what lies on it is drawn in a layer of its own over it, so whatever it
//! holds (text, icons, quads, pictures) shows on the felt.

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer;
use iced::advanced::widget::{tree, Operation, Tree, Widget};
use iced::advanced::{mouse, overlay, Shell};
use iced::widget::{container, Container};
use iced::{Element, Event, Fill, Length, Padding, Rectangle, Renderer, Size, Theme, Vector};

use super::plate;
use crate::gui::look::{self, radius, space};

/// How far a bar's felt reaches past the window's edges, in points: past
/// its fibres' fray.
const PAST: f32 = 8.0;

/// What a sheet of felt is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sheet {
    /// The window's ground: everything lies on it.
    Ground,
    /// A panel: lying a little off the ground, stitched round.
    Panel,
    /// A card: raised on a panel, stitched round.
    Card,
    /// A bar along the window's bottom edge (the bottom bar): the panel's
    /// felt, square, lying flat.
    Bar,
}

/// `content` on the window's felt ground, filling what it is given.
pub fn ground<'a, W>(content: W) -> Felt<'a, W> {
    Felt::new(content, Sheet::Ground).width(Fill).height(Fill)
}

/// `content` on a bar of the panel's felt.
pub fn bar<'a, W>(content: W) -> Felt<'a, W> {
    Felt::new(content, Sheet::Bar)
}

/// `content` on what `recipe` makes of its bounds (and the pointer),
/// unpadded: what the content lies on, worked out as it is drawn (its
/// colours read then, a selected row's inks too). A recipe is a piece of
/// felt or clay not yet laid anywhere ([`plate::Felt::cut`],
/// [`plate::Clay::cut`]), or several pieces made by hand ([`pieces`]).
pub fn plated<'a, W>(content: W, recipe: impl Recipe + 'a) -> Felt<'a, W> {
    Felt {
        inner: container(content),
        under: Under::Pieces(Box::new(recipe)),
    }
}

/// What a plated widget's content lies on, made of its bounds and the
/// pointer as it is drawn.
pub trait Recipe {
    /// The pieces over `bounds`, the pointer at `cursor`.
    fn pieces(&self, bounds: Rectangle, cursor: mouse::Cursor) -> Vec<plate::Piece>;
}

impl Recipe for plate::Felt {
    fn pieces(&self, bounds: Rectangle, _: mouse::Cursor) -> Vec<plate::Piece> {
        vec![self.at(bounds).piece()]
    }
}

impl Recipe for plate::Clay {
    fn pieces(&self, bounds: Rectangle, _: mouse::Cursor) -> Vec<plate::Piece> {
        vec![self.at(bounds).piece()]
    }
}

/// Pieces made by hand from the bounds and the pointer ([`pieces`]).
pub struct Pieces<F>(F);

/// A recipe of several pieces, or of pieces that answer the pointer: what
/// `make` makes of the bounds and the pointer.
pub fn pieces<F>(make: F) -> Pieces<F>
where
    F: Fn(Rectangle, mouse::Cursor) -> Vec<plate::Piece>,
{
    Pieces(make)
}

impl<F> Recipe for Pieces<F>
where
    F: Fn(Rectangle, mouse::Cursor) -> Vec<plate::Piece>,
{
    fn pieces(&self, bounds: Rectangle, cursor: mouse::Cursor) -> Vec<plate::Piece> {
        (self.0)(bounds, cursor)
    }
}

/// What a [`Felt`]'s content lies on.
enum Under<'a> {
    /// A sheet of felt.
    Sheet(Sheet),
    /// Pieces of its own, from its bounds and the pointer.
    Pieces(Box<dyn Recipe + 'a>),
}

/// `content` (a widget, `W`) on felt, as it is put together; it becomes a
/// widget as an [`Element`].
pub struct Felt<'a, W> {
    inner: Container<'a, W>,
    under: Under<'a>,
}

impl<'a, W> Felt<'a, W> {
    /// `content` on `sheet`, padded as the sheet is (a panel's and a
    /// card's padding; none on the ground and a bar).
    pub fn new(content: W, sheet: Sheet) -> Self {
        let padding = match sheet {
            Sheet::Panel | Sheet::Card => space::L,
            Sheet::Ground | Sheet::Bar => 0.0,
        };
        Felt {
            inner: container(content).padding(padding),
            under: Under::Sheet(sheet),
        }
    }

    /// Its padding.
    pub fn padding(self, padding: impl Into<Padding>) -> Self {
        Felt {
            inner: self.inner.padding(padding),
            ..self
        }
    }

    /// Its width.
    pub fn width(self, width: impl Into<Length>) -> Self {
        Felt {
            inner: self.inner.width(width),
            ..self
        }
    }

    /// Its height.
    pub fn height(self, height: impl Into<Length>) -> Self {
        Felt {
            inner: self.inner.height(height),
            ..self
        }
    }

    /// Its content centred across `width`.
    pub fn center_x(self, width: impl Into<Length>) -> Self {
        Felt {
            inner: self.inner.center_x(width),
            ..self
        }
    }

    /// Its content centred down `height`.
    pub fn center_y(self, height: impl Into<Length>) -> Self {
        Felt {
            inner: self.inner.center_y(height),
            ..self
        }
    }

    /// Its content aligned across it.
    pub fn align_x(self, align: impl Into<iced::alignment::Horizontal>) -> Self {
        Felt {
            inner: self.inner.align_x(align),
            ..self
        }
    }

    /// Its content aligned down it.
    pub fn align_y(self, align: impl Into<iced::alignment::Vertical>) -> Self {
        Felt {
            inner: self.inner.align_y(align),
            ..self
        }
    }

    /// Found by `id`.
    pub fn id(self, id: impl Into<iced::widget::Id>) -> Self {
        Felt {
            inner: self.inner.id(id),
            ..self
        }
    }
}

impl Sheet {
    /// Its felt over `bounds`. A bar's felt reaches [`PAST`] beyond the
    /// window's edges it lies along (cut away there), so its fibres fray
    /// only its inner edge, not the window's border.
    pub fn piece(self, bounds: Rectangle) -> plate::Piece {
        let sewn = |fill, height| {
            plate::Felt::new(bounds, radius::PANEL, fill)
                .height(height)
                .stitch(look::stitch())
                .piece()
        };
        match self {
            Sheet::Ground => plate::ground(bounds),
            Sheet::Panel => sewn(look::panel(), 0.9),
            Sheet::Card => sewn(look::raised(), 0.6),
            Sheet::Bar => {
                let past = Rectangle {
                    x: bounds.x - PAST,
                    y: bounds.y,
                    width: bounds.width + 2.0 * PAST,
                    height: bounds.height + PAST,
                };
                plate::Felt::new(past, 0.0, look::panel()).piece()
            }
        }
    }
}

impl<W> iced::advanced::widget::Meta for Felt<'_, W> {}

impl<Message, W> Widget<Message, Theme, Renderer> for Felt<'_, W>
where
    W: Widget<Message, Theme, Renderer>,
{
    fn size(&self) -> Size<Length> {
        self.inner.size()
    }

    fn tag(&self) -> tree::Tag {
        self.inner.tag()
    }

    fn state(&self) -> tree::State {
        self.inner.state()
    }

    fn diff(&mut self, tree: &mut Tree) {
        self.inner.diff(tree);
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        self.inner.layout(tree, renderer, limits);
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.inner
            .operate(tree, layout, viewport, renderer, operation);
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
        self.inner
            .update(tree, event, layout, cursor, renderer, shell, viewport);
    }

    /// The felt, then what lies on it in a layer of its own over it (cut
    /// to the viewport only, so what lifts off it keeps its shade).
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
        let bounds = layout.bounds();
        match &self.under {
            Under::Sheet(sheet) => plate::draw(renderer, viewport, &[sheet.piece(bounds)]),
            Under::Pieces(recipe) => {
                plate::draw(renderer, viewport, &recipe.pieces(bounds, cursor));
            }
        }
        plate::over(renderer, viewport, |renderer| {
            self.inner
                .draw(tree, renderer, theme, style, layout, cursor, viewport);
        });
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.inner
            .mouse_interaction(tree, layout, cursor, viewport, renderer)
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
        self.inner
            .overlay(tree, layout, renderer, viewport, translation, window)
    }
}

impl<'a, Message: 'a, W> From<Felt<'a, W>> for Element<'a, Message>
where
    W: Widget<Message, Theme, Renderer> + 'a,
{
    fn from(felt: Felt<'a, W>) -> Self {
        iced::Widget::boxed(felt)
    }
}
