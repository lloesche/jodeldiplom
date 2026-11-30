//! Words pressed into felt or clay ([`pressed`]): the words drawn three
//! times in one widget (one layer), the surface's shade a point above them
//! (on the letters' upper walls), its light a point below, then the words
//! themselves.

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer;
use iced::advanced::widget::{tree, Operation, Tree, Widget};
use iced::advanced::{mouse, Renderer as _};
use iced::{Color, Element, Length, Rectangle, Renderer, Size, Theme, Vector};

/// How far the shade lies above the words and the light below them, in
/// points.
const DEPTH: f32 = 1.0;

/// `words` (a text with no colour of its own) pressed in: `shade` above,
/// `light` below, then the words in `ink` (`None`: the ink of what they are
/// on, as it is drawn).
pub fn pressed<'a, Message: 'a>(
    words: impl Into<Element<'a, Message>>,
    (shade, light): (Color, Color),
    ink: Option<Color>,
) -> Element<'a, Message> {
    Element::from(Pressed {
        words: words.into(),
        shade,
        light,
        ink,
    })
}

/// The widget.
struct Pressed<'a, Message> {
    words: Element<'a, Message>,
    shade: Color,
    light: Color,
    ink: Option<Color>,
}

impl<Message> iced::advanced::widget::Meta for Pressed<'_, Message> {}

impl<'a, Message: 'a> From<Pressed<'a, Message>> for Element<'a, Message> {
    fn from(pressed: Pressed<'a, Message>) -> Self {
        iced::Widget::boxed(pressed)
    }
}

impl<Message> Widget<Message, Theme, Renderer> for Pressed<'_, Message> {
    fn size(&self) -> Size<Length> {
        self.words.size()
    }

    fn tag(&self) -> tree::Tag {
        self.words.tag()
    }

    fn state(&self) -> tree::State {
        self.words.state()
    }

    fn diff(&mut self, tree: &mut Tree) {
        self.words.diff(tree);
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        self.words.layout(tree, renderer, limits);
    }

    /// The words found as they are (by a test's selector, the screen
    /// reader's text).
    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.words
            .operate(tree, layout, viewport, renderer, operation);
    }

    /// The words three times: the shade above, the light below, the ink.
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
        let ink = self.ink.unwrap_or(style.text_color);
        for (dy, color) in [(-DEPTH, self.shade), (DEPTH, self.light), (0.0, ink)] {
            renderer.with_translation(Vector::new(0.0, dy), |renderer| {
                self.words.draw(
                    tree,
                    renderer,
                    theme,
                    &renderer::Style { text_color: color },
                    layout,
                    cursor,
                    viewport,
                );
            });
        }
    }
}
