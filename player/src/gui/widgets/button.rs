//! Buttons: [`primary`] (the accent's fill: the one to take), [`secondary`]
//! (raised), [`ghost`] (text alone, raised under the pointer), [`icon`]
//! (a square ghost round an icon), [`round`] (a disc in the accent round
//! an icon: the one of its group to take) and [`chip`] (a small pill: a
//! switch, struck through while it is off, [`Button::struck`]). A label
//! can have an icon before it ([`Button::leading`]) and the key that does
//! the same after it ([`Button::key`]). A toggle is lit in a tone while
//! it is on ([`Button::lit`]); a dense panel takes small ones
//! ([`Button::small`]). A button over a picture fades in and out with
//! what it is on ([`Button::opacity`]).
//!
//! Each is a raised piece of felt or clay ([`super::plate`]): the accent's
//! and a lit one's clay (what is pressed), the others felt. Each has its
//! states: under the pointer (lifted, grown a little and glowing: clay
//! brightly, a felt button faintly, a ghost not; eased in over
//! [`look::motion::HOVER`]), pressed (clay squashed
//! onto its foot, felt compressed in place, eased over
//! [`look::motion::PRESS`]), focused (a ring in the accent's thread round
//! it) and disabled (flat felt, with no message to send).

use std::borrow::Cow;
use std::time::Instant;

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer::{self, Quad};
use iced::advanced::widget::{tree, Operation, Tree, Widget};
use iced::advanced::{mouse, overlay, Renderer as _, Shell};
use iced::animation::Easing;
use iced::widget::text::Ellipsis;
use iced::widget::{container, rich_text, span, text, Id, Row};
use iced::{
    window, Alignment, Animation, Background, Border, Color, Element, Event, Length, Padding,
    Rectangle, Renderer, Size, Theme, Vector, Widget as _,
};

use super::icons::{self, Icon};
use super::plate::{Material, Plate};
use crate::gui::look::{self, height, radius, size, space};
use crate::gui::style::mix;

/// What a button is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The accent's fill: the one to take.
    Primary,
    /// Raised.
    Secondary,
    /// Text alone, raised under the pointer.
    Ghost,
    /// A square ghost round an icon.
    Icon,
    /// A disc in the accent round an icon.
    Round,
    /// A small pill: a switch.
    Chip,
}

/// A button's state as it is drawn: how far the pointer's hover has eased
/// in (0 to 1), pressed, focused, disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    /// How far the pointer's hover has eased in: 0 to 1.
    pub hover: f32,
    /// Held down.
    pub pressed: bool,
    /// Ringed in the accent.
    pub focused: bool,
    /// With nothing to send.
    pub disabled: bool,
}

/// A primary button saying `label`.
pub fn primary<'a, Message>(label: impl Into<String>) -> Button<'a, Message> {
    Button::new(Kind::Primary, Some(label.into()), None)
}

/// A secondary button saying `label`.
pub fn secondary<'a, Message>(label: impl Into<String>) -> Button<'a, Message> {
    Button::new(Kind::Secondary, Some(label.into()), None)
}

/// A ghost button saying `label`.
pub fn ghost<'a, Message>(label: impl Into<String>) -> Button<'a, Message> {
    Button::new(Kind::Ghost, Some(label.into()), None)
}

/// A square button showing `icon`.
pub fn icon<'a, Message>(icon: Icon) -> Button<'a, Message> {
    Button::new(Kind::Icon, None, Some(icon))
}

/// A round button in the accent showing `icon`.
pub fn round<'a, Message>(icon: Icon) -> Button<'a, Message> {
    Button::new(Kind::Round, None, Some(icon))
}

/// A chip saying `label`.
pub fn chip<'a, Message>(label: impl Into<String>) -> Button<'a, Message> {
    Button::new(Kind::Chip, Some(label.into()), None)
}

/// A button, as it is put together; it becomes a widget as an
/// [`Element`].
pub struct Button<'a, Message> {
    kind: Kind,
    label: Option<String>,
    icon: Option<Icon>,
    key: Option<Cow<'a, str>>,
    on_press: Option<Message>,
    focused: bool,
    struck: bool,
    shown: Option<Look>,
    width: Length,
    id: Option<Id>,
    lit: Option<Color>,
    small: bool,
    opacity: f32,
}

impl<'a, Message> Button<'a, Message> {
    fn new(kind: Kind, label: Option<String>, icon: Option<Icon>) -> Button<'a, Message> {
        Button {
            kind,
            label,
            icon,
            key: None,
            on_press: None,
            focused: false,
            struck: false,
            shown: None,
            width: Length::Shrink,
            id: None,
            lit: None,
            small: false,
            opacity: 1.0,
        }
    }

    /// Its label struck through and faint: what it switches is off.
    pub fn struck(mut self, struck: bool) -> Self {
        self.struck = struck;
        self
    }

    /// Lit in `tone` (a status colour or the accent), with text on it in
    /// the accent's ink: a toggle that is on. `None`: as its kind is.
    pub fn lit(mut self, tone: Option<Color>) -> Self {
        self.lit = tone;
        self
    }

    /// Small: [`height::SMALL_CONTROL`] high, its label in the label's
    /// size, a little room either side (a mixer strip's buttons).
    pub fn small(mut self) -> Self {
        self.small = true;
        self
    }

    /// Found by `id` (the tests find an icon's button so).
    pub fn id(mut self, id: impl Into<Id>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// `icon` before the label.
    pub fn leading(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }

    /// The key that does the same, after the label ("Enter", "Q").
    pub fn key(mut self, key: impl Into<Cow<'a, str>>) -> Self {
        self.key = Some(key.into());
        self
    }

    /// Sends `message` when pressed; without one it is disabled.
    pub fn on_press(mut self, message: Message) -> Self {
        self.on_press = Some(message);
        self
    }

    /// With the ring of the focused control round it.
    pub fn focused(mut self, focused: bool) -> Self {
        self.focused = focused;
        self
    }

    /// Drawn as `look` whatever the pointer does (the look sheet shows
    /// every state this way).
    pub fn shown(mut self, look: Look) -> Self {
        self.shown = Some(look);
        self
    }

    /// Drawn at `opacity` (0 to 1, all of it by default): what it is on
    /// shows through it, as it fades in or out with it.
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Its width (it fits its label otherwise).
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }
}

/// The key's cap after a label: small, in the button's own tone (on the
/// accent's fill, or lit in a tone, in its ink).
fn keycap<'a, Message: 'a>(key: Cow<'a, str>, kind: Kind, lit: bool) -> Element<'a, Message> {
    let (fill, ink) = if lit || kind == Kind::Primary {
        (
            look::alpha(look::accent_ink(), 0.12),
            look::alpha(look::accent_ink(), 0.75),
        )
    } else {
        (look::alpha(look::ground(), 0.7), look::dim_ink())
    };
    super::panel::keycap(key, fill, ink)
}

impl<'a, Message: Clone + 'a> From<Button<'a, Message>> for Element<'a, Message> {
    fn from(button: Button<'a, Message>) -> Self {
        let Button {
            kind,
            label,
            icon,
            key,
            on_press,
            focused,
            struck,
            shown,
            width,
            id,
            lit,
            small,
            opacity,
        } = button;
        let mut parts = Row::new().spacing(space::S).align_y(Alignment::Center);
        if let Some(icon) = icon {
            parts = parts.push(icons::icon(icon).boxed());
        }
        if let Some(label) = label {
            let size = match kind {
                Kind::Chip => size::LABEL,
                _ if small => size::LABEL,
                _ => size::BODY,
            };
            parts = parts.push(if struck {
                rich_text![span::<()>(label).strikethrough(true)]
                    .size(size)
                    .font(look::font::control())
                    .wrapping(text::Wrapping::None)
                    .boxed()
            } else {
                text(label)
                    .size(size)
                    .font(look::font::control())
                    .wrapping(text::Wrapping::None)
                    .ellipsis(Ellipsis::End)
                    .boxed()
            });
        }
        if let Some(key) = key {
            parts = parts.push(keycap(key, kind, lit.is_some()));
        }
        let (width, padding) = match kind {
            Kind::Icon | Kind::Round => (Length::Fixed(height::CONTROL), 0.0),
            Kind::Chip => (width, space::M),
            _ if small => (width, space::XS),
            _ => (width, space::L),
        };
        let content = container(parts)
            .center_y(Length::Fill)
            .align_x(Alignment::Center)
            .width(if width == Length::Shrink {
                Length::Shrink
            } else {
                Length::Fill
            });
        Pressable {
            kind,
            content: content.boxed(),
            on_press,
            focused,
            muted: struck,
            shown,
            width,
            small,
            padding,
            id,
            lit,
            opacity,
        }
        .boxed()
    }
}

/// How a button is drawn: its colours, what it is made of and how high
/// it stands.
struct Paint {
    fill: Color,
    ink: Color,
    edge: Color,
    glow: Color,
    material: Material,
    /// How high off the felt ([`Plate::height`]).
    height: f32,
}

impl Paint {
    /// Its colours at `opacity` (0 to 1) of themselves.
    fn faded(self, opacity: f32) -> Paint {
        let fade = |c: Color| Color {
            a: c.a * opacity,
            ..c
        };
        Paint {
            fill: fade(self.fill),
            ink: fade(self.ink),
            edge: fade(self.edge),
            glow: fade(self.glow),
            ..self
        }
    }
}

/// What `kind` looks like in `look` (`muted`: what it switches is off),
/// lit in a tone or not: the accent's and a lit tone's buttons are clay
/// (what is pressed: standing high, glowing under the pointer), the others
/// felt (lower, a secondary button and a chip glowing faintly; a ghost lies
/// flat until the pointer raises it). How it
/// lifts and gives is its material's ([`super::plate`]).
fn paint(kind: Kind, look: Look, muted: bool, lit: Option<Color>) -> Paint {
    let clear = Color::TRANSPARENT;
    if look.disabled {
        return Paint {
            fill: match kind {
                Kind::Primary | Kind::Secondary | Kind::Round | Kind::Chip => look::raised(),
                Kind::Ghost | Kind::Icon => clear,
            },
            ink: look::faint_ink(),
            edge: clear,
            glow: clear,
            material: Material::Felt,
            height: 0.0,
        };
    }
    let felt = |fill, ink, edge| Paint {
        fill,
        ink,
        edge,
        glow: clear,
        material: Material::Felt,
        height: 0.6,
    };
    let clay = |fill, glow| Paint {
        fill,
        ink: look::accent_ink(),
        edge: clear,
        glow,
        material: Material::Clay,
        height: 1.0,
    };
    // At rest, and with the pointer over it.
    let (rest, over) = match (kind, lit) {
        (_, Some(tone)) => (
            clay(tone, clear),
            clay(look::lit(tone, 0.12), look::alpha(tone, 0.4)),
        ),
        (Kind::Primary | Kind::Round, None) => (
            clay(look::accent(), clear),
            clay(look::lit(look::accent(), 0.12), look::glow(0.45)),
        ),
        (Kind::Chip, None) if muted => (
            Paint {
                height: 0.0,
                ..felt(
                    look::alpha(look::raised(), 0.0),
                    look::faint_ink(),
                    look::thread(),
                )
            },
            felt(look::raised(), look::dim_ink(), look::thread()),
        ),
        (Kind::Chip | Kind::Secondary, None) => (
            felt(look::raised(), look::ink(), look::thread()),
            Paint {
                glow: look::glow(0.12),
                ..felt(
                    look::selection(),
                    look::ink(),
                    look::lit(look::thread(), 0.08),
                )
            },
        ),
        (Kind::Ghost | Kind::Icon, None) => (
            Paint {
                height: 0.0,
                ..felt(look::alpha(look::raised(), 0.0), look::dim_ink(), clear)
            },
            Paint {
                height: 0.4,
                ..felt(look::raised(), look::ink(), clear)
            },
        ),
    };
    let t = look.hover.clamp(0.0, 1.0);
    Paint {
        fill: mix(rest.fill, over.fill, t),
        ink: mix(rest.ink, over.ink, t),
        edge: mix(rest.edge, over.edge, t),
        glow: mix(rest.glow, over.glow, t),
        material: rest.material,
        height: rest.height + (over.height - rest.height) * t,
    }
}

/// The widget: its content laid out in its padding, its look eased.
struct Pressable<'a, Message> {
    kind: Kind,
    content: Element<'a, Message>,
    on_press: Option<Message>,
    focused: bool,
    muted: bool,
    shown: Option<Look>,
    width: Length,
    padding: f32,
    id: Option<Id>,
    small: bool,
    lit: Option<Color>,
    /// How much of it shows (0 to 1).
    opacity: f32,
}

impl<Message> Pressable<'_, Message> {
    /// Its height.
    fn height(&self) -> f32 {
        match self.kind {
            Kind::Chip => height::CHIP,
            _ if self.small => height::SMALL_CONTROL,
            _ => height::CONTROL,
        }
    }

    /// Its corners' radius: a pill where it has words of its own or is
    /// round, a soft square round an icon and a ghost's words.
    fn radius(&self) -> f32 {
        match self.kind {
            Kind::Primary | Kind::Secondary | Kind::Round | Kind::Chip => radius::PILL,
            Kind::Ghost | Kind::Icon => radius::CONTROL,
        }
    }
}

/// What a button keeps between frames: the pointer's hover, and the
/// press (held down: its squash eases in, and back out on release).
struct State {
    hover: Animation<bool>,
    press: Animation<bool>,
    /// The redraw being drawn.
    now: Instant,
}

impl Default for State {
    fn default() -> Self {
        State {
            hover: Animation::new(false)
                .duration(look::motion::HOVER)
                .easing(Easing::EaseOut),
            press: Animation::new(false)
                .duration(look::motion::PRESS)
                .easing(Easing::EaseOut),
            now: Instant::now(),
        }
    }
}

impl<Message> Pressable<'_, Message> {
    fn look(&self, state: &State) -> Look {
        self.shown.unwrap_or(Look {
            hover: state.hover.interpolate(0.0, 1.0, state.now),
            pressed: state.press.value(),
            focused: self.focused,
            disabled: self.on_press.is_none(),
        })
    }

    /// How far it is pressed, eased (0 to 1): all the way for a look shown
    /// pressed.
    fn press(&self, state: &State) -> f32 {
        match self.shown {
            Some(look) if look.pressed => 1.0,
            Some(_) => 0.0,
            None => state.press.interpolate(0.0, 1.0, state.now),
        }
    }
}

impl<Message> iced::advanced::widget::Meta for Pressable<'_, Message> {}

impl<'a, Message: Clone + 'a> Widget<Message, Theme, Renderer> for Pressable<'a, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn diff(&mut self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_mut(&mut self.content));
    }

    fn size(&self) -> Size<Length> {
        Size::new(self.width, Length::Fixed(self.height()))
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        let padding = Padding::from([0.0, self.padding]);
        let height = Length::Fixed(self.height());
        layout::padded(
            tree,
            limits,
            self.width,
            height,
            padding,
            |content, limits| {
                self.content.layout(content, renderer, limits);
                content.size
            },
        );
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        operation.container(self.id.as_ref(), layout.bounds(), viewport);
        operation.traverse(&mut |operation| {
            let (layout, tree) = layout
                .iter_mut(&mut tree.children)
                .next()
                .expect("the content");
            self.content
                .operate(tree, layout, viewport, renderer, operation);
        });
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
        {
            let (content_layout, content_tree) = layout
                .iter_mut(&mut tree.children)
                .next()
                .expect("the content");
            self.content.update(
                content_tree,
                event,
                content_layout,
                cursor,
                renderer,
                shell,
                viewport,
            );
        }
        if shell.is_event_captured() {
            return;
        }
        let bounds = layout.bounds();
        let state = tree.state.downcast_mut::<State>();
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                if self.on_press.is_some() && cursor.is_over(bounds) =>
            {
                state.press.go_mut(true, Instant::now());
                shell.capture_event();
                shell.request_redraw();
            }
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left))
                if state.press.value() =>
            {
                state.press.go_mut(false, Instant::now());
                shell.request_redraw();
                if let Some(message) = self.on_press.clone().filter(|_| cursor.is_over(bounds)) {
                    shell.publish(message);
                }
            }
            Event::Window(window::Event::RedrawRequested(at)) => {
                state.now = *at;
                if state.hover.is_animating(*at) || state.press.is_animating(*at) {
                    shell.request_redraw();
                }
            }
            _ => {}
        }
        let over = self.on_press.is_some() && cursor.is_over(bounds);
        if state.hover.value() != over {
            state.hover.go_mut(over, Instant::now());
            shell.request_redraw();
        }
    }

    /// The button as a plate ([`super::plate`]), lifted under the pointer
    /// and giving to a press as its material does, its content riding on
    /// it; the focused one ringed in the accent's thread.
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
        let state = tree.state.downcast_ref::<State>();
        let look = self.look(state);
        let press = self.press(state);
        let paint = paint(self.kind, look, self.muted, self.lit).faded(self.opacity);
        let corner = self.radius();
        let rest = layout.bounds();
        let plate = Plate::of(paint.material, rest, corner, paint.fill)
            .height(paint.height)
            .hover(look.hover)
            .press(press)
            .glow(paint.glow)
            .edge(paint.edge);
        let bounds = plate.body();
        if look.focused {
            let gap = look::line::FOCUS;
            let ring = bounds.expand(gap + look::line::FOCUS);
            renderer.fill_quad(
                Quad {
                    bounds: ring,
                    border: Border {
                        color: look::alpha(look::accent_thread(), self.opacity),
                        width: look::line::FOCUS,
                        radius: (corner + gap + look::line::FOCUS).into(),
                    },
                    ..Quad::default()
                },
                Background::Color(Color::TRANSPARENT),
            );
        }
        plate.draw(renderer);
        let (content_layout, content_tree) =
            layout.iter(&tree.children).next().expect("the content");
        let ride = Vector::new(0.0, bounds.center_y() - rest.center_y());
        renderer.with_translation(ride, |renderer| {
            self.content.draw(
                content_tree,
                renderer,
                theme,
                &renderer::Style {
                    text_color: paint.ink,
                },
                content_layout,
                cursor,
                viewport,
            );
        });
    }

    fn mouse_interaction(
        &self,
        _tree: &Tree,
        layout: Layout,
        cursor: mouse::Cursor,
        _viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        if self.on_press.is_some() && cursor.is_over(layout.bounds()) {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::default()
        }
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
        let (layout, tree) = layout
            .iter_mut(&mut tree.children)
            .next()
            .expect("the content");
        self.content
            .overlay(tree, layout, renderer, viewport, translation, window)
    }
}
