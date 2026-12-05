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
//! A button is a piece of clay ([`super::plate`]: clay is what is
//! pressed), its words pressed into it: the one to take and a lit one in
//! the accent's clay (or the tone's), the others in the dress's muted clay
//! ([`look::clay`]). A ghost and an icon button are words (an icon) alone
//! on the felt they lie on, as a tab is: under the pointer, and while what
//! they open is shown ([`Button::active`]), a patch of raised felt
//! stitched in the accent comes up under them, as the shown tab's; never
//! clay. Each has its states: under the pointer (clay lifted, grown a
//! little and glowing: the accent's brightly, the muted clay faintly; the
//! ghost's felt patch; eased in over [`look::motion::HOVER`]), pressed
//! (clay squashed onto its foot, a felt patch a shade darker, eased over
//! [`look::motion::PRESS`]), focused (a ring in the accent's thread round
//! it) and disabled (low, faded clay; a ghost's faint words, with no
//! message to send).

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
use super::plate::{self, Clay, Felt};
use crate::gui::look::{self, height, radius, size, space};
use crate::gui::style::mix;

/// What a button is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The accent's fill: the one to take.
    Primary,
    /// Raised.
    Secondary,
    /// Text alone on the felt, a stitched felt patch under the pointer.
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
    active: bool,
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
            active: false,
        }
    }

    /// A ghost's or an icon button's felt patch up while `active` (what it
    /// opens is shown), as the shown tab's.
    pub fn active(mut self, active: bool) -> Self {
        self.active = active;
        self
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

/// `label` pressed into clay, `size` points, at `opacity`
/// ([`super::pressed`]: the clay's shade on the letters' upper walls, its
/// light on their lower walls, the words in the button's ink).
fn pressed_in<'a, Message: 'a>(label: String, size: f32, opacity: f32) -> Element<'a, Message> {
    let words: Element<'a, Message> = iced::Widget::boxed(
        text(label)
            .size(size)
            .font(look::font::title())
            .wrapping(text::Wrapping::None)
            .ellipsis(Ellipsis::End),
    );
    super::pressed::pressed(
        words,
        (
            look::alpha(Color::BLACK, 0.3 * opacity),
            look::alpha(Color::WHITE, 0.35 * opacity),
        ),
        None,
    )
}

/// The key's cap after a label: small, in the button's own tone (on clay,
/// in its ink: the accent's, a lit tone's, the muted clay's).
fn keycap<'a, Message: 'a>(key: Cow<'a, str>, kind: Kind, lit: bool) -> Element<'a, Message> {
    let ink = if lit || kind == Kind::Primary {
        look::accent_ink()
    } else {
        look::clay_ink()
    };
    if matches!(kind, Kind::Ghost | Kind::Icon) && !lit {
        // On what the ghost lies on (a selected row's cream too): its
        // inks, read as it is drawn.
        super::panel::keycap(
            key,
            || look::alpha(look::Tone::Ink.color(), 0.12),
            look::Tone::Dim,
        )
    } else {
        super::panel::keycap(key, move || look::alpha(ink, 0.12), look::alpha(ink, 0.75))
    }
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
            active,
        } = button;
        let mut parts = Row::new().spacing(space::S).align_y(Alignment::Center);
        if let Some(icon) = icon {
            let side = match kind {
                Kind::Chip => height::ICON,
                _ if small => height::ICON,
                _ => height::BUTTON_ICON,
            };
            parts = parts.push(icons::icon(icon).size(side).boxed());
        }
        if let Some(label) = label {
            let size = match kind {
                Kind::Chip => size::SMALL_BUTTON,
                _ if small => size::SMALL_BUTTON,
                _ => size::BUTTON,
            };
            parts = parts.push(if struck {
                rich_text![span::<()>(label).strikethrough(true)]
                    .size(size)
                    .font(look::font::control())
                    .wrapping(text::Wrapping::None)
                    .boxed()
            } else if !matches!(kind, Kind::Ghost | Kind::Icon) {
                pressed_in(label, size, opacity)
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
            Kind::Icon | Kind::Round if small => (Length::Fixed(height::SMALL_CONTROL), 0.0),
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
            active,
        }
        .boxed()
    }
}

/// How a button is drawn: its colours and how high it stands.
struct Paint {
    fill: Color,
    ink: Color,
    glow: Color,
    /// How high it stands ([`Clay::height`]).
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
            glow: fade(self.glow),
            ..self
        }
    }
}

/// What `kind` looks like in `look` (`muted`: what it switches is off),
/// lit in a tone or not: clay (what is pressed), the accent's and a lit
/// tone's standing high and glowing under the pointer, the others in the
/// muted clay, glowing faintly; a ghost (and an icon button) its words
/// alone on the felt until the pointer brings up the raised felt under
/// them ([`Pressable::felt`]: drawn as felt, not clay).
fn paint(kind: Kind, look: Look, muted: bool, lit: Option<Color>) -> Paint {
    let clear = Color::TRANSPARENT;
    let clay = |fill, ink, glow| Paint {
        fill,
        ink,
        glow,
        height: 1.0,
    };
    if look.disabled {
        return Paint {
            fill: match kind {
                Kind::Ghost | Kind::Icon => clear,
                _ => look::alpha(look::clay(), 0.35),
            },
            height: 0.3,
            ..clay(clear, look::faint_ink(), clear)
        };
    }
    // At rest, and with the pointer over it.
    let (rest, over) = match (kind, lit) {
        (_, Some(tone)) => (
            clay(tone, look::accent_ink(), clear),
            clay(
                look::lit(tone, 0.12),
                look::accent_ink(),
                look::alpha(tone, 0.4),
            ),
        ),
        (Kind::Primary | Kind::Round, None) => (
            clay(look::accent(), look::accent_ink(), clear),
            clay(
                look::lit(look::accent(), 0.12),
                look::accent_ink(),
                look::glow(0.45),
            ),
        ),
        (Kind::Chip, None) if muted => (
            Paint {
                height: 0.4,
                ..clay(
                    look::alpha(look::clay(), 0.45),
                    look::alpha(look::clay_ink(), 0.7),
                    clear,
                )
            },
            clay(look::clay(), look::clay_ink(), look::glow(0.12)),
        ),
        (Kind::Chip | Kind::Secondary, None) => (
            clay(look::clay(), look::clay_ink(), clear),
            clay(
                look::lit(look::clay(), 0.1),
                look::clay_ink(),
                look::glow(0.12),
            ),
        ),
        (Kind::Ghost | Kind::Icon, None) => (
            Paint {
                height: 0.0,
                ..clay(look::alpha(look::raised(), 0.0), look::dim_ink(), clear)
            },
            Paint {
                height: 0.75,
                ..clay(look::raised(), look::ink(), clear)
            },
        ),
    };
    let t = look.hover.clamp(0.0, 1.0);
    Paint {
        fill: mix(rest.fill, over.fill, t),
        ink: mix(rest.ink, over.ink, t),
        glow: mix(rest.glow, over.glow, t),
        height: rest.height + (over.height - rest.height) * t,
    }
}

/// [`paint`] as it is drawn where it is, and the share of a selected
/// row's inks its content takes: its own surface in its own inks (not
/// those of a selected row it lies in, [`look::on_selection`]), what it
/// draws on it in the row's inks only as far as the row shows through its
/// fill (a ghost at rest: wholly; on its felt patch or on clay: not).
fn drawn(kind: Kind, look: Look, muted: bool, lit: Option<Color>) -> (Paint, f32) {
    let own = look::on_selection(0.0, || paint(kind, look, muted, lit));
    let share = look::on_light() * (1.0 - own.fill.a);
    let ink = look::on_selection(share, || paint(kind, look, muted, lit).ink);
    (Paint { ink, ..own }, share)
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
    /// A ghost's felt patch held up ([`Button::active`]).
    active: bool,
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

    /// Whether it is felt (a ghost or an icon button, not lit), not clay.
    fn felt(&self) -> bool {
        matches!(self.kind, Kind::Ghost | Kind::Icon) && self.lit.is_none()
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
        let event = crate::gui::touch::as_mouse(event);
        let event = &*event;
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

    /// The button as a plate ([`super::plate`]): clay lifted under the
    /// pointer and giving to a press, its content riding on it; a ghost's
    /// felt patch up under the pointer (or while active), a shade darker
    /// pressed; the focused one ringed in the accent's thread.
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
        let mut look = self.look(state);
        let press = self.press(state);
        let felt = self.felt();
        if felt && self.active && !look.disabled {
            look.hover = 1.0;
        }
        let (paint, share) = drawn(self.kind, look, self.muted, self.lit);
        let paint = paint.faded(self.opacity);
        let corner = self.radius();
        let rest = layout.bounds();
        let bounds = if felt {
            let patch = Felt::new(rest, corner, look::lit(paint.fill, -0.08 * press))
                .height(paint.height)
                .stitch(look::alpha(look::accent(), paint.fill.a));
            plate::draw(renderer, viewport, &[patch.piece()]);
            rest
        } else {
            let plate = Clay::new(rest, corner, paint.fill)
                .height(paint.height)
                .hover(look.hover)
                .press(press)
                .glow(paint.glow);
            plate::draw(renderer, viewport, &[plate.piece()]);
            plate.body()
        };
        let gap = look::line::FOCUS;
        let ring = bounds.expand(gap + look::line::FOCUS);
        // The ring and the content over the plate, in a layer of their own.
        plate::over(renderer, viewport, |renderer| {
            if look.focused {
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
            let (content_layout, content_tree) =
                layout.iter(&tree.children).next().expect("the content");
            let ride = Vector::new(0.0, bounds.center_y() - rest.center_y());
            renderer.with_translation(ride, |renderer| {
                look::on_selection(share, || {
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
            });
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

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG's contrast of `a` against `b`.
    fn contrast(a: Color, b: Color) -> f32 {
        let l = |c: Color| {
            let lin = |v: f32| {
                if v <= 0.040_45 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b)
        };
        let (a, b) = (l(a), l(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// A ghost in a selected row: under the pointer its felt patch takes
    /// its own ink (legible on the patch, not the row's dark ink on dark
    /// felt); at rest its words take the row's.
    #[test]
    fn a_ghost_in_a_selected_row_keeps_its_own_inks_on_its_patch() {
        for theme in crate::theme::THEMES {
            look::wear(theme);
            look::on_selection(1.0, || {
                let over = Look {
                    hover: 1.0,
                    ..Look::default()
                };
                let (patch, _) = drawn(Kind::Ghost, over, false, None);
                let c = contrast(patch.ink, patch.fill);
                assert!(c >= 7.0, "{}: {c:.2} on its patch", theme.name);
                let (rest, share) = drawn(Kind::Ghost, Look::default(), false, None);
                assert_eq!(share, 1.0);
                let c = contrast(rest.ink, look::selection());
                assert!(c >= 4.5, "{}: {c:.2} on the row", theme.name);
            });
        }
        look::wear(&crate::theme::CLASSIC);
    }
}
