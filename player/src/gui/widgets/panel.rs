//! Surfaces: a panel ([`panel`]: the list pane, a screen's body) and a
//! card on it ([`card`]), each a piece of felt lit from above and lying a
//! little off what is under it (a soft shade round it); a tinted note for
//! what needs attention ([`note`]); a disc for a status mark ([`badge`]);
//! a tinted label on a pill ([`tag`]), named ([`named_tag`]) or lit
//! ([`lit_tag`]), and a key's cap ([`key`]); a heading pressed into the
//! felt ([`title`]). Grouping comes from these and from space, not from
//! lines.

use std::f32::consts::PI;

use iced::gradient::Linear;
use iced::widget::{container, row, stack, text, Container};
use iced::{Background, Border, Color, Element, Gradient, Padding, Shadow, Vector, Widget as _};

use crate::gui::look::{self, radius, size, space};

/// How far a heading's dark edge lies above it and its light edge below
/// it, in points.
const PRESSED: f32 = 1.0;

/// `content` on a panel: the panel's felt, padded, its corners rounded.
pub fn panel<'a, W>(content: W) -> Container<'a, W> {
    surface(content, Felt::Panel)
}

/// `content` on a card: `raised` above a panel.
pub fn card<'a, W>(content: W) -> Container<'a, W> {
    surface(content, Felt::Card)
}

/// `label` as a heading (a screen's, a card's), `size` points in the
/// titles' face on one line (shortened at its end where it does not fit),
/// pressed into the felt: drawn three times, the felt's shade a point above
/// it, its lit edge a point below it, then the words in `ink`. Links, rich
/// text and figures in the titles' face are drawn plain.
pub fn title<'a, Message: 'a>(
    label: impl Into<String>,
    size: f32,
    ink: Color,
) -> Element<'a, Message> {
    let label = label.into();
    let (up, down) = (
        Padding::ZERO.bottom(2.0 * PRESSED),
        Padding::ZERO.top(2.0 * PRESSED),
    );
    let middle = Padding::ZERO.top(PRESSED).bottom(PRESSED);
    stack![
        words(label.clone(), size, look::shade(0.9), up),
        words(label.clone(), size, look::alpha(Color::WHITE, 0.14), down),
        words(label, size, ink, middle),
    ]
    .boxed()
}

/// A heading's words in `color`, `padding` round them.
fn words<'a, Message: 'a>(
    label: String,
    size: f32,
    color: Color,
    padding: Padding,
) -> Element<'a, Message> {
    container(
        text(label)
            .size(size)
            .font(look::font::title())
            .color(color)
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .boxed(),
    )
    .padding(padding)
    .boxed()
}

/// `content` on a note tinted with `tone` (a status colour) on a panel:
/// what needs attention, set apart.
pub fn note<'a, W>(content: W, tone: Color) -> Container<'a, W> {
    container(content)
        .padding(space::L)
        .style(move |_| container::Style {
            background: Some(Background::Color(look::tint(tone, look::panel(), 0.08))),
            border: Border {
                color: look::tint(tone, look::panel(), 0.3),
                width: look::line::EDGE,
                radius: radius::PANEL.into(),
            },
            ..container::Style::default()
        })
}

/// `content` centred on a disc `size` points across, of `fill` with an
/// `edge` (transparent: none): a status mark.
pub fn badge<'a, W>(content: W, size: f32, fill: Color, edge: Color) -> Container<'a, W> {
    container(content)
        .center_x(size)
        .center_y(size)
        .style(move |_| container::Style {
            background: Some(Background::Color(fill)),
            border: Border {
                color: edge,
                width: if edge.a > 0.0 { look::line::EDGE } else { 0.0 },
                radius: radius::PILL.into(),
            },
            ..container::Style::default()
        })
}

/// `label` on a pill tinted with `tone`: a file's format and rate, a
/// tier. It says, it does not switch (a switch is [`super::chip`]).
pub fn tag<'a, Message: 'a>(label: impl Into<String>, tone: Color) -> Element<'a, Message> {
    // See-through, so it shows on a selected row as on the panel.
    pill(caption(label, tone).boxed(), look::alpha(tone, 0.13))
}

/// `value` in `tone` after its name `label`, faint, on a pill tinted with
/// `tone`: a fact named (the transition's preset, the next track's
/// tempo).
pub fn named_tag<'a, Message: 'a>(
    label: impl Into<String>,
    value: impl Into<String>,
    tone: Color,
) -> Element<'a, Message> {
    let name = text(label.into())
        .size(size::CAPTION)
        .font(look::font::body())
        .color(look::faint_ink())
        .wrapping(text::Wrapping::None);
    pill(
        row![name, caption(value, tone)].spacing(space::XS).boxed(),
        look::alpha(tone, 0.13),
    )
}

/// `label` in the accent's ink on a pill of `tone`: a tag lit (the
/// Transition tab's lane whose fade is being edited).
pub fn lit_tag<'a, Message: 'a>(label: impl Into<String>, tone: Color) -> Element<'a, Message> {
    pill(caption(label, look::accent_ink()).boxed(), tone)
}

/// A tag's words, in `tone`.
fn caption<'a>(label: impl Into<String>, tone: Color) -> iced::widget::Text<'a> {
    text(label.into())
        .size(size::CAPTION)
        .font(look::font::label())
        .color(tone)
        .wrapping(text::Wrapping::None)
}

/// `content` on a pill of `fill`: a tag.
fn pill<'a, Message: 'a>(content: Element<'a, Message>, fill: Color) -> Element<'a, Message> {
    container(content)
        .padding(Padding::from([2.0, space::S]))
        .style(move |_| container::Style {
            background: Some(Background::Color(fill)),
            border: Border {
                radius: radius::PILL.into(),
                ..Border::default()
            },
            ..container::Style::default()
        })
        .boxed()
}

/// A key's cap, `key` on it: what to press for a command.
pub fn key<'a, Message: 'a>(key: impl Into<String>) -> Element<'a, Message> {
    keycap(key, look::selection(), look::ink())
}

/// A key's cap of `fill`, `key` on it in `ink` (a button's key after its
/// label takes the button's tones).
pub fn keycap<'a, Message: 'a>(
    key: impl Into<String>,
    fill: Color,
    ink: Color,
) -> Element<'a, Message> {
    container(
        text(key.into())
            .size(size::CAPTION)
            .font(look::font::label())
            .color(ink)
            .wrapping(text::Wrapping::None),
    )
    .padding(Padding::from([1.0, 6.0]))
    .style(move |_| container::Style {
        background: Some(Background::Color(fill)),
        border: Border {
            radius: radius::CONTROL.into(),
            ..Border::default()
        },
        ..container::Style::default()
    })
    .boxed()
}

/// The felt a surface is made of.
#[derive(Clone, Copy)]
enum Felt {
    /// A panel's, lying on the window's ground.
    Panel,
    /// A card's, raised on a panel.
    Card,
}

/// `content` on `felt`, padded, its corners rounded: its colour lit from
/// above, a thread round its edge, and the soft shade it casts.
fn surface<'a, W>(content: W, felt: Felt) -> Container<'a, W> {
    container(content).padding(space::L).style(move |_| {
        let (fill, edge, (drop, blur, strength)) = match felt {
            Felt::Panel => (
                look::panel(),
                look::alpha(look::thread(), 0.6),
                (4.0, 18.0, 0.5),
            ),
            Felt::Card => (
                look::raised(),
                look::alpha(look::thread(), 0.5),
                (2.0, 8.0, 0.4),
            ),
        };
        let lit = Linear::new(PI)
            .add_stop(0.0, look::lit(fill, 0.03))
            .add_stop(1.0, look::lit(fill, -0.03));
        container::Style {
            background: Some(Background::Gradient(Gradient::Linear(lit))),
            border: Border {
                color: edge,
                width: look::line::EDGE,
                radius: radius::PANEL.into(),
            },
            shadow: Shadow {
                color: look::shade(strength),
                offset: Vector::new(0.0, drop),
                blur_radius: blur,
            },
            ..container::Style::default()
        }
    })
}
