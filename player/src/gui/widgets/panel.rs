//! Surfaces: a panel ([`panel`]: a screen's body) and a card on it
//! ([`card`]), each a sheet of felt stitched round, lying a little off
//! what is under it ([`super::felt`]); a tinted note for
//! what needs attention ([`note`]); a disc for a status mark ([`badge`]);
//! a tinted label on a pill ([`tag`]), named ([`named_tag`]) or lit
//! ([`lit_tag`]), and a key's cap ([`key`]); a heading pressed into the
//! felt ([`title`]). Grouping comes from these and from space, not from
//! lines.

use iced::widget::{container, row, text, Container};
use iced::{Background, Border, Color, Element, Padding, Widget as _};

use super::felt::{Felt, Sheet};

use crate::gui::look::{self, radius, size, space, Tone};

/// `content` on a panel: the panel's felt, padded, its corners rounded,
/// stitched round, lying a little off the ground.
pub fn panel<'a, W>(content: W) -> Felt<'a, W> {
    Felt::new(content, Sheet::Panel)
}

/// `content` on a card: `raised` felt on a panel.
pub fn card<'a, W>(content: W) -> Felt<'a, W> {
    Felt::new(content, Sheet::Card)
}

/// A panel's padding round a list of rows on it (the Queue's, the Shader
/// and Synth tabs' lists): clear of its stitches and their fray, so a
/// row's felt under the pointer never covers them.
pub const ROWS_INSET: f32 = space::M;

/// `label` as a heading (a screen's, a card's), `size` points in the
/// titles' face on one line (shortened at its end where it does not fit),
/// pressed into the felt ([`super::pressed`]: the felt's shade a point above
/// it, its lit edge a point below it, then the words in `ink`). Links, rich
/// text and figures in the titles' face are drawn plain.
pub fn title<'a, Message: 'a>(
    label: impl Into<String>,
    size: f32,
    ink: Color,
) -> Element<'a, Message> {
    let words: Element<'a, Message> = iced::Widget::boxed(
        text(label.into())
            .size(size)
            .font(look::font::title())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End),
    );
    super::pressed::pressed(
        words,
        (look::shade(0.9), look::alpha(Color::WHITE, 0.14)),
        Some(ink),
    )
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
/// tier. It says, it does not switch (a switch is [`super::chip`]). Its
/// tone is read as it is drawn ([`Tone`]: on a selected row, the one
/// legible there).
pub fn tag<'a, Message: 'a>(
    label: impl Into<String>,
    tone: impl Into<Tone>,
) -> Element<'a, Message> {
    let tone = tone.into();
    // See-through, so it shows on a selected row as on the panel.
    pill(caption(label, tone).boxed(), move || {
        look::alpha(tone.color(), 0.13)
    })
}

/// `value` in `tone` after its name `label`, faint, on a pill tinted with
/// `tone`: a fact named (the transition's preset, the next track's
/// tempo).
pub fn named_tag<'a, Message: 'a>(
    label: impl Into<String>,
    value: impl Into<String>,
    tone: impl Into<Tone>,
) -> Element<'a, Message> {
    let tone = tone.into();
    let name = caption(label, Tone::Faint).font(look::font::body());
    pill(
        row![name, caption(value, tone)].spacing(space::XS).boxed(),
        move || look::alpha(tone.color(), 0.13),
    )
}

/// `label` in the accent's ink on a pill of `tone`: a tag lit (the
/// Transition tab's lane whose fade is being edited).
pub fn lit_tag<'a, Message: 'a>(label: impl Into<String>, tone: Color) -> Element<'a, Message> {
    pill(caption(label, look::accent_ink()).boxed(), move || tone)
}

/// A tag's words, in `tone` (read as they are drawn).
fn caption<'a>(label: impl Into<String>, tone: impl Into<Tone>) -> iced::widget::Text<'a> {
    text(label.into())
        .size(size::CAPTION)
        .font(look::font::label())
        .style(tone.into().text())
        .wrapping(text::Wrapping::None)
}

/// `content` on a pill of `fill` (read as it is drawn): a tag.
fn pill<'a, Message: 'a>(
    content: Element<'a, Message>,
    fill: impl Fn() -> Color + 'a,
) -> Element<'a, Message> {
    container(content)
        .padding(Padding::from([2.0, space::S]))
        .style(move |_| container::Style {
            background: Some(Background::Color(fill())),
            border: Border {
                radius: radius::PILL.into(),
                ..Border::default()
            },
            ..container::Style::default()
        })
        .boxed()
}

/// A key's cap, `key` on it: what to press for a command (light felt, the
/// selected row's, in its ink).
pub fn key<'a, Message: 'a>(key: impl Into<String>) -> Element<'a, Message> {
    keycap(key, look::selection, look::selection_ink())
}

/// A key's cap of `fill` (read as it is drawn), `key` on it in `ink` (a
/// [`Tone`], read as it is drawn: a button's key after its label takes
/// the button's tones, and a ghost's those of what it lies on).
pub fn keycap<'a, Message: 'a>(
    key: impl Into<String>,
    fill: impl Fn() -> Color + 'a,
    ink: impl Into<Tone>,
) -> Element<'a, Message> {
    let ink = ink.into();
    container(
        text(key.into())
            .size(size::CAPTION)
            .font(look::font::label())
            .style(ink.text())
            .wrapping(text::Wrapping::None),
    )
    .padding(Padding::from([1.0, 6.0]))
    .style(move |_| container::Style {
        background: Some(Background::Color(fill())),
        border: Border {
            radius: radius::CONTROL.into(),
            ..Border::default()
        },
        ..container::Style::default()
    })
    .boxed()
}
