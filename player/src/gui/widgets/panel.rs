//! Surfaces: a panel ([`panel`]: a screen's body) and a card on it
//! ([`card`]), each a sheet of felt stitched round, lying a little off
//! what is under it ([`super::felt`]); a note of felt tinted and stitched
//! in a tone for what needs attention ([`note`]); a bead of clay for a
//! status mark ([`badge`]: a dimple sunk into the felt while it is only
//! ringed) and a clay LED, lit or dull ([`led`]); a label on a patch of
//! felt tinted in its tone ([`tag`]), named ([`named_tag`]) or lit
//! ([`lit_tag`]), and a key's cap ([`key`]: a patch of the cream felt); a
//! heading pressed into the felt ([`title`]). Grouping comes from these
//! and from space, not from lines.

use iced::widget::{container, row, text, Space};
use iced::{Background, Border, Color, Element, Padding, Rectangle, Widget as _};

use super::felt::{plated, Felt, Sheet};
use super::plate;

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

/// `content` on a note of felt tinted with `tone` (a status colour) on a
/// panel, stitched round in the tone: what needs attention, set apart.
pub fn note<'a, W>(content: W, tone: Color) -> Felt<'a, W> {
    plated(content, move |bounds, _| {
        vec![
            plate::Felt::new(bounds, radius::PANEL, look::tint(tone, look::panel(), 0.1))
                .height(0.5)
                .stitch(look::tint(tone, look::panel(), 0.6))
                .piece(),
        ]
    })
    .padding(space::L)
}

/// `content` centred on a bead of clay `size` points across, of `fill`; a
/// dimple sunk into the felt where it has no fill but an `edge` (a mark to
/// come): a status mark.
pub fn badge<'a, W>(content: W, size: f32, fill: Color, edge: Color) -> Felt<'a, W> {
    plated(content, move |bounds, _| {
        let disc = square(bounds, size);
        if fill.a > 0.0 {
            vec![plate::Clay::new(disc, radius::PILL, fill)
                .height(0.6)
                .piece()]
        } else if edge.a > 0.0 {
            vec![plate::well(disc, radius::PILL, look::ground())]
        } else {
            Vec::new()
        }
    })
    .center_x(size)
    .center_y(size)
}

/// A clay LED `size` points across in `tone`, `lit` (0 to 1) of the way
/// on ([`plate::led`]): a state at a glance (the stems heard, a beat
/// answered, a clip).
pub fn led<'a, Message: 'a>(size: f32, tone: Color, lit: f32) -> Element<'a, Message> {
    plated(Space::new().width(size).height(size), move |bounds, _| {
        vec![plate::led(square(bounds, size), tone, lit, 0)]
    })
    .into()
}

/// A level as a row of clay LEDs `width` × `height` points, `share` (0
/// to 1) of them lit in `tone` from the left, the last one partly: a
/// microphone's level.
pub fn leds<'a, Message: 'a>(
    share: f64,
    tone: Color,
    width: f32,
    height: f32,
) -> Element<'a, Message> {
    let share = share.clamp(0.0, 1.0) as f32;
    plated(Space::new().width(width).height(height), move |b, _| {
        let gap = (height * 0.3).max(2.0);
        let n = ((b.width + gap) / (height + gap)).floor().max(1.0) as usize;
        let pitch = (b.width + gap) / n as f32;
        let lit = share * n as f32;
        (0..n)
            .map(|i| {
                let bead = Rectangle::new(
                    iced::Point::new(b.x + i as f32 * pitch, b.y),
                    iced::Size::new(pitch - gap, b.height),
                );
                let mut led = plate::led(bead, tone, lit - i as f32, i as u32);
                led.glow = Color::TRANSPARENT;
                led
            })
            .collect()
    })
    .into()
}

/// The square `side` across in the middle of `bounds`.
fn square(bounds: Rectangle, side: f32) -> Rectangle {
    let c = bounds.center();
    Rectangle::new(
        iced::Point::new(c.x - side / 2.0, c.y - side / 2.0),
        iced::Size::new(side, side),
    )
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
        look::alpha(tone.color(), 0.16)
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
        move || look::alpha(tone.color(), 0.16),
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

/// `content` on a patch of felt of `fill` (read as it is drawn), lying
/// flat on what is under it: a tag.
fn pill<'a, Message: 'a>(
    content: Element<'a, Message>,
    fill: impl Fn() -> Color + 'a,
) -> Element<'a, Message> {
    plated(content, move |bounds, _| {
        vec![plate::Felt::new(bounds, radius::PILL, fill())
            .height(0.15)
            .piece()]
    })
    .padding(Padding::from([2.0, space::S]))
    .into()
}

/// A key's cap, `key` on it: what to press for a command (a patch of the
/// selected row's cream felt, standing a little, in its ink).
pub fn key<'a, Message: 'a>(key: impl Into<String>) -> Element<'a, Message> {
    let words = text(key.into())
        .size(size::CAPTION)
        .font(look::font::label())
        .color(look::selection_ink())
        .wrapping(text::Wrapping::None);
    plated(words, |bounds, _| {
        vec![plate::Felt::new(bounds, radius::CONTROL, look::selection())
            .height(0.45)
            .piece()]
    })
    .padding(Padding::from([1.0, 6.0]))
    .into()
}

/// A key's cap of `fill` (read as it is drawn), `key` on it in `ink` (a
/// [`Tone`], read as it is drawn: a button's key after its label takes
/// the button's tones, and a ghost's those of what it lies on): a shallow
/// recess pressed into the button it is on, not a piece of its own.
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
