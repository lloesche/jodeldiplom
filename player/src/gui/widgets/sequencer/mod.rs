//! The moment sequencer: a moment's tracks as rows of steps ([`steps`],
//! the overview) and the chosen track's notes on the song's scale
//! ([`piano_roll`]), over a moment of their own ([`Moment`]).
//!
//! Felt holds things, clay is pressed: each track's row is a strip of felt,
//! its beats sunk into it as patches (the first of a bar a little warmer),
//! so the beats read as columns; its notes are small pieces of clay in the
//! track's own tone (a melodic track's as short bars at their height in the
//! row, higher the higher the note, a drum's as round beads); its tiers are
//! clay LEDs lit in each tier's colour, its level a run of them. The roll
//! lies on a stitched felt panel, its tonic rows tinted strips over it, its
//! notes clay bars. Every piece by a hand of its own ([`Piece::salted`]),
//! so nothing repeats.
//!
//! The widgets only draw and say what was pressed, as an [`Edit`] (the
//! window makes it: [`Moment::apply`]); the keys go through [`Focus::press`]
//! (the window binds them). The cursor's place and the track chosen come
//! in a [`View`].
//!
//! [`Piece::salted`]: super::plate::Piece::salted

use iced::alignment::Vertical;
use iced::widget::canvas::{Frame, Path, Stroke, Text};
use iced::widget::text::Alignment;
use iced::{Color, Point, Rectangle, Size};

use super::plate::{Felt, Piece};
use crate::gui::look::{self, line, radius, size};

pub mod model;
pub mod roll;
pub mod scale;
pub mod steps;
#[cfg(test)]
mod tests;

pub use model::{Answer, Edit, Focus, Moment, Note, On, Press, Tiers, Track};
pub use roll::piano_roll;
pub use scale::Scale;
pub use steps::steps;

/// What the widgets show besides the moment: the track chosen (its row
/// stitched in the accent, its notes in the roll) and the keys' cursor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct View {
    /// The track chosen.
    pub selected: Option<usize>,
    /// The keys' cursor.
    pub focus: Option<Focus>,
}

/// The tones the tracks' clay comes in, by their place (round again past
/// the last): warm and cool by turns, so two tracks side by side differ.
const TONES: [[f32; 3]; 6] = [
    [0.96, 0.62, 0.28],
    [0.42, 0.76, 0.88],
    [0.74, 0.58, 0.94],
    [0.98, 0.82, 0.32],
    [0.95, 0.50, 0.64],
    [0.52, 0.84, 0.58],
];

/// Track `track`'s clay: its tone, a little towards the dress's muted clay
/// so it is matte with the buttons.
pub fn tone(track: usize) -> Color {
    let [r, g, b] = TONES[track % TONES.len()];
    look::tint(Color::from_rgb(r, g, b), look::clay(), 0.82)
}

/// A note's clay played at `velocity`: softer, darker.
fn played(tone: Color, velocity: f32) -> Color {
    look::lit(tone, -0.35 * (1.0 - velocity.clamp(0.0, 1.0)))
}

/// The beats of `steps` over `area` (a row's steps, the roll's grid) as
/// patches sunk into the felt `under` it, a little apart, the first of
/// each bar a little warmer: the beats read as columns.
fn beats(area: Rectangle, steps: u16, under: Color, salt: u32) -> Vec<Piece> {
    let beat = model::STEPS_PER_BEAT;
    let step = area.width / f32::from(steps.max(1));
    let gap = (step * 0.18).clamp(1.0, 3.0);
    (0..steps.div_ceil(beat))
        .map(|b| {
            let from = b * beat;
            let to = (from + beat).min(steps);
            let x = area.x + f32::from(from) * step;
            let body = Rectangle::new(
                Point::new(x + gap / 2.0, area.y),
                Size::new(f32::from(to - from) * step - gap, area.height),
            );
            let first = b % model::BEATS_PER_BAR == 0;
            let fill = if first {
                look::tint(look::stitch(), look::lit(under, -0.16), 0.1)
            } else {
                look::lit(under, -0.2)
            };
            Felt::new(body, radius::CONTROL * 0.6, fill)
                .height(-0.45)
                .salt(salt.wrapping_mul(97).wrapping_add(u32::from(b)))
                .piece()
        })
        .collect()
}

/// `content` written at `at` in `color`, `size`, in the labels' face,
/// aligned so.
fn write(
    frame: &mut Frame,
    content: impl Into<String>,
    at: Point,
    color: Color,
    (size, font): (f32, iced::Font),
    (align_x, align_y): (Alignment, Vertical),
) {
    frame.fill_text(Text {
        content: content.into(),
        position: at,
        color,
        size: size.into(),
        font,
        align_x,
        align_y,
        ..Text::default()
    });
}

/// The keys' cursor round `cell`: the accent's thread, as the focus ring.
fn ring(frame: &mut Frame, cell: Rectangle) {
    let r = cell.expand(1.5);
    frame.stroke(
        &Path::rounded_rectangle(r.position(), r.size(), (radius::CONTROL * 0.5).into()),
        Stroke::default()
            .with_color(look::accent_thread())
            .with_width(line::FOCUS),
    );
}

/// `text` cut to what `width` points hold at `size` (an ellipsis where it
/// was cut): a track's name in its row.
fn fitted(text: &str, width: f32, size: f32) -> String {
    let fits = (width / (size * 0.56)).floor().max(1.0) as usize;
    if text.chars().count() <= fits {
        text.to_owned()
    } else {
        let mut cut: String = text.chars().take(fits.saturating_sub(1)).collect();
        cut.push('…');
        cut
    }
}

/// The bars' numbers over `area`'s steps, each over its bar's first step,
/// and the other beats' numbers faint: written in `frame` just above
/// `area`.
fn bar_numbers(frame: &mut Frame, area: Rectangle, steps: u16, y: f32) {
    let step = area.width / f32::from(steps.max(1));
    let beat = model::STEPS_PER_BEAT;
    for b in 0..steps.div_ceil(beat) {
        let x = area.x + f32::from(b * beat) * step + 3.0;
        let (bar, of) = (b / model::BEATS_PER_BAR + 1, b % model::BEATS_PER_BAR + 1);
        let (word, color, font) = if of == 1 {
            (bar.to_string(), look::dim_ink(), look::font::numbers())
        } else {
            (format!("{bar}.{of}"), look::faint_ink(), look::font::body())
        };
        if of == 1 || step * f32::from(beat) >= 34.0 {
            write(
                frame,
                word,
                Point::new(x, y),
                color,
                (size::CAPTION, font),
                (Alignment::Left, Vertical::Bottom),
            );
        }
    }
}
