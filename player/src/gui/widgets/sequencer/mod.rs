//! The moment sequencer: a moment's tracks as rows of steps ([`steps`],
//! the overview) and the chosen track's notes on the song's scale
//! ([`piano_roll`]), over a small moment model ([`model`]).
//!
//! Felt holds things, clay is pressed: each track's row is a strip of felt,
//! its beats sunk into it as patches (the first of a bar a little warmer),
//! so the beats read as columns; its notes are small pieces of clay in the
//! track's own tone (a melodic track's as short bars at their height in the
//! row, higher the higher the note, a chord one taller piece; a drum's as
//! round beads); its tiers are clay LEDs lit in the theme's tier colours,
//! its level a run of them. The roll lies on a stitched felt panel, its
//! tonic rows tinted strips over it, its notes clay bars. Every piece by a
//! hand of its own ([`hand`]), a note's from what it is (its track, step
//! and degree), so it keeps its hand while others come and go.
//!
//! The widgets only draw and say what was pressed ([`Action`]: a track
//! chosen, or an [`Edit`] of the moment, which the window makes with
//! [`Moment::apply`]); the keys go through [`Focus::press`] (the window
//! binds them). What the moment does not hold comes in a [`View`]: the
//! track chosen, the cursor, the degree a new note takes, which tracks'
//! instruments are drums (asked by the instrument's name), the theme.

use iced::alignment::Vertical;
use iced::widget::canvas::{Frame, Path, Stroke, Text};
use iced::widget::text::Alignment;
use iced::{Color, Point, Rectangle, Size};

use super::plate::{Clay, Felt, Piece};
use crate::gui::look::{self, line, radius, size};
use crate::theme::Theme;

pub mod keys;
pub mod model;
pub mod roll;
pub mod scale;
pub mod steps;
#[cfg(test)]
mod tests;

pub use keys::{Answer, Focus, On, Press};
pub use model::{Edit, Moment, Note, Reach, Tiers, Track};
pub use roll::piano_roll;
pub use scale::Scale;
pub use steps::steps;

/// What a press on the widgets says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// A track chosen (its name pressed): its roll opens.
    Select {
        /// The track.
        track: usize,
    },
    /// The moment changed.
    Edit(Edit),
}

/// What the widgets show besides the moment: the editor's, and what the
/// caller knows of its instruments.
#[derive(Clone, Copy)]
pub struct View<'a> {
    /// The track chosen: its row stitched in the accent, its notes in the
    /// roll.
    pub selected: Option<usize>,
    /// The keys' cursor.
    pub focus: Option<Focus>,
    /// The degree a note added by a step's press in the overview takes.
    pub degree: u8,
    /// Whether the instrument of that name is a drum (one pitch, its notes
    /// drawn as beads): the caller's knowledge of its instruments, asked
    /// with each track's.
    pub drum: &'a dyn Fn(&str) -> bool,
    /// The theme the tiers' colours are its.
    pub theme: &'static Theme,
}

/// No instrument is a drum.
fn no_drums(_: &str) -> bool {
    false
}

impl<'a> View<'a> {
    /// Nothing chosen, no cursor, new notes on the tonic, no drums, in
    /// `theme`.
    pub fn new(theme: &'static Theme) -> View<'a> {
        View {
            selected: None,
            focus: None,
            degree: 1,
            drum: &no_drums,
            theme,
        }
    }

    /// Whether `track`'s instrument is a drum.
    pub fn drum(&self, track: &Track) -> bool {
        (self.drum)(&track.instrument)
    }
}

/// A moment's steps across an area: where each lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Columns {
    /// The area the steps fill across.
    pub area: Rectangle,
    /// How many there are (one at least).
    pub steps: u16,
}

impl Columns {
    /// `steps` across `area`.
    pub fn new(area: Rectangle, steps: u16) -> Columns {
        Columns {
            area,
            steps: steps.max(1),
        }
    }

    /// One step's width.
    pub fn width(&self) -> f32 {
        self.area.width / f32::from(self.steps)
    }

    /// Where step `step` starts across (`steps`: where the last ends).
    pub fn x(&self, step: u16) -> f32 {
        self.area.x + f32::from(step) * self.width()
    }

    /// The step `x` is on, if any.
    pub fn at(&self, x: f32) -> Option<u16> {
        let step = ((x - self.area.x) / self.width()).floor();
        (0.0..f32::from(self.steps))
            .contains(&step)
            .then_some(step as u16)
    }

    /// The step boundary nearest `x` (0 to `steps`).
    pub fn edge_near(&self, x: f32) -> u16 {
        ((x - self.area.x) / self.width())
            .round()
            .clamp(0.0, f32::from(self.steps)) as u16
    }

    /// Where a note from `step`, `len` steps long, lies across: its left
    /// and its width, a little gap from the next.
    pub fn bar(&self, step: u16, len: u16) -> (f32, f32) {
        let gap = (self.width() * 0.12).clamp(1.0, 2.5);
        (
            self.x(step) + gap / 2.0,
            f32::from(len) * self.width() - gap,
        )
    }
}

/// The hand (the seed of a piece's wobble and prints) made of `parts`:
/// pieces alike by hands of their own, the same parts the same hand.
pub fn hand(parts: &[u32]) -> u32 {
    let mixed = parts.iter().fold(0x811c_9dc5_u32, |h, &p| {
        p.to_le_bytes()
            .iter()
            .fold(h, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
    });
    mixed % 65_521
}

/// What a hand is made for, so two kinds of piece never share one.
mod kind {
    pub const ROW: u32 = 1;
    pub const BEAT: u32 = 2;
    pub const LED: u32 = 3;
    pub const LEVEL: u32 = 4;
    pub const NOTE: u32 = 5;
    pub const TONIC: u32 = 6;
    /// The roll's own pieces (its beats), not a track's.
    pub const ROLL: u32 = 7;
}

/// The hand of track `track`'s note on `step` on `degree`.
pub fn note_hand(track: usize, step: u16, degree: u8) -> u32 {
    hand(&[kind::NOTE, track as u32, u32::from(step), u32::from(degree)])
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

/// How a note's clay is shown.
#[derive(Clone, Copy, Debug, Default)]
struct Shown {
    /// The pointer over it.
    hovered: bool,
    /// The keys' cursor on it: it glows, standing high.
    focused: bool,
    /// A drum's bead.
    bead: bool,
}

/// A note's clay over `body`, its corners `radius`, in `tone` played at
/// `velocity` (softer, darker), by `hand`, shown so.
fn note_clay(
    body: Rectangle,
    radius: f32,
    tone: Color,
    velocity: f32,
    hand: u32,
    shown: Shown,
) -> Piece {
    let fill = look::lit(tone, -0.35 * (1.0 - velocity.clamp(0.0, 1.0)));
    let mut clay = Clay::new(body, radius, fill)
        .height(if shown.bead { 0.7 } else { 0.6 })
        .hover(if shown.hovered { 1.0 } else { 0.0 })
        .seed(hand);
    if shown.focused {
        clay = clay.glow(look::glow(0.9)).height(1.0);
    }
    if shown.bead {
        clay = clay.bead();
    }
    clay.piece()
}

/// The beats of `columns` as patches sunk into the felt `under` them, a
/// little apart, the first of each bar a little warmer: the beats read as
/// columns. `of` (what they are of: a row, `[kind::ROW, track]`; the
/// roll, `[kind::ROLL, 0]`) makes their hands their own.
fn beats(columns: &Columns, under: Color, of: [u32; 2]) -> Vec<Piece> {
    let beat = model::STEPS_PER_BEAT;
    let area = columns.area;
    let gap = (columns.width() * 0.18).clamp(1.0, 3.0);
    (0..columns.steps.div_ceil(beat))
        .map(|b| {
            let from = b * beat;
            let to = (from + beat).min(columns.steps);
            let (x, end) = (columns.x(from), columns.x(to));
            let body = Rectangle::new(
                Point::new(x + gap / 2.0, area.y),
                Size::new(end - x - gap, area.height),
            );
            let fill = if b % model::BEATS_PER_BAR == 0 {
                look::tint(look::stitch(), look::lit(under, -0.16), 0.1)
            } else {
                look::lit(under, -0.2)
            };
            Felt::new(body, radius::CONTROL * 0.6, fill)
                .height(-0.45)
                .seed(hand(&[kind::BEAT, of[0], of[1], u32::from(b)]))
                .piece()
        })
        .collect()
}

/// `content` written at `at` in `color`, `size`, in `font`, aligned so.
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

/// The bars' numbers over `columns`, each over its bar's first step, and
/// the other beats' faint where there is room ("1.2"): written in `frame`,
/// their feet at `y`.
fn bar_numbers(frame: &mut Frame, columns: &Columns, y: f32) {
    let beat = model::STEPS_PER_BEAT;
    let roomy = columns.width() * f32::from(beat) >= 34.0;
    for b in 0..columns.steps.div_ceil(beat) {
        let (bar, of) = (b / model::BEATS_PER_BAR + 1, b % model::BEATS_PER_BAR + 1);
        let (word, color, font) = if of == 1 {
            (bar.to_string(), look::dim_ink(), look::font::numbers())
        } else {
            (format!("{bar}.{of}"), look::faint_ink(), look::font::body())
        };
        if of == 1 || roomy {
            write(
                frame,
                word,
                Point::new(columns.x(b * beat) + 3.0, y),
                color,
                (size::CAPTION, font),
                (Alignment::Left, Vertical::Bottom),
            );
        }
    }
}

/// A ruler's ticks over `columns`, their feet at `y`: a step each, a
/// beat's longer.
fn ruler(frame: &mut Frame, columns: &Columns, y: f32) {
    for step in 0..=columns.steps {
        let x = columns.x(step);
        let (tall, ink) = if step.is_multiple_of(model::STEPS_PER_BEAT) {
            (5.0, look::dim_ink())
        } else {
            (2.5, look::faint_ink())
        };
        frame.stroke(
            &Path::line(Point::new(x, y - tall), Point::new(x, y)),
            Stroke::default()
                .with_color(look::alpha(ink, 0.6))
                .with_width(1.0),
        );
    }
}
