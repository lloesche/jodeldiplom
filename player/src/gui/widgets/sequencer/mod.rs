//! The moment sequencer: a moment's tracks as rows of steps ([`steps`],
//! the overview) and the chosen track's notes on its rows ([`piano_roll`]),
//! over the game's moment model itself ([`crate::moment`]: its edits,
//! [`Edit`], checked as its file is; its grid, [`Span`]; the keys' cursor,
//! [`Focus`]).
//!
//! Felt holds things, clay is pressed: each track's row is a strip of felt,
//! its beats sunk into it as patches (the first of a bar a little warmer),
//! so the beats read as columns; its notes are small pieces of clay in the
//! track's own tone (a held note a bar over its steps, one played as its
//! patch holds it a short pill, a degree drawn from a range a piece over
//! its rows, a drum's a round bead), at their height in the row; its tiers
//! (none and each of the tier table's) are clay LEDs lit in the theme's
//! tier colours, its level a run of them. A track off the grid (a clink, a
//! shower, the glitter's trail, the payout's climb, the announcer's call,
//! a moment inside, notes timed by seconds) is a row of words saying what
//! it does: its settings are edited beside the grid, not on it. The roll
//! lies on a stitched felt panel, its tonic rows tinted strips over it,
//! its notes clay bars (two on one pitch at once at tiers apart each half
//! its row, their chips' LEDs on them). Every piece by a hand of its own
//! ([`hand`]), a note's from what it is (its track, step and row), so it
//! keeps its hand while others come and go.
//!
//! The steps are as fine as the moment's notes need (a sixteenth, or a
//! thirty-second, or a sixty-fourth: [`Span::of`]), from the earliest
//! lead-in to the bar after the last note.
//!
//! The widgets only draw and say what was pressed ([`Action`]); the keys
//! go through [`Focus::press`] (the window binds them). What the moment
//! does not hold comes in a [`View`]: the track chosen, the cursor and
//! whether the keys are the sequencer's (its ring in the accent, else
//! faint), the song's key, the theme.

use iced::alignment::Vertical;
use iced::widget::canvas::{Frame, Path, Stroke, Text};
use iced::widget::text::Alignment;
use iced::{Color, Point, Rectangle, Size};
use jodel_rhythm::key::Key;

use super::plate::{Clay, Felt, Piece};
use crate::gui::look::{self, line, radius, size};
use crate::moment::edit::BAR;
use crate::moment::{Moment, Track};
use crate::theme::Theme;
use crate::tiers::Tier;

pub mod roll;
pub mod scale;
pub mod steps;
#[cfg(test)]
mod tests;

pub use crate::moment::cursor::{Focus, On, Press, Span};
pub use crate::moment::edit::{Edit, Reach, Row};
pub use roll::piano_roll;
pub use scale::Rows;
pub use steps::steps;

/// What a press on the widgets says.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// A track chosen (its name pressed): its roll opens.
    Select {
        /// The track.
        track: usize,
    },
    /// The moment changed.
    Edit(Edit),
    /// The keys' cursor put there on a widget, the keys the sequencer's,
    /// and what the press asks of the moment there (none: the cursor
    /// alone).
    Press {
        /// Where.
        focus: Focus,
        /// On which widget.
        on: On,
        /// What it asks.
        edit: Option<Edit>,
    },
}

/// What the widgets show besides the moment.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// The track chosen: its row stitched in the accent, its notes in the
    /// roll.
    pub selected: Option<usize>,
    /// The keys' cursor.
    pub focus: Option<Focus>,
    /// The widget the cursor is on.
    pub on: On,
    /// Whether the keys are the sequencer's: its cursor in the accent
    /// (else a faint ring).
    pub keys: bool,
    /// The song's key the roll's rows are spelled in (none: degrees).
    pub key: Option<Key>,
    /// The grid shown.
    pub span: Span,
    /// The theme the tiers' colours are its.
    pub theme: &'static Theme,
}

impl View {
    /// `moment` over its grid, nothing chosen, no cursor, no key, in
    /// `theme`.
    pub fn new(theme: &'static Theme, moment: &Moment) -> View {
        View {
            selected: None,
            focus: None,
            on: On::Steps,
            keys: false,
            key: None,
            span: Span::of(moment),
            theme,
        }
    }

    /// The cursor on `on`, if it is there.
    fn cursor(&self, on: On) -> Option<Focus> {
        self.focus.filter(|_| self.on == on)
    }
}

/// The tiers a track's LEDs are for, in their order: none (under the
/// first), then each of the tier table's.
pub fn tiers() -> impl Iterator<Item = Option<Tier>> {
    std::iter::once(None).chain(Tier::ALL.map(Some))
}

/// A tier's colour in `theme` (none's: the faint ink's).
pub fn tier_color(theme: &Theme, tier: Option<Tier>) -> Color {
    tier.map_or(look::dim_ink(), |t| {
        let [r, g, b] = theme.color(t);
        Color::from_rgb(r, g, b)
    })
}

/// A moment's steps across an area: where each lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Columns {
    /// The area the steps fill across.
    pub area: Rectangle,
    /// The grid.
    pub span: Span,
}

impl Columns {
    /// `span`'s steps across `area`.
    pub fn new(area: Rectangle, span: Span) -> Columns {
        Columns { area, span }
    }

    /// How many steps.
    pub fn steps(&self) -> u16 {
        self.span.steps()
    }

    /// One step's width.
    pub fn width(&self) -> f32 {
        self.area.width / f32::from(self.steps())
    }

    /// Where tick `tick` lies across (`span.to`: where the last step ends).
    pub fn x(&self, tick: i32) -> f32 {
        self.area.x + (tick - self.span.from) as f32 / self.span.res as f32 * self.width()
    }

    /// The tick the step `x` is on starts at, if any.
    pub fn at(&self, x: f32) -> Option<i32> {
        let step = ((x - self.area.x) / self.width()).floor();
        (0.0..f32::from(self.steps()))
            .contains(&step)
            .then(|| self.span.tick(step as u16))
    }

    /// The step boundary nearest `x`, its tick.
    pub fn edge_near(&self, x: f32) -> i32 {
        let k = ((x - self.area.x) / self.width())
            .round()
            .clamp(0.0, f32::from(self.steps()));
        self.span.from + k as i32 * self.span.res
    }

    /// Where a note from `tick`, held `len` ticks (none: as its patch
    /// holds it, a short pill), lies across: its left and its width, a
    /// little gap from the next.
    pub fn bar(&self, tick: i32, len: Option<i32>) -> (f32, f32) {
        let w = self.width();
        let gap = (w * 0.12).clamp(1.0, 2.5);
        let width = match len {
            Some(l) => (l as f32 / self.span.res as f32 * w - gap).max(2.0),
            None => (w * 0.8).clamp(4.0, 12.0),
        };
        (self.x(tick) + gap / 2.0, width)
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
    pub const CHIP: u32 = 8;
}

/// The hand of track `track`'s note from `tick` on `row`.
pub fn note_hand(track: usize, tick: i32, row: Row) -> u32 {
    let row = match row {
        Row::Degree(d) => d as u32,
        Row::Drum => 0,
    };
    hand(&[kind::NOTE, track as u32, tick as u32, row])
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

/// What a track says of itself in its row's label: its instrument (or its
/// kind), and its layer's name.
pub fn label(track: &Track) -> (String, Option<&str>) {
    let what = match track {
        Track::Notes(n) => n.instrument.name.clone(),
        Track::Call(_) => "Announcer".to_owned(),
        Track::Moment(s) => format!("→ {}", s.moment),
        t => format!(
            "{} · {}",
            t.kind(),
            t.instrument().map_or("", |i| i.name.as_str())
        ),
    };
    (what, track.name())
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
    velocity: f64,
    hand: u32,
    shown: Shown,
) -> Piece {
    let fill = look::lit(tone, -0.35 * (1.0 - velocity.clamp(0.0, 1.0) as f32));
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
    let span = columns.span;
    let beat = span.per_beat().max(1);
    let area = columns.area;
    let gap = (columns.width() * f32::from(beat) * 0.05).clamp(1.0, 3.0);
    (0..columns.steps().div_ceil(beat))
        .map(|b| {
            let from = span.tick(b * beat);
            let to = span.tick(((b + 1) * beat).min(columns.steps()));
            let (x, end) = (columns.x(from), columns.x(to));
            let body = Rectangle::new(
                Point::new(x + gap / 2.0, area.y),
                Size::new(end - x - gap, area.height),
            );
            let fill = if from.rem_euclid(BAR) == 0 {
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

/// The keys' cursor round `cell`: the accent's thread while the keys are
/// the sequencer's (the focus ring), else a faint one (where they go).
fn ring(frame: &mut Frame, cell: Rectangle, keys: bool) {
    let r = cell.expand(1.5);
    let (color, width) = if keys {
        (look::accent_thread(), line::FOCUS)
    } else {
        (look::alpha(look::thread(), 0.7), 1.0)
    };
    frame.stroke(
        &Path::rounded_rectangle(r.position(), r.size(), (radius::CONTROL * 0.5).into()),
        Stroke::default().with_color(color).with_width(width),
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
/// the other beats' faint where there is room ("1.2"; a lead-in's beats
/// before the first bar "0.4"): written in `frame`, their feet at `y`.
fn bar_numbers(frame: &mut Frame, columns: &Columns, y: f32) {
    let span = columns.span;
    let beat = span.per_beat().max(1);
    let roomy = columns.width() * f32::from(beat) >= 34.0;
    for b in 0..columns.steps().div_ceil(beat) {
        let t = span.tick(b * beat);
        let (bar, of) = (t.div_euclid(BAR) + 1, t.rem_euclid(BAR) / (BAR / 4) + 1);
        let (word, color, font) = if of == 1 {
            (bar.to_string(), look::dim_ink(), look::font::numbers())
        } else {
            (format!("{bar}.{of}"), look::faint_ink(), look::font::body())
        };
        if of == 1 || roomy {
            write(
                frame,
                word,
                Point::new(columns.x(t) + 3.0, y),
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
    let beat = columns.span.per_beat().max(1);
    for step in 0..=columns.steps() {
        let x = columns.x(columns.span.tick(step));
        let (tall, ink) = if step.is_multiple_of(beat) {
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
