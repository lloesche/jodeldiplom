//! The sequencer: a jingle's tracks as rows of steps ([`lane`], a row
//! each, under the bar numbers' strip, [`header`]) and the chosen track's
//! notes on its rows ([`piano_roll`], laid in its row unfolded), over the
//! jingles' model itself ([`crate::jingle`]: its edits, [`Edit`], checked
//! as its file is; its grid, [`Span`]; the keys' cursor, [`Focus`]). Every
//! one lays its steps across the same columns ([`steps_across`]): right of
//! the names' column ([`LABEL`]), so a row's steps, the roll's and the bar
//! numbers line up.
//!
//! Felt holds things, clay is pressed: each track's row is a strip of felt,
//! its beats sunk into it as patches (the first of a bar a little warmer),
//! so the beats read as columns; its notes are small pieces of clay in the
//! track's own tone (a held note a bar over its steps, one played as its
//! patch holds it a short pill, a degree drawn from a range a piece over
//! its rows, a drum's a round bead), at their height in the row; its level
//! a run of clay LEDs. A track off the grid (a clink, a shower, the
//! glitter's trail, the payout's climb, the announcer's call, a jingle
//! inside, notes timed by seconds) is, folded, a row of words saying what
//! it does. A row unfolded is one felt strip grown tall, a track of notes'
//! roll lying on it under its head (timed by seconds, its columns its own
//! seconds: [`crate::jingle::axis::Axis`]): its tonic rows tinted strips, its notes clay
//! bars. Every piece by a hand of its own ([`hand`]), a note's from what
//! it is (its track, step and row), so it keeps its hand while others come
//! and go.
//!
//! The steps are as fine as the jingle's notes need (a sixteenth, or a
//! thirty-second, or a sixty-fourth: [`Span::of`]), from the earliest
//! lead-in to the bar after the last note; a roll timed by seconds steps
//! in milliseconds ([`crate::jingle::cursor::SNAP_MS`]), its ruler in
//! tenths of a second.
//!
//! The widgets only draw and say what was pressed ([`Action`]); the keys
//! go through [`Focus::press`] (the window binds them). What the jingle
//! does not hold comes in a [`View`]: the track chosen, the cursor and
//! whether the keys are the sequencer's (the cursor shown only then), the
//! song's key. How a row unfolds (its head's controls, its roll's height,
//! the easing) is the Sequencer tab's
//! ([`crate::gui::screens::sequencer::track`]).

use iced::alignment::Vertical;
use iced::widget::canvas::{Frame, Path, Stroke, Text};
use iced::widget::text::Alignment;
use iced::{Color, Point, Rectangle, Size};
use jodel_rhythm::key::Key;

use super::plate::{Clay, Felt, Piece};
use crate::gui::look::{self, radius, size};
use crate::jingle::axis::MS;
use crate::jingle::{Jingle, Time};

pub mod roll;
pub mod scale;
pub mod steps;
#[cfg(test)]
mod tests;

pub use crate::jingle::cursor::{Focus, On, Press, Span};
pub use crate::jingle::edit::{Edit, Reach, Row};
pub use roll::piano_roll;
pub use scale::Rows;
pub use steps::{header, lane};

/// The names' column left of every row's steps, in points: a track's
/// name, its `M` and `S` and its level; in the roll its rows' labels.
pub const LABEL: f32 = 212.0;
/// The room right of a row's steps, in points.
pub const PAD: f32 = 7.0;

/// Where the steps lie across `row` (a track's row, its roll, the bar
/// numbers' strip): from the names' column's right to a little in from
/// its right, up and down as `row`. So every row's columns line up.
pub fn steps_across(row: Rectangle) -> Rectangle {
    Rectangle::new(
        Point::new(row.x + LABEL, row.y),
        Size::new((row.width - LABEL - PAD).max(1.0), row.height),
    )
}

/// A track's row's felt: raised while it is chosen (unfolded), a little
/// darker where it is off the grid.
pub fn row_fill(chosen: bool, on_grid: bool) -> Color {
    match (chosen, on_grid) {
        (true, _) => look::raised(),
        (false, true) => look::panel(),
        (false, false) => look::lit(look::panel(), -0.04),
    }
}

/// What a press on the widgets says.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// A track's name pressed: that track unfolds (the one unfolded
    /// before folds); none: the one unfolded folds (its own name pressed).
    Select {
        /// The track.
        track: Option<usize>,
    },
    /// The jingle changed.
    Edit(Edit),
    /// The keys' cursor put there, the keys the sequencer's, and what the
    /// press asks of the jingle there (none: the cursor alone).
    Press {
        /// Where.
        focus: Focus,
        /// What it asks.
        edit: Option<Edit>,
    },
    /// A track muted in the previews, or not (its row's `M`).
    Mute {
        /// The track.
        track: usize,
    },
    /// A track soloed in the previews, or not (its row's `S`).
    Solo {
        /// The track.
        track: usize,
    },
}

/// What said an [`Action`]: the pointer's press (its gesture begins:
/// what it and its drag edit is one step), or its drag after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// The press.
    Press,
    /// The drag.
    Drag,
}

/// What the widgets show besides the jingle.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// The track chosen: its row unfolded and stitched in the accent.
    pub selected: Option<usize>,
    /// The keys' cursor: in the roll on the track chosen, on a track's row
    /// else ([`View::on`]).
    pub focus: Option<Focus>,
    /// Whether the keys are the sequencer's: an empty cell under its
    /// cursor is sewn round in the accent (else nothing; a note there
    /// glows either way, the one chosen).
    pub keys: bool,
    /// The song's key the roll's rows are spelled in (none: degrees).
    pub key: Option<Key>,
    /// The grid shown.
    pub span: Span,
    /// The tracks muted in the previews, a bit each (their `M` lit).
    pub muted: u64,
    /// The tracks soloed in the previews, a bit each (their `S` lit).
    pub soloed: u64,
    /// The tracks not heard in the previews (muted, or another soloed), a
    /// bit each: their notes faded.
    pub silent: u64,
}

impl View {
    /// `jingle` over its grid, nothing chosen, no cursor, no key.
    pub fn new(jingle: &Jingle) -> View {
        View {
            selected: None,
            focus: None,
            keys: false,
            key: None,
            span: Span::of(jingle),
            muted: 0,
            soloed: 0,
            silent: 0,
        }
    }

    /// Where the cursor is: in the roll while it is on the track chosen,
    /// on a track's row else.
    pub fn on(&self) -> On {
        self.focus.map_or(On::Steps, |f| f.on(self.selected))
    }

    /// The cursor on `on`, if it is there.
    fn cursor(&self, on: On) -> Option<Focus> {
        self.focus.filter(|_| self.on() == on)
    }
}

/// A jingle's steps across an area: where each lies.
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
            .then(|| self.span.at(step as u16))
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
            // Wide enough to take where the steps are a few points (a
            // roll timed by seconds).
            None => (w * 0.8).clamp(6.0, 12.0),
        };
        (self.x(tick) + gap / 2.0, width)
    }
}

/// Whether `bits` (a bit a track) has track `t`'s.
pub fn has(bits: u64, t: usize) -> bool {
    1u64.checked_shl(t as u32).is_some_and(|b| bits & b != 0)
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
    pub const LEVEL: u32 = 4;
    pub const NOTE: u32 = 5;
    pub const TONIC: u32 = 6;
    /// The roll's own pieces (its beats), not a track's.
    pub const ROLL: u32 = 7;
    /// A row's mute and solo chips.
    pub const CHIP: u32 = 8;
    /// The keys' cursor on an empty cell.
    pub const CURSOR: u32 = 9;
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
    let mut fill = look::lit(tone, -0.35 * (1.0 - velocity.clamp(0.0, 1.0) as f32));
    // Under the pointer a note brightens but keeps its size: clay's hover
    // would lift and grow it, its ends slipping out from under the pointer
    // that means to drag them.
    if shown.hovered {
        fill = look::lit(fill, 0.18);
    }
    let mut clay = Clay::new(body, radius, fill)
        .height(if shown.bead { 0.7 } else { 0.6 })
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
            let from = span.at(b * beat);
            let to = span.at(((b + 1) * beat).min(columns.steps()));
            let (x, end) = (columns.x(from), columns.x(to));
            let body = Rectangle::new(
                Point::new(x + gap / 2.0, area.y),
                Size::new(end - x - gap, area.height),
            );
            let fill = if from.rem_euclid(span.bar()) == 0 {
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

/// The keys' cursor on an empty `cell` of felt `under`: a patch sunk into
/// it and sewn round in the accent, under the notes like the beats. On a
/// note the cursor is the note's glow instead ([`Shown::focused`]).
fn cursor_patch(cell: Rectangle, under: Color, of: [u32; 2]) -> Piece {
    // Never smaller than its stitches need (a crowded roll's rows are
    // thinner): centred on the cell, over its neighbours a little.
    const LEAST: f32 = 14.0;
    let size = Size::new(
        (cell.width - 2.0).max(LEAST),
        (cell.height - 2.0).max(LEAST),
    );
    let center = cell.center();
    let body = Rectangle::new(
        Point::new(center.x - size.width / 2.0, center.y - size.height / 2.0),
        size,
    );
    Felt::new(body, radius::CONTROL * 0.6, look::lit(under, -0.1))
        .height(-0.3)
        .stitch(look::accent())
        .inset(2.5)
        .seed(hand(&[kind::CURSOR, of[0], of[1]]))
        .piece()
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

/// What a beat of `span` from `t` is called on a ruler, and whether it
/// starts a bar: on the grid its bar's number ("1"), or its bar and beat
/// ("1.2"; a lead-in's beats before the first bar "0.4"); by seconds its
/// seconds ("0.5 s" each half second, "0.1" each tenth).
fn beat_name(span: Span, t: i32) -> (String, bool) {
    let (bar, beat) = (span.bar(), span.beat());
    let first = t.rem_euclid(bar) == 0;
    let word = match (span.time, first) {
        (Time::Grid, true) => (t.div_euclid(bar) + 1).to_string(),
        (Time::Grid, false) => {
            let of = t.rem_euclid(bar) / beat + 1;
            format!("{}.{of}", t.div_euclid(bar) + 1)
        }
        (Time::Secs, true) => format!("{:.1} s", f64::from(t) / MS),
        (Time::Secs, false) => format!("{:.1}", f64::from(t) / MS),
    };
    (word, first)
}

/// The bars' numbers over `columns`, each over its bar's first step, and
/// the other beats' faint where there is room ([`beat_name`]; by seconds
/// the half seconds, the tenths between): written in `frame`, their feet
/// at `y`.
fn bar_numbers(frame: &mut Frame, columns: &Columns, y: f32) {
    let span = columns.span;
    let beat = span.per_beat().max(1);
    let roomy = columns.width() * f32::from(beat) >= 34.0;
    for b in 0..columns.steps().div_ceil(beat) {
        let t = span.at(b * beat);
        let (word, first) = beat_name(span, t);
        let (color, font) = if first {
            (look::dim_ink(), look::font::numbers())
        } else {
            (look::faint_ink(), look::font::body())
        };
        if first || roomy {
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

/// A ruler's ticks over `columns`, their feet at `y`: a step each (where
/// they are a few points apart at least), a beat's longer.
fn ruler(frame: &mut Frame, columns: &Columns, y: f32) {
    let beat = columns.span.per_beat().max(1);
    let steps = columns.width() >= 3.0;
    for step in 0..=columns.steps() {
        let x = columns.x(columns.span.at(step));
        let (tall, ink) = match step.is_multiple_of(beat) {
            true => (5.0, look::dim_ink()),
            false if steps => (2.5, look::faint_ink()),
            false => continue,
        };
        frame.stroke(
            &Path::line(Point::new(x, y - tall), Point::new(x, y)),
            Stroke::default()
                .with_color(look::alpha(ink, 0.6))
                .with_width(1.0),
        );
    }
}
