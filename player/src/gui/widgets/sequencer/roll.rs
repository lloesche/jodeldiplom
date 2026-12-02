//! The piano roll ([`piano_roll`]) for the chosen track: its rows the
//! scale's degrees 1 to 15 (two octaves, the highest at the top), each
//! labelled with its degree and its note in the song's key ("1 · A3"), the
//! tonics' rows tinted; its columns the steps, the beats sunk into its felt
//! as in the overview. The notes are clay bars over their steps on their
//! degree's row (several on one step: a chord), the same notes as the
//! overview's row. A press on a cell adds or takes away a note there
//! ([`Edit::Toggle`]); a note's end dragged makes it longer or shorter
//! ([`Edit::Stretch`]).

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Path, Program, Stroke};
use iced::widget::text::Alignment;
use iced::{Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme};

use super::model::{Edit, Moment, Note, DEGREES};
use super::scale::Scale;
use super::{bar_numbers, beats, played, ring, tone, write, View};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{Clay, Felt, Piece};

/// The labels' column, in points.
const GUTTER: f32 = 74.0;
/// The bar numbers' strip over the grid.
const HEADER: f32 = 26.0;
/// The room round the grid inside the felt.
const PAD: f32 = 12.0;
/// How far in from a note's end a press takes its end (at most).
const END: f32 = 10.0;

/// Where everything of the roll lies over `bounds`, `steps` long.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roll {
    bounds: Rectangle,
    steps: u16,
}

/// What a point of the roll is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// A note's end: the note on `step` (its first) on `degree`.
    End {
        /// Its first step.
        step: u16,
        /// Its degree.
        degree: u8,
    },
    /// A cell: a step on a degree's row.
    Cell {
        /// The step.
        step: u16,
        /// The degree.
        degree: u8,
    },
}

impl Roll {
    /// The roll over `bounds`, of a moment `steps` long.
    pub fn new(bounds: Rectangle, steps: u16) -> Roll {
        Roll {
            bounds,
            steps: steps.max(1),
        }
    }

    /// The steps' grid: the rows and the columns.
    pub fn grid(&self) -> Rectangle {
        let b = self.bounds;
        Rectangle::new(
            Point::new(b.x + GUTTER, b.y + HEADER),
            Size::new(
                (b.width - GUTTER - PAD).max(1.0),
                (b.height - HEADER - PAD).max(1.0),
            ),
        )
    }

    /// One row's height.
    pub fn row_height(&self) -> f32 {
        self.grid().height / f32::from(DEGREES)
    }

    /// One step's width.
    pub fn step_width(&self) -> f32 {
        self.grid().width / f32::from(self.steps)
    }

    /// Degree `degree`'s row (degree 1 at the bottom).
    pub fn row(&self, degree: u8) -> Rectangle {
        let g = self.grid();
        let h = self.row_height();
        let from_top = f32::from(DEGREES - degree.clamp(1, DEGREES));
        Rectangle::new(Point::new(g.x, g.y + from_top * h), Size::new(g.width, h))
    }

    /// The degree whose row `y` is on, if any.
    pub fn degree_at(&self, y: f32) -> Option<u8> {
        let g = self.grid();
        let from_top = ((y - g.y) / self.row_height()).floor();
        (0.0..f32::from(DEGREES))
            .contains(&from_top)
            .then(|| DEGREES - from_top as u8)
    }

    /// The step `x` is on, if any.
    pub fn step_at(&self, x: f32) -> Option<u16> {
        let step = ((x - self.grid().x) / self.step_width()).floor();
        (0.0..f32::from(self.steps))
            .contains(&step)
            .then_some(step as u16)
    }

    /// The cell of `step` on `degree`'s row.
    pub fn cell(&self, step: u16, degree: u8) -> Rectangle {
        let row = self.row(degree);
        let w = self.step_width();
        Rectangle::new(
            Point::new(row.x + f32::from(step) * w, row.y),
            Size::new(w, row.height),
        )
    }

    /// Where `note` is drawn: a bar over its steps on its degree's row.
    pub fn note(&self, note: &Note) -> Rectangle {
        let cell = self.cell(note.step, note.degree);
        let w = self.step_width();
        let (gx, gy) = (
            (w * 0.12).clamp(1.0, 2.5),
            (cell.height * 0.14).clamp(1.5, 4.0),
        );
        Rectangle::new(
            Point::new(cell.x + gx / 2.0, cell.y + gy / 2.0),
            Size::new(f32::from(note.len) * w - gx, cell.height - gy),
        )
    }

    /// Where a note's end is taken: its last few points and a little past.
    fn end(&self, note: &Note) -> Rectangle {
        let body = self.note(note);
        let reach = END.min(body.width * 0.4);
        Rectangle::new(
            Point::new(body.x + body.width - reach, body.y),
            Size::new(reach + 3.0, body.height),
        )
    }

    /// What `at` is on among `notes`, if anything: a note's end first.
    pub fn hit(&self, at: Point, notes: &[Note]) -> Option<Hit> {
        if let Some(n) = notes.iter().rev().find(|n| self.end(n).contains(at)) {
            return Some(Hit::End {
                step: n.step,
                degree: n.degree,
            });
        }
        Some(Hit::Cell {
            step: self.step_at(at.x)?,
            degree: self.degree_at(at.y)?,
        })
    }

    /// The length a note from `step` takes with its end dragged to `x`:
    /// to the step boundary nearest, one step at least.
    pub fn len_to(&self, step: u16, x: f32) -> u16 {
        let end = ((x - self.grid().x) / self.step_width()).round();
        (end - f32::from(step)).clamp(1.0, f32::from(self.steps - step.min(self.steps - 1))) as u16
    }
}

/// The piano roll of `moment`'s track `track` in `scale`, as `view` has
/// it; what is pressed is said as `on_edit` makes it of an [`Edit`].
pub fn piano_roll<'a, Message: 'a>(
    moment: &'a Moment,
    track: usize,
    scale: Scale,
    view: View,
    on_edit: impl Fn(Edit) -> Message + 'a,
) -> Element<'a, Message> {
    let words = Canvas::new(Sheet {
        moment,
        track,
        scale,
        view,
        on_edit: Box::new(on_edit),
    })
    .width(Fill)
    .height(Fill);
    let recipe = move |bounds: Rectangle, cursor: Cursor| {
        pieces(
            &Roll::new(bounds, moment.steps),
            moment,
            track,
            view,
            cursor,
        )
    };
    plated(words, recipe).width(Fill).height(Fill).into()
}

/// The roll's felt and clay over `roll`, the pointer at `cursor`.
pub fn pieces(
    roll: &Roll,
    moment: &Moment,
    track: usize,
    view: View,
    cursor: Cursor,
) -> Vec<Piece> {
    let ground = look::panel();
    let mut pieces = vec![Felt::new(roll.bounds, radius::PANEL, ground)
        .height(0.9)
        .stitch(look::stitch())
        .piece()];
    let grid = roll.grid();
    pieces.extend(beats(grid, moment.steps, ground, 3));
    for degree in (1..=DEGREES).filter(|&d| Scale::tonic(d)) {
        let row = roll.row(degree);
        let strip = Rectangle::new(
            Point::new(row.x - 4.0, row.y + 1.0),
            Size::new(row.width + 8.0, row.height - 2.0),
        );
        let tint = look::alpha(look::tint(look::accent(), ground, 0.35), 0.32);
        pieces.push(
            Felt::new(strip, radius::CONTROL * 0.6, tint)
                .height(0.1)
                .salt(u32::from(degree))
                .piece(),
        );
    }
    let Some(t) = moment.tracks.get(track) else {
        return pieces;
    };
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    let focus = view.focus.filter(|f| f.track == track);
    let tone = tone(track);
    for (k, note) in t.notes.iter().enumerate() {
        let body = roll.note(note);
        let on = focus.is_some_and(|f| note.covers(f.step) && note.degree == f.degree);
        let mut clay = Clay::new(body, radius::CONTROL * 0.7, played(tone, note.velocity))
            .height(0.6)
            .hover(if over(body) { 1.0 } else { 0.0 })
            .salt(k as u32 * 5 + 11);
        if on {
            clay = clay.glow(look::glow(0.9)).height(1.0);
        }
        pieces.push(clay.piece());
    }
    pieces
}

/// The roll's words, its rows' lines and its cursor, and what a press on
/// it says.
struct Sheet<'a, Message> {
    moment: &'a Moment,
    track: usize,
    scale: Scale,
    view: View,
    on_edit: Box<dyn Fn(Edit) -> Message + 'a>,
}

/// What the roll keeps between events: a note's end being dragged.
#[derive(Default)]
pub struct Held {
    /// The note held by its end: its first step and its degree, and the
    /// length last said.
    end: Option<(u16, u8, u16)>,
}

impl<Message> Sheet<'_, Message> {
    /// The track's notes (none if it is gone).
    fn notes(&self) -> &[Note] {
        self.moment.tracks.get(self.track).map_or(&[], |t| &t.notes)
    }
}

impl<Message> Program<Message> for Sheet<'_, Message> {
    type State = Held;

    fn update(
        &self,
        held: &mut Held,
        event: &Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<canvas::Action<Message>> {
        let Event::Mouse(event) = event else {
            return None;
        };
        let roll = Roll::new(Rectangle::with_size(bounds.size()), self.moment.steps);
        let track = self.track;
        let say = |edit| Some(canvas::Action::publish((self.on_edit)(edit)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                match roll.hit(at, self.notes())? {
                    Hit::End { step, degree } => {
                        let len = self
                            .notes()
                            .iter()
                            .find(|n| n.step == step && n.degree == degree)
                            .map_or(1, |n| n.len);
                        held.end = Some((step, degree, len));
                        Some(canvas::Action::capture())
                    }
                    Hit::Cell { step, degree } => say(Edit::Toggle {
                        track,
                        step,
                        degree: Some(degree),
                    }),
                }
            }
            mouse::Event::CursorMoved { .. } => {
                let (step, degree, said) = held.end?;
                let x = cursor.position()?.x - bounds.x;
                let len = roll.len_to(step, x);
                if len == said {
                    return Some(canvas::Action::capture());
                }
                held.end = Some((step, degree, len));
                say(Edit::Stretch {
                    track,
                    step,
                    degree,
                    len,
                })
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                held.end = None;
                None
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        _held: &Held,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let roll = Roll::new(Rectangle::with_size(bounds.size()), self.moment.steps);
        let grid = roll.grid();
        bar_numbers(&mut frame, grid, self.moment.steps, HEADER - 6.0);
        // A ruler's ticks over the grid: a step each, a beat's longer (the
        // words lie over the notes, so no line runs through them).
        for step in 0..=self.moment.steps {
            let x = grid.x + f32::from(step) * roll.step_width();
            let long = step % super::model::STEPS_PER_BEAT == 0;
            let (top, ink) = if long {
                (5.0, look::dim_ink())
            } else {
                (2.5, look::faint_ink())
            };
            frame.stroke(
                &Path::line(
                    Point::new(x, grid.y - 1.0 - top),
                    Point::new(x, grid.y - 1.0),
                ),
                Stroke::default()
                    .with_color(look::alpha(ink, 0.6))
                    .with_width(1.0),
            );
        }
        let faint = look::alpha(look::thread(), 0.55);
        let label = (size::CAPTION + (roll.row_height() - 20.0).clamp(0.0, 1.0)).min(size::LABEL);
        for degree in 1..=DEGREES {
            let row = roll.row(degree);
            let tonic = Scale::tonic(degree);
            write(
                &mut frame,
                self.scale.label(degree),
                Point::new(GUTTER - 10.0, row.center_y()),
                if tonic { look::ink() } else { look::dim_ink() },
                (
                    label,
                    if tonic {
                        look::font::numbers()
                    } else {
                        look::font::label()
                    },
                ),
                (Alignment::Right, Vertical::Center),
            );
            if degree > 1 && !Scale::tonic(degree) && !Scale::tonic(degree - 1) {
                let y = row.y + row.height;
                frame.stroke(
                    &Path::line(Point::new(grid.x, y), Point::new(grid.x + grid.width, y)),
                    Stroke::default().with_color(faint).with_width(1.0),
                );
            }
        }
        if let Some(f) = self.view.focus {
            if f.track == self.track && f.step < self.moment.steps {
                ring(&mut frame, roll.cell(f.step, f.degree));
            }
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        held: &Held,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> mouse::Interaction {
        if held.end.is_some() {
            return mouse::Interaction::ResizingHorizontally;
        }
        let roll = Roll::new(Rectangle::with_size(bounds.size()), self.moment.steps);
        match cursor
            .position_in(bounds)
            .and_then(|at| roll.hit(at, self.notes()))
        {
            Some(Hit::End { .. }) => mouse::Interaction::ResizingHorizontally,
            Some(Hit::Cell { .. }) => mouse::Interaction::Pointer,
            None => mouse::Interaction::default(),
        }
    }
}
