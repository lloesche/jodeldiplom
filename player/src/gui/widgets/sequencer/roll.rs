//! The piano roll ([`piano_roll`]) for the chosen track: its rows the
//! scale's degrees 1 to 15 (two octaves, the highest at the top), each
//! labelled with its degree and its note in the song's key ("1 · A3"), the
//! tonics' rows tinted; its columns the steps, the beats sunk into its felt
//! as in the overview, a ruler's ticks over them. The notes are clay bars
//! over their steps on their degree's row (several on one step: a chord),
//! the same notes as the overview's row. A press on a cell adds or takes
//! away the note there ([`Reach::Cell`]); a note's end dragged makes it
//! longer or shorter ([`Drag`]).

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Path, Program, Stroke};
use iced::widget::text::Alignment;
use iced::{Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme};

use super::model::{is_tonic, Edit, Moment, Note, Reach, DEGREES};
use super::scale::Scale;
use super::{
    bar_numbers, beats, hand, kind, note_clay, note_hand, ring, ruler, tone, write, Action,
    Columns, Shown, View,
};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{Felt, Piece};

/// The labels' column, in points.
const GUTTER: f32 = 74.0;
/// The bar numbers' strip over the grid.
const HEADER: f32 = 26.0;
/// The room round the grid inside the felt.
const PAD: f32 = 12.0;
/// How far in from a note's end a press takes its end (at most).
const END: f32 = 10.0;

/// Where everything of the roll lies, in one frame: the window's
/// ([`Roll::window`]: where iced laid the widget out, its plates drawn
/// there) or the canvas's own ([`Roll::local`]: its top-left at naught,
/// its words and the pointer in it).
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

/// A note held by its end: track `track`'s note from `step` on `degree`,
/// the length last said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drag {
    /// The track.
    pub track: usize,
    /// The note's first step.
    pub step: u16,
    /// Its degree.
    pub degree: u8,
    /// The length last said (its own when taken).
    pub len: u16,
}

impl Drag {
    /// Its end brought to `len` steps: what to say, none when that is the
    /// length last said.
    pub fn to(&mut self, len: u16) -> Option<Edit> {
        if len == self.len {
            return None;
        }
        self.len = len;
        Some(Edit::Stretch {
            track: self.track,
            step: self.step,
            degree: self.degree,
            len,
        })
    }
}

/// What a press on the roll comes to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Down {
    /// A note's end taken: dragging it.
    Drag(Drag),
    /// Something said at once.
    Say(Action),
}

/// What a press on `hit` comes to in track `track` of `notes`.
pub fn down(hit: Hit, track: usize, notes: &[Note]) -> Down {
    match hit {
        Hit::End { step, degree } => {
            let len = notes
                .iter()
                .find(|n| n.step == step && n.degree == degree)
                .map_or(1, |n| n.len);
            Down::Drag(Drag {
                track,
                step,
                degree,
                len,
            })
        }
        Hit::Cell { step, degree } => Down::Say(Action::Edit(Edit::Toggle {
            track,
            step,
            degree,
            reach: Reach::Cell,
        })),
    }
}

impl Roll {
    /// The roll laid over `bounds` in the window, of a moment `steps`
    /// long.
    pub fn window(bounds: Rectangle, steps: u16) -> Roll {
        Roll {
            bounds,
            steps: steps.max(1),
        }
    }

    /// The roll in its canvas's own frame, `size` large.
    pub fn local(size: Size, steps: u16) -> Roll {
        Roll::window(Rectangle::with_size(size), steps)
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

    /// The steps across the grid.
    pub fn columns(&self) -> Columns {
        Columns::new(self.grid(), self.steps)
    }

    /// One row's height.
    pub fn row_height(&self) -> f32 {
        self.grid().height / f32::from(DEGREES)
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
        let from_top = ((y - self.grid().y) / self.row_height()).floor();
        (0.0..f32::from(DEGREES))
            .contains(&from_top)
            .then(|| DEGREES - from_top as u8)
    }

    /// The cell of `step` on `degree`'s row.
    pub fn cell(&self, step: u16, degree: u8) -> Rectangle {
        let (row, c) = (self.row(degree), self.columns());
        Rectangle::new(
            Point::new(c.x(step), row.y),
            Size::new(c.width(), row.height),
        )
    }

    /// Where `note` is drawn: a bar over its steps on its degree's row.
    pub fn note(&self, note: &Note) -> Rectangle {
        let row = self.row(note.degree);
        let (x, width) = self.columns().bar(note.step, note.len);
        let gap = (row.height * 0.14).clamp(1.5, 4.0);
        Rectangle::new(
            Point::new(x, row.y + gap / 2.0),
            Size::new(width, row.height - gap),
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
            step: self.columns().at(at.x)?,
            degree: self.degree_at(at.y)?,
        })
    }

    /// The length a note from `step` takes with its end dragged to `x`:
    /// to the step boundary nearest, one step at least, to the end at most.
    pub fn len_to(&self, step: u16, x: f32) -> u16 {
        let step = step.min(self.steps - 1);
        self.columns()
            .edge_near(x)
            .saturating_sub(step)
            .clamp(1, self.steps - step)
    }
}

/// The piano roll of `moment`'s track `track` in `scale`, as `view` has
/// it; what is pressed is said as `on_action` makes it of an [`Action`].
pub fn piano_roll<'a, Message: 'a>(
    moment: &'a Moment,
    track: usize,
    scale: Scale,
    view: View<'a>,
    on_action: impl Fn(Action) -> Message + 'a,
) -> Element<'a, Message> {
    let words = Canvas::new(Sheet {
        moment,
        track,
        scale,
        view,
        on_action: Box::new(on_action),
    })
    .width(Fill)
    .height(Fill);
    let recipe = move |bounds: Rectangle, cursor: Cursor| {
        pieces(
            &Roll::window(bounds, moment.steps),
            moment,
            track,
            &view,
            cursor,
        )
    };
    plated(words, recipe).width(Fill).height(Fill).into()
}

/// The roll's felt and clay over `roll` (the window's frame), the pointer
/// at `cursor`.
pub fn pieces(
    roll: &Roll,
    moment: &Moment,
    track: usize,
    view: &View,
    cursor: Cursor,
) -> Vec<Piece> {
    let ground = look::panel();
    let mut pieces = vec![Felt::new(roll.bounds, radius::PANEL, ground)
        .height(0.9)
        .stitch(look::stitch())
        .piece()];
    pieces.extend(beats(&roll.columns(), ground, [kind::ROLL, 0]));
    let tint = look::alpha(look::tint(look::accent(), ground, 0.35), 0.32);
    for degree in (1..=DEGREES).filter(|&d| is_tonic(d)) {
        let row = roll.row(degree);
        let strip = Rectangle::new(
            Point::new(row.x - 4.0, row.y + 1.0),
            Size::new(row.width + 8.0, row.height - 2.0),
        );
        pieces.push(
            Felt::new(strip, radius::CONTROL * 0.6, tint)
                .height(0.1)
                .seed(hand(&[kind::TONIC, u32::from(degree)]))
                .piece(),
        );
    }
    let Some(t) = moment.tracks.get(track) else {
        return pieces;
    };
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    let focus = view.focus.filter(|f| f.track == track);
    for note in &t.notes {
        let body = roll.note(note);
        let shown = Shown {
            hovered: over(body),
            focused: focus.is_some_and(|f| note.covers(f.step) && note.degree == f.degree),
            bead: false,
        };
        let hand = note_hand(track, note.step, note.degree);
        pieces.push(note_clay(
            body,
            radius::CONTROL * 0.7,
            tone(track),
            note.velocity,
            hand,
            shown,
        ));
    }
    pieces
}

/// The roll's words, its rows' lines and its cursor, and what a press on
/// it says.
struct Sheet<'a, Message> {
    moment: &'a Moment,
    track: usize,
    scale: Scale,
    view: View<'a>,
    on_action: Box<dyn Fn(Action) -> Message + 'a>,
}

/// What the roll keeps between events: a note held by its end.
#[derive(Default)]
pub struct Held {
    drag: Option<Drag>,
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
        let roll = Roll::local(bounds.size(), self.moment.steps);
        let say = |action| Some(canvas::Action::publish((self.on_action)(action)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let hit = roll.hit(cursor.position_in(bounds)?, self.notes())?;
                match down(hit, self.track, self.notes()) {
                    Down::Drag(drag) => {
                        held.drag = Some(drag);
                        Some(canvas::Action::capture())
                    }
                    Down::Say(action) => say(action),
                }
            }
            mouse::Event::CursorMoved { .. } => {
                let drag = held.drag.as_mut()?;
                let x = cursor.position()?.x - bounds.x;
                match drag.to(roll.len_to(drag.step, x)) {
                    Some(edit) => say(Action::Edit(edit)),
                    None => Some(canvas::Action::capture()),
                }
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                held.drag = None;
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
        let roll = Roll::local(bounds.size(), self.moment.steps);
        let (grid, columns) = (roll.grid(), roll.columns());
        bar_numbers(&mut frame, &columns, HEADER - 6.0);
        // The words lie over the notes, so no line runs down through them:
        // the steps are ticks over the grid.
        ruler(&mut frame, &columns, grid.y - 1.0);
        let faint = look::alpha(look::thread(), 0.55);
        let label = (size::CAPTION + (roll.row_height() - 20.0).clamp(0.0, 1.0)).min(size::LABEL);
        for degree in 1..=DEGREES {
            let row = roll.row(degree);
            let tonic = is_tonic(degree);
            let (ink, font) = if tonic {
                (look::ink(), look::font::numbers())
            } else {
                (look::dim_ink(), look::font::label())
            };
            write(
                &mut frame,
                self.scale.label(degree),
                Point::new(GUTTER - 10.0, row.center_y()),
                ink,
                (label, font),
                (Alignment::Right, Vertical::Center),
            );
            if degree > 1 && !tonic && !is_tonic(degree - 1) {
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
        if held.drag.is_some() {
            return mouse::Interaction::ResizingHorizontally;
        }
        let roll = Roll::local(bounds.size(), self.moment.steps);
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
