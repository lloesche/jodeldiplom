//! The piano roll ([`piano_roll`]) for the chosen track of notes: its
//! rows its scale's degrees (the highest at the top), each labelled with
//! its degree and its note in the song's key ("1 · A3", [`Rows`]), the
//! tonics' rows tinted; a drum's track one row. Its columns the steps (as
//! fine as the notes need), the beats sunk into its felt as in the
//! overview, a ruler's ticks over them. The notes are clay bars over their
//! steps on their rows (a range over all its rows; one played as its patch
//! holds it a short pill; two on one pitch at once, at tiers apart, each
//! half its row), a note's chip (the tiers it plays at, some of its
//! track's) its LEDs at its start. A press on an empty cell adds a note
//! there ([`Reach::Cell`]), on a note puts the keys' cursor on it (never
//! taking it away: the `delete` key does). Dragged ([`Grip`]), a note's
//! body moves it over the steps and rows ([`Move`]: where the check
//! refuses it, it stays where it last fitted); its end makes it longer or
//! shorter ([`Drag`]; back to its start, it is played as its patch holds
//! it again), both on the grid's steps. A press that stays (under
//! [`SLOP`]) changes nothing.

use std::rc::Rc;

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Path, Program, Stroke};
use iced::widget::text::Alignment;
use iced::{Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme};

use super::scale::Rows;
use super::{
    bar_numbers, beats, hand, kind, note_clay, note_hand, ring, ruler, tier_color, tiers, tone,
    write, Action, Columns, Focus, On, Shown, View,
};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{self, Felt, Piece};
use crate::moment::edit::{Edit, NoteOp, Reach, Row, TrackOp};
use crate::moment::{Moment, Note, Notes};

/// The labels' column, in points.
const GUTTER: f32 = 74.0;
/// The bar numbers' strip over the grid.
const HEADER: f32 = 26.0;
/// The room round the grid inside the felt.
const PAD: f32 = 12.0;
/// How far in from a note's end a press takes its end (at most).
const END: f32 = 8.0;
/// A chip's LED's side.
const CHIP: f32 = 5.0;
/// How far a chosen note's glow keeps inside the grid, in points.
const GLOW: f32 = 7.0;
/// How far the pointer goes, in points, before a press on a note's end
/// drags it: a press that stays changes nothing.
const SLOP: f32 = 4.0;

/// Where everything of the roll lies, in one frame: the window's
/// ([`Roll::window`]: where iced laid the widget out, its plates drawn
/// there) or the canvas's own ([`Roll::local`]: its top-left at naught,
/// its words and the pointer in it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roll {
    bounds: Rectangle,
    span: super::Span,
    rows: Rows,
    /// The track's start from the hit, ticks.
    start: i32,
}

/// What a point of the roll is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// A note's end: the note at that place.
    End(usize),
    /// A note's body.
    Note(usize),
    /// A cell: a step (its tick from the hit) on a row.
    Cell {
        /// The tick.
        tick: i32,
        /// The row.
        row: Row,
    },
}

/// A note held by its end: track `track`'s note at `note`, from `tick`,
/// the length last said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drag {
    /// The track.
    pub track: usize,
    /// The note.
    pub note: usize,
    /// Its tick from the hit.
    pub tick: i32,
    /// The length last said (its own when taken; none: as its patch
    /// holds it).
    pub len: Option<i32>,
}

impl Drag {
    /// Its end brought to `len` ticks (none: as its patch holds it): the
    /// edit to say, none when that is the length last said.
    pub fn to(&mut self, len: Option<i32>) -> Option<Action> {
        if len == self.len {
            return None;
        }
        self.len = len;
        let edit = Edit::note(self.track, self.note, NoteOp::Stretch(len));
        Some(Action::Edit(edit))
    }
}

/// A note held by its body: track `track`'s note as last said (found
/// again by what it is: its place changes as the notes are put back in
/// time order), taken at `tick` on its (lowest) row `row`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    /// The track.
    pub track: usize,
    /// The note as last said.
    pub note: Note,
    /// Its tick from the hit when taken.
    pub tick: i32,
    /// Its row when taken.
    pub row: Row,
}

impl Move {
    /// It put `steps` steps and `up` rows up from where it was taken
    /// (within `span`'s steps and `rows`), in `moment`: the press to say;
    /// none where it is there already, where the check refuses it (it
    /// stays where it last fitted), or where `moment` has it not as last
    /// said (yet).
    pub fn to(
        &mut self,
        moment: &Moment,
        (rows, span): (Rows, super::Span),
        (steps, up): (i32, i32),
    ) -> Option<Action> {
        let t = moment.tracks().get(self.track)?.grid()?;
        let k = t.notes.iter().position(|n| *n == self.note)?;
        let last = span.tick(span.steps() - 1);
        let tick = (self.tick + steps * span.res).clamp(span.from, last);
        let row = match self.row {
            Row::Drum => Row::Drum,
            Row::Degree(_) => rows.at((rows.place(self.row) + up).clamp(0, rows.count() - 1)),
        };
        let step = tick - t.start();
        if (step, row) == (self.note.step, Row::of(&self.note)) {
            return None;
        }
        let next = self.note.moved_to(step, row).ok()?;
        let edit = Edit::note(self.track, k, NoteOp::Move { step, row });
        moment.applied(&edit).ok()?;
        self.note = next;
        Some(Action::Press {
            focus: Focus {
                track: self.track,
                tick,
                row,
            },
            on: On::Roll,
            edit: Some(edit),
        })
    }
}

/// What a press takes hold of: a note's end, or its body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grip {
    /// Its end: dragged, it is held longer or shorter.
    End(Drag),
    /// Its body: dragged, it moves.
    Body(Move),
}

/// What a press on the roll comes to.
#[derive(Clone, Debug, PartialEq)]
pub enum Down {
    /// A note's end taken: nothing said until it is dragged.
    End(Drag),
    /// A note chosen (`press`: the cursor there, never taking it away)
    /// and taken by its body.
    Note {
        /// The cursor put on it.
        press: Action,
        /// Its body held.
        grip: Move,
    },
    /// A cell pressed: a note added there.
    Cell(Action),
}

impl Down {
    /// What it takes hold of.
    pub fn grip(&self) -> Option<Grip> {
        match self {
            Down::End(drag) => Some(Grip::End(*drag)),
            Down::Note { grip, .. } => Some(Grip::Body(*grip)),
            Down::Cell(_) => None,
        }
    }

    /// What it says at once.
    pub fn say(self) -> Option<Action> {
        match self {
            Down::End(_) => None,
            Down::Note { press, .. } | Down::Cell(press) => Some(press),
        }
    }
}

/// What a press on `hit` comes to in track `track` (its notes `t`), the
/// cursor at `focus`, the steps `res` ticks: on a note's end it takes
/// the end; on a note the cursor goes there (never taking it away: the
/// `delete` key does) and it takes the note; on a cell it adds one.
pub fn down(hit: Hit, track: usize, t: &Notes, focus: Option<Focus>, res: i32) -> Down {
    match hit {
        Hit::End(note) => {
            let n = &t.notes[note];
            Down::End(Drag {
                track,
                note,
                tick: t.start() + n.step,
                len: Notes::held(n),
            })
        }
        Hit::Note(k) => {
            let n = t.notes[k];
            let tick = t.start() + n.step;
            // The cursor keeps the row it is on where the note holds it (a
            // range's other rows); the move goes from the note's lowest.
            let row = focus
                .filter(|f| f.track == track && f.row.holds(&n))
                .map_or(Row::of(&n), |f| f.row);
            Down::Note {
                press: Action::Press {
                    focus: Focus { track, tick, row },
                    on: On::Roll,
                    edit: None,
                },
                grip: Move {
                    track,
                    note: n,
                    tick,
                    row: Row::of(&n),
                },
            }
        }
        Hit::Cell { tick, row } => Down::Cell(Action::Press {
            focus: Focus { track, tick, row },
            on: On::Roll,
            edit: Some(Edit::track(
                track,
                TrackOp::Toggle {
                    step: tick - t.start(),
                    width: res,
                    row,
                    reach: Reach::Cell,
                },
            )),
        }),
    }
}

impl Roll {
    /// The roll of track `t` laid over `bounds` in the window, over `span`,
    /// its rows spelled in `view`'s key.
    pub fn window(bounds: Rectangle, t: &Notes, view: &View) -> Roll {
        Roll {
            bounds,
            span: view.span,
            rows: Rows::of(t, view.key),
            start: t.start(),
        }
    }

    /// The roll in its canvas's own frame, `size` large.
    pub fn local(size: Size, t: &Notes, view: &View) -> Roll {
        Roll::window(Rectangle::with_size(size), t, view)
    }

    /// Its rows.
    pub fn rows(&self) -> Rows {
        self.rows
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
        Columns::new(self.grid(), self.span)
    }

    /// One row's height.
    pub fn row_height(&self) -> f32 {
        self.grid().height / self.rows.count() as f32
    }

    /// Row `row`'s band (the lowest at the bottom).
    pub fn row(&self, row: Row) -> Rectangle {
        let g = self.grid();
        let h = self.row_height();
        let from_top = (self.rows.count() - 1 - self.rows.place(row)) as f32;
        Rectangle::new(Point::new(g.x, g.y + from_top * h), Size::new(g.width, h))
    }

    /// The row `y` is on, if any.
    pub fn row_at(&self, y: f32) -> Option<Row> {
        let from_top = ((y - self.grid().y) / self.row_height()).floor();
        let n = self.rows.count();
        (0.0..n as f32)
            .contains(&from_top)
            .then(|| self.rows.at(n - 1 - from_top as i32))
    }

    /// The cell of the step at `tick` on `row`.
    pub fn cell(&self, tick: i32, row: Row) -> Rectangle {
        let (band, c) = (self.row(row), self.columns());
        Rectangle::new(
            Point::new(c.x(tick), band.y),
            Size::new(c.width(), band.height),
        )
    }

    /// Where note `k` of `t` is drawn: a bar over its steps on its rows (a
    /// range over all of them), the `lane`-th of `lanes` of its row's
    /// height (notes on its pitch at once, at tiers apart).
    pub fn note(&self, t: &Notes, k: usize) -> Rectangle {
        let n = &t.notes[k];
        let (lane, lanes) = lane(t, k);
        let (low, high) = n.degree.map_or((Row::Drum, Row::Drum), |d| {
            let (a, b) = d.span();
            (Row::Degree(a), Row::Degree(b))
        });
        let band = self.row(high).union(&self.row(low));
        let gap = (self.row_height() * 0.14).clamp(1.5, 4.0);
        let h = (band.height - gap) / lanes as f32;
        let (x, width) = self.columns().bar(self.start + n.step, Notes::held(n));
        Rectangle::new(
            Point::new(x, band.y + gap / 2.0 + lane as f32 * h),
            Size::new(width, h - if lanes > 1 { 1.0 } else { 0.0 }),
        )
    }

    /// Where a note's end is taken: its last few points and a little past.
    fn end(&self, t: &Notes, k: usize) -> Rectangle {
        let body = self.note(t, k);
        let reach = END.min(body.width * 0.4);
        Rectangle::new(
            Point::new(body.x + body.width - reach, body.y),
            Size::new(reach + 3.0, body.height),
        )
    }

    /// What `at` is on among `t`'s notes, if anything: a note's end first,
    /// then a note, then a cell.
    pub fn hit(&self, at: Point, t: &Notes) -> Option<Hit> {
        let notes = 0..t.notes.len();
        if let Some(k) = notes.clone().rev().find(|&k| self.end(t, k).contains(at)) {
            return Some(Hit::End(k));
        }
        if let Some(k) = notes.rev().find(|&k| self.note(t, k).contains(at)) {
            return Some(Hit::Note(k));
        }
        Some(Hit::Cell {
            tick: self.columns().at(at.x)?,
            row: self.row_at(at.y)?,
        })
    }

    /// The length a note from `tick` takes with its end dragged to `x`:
    /// to the step boundary nearest (the grid's steps, as fine as the
    /// moment's notes need), to the end at most; back to its start (under
    /// a step) none, as its patch holds it.
    pub fn len_to(&self, tick: i32, x: f32) -> Option<i32> {
        let res = self.span.res;
        let len = self.columns().edge_near(x) - tick;
        (len >= res).then(|| len.min((self.span.to - tick).max(res)))
    }
}

/// `r` kept at least `room` points inside `grid` up and down (a few
/// points high at least).
fn within(r: Rectangle, grid: Rectangle, room: f32) -> Rectangle {
    let top = r.y.max(grid.y + room);
    let bottom = (r.y + r.height).min(grid.y + grid.height - room);
    let height = (bottom - top).max(4.0_f32.min(r.height));
    let top = top.min(r.y + r.height - height);
    Rectangle::new(Point::new(r.x, top), Size::new(r.width, height))
}

/// Note `k`'s lane among `t`'s notes on its pitch sounding with it (at
/// tiers apart), and how many there are.
fn lane(t: &Notes, k: usize) -> (usize, usize) {
    let n = &t.notes[k];
    let end = |n: &Note| n.step + Notes::held(n).unwrap_or(1).max(1);
    let with: Vec<usize> = (0..t.notes.len())
        .filter(|&j| {
            let m = &t.notes[j];
            m.degree == n.degree && m.detune == n.detune && m.step < end(n) && n.step < end(m)
        })
        .collect();
    let lane = with.iter().position(|&j| j == k).unwrap_or(0);
    (lane, with.len().max(1))
}

/// The piano roll of `moment`'s track `track` (a track of notes on the
/// grid; else nothing), as `view` has it; what is pressed is said as
/// `on_action` makes it of an [`Action`].
pub fn piano_roll<'a, Message: 'a>(
    moment: Rc<Moment>,
    track: usize,
    view: View,
    on_action: impl Fn(Action) -> Message + 'a,
) -> Element<'a, Message> {
    let words = Canvas::new(Sheet {
        moment: Rc::clone(&moment),
        track,
        view,
        on_action: Box::new(on_action),
    })
    .width(Fill)
    .height(Fill);
    let recipe = move |bounds: Rectangle, cursor: Cursor| match notes(&moment, track) {
        Some(t) => pieces(&Roll::window(bounds, t, &view), t, track, &view, cursor),
        None => Vec::new(),
    };
    plated(words, recipe).width(Fill).height(Fill).into()
}

/// `moment`'s track `track`'s notes, if it is a track of notes on the grid.
fn notes(moment: &Moment, track: usize) -> Option<&Notes> {
    moment.tracks().get(track)?.grid()
}

/// The roll's felt and clay over `roll` (the window's frame) for track
/// `track` (its notes `t`), the pointer at `cursor`.
pub fn pieces(roll: &Roll, t: &Notes, track: usize, view: &View, cursor: Cursor) -> Vec<Piece> {
    let ground = look::panel();
    let mut pieces = vec![Felt::new(roll.bounds, radius::PANEL, ground)
        .height(0.9)
        .stitch(look::stitch())
        .piece()];
    pieces.extend(beats(&roll.columns(), ground, [kind::ROLL, 0]));
    let tint = look::alpha(look::tint(look::accent(), ground, 0.35), 0.32);
    for row in roll.rows.all().into_iter().filter(|&r| roll.rows.tonic(r)) {
        let band = roll.row(row);
        let strip = Rectangle::new(
            Point::new(band.x - 4.0, band.y + 1.0),
            Size::new(band.width + 8.0, band.height - 2.0),
        );
        let r = match row {
            Row::Degree(d) => d as u32,
            Row::Drum => 0,
        };
        pieces.push(
            Felt::new(strip, radius::CONTROL * 0.6, tint)
                .height(0.1)
                .seed(hand(&[kind::TONIC, r]))
                .piece(),
        );
    }
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    let focus = view.cursor(On::Roll).filter(|f| f.track == track);
    let focused = focus.and_then(|f| f.note(t, On::Roll, view.span.res));
    for (k, note) in t.notes.iter().enumerate() {
        let body = roll.note(t, k);
        let shown = Shown {
            hovered: over(body),
            focused: focused == Some(k),
            bead: false,
        };
        // Its glow kept inside the grid (a drum's row is the grid's height).
        let body = if shown.focused {
            within(body, roll.grid(), GLOW)
        } else {
            body
        };
        let by = note_hand(track, t.start() + note.step, Row::of(note));
        let r = (radius::CONTROL * 0.7)
            .min(body.height / 2.0)
            .min(body.width / 2.0);
        pieces.push(note_clay(body, r, tone(track), note.vel, by, shown));
        // Its chip: an LED a tier it plays at, at its start.
        if let Some(chip) = note.tiers {
            let lit: Vec<_> = tiers().filter(|&x| chip.has(x)).collect();
            for (i, tier) in lit.into_iter().enumerate() {
                let at = Rectangle::new(
                    Point::new(body.x + 2.0 + i as f32 * (CHIP + 1.5), body.y + 2.0),
                    Size::new(CHIP, CHIP),
                );
                if at.x + CHIP <= body.x + body.width.max(CHIP * 3.0) {
                    let salt = hand(&[kind::CHIP, track as u32, k as u32, i as u32]);
                    pieces.push(plate::led(at, tier_color(view.theme, tier), 1.0, salt));
                }
            }
        }
    }
    pieces
}

/// The roll's words, its rows' lines and its cursor, and what a press on
/// it says.
struct Sheet<'a, Message> {
    moment: Rc<Moment>,
    track: usize,
    view: View,
    on_action: Box<dyn Fn(Action) -> Message + 'a>,
}

/// What the roll keeps between events: what a press took hold of, where
/// (in the canvas's frame) and whether the pointer has gone far enough
/// from there to drag it ([`SLOP`]: a press that stays changes nothing).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Held {
    grip: Option<Grip>,
    from: Point,
    moving: bool,
}

impl Held {
    /// What a press at `at` takes hold of (nothing: what was held before
    /// is let go of).
    pub fn pressed(grip: Option<Grip>, at: Point) -> Held {
        Held {
            grip,
            from: at,
            moving: false,
        }
    }

    /// What it holds.
    pub fn grip(&self) -> Option<&Grip> {
        self.grip.as_ref()
    }

    /// The pointer moved to `at` over `roll`, its notes `moment`'s: what
    /// to say (none: nothing held, the pointer still near where it was
    /// pressed, or nothing changed).
    pub fn moved(&mut self, roll: &Roll, moment: &Moment, at: Point) -> Option<Action> {
        let grip = self.grip.as_mut()?;
        self.moving |= at.distance(self.from) >= SLOP;
        if !self.moving {
            return None;
        }
        match grip {
            Grip::End(drag) => drag.to(roll.len_to(drag.tick, at.x)),
            Grip::Body(m) => {
                let steps = ((at.x - self.from.x) / roll.columns().width()).round() as i32;
                let up = ((self.from.y - at.y) / roll.row_height()).round() as i32;
                m.to(moment, (roll.rows, roll.span), (steps, up))
            }
        }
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
        let t = notes(&self.moment, self.track)?;
        let roll = Roll::local(bounds.size(), t, &self.view);
        let say = |action| Some(canvas::Action::publish((self.on_action)(action)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                // Whatever was held is let go of, off the grid too.
                *held = Held::default();
                let hit = roll.hit(at, t)?;
                let focus = self.view.focus;
                let down = down(hit, self.track, t, focus, self.view.span.res);
                *held = Held::pressed(down.grip(), at);
                match down.say() {
                    Some(action) => say(action),
                    None => Some(canvas::Action::capture()),
                }
            }
            mouse::Event::CursorMoved { .. } => {
                held.grip()?;
                let p = cursor.position()?;
                let at = Point::new(p.x - bounds.x, p.y - bounds.y);
                match held.moved(&roll, &self.moment, at) {
                    Some(action) => say(action),
                    None => Some(canvas::Action::capture()),
                }
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                *held = Held::default();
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
        let Some(t) = notes(&self.moment, self.track) else {
            return vec![frame.into_geometry()];
        };
        let roll = Roll::local(bounds.size(), t, &self.view);
        let (grid, columns) = (roll.grid(), roll.columns());
        bar_numbers(&mut frame, &columns, HEADER - 6.0);
        // The words lie over the notes, so no line runs down through them:
        // the steps are ticks over the grid.
        ruler(&mut frame, &columns, grid.y - 1.0);
        let faint = look::alpha(look::thread(), 0.55);
        let label = (size::CAPTION + (roll.row_height() - 20.0).clamp(0.0, 1.0)).min(size::LABEL);
        let rows = roll.rows();
        let all = rows.all();
        for (i, &row) in all.iter().enumerate() {
            let band = roll.row(row);
            let tonic = rows.tonic(row);
            let (ink, font) = if tonic {
                (look::ink(), look::font::numbers())
            } else {
                (look::dim_ink(), look::font::label())
            };
            // Crowded rows: the tonics' alone.
            if !tonic && roll.row_height() < 12.0 {
                continue;
            }
            write(
                &mut frame,
                rows.label(row),
                Point::new(GUTTER - 10.0, band.center_y()),
                ink,
                (label, font),
                (Alignment::Right, Vertical::Center),
            );
            let below = i.checked_sub(1).map(|j| all[j]);
            if below.is_some_and(|b| !tonic && !rows.tonic(b)) {
                let y = band.y + band.height;
                frame.stroke(
                    &Path::line(Point::new(grid.x, y), Point::new(grid.x + grid.width, y)),
                    Stroke::default().with_color(faint).with_width(1.0),
                );
            }
        }
        if let Some(f) = self.view.cursor(On::Roll) {
            if f.track == self.track {
                // Inside the grid: clear of the ruler and the stitches.
                let cell = within(roll.cell(f.tick, f.row), grid, 2.0);
                ring(&mut frame, cell, self.view.keys);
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
        match held.grip() {
            Some(Grip::End(_)) => return mouse::Interaction::ResizingHorizontally,
            Some(Grip::Body(_)) => return mouse::Interaction::Grabbing,
            None => {}
        }
        let Some(t) = notes(&self.moment, self.track) else {
            return mouse::Interaction::default();
        };
        let roll = Roll::local(bounds.size(), t, &self.view);
        match cursor.position_in(bounds).and_then(|at| roll.hit(at, t)) {
            Some(Hit::End(_)) => mouse::Interaction::ResizingHorizontally,
            Some(Hit::Note(_)) => mouse::Interaction::Grab,
            Some(Hit::Cell { .. }) => mouse::Interaction::Pointer,
            None => mouse::Interaction::default(),
        }
    }
}
