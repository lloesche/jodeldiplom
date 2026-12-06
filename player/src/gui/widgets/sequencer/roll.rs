//! The piano roll ([`piano_roll`]) for the chosen track of notes, lying
//! on its row's felt under its head: its rows its scale's degrees (the
//! highest at the top, [`height`] a few points each), each labelled with
//! its degree and its note in the song's key ("1 · A3", [`Rows`]) in the
//! names' column, the tonics' rows tinted; a drum's track one row. Its
//! columns the steps (as fine as the notes need), across as every row's
//! ([`super::steps_across`]), the beats sunk into the felt as in a folded
//! row, a ruler's ticks over them. A track timed by seconds lies on its
//! own columns ([`super::Span::on`]): its seconds from its start in steps
//! of a few milliseconds, a patch and a ruler's number each tenth of a
//! second, every press and drag on them as on the grid's (its notes'
//! `secs` and `hold` what a move and a stretch set). The notes are clay
//! bars over their
//! steps on their rows (a range over all its rows; one played as its patch
//! holds it a short pill; two ranges over one row at once each half of
//! it). A press on an empty cell adds a note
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
    bar_numbers, beats, cursor_patch, hand, kind, note_clay, note_hand, row_fill, ruler,
    steps_across, tone, write, Action, By, Columns, Focus, On, Shown, View,
};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{Felt, Piece};
use crate::jingle::edit::{Edit, NoteOp, Reach, Row, TrackOp};
use crate::jingle::{Jingle, Note, Notes};

/// The bar numbers' strip over the grid.
const HEADER: f32 = 22.0;
/// The room under the grid.
const PAD: f32 = 8.0;
/// A row's height, in points.
const PITCH: f32 = 15.0;
/// The grid's least height (a drum's one row).
const LEAST: f32 = 40.0;
/// How far left of the grid a row's label ends, in points.
const LABEL_GAP: f32 = 10.0;
/// How far in from a note's end a press takes its end (at most).
const END: f32 = 8.0;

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
    /// Where the track's axis's naught lies ([Notes::origin]).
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
    /// (within `span`'s steps and `rows`), in `jingle`: the press to say;
    /// none where it is there already, where the check refuses it (it
    /// stays where it last fitted), or where `jingle` has it not as last
    /// said (yet).
    pub fn to(
        &mut self,
        jingle: &Jingle,
        (rows, span): (Rows, super::Span),
        (steps, up): (i32, i32),
    ) -> Option<Action> {
        let t = jingle.tracks().get(self.track)?.notes()?;
        let k = t.notes.iter().position(|n| *n == self.note)?;
        let last = span.tick(span.steps() - 1);
        let tick = (self.tick + steps * span.res).clamp(span.from, last);
        let row = match self.row {
            Row::Drum => Row::Drum,
            Row::Degree(_) => rows.at((rows.place(self.row) + up).clamp(0, rows.count() - 1)),
        };
        let step = tick - t.origin();
        if (step, row) == (t.time.when(&self.note), Row::of(&self.note)) {
            return None;
        }
        let next = t.moved(&self.note, step, row).ok()?;
        let edit = Edit::note(self.track, k, NoteOp::Move { step, row });
        jingle.applied(&edit).ok()?;
        self.note = next;
        Some(Action::Press {
            focus: Focus {
                track: self.track,
                tick,
                row,
            },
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
                tick: t.origin() + t.time.when(n),
                len: t.time.held(n),
            })
        }
        Hit::Note(k) => {
            let n = t.notes[k];
            let tick = t.origin() + t.time.when(&n);
            // The cursor keeps the row it is on where the note holds it (a
            // range's other rows); the move goes from the note's lowest.
            let row = focus
                .filter(|f| f.track == track && f.row.holds(&n))
                .map_or(Row::of(&n), |f| f.row);
            Down::Note {
                press: Action::Press {
                    focus: Focus { track, tick, row },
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
            edit: Some(Edit::track(
                track,
                TrackOp::Toggle {
                    step: tick - t.origin(),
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
            span: view.span.on(t),
            rows: Rows::of(t, view.key),
            start: t.origin(),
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

    /// Its columns' grid: the jingle's, or a track timed by seconds' own.
    pub fn span(&self) -> super::Span {
        self.span
    }

    /// The steps' grid: the rows and the columns.
    pub fn grid(&self) -> Rectangle {
        let across = steps_across(self.bounds);
        Rectangle {
            y: across.y + HEADER,
            height: (across.height - HEADER - PAD).max(1.0),
            ..across
        }
    }

    /// Whether it has room for its rows (a row folded, or just unfolding,
    /// gives it next to none): without, it draws nothing.
    pub fn has_room(&self) -> bool {
        self.bounds.height > HEADER + PAD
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
    /// height (notes on its row at once: ranges over it).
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
        let (x, width) = (self.columns()).bar(self.start + t.time.when(n), t.time.held(n));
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
    /// then a note, then a cell. A cell a note lies on (the few points
    /// between its bar and the cell's edges: its rounded ends, the gap
    /// above and below it, the room right of a short pill) is that note's
    /// too: a press there would otherwise toggle the cell and take the note
    /// away. The pointer's shape and the press both ask this.
    pub fn hit(&self, at: Point, t: &Notes) -> Option<Hit> {
        let notes = 0..t.notes.len();
        if let Some(k) = notes.clone().rev().find(|&k| self.end(t, k).contains(at)) {
            return Some(Hit::End(k));
        }
        if let Some(k) = notes.rev().find(|&k| self.note(t, k).contains(at)) {
            return Some(Hit::Note(k));
        }
        let (tick, row) = (self.columns().at(at.x)?, self.row_at(at.y)?);
        match t.at(tick - self.start, self.span.res, Some(row)).last() {
            Some(k) => Some(Hit::Note(k)),
            None => Some(Hit::Cell { tick, row }),
        }
    }

    /// The length a note from `tick` takes with its end dragged to `x`:
    /// to the step boundary nearest (the grid's steps, as fine as the
    /// jingle's notes need), to the end at most; back to its start (under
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

/// Note `k`'s lane among `t`'s notes on its pitch sounding with it (ranges
/// drawn over one row), and how many there are.
fn lane(t: &Notes, k: usize) -> (usize, usize) {
    let n = &t.notes[k];
    let end = |n: &Note| t.time.when(n) + t.time.held(n).unwrap_or(1).max(1);
    let with: Vec<usize> = (0..t.notes.len())
        .filter(|&j| {
            let m = &t.notes[j];
            let (a, b) = (t.time.when(m), t.time.when(n));
            m.degree == n.degree && m.detune == n.detune && a < end(n) && b < end(m)
        })
        .collect();
    let lane = with.iter().position(|&j| j == k).unwrap_or(0);
    (lane, with.len().max(1))
}

/// The roll's height for the track of notes `t`, in points: the bar
/// numbers, its rows a few points each (a drum's one row a little more),
/// the room under them.
pub fn height(t: &Notes) -> f32 {
    let rows = Rows::of(t, None).count() as f32;
    HEADER + (rows * PITCH).max(LEAST) + PAD
}

/// Where row `row` of the track of notes `t` lies down its roll laid out
/// [`height`] high: from the roll's top, and how high (as [`Roll::row`]
/// lays it).
pub fn row_span(t: &Notes, row: Row) -> (f32, f32) {
    let rows = Rows::of(t, None);
    let high = (height(t) - HEADER - PAD) / rows.count() as f32;
    let from_top = (rows.count() - 1 - rows.place(row)) as f32;
    (HEADER + from_top * high, high)
}

/// The piano roll of `jingle`'s track `track` (a track of notes; else
/// nothing), as `view` has it, filling what it is laid out in;
/// what is pressed is said as `on_action` makes it of an [`Action`].
pub fn piano_roll<'a, Message: 'a>(
    jingle: Rc<Jingle>,
    track: usize,
    view: View,
    on_action: impl Fn(Action, By) -> Message + 'a,
) -> Element<'a, Message> {
    let words = Canvas::new(Sheet {
        jingle: Rc::clone(&jingle),
        track,
        view,
        on_action: Box::new(on_action),
    })
    .width(Fill)
    .height(Fill);
    let recipe = move |bounds: Rectangle, cursor: Cursor| match notes(&jingle, track) {
        Some(t) => pieces(&Roll::window(bounds, t, &view), t, track, &view, cursor),
        None => Vec::new(),
    };
    plated(words, recipe).width(Fill).height(Fill).into()
}

/// `jingle`'s track `track`'s notes, if it is a track of notes.
fn notes(jingle: &Jingle, track: usize) -> Option<&Notes> {
    jingle.tracks().get(track)?.notes()
}

/// The roll's felt and clay over `roll` (the window's frame) for track
/// `track` (its notes `t`), on its row's felt, the pointer at `cursor`.
pub fn pieces(roll: &Roll, t: &Notes, track: usize, view: &View, cursor: Cursor) -> Vec<Piece> {
    if !roll.has_room() {
        return Vec::new();
    }
    let ground = row_fill(view.selected == Some(track), true);
    let mut pieces = beats(&roll.columns(), ground, [kind::ROLL, 0]);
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
    // A note brightens wherever a press would take it (the hit the pointer's
    // shape asks too).
    let hit = cursor.position().and_then(|p| roll.hit(p, t));
    let over = |k: usize| matches!(hit, Some(Hit::Note(j) | Hit::End(j)) if j == k);
    let focus = view.cursor(On::Roll).filter(|f| f.track == track);
    let focused = focus.and_then(|f| f.note(t, On::Roll, roll.span.res));
    if let Some(f) = focus.filter(|_| view.keys && focused.is_none()) {
        // Inside the grid: clear of the ruler and the stitches.
        let cell = within(roll.cell(f.tick, f.row), roll.grid(), 2.0);
        pieces.push(cursor_patch(cell, ground, [kind::ROLL, 0]));
    }
    for (k, note) in t.notes.iter().enumerate() {
        let body = roll.note(t, k);
        let shown = Shown {
            hovered: over(k),
            focused: focused == Some(k),
            bead: false,
        };
        // Its glow kept inside the grid (a drum's row is the grid's height).
        let body = if shown.focused {
            within(body, roll.grid(), GLOW)
        } else {
            body
        };
        let by = note_hand(track, t.origin() + t.time.when(note), Row::of(note));
        let r = (radius::CONTROL * 0.7)
            .min(body.height / 2.0)
            .min(body.width / 2.0);
        pieces.push(note_clay(body, r, tone(track), note.vel, by, shown));
    }
    pieces
}

/// The roll's words, its rows' lines and its cursor, and what a press on
/// it says.
pub(super) struct Sheet<'a, Message> {
    pub(super) jingle: Rc<Jingle>,
    pub(super) track: usize,
    pub(super) view: View,
    pub(super) on_action: Box<dyn Fn(Action, By) -> Message + 'a>,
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

    /// The pointer moved to `at` over `roll`, its notes `jingle`'s: what
    /// to say (none: nothing held, the pointer still near where it was
    /// pressed, or nothing changed).
    pub fn moved(&mut self, roll: &Roll, jingle: &Jingle, at: Point) -> Option<Action> {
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
                m.to(jingle, (roll.rows, roll.span), (steps, up))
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
        let event = crate::gui::touch::as_mouse(event);
        let event = &*event;
        let Event::Mouse(event) = event else {
            return None;
        };
        // A roll folding away (its track no longer the one chosen) is only
        // drawn: a press there edits nothing, and what a press took hold
        // of before (the track folded mid-drag) is let go of.
        if self.view.selected != Some(self.track) {
            *held = Held::default();
            return None;
        }
        let t = notes(&self.jingle, self.track)?;
        let roll = Roll::local(bounds.size(), t, &self.view);
        let say =
            |action, by| Some(canvas::Action::publish((self.on_action)(action, by)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                // Whatever was held is let go of, off the grid too.
                *held = Held::default();
                let hit = roll.hit(at, t)?;
                let focus = self.view.focus;
                let down = down(hit, self.track, t, focus, roll.span.res);
                *held = Held::pressed(down.grip(), at);
                match down.say() {
                    Some(action) => say(action, By::Press),
                    None => Some(canvas::Action::capture()),
                }
            }
            mouse::Event::CursorMoved { .. } => {
                held.grip()?;
                let p = cursor.position()?;
                let at = Point::new(p.x - bounds.x, p.y - bounds.y);
                match held.moved(&roll, &self.jingle, at) {
                    Some(action) => say(action, By::Drag),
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
        let Some(t) = notes(&self.jingle, self.track) else {
            return vec![frame.into_geometry()];
        };
        let roll = Roll::local(bounds.size(), t, &self.view);
        if !roll.has_room() {
            return vec![frame.into_geometry()];
        }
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
                Point::new(grid.x - LABEL_GAP, band.center_y()),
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
        let Some(t) = notes(&self.jingle, self.track) else {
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
