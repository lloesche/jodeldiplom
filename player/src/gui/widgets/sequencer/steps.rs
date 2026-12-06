//! A track's row ([`lane`]): a strip of felt. A track of notes on the
//! grid has its beats sunk into it and its notes in clay (a held note a
//! bar over its steps, one played as its patch holds it a short pill, a
//! range a piece over its degrees, a drum's a bead), at their height in
//! its scale's rows; a track off the grid says what it does in words.
//! Left of its steps its instrument (or kind) and layer, its `M` and `S`
//! and, for a track of notes, its level as a run of clay LEDs. A press on
//! an empty step adds a note there ([`Reach::Step`], at the track's own
//! pitch: [`crate::jingle::Notes::default_row`]), on a step with notes
//! takes none away (the `delete` key does), and puts the keys' cursor
//! there; on the level sets it on its step (dragged too); on the name, or
//! a row off the grid, chooses the track (its own name again: it folds);
//! on its `M` or `S` mutes or solos it in the previews ([`action`]: a
//! track not heard has its notes faded).
//!
//! Unfolded, a row is its head (its name, chips and level, as folded) on
//! a felt strip as tall as it is laid out: what lies under the head (the
//! roll, the settings) and right of its names (the track's controls) is
//! laid over it by the Sequencer tab. Over the rows the bar numbers' strip
//! ([`header`]).

use std::rc::Rc;

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Program};
use iced::widget::text::Alignment;
use iced::{Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme, Widget as _};

use super::{
    bar_numbers, beats, cursor_patch, fitted, hand, has, kind, note_clay, note_hand, row_fill,
    steps_across, tone, write, Action, By, Columns, Focus, On, Shown, Span, View, LABEL,
};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{self, Axis, Clay, Felt, LedRun, Piece};
use crate::jingle::axis;
use crate::jingle::edit::{Edit, Reach, Row, TrackOp};
use crate::jingle::knobs;
use crate::jingle::{From, Jingle, Note, Notes, Time, Track};

/// The bar numbers' strip over the rows, in points.
pub const HEADER: f32 = 24.0;
/// A row's height folded, in points: its head's, unfolded.
pub const ROW: f32 = 50.0;
/// Between two rows.
pub const GAP: f32 = 5.0;
/// The room over and under a row's steps inside its felt.
const PAD: f32 = 7.0;
/// The level's run's width (at most) and height.
const LEVEL: Size = Size::new(52.0, 9.0);
/// A melodic note's bar's thickness.
const BAR: f32 = 7.0;
/// A mute or solo chip's side, and the gap between the two.
const CHIP: f32 = 22.0;
const CHIP_GAP: f32 = 3.0;
/// How much of a note's tone a track not heard keeps.
const FADED: f64 = 0.25;

/// Where everything of a track's row lies, in one frame: the window's
/// ([`Lane::window`]: where iced laid the widget out, its plates drawn
/// there) or the canvas's own ([`Lane::local`]: its top-left at naught,
/// its words and the pointer in it). Unfolded, its head is its first
/// [`ROW`] points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lane {
    bounds: Rectangle,
    span: Span,
}

/// What a point of a row is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// Its name (or its steps, off the grid).
    Name,
    /// Its level, at that share.
    Level(f32),
    /// A step (its tick from the hit).
    Step(i32),
    /// Its mute chip.
    Mute,
    /// Its solo chip.
    Solo,
}

/// What a press on `hit` in track `track`'s row says in `jingle` shown as
/// `view` has it: its name chooses it (folds it, chosen already).
pub fn action(hit: Hit, track: usize, jingle: &Jingle, view: &View) -> Action {
    let select = Action::Select {
        track: (view.selected != Some(track)).then_some(track),
    };
    match hit {
        Hit::Name => select,
        Hit::Mute => Action::Mute { track },
        Hit::Solo => Action::Solo { track },
        Hit::Level(level) => level_edit(jingle, track, level).map_or(select, Action::Edit),
        Hit::Step(tick) => match jingle.tracks().get(track).and_then(Track::grid) {
            Some(t) => {
                let axis = axis::Axis::of(view.span, t);
                let (step, res) = (axis.step(tick), axis.res());
                // On a note: the cursor there, nothing taken away (the
                // `delete` key does).
                if let Some(k) = t.at(step, res, None).next() {
                    return Action::Press {
                        focus: Focus {
                            track,
                            at: tick,
                            row: Row::of(&t.notes[k]),
                        },
                        edit: None,
                    };
                }
                let row = t.default_row();
                let toggle = TrackOp::Toggle {
                    at: step,
                    width: res,
                    row,
                    reach: Reach::Step,
                };
                Action::Press {
                    focus: Focus {
                        track,
                        at: tick,
                        row,
                    },
                    edit: Some(Edit::track(track, toggle)),
                }
            }
            None => select,
        },
    }
}

/// Track `track` of `jingle`'s level set to `share` of its range, on its
/// step (its table's first setting); none where it has no level.
pub(super) fn level_edit(jingle: &Jingle, track: usize, share: f32) -> Option<Edit> {
    let knob = knobs::knobs(jingle.tracks().get(track)?)
        .into_iter()
        .find(|k| k.param == knobs::LEVEL)?;
    Some(Edit::track(
        track,
        TrackOp::Param {
            param: knobs::LEVEL,
            value: knob.at(f64::from(share)),
        },
    ))
}

/// The share of `run` across at `x` (0 to 1).
pub fn share_across(run: Rectangle, x: f32) -> f32 {
    ((x - run.x) / run.width).clamp(0.0, 1.0)
}

impl Lane {
    /// A row laid over `bounds` in the window, over `view`'s grid.
    pub fn window(bounds: Rectangle, view: &View) -> Lane {
        Lane {
            bounds,
            span: view.span,
        }
    }

    /// A row in its canvas's own frame, `size` large.
    pub fn local(size: Size, view: &View) -> Lane {
        Lane::window(Rectangle::with_size(size), view)
    }

    /// Its head: its first [`ROW`] points (all of it, folded).
    pub fn head(&self) -> Rectangle {
        Rectangle {
            height: ROW.min(self.bounds.height),
            ..self.bounds
        }
    }

    /// Its steps' area, in its head.
    pub fn grid(&self) -> Rectangle {
        let across = steps_across(self.head());
        Rectangle {
            y: across.y + PAD * 0.75,
            height: (across.height - 1.5 * PAD).max(1.0),
            ..across
        }
    }

    /// Its steps.
    pub fn columns(&self) -> Columns {
        Columns::new(self.grid(), self.span)
    }

    /// Its cell for the step at `tick`.
    pub fn cell(&self, tick: i32) -> Rectangle {
        let (g, c) = (self.grid(), self.columns());
        Rectangle::new(Point::new(c.x(tick), g.y), Size::new(c.width(), g.height))
    }

    /// Where `note` of its notes `t` is drawn: a drum's a bead in its
    /// step's middle; else over its steps (a short pill played as its
    /// patch holds it) at its degree's height in the row (the lowest at
    /// the bottom, the scale's top at the top), a range over all its
    /// degrees' heights.
    pub fn note(&self, t: &Notes, note: &Note) -> Rectangle {
        let (g, c) = (self.grid(), self.columns());
        let tick = axis::Axis::of(self.span, t).at(note);
        let bar = BAR.min(g.height / 3.0);
        let Some(degree) = note.degree else {
            let v = note.vel.clamp(0.0, 1.0) as f32;
            let d = (c.width() - 2.0).clamp(4.0, 14.0).min(g.height) * (0.75 + 0.25 * v);
            let middle = c.x(tick) + c.width() / 2.0;
            return Rectangle::new(
                Point::new(middle - d / 2.0, g.center_y() - d / 2.0),
                Size::new(d, d),
            );
        };
        let top = (t.scale.top() - 1).max(1) as f32;
        let y_of = |d: i32| g.y + g.height - bar - (d - 1) as f32 / top * (g.height - bar);
        let (low, high) = degree.span();
        let (x, width) = c.bar(tick, t.time.held(note));
        let (y0, y1) = (y_of(high), y_of(low) + bar);
        Rectangle::new(Point::new(x, y0), Size::new(width, y1 - y0))
    }

    /// Its name's place: its head's first line, left of its chips.
    fn name(&self) -> Rectangle {
        let head = self.head();
        let width = (LABEL - 24.0 - 2.0 * CHIP - CHIP_GAP - 6.0).max(24.0);
        Rectangle::new(
            Point::new(head.x + 12.0, head.y + 5.0),
            Size::new(width, 18.0),
        )
    }

    /// Its mute and solo chips: on its name's line, at the names' column's
    /// right.
    pub fn chips(&self) -> (Rectangle, Rectangle) {
        let name = self.name();
        let y = name.y + (name.height - CHIP) / 2.0;
        let right = self.bounds.x + LABEL - 12.0;
        let chip = |x: f32| Rectangle::new(Point::new(x, y), Size::new(CHIP, CHIP));
        (chip(right - 2.0 * CHIP - CHIP_GAP), chip(right - CHIP))
    }

    /// Its level's run: under its name, at the names' column's right.
    pub fn level(&self) -> Rectangle {
        let head = self.head();
        let right = head.x + LABEL - 12.0;
        let x = (right - LEVEL.width).max(head.x + 12.0);
        Rectangle::new(
            Point::new(x, head.y + ROW - 14.0 - LEVEL.height / 2.0),
            Size::new((right - x).max(LEVEL.height), LEVEL.height),
        )
    }

    /// What `at` is on, if anything, in the row of `track`; unfolded
    /// (`open`), only its names' column takes the pointer (its steps'
    /// place is its controls', under its head the roll's).
    pub fn hit(&self, at: Point, track: &Track, open: bool) -> Option<Hit> {
        let head = self.head();
        if !head.contains(at) {
            return None;
        }
        if at.x >= self.grid().x {
            return match (open, track.grid()) {
                (true, _) => None,
                (false, None) => Some(Hit::Name),
                (false, Some(_)) => self.columns().at(at.x).map(Hit::Step),
            };
        }
        let near = |r: Rectangle| r.expand(3.0).contains(at);
        let (mute, solo) = self.chips();
        if near(mute) {
            return Some(Hit::Mute);
        }
        if near(solo) {
            return Some(Hit::Solo);
        }
        let level = self.level();
        if matches!(track, Track::Notes(_)) && near(level) {
            return Some(Hit::Level(share_across(level, at.x)));
        }
        Some(Hit::Name)
    }
}

/// What a track off the grid does, in a few words: its row's.
pub fn summary(track: &Track) -> String {
    let names = |i: &[String]| i.join(", ");
    match track {
        Track::Notes(n) if n.time == Time::Secs => {
            let notes = match n.notes.len() {
                1 => "1 note".to_owned(),
                k => format!("{k} notes"),
            };
            let till = n.notes.iter().map(|m| n.time.when(m)).max().unwrap_or(0);
            let till = f64::from(till) / crate::jingle::axis::MS;
            format!("timed by seconds: {notes} within {till:.2} s (its roll in seconds)")
        }
        Track::Notes(_) => String::new(),
        Track::Clink(c) => format!(
            "a coin on each word, in turn: {} · degrees {:?}",
            names(&c.instruments),
            c.degrees
        ),
        Track::Shower(s) => format!(
            "coins pouring, {} a beat for {}: {}",
            s.per_beat,
            match (s.bars, s.beats) {
                (1, _) => "1 bar".to_owned(),
                (0, 1) => "1 beat".to_owned(),
                (0, b) => format!("{b} beats"),
                (b, _) => format!("{b} bars"),
            },
            names(&s.instruments)
        ),
        Track::Trail(t) => format!(
            "glitter on the next {} sixteenths, each by {:.0} %, degrees {}–{}",
            t.count,
            t.chance * 100.0,
            t.degree[0],
            t.degree[1]
        ),
        Track::Climb(c) => format!(
            "bells up the chord in eighths, then {} sixteenths",
            c.sixteenths
        ),
        Track::Call(c) => format!("the announcer calls \"{}\"", c.says),
        Track::Jingle(s) => match s.from {
            From::Now => format!("the jingle {} from the event", s.jingle),
            From::End => format!("the jingle {} from the end", s.jingle),
        },
    }
}

/// Track `track`'s row of `jingle` as `view` has it, unfolded or not
/// (`open`), filling what it is laid out in; what is pressed is said as
/// `on_action` makes it of an [`Action`].
pub fn lane<'a, Message: 'a>(
    jingle: Rc<Jingle>,
    track: usize,
    view: View,
    open: bool,
    on_action: impl Fn(Action, By) -> Message + 'a,
) -> Element<'a, Message> {
    let words = Canvas::new(Strip {
        jingle: Rc::clone(&jingle),
        track,
        view,
        open,
        on_action: Box::new(on_action),
    })
    .width(Fill)
    .height(Fill);
    let recipe = move |bounds: Rectangle, cursor: Cursor| match jingle.tracks().get(track) {
        Some(t) => pieces(
            &Lane::window(bounds, &view),
            (track, t),
            &view,
            open,
            cursor,
        ),
        None => Vec::new(),
    };
    plated(words, recipe).width(Fill).height(Fill).into()
}

/// A row's felt and clay over `lane` (the window's frame) for track `t`
/// (its place and it), unfolded or not (`open`: its head alone, no steps),
/// the pointer at `cursor`.
pub fn pieces(
    lane: &Lane,
    (t, track): (usize, &Track),
    view: &View,
    open: bool,
    cursor: Cursor,
) -> Vec<Piece> {
    let n = t as u32;
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    let chosen = view.selected == Some(t);
    let grid = track.grid();
    let fill = row_fill(chosen, grid.is_some());
    let mut felt = Felt::new(lane.bounds, radius::CONTROL, fill)
        .height(0.5)
        .seed(hand(&[kind::ROW, n]));
    if chosen {
        felt = felt.stitch(look::accent()).inset(3.5);
    }
    let mut pieces = vec![felt.piece()];
    let (mute, solo) = lane.chips();
    for (k, (chip, lit)) in [(mute, has(view.muted, t)), (solo, has(view.soloed, t))]
        .into_iter()
        .enumerate()
    {
        let tone = match (lit, k) {
            (false, _) => look::lit(fill, -0.06),
            (true, 0) => look::tint(look::FAIL, look::clay(), 0.45),
            (true, _) => look::accent(),
        };
        let clay = Clay::new(chip, radius::CONTROL * 0.5, tone)
            .height(if lit { 0.2 } else { 0.6 })
            .hover(if over(chip.expand(1.0)) { 1.0 } else { 0.0 })
            .seed(hand(&[kind::CHIP, n, k as u32]));
        pieces.push(clay.piece());
    }
    if let Track::Notes(notes) = track {
        pieces.extend(
            LedRun::new(lane.level(), Axis::Across, |s| {
                look::tint(look::accent(), look::GOOD, s)
            })
            .spacing(7.0, 2.0)
            .level(notes.level as f32)
            .glow(plate::Glow::Flat)
            .salt(hand(&[kind::LEVEL, n]))
            .pieces(),
        );
    }
    let Some(notes) = grid.filter(|_| !open) else {
        return pieces;
    };
    pieces.extend(beats(&lane.columns(), fill, [kind::ROW, n]));
    let focus = view.cursor(On::Steps).filter(|f| f.track == t);
    let axis = axis::Axis::of(view.span, notes);
    let focused = focus.and_then(|f| f.note(notes, axis, On::Steps));
    if let Some(f) = focus.filter(|_| view.keys && focused.is_none()) {
        pieces.push(cursor_patch(lane.cell(f.at), fill, [kind::ROW, n]));
    }
    for (k, note) in notes.notes.iter().enumerate() {
        let body = lane.note(notes, note);
        let drum = note.degree.is_none();
        let shown = Shown {
            hovered: over(body.expand(2.0)),
            focused: focused == Some(k),
            bead: drum,
        };
        let r = if drum {
            body.width / 2.0
        } else {
            (body.height / 2.0).min(body.width / 2.0)
        };
        let hand = note_hand(t, axis.at(note), Row::of(note));
        let vel = match has(view.silent, t) {
            true => note.vel * FADED,
            false => note.vel,
        };
        pieces.push(note_clay(body, r, tone(t), vel, hand, shown));
    }
    pieces
}

/// A row's words, and what a press on it says.
struct Strip<'a, Message> {
    jingle: Rc<Jingle>,
    track: usize,
    view: View,
    open: bool,
    on_action: Box<dyn Fn(Action, By) -> Message + 'a>,
}

/// What a row keeps between events: whether its level is held (being
/// dragged).
#[derive(Default)]
pub struct Held {
    level: bool,
}

impl<Message> Program<Message> for Strip<'_, Message> {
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
        let track = self.jingle.tracks().get(self.track)?;
        let lane = Lane::local(bounds.size(), &self.view);
        let say =
            |action, by| Some(canvas::Action::publish((self.on_action)(action, by)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let hit = lane.hit(cursor.position_in(bounds)?, track, self.open)?;
                held.level = matches!(hit, Hit::Level(_));
                say(action(hit, self.track, &self.jingle, &self.view), By::Press)
            }
            mouse::Event::CursorMoved { .. } if held.level => {
                let x = cursor.position()?.x - bounds.x;
                let level = share_across(lane.level(), x);
                let edit = level_edit(&self.jingle, self.track, level)?;
                say(Action::Edit(edit), By::Drag)
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                held.level = false;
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
        let Some(track) = self.jingle.tracks().get(self.track) else {
            return vec![frame.into_geometry()];
        };
        let (t, view) = (self.track, &self.view);
        let lane = Lane::local(bounds.size(), view);
        let name = lane.name();
        let (what, layer) = track.label();
        let said = match layer {
            Some(l) => format!("{what} · {l}"),
            None => what,
        };
        let ink = match (view.selected == Some(t), has(view.silent, t)) {
            (_, true) => look::faint_ink(),
            (true, false) => look::ink(),
            (false, false) => look::dim_ink(),
        };
        write(
            &mut frame,
            fitted(&said, name.width, size::BODY),
            name.position(),
            ink,
            (size::BODY, look::font::row()),
            (Alignment::Left, Vertical::Top),
        );
        let (mute, solo) = lane.chips();
        for (chip, letter, lit) in [
            (mute, "M", has(view.muted, t)),
            (solo, "S", has(view.soloed, t)),
        ] {
            write(
                &mut frame,
                letter,
                chip.center(),
                if lit { look::ink() } else { look::faint_ink() },
                (size::LABEL, look::font::label()),
                (Alignment::Center, Vertical::Center),
            );
        }
        if track.grid().is_none() && !self.open {
            let g = lane.grid();
            write(
                &mut frame,
                fitted(&summary(track), g.width - 12.0, size::LABEL),
                Point::new(g.x + 8.0, g.center_y()),
                look::dim_ink(),
                (size::LABEL, look::font::body()),
                (Alignment::Left, Vertical::Center),
            );
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        held: &Held,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> mouse::Interaction {
        if held.level {
            return mouse::Interaction::Grabbing;
        }
        let lane = Lane::local(bounds.size(), &self.view);
        let hit = self
            .jingle
            .tracks()
            .get(self.track)
            .zip(cursor.position_in(bounds))
            .and_then(|(track, at)| lane.hit(at, track, self.open));
        match hit {
            Some(Hit::Level(_)) => mouse::Interaction::Grab,
            Some(_) => mouse::Interaction::Pointer,
            None => mouse::Interaction::default(),
        }
    }
}

/// The bar numbers' strip over the rows (its steps' columns theirs), and
/// over the names' column the levels' word, `view`'s grid.
pub fn header<'a, Message: 'a>(view: View) -> Element<'a, Message> {
    Canvas::new(Header { view })
        .width(Fill)
        .height(HEADER)
        .boxed()
}

/// The bar numbers' strip.
struct Header {
    view: View,
}

impl<Message> Program<Message> for Header {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let lane = Lane::local(Size::new(bounds.width, ROW), &self.view);
        // The words' feet a little over the first row.
        let foot = HEADER - 6.0;
        bar_numbers(&mut frame, &lane.columns(), foot);
        let level = lane.level();
        write(
            &mut frame,
            "level",
            Point::new(level.x + level.width, foot),
            look::faint_ink(),
            (size::CAPTION - 1.0, look::font::label()),
            (Alignment::Right, Vertical::Bottom),
        );
        vec![frame.into_geometry()]
    }
}
