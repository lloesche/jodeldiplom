//! The overview ([`steps`]): a moment's tracks as rows, a strip of felt
//! each. A track of notes on the grid has its beats sunk into it and its
//! notes in clay (a held note a bar over its steps, one played as its
//! patch holds it a short pill, a range a piece over its degrees, a
//! drum's a bead), at their height in its scale's rows; a track off the
//! grid says what it does in words. Left of each row its instrument (or
//! kind) and layer, its tiers as clay LEDs in the theme's tier colours
//! (none first) and, for a track of notes, its level as a run of them. A
//! press on a step adds or takes away the notes there ([`Reach::Step`],
//! at the track's own pitch: [`crate::moment::Notes::default_row`]) and
//! puts the keys' cursor there; on a tier's LED toggles it; on the level
//! sets it (dragged too); on the name, or a row off the grid, chooses the
//! track ([`action`]).

use std::rc::Rc;

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Program};
use iced::widget::text::Alignment;
use iced::{Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme};

use super::{
    bar_numbers, beats, fitted, hand, kind, label, note_clay, note_hand, ring, tier_color, tiers,
    tone, write, Action, Columns, Focus, On, Shown, View,
};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{self, Axis, Felt, LedRun, Piece};
use crate::moment::edit::{Edit, Reach, Row};
use crate::moment::{Moment, Note, Notes, Time, Track};
use crate::tiers::Tier;

/// The bar numbers' strip over the rows, in points.
const HEADER: f32 = 24.0;
/// A row's height, in points.
pub const ROW: f32 = 50.0;
/// Between two rows.
const GAP: f32 = 5.0;
/// The room round a row's steps inside its felt.
const PAD: f32 = 7.0;
/// A tier's LED's side, and the room between two.
const BEAD: f32 = 12.0;
const BEAD_GAP: f32 = 6.0;
/// The level's run's width (at most) and height.
const LEVEL: Size = Size::new(52.0, 9.0);
/// A melodic note's bar's thickness.
const BAR: f32 = 7.0;
/// How many LEDs a track has: none and each tier.
const LEDS: usize = Tier::COUNT + 1;

/// The overview's height for `tracks` rows.
pub fn height(tracks: usize) -> f32 {
    HEADER + tracks as f32 * (ROW + GAP) - if tracks > 0 { GAP } else { 0.0 }
}

/// Where everything of the overview lies, in one frame: the window's
/// ([`Lanes::window`]: where iced laid the widget out, its plates drawn
/// there) or the canvas's own ([`Lanes::local`]: its top-left at naught,
/// its words and the pointer in it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lanes {
    bounds: Rectangle,
    span: super::Span,
    /// The names' column's width.
    label: f32,
}

/// What a point of the overview is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// A track's name (or a row off the grid).
    Name(usize),
    /// A track's tier's LED.
    Tier(usize, Option<Tier>),
    /// A track's level, at that share.
    Level(usize, f32),
    /// A track's step (its tick from the hit).
    Step(usize, i32),
}

/// What a press on `hit` says in `moment` shown over `view`'s grid.
pub fn action(hit: Hit, moment: &Moment, view: &View) -> Action {
    match hit {
        Hit::Name(track) => Action::Select { track },
        Hit::Tier(track, tier) => Action::Edit(Edit::Tier { track, tier }),
        Hit::Level(track, level) => Action::Edit(Edit::Level {
            track,
            level: f64::from(level),
        }),
        Hit::Step(track, tick) => match moment.tracks().get(track).and_then(Track::grid) {
            Some(t) => {
                let row = t.default_row();
                Action::Press {
                    focus: Focus { track, tick, row },
                    on: On::Steps,
                    edit: Some(Edit::Toggle {
                        track,
                        step: tick - t.start(),
                        width: view.span.res,
                        row,
                        reach: Reach::Step,
                    }),
                }
            }
            None => Action::Select { track },
        },
    }
}

/// The share of `run` across at `x` (0 to 1).
pub fn share_across(run: Rectangle, x: f32) -> f32 {
    ((x - run.x) / run.width).clamp(0.0, 1.0)
}

impl Lanes {
    /// The overview laid over `bounds` in the window, over `span`.
    pub fn window(bounds: Rectangle, span: super::Span) -> Lanes {
        Lanes {
            bounds,
            span,
            label: (bounds.width * 0.24).clamp(176.0, 230.0),
        }
    }

    /// The overview in its canvas's own frame, `size` large.
    pub fn local(size: Size, span: super::Span) -> Lanes {
        Lanes::window(Rectangle::with_size(size), span)
    }

    /// Track `track`'s row, whole.
    pub fn row(&self, track: usize) -> Rectangle {
        Rectangle::new(
            Point::new(
                self.bounds.x,
                self.bounds.y + HEADER + track as f32 * (ROW + GAP),
            ),
            Size::new(self.bounds.width, ROW),
        )
    }

    /// Track `track`'s steps' area.
    pub fn grid(&self, track: usize) -> Rectangle {
        let row = self.row(track);
        Rectangle::new(
            Point::new(row.x + self.label, row.y + PAD * 0.75),
            Size::new((row.width - self.label - PAD).max(1.0), ROW - 1.5 * PAD),
        )
    }

    /// Track `track`'s steps.
    pub fn columns(&self, track: usize) -> Columns {
        Columns::new(self.grid(track), self.span)
    }

    /// Track `track`'s cell for the step at `tick`.
    pub fn cell(&self, track: usize, tick: i32) -> Rectangle {
        let (g, c) = (self.grid(track), self.columns(track));
        Rectangle::new(Point::new(c.x(tick), g.y), Size::new(c.width(), g.height))
    }

    /// Where `note` of track `track` (its notes `t`) is drawn: a drum's a
    /// bead in its step's middle; else over its steps (a short pill
    /// played as its patch holds it) at its degree's height in the row
    /// (the lowest at the bottom, the scale's top at the top), a range
    /// over all its degrees' heights.
    pub fn note(&self, track: usize, t: &Notes, note: &Note) -> Rectangle {
        let (g, c) = (self.grid(track), self.columns(track));
        let tick = t.start() + note.step;
        let Some(degree) = note.degree else {
            let v = note.vel.clamp(0.0, 1.0) as f32;
            let d = (c.width() - 2.0).clamp(4.0, 14.0) * (0.75 + 0.25 * v);
            let middle = c.x(tick) + c.width() / 2.0;
            return Rectangle::new(
                Point::new(middle - d / 2.0, g.center_y() - d / 2.0),
                Size::new(d, d),
            );
        };
        let top = (t.scale.top() - 1).max(1) as f32;
        let y_of = |d: i32| g.y + g.height - BAR - (d - 1) as f32 / top * (g.height - BAR);
        let (low, high) = degree.span();
        let (x, width) = c.bar(tick, Notes::held(note));
        let (y0, y1) = (y_of(high), y_of(low) + BAR);
        Rectangle::new(Point::new(x, y0), Size::new(width, y1 - y0))
    }

    /// Track `track`'s name's place: its row's first line.
    fn name(&self, track: usize) -> Rectangle {
        let row = self.row(track);
        Rectangle::new(
            Point::new(row.x + 12.0, row.y + 5.0),
            Size::new(self.label - 24.0, 18.0),
        )
    }

    /// Track `track`'s LED for the tier at `index` (none's 0, Good's 1).
    pub fn bead(&self, track: usize, index: usize) -> Rectangle {
        let row = self.row(track);
        Rectangle::new(
            Point::new(
                row.x + 12.0 + index as f32 * (BEAD + BEAD_GAP),
                row.y + ROW - 8.0 - BEAD,
            ),
            Size::new(BEAD, BEAD),
        )
    }

    /// Track `track`'s level's run: at the names' column's right, clear
    /// of the tiers' LEDs (shorter where the column is narrow).
    pub fn level(&self, track: usize) -> Rectangle {
        let row = self.row(track);
        let first = self.bead(track, 0);
        let last = self.bead(track, LEDS - 1);
        let right = row.x + self.label - 12.0;
        let x = (right - LEVEL.width).max(last.x + last.width + 10.0);
        Rectangle::new(
            Point::new(x, first.center_y() - LEVEL.height / 2.0),
            Size::new((right - x).max(LEVEL.height), LEVEL.height),
        )
    }

    /// What `at` is on, if anything, among `moment`'s tracks.
    pub fn hit(&self, at: Point, moment: &Moment) -> Option<Hit> {
        let track = (0..moment.tracks().len()).find(|&t| self.row(t).contains(at))?;
        let on_grid = moment.tracks()[track].grid().is_some();
        if at.x >= self.grid(track).x {
            if !on_grid {
                return Some(Hit::Name(track));
            }
            return self.columns(track).at(at.x).map(|s| Hit::Step(track, s));
        }
        let near = |r: Rectangle| r.expand(3.0).contains(at);
        if let Some(i) = (0..LEDS).find(|&i| near(self.bead(track, i))) {
            return Some(Hit::Tier(track, tiers().nth(i).flatten()));
        }
        let level = self.level(track);
        if matches!(moment.tracks()[track], Track::Notes(_)) && near(level) {
            return Some(Hit::Level(track, share_across(level, at.x)));
        }
        Some(Hit::Name(track))
    }
}

/// What a track off the grid does, in a few words: its row's.
pub fn summary(track: &Track) -> String {
    let names = |i: &[crate::moment::Instrument]| {
        i.iter()
            .map(|i| i.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    match track {
        Track::Notes(n) if n.time == Time::Secs => {
            let at: Vec<String> = n.notes.iter().map(|n| format!("{:.3}", n.secs)).collect();
            format!(
                "timed by seconds: {} at {} s (not on the song's grid)",
                n.instrument.name,
                at.join(", ")
            )
        }
        Track::Notes(_) => String::new(),
        Track::Clink(c) => format!(
            "a coin on each word, in turn: {} · degrees {:?}",
            names(&c.instruments),
            c.degrees
        ),
        Track::Shower(s) => format!(
            "coins pouring, {} a beat for {} {}: {}",
            s.per_beat,
            s.bars.max(s.beats),
            if s.bars > 0 { "bars" } else { "beats" },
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
        Track::Call(c) => match c.says {
            crate::moment::Says::Name => "the announcer calls the tier".into(),
            crate::moment::Says::Times => "the announcer calls the multiplier".into(),
        },
        Track::Moment(s) => match s.from {
            crate::moment::From::Now => format!("the moment {} from the event", s.moment),
            crate::moment::From::End => format!("the moment {} from the end", s.moment),
        },
    }
}

/// The overview of `moment` as `view` has it; what is pressed is said as
/// `on_action` makes it of an [`Action`].
pub fn steps<'a, Message: 'a>(
    moment: Rc<Moment>,
    view: View,
    on_action: impl Fn(Action) -> Message + 'a,
) -> Element<'a, Message> {
    let height = height(moment.tracks().len());
    let words = Canvas::new(Overview {
        moment: Rc::clone(&moment),
        view,
        on_action: Box::new(on_action),
    })
    .width(Fill)
    .height(height);
    let recipe = move |bounds: Rectangle, cursor: Cursor| {
        pieces(&Lanes::window(bounds, view.span), &moment, &view, cursor)
    };
    plated(words, recipe).width(Fill).height(height).into()
}

/// The overview's felt and clay over `lanes` (the window's frame), the
/// pointer at `cursor`.
pub fn pieces(lanes: &Lanes, moment: &Moment, view: &View, cursor: Cursor) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    for (t, track) in moment.tracks().iter().enumerate() {
        let n = t as u32;
        let chosen = view.selected == Some(t);
        let grid = track.grid();
        let fill = match (chosen, grid) {
            (true, _) => look::raised(),
            (false, Some(_)) => look::panel(),
            (false, None) => look::lit(look::panel(), -0.04),
        };
        let mut felt = Felt::new(lanes.row(t), radius::CONTROL, fill)
            .height(0.5)
            .seed(hand(&[kind::ROW, n]));
        if chosen {
            felt = felt.stitch(look::accent()).inset(3.5);
        }
        pieces.push(felt.piece());
        if grid.is_some() {
            pieces.extend(beats(&lanes.columns(t), fill, [kind::ROW, n]));
        }
        for (i, tier) in tiers().enumerate() {
            let lit = if track.tiers().has(tier) { 1.0 } else { 0.0 };
            let salt = hand(&[kind::LED, n, i as u32]);
            pieces.push(plate::led(
                lanes.bead(t, i),
                tier_color(view.theme, tier),
                lit,
                salt,
            ));
        }
        if let Track::Notes(notes) = track {
            pieces.extend(
                LedRun::new(lanes.level(t), Axis::Across, |s| {
                    look::tint(look::accent(), look::GOOD, s)
                })
                .spacing(7.0, 2.0)
                .level(notes.level as f32)
                .glow(plate::Glow::Flat)
                .salt(hand(&[kind::LEVEL, n]))
                .pieces(),
            );
        }
        let Some(notes) = grid else {
            continue;
        };
        let focus = view.cursor(On::Steps).filter(|f| f.track == t);
        let focused = focus.and_then(|f| f.note(notes, On::Steps, view.span.res));
        for (k, note) in notes.notes.iter().enumerate() {
            let body = lanes.note(t, notes, note);
            let drum = note.degree.is_none();
            let shown = Shown {
                hovered: over(body.expand(2.0)),
                focused: focused == Some(k),
                bead: drum,
            };
            let r = if drum {
                body.width / 2.0
            } else {
                (BAR / 2.0).min(body.width / 2.0)
            };
            let tick = notes.start() + note.step;
            let hand = note_hand(t, tick, Row::of(note));
            pieces.push(note_clay(body, r, tone(t), note.vel, hand, shown));
        }
    }
    pieces
}

/// The overview's words and its cursor, and what a press on it says.
struct Overview<'a, Message> {
    moment: Rc<Moment>,
    view: View,
    on_action: Box<dyn Fn(Action) -> Message + 'a>,
}

/// What the overview keeps between events: the track whose level is held
/// (being dragged).
#[derive(Default)]
pub struct Held {
    level: Option<usize>,
}

impl<Message> Program<Message> for Overview<'_, Message> {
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
        let lanes = Lanes::local(bounds.size(), self.view.span);
        let say = |action| Some(canvas::Action::publish((self.on_action)(action)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let hit = lanes.hit(cursor.position_in(bounds)?, &self.moment)?;
                if let Hit::Level(track, _) = hit {
                    held.level = Some(track);
                }
                say(action(hit, &self.moment, &self.view))
            }
            mouse::Event::CursorMoved { .. } => {
                let track = held.level?;
                let x = cursor.position()?.x - bounds.x;
                let level = f64::from(share_across(lanes.level(track), x));
                say(Action::Edit(Edit::Level { track, level }))
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                held.level = None;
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
        let lanes = Lanes::local(bounds.size(), self.view.span);
        if self.moment.tracks().is_empty() {
            return vec![frame.into_geometry()];
        }
        // The header's words line up over the first row's.
        let foot = HEADER - 6.0;
        bar_numbers(&mut frame, &lanes.columns(0), foot);
        let small = (size::CAPTION - 1.0, look::font::label());
        for (i, tier) in tiers().enumerate() {
            write(
                &mut frame,
                tier.map_or("–", |t| t.spec().short),
                Point::new(lanes.bead(0, i).center_x(), foot),
                look::faint_ink(),
                small,
                (Alignment::Center, Vertical::Bottom),
            );
        }
        let level = lanes.level(0);
        write(
            &mut frame,
            "level",
            Point::new(level.x + level.width, foot),
            look::faint_ink(),
            small,
            (Alignment::Right, Vertical::Bottom),
        );
        for (t, track) in self.moment.tracks().iter().enumerate() {
            let name = lanes.name(t);
            let chosen = self.view.selected == Some(t);
            let (what, layer) = label(track);
            let said = match layer {
                Some(l) => format!("{what} · {l}"),
                None => what,
            };
            write(
                &mut frame,
                fitted(&said, name.width, size::BODY),
                name.position(),
                if chosen { look::ink() } else { look::dim_ink() },
                (size::BODY, look::font::row()),
                (Alignment::Left, Vertical::Top),
            );
            if track.grid().is_none() {
                let g = lanes.grid(t);
                write(
                    &mut frame,
                    fitted(&summary(track), g.width - 12.0, size::LABEL),
                    Point::new(g.x + 8.0, g.center_y()),
                    look::dim_ink(),
                    (size::LABEL, look::font::body()),
                    (Alignment::Left, Vertical::Center),
                );
            }
        }
        if let Some(f) = self.view.cursor(On::Steps) {
            if f.track < self.moment.tracks().len()
                && self.moment.tracks()[f.track].grid().is_some()
            {
                ring(&mut frame, lanes.cell(f.track, f.tick), self.view.keys);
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
        if held.level.is_some() {
            return mouse::Interaction::Grabbing;
        }
        let lanes = Lanes::local(bounds.size(), self.view.span);
        match cursor
            .position_in(bounds)
            .and_then(|at| lanes.hit(at, &self.moment))
        {
            Some(Hit::Level(..)) => mouse::Interaction::Grab,
            Some(_) => mouse::Interaction::Pointer,
            None => mouse::Interaction::default(),
        }
    }
}
