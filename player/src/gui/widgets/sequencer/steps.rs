//! The overview ([`steps`]): a moment's tracks as rows of steps, a strip of
//! felt each, its beats sunk into it; its notes clay (a melodic track's
//! short bars at their height in the row, a chord's close degrees one
//! taller piece over their heights; a drum's round beads). Left of each row the track's
//! instrument, its tiers as clay LEDs in the theme's tier colours and its
//! level as a run of them. A press on a step adds or takes away the notes
//! there ([`Reach::Step`]), on a tier's LED toggles it, on the level sets
//! it (dragged too), on the name chooses the track ([`action`]).

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Program};
use iced::widget::text::Alignment;
use iced::{Color, Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme};

use super::model::{Edit, Moment, Note, Reach, Track, DEGREES};
use super::{
    bar_numbers, beats, fitted, hand, kind, note_clay, note_hand, ring, tone, write, Action,
    Columns, Shown, View,
};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{self, Axis, Felt, LedRun, Piece};
use crate::tiers::Tier;

/// The bar numbers' strip over the rows, in points.
const HEADER: f32 = 24.0;
/// A row's height, in points.
pub const ROW: f32 = 54.0;
/// Between two rows.
const GAP: f32 = 6.0;
/// The room round a row's steps inside its felt.
const PAD: f32 = 8.0;
/// A tier's LED's side, and the room between two.
const BEAD: f32 = 13.0;
const BEAD_GAP: f32 = 8.0;
/// The level's run's width (at most) and height.
const LEVEL: Size = Size::new(58.0, 9.0);
/// A melodic note's bar's thickness.
const BAR: f32 = 7.0;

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
    steps: u16,
    /// The names' column's width.
    label: f32,
}

/// What a point of the overview is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// A track's name.
    Name(usize),
    /// A track's tier's LED.
    Tier(usize, Tier),
    /// A track's level, at that share.
    Level(usize, f32),
    /// A track's step.
    Step(usize, u16),
}

/// What a press on `hit` says, a note added going on `view`'s degree.
pub fn action(hit: Hit, view: &View) -> Action {
    match hit {
        Hit::Name(track) => Action::Select { track },
        Hit::Tier(track, tier) => Action::Edit(Edit::Tier { track, tier }),
        Hit::Level(track, level) => Action::Edit(Edit::Level { track, level }),
        Hit::Step(track, step) => Action::Edit(Edit::Toggle {
            track,
            step,
            degree: view.degree,
            reach: Reach::Step,
        }),
    }
}

/// The share of `run` across at `x` (0 to 1).
pub fn share_across(run: Rectangle, x: f32) -> f32 {
    ((x - run.x) / run.width).clamp(0.0, 1.0)
}

impl Lanes {
    /// The overview laid over `bounds` in the window, of a moment `steps`
    /// long.
    pub fn window(bounds: Rectangle, steps: u16) -> Lanes {
        Lanes {
            bounds,
            steps: steps.max(1),
            label: (bounds.width * 0.24).clamp(176.0, 250.0),
        }
    }

    /// The overview in its canvas's own frame, `size` large.
    pub fn local(size: Size, steps: u16) -> Lanes {
        Lanes::window(Rectangle::with_size(size), steps)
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
        Columns::new(self.grid(track), self.steps)
    }

    /// Track `track`'s cell for step `step`.
    pub fn cell(&self, track: usize, step: u16) -> Rectangle {
        let (g, c) = (self.grid(track), self.columns(track));
        Rectangle::new(Point::new(c.x(step), g.y), Size::new(c.width(), g.height))
    }

    /// Where `note` of track `track` is drawn: a melodic note a bar over
    /// its steps at its degree's height in the row (degree 1 at the
    /// bottom, the last at the top), a drum's a bead in its step's middle.
    pub fn note(&self, track: usize, note: &Note, drum: bool) -> Rectangle {
        let (g, c) = (self.grid(track), self.columns(track));
        if drum {
            let v = note.velocity.clamp(0.0, 1.0);
            let d = (c.width() - 4.0).clamp(4.0, 16.0) * (0.75 + 0.25 * v);
            let middle = c.x(note.step) + c.width() / 2.0;
            return Rectangle::new(
                Point::new(middle - d / 2.0, g.center_y() - d / 2.0),
                Size::new(d, d),
            );
        }
        let share = f32::from(note.degree.clamp(1, DEGREES) - 1) / f32::from(DEGREES - 1);
        let (x, width) = c.bar(note.step, note.len);
        let y = g.y + g.height - BAR - share * (g.height - BAR);
        Rectangle::new(Point::new(x, y), Size::new(width, BAR))
    }

    /// Where `notes` (one alone, or a run of a chord's: on one step, close
    /// degrees, [`shapes`]) of track `track` are drawn: one piece over all
    /// their heights, as long as the longest.
    pub fn shape(&self, track: usize, notes: &[Note], drum: bool) -> Rectangle {
        notes
            .iter()
            .map(|n| self.note(track, n, drum))
            .reduce(|a, b| a.union(&b))
            .unwrap_or_default()
    }

    /// Track `track`'s name's place: its row's first line.
    fn name(&self, track: usize) -> Rectangle {
        let row = self.row(track);
        Rectangle::new(
            Point::new(row.x + 14.0, row.y + 6.0),
            Size::new(self.label - 28.0, 20.0),
        )
    }

    /// Track `track`'s LED for the tier at `index` (Good's 0).
    pub fn bead(&self, track: usize, index: usize) -> Rectangle {
        let row = self.row(track);
        Rectangle::new(
            Point::new(
                row.x + 14.0 + index as f32 * (BEAD + BEAD_GAP),
                row.y + ROW - 10.0 - BEAD,
            ),
            Size::new(BEAD, BEAD),
        )
    }

    /// Track `track`'s level's run: at the names' column's right, clear
    /// of the tiers' LEDs (shorter where the column is narrow).
    pub fn level(&self, track: usize) -> Rectangle {
        let row = self.row(track);
        let first = self.bead(track, 0);
        let last = self.bead(track, Tier::COUNT - 1);
        let right = row.x + self.label - 16.0;
        let x = (right - LEVEL.width).max(last.x + last.width + 12.0);
        Rectangle::new(
            Point::new(x, first.center_y() - LEVEL.height / 2.0),
            Size::new((right - x).max(LEVEL.height), LEVEL.height),
        )
    }

    /// What `at` is on, if anything.
    pub fn hit(&self, at: Point, tracks: usize) -> Option<Hit> {
        let track = (0..tracks).find(|&t| self.row(t).contains(at))?;
        if at.x >= self.grid(track).x {
            return self.columns(track).at(at.x).map(|s| Hit::Step(track, s));
        }
        let near = |r: Rectangle| r.expand(3.0).contains(at);
        if let Some(t) = (0..Tier::COUNT).find(|&i| near(self.bead(track, i))) {
            return Some(Hit::Tier(track, Tier::ALL[t]));
        }
        let level = self.level(track);
        if near(level) {
            return Some(Hit::Level(track, share_across(level, at.x)));
        }
        Some(Hit::Name(track))
    }
}

/// How many degrees apart two notes' bars in a row still touch (a degree
/// lies under three points apart there, a bar seven high).
fn touching() -> u8 {
    let degree = (ROW - 1.5 * PAD - BAR) / f32::from(DEGREES - 1);
    ((BAR + 1.5) / degree).floor() as u8
}

/// `track`'s notes as they are drawn: a chord's (notes on one step) in
/// runs of degrees whose bars would touch, each run one piece as long as
/// its longest note, so a wide chord (1 and 15) keeps its degrees apart
/// and a close one never smears into one bar; others each alone (a drum's
/// always). Its notes are in order, so a step's lie side by side, from the
/// lowest degree up.
pub fn shapes(track: &Track, drum: bool) -> impl Iterator<Item = &[Note]> {
    let close = touching();
    track
        .notes
        .chunk_by(move |a, b| !drum && a.step == b.step && b.degree - a.degree <= close)
}

/// The overview of `moment` as `view` has it; what is pressed is said as
/// `on_action` makes it of an [`Action`].
pub fn steps<'a, Message: 'a>(
    moment: &'a Moment,
    view: View<'a>,
    on_action: impl Fn(Action) -> Message + 'a,
) -> Element<'a, Message> {
    let height = height(moment.tracks.len());
    let words = Canvas::new(Overview {
        moment,
        view,
        on_action: Box::new(on_action),
    })
    .width(Fill)
    .height(height);
    let recipe = move |bounds: Rectangle, cursor: Cursor| {
        pieces(&Lanes::window(bounds, moment.steps), moment, &view, cursor)
    };
    plated(words, recipe).width(Fill).height(height).into()
}

/// The overview's felt and clay over `lanes` (the window's frame), the
/// pointer at `cursor`.
pub fn pieces(lanes: &Lanes, moment: &Moment, view: &View, cursor: Cursor) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    for (t, track) in moment.tracks.iter().enumerate() {
        let n = t as u32;
        let chosen = view.selected == Some(t);
        let fill = if chosen {
            look::raised()
        } else {
            look::panel()
        };
        let mut felt = Felt::new(lanes.row(t), radius::CONTROL, fill)
            .height(0.5)
            .seed(hand(&[kind::ROW, n]));
        if chosen {
            felt = felt.stitch(look::accent()).inset(3.5);
        }
        pieces.push(felt.piece());
        pieces.extend(beats(&lanes.columns(t), fill, [kind::ROW, n]));
        for (i, tier) in Tier::ALL.into_iter().enumerate() {
            let [r, g, b] = view.theme.color(tier);
            let lit = if track.tiers.has(tier) { 1.0 } else { 0.0 };
            let salt = hand(&[kind::LED, n, i as u32]);
            pieces.push(plate::led(
                lanes.bead(t, i),
                Color::from_rgb(r, g, b),
                lit,
                salt,
            ));
        }
        pieces.extend(
            LedRun::new(lanes.level(t), Axis::Across, |s| {
                look::tint(look::accent(), look::GOOD, s)
            })
            .spacing(7.0, 2.0)
            .level(track.level)
            .glow(plate::Glow::Flat)
            .salt(hand(&[kind::LEVEL, n]))
            .pieces(),
        );
        let drum = view.drum(track);
        let focus = view.focus.filter(|f| f.track == t);
        for notes in shapes(track, drum) {
            let first = notes[0];
            let body = lanes.shape(t, notes, drum);
            let focused = focus.is_some_and(|f| {
                notes
                    .iter()
                    .any(|n| n.covers(f.step) && (drum || n.degree == f.degree))
            });
            let shown = Shown {
                hovered: over(body.expand(2.0)),
                focused,
                bead: drum,
            };
            let r = if drum { body.width / 2.0 } else { BAR / 2.0 };
            let hand = note_hand(t, first.step, first.degree);
            pieces.push(note_clay(body, r, tone(t), first.velocity, hand, shown));
        }
    }
    pieces
}

/// The overview's words and its cursor, and what a press on it says.
struct Overview<'a, Message> {
    moment: &'a Moment,
    view: View<'a>,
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
        let lanes = Lanes::local(bounds.size(), self.moment.steps);
        let say = |action| Some(canvas::Action::publish((self.on_action)(action)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let hit = lanes.hit(cursor.position_in(bounds)?, self.moment.tracks.len())?;
                if let Hit::Level(track, _) = hit {
                    held.level = Some(track);
                }
                say(action(hit, &self.view))
            }
            mouse::Event::CursorMoved { .. } => {
                let track = held.level?;
                let x = cursor.position()?.x - bounds.x;
                let level = share_across(lanes.level(track), x);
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
        let lanes = Lanes::local(bounds.size(), self.moment.steps);
        if self.moment.tracks.is_empty() {
            return vec![frame.into_geometry()];
        }
        // The header's words line up over the first row's.
        let foot = HEADER - 6.0;
        bar_numbers(&mut frame, &lanes.columns(0), foot);
        let small = (size::CAPTION - 1.0, look::font::label());
        for (i, tier) in Tier::ALL.into_iter().enumerate() {
            write(
                &mut frame,
                tier.spec().short,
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
        for (t, track) in self.moment.tracks.iter().enumerate() {
            let name = lanes.name(t);
            let chosen = self.view.selected == Some(t);
            write(
                &mut frame,
                fitted(&track.instrument, name.width, size::BODY),
                name.position(),
                if chosen { look::ink() } else { look::dim_ink() },
                (size::BODY, look::font::row()),
                (Alignment::Left, Vertical::Top),
            );
        }
        if let Some(f) = self.view.focus {
            if f.track < self.moment.tracks.len() && f.step < self.moment.steps {
                ring(&mut frame, lanes.cell(f.track, f.step));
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
        let lanes = Lanes::local(bounds.size(), self.moment.steps);
        match cursor
            .position_in(bounds)
            .and_then(|at| lanes.hit(at, self.moment.tracks.len()))
        {
            Some(Hit::Level(..)) => mouse::Interaction::Grab,
            Some(_) => mouse::Interaction::Pointer,
            None => mouse::Interaction::default(),
        }
    }
}
