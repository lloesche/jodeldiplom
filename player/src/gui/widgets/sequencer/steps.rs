//! The overview ([`steps`]): a moment's tracks as rows of steps, a strip of
//! felt each, its beats sunk into it; its notes clay (a melodic track's
//! short bars at their height in the row, a drum's round beads). Left of
//! each row the track's name, its tiers as clay LEDs in their colours and
//! its level as a run of them. A press on a step adds or takes away a note
//! there ([`Edit::Toggle`]), on a tier's LED toggles it, on the level sets
//! it (dragged too), on the name chooses the track.

use iced::alignment::Vertical;
use iced::mouse::{self, Cursor};
use iced::widget::canvas::{self, Canvas, Frame, Geometry, Program};
use iced::widget::text::Alignment;
use iced::{Color, Element, Event, Fill, Point, Rectangle, Renderer, Size, Theme};

use super::model::{Edit, Moment, Note, DEGREES};
use super::{bar_numbers, beats, fitted, played, ring, tone, write, View};
use crate::gui::look::{self, radius, size};
use crate::gui::widgets::felt::plated;
use crate::gui::widgets::plate::{self, Axis, Clay, Felt, LedRun, Piece};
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
/// The level's run's width and height.
const LEVEL: Size = Size::new(58.0, 9.0);
/// A melodic note's bar's thickness.
const BAR: f32 = 7.0;
/// The tiers' short names, over their LEDs' column.
const TIER_MARKS: [&str; Tier::COUNT] = ["G", "Gr", "Aw", "Am", "D"];

/// The overview's height for `tracks` rows.
pub fn height(tracks: usize) -> f32 {
    HEADER + tracks as f32 * (ROW + GAP) - if tracks > 0 { GAP } else { 0.0 }
}

/// Where everything of the overview lies over `bounds`, `steps` long.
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

impl Lanes {
    /// The overview over `bounds`, of a moment `steps` long.
    pub fn new(bounds: Rectangle, steps: u16) -> Lanes {
        Lanes {
            bounds,
            steps: steps.max(1),
            label: (bounds.width * 0.24).clamp(176.0, 250.0),
        }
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

    /// Track `track`'s steps.
    pub fn grid(&self, track: usize) -> Rectangle {
        let row = self.row(track);
        Rectangle::new(
            Point::new(row.x + self.label, row.y + PAD * 0.75),
            Size::new((row.width - self.label - PAD).max(1.0), ROW - 1.5 * PAD),
        )
    }

    /// One step's width.
    pub fn step_width(&self) -> f32 {
        self.grid(0).width / f32::from(self.steps)
    }

    /// Where step `step` starts across.
    pub fn step_x(&self, step: u16) -> f32 {
        self.grid(0).x + f32::from(step) * self.step_width()
    }

    /// Track `track`'s cell for step `step`.
    pub fn cell(&self, track: usize, step: u16) -> Rectangle {
        let g = self.grid(track);
        Rectangle::new(
            Point::new(self.step_x(step), g.y),
            Size::new(self.step_width(), g.height),
        )
    }

    /// Where `note` of track `track` is drawn: a melodic note a bar over
    /// its steps at its degree's height in the row (degree 1 at the
    /// bottom, the last at the top), a drum's a bead in its step's middle.
    pub fn note(&self, track: usize, note: &Note, drum: bool) -> Rectangle {
        let g = self.grid(track);
        let w = self.step_width();
        if drum {
            let d = (w - 4.0).clamp(4.0, 16.0) * (0.75 + 0.25 * note.velocity.clamp(0.0, 1.0));
            let c = Point::new(self.step_x(note.step) + w / 2.0, g.center_y());
            return Rectangle::new(Point::new(c.x - d / 2.0, c.y - d / 2.0), Size::new(d, d));
        }
        let gap = (w * 0.12).clamp(1.0, 2.0);
        let share = f32::from(note.degree.clamp(1, DEGREES) - 1) / f32::from(DEGREES - 1);
        let y = g.y + g.height - BAR - share * (g.height - BAR);
        Rectangle::new(
            Point::new(self.step_x(note.step) + gap / 2.0, y),
            Size::new(f32::from(note.len) * w - gap, BAR),
        )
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
        let g = self.grid(track);
        if at.x >= g.x {
            let step = ((at.x - g.x) / self.step_width()).floor();
            return (step < f32::from(self.steps)).then_some(Hit::Step(track, step as u16));
        }
        let near = |r: Rectangle| r.expand(3.0).contains(at);
        if let Some(t) = (0..Tier::COUNT).find(|&i| near(self.bead(track, i))) {
            return Some(Hit::Tier(track, Tier::ALL[t]));
        }
        let level = self.level(track);
        if near(level) {
            return Some(Hit::Level(track, self.level_at(level, at.x)));
        }
        Some(Hit::Name(track))
    }

    /// The level at `x` across a level's run `level`.
    fn level_at(&self, level: Rectangle, x: f32) -> f32 {
        ((x - level.x) / level.width).clamp(0.0, 1.0)
    }
}

/// The overview of `moment` as `view` has it; what is pressed is said as
/// `on_edit` makes it of an [`Edit`].
pub fn steps<'a, Message: 'a>(
    moment: &'a Moment,
    view: View,
    on_edit: impl Fn(Edit) -> Message + 'a,
) -> Element<'a, Message> {
    let height = height(moment.tracks.len());
    let words = Canvas::new(Overview {
        moment,
        view,
        on_edit: Box::new(on_edit),
    })
    .width(Fill)
    .height(height);
    let recipe = move |bounds: Rectangle, cursor: Cursor| {
        pieces(&Lanes::new(bounds, moment.steps), moment, view, cursor)
    };
    plated(words, recipe).width(Fill).height(height).into()
}

/// The overview's felt and clay over `lanes`, the pointer at `cursor`.
pub fn pieces(lanes: &Lanes, moment: &Moment, view: View, cursor: Cursor) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let over = |r: Rectangle| cursor.position().is_some_and(|p| r.contains(p));
    for (t, track) in moment.tracks.iter().enumerate() {
        let salt = t as u32 * 31 + 7;
        let chosen = view.selected == Some(t);
        let row = lanes.row(t);
        let fill = if chosen {
            look::raised()
        } else {
            look::panel()
        };
        let mut felt = Felt::new(row, radius::CONTROL, fill).height(0.5).salt(salt);
        if chosen {
            felt = felt.stitch(look::accent()).inset(3.5);
        }
        pieces.push(felt.piece());
        pieces.extend(beats(lanes.grid(t), moment.steps, fill, salt));
        for (i, tier) in Tier::ALL.into_iter().enumerate() {
            let lit = if track.tiers.has(tier) { 1.0 } else { 0.0 };
            let salt = salt.wrapping_mul(13).wrapping_add(i as u32);
            pieces.push(plate::led(lanes.bead(t, i), tier_color(tier), lit, salt));
        }
        pieces.extend(
            LedRun::new(lanes.level(t), Axis::Across, |s| {
                look::tint(look::accent(), look::GOOD, s)
            })
            .spacing(7.0, 2.0)
            .level(track.level)
            .glow(plate::Glow::Flat)
            .salt(salt)
            .pieces(),
        );
        let focused = view.focus.filter(|f| f.track == t);
        let tone = tone(t);
        for (k, note) in track.notes.iter().enumerate() {
            let body = lanes.note(t, note, track.drum);
            let on = focused
                .is_some_and(|f| note.covers(f.step) && (track.drum || note.degree == f.degree));
            let r = if track.drum {
                body.width / 2.0
            } else {
                BAR / 2.0
            };
            let mut clay = Clay::new(body, r, played(tone, note.velocity))
                .height(if track.drum { 0.7 } else { 0.55 })
                .hover(if over(body.expand(2.0)) { 1.0 } else { 0.0 })
                .salt(salt.wrapping_mul(7).wrapping_add(k as u32));
            if on {
                clay = clay.glow(look::glow(0.9)).height(1.0);
            }
            if track.drum {
                clay = clay.bead();
            }
            pieces.push(clay.piece());
        }
    }
    pieces
}

/// The overview's words and its cursor, and what a press on it says.
struct Overview<'a, Message> {
    moment: &'a Moment,
    view: View,
    on_edit: Box<dyn Fn(Edit) -> Message + 'a>,
}

/// What the overview keeps between events: a level being dragged.
#[derive(Default)]
pub struct Held {
    /// The track whose level is held.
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
        let lanes = Lanes::new(Rectangle::with_size(bounds.size()), self.moment.steps);
        let say = |edit| Some(canvas::Action::publish((self.on_edit)(edit)).and_capture());
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                let edit = match lanes.hit(at, self.moment.tracks.len())? {
                    Hit::Name(track) => Edit::Select { track },
                    Hit::Tier(track, tier) => Edit::Tier { track, tier },
                    Hit::Level(track, level) => {
                        held.level = Some(track);
                        Edit::Level { track, level }
                    }
                    Hit::Step(track, step) => Edit::Toggle {
                        track,
                        step,
                        degree: None,
                    },
                };
                say(edit)
            }
            mouse::Event::CursorMoved { .. } => {
                let track = held.level?;
                let p = cursor.position()?;
                let level = lanes.level(track);
                let x = p.x - bounds.x;
                say(Edit::Level {
                    track,
                    level: lanes.level_at(level, x),
                })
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
        let lanes = Lanes::new(Rectangle::with_size(bounds.size()), self.moment.steps);
        if self.moment.tracks.is_empty() {
            return vec![frame.into_geometry()];
        }
        // The header's words line up over the first row's.
        let first = 0;
        bar_numbers(
            &mut frame,
            lanes.grid(first),
            self.moment.steps,
            HEADER - 6.0,
        );
        for (i, mark) in TIER_MARKS.iter().enumerate() {
            let b = lanes.bead(first, i);
            write(
                &mut frame,
                *mark,
                Point::new(b.center_x(), HEADER - 6.0),
                look::faint_ink(),
                (size::CAPTION - 1.0, look::font::label()),
                (Alignment::Center, Vertical::Bottom),
            );
        }
        let level = lanes.level(first);
        write(
            &mut frame,
            "level",
            Point::new(level.x + level.width, HEADER - 6.0),
            look::faint_ink(),
            (size::CAPTION - 1.0, look::font::label()),
            (Alignment::Right, Vertical::Bottom),
        );
        for (t, track) in self.moment.tracks.iter().enumerate() {
            let name = lanes.name(t);
            let chosen = self.view.selected == Some(t);
            write(
                &mut frame,
                fitted(&track.name, name.width, size::BODY),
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
        let lanes = Lanes::new(Rectangle::with_size(bounds.size()), self.moment.steps);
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

/// The colour a tier's LED is lit in: the tier's own.
pub fn tier_color(tier: Tier) -> Color {
    let [r, g, b] = tier.spec().color;
    Color::from_rgb(r, g, b)
}
