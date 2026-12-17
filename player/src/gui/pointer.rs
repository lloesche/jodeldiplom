//! The pointer: what a widget's press holds ([`Grab`]), followed wherever
//! the pointer goes; and the wheel, for every widget alike, by whole steps
//! ([`Wheel`]).
//!
//! The widgets only say what the pointer does over them; this is the one
//! owner of what is held. A button is let go of wherever the pointer is
//! (the window hears every release, whichever widget it was over), and a
//! release with nothing held is dropped.

use iced::mouse::ScrollDelta;
use iced::{Point, Rectangle};

use crate::app::App;
use crate::core::desk::Channel;
use crate::core::history::Gesture;
use crate::core::karaoke::edit::labels::{LabelAct, LabelKind, Seen};
use crate::core::karaoke::edit::stretch::StretchAct;
use crate::core::karaoke::edit::{inspect::Act as Inspect, Clip, EditAct, Hear};
use crate::core::lanes::{self, Block};
use crate::core::lyric_edit::Part;
use crate::core::sequencer::grid::GridAction;
use crate::core::sequencer::SeqAction;
use crate::core::shader_tab::{KnobRef, ShaderAction};
use crate::core::sliders::Slider;
use crate::core::story_tab::StoryAction;
use crate::core::synth_tab::{self, SynthAction};
use crate::core::timeview::{self, PanInput, PanOf};
use crate::core::transition::viewport;
use crate::core::{Action, State};

/// A mouse button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseButton {
    /// The main button.
    Left,
    /// The secondary button.
    Right,
    /// The wheel button.
    Middle,
}
use crate::gui::stage::Axis;
use crate::gui::stage_view::StageView;
use crate::gui::widgets::piano;

/// Where a chip carried from the labels' palette is let go of to place a
/// label: the pill box's glass in the window's points, and Edit Mode's time
/// map, as the stage drew them last ([`crate::gui::stage_view::StageView::label_drop`]).
pub type Drop = (Rectangle, Axis);

/// What a widget's press holds until its button is let go of: the
/// pointer's moves anywhere in the window go to it, and its release lands
/// it, each turned into the core's actions by what it holds. Its bounds
/// are in the window's points, as the widget was laid out when pressed.
#[derive(Clone, Debug, PartialEq)]
pub enum Grab {
    /// The seek bar's track: the share across it under the pointer is
    /// where a drag would go, sought on release.
    Seek(Rectangle),
    /// A queue row (its click told apart, [`Action::ClickRow`]): the
    /// track goes to the row under the pointer as it moves. `rows` is
    /// where the rows in view are, the first at its top, each `row`
    /// points high.
    QueueRow {
        /// The rows in view.
        rows: Rectangle,
        /// A row's height.
        row: f32,
    },
    /// A Transition block's lanes (`bounds`, their width the span shown):
    /// the cursor goes to the beat under the pointer, and, dragged, bars
    /// are selected to the beat it is over across them.
    Lanes {
        /// The block.
        block: Block,
        /// Where its lanes are.
        bounds: Rectangle,
    },
    /// Edit Mode's lanes (the pill lane, the waveform, Inspect's rows: one
    /// time map, [`Axis`]) held with the secondary button: dragged, the
    /// view pans; a click hears the word or the label pressed (the mix, or
    /// with shift held as it is pressed the voice alone), else seeks there.
    EditPan {
        /// The time map as pressed.
        axis: Axis,
        /// Where across it was pressed.
        from: f32,
        /// A click here hears this word or label instead.
        clip: Option<Clip>,
    },
    /// A label in the pill box pressed at `from` (laid by `axis`): held by
    /// what of it the stage found there (as a word's bubble is); dragged
    /// across (past [`SLOP`]), it follows the pointer.
    Label {
        /// Edit Mode's time map.
        axis: Axis,
        /// Where it was pressed.
        from: Point,
        /// The label pressed.
        label: usize,
        /// What of it.
        part: Part,
    },
    /// A kind's chip on the labels' palette (`chip`, in the window's
    /// points) picked up at `from`: carried as the chip lies under the
    /// pointer; over the pill box's glass as the label it would place
    /// there, as long as the chip is wide at the zoom there, by the glass
    /// and the time map as drawn now ([`carried`]); let go of there, that
    /// label placed.
    LabelKind {
        /// The kind.
        kind: LabelKind,
        /// The chip as it lay on the palette.
        chip: Rectangle,
        /// Where it was picked up.
        from: Point,
    },
    /// Edit Mode's waveform or one of Inspect's rows pressed with the main
    /// button, on the stretch marked
    /// ([`crate::core::karaoke::edit::stretch`]) or off it ([`Pressed`]).
    /// Dragged (past [`SLOP`]), by the time map and the pill lane as drawn
    /// now ([`Shown`]): an edge to where the pointer is, the stretch carried
    /// from inside it (over the pill lane's glass, or not), a new one drawn
    /// from the time pressed; a click: on it heard again, off it on a word of
    /// an aligner's row that word's stretch marked and heard, else none
    /// marked.
    Stretch(Box<StretchGrab>),
    /// A Transition view held with the secondary button. A release
    /// within the click tolerance seeks to the initial press.
    Pan {
        /// The view.
        of: PanOf,
        /// Where its lanes, its whole track or its lane are.
        bounds: Rectangle,
    },
    /// A slider of the Karaoke tab or of Karaoke mode's controls, its
    /// track: set to the share across it under the pointer, as pressed and
    /// as it moves (landing on its finest step, [`crate::core::sliders::Slider::unit`]).
    Slider(Slider, Rectangle),
    /// A word's bubble on Karaoke mode's stage in Edit Mode, by its start,
    /// middle or end (the `word`th of the `line`th line with words),
    /// pressed at `from`: selected and held as pressed, then dragged by as
    /// far as the pointer goes from there (past [`SLOP`]): across, `secs`
    /// seconds a point later where it was pressed (the lane's own speed
    /// there); up and down, the lane's pitch scale `high` points from its
    /// middle to its top.
    KaraokeWord {
        /// The line, among those with words.
        line: usize,
        /// The word in it.
        word: usize,
        /// What of it.
        part: Part,
        /// Where it was pressed.
        from: Point,
        /// Seconds a point across (less than none on a lane running right
        /// to left).
        secs: f32,
        /// Points from the lane's middle pitch to its top.
        high: f32,
    },
    /// A parameter's slider on the Synth tab (its place in the patch's
    /// parameters), its track: set to the share across it under the
    /// pointer, as pressed and as it moves.
    SynthKnob(usize, Rectangle),
    /// A slider of a setting of the Sequencer tab's track chosen
    /// (off the grid), its track: set to the share across it under the
    /// pointer.
    SeqKnob(usize, Rectangle),
    /// A slider on the Shader tab (a slot of the selected pass: its value
    /// or its driver's amount), its track: set to the share across it under
    /// the pointer.
    ShaderKnob(KnobRef, Rectangle),
    /// The Synth tab's keyboard (its bounds): the key under the pointer
    /// sounds while it is held, the pointer sliding from key to key.
    Piano(Rectangle),
    /// The Story tab's viewer (its bounds), pressed at `from`: the camera
    /// turned about the scene's middle (the main button) or moved across
    /// (the secondary, pan) by how far the pointer is from there.
    Scene {
        /// Moved across, else turned.
        pan: bool,
        /// Where the viewer is.
        bounds: Rectangle,
        /// Where it was pressed.
        from: Point,
    },
}

/// What a press on Edit Mode's waveform or rows holds ([`Grab::Stretch`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StretchGrab {
    /// Where it was pressed.
    pub from: Point,
    /// The time there, seconds into the song (by the time map as pressed).
    pub at: f64,
    /// What of the stretch marked it is on.
    pub pressed: Pressed,
}

/// What of the stretch marked a press is on ([`StretchGrab`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Pressed {
    /// Its start's or its end's edge, so many seconds from the press: it
    /// stays that far from the pointer as it is dragged.
    Edge(Part, f64),
    /// Inside it: carried.
    Inside,
    /// Off it: a new one drawn; clicked, the word of an aligner's row under
    /// it (its start and its end, and its text) marked, else none.
    Outside(Option<((f64, f64), String)>),
}

/// Edit Mode's lanes as the frame shows them now (the song plays, the
/// wheel zooms while a drag goes on): its time map and the pill lane's
/// glass, in the window's points; none out of Edit Mode.
#[derive(Clone, Debug, Default)]
pub struct Shown {
    /// The time map.
    pub axis: Option<Axis>,
    /// The pill lane's glass.
    pub lane: Option<Rectangle>,
}

impl Grab {
    /// Edit Mode's lanes held with the secondary button at `at`, by their
    /// time map `axis` (the window's points): dragged, the view pans; let go
    /// of where it was pressed, the word `word` heard, else the song sought
    /// to the time there.
    pub fn edit_pan(axis: Axis, at: Point, clip: Option<Clip>) -> Grab {
        Grab::EditPan {
            axis,
            from: at.x,
            clip,
        }
    }

    /// The button that holds it.
    fn button(&self) -> MouseButton {
        match *self {
            Grab::Seek(_)
            | Grab::QueueRow { .. }
            | Grab::Lanes { .. }
            | Grab::Slider(..)
            | Grab::KaraokeWord { .. }
            | Grab::Label { .. }
            | Grab::LabelKind { .. }
            | Grab::Stretch(_)
            | Grab::SynthKnob(..)
            | Grab::SeqKnob(..)
            | Grab::ShaderKnob(..)
            | Grab::Piano(_) => MouseButton::Left,
            Grab::Pan { .. } | Grab::EditPan { .. } => MouseButton::Right,
            Grab::Scene { pan: true, .. } => MouseButton::Right,
            Grab::Scene { pan: false, .. } => MouseButton::Left,
        }
    }

    /// What the press at `at` does (a queue row's click is told by the
    /// row itself).
    fn pressed(&self, at: Point, state: &State) -> Option<Action> {
        match *self {
            Grab::Seek(_)
            | Grab::Slider(..)
            | Grab::SynthKnob(..)
            | Grab::SeqKnob(..)
            | Grab::ShaderKnob(..)
            | Grab::Piano(_) => self.moved(at, state, &Shown::default()),
            Grab::QueueRow { .. } | Grab::Stretch(_) => None,
            Grab::Scene { pan, .. } => Some(Action::Story(StoryAction::Hold { pan })),
            Grab::Lanes { block, bounds } => Some(Action::TransitionPoint {
                block,
                time: lanes_time(state, block, bounds, at),
                extend: false,
            }),
            Grab::EditPan { .. } => Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::PanStart))),
            Grab::Pan { of, bounds } => Some(Action::Pan {
                of,
                input: PanInput::Start {
                    at: at.x,
                    width: bounds.width,
                },
            }),
            Grab::KaraokeWord {
                line, word, part, ..
            } => Some(Action::KaraokeEdit(EditAct::Hold { line, word, part })),
            Grab::Label {
                ref axis,
                label,
                part,
                ..
            } => Some(Action::KaraokeEdit(EditAct::Label(LabelAct::Press {
                time: axis.time(at.x),
                label,
                part,
            }))),
            Grab::LabelKind { kind, .. } => {
                Some(Action::LabelsSeen(Seen::Carry { kind, over: None }))
            }
        }
    }

    /// What a click pressed at `at` does, let go of where it was pressed
    /// (a pan's: the playhead to the time there, as that view's main
    /// button seeks; the next track's view goes there; on Edit Mode's lanes,
    /// a word or a label heard as `hear` asks, the keys held as it was
    /// pressed).
    fn clicked(&self, at: Point, state: &State, hear: Hear) -> Option<Action> {
        let edit = |what| Some(Action::KaraokeEdit(what));
        match self {
            Grab::Stretch(s) => edit(EditAct::Stretch(match &s.pressed {
                Pressed::Edge(..) | Pressed::Inside => StretchAct::Play(hear),
                Pressed::Outside(Some((span, text))) => StretchAct::Word {
                    span: *span,
                    text: text.clone(),
                    hear,
                },
                Pressed::Outside(None) => StretchAct::Clear,
            })),
            Grab::EditPan {
                axis, from, clip, ..
            } => edit(match *clip {
                Some(clip) => EditAct::Listen(clip, hear),
                None => EditAct::Inspect(Inspect::Jump(axis.time(*from))),
            }),
            Grab::Pan {
                of:
                    PanOf {
                        block,
                        overview: false,
                    },
                bounds,
            } => Some(Action::TransitionJump {
                block: *block,
                time: lanes_time(state, *block, *bounds, at),
                ease: true,
            }),
            Grab::Pan {
                of:
                    PanOf {
                        block,
                        overview: true,
                    },
                bounds,
            } => {
                let length = lanes::rhythmed(state, *block).map_or(0.0, |r| r.length());
                Some(Action::TransitionJump {
                    block: *block,
                    time: share_across(*bounds, at) * length,
                    ease: true,
                })
            }
            _ => None,
        }
    }
    /// What the pointer at `at` does while it holds, Edit Mode's lanes as
    /// the frame shows them now (`shown`).
    pub fn moved(&self, at: Point, state: &State, shown: &Shown) -> Option<Action> {
        match *self {
            Grab::Seek(track) => Some(Action::SeekDrag(share_across(track, at))),
            Grab::QueueRow { rows, row } => {
                if !rows.contains(at) || row <= 0.0 {
                    return None;
                }
                let index = state.queue.scroll + ((at.y - rows.y) / row) as usize;
                (index < state.queue.paths.len()).then_some(Action::QueueDrag(index))
            }
            Grab::Lanes { block, bounds } => {
                // Only to another beat: a hand's tremble between the two
                // presses of a double click selects nothing.
                let time = lanes_time(state, block, bounds, at);
                let a = &lanes::rhythmed(state, block)?.analysis;
                let cursor = viewport::cursor(state, block, state.heard());
                (a.beat_at(time).unwrap_or(0) != cursor?).then_some(Action::TransitionPoint {
                    block,
                    time,
                    extend: true,
                })
            }
            // The time pressed stays under the pointer: the time held at
            // the usual playhead as far the other way, by the map as
            // pressed.
            Grab::EditPan { ref axis, from, .. } => {
                let focus = axis.time(axis.head() + (from - at.x));
                Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::PanTo(focus))))
            }
            // A tremble of a few points is no drag, as on a word.
            Grab::Label { ref axis, from, .. } => left(from, at)
                .then(|| Action::KaraokeEdit(EditAct::Label(LabelAct::Drag(axis.time(at.x))))),
            // Carried by the pointer's own ([`PointerState::moved`]).
            Grab::LabelKind { .. } => None,
            // A tremble of a few points is no drag: it may yet be a click.
            Grab::Stretch(ref s) => {
                if !left(s.from, at) {
                    return None;
                }
                let now = || Some(shown.axis.as_ref()?.time(at.x));
                let what = match s.pressed {
                    Pressed::Edge(part, by) => StretchAct::Edge(part, now()? + by),
                    Pressed::Inside => {
                        StretchAct::Carry(shown.lane.is_some_and(|g| g.contains(at)))
                    }
                    Pressed::Outside(_) => StretchAct::Draw(s.at, now()?),
                };
                Some(Action::KaraokeEdit(EditAct::Stretch(what)))
            }
            Grab::Pan { of, .. } => Some(Action::Pan {
                of,
                input: PanInput::To(at.x),
            }),
            Grab::Slider(slider, track) => Some(Action::KaraokeSlide {
                slider,
                share: share_across(track, at),
            }),
            Grab::KaraokeWord {
                from, secs, high, ..
            } => {
                // A tremble of a few points is no drag.
                let (dx, dy) = (at.x - from.x, at.y - from.y);
                left(from, at).then(|| {
                    Action::KaraokeEdit(EditAct::Drag {
                        secs: f64::from(dx * secs),
                        up: f64::from(-dy / high.max(1.0)),
                        across: dx.abs() >= dy.abs(),
                    })
                })
            }
            Grab::SynthKnob(knob, track) => Some(Action::Synth(SynthAction::Slide {
                knob,
                share: share_across(track, at) as f32,
            })),
            Grab::SeqKnob(k, track) => Some(Action::Sequencer(SeqAction::Grid(GridAction::Knob {
                k,
                share: share_across(track, at),
            }))),
            Grab::ShaderKnob(at_knob, track) => Some(Action::Shader(ShaderAction::Set {
                at: at_knob,
                share: share_across(track, at) as f32,
            })),
            Grab::Piano(keys) => {
                let key = piano::key_at(keys, synth_tab::KEYS / 12, at);
                let note = key.map(|k| synth_tab::key_note(state.synth.octave, k));
                (note != state.synth.mouse).then_some(Action::Synth(SynthAction::Press(note)))
            }
            Grab::Scene { bounds, from, .. } => Some(Action::Story(StoryAction::Drag([
                (at.x - from.x) / bounds.width.max(1.0),
                (at.y - from.y) / bounds.height.max(1.0),
            ]))),
        }
    }

    /// What letting go at `at` does, the keys held as it was pressed
    /// (`hear`: what a stretch drawn is heard with).
    fn released(&self, at: Point, hear: Hear) -> Option<Action> {
        match *self {
            Grab::Seek(track) => Some(Action::SeekTo(share_across(track, at))),
            Grab::QueueRow { .. } => Some(Action::QueueDragEnd),
            Grab::Lanes { .. } => None,
            Grab::EditPan { .. } => Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::PanEnd))),
            Grab::Pan { of, .. } => Some(Action::Pan {
                of,
                input: PanInput::End,
            }),
            Grab::Slider(..) => Some(Action::KaraokeSlideEnd),
            Grab::KaraokeWord { .. } => Some(Action::KaraokeEdit(EditAct::Drop)),
            Grab::Label { .. } => Some(Action::KaraokeEdit(EditAct::Drop)),
            // Let go of by the pointer's own ([`PointerState::up`]).
            Grab::LabelKind { .. } => None,
            // A stretch drawn heard; one carried let go of; an edge, nothing.
            Grab::Stretch(ref s) => match s.pressed {
                Pressed::Outside(_) => Some(StretchAct::Drawn(hear)),
                Pressed::Inside => Some(StretchAct::Let),
                Pressed::Edge(..) => None,
            }
            .map(|a| Action::KaraokeEdit(EditAct::Stretch(a))),
            Grab::SynthKnob(..) => Some(Action::Synth(SynthAction::SlideEnd)),
            Grab::SeqKnob(..) => Some(Action::Sequencer(SeqAction::Grid(GridAction::KnobEnd))),
            Grab::ShaderKnob(..) => Some(Action::Shader(ShaderAction::SlideEnd)),
            Grab::Piano(_) => Some(Action::Synth(SynthAction::Press(None))),
            Grab::Scene { .. } => Some(Action::Story(StoryAction::Release)),
        }
    }

    /// Whether the core took the press (with nothing to seek, no drag
    /// starts; a row is held on the queue's side): it holds on only then.
    fn taken(&self, state: &State) -> bool {
        match *self {
            Grab::Seek(_) => state.seek_drag.is_some(),
            Grab::QueueRow { .. } => state.queue.dragging,
            Grab::Lanes { block, .. } => lanes::rhythmed(state, block).is_some(),
            Grab::EditPan { .. } => crate::core::karaoke::edit::edit_mode(state)
                .is_some_and(|e| e.inspector.view.panning()),
            Grab::Pan { of, .. } => timeview::panning(state, of),
            Grab::Slider(..) => state.karaoke.dragging.is_some(),
            Grab::KaraokeWord { .. } => {
                crate::core::karaoke::edit::edit_mode(state).is_some_and(|e| e.held().is_some())
            }
            Grab::Label { .. } => crate::core::karaoke::edit::edit_mode(state)
                .is_some_and(|e| e.label_held().is_some()),
            // Held until let go of, wherever it goes.
            Grab::LabelKind { .. } | Grab::Stretch(_) => true,
            Grab::SynthKnob(..) => state.synth.dragging.is_some(),
            Grab::SeqKnob(..) => state.sequencer.dragging.is_some(),
            Grab::ShaderKnob(..) => state.shader.dragging.is_some(),
            Grab::Piano(_) => state.synth.mouse.is_some(),
            Grab::Scene { .. } => state.story_tab.held.is_some(),
        }
    }
}

/// A chip of `kind` picked up at `from` where it lay at `chip`, the pointer
/// at `at` now: where the chip lies (the window's points, as it was picked
/// up under the pointer), and, over the pill box's glass of `drop`, the
/// stretch it would place there (seconds into the song: where its left and
/// its right edges are on the time map).
pub fn carried(
    (chip, from): (Rectangle, Point),
    at: Point,
    drop: Option<&Drop>,
) -> (Rectangle, Option<(f64, f64)>) {
    let lies = Rectangle {
        x: chip.x + at.x - from.x,
        y: chip.y + at.y - from.y,
        ..chip
    };
    let over = drop
        .filter(|(glass, _)| glass.contains(at))
        .map(|(_, axis)| {
            let (a, b) = (axis.time(lies.x), axis.time(lies.x + lies.width));
            (a.min(b), a.max(b))
        });
    (lies, over)
}

/// How far, in points, the pointer may tremble on a word it presses and
/// change nothing; and on a view the secondary button holds, and still be
/// a click.
const SLOP: f32 = 3.0;

/// Whether the pointer at `at` went further than [`SLOP`] from `from`.
fn left(from: Point, at: Point) -> bool {
    (at.x - from.x).abs() > SLOP || (at.y - from.y).abs() > SLOP
}

/// The seconds into `block`'s track under `at` across its lanes
/// (`bounds`, the span shown), wherever the pointer is: before them their
/// first, past them their last.
fn lanes_time(state: &State, block: Block, bounds: Rectangle, at: Point) -> f64 {
    let (start, end) = viewport::window(state, block, state.heard());
    // Short of the right edge: the time there is the next view's.
    let share = share_across(bounds, at).min(1.0 - 1e-6);
    start + share * (end - start)
}

/// The share of `bounds`'s width left of `at` (0 to 1).
fn share_across(bounds: Rectangle, at: Point) -> f64 {
    if bounds.width <= 0.0 {
        return 0.0;
    }
    f64::from(((at.x - bounds.x) / bounds.width).clamp(0.0, 1.0))
}

/// Where the pointer was, and what it holds.
#[derive(Debug, Default)]
pub struct PointerState {
    /// What a widget's press holds, and where the pointer was last seen
    /// while it does (in the window's points).
    grab: Option<(Grab, Point)>,
    /// While what is held may yet be a click ([`Grab::clicked`]): where it
    /// was pressed, and what the click does. Gone once the pointer leaves
    /// the press by more than [`SLOP`]: a drag.
    click: Option<(Point, Action)>,
    /// What the core was last told of the chip carried ([`Seen::Carry`]):
    /// its kind and where it would land over the pill box.
    told: Option<(LabelKind, Option<(f64, f64)>)>,
    /// The keys held as the grab was pressed: what a click, or a stretch
    /// drawn, hears on Edit Mode's lanes.
    hear: Hear,
}

/// A chip carried from the labels' palette, as the pointer has it
/// ([`carried`]): its kind and where it lies (the window's points). Whether
/// it would land is the core's to say.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carried {
    /// The kind.
    pub kind: LabelKind,
    /// Where the chip lies.
    pub chip: Rectangle,
}

impl PointerState {
    /// Whether a widget's press holds the pointer.
    pub fn grabbed(&self) -> bool {
        self.grab.is_some()
    }

    /// The chip carried from the labels' palette where the pointer was
    /// last seen ([`carried`]), if one is: its kind and where it lies.
    pub fn carried(&self) -> Option<Carried> {
        let (Grab::LabelKind { kind, chip, from }, at) = self.grab.as_ref()? else {
            return None;
        };
        let (chip, _) = carried((*chip, *from), *at, None);
        Some(Carried { kind: *kind, chip })
    }

    /// Carrying a chip: where it is let go of now (`drop`, asked only then:
    /// as the stage drew it last, the lane moving as the song plays, zooms,
    /// Inspect opens), the core told wherever that changed from what it was
    /// last told (whether it takes it is the core's to say). Whether it did
    /// anything.
    pub fn aim(&mut self, app: &mut App, drop: impl FnOnce() -> Option<Drop>) -> bool {
        let Some((Grab::LabelKind { kind, chip, from }, at)) = &self.grab else {
            return false;
        };
        let (kind, chip, from, at) = (*kind, *chip, *from, *at);
        let (_, over) = carried((chip, from), at, drop().as_ref());
        if self.told == Some((kind, over)) {
            return false;
        }
        self.told = Some((kind, over));
        dispatch(app, Action::LabelsSeen(Seen::Carry { kind, over }));
        true
    }

    /// Edit Mode's labels as the frame shown draws them, the core told
    /// where it has them otherwise: where a chip carried lands
    /// ([`PointerState::aim`]: the lane moves as the song plays, zooms,
    /// Inspect opens) and how many rows the pill box shows at once
    /// ([`Seen::Rows`], what the core keeps its first row shown by).
    /// Whether anything was told.
    pub fn sync_edit_labels(&mut self, app: &mut App, stage: &StageView) -> bool {
        let mut told = self.aim(app, || stage.label_drop());
        let rows = stage.label_rows_showing();
        let has = crate::core::karaoke::edit::edit_mode(&app.state).map(|e| e.labels.showing());
        if let (Some(rows), Some(has)) = (rows, has) {
            if has != Some(rows) {
                dispatch(app, Action::LabelsSeen(Seen::Rows(rows)));
                told = true;
            }
        }
        told
    }

    /// A widget's press at `at` holds `grab` (unless another holds the
    /// pointer already): its gesture begun (what it edits until it is let
    /// go of is one step), what it does there carried out, and held on to
    /// if the core took it (or while it may yet be a click: the time
    /// under the press read before anything moves; `hear`, the keys held
    /// now, what a click on Edit Mode's lanes hears). Whether it did
    /// anything.
    pub fn grab(&mut self, app: &mut App, grab: Grab, at: Point, hear: Hear) -> bool {
        if self.grab.is_some() {
            return false;
        }
        self.hear = hear;
        self.click = grab.clicked(at, &app.state, hear).map(|click| (at, click));
        // A chip picked up is told carried off the pill box by its press.
        self.told = match grab {
            Grab::LabelKind { kind, .. } => Some((kind, None)),
            _ => None,
        };
        dispatch(app, Action::Gesture(Gesture::Hold));
        if let Some(action) = grab.pressed(at, &app.state) {
            dispatch(app, action);
        }
        if grab.taken(&app.state) || self.click.is_some() {
            self.grab = Some((grab, at));
        }
        true
    }

    /// The pointer moved to `at` in the window: what the grab held does
    /// there, Edit Mode's lanes as the frame shows them now (`shown`, asked
    /// only then). Whether it did anything.
    pub fn moved(&mut self, app: &mut App, at: Point, shown: impl FnOnce() -> Shown) -> bool {
        let Some((grab, last)) = &mut self.grab else {
            return false;
        };
        if *last == at {
            return false;
        }
        *last = at;
        if self.click.as_ref().is_some_and(|(from, _)| left(*from, at)) {
            self.click = None;
        }
        if matches!(grab, Grab::EditPan { .. }) && self.click.is_some() {
            return false;
        }
        let Some(action) = grab.moved(at, &app.state, &shown()) else {
            return false;
        };
        dispatch(app, action);
        true
    }

    /// A button let go of, wherever the pointer is: the grab's lands
    /// where the pointer was last seen, then its click if it still is one;
    /// any other is dropped.
    pub fn up(&mut self, app: &mut App, button: MouseButton) -> bool {
        match self.grab.as_ref() {
            Some((grab, _)) if grab.button() == button => {
                let (grab, at) = self.grab.take().unwrap();
                self.told = None;
                if let Some(action) = grab.released(at, self.hear) {
                    dispatch(app, action);
                }
                // The core places what it was told it carries ([`aim`],
                // just before), or nothing.
                if let Grab::LabelKind { .. } = grab {
                    dispatch(app, Action::KaraokeEdit(EditAct::Label(LabelAct::Place)));
                }
                if let Some((_, click)) = self.click.take() {
                    dispatch(app, click);
                }
                true
            }
            _ => false,
        }
    }
}

/// `action` carried out, the clock first.
fn dispatch(app: &mut App, action: Action) {
    app.dispatch(Action::Tick(app.now_ms()));
    app.dispatch(action);
}

/// The wheel turned by `delta` over Edit Mode's lanes: their zoom, by its
/// lines (a touchpad's pixels a twentieth of one each).
pub fn edit_zoom(delta: ScrollDelta) -> Action {
    let lines = match delta {
        ScrollDelta::Lines { y, .. } => y,
        ScrollDelta::Pixels { y, .. } => y / 20.,
    };
    Action::KaraokeEdit(EditAct::Inspect(Inspect::Zoom(f64::from(lines))))
}

/// What the wheel turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WheelOn {
    /// What the screen scrolls (the list, the help), from the widgets that
    /// scroll it (the list, the bottom bar), three rows a step.
    Screen,
    /// A strip of the Mixer tab: its fader, a step a line.
    Strip(Channel),
    /// A Transition block's lanes, or its whole track (`true`): zoomed or
    /// scrolled, a step a line.
    Lanes(Block, bool),
    /// A slider of the Karaoke tab or of Karaoke mode's controls: a step
    /// of its own a line.
    Slider(Slider),
    /// The Story tab's viewer: the camera in or out, a step a line.
    Scene,
    /// Edit Mode's label rows, where they do not all show: a row a line.
    LabelRows,
}

/// The wheel's turn not yet a whole step, for what it turns (a touchpad's
/// small pixel deltas add up; another target starts afresh).
#[derive(Debug, Default)]
pub struct Wheel {
    lines: f64,
    on: Option<WheelOn>,
}

impl Wheel {
    /// `delta` over `on`, a line being `line_px` pixels: the whole steps it
    /// makes now (up positive).
    pub fn turn(&mut self, on: WheelOn, delta: ScrollDelta, line_px: f32) -> i32 {
        if self.on != Some(on) {
            self.on = Some(on);
            self.lines = 0.0;
        }
        self.lines += match delta {
            ScrollDelta::Lines { y, .. } => f64::from(y),
            ScrollDelta::Pixels { y, .. } => f64::from(y / line_px.max(1.0)),
        };
        let whole = self.lines.trunc();
        self.lines -= whole;
        whole as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Edit Mode's lanes held with the secondary button: on a word, a
    /// click hears it, off one it seeks; dragged, the view pans with the
    /// pointer one for one (the lanes share one time map); let go of, the
    /// pan ends.
    #[test]
    fn an_edit_pan_follows_the_pointer_and_a_click_listens() {
        let state = State::new("/m".into(), Default::default());
        // 50 points a second, 2 s at the head (at 100).
        let lane = crate::gui::stage::SongMap {
            map: crate::gui::stage::LaneMap::steady(50.),
            head: 100.,
            dir: 1.,
        };
        let axis = Axis::of(&lane, crate::gui::stage::Zoom { by: 1., held: None }, 2.);
        let pan = |clip| Grab::EditPan {
            axis: axis.clone(),
            from: 105.,
            clip,
        };
        let grab = pan(Some(Clip::Word(3, 4)));
        assert_eq!(grab.button(), MouseButton::Right);
        assert!(matches!(
            grab.clicked(Point::ORIGIN, &state, Hear::Mix),
            Some(Action::KaraokeEdit(EditAct::Listen(
                Clip::Word(3, 4),
                Hear::Mix
            )))
        ));
        assert!(matches!(
            pan(Some(Clip::Label(2))).clicked(Point::ORIGIN, &state, Hear::Voice),
            Some(Action::KaraokeEdit(EditAct::Listen(
                Clip::Label(2),
                Hear::Voice
            )))
        ));
        assert!(matches!(
            pan(None).clicked(Point::ORIGIN, &state, Hear::Voice),
            Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::Jump(t)))) if (t - 2.1).abs() < 1e-9
        ));
        assert!(matches!(
            grab.pressed(Point::new(105., 80.), &state),
            Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::PanStart)))
        ));
        // Dragged 50 points right: the view a second earlier, the time
        // pressed still under the pointer.
        assert!(matches!(
            grab.moved(Point::new(155., 80.), &state, &Shown::default()),
            Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::PanTo(f)))) if (f - 1.).abs() < 1e-9
        ));
        assert!(matches!(
            grab.released(Point::ORIGIN, Hear::Mix),
            Some(Action::KaraokeEdit(EditAct::Inspect(Inspect::PanEnd)))
        ));
    }

    /// A label pressed in the pill box is held by what of it the stage
    /// found, a tremble no drag, then dragged by the one time map; a kind's
    /// chip picked up on the palette is carried: off the pill box's glass
    /// as nothing that lands, over it as the stretch its chip covers there
    /// on the time map (held where it was picked up), and let go of there
    /// places just that (elsewhere, none).
    #[test]
    fn labels_are_held_and_kinds_carried_by_the_one_time_map() {
        let state = State::new("/m".into(), Default::default());
        let i = crate::core::karaoke::edit::inspect::Inspector::default();
        let lane = crate::gui::stage::SongMap::usual((1280., 800.));
        let axis = Axis::of(&lane, i.lane_zoom(), 10.);
        let from = Point::new(400., 500.);
        let held = Grab::Label {
            axis: axis.clone(),
            from,
            label: 3,
            part: Part::End,
        };
        assert!(matches!(
            held.pressed(from, &state),
            Some(Action::KaraokeEdit(EditAct::Label(LabelAct::Press { time, label: 3, part: Part::End })))
                if time == axis.time(400.)
        ));
        assert!(held
            .moved(Point::new(402., 501.), &state, &Shown::default())
            .is_none());
        assert!(matches!(
            held.moved(Point::new(450., 500.), &state, &Shown::default()),
            Some(Action::KaraokeEdit(EditAct::Label(LabelAct::Drag(t)))) if t == axis.time(450.)
        ));
        let glass = Rectangle::new(Point::new(40., 300.), iced::Size::new(1200., 300.));
        let kind = LabelKind::Spoken;
        // A chip 80 points wide, picked up 20 points in from its left.
        let lies = Rectangle::new(Point::new(90., 110.), iced::Size::new(80., 20.));
        let picked = (lies, Point::new(110., 120.));
        let chip = Grab::LabelKind {
            kind,
            chip: lies,
            from: picked.1,
        };
        assert!(matches!(
            chip.pressed(picked.1, &state),
            Some(Action::LabelsSeen(Seen::Carry { kind: k, over: None })) if k == kind
        ));
        assert!(chip.taken(&state));
        let drop = (glass, axis.clone());
        let (at, over) = carried(picked, Point::new(620., 450.), Some(&drop));
        let (a, b) = (axis.time(600.), axis.time(680.));
        assert_eq!(over, Some((a.min(b), a.max(b))), "the chip's width there");
        assert_eq!(
            (at.x, at.y, at.width),
            (600., 440., 80.),
            "under the pointer"
        );
        assert_eq!(
            carried(picked, picked.1, Some(&drop)).1,
            None,
            "on the palette"
        );
        assert_eq!(
            carried(picked, Point::new(620., 450.), None).1,
            None,
            "no pill box"
        );
        // The lane moved meanwhile (a later time map): the same place on the
        // glass is where that map has it.
        let later = Axis::of(&lane, i.lane_zoom(), 14.);
        let moved = (glass, later.clone());
        let (_, over) = carried(picked, Point::new(620., 450.), Some(&moved));
        let (a, b) = (later.time(600.), later.time(680.));
        assert_eq!(over, Some((a.min(b), a.max(b))), "by the lane as drawn now");
    }
    /// A main press on Edit Mode's waveform or rows: off the stretch
    /// marked, a click marks the aligner's word under it (heard as the keys
    /// said) or clears the mark, a drag draws a new one from the time
    /// pressed, heard as the keys held at the press say as it is let go of;
    /// on an edge, a drag keeps it as far from the pointer as it was; inside,
    /// a click hears it again and a drag carries it, over the pill lane's
    /// glass or not, let go of at the end. Each by the lanes as drawn now: a
    /// view moved on since the press moves what the pointer is over. A
    /// tremble of a few points is no drag.
    #[test]
    fn a_stretch_is_drawn_resized_carried_and_clicked_by_the_lanes_as_drawn_now() {
        let state = State::new("/m".into(), Default::default());
        let lane = crate::gui::stage::SongMap {
            map: crate::gui::stage::LaneMap::steady(50.),
            head: 100.,
            dir: 1.,
        };
        // 50 points a second, 2 s at 100: 150 is 3 s, 250 is 5 s.
        let axis = |heard| Axis::of(&lane, crate::gui::stage::Zoom { by: 1., held: None }, heard);
        let glass = Rectangle::new(Point::new(0., 400.), iced::Size::new(1000., 200.));
        let shown = |heard| Shown {
            axis: Some(axis(heard)),
            lane: Some(glass),
        };
        let from = Point::new(150., 80.);
        let grab = |pressed| {
            Grab::Stretch(Box::new(StretchGrab {
                from,
                at: 3.0,
                pressed,
            }))
        };
        let stretch = |a: Option<Action>| match a {
            Some(Action::KaraokeEdit(EditAct::Stretch(s))) => Some(s),
            _ => None,
        };
        let hey = Some(((2.0, 2.4), "hey".to_owned()));
        let off = grab(Pressed::Outside(hey));
        assert_eq!(off.button(), MouseButton::Left);
        assert!(off.taken(&state) && off.pressed(from, &state).is_none());
        assert_eq!(
            stretch(off.clicked(from, &state, Hear::Mix)),
            Some(StretchAct::Word {
                span: (2.0, 2.4),
                text: "hey".into(),
                hear: Hear::Mix
            })
        );
        assert_eq!(
            stretch(grab(Pressed::Outside(None)).clicked(from, &state, Hear::Mix)),
            Some(StretchAct::Clear)
        );
        let at = |x, y| Point::new(x, y);
        assert!(
            off.moved(at(152., 81.), &state, &shown(2.)).is_none(),
            "a tremble"
        );
        assert_eq!(
            stretch(off.moved(at(250., 90.), &state, &shown(2.))),
            Some(StretchAct::Draw(3.0, 5.0))
        );
        // The song a second on since the press: the pointer over 6 s.
        assert_eq!(
            stretch(off.moved(at(250., 90.), &state, &shown(3.))),
            Some(StretchAct::Draw(3.0, 6.0))
        );
        assert!(off
            .moved(at(250., 90.), &state, &Shown::default())
            .is_none());
        assert_eq!(
            stretch(off.released(from, Hear::Voice)),
            Some(StretchAct::Drawn(Hear::Voice))
        );
        // An end 0.5 s right of the press: kept so.
        let end = grab(Pressed::Edge(Part::End, 0.5));
        assert_eq!(
            stretch(end.moved(at(175., 80.), &state, &shown(2.))),
            Some(StretchAct::Edge(Part::End, 4.0))
        );
        assert!(end.released(from, Hear::Mix).is_none());
        assert_eq!(
            stretch(end.clicked(from, &state, Hear::Mix)),
            Some(StretchAct::Play(Hear::Mix))
        );
        let inside = grab(Pressed::Inside);
        assert_eq!(
            stretch(inside.clicked(from, &state, Hear::Voice)),
            Some(StretchAct::Play(Hear::Voice))
        );
        assert_eq!(
            stretch(inside.moved(at(150., 300.), &state, &shown(2.))),
            Some(StretchAct::Carry(false))
        );
        assert_eq!(
            stretch(inside.moved(at(150., 450.), &state, &shown(2.))),
            Some(StretchAct::Carry(true))
        );
        assert_eq!(
            stretch(inside.released(from, Hear::Mix)),
            Some(StretchAct::Let)
        );
    }
    /// A seek grab reads the share across its track wherever the pointer
    /// is: before the track 0, past it 1; the drag as it moves, the seek
    /// as it is let go of.
    #[test]
    fn a_seek_grab_follows_the_pointer_anywhere() {
        let grab = Grab::Seek(Rectangle::new(
            Point::new(100.0, 500.0),
            iced::Size::new(400.0, 16.0),
        ));
        let at = |x, y| Point::new(x, y);
        let state = State::new("/m".into(), crate::config::Config::default());
        let moved = |p| grab.moved(p, &state, &Shown::default());
        assert!(matches!(moved(at(300.0, 508.0)), Some(Action::SeekDrag(f)) if f == 0.5));
        assert!(matches!(moved(at(20.0, 0.0)), Some(Action::SeekDrag(f)) if f == 0.0));
        assert!(matches!(moved(at(900.0, 900.0)), Some(Action::SeekDrag(f)) if f == 1.0));
        assert!(
            matches!(grab.released(at(200.0, 10.0), Hear::Mix), Some(Action::SeekTo(f)) if f == 0.25)
        );
        assert_eq!(grab.button(), MouseButton::Left);
    }

    /// A Karaoke slider's grab sets the slider to the share across its
    /// track wherever the pointer is, from its press on; the release lets
    /// go of it; it holds on only while the core holds the slider.
    #[test]
    fn a_slider_grab_follows_the_pointer_anywhere() {
        let track = Rectangle::new(Point::new(600.0, 700.0), iced::Size::new(160.0, 16.0));
        let grab = Grab::Slider(Slider::Voice, track);
        let mut state = State::new("/m".into(), crate::config::Config::default());
        let at = |x, y| Point::new(x, y);
        let slide = |a: Option<Action>| match a {
            Some(Action::KaraokeSlide { slider, share }) => Some((slider, share)),
            _ => None,
        };
        assert_eq!(
            slide(grab.pressed(at(640.0, 708.0), &state)),
            Some((Slider::Voice, 0.25))
        );
        assert_eq!(
            slide(grab.moved(at(10.0, 0.0), &state, &Shown::default())),
            Some((Slider::Voice, 0.0))
        );
        assert_eq!(
            slide(grab.moved(at(2000.0, 900.0), &state, &Shown::default())),
            Some((Slider::Voice, 1.0))
        );
        assert!(matches!(
            grab.released(at(0.0, 0.0), Hear::Mix),
            Some(Action::KaraokeSlideEnd)
        ));
        assert!(!grab.taken(&state));
        state.karaoke.dragging = Some(Slider::Voice);
        assert!(grab.taken(&state));
        assert_eq!(grab.button(), MouseButton::Left);
    }

    /// A queue row held goes to the row in view under the pointer, scrolled
    /// or not; off the rows, or past the queue's end, it stays; the
    /// release ends the drag.
    #[test]
    fn a_queue_row_grab_moves_the_track_to_the_row_under_the_pointer() {
        let grab = Grab::QueueRow {
            rows: Rectangle::new(Point::new(10.0, 100.0), iced::Size::new(300.0, 340.0)),
            row: 34.0,
        };
        let mut state = State::new("/m".into(), crate::config::Config::default());
        state.queue.paths = (0..30).map(|i| format!("/q/{i}.flac").into()).collect();
        let at = |x, y| Point::new(x, y);
        assert!(matches!(
            grab.moved(at(50.0, 100.0 + 34.0 * 3.5), &state, &Shown::default()),
            Some(Action::QueueDrag(3))
        ));
        state.queue.scroll = 12;
        assert!(matches!(
            grab.moved(at(50.0, 101.0), &state, &Shown::default()),
            Some(Action::QueueDrag(12))
        ));
        assert!(grab
            .moved(at(400.0, 120.0), &state, &Shown::default())
            .is_none());
        assert!(grab
            .moved(at(50.0, 90.0), &state, &Shown::default())
            .is_none());
        state.queue.paths.truncate(14);
        assert!(grab
            .moved(at(50.0, 100.0 + 34.0 * 5.0), &state, &Shown::default())
            .is_none());
        assert!(matches!(
            grab.released(at(0.0, 0.0), Hear::Mix),
            Some(Action::QueueDragEnd)
        ));
        assert!(grab.pressed(at(50.0, 120.0), &state).is_none());
    }

    #[test]
    fn small_pixel_turns_add_up_to_a_step_and_another_target_starts_afresh() {
        let mut wheel = Wheel::default();
        let px = |y| ScrollDelta::Pixels { x: 0.0, y };
        let strip = WheelOn::Strip(Channel::Main);
        // Five touchpad deltas of 4 pixels, a line being 18: one step.
        let steps: Vec<i32> = (0..5).map(|_| wheel.turn(strip, px(4.0), 18.0)).collect();
        assert_eq!(steps, [0, 0, 0, 0, 1]);
        // What was left does not carry over to the screen.
        assert_eq!(wheel.turn(WheelOn::Screen, px(15.0), 18.0), 0);
        assert_eq!(wheel.turn(WheelOn::Screen, px(4.0), 18.0), 1);
        // A mouse's notches are lines; down is negative.
        let lines = ScrollDelta::Lines { x: 0.0, y: -2.0 };
        assert_eq!(wheel.turn(WheelOn::Strip(Channel::Mic), lines, 18.0), -2);
    }
}
