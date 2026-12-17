//! Karaoke mode's stage as a widget of its own, filling the window
//! ([`StageView`]; on the Shader tab, the tab's picture: the stage drawn
//! at the widget's place and size), on iced's GPU through its shader
//! widget, its backdrop
//! the ground and the stage over it ([`super::present::Painter`]): the
//! lyrics, the lane, the count-in, the score, Next, the result. The
//! frames step the stage ([`StageView::frame`]); iced draws the last one
//! stepped. The buttons the stage draws in pixels (Next's button) take the
//! main button's press here and show the hand
//! ([`super::stage::Stage::targets`]); in Edit Mode so do its words and its
//! lines ([`super::stage::edit`]): a press on a word grabs it
//! ([`Grab::KaraokeWord`]: the window follows the drag), one on a line
//! tells the core.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iced::advanced::mouse;
use iced::widget::shader::{self, Viewport};
use iced::{wgpu, Element, Event, Fill, Point, Rectangle, Size, Widget as _};

use super::backdrop::gpu::SceneDrawn;
use super::backdrop::music::Song;
use super::backdrop::splats::depth::Depths;
use super::backdrop::splats::quality::{Answer, Ask};
use super::backdrop::splats::view::SceneCamera;
use super::backdrop::BackdropFrame;
use super::pointer::Grab;
use super::present::Painter;
use super::stage::edit::Hit;
use super::stage::{Axis, SongMap, Stage, Tint, Zoom};
use super::window::Message;
use crate::core::karaoke::edit::inspect::Track;
use crate::core::karaoke::edit::labels::LabelAct;
use crate::core::karaoke::edit::EditAct;
use crate::core::keymap::Op;
use crate::core::lyric_edit::Part;
use crate::core::{Action, State};
use crate::gui::stage::gpu::StageFrame;
use crate::view::karaoke::KaraokePicture;

/// What the stage keeps between frames, and what waits for the next one
/// on screen.
struct Shared {
    stage: Stage,
    /// The stage as it is now; its uploads not sent yet.
    frame: Option<StageFrame>,
    /// The backdrop as it is now (its textures sent over as it first
    /// shows).
    backdrop: Option<BackdropFrame>,
    /// The mode was drawn in the last frame.
    shown: bool,
    /// The window's scale factor (the stage is in its pixels), and its
    /// size in points.
    scale: f32,
    size: Size,
    /// When the frame before the last on the GPU had not got through by
    /// the time the last began: background GPU work gives way then.
    behind: bool,
    /// How long the last frame took to hand over to the GPU.
    handed: Duration,
    /// Where the widget was last drawn, in the window's pixels (none: not
    /// yet).
    bounds: Option<(u32, u32, u32, u32)>,
    /// Whether its passes are made ([Pipeline::new]: on a thread of
    /// their own), and whether a frame waits for them (headless, for the
    /// shots and the tests: [StageView::wait_for_passes]).
    passes: bool,
    wait_for_passes: bool,
    /// The story's scene the backdrop last drew, and whether from its
    /// Gaussians.
    scene_drawn: Option<SceneDrawn>,
    /// The scene's camera as the window shows it in the frame as it is now
    /// (none: no scene drawn from its Gaussians shows).
    scene: Option<SceneCamera>,
    /// The window's points the scene's depth is read back at, each frame
    /// until asked otherwise, and the depths read last.
    asked: Vec<[f32; 2]>,
    depths: Option<Depths>,
    /// What the Story tab's viewer asks the GPU to measure of a scene's
    /// Gaussians (none: nothing), and the last answer.
    quality: Option<Ask>,
    answer: Option<Answer>,
    /// In Edit Mode, the song's lane as the stage laid it for the frame
    /// under way, with its zoom and the time heard: what Edit Mode's time
    /// map is made from wherever it is used ([`StageView::axis`]); none
    /// out of it.
    laid: Option<(SongMap, Zoom, f64)>,
    /// Where, in the window's points, Edit Mode's panels end over the
    /// stage's lane (none: nothing over it): the stage's area starts below
    /// ([`StageView::reserve`]).
    reserved: Option<f32>,
    /// Inspect's panels while it is open, in the window's points, and the
    /// pill box's felt the stage lays under them ([`StageView::felt`]).
    felt: Option<(super::stage::Cloth, [iced::Rectangle; 2])>,
    /// Inspect's rows as made for the last frame
    /// ([`StageView::inspect_rows`]).
    inspect: crate::view::karaoke::inspect::Rows,
}

impl Shared {
    /// `song` of the stage in a window of `size` pixels at `scale`: its
    /// area the whole window, as in Karaoke mode; while Inspect is open, its
    /// lane under Inspect's panels ([`super::stage::Song::under`]).
    fn placed<'s>(
        &self,
        song: super::stage::Song<'s>,
        size: (u32, u32),
        scale: f32,
    ) -> (super::stage::Song<'s>, (f32, f32, f32, f32)) {
        let under = self.reserved.map(|top| top * scale);
        let px = |r: iced::Rectangle| iced::Rectangle {
            x: r.x * scale,
            y: r.y * scale,
            width: r.width * scale,
            height: r.height * scale,
        };
        let felt = (self.felt).map(|(cloth, [a, b])| (cloth, [px(a), px(b)]));
        let area = (0.0, 0.0, size.0 as f32, size.1 as f32);
        (
            super::stage::Song {
                under,
                felt,
                ..song
            },
            area,
        )
    }

    /// The song's lane the stage just laid kept, at Inspect's zoom
    /// `editing` `heard` seconds in, while Edit Mode is on; none else.
    fn keep_lane(&mut self, editing: Option<Zoom>, heard: f64) {
        let lane = self.stage.song_map().cloned();
        self.laid = editing.zip(lane).map(|(zoom, lane)| (lane, zoom, heard));
    }

    /// Edit Mode's time map in the window's points, from the lane kept.
    fn axis(&self) -> Option<Axis> {
        let (lane, zoom, heard) = self.laid.as_ref()?;
        Some(Axis::of(lane, *zoom, *heard).in_units(self.scale.max(0.1)))
    }
}

/// What the pointer does on the stage: a press of a button, or a turn of
/// the wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Press {
    /// The main button.
    Main,
    /// The secondary button.
    Secondary,
    /// The wheel turned.
    Wheel(iced::mouse::ScrollDelta),
}

/// Karaoke mode's stage, shared with the frames iced draws.
#[derive(Clone)]
pub struct StageView(Arc<Mutex<Shared>>);

impl std::fmt::Debug for StageView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageView")
            .field("shown", &self.lock().shown)
            .finish_non_exhaustive()
    }
}

impl Default for StageView {
    fn default() -> StageView {
        StageView(Arc::new(Mutex::new(Shared {
            stage: Stage::default(),
            frame: None,
            backdrop: None,
            shown: false,
            scale: 1.0,
            size: Size::ZERO,
            behind: false,
            handed: Duration::ZERO,
            bounds: None,
            passes: false,
            wait_for_passes: false,
            scene_drawn: None,
            scene: None,
            asked: Vec::new(),
            depths: None,
            quality: None,
            answer: None,
            laid: None,
            reserved: None,
            felt: None,
            inspect: Default::default(),
        })))
    }
}

impl StageView {
    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A frame of the mode: `picture` in a window of `size` pixels at
    /// `scale` (its points), `heard` seconds into the song (as `song` has
    /// it heard, once analysed; `art` its cover, what its words' doughs are
    /// chosen by), `dt` seconds after the last; the result
    /// screen in `tint` while one shows: the stage is stepped and waits for
    /// the next frame on screen, over `backdrop`. The mode just come, its
    /// score shows at once.
    pub fn frame(
        &self,
        (state, song, art): (&State, Option<&Song>, Option<&crate::work::art::Art>),
        picture: &KaraokePicture,
        (size, scale): ((u32, u32), f32),
        (heard, dt): (f64, f32),
        tint: &Tint,
        backdrop: Option<BackdropFrame>,
    ) {
        let mut shared = self.lock();
        let shared = &mut *shared;
        shared.scale = scale;
        shared.size = Size::new(size.0 as f32 / scale, size.1 as f32 / scale);
        if !shared.shown {
            shared.stage.entered();
            shared.shown = true;
        }
        let signals = (backdrop.as_ref()).map_or(jodel_looks::Signals::QUIET, |b| b.signals);
        shared.scene = backdrop.as_ref().and_then(|b| b.scene_camera(size));
        shared.backdrop = backdrop;
        // What is placed in the scene goes by its camera and its depth.
        let song = super::stage::Song {
            scene: shared.scene,
            depths: shared.depths.as_ref(),
            ..super::stage::Song::of(state, song, signals, art)
        };
        let (song, area) = shared.placed(song, size, scale);
        let editing = song.editing();
        let song = (&song, super::stage::wanted(state));
        let frame = shared.stage.scene(song, picture, area, (heard, dt), tint);
        shared.frame = merge(shared.frame.take(), frame);
        shared.keep_lane(editing, heard);
    }

    /// Edit Mode's time map for the frame about to be drawn of `state`, in a
    /// window of `size` pixels at `scale` (its points), `heard` seconds
    /// into the song: the song's lane laid now as the stage's frame then
    /// lays it (the same layout, made once), so the waveform and Inspect's
    /// rows go by the lane the pills are drawn on this frame; none out of
    /// Edit Mode.
    pub fn lay(&self, state: &State, (size, scale): ((u32, u32), f32), heard: f64) -> Option<Axis> {
        let mut shared = self.lock();
        let shared = &mut *shared;
        shared.scale = scale;
        let song = super::stage::Song::of(state, None, jodel_looks::Signals::QUIET, None);
        let (song, area) = shared.placed(song, size, scale);
        let editing = song.editing();
        if editing.is_some() {
            shared.stage.lay_lane(&song, area, heard);
        }
        shared.keep_lane(editing, heard);
        shared.axis()
    }

    /// The song's lane as if the stage had laid `lane` (the window's points
    /// its pixels) at Inspect's `zoom` `heard` seconds in: for the window's
    /// tests, which draw no stage.
    #[cfg(test)]
    pub(crate) fn laid(&self, lane: SongMap, zoom: Zoom, heard: f64) {
        let mut shared = self.lock();
        shared.scale = 1.0;
        shared.laid = Some((lane, zoom, heard));
    }

    /// Edit Mode's time map in the window's points as the frame under way
    /// lays it ([`StageView::lay`], [`Axis`]); none out of Edit Mode.
    pub fn axis(&self) -> Option<Axis> {
        self.lock().axis()
    }

    /// A frame without the mode: what the stage put into the atlas is
    /// still to be sent over (the stage counts on it), the backdrop goes.
    pub fn left(&self) {
        let mut shared = self.lock();
        shared.shown = false;
        shared.backdrop = None;
        shared.scene = None;
        shared.laid = None;
        shared.frame = merge(shared.frame.take(), None);
    }

    /// What the story's scene showing is drawn from, in the last frame
    /// (none: no scene shows): Karaoke mode's corner says it.
    pub fn scene_source(&self) -> Option<super::backdrop::scenes::Source> {
        let shared = self.lock();
        Some(shared.backdrop.as_ref()?.scene.as_ref()?.source)
    }

    /// The loading screen in the last frame (none: it does not show, or
    /// the story does not): Karaoke mode's card says what it waits for.
    /// Until the stage's passes are made, that (unless its frames wait for
    /// them: [`StageView::wait_for_passes`]).
    pub fn loading(&self) -> Option<super::backdrop::loading::Shown> {
        let shared = self.lock();
        if !shared.passes && !shared.wait_for_passes && shared.shown {
            return Some(super::backdrop::loading::Shown {
                share: 1.0,
                waits: super::backdrop::loading::Waits::Gpu,
            });
        }
        shared.backdrop.as_ref()?.loading.filter(|l| l.share > 0.0)
    }

    /// Inspect's rows for `state`: the rows made last again while what
    /// they are made from is the same, else made anew; the window's lanes
    /// and its widgets ask for them alike, so both show one frame's rows.
    pub(crate) fn inspect_rows(&self, state: &State) -> Arc<Vec<Track>> {
        let mut shared = self.lock();
        let last = std::mem::take(&mut shared.inspect);
        shared.inspect = crate::view::karaoke::inspect::made(state, last);
        Arc::clone(shared.inspect.all())
    }

    /// Edit Mode's panels end at `top` (the window's points) over the
    /// stage's lane from the next frame on (none: nothing over it).
    pub fn reserve(&self, top: Option<f32>) {
        self.lock().reserved = top;
    }

    /// Inspect's panels lie where `felt` says (the window's points) in the
    /// frame under way, the pill box's felt (its own) under each; none:
    /// Inspect is closed.
    pub fn felt(&self, felt: Option<(super::stage::Cloth, [iced::Rectangle; 2])>) {
        self.lock().felt = felt;
    }

    /// The window's pixels a point, as the frame under way has it.
    pub fn scale(&self) -> f32 {
        self.lock().scale
    }

    /// The window's size in points, as the last frame of the mode had it.
    pub fn size(&self) -> Size {
        self.lock().size
    }

    /// The widget's size in pixels where it was last drawn (none: not
    /// drawn yet): the Shader tab's picture steps the stage at it.
    pub fn drawn_size(&self) -> Option<(u32, u32)> {
        self.lock().bounds.map(|(_, _, w, h)| (w, h))
    }

    /// Whether what the stage draws moves by itself (its score rolling
    /// up), the mode showing: frames must keep coming then.
    pub fn moving(&self) -> bool {
        let shared = self.lock();
        shared.shown && shared.stage.moving()
    }

    /// Whether the frame before the last was late on the GPU, and how
    /// long the last took to hand over.
    pub fn late(&self) -> (bool, Duration) {
        let shared = self.lock();
        (shared.behind, shared.handed)
    }

    /// What a press of the main button at `at` (the window's points) does:
    /// the button the stage drew there in the frame shown, if there is
    /// one (Next's button).
    pub fn pressed(&self, at: Point) -> Option<Action> {
        let shared = self.lock();
        if !shared.shown {
            return None;
        }
        let (x, y) = (at.x * shared.scale, at.y * shared.scale);
        let inside = |[x0, y0, x1, y1]: [f32; 4]| (x0..=x1).contains(&x) && (y0..=y1).contains(&y);
        let mut targets = shared.stage.targets().iter();
        targets
            .find(|(at, _)| inside(*at))
            .map(|&(_, op): &(_, Op)| Action::Op(op))
    }

    /// What a press of `button` (or a turn of the wheel: `wheel`) at `at`
    /// (the window's points) is on in Edit Mode, as the frame shown drew
    /// it ([`super::stage::edit::Targets::hit`]). The main button: a word's
    /// bubble (a grab of it, dragged from there: [`Grab::KaraokeWord`]), a
    /// label ([`Grab::Label`]: held), or a line under the lane (a press on
    /// it); the labels' band off every label, as the glass off every word,
    /// takes none. The secondary, on the lane's glass: its time map held
    /// ([`Grab::EditPan`]: a click hears the word or the label pressed, else
    /// seeks). The wheel on the glass: the zoom; over the labels' band where
    /// its rows do not all show, they scroll. None off them, or out of Edit
    /// Mode.
    pub fn edit_press(&self, at: Point, press: Press) -> Option<Message> {
        let shared = self.lock();
        if !shared.shown {
            return None;
        }
        let s = shared.scale.max(0.1);
        let targets = shared.stage.edit_targets();
        let hit = targets.hit((at.x * s, at.y * s))?;
        match (press, hit) {
            // Over the labels' band, where its rows do not all show: they
            // scroll, a row a whole step of the wheel (a touchpad's pixels
            // adding up: [`super::pointer::Wheel`]).
            (Press::Wheel(delta), Hit::Label(_)) if targets.scroll.most > 0 => {
                let by = |by| Action::KaraokeEdit(EditAct::Label(LabelAct::Scroll(by)));
                let on = super::pointer::WheelOn::LabelRows;
                Some(Message::Steps(on, delta, Box::new((by(-1), by(1)))))
            }
            (Press::Wheel(delta), Hit::Word { .. } | Hit::Label(_) | Hit::Lane) => {
                Some(Message::Act(super::pointer::edit_zoom(delta)))
            }
            (
                Press::Main,
                Hit::Word {
                    line,
                    word,
                    part,
                    secs,
                    high,
                },
            ) => {
                let grab = Grab::KaraokeWord {
                    line,
                    word,
                    part,
                    from: at,
                    secs: secs * s,
                    high: high / s,
                };
                Some(Message::Grab(grab, at))
            }
            (Press::Main, Hit::Label(Some((label, part)))) => {
                let axis = shared.axis()?;
                let grab = Grab::Label {
                    axis,
                    from: at,
                    label,
                    part,
                };
                Some(Message::Grab(grab, at))
            }
            (Press::Main, Hit::Line(line)) => {
                Some(Message::Act(Action::KaraokeEdit(EditAct::PressLine(line))))
            }
            (Press::Secondary, Hit::Word { .. } | Hit::Label(_) | Hit::Lane) => {
                let grab = Grab::edit_pan(shared.axis()?, at, hit.clip());
                Some(Message::Grab(grab, at))
            }
            _ => None,
        }
    }

    /// How many of Edit Mode's label rows the frame shown has room for at
    /// once (none out of Edit Mode): what the core keeps its first row
    /// shown by.
    pub fn label_rows_showing(&self) -> Option<usize> {
        let shared = self.lock();
        let targets = shared.stage.edit_targets();
        (shared.shown && targets.on)
            .then_some(targets.scroll.showing)
            .flatten()
    }

    /// Where a kind dragged from the labels' palette is let go of to place
    /// a label, as the frame shown drew it: the pill box's glass in the
    /// window's points, and Edit Mode's time map (none out of Edit Mode,
    /// or with room for no row of labels).
    pub fn label_drop(&self) -> Option<(Rectangle, Axis)> {
        let shared = self.lock();
        // With room for no row, nothing is placed (it would not show).
        if shared.stage.edit_targets().scroll.showing == Some(0) {
            return None;
        }
        Some((glass(&shared)?, shared.axis()?))
    }

    /// The pill lane's glass as the frame shown drew it, in the window's
    /// points: where a stretch carried from Edit Mode's waveform or rows is
    /// let go of to place a word (none out of Edit Mode).
    pub fn lane_glass(&self) -> Option<Rectangle> {
        glass(&self.lock())
    }
    /// The pointer over the stage at `at` (the window's points) in Edit
    /// Mode: what it is over, as the frame shown drew it.
    fn edit_over(&self, at: Point) -> Option<Hit> {
        let shared = self.lock();
        let s = shared.scale.max(0.1);
        shared.stage.edit_targets().hit((at.x * s, at.y * s))
    }

    /// Where the `word`th word of the `line`th line with words (none: that
    /// whole line under the lane) was drawn in the frame shown, in the
    /// window's points: what Edit Mode's text field covers.
    pub fn edit_rect(&self, line: usize, word: Option<usize>) -> Option<Rectangle> {
        let shared = self.lock();
        let s = shared.scale.max(0.1);
        let [x0, y0, x1, y1] = shared.stage.edit_targets().rect(line, word)?;
        Some(Rectangle::new(
            Point::new(x0 / s, y0 / s),
            Size::new((x1 - x0) / s, (y1 - y0) / s),
        ))
    }

    /// The story's scene the backdrop drew in the last frame on the GPU,
    /// and whether from its Gaussians (none: none drawn, or not yet).
    pub fn scene_drawn(&self) -> Option<SceneDrawn> {
        self.lock().scene_drawn
    }

    /// The story's scene's camera as the window shows it in the last frame
    /// stepped (none: no scene drawn from its Gaussians shows, or the
    /// loading screen covers it): where a point placed in the scene shows
    /// ([`SceneCamera::project`]). The stage's own frame has it too
    /// ([`super::stage::Song::scene`]).
    pub fn scene_camera(&self) -> Option<SceneCamera> {
        self.lock().scene
    }

    /// The scene's depth is read back at the window's points `at` (its
    /// pixels; the first [`super::backdrop::splats::depth::PROBES`]) in each
    /// frame from now on, until asked otherwise (none: none read).
    pub fn ask_depths(&self, at: Vec<[f32; 2]>) {
        self.lock().asked = at;
    }

    /// The scene's depths read back last, a frame or more late (none: none
    /// asked, none back yet, or no scene shows).
    pub fn depths(&self) -> Option<Depths> {
        self.lock().depths.clone()
    }

    /// The GPU measures `ask` of a scene's Gaussians (the Story tab's
    /// viewer: [`super::backdrop::splats::quality`]) before its next frame
    /// is drawn, once (none: nothing).
    pub fn ask_quality(&self, ask: Option<Ask>) {
        self.lock().quality = ask;
    }

    /// The answer to the last ask measured, once.
    pub fn take_answer(&self) -> Option<Answer> {
        self.lock().answer.take()
    }

    /// Whether the stage's passes are made (they are made on a thread of
    /// their own the first time a run asks for them: [StageView::warm]).
    pub fn passes_made(&self) -> bool {
        self.lock().passes
    }

    /// Its frames wait for the stage's passes to be made rather than
    /// draw nothing until then: for the shots and the tests, whose first
    /// frame is the one looked at.
    pub fn wait_for_passes(&self) {
        self.lock().wait_for_passes = true;
    }

    /// A widget of a point that draws nothing, only asking for the stage's
    /// passes: in the window from its start, so they are made on their
    /// thread well before Karaoke mode first shows.
    pub fn warm() -> Element<'static, Message> {
        iced::widget::shader(Warm).width(1.0).height(1.0).boxed()
    }

    /// The widget showing it, filling the window.
    pub fn view(&self) -> Element<'static, Message> {
        iced::widget::shader(Input(self.clone()))
            .width(Fill)
            .height(Fill)
            .boxed()
    }
}

/// The pill lane's glass as `shared`'s frame shown drew it, in the
/// window's points (none out of Edit Mode).
fn glass(shared: &Shared) -> Option<Rectangle> {
    let targets = shared.stage.edit_targets();
    if !shared.shown || !targets.on {
        return None;
    }
    let s = shared.scale.max(0.1);
    let [x0, y0, x1, y1] = targets.glass;
    Some(Rectangle::new(
        Point::new(x0 / s, y0 / s),
        Size::new((x1 - x0) / s, (y1 - y0) / s),
    ))
}
/// `new` stage after `old`'s, not yet on the GPU: the text `old` put into
/// the atlas is still to be sent over first (the stage counts on it), even
/// where no stage shows now.
fn merge(old: Option<StageFrame>, new: Option<StageFrame>) -> Option<StageFrame> {
    let pending = old.map(|o| o.uploads).unwrap_or_default();
    if pending.is_empty() {
        return new;
    }
    let mut new = new.unwrap_or_default();
    let mut uploads = pending;
    uploads.append(&mut new.uploads);
    new.uploads = uploads;
    Some(new)
}

/// The shader widget's program: the stage's buttons under the pointer,
/// and the frame for the GPU.
struct Input(StageView);

impl shader::Program<Message> for Input {
    type State = ();
    type Primitive = Frame;

    fn update(
        &self,
        _state: &mut (),
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<shader::Action<Message>> {
        let event = crate::gui::touch::as_mouse(event);
        let press = match &*event {
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => Press::Main,
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Right)) => Press::Secondary,
            Event::Mouse(mouse::Event::WheelScrolled { delta }) => Press::Wheel(*delta),
            _ => return None,
        };
        let at = cursor.position_in(bounds)?;
        let message = match self.0.pressed(at).filter(|_| press == Press::Main) {
            Some(action) => Message::Act(action),
            None => self.0.edit_press(at, press)?,
        };
        Some(shader::Action::publish(message).and_capture())
    }

    fn draw(&self, _state: &(), _cursor: mouse::Cursor, _bounds: Rectangle) -> Frame {
        Frame(Some(self.0.clone()))
    }

    /// The hand over a button the stage drew (Next's button); in Edit
    /// Mode, over a bubble's end or a label's the arrows across (it is made
    /// longer or shorter), over its middle the open hand, over a line the
    /// text cursor.
    fn mouse_interaction(
        &self,
        _state: &(),
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        let Some(at) = cursor.position_in(bounds) else {
            return mouse::Interaction::default();
        };
        if self.0.pressed(at).is_some() {
            return mouse::Interaction::Pointer;
        }
        match self.0.edit_over(at) {
            Some(hit @ (Hit::Word { .. } | Hit::Label(Some(_)))) => match hit.part() {
                Some(Part::Start | Part::End) => mouse::Interaction::ResizingHorizontally,
                _ => mouse::Interaction::Grab,
            },
            Some(Hit::Line(_)) => mouse::Interaction::Text,
            Some(Hit::Label(None) | Hit::Lane) | None => mouse::Interaction::default(),
        }
    }
}

/// The widget that only asks for the stage's passes ([`StageView::warm`]):
/// it draws nothing.
struct Warm;

impl shader::Program<Message> for Warm {
    type State = ();
    type Primitive = Frame;

    fn draw(&self, _state: &(), _cursor: mouse::Cursor, _bounds: Rectangle) -> Frame {
        Frame(None)
    }
}

/// A frame of the stage, for the GPU (none: only the passes asked for,
/// [`StageView::warm`]).
#[derive(Debug)]
pub struct Frame(Option<StageView>);

/// The painter being made on a thread of its own, handed over once made.
#[derive(Default)]
struct Making {
    made: Mutex<Option<Painter>>,
    ready: std::sync::Condvar,
}

/// The painter on iced's device (none while it is still being made), and
/// how far the GPU has got.
pub struct Pipeline {
    painter: Option<Painter>,
    making: Arc<Making>,
    /// Frames handed over so far.
    handed: u64,
    /// The last frame whose work before it the GPU has done (set from
    /// wgpu's callback).
    done: Arc<AtomicU64>,
}

impl shader::Pipeline for Pipeline {
    /// The painter's passes made on a thread of their own (a second or
    /// more of shaders made the first time a run draws the stage: never on
    /// the window's thread), here only where no thread can be had.
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Pipeline {
        let making = Arc::new(Making::default());
        let here = (device.clone(), queue.clone());
        let (device, queue) = (device.clone(), queue.clone());
        let make = {
            let making = Arc::clone(&making);
            move || {
                let started = Instant::now();
                let painter = Painter::new(device, queue, format);
                crate::trace::took("karaoke: its passes made", started, true);
                *making.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(painter);
                making.ready.notify_all();
            }
        };
        let started = std::thread::Builder::new()
            .name("karaoke passes".into())
            .spawn(make);
        let painter = match started {
            Ok(_) => None,
            Err(e) => {
                crate::trace::note(format_args!("karaoke: no thread for its passes: {e}"));
                Some(Painter::new(here.0, here.1, format))
            }
        };
        Pipeline {
            painter,
            making,
            handed: 0,
            done: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl Pipeline {
    /// The painter, once made (`wait`: waited for until it is).
    fn painter(&mut self, wait: bool) -> Option<&mut Painter> {
        if self.painter.is_none() {
            let made = self.making.made.lock().unwrap_or_else(|e| e.into_inner());
            let mut made = if wait {
                (self.making.ready)
                    .wait_while(made, |m| m.is_none())
                    .unwrap_or_else(|e| e.into_inner())
            } else {
                made
            };
            self.painter = made.take();
        }
        self.painter.as_mut()
    }
}

impl shader::Primitive for Frame {
    type Pipeline = Pipeline;

    fn prepare(
        &self,
        pipeline: &mut Pipeline,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let Some(view) = &self.0 else {
            // Only the passes asked for: made on their thread.
            let _ = pipeline.painter(false);
            return;
        };
        let wait = view.lock().wait_for_passes;
        let (handed, done) = (pipeline.handed, Arc::clone(&pipeline.done));
        let Some(painter) = pipeline.painter(wait) else {
            view.lock().passes = false;
            return;
        };
        let started = Instant::now();
        // The callbacks of work done run here, without waiting.
        let _ = device.poll(wgpu::PollType::Poll);
        // The widget's place in the window's pixels: the whole window in
        // Karaoke mode, the tab's picture on the Shader tab.
        let s = viewport.scale_factor();
        let px = |v: f32| (v * s).round().max(0.0) as u32;
        let at = (
            px(bounds.x),
            px(bounds.y),
            px(bounds.width).max(1),
            px(bounds.height).max(1),
        );
        let size = iced::Size::new(at.2, at.3);
        let mut shared = view.lock();
        let shared = &mut *shared;
        shared.passes = true;
        shared.bounds = Some(at);
        // Late: what was submitted before the last frame had not got
        // through the GPU by now, kept from it by other work.
        shared.behind = done.load(Ordering::Acquire) < handed;
        // What the Story tab's viewer asked measured before the frame that
        // shows its marks; once, where the Gaussians are all on the GPU.
        let answered = shared.answer.map(|a| a.id);
        if let Some(ask) = shared.quality.as_ref().filter(|a| Some(a.id) != answered) {
            if let Some(answer) = painter.measure(ask) {
                shared.answer = Some(answer);
                shared.quality = None;
            }
        }
        // The stage stays as it is until the next frame stepped; what it
        // had to send is sent once.
        painter.prepare(
            ((size.width, size.height), viewport.scale_factor()),
            shared.frame.as_ref(),
            shared.backdrop.as_ref(),
        );
        shared.scene_drawn = painter.scene_drawn();
        // The scene's depth read back where asked, by the frame's camera.
        painter.probe_depths(shared.scene.as_ref(), &shared.asked);
        shared.depths = painter.depths().cloned();
        if let Some(frame) = &mut shared.frame {
            frame.uploads.clear();
        }
        // Called once what was submitted before now is done.
        let frame = handed + 1;
        painter
            .queue()
            .on_submitted_work_done(move || done.store(frame, Ordering::Release));
        pipeline.handed = frame;
        shared.handed = started.elapsed();
    }

    fn draw(&self, pipeline: &Pipeline, pass: &mut wgpu::RenderPass<'_>) -> bool {
        let (Some(view), Some(painter)) = (&self.0, &pipeline.painter) else {
            return true;
        };
        if let Some((x, y, w, h)) = view.lock().bounds {
            pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        }
        painter.draw(pass);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::karaoke::Score;

    /// The picture with the score `points` and nothing else.
    fn scored(points: u32) -> KaraokePicture {
        KaraokePicture {
            bar: 0.1,
            reach: 0.0,
            lines: Vec::new(),
            count: None,
            cue: None,
            controls: None,
            next: None,
            before: Vec::new(),
            moved: 1.0,
            score: Some(Score { points, streak: 0 }),
            result: None,
        }
    }

    /// One frame of `points`, 1/60 s after the last, in a window of 640 ×
    /// 384 pixels at scale 1.
    fn frame(view: &StageView, points: u32) {
        let state = State::new("/m".into(), crate::config::Config::default());
        let size = ((640, 384), 1.0);
        let at = (0.0, 1.0 / 60.0);
        view.frame(
            (&state, None, None),
            &scored(points),
            size,
            at,
            &Tint::STAGE,
            None,
        );
    }

    /// The stage asks for frames while its score rolls up, and no more
    /// once it is at rest.
    #[test]
    fn the_stage_asks_for_frames_while_its_score_rolls() {
        let view = StageView::default();
        frame(&view, 12_400);
        assert!(view
            .lock()
            .frame
            .as_ref()
            .is_some_and(|f| !f.instances.is_empty()));
        frame(&view, 12_400);
        assert!(!view.moving());
        frame(&view, 13_200);
        let mut frames = 1;
        while view.moving() {
            frame(&view, 13_200);
            frames += 1;
            assert!(frames < 120, "still moving");
        }
        // Rolled in and its glow gone: about 0.4 s and 0.3 s of frames.
        assert!(frames > 30, "{frames}");
    }

    /// Points that came while the mode was left (20 000, then 30 000 on
    /// coming back) show at once: nothing rolls up.
    #[test]
    fn a_score_come_while_the_mode_was_left_shows_at_once() {
        let view = StageView::default();
        frame(&view, 20_000);
        view.left();
        assert!(!view.moving());
        frame(&view, 30_000);
        assert!(!view.moving());
    }
}
