//! The window as an iced application around the player ([`App`]): its
//! messages, what they do, what it shows and what it listens to.
//!
//! - Keys go through [`crate::core::keymap`] ([`super::keys`]); the
//!   widgets iced draws send the core's actions ([`Message::Act`]), and a
//!   press that holds the pointer ([`Message::Grab`], [`super::pointer`]):
//!   its moves come here from anywhere while it is held. Every button's
//!   release comes here, whichever widget it was over, so nothing stays
//!   held.
//! - A press of the pointer until its release, and a key until it is let
//!   go of, are gestures ([`crate::core::history::Gesture`]): what they
//!   edit is one step of the history. A widget whose press edits at once
//!   begins it itself ([`Message::Press`], a grab), as the window hears
//!   the press only after the widget's message.
//! - Ticks: one decision each ([`super::paint`]): every refresh of the
//!   display while something moves smoothly (from inside each redraw,
//!   [`super::pacer`]), 30 a second while only the spectrum and the clock
//!   do; the rest's tick ([`REST`]) always; the player's threads wake it
//!   ([`super::wake`]).
//! - What shows: [`super::screens`].

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use iced::mouse::ScrollDelta;
use iced::window;
use iced::{event, keyboard, mouse, touch, Element, Point, Size, Subscription, Task};

use super::lanes::Lanes;
use super::mixer;
use super::pacer::Pacer;
use super::paint::{Pace, Paint, Place, Seen, REST};
use super::pointer::{Grab, MouseButton, PointerState, Wheel, WheelOn};
use super::screens::Shown;
use super::stage_view::StageView;
use super::wake::{Wake, Wakes};
use super::widgets::cover::Covers;
use crate::app::{App, AppOptions};
use crate::core::desk::{Channel, DeskAction};
use crate::core::history::Gesture;
use crate::core::keymap;
use crate::core::preview::Ctrl;
use crate::core::synth_tab::SynthAction;
use crate::core::{Action, Screen, State};
use crate::setup::{Setup, Status};
use crate::theme::Theme;
use crate::view::setup::Choice;

/// What the window takes.
#[derive(Clone, Debug)]
pub enum Message {
    /// A tick at the pace of the moment (every refresh, or at an interval).
    Frame(Instant),
    /// The rest's tick, whatever the pace.
    Rest(Instant),
    /// A player's thread has news.
    Wake,
    /// A key, the main button pressed, a button let go of, or the window
    /// opened, resized, rescaled, unfocused, closing.
    Event(iced::Event, window::Id),
    /// A widget's action for the core.
    Act(Action),
    /// A widget's action for the core as the pointer presses it: the
    /// press's gesture begun first, held ([`Gesture::Hold`]), so what the
    /// press and its drag edit is one step.
    Press(Action),
    /// A widget's command for the core, and the one it is with shift held
    /// (Enter Karaoke Mode: in where the song is).
    OpShifted(keymap::Op, keymap::Op),
    /// A widget's press at a point holds the pointer until its button is
    /// let go of (the seek bar's, a queue row's).
    Grab(Grab, Point),
    /// The wheel over a strip of the Mixer tab.
    DeskWheel(Channel, ScrollDelta),
    /// The wheel over a widget that scrolls what the screen scrolls (the
    /// list, the bottom bar).
    Wheel(ScrollDelta),
    /// The wheel over `on`: each whole step up does the first action, each
    /// down the second (the Transition tab's lanes zoom in or out, a Karaoke
    /// slider steps).
    Steps(WheelOn, ScrollDelta, Box<(Action, Action)>),
    /// The window's last frame, for `--save-frame`.
    Shot(window::Screenshot),
    /// The window is hidden as the player ends ([`Gui::quit`]).
    Hidden,
    /// A choice on the setup screen.
    Setup(Choice),
}

/// How the window was asked to run.
pub(super) struct Start {
    pub(super) options: AppOptions,
    pub(super) wake: Wake,
    pub(super) wakes: Wakes,
    pub(super) exit_after: Option<f64>,
    pub(super) save_frame: Option<PathBuf>,
    /// Where an error that ends the window is told back.
    pub(super) error: Arc<Mutex<Option<String>>>,
}

/// Where the window stands.
enum Phase {
    /// Setup gets the player's files and starts the player
    /// ([`crate::cli::start_setup`]); it comes in `player`. Its screen
    /// wears `theme`, the one the settings name.
    Setup {
        setup: Setup,
        player: Arc<Mutex<Option<App>>>,
        theme: &'static Theme,
    },
    /// The player runs.
    Running(App),
    /// The window closes; what showed shows as it was until the last frame
    /// is taken.
    Leaving(Last),
}

/// What shows while the window closes.
#[expect(
    clippy::large_enum_variant,
    reason = "one, in the phase that holds the app anyway"
)]
enum Last {
    /// The app.
    App(App),
    /// The setup screen, where setup stood, in its theme.
    Setup(Status, &'static Theme),
    Nothing,
}

/// The window's state: the player, and what iced needs beside it.
pub struct Gui {
    phase: Phase,
    /// Karaoke mode's stage.
    stage: StageView,
    paint: Paint,
    pacer: Pacer,
    pointer: PointerState,
    wheel: Wheel,
    caps: mixer::Caps,
    /// The covers the screen shows, their art fitted to their places.
    covers: Covers,
    /// The lanes the screen shows.
    lanes: Lanes,
    wake: Wake,
    window: Option<window::Id>,
    /// The window's size in logical pixels, and its scale factor.
    size: Size,
    scale: f32,
    modifiers: keyboard::Modifiers,
    /// The window is fullscreen for Karaoke mode.
    fullscreen: bool,
    /// When the last tick at the refresh came, and whether they stopped
    /// coming (the window covered): nothing is drawn then.
    last_refresh: Option<Instant>,
    occluded: bool,
    started: Instant,
    /// Told once the window has opened (setup waits for it to choose the
    /// graphics card).
    opened: Option<mpsc::Sender<()>>,
    exit_after: Option<f64>,
    save_frame: Option<PathBuf>,
    error: Arc<Mutex<Option<String>>>,
}

/// The longest setup waits for the window to open before it chooses the
/// graphics card all the same.
const OPEN_WAIT: Duration = Duration::from_secs(10);

impl Gui {
    pub(super) fn new(start: Start) -> (Gui, Task<Message>) {
        let Start {
            mut options,
            wake,
            wakes,
            exit_after,
            save_frame,
            error,
        } = start;
        // The moves written down (a data folder chosen anew) go on in the
        // background from now.
        crate::cli::start_mover(&mut options);
        // The graphics card is chosen once the window has opened: set up
        // at the same time as the window's own, the window waited for it.
        let (opened, open) = mpsc::channel::<()>();
        let manifest = move || {
            let _ = open.recv_timeout(OPEN_WAIT);
            crate::setup::manifest()
        };
        let mut gui = Gui::starting(options, manifest, Arc::new(crate::setup::Real), wake);
        gui.opened = Some(opened);
        gui.exit_after = exit_after;
        gui.save_frame = save_frame;
        gui.error = error;
        (gui, wakes.task())
    }

    /// The window's state around `app` with no window, for drawing it all
    /// the same (the shots, the view's cost): its size and scale come as
    /// a window's events would tell them.
    pub fn headless(app: App) -> Gui {
        let (wake, _) = Wake::new();
        let gui = Gui::around(Phase::Running(app), wake, Instant::now());
        gui.stage.wait_for_passes();
        gui
    }

    /// The window's state as the player starts: the setup screen, at
    /// once, while setup finds what `manifest` names (or gets it through
    /// `work`) and starts the player with `options`, all in the background
    /// ([`crate::cli::start_setup`]), telling `options.notify` as it goes;
    /// the player shows once it has started.
    fn starting(
        options: AppOptions,
        manifest: impl FnOnce() -> Vec<crate::setup::Need> + Send + 'static,
        work: Arc<dyn crate::setup::Work>,
        wake: Wake,
    ) -> Gui {
        let player = Arc::new(Mutex::new(None));
        let theme = options.config.karaoke_theme;
        let setup = crate::cli::start_setup(options, manifest, work, player.clone());
        crate::trace::note("window: setup started");
        let phase = Phase::Setup {
            setup,
            player,
            theme,
        };
        Gui::around(phase, wake, Instant::now())
    }

    /// [`Gui::starting`] with no window: for the tests of the start.
    pub fn headless_starting(
        options: AppOptions,
        manifest: impl FnOnce() -> Vec<crate::setup::Need> + Send + 'static,
        work: Arc<dyn crate::setup::Work>,
    ) -> Gui {
        let (wake, _) = Wake::new();
        let gui = Gui::starting(options, manifest, work, wake);
        gui.stage.wait_for_passes();
        gui
    }

    /// The window's state on the setup screen with no window, `setup`
    /// under way (no player to start after it), its screen in `theme`:
    /// for the shots and the screen's tests.
    pub fn headless_setup(setup: Setup, theme: &'static Theme) -> Gui {
        let (wake, _) = Wake::new();
        let player = Arc::default();
        let phase = Phase::Setup {
            setup,
            player,
            theme,
        };
        let gui = Gui::around(phase, wake, Instant::now());
        gui.stage.wait_for_passes();
        gui
    }

    /// The window's state in `phase`, started at `started`, before it
    /// hears from its window.
    fn around(phase: Phase, wake: Wake, started: Instant) -> Gui {
        Gui {
            phase,
            stage: StageView::default(),
            paint: Paint::new(),
            pacer: Pacer::default(),
            pointer: PointerState::default(),
            wheel: Wheel::default(),
            caps: mixer::Caps::default(),
            covers: Covers::default(),
            lanes: Lanes::default(),
            wake,
            window: None,
            size: Size::ZERO,
            scale: 1.0,
            modifiers: keyboard::Modifiers::empty(),
            fullscreen: false,
            last_refresh: None,
            occluded: false,
            started,
            opened: None,
            exit_after: None,
            save_frame: None,
            error: Arc::default(),
        }
    }

    /// The player's state replaced by `state` (a screen as a shot sets it
    /// up): the next tick draws it whole.
    pub fn show(&mut self, state: State) {
        if let Phase::Running(app) = &mut self.phase {
            app.state = state;
            self.paint.dirty = true;
        }
    }

    /// The cover shown replaced, or none (a shot without art): the next
    /// tick draws it whole.
    pub fn set_art(&mut self, image: Option<image::RgbImage>) {
        if let Phase::Running(app) = &mut self.phase {
            app.set_art(image);
            self.paint.dirty = true;
        }
    }

    /// Where setup stands, while its screen shows (for the shots).
    pub fn setup_status(&self) -> Option<Status> {
        match &self.phase {
            Phase::Setup { setup, .. } => Some(setup.status()),
            _ => None,
        }
    }

    /// The player's state, while there is a player (for the tests).
    pub fn state(&self) -> Option<&State> {
        self.app().map(|app| &app.state)
    }

    /// Karaoke mode's stage as the window shares it with its widgets (for
    /// the shots: where a label's chip is carried to).
    pub fn stage(&self) -> &StageView {
        &self.stage
    }

    /// What keeps the row or the entry the keys are on in view, on a
    /// screen that scrolls them (the settings, the Synth tab's sounds, the
    /// Sequencer tab's jingles and tracks, the Themes tab's roles, the
    /// Shader tab's presets): run after each key.
    pub fn in_view(&self) -> Option<super::widgets::Reveal> {
        let state = self.state()?;
        if state.screen == crate::core::Screen::Settings {
            Some(super::screens::settings::reveal(state))
        } else if state.keys_on(crate::core::Side::Synth) {
            Some(super::screens::synth::reveal(state))
        } else if state.keys_on(crate::core::Side::Sequencer) {
            Some(super::screens::sequencer::reveal(state))
        } else if state.keys_on(crate::core::Side::Themes) {
            Some(super::screens::themes::reveal(state))
        } else if state.keys_on(crate::core::Side::Shader) {
            Some(super::screens::shader::reveal(state))
        } else if state.keys_on(crate::core::Side::Story) {
            Some(super::screens::story::reveal(state))
        } else {
            None
        }
    }

    /// The window's title: the player's name, as people write it.
    pub(super) fn title(&self) -> String {
        crate::store::dirs::NAME.to_owned()
    }

    /// The app, while there is one to show.
    pub fn app(&self) -> Option<&App> {
        match &self.phase {
            Phase::Running(app) | Phase::Leaving(Last::App(app)) => Some(app),
            _ => None,
        }
    }

    /// What `message` does to the player and the window.
    pub fn update(&mut self, message: Message) -> Task<Message> {
        if let Phase::Leaving(_) = self.phase {
            return match message {
                Message::Shot(shot) => self.save(&shot),
                Message::Event(iced::Event::Window(window::Event::CloseRequested), _) => {
                    self.quit()
                }
                Message::Hidden => self.end(),
                _ => Task::none(),
            };
        }
        let writing = self.writing();
        let chosen = self.chosen_track();
        let task = match message {
            Message::Frame(at) => self.tick(at, true),
            Message::Rest(at) => self.tick(at, false),
            Message::Wake => {
                self.wake.taken();
                match &mut self.phase {
                    Phase::Running(app) => self.paint.news |= app.pump(),
                    Phase::Setup { .. } => self.setup_done(),
                    Phase::Leaving(_) => {}
                }
                Task::none()
            }
            Message::Event(event, id) => self.event(event, id),
            Message::Act(action) => {
                self.act(action);
                Task::none()
            }
            Message::Press(action) => {
                self.act(Action::Gesture(Gesture::Hold));
                self.act(action);
                Task::none()
            }
            Message::OpShifted(plain, shifted) => {
                let shift = self.modifiers.shift();
                self.act(Action::Op(if shift { shifted } else { plain }));
                Task::none()
            }
            Message::Grab(grab, at) => {
                // Shift held, a click on Edit Mode's lanes hears the voice.
                let hear = if self.modifiers.shift() {
                    crate::core::karaoke::edit::Hear::Voice
                } else {
                    crate::core::karaoke::edit::Hear::Mix
                };
                if let Phase::Running(app) = &mut self.phase {
                    self.paint.dirty |= self.pointer.grab(app, grab, at, hear);
                }
                Task::none()
            }
            Message::Wheel(delta) => {
                // A step scrolls three rows: a touchpad's pixels move the
                // list as far as they go.
                let line = 3.0 * super::look::height::ROW;
                let steps = self.wheel.turn(WheelOn::Screen, delta, line);
                for _ in 0..steps.unsigned_abs() {
                    let action = self.app().and_then(|app| scrolled(&app.state, steps > 0));
                    if let Some(action) = action {
                        self.act(action);
                    }
                }
                Task::none()
            }
            Message::Steps(on, delta, actions) => {
                let steps = self.wheel.turn(on, delta, self.line_px());
                let (up, down) = *actions;
                for _ in 0..steps.unsigned_abs() {
                    self.act(if steps > 0 { up.clone() } else { down.clone() });
                }
                Task::none()
            }
            Message::DeskWheel(channel, delta) => {
                let steps = self
                    .wheel
                    .turn(WheelOn::Strip(channel), delta, self.line_px());
                if steps != 0 {
                    self.act(Action::Desk(DeskAction::Wheel(channel, steps)));
                }
                Task::none()
            }
            Message::Shot(_) | Message::Hidden => Task::none(),
            Message::Setup(choice) => self.setup_choice(choice),
        };
        if matches!(&self.phase, Phase::Running(app) if app.state.quit) {
            return self.leave();
        }
        // A text to write in Edit Mode: its field takes the keys, the text
        // in it selected to be typed over.
        if !writing && self.writing() {
            let field = super::screens::karaoke::edit::FIELD;
            return Task::batch([
                task,
                iced::widget::operation::focus(field),
                iced::widget::operation::text_input::select_all(field),
            ]);
        }
        // The sequencer's track chosen anew (by the pointer too, a track
        // added): its row kept in view in the overview.
        if self.chosen_track() != chosen {
            if let Some(reveal) = self.in_view() {
                return Task::batch([task, iced::advanced::widget::operate(reveal)]);
            }
        }
        task
    }

    /// The Sequencer tab's track chosen, while it shows (none else).
    fn chosen_track(&self) -> Option<usize> {
        let state = self.state()?;
        let shows = crate::core::sequencer::shown(state);
        state.sequencer.track.filter(|_| shows)
    }

    /// Whether a text is being written in Karaoke mode's Edit Mode.
    fn writing(&self) -> bool {
        self.app()
            .is_some_and(|app| crate::core::karaoke::edit::writing(&app.state))
    }

    /// The core's `action`, with the clock first.
    fn act(&mut self, action: Action) {
        if let Phase::Running(app) = &mut self.phase {
            app.dispatch(Action::Tick(app.now_ms()));
            app.dispatch(action);
            self.paint.dirty = true;
        }
    }

    /// A wheel line in points.
    fn line_px(&self) -> f32 {
        super::metrics::LINE
    }

    fn event(&mut self, event: iced::Event, id: window::Id) -> Task<Message> {
        // A finger as the mouse ([`super::touch`]).
        let event = super::touch::as_mouse(&event).into_owned();
        match event {
            iced::Event::Window(event) => {
                self.window = Some(id);
                match event {
                    window::Event::Opened {
                        size, scale_factor, ..
                    } => {
                        crate::trace::note("window: opened");
                        if let Some(opened) = self.opened.take() {
                            let _ = opened.send(());
                        }
                        #[cfg(target_os = "macos")]
                        super::set_dock_icon();
                        self.size = size;
                        self.scale = scale_factor;
                    }
                    window::Event::Resized(size) => self.size = size,
                    window::Event::Rescaled(scale) => self.scale = scale,
                    window::Event::CloseRequested => return self.leave(),
                    window::Event::Focused => self.act(Action::Focused(true)),
                    // Ctrl (or the demo key, a scrub key) let go of in another window is
                    // never seen: let go of here.
                    window::Event::Unfocused => {
                        self.act(Action::Focused(false));
                        if self.app().is_some_and(|app| app.state.preview.ctrl) {
                            self.act(Action::Ctrl(Ctrl::Released));
                        }
                        if self.app().is_some_and(|app| app.state.karaoke.demo.held()) {
                            self.act(Action::Released(keymap::Op::KaraokeDemo));
                        }
                        if self
                            .app()
                            .is_some_and(|app| app.state.karaoke.scrub.is_some())
                        {
                            for by in [-1, 1] {
                                self.act(Action::Released(keymap::Op::KaraokeScrub(by)));
                            }
                        }
                        if self
                            .app()
                            .is_some_and(|app| !app.state.synth.held.is_empty())
                        {
                            self.act(Action::Synth(SynthAction::LetGo));
                        }
                        // Nor a button or a key let go of there.
                        self.act(Action::Gesture(Gesture::Release));
                        self.act(Action::Gesture(Gesture::KeyUp));
                    }
                    _ => {}
                }
                self.paint.dirty = true;
                // macOS: covering a screen, a move (its screen went away) or
                // a new scale refits the window to the screen it is on now.
                #[cfg(target_os = "macos")]
                if self.fullscreen
                    && matches!(event, window::Event::Moved(_) | window::Event::Rescaled(_))
                {
                    return window::run(id, |w| super::cover::cover(w, true)).discard();
                }
            }
            iced::Event::Mouse(mouse::Event::CursorMoved { position }) => {
                if let Phase::Running(app) = &mut self.phase {
                    // Edit Mode's lanes as drawn now: the stretch drawn or
                    // dragged goes by them.
                    let stage = &self.stage;
                    let shown = || super::pointer::Shown {
                        axis: stage.axis(),
                        lane: stage.lane_glass(),
                    };
                    self.paint.dirty |= self.pointer.moved(app, position, shown);
                    // Where a chip carried lands by the lane as drawn now.
                    self.paint.dirty |= self.pointer.aim(app, || self.stage.label_drop());
                    // The chip carried follows the pointer.
                    self.paint.dirty |= self.pointer.carried().is_some();
                }
            }
            iced::Event::Mouse(mouse::Event::ButtonReleased(button)) => {
                let button = match button {
                    mouse::Button::Left => MouseButton::Left,
                    mouse::Button::Right => MouseButton::Right,
                    mouse::Button::Middle => MouseButton::Middle,
                    _ => return Task::none(),
                };
                // A fader held is let go of wherever the pointer is.
                let desk = (button == MouseButton::Left)
                    .then(|| {
                        self.app()
                            .and_then(|app| crate::core::desk::let_go(&app.state))
                    })
                    .flatten();
                if let Some(action) = desk {
                    self.act(Action::Desk(action));
                }
                if let Phase::Running(app) = &mut self.phase {
                    self.pointer.aim(app, || self.stage.label_drop());
                    self.paint.dirty |= self.pointer.up(app, button);
                }
                // What the press edited, and its drag, was one step.
                if button == MouseButton::Left {
                    self.act(Action::Gesture(Gesture::Release));
                }
            }
            // A press is a gesture until it is let go of (one a widget's
            // press began already goes on).
            iced::Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                self.act(Action::Gesture(Gesture::Press));
            }
            iced::Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
                let was = super::keys::ctrl_alone(self.modifiers);
                self.modifiers = modifiers;
                let now = super::keys::ctrl_alone(modifiers);
                if now != was {
                    self.act(Action::Ctrl(if now {
                        Ctrl::Pressed
                    } else {
                        Ctrl::Released
                    }));
                }
            }
            iced::Event::Keyboard(keyboard::Event::KeyReleased { key, .. }) => {
                // What the key held ends, where it is going on; what it
                // edited (its repeats) was one step.
                for op in super::keys::released(&key) {
                    self.act(Action::Released(op));
                }
                self.act(Action::Gesture(Gesture::KeyUp));
            }
            iced::Event::Keyboard(keyboard::Event::KeyPressed {
                key,
                modified_key,
                modifiers,
                ..
            }) => match &mut self.phase {
                Phase::Setup { setup, .. } => {
                    let failed = setup.status().failure.is_some();
                    let name = super::keys::setup_name(&modified_key);
                    if let Some(choice) = crate::view::setup::choice(&name, failed) {
                        return self.setup_choice(choice);
                    }
                }
                Phase::Running(app) => {
                    // The clock first: what a key means can depend on the
                    // time (space while a name is being typed).
                    app.dispatch(Action::Tick(app.now_ms()));
                    // A key's gesture, until a key is let go of.
                    app.dispatch(Action::Gesture(Gesture::KeyDown));
                    let action = super::keys::pressed(&key, &modified_key, modifiers)
                        .and_then(|k| keymap::action(&app.state, k));
                    if let Some(action) = action {
                        app.dispatch(action);
                        self.paint.dirty = true;
                    }
                    // What the keys are on stays in view.
                    if let Some(reveal) = self.in_view() {
                        return iced::advanced::widget::operate(reveal);
                    }
                }
                Phase::Leaving(_) => {}
            },
            _ => {}
        }
        Task::none()
    }

    /// The person's choice on the setup screen (while it shows).
    fn setup_choice(&mut self, choice: Choice) -> Task<Message> {
        let Phase::Setup { setup, .. } = &self.phase else {
            return Task::none();
        };
        match choice {
            Choice::Quit => self.leave(),
            Choice::Retry => {
                setup.retry();
                Task::none()
            }
        }
    }

    /// Once setup has started the player, it shows.
    fn setup_done(&mut self) {
        let Phase::Setup { setup, player, .. } = &self.phase else {
            return;
        };
        if setup.status().finished.is_none() {
            return;
        }
        let app = player.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(app) = app {
            crate::trace::took("window: the player shows", self.started, true);
            self.phase = Phase::Running(app);
            self.paint.dirty = true;
        }
    }

    /// Whether the window can be seen: not minimised, its frames coming.
    fn visible(&self) -> bool {
        self.size.width > 0.0 && self.size.height > 0.0 && !self.occluded
    }

    /// Where a frame is drawn now.
    fn place(&self) -> Place {
        Place {
            size: (
                (self.size.width * self.scale).round() as u32,
                (self.size.height * self.scale).round() as u32,
            ),
            scale: self.scale,
            points: self.size,
        }
    }

    /// What the plan needs to know of the window.
    fn seen(&self) -> Seen {
        Seen {
            visible: self.visible(),
            following: self.lanes.following(),
            gliding: self.caps.moving(),
            pictures_moving: self.stage.moving(),
            grabbed: self.pointer.grabbed(),
            busy: jodel_gpu::pace::working(),
        }
    }

    /// A tick at `at` (`refresh`: one at the display's refresh): the
    /// player's news taken in, what is due done, the window made
    /// fullscreen or not, what is heard now looked at, and what the plan
    /// says drawn.
    fn tick(&mut self, at: Instant, refresh: bool) -> Task<Message> {
        // Time up is not while the player starts: it is left where it
        // shows, as before its start went into the background.
        let starting =
            matches!(&self.phase, Phase::Setup { setup, .. } if setup.status().starting());
        if !starting
            && self
                .exit_after
                .is_some_and(|s| self.started.elapsed().as_secs_f64() >= s)
        {
            return self.leave();
        }
        if refresh {
            self.last_refresh = Some(at);
            self.occluded = false;
        }
        self.paint.ticked(at, !refresh);
        let (place, seen) = (self.place(), self.seen());
        match &mut self.phase {
            Phase::Setup { .. } => {
                // Setup tells the window as it goes (the view is built
                // again each time, and the player shows once it has
                // started); a tick looks again.
                self.setup_done();
                Task::none()
            }
            Phase::Running(app) => {
                self.paint.news |= app.pump();
                if app.state.quit {
                    return self.leave();
                }
                // Edit Mode's labels as the frame shown draws them.
                self.paint.dirty |= self.pointer.sync_edit_labels(app, &self.stage);
                let heard = app.heard_for_frame();
                self.caps.step(&app.state);
                let mut plan = self.paint.plan(app, seen, at);
                // Ticks at the refresh stopped coming: the window is
                // covered; nothing is drawn until they come again.
                let stale = self
                    .last_refresh
                    .is_none_or(|last| at.saturating_duration_since(last) > 2 * REST);
                if !refresh && plan.pace == Pace::Refresh && stale {
                    self.occluded = true;
                    plan.draw = super::paint::Draw::Nothing;
                }
                let parts = (&self.stage, &mut self.lanes);
                self.paint.draw(plan, parts, app, place, (heard, at));
                let places = super::screens::covers(&app.state, self.size, self.scale);
                self.covers.show(app.art(), &places, self.scale);
                let card = super::screens::prep_card(&app.state, self.size, self.scale);
                self.covers.show_card(app.prep_art(), card);
                self.covers
                    .show_pictures(&crate::view::prep::shown_pictures(&app.state));
                // Karaoke mode is fullscreen; leaving it, the window comes
                // back.
                let fullscreen = crate::core::karaoke::in_mode(&app.state);
                match self.window {
                    Some(id) if fullscreen != self.fullscreen => {
                        self.fullscreen = fullscreen;
                        self.paint.dirty = true;
                        // macOS: the screen covered by the window itself, not
                        // a fullscreen Space ([`super::cover`]).
                        #[cfg(target_os = "macos")]
                        return window::run(id, move |w| super::cover::cover(w, fullscreen))
                            .discard();
                        #[cfg(not(target_os = "macos"))]
                        window::set_mode(
                            id,
                            if fullscreen {
                                window::Mode::Fullscreen
                            } else {
                                window::Mode::Windowed
                            },
                        )
                    }
                    _ => Task::none(),
                }
            }
            Phase::Leaving(_) => Task::none(),
        }
    }

    /// The player ends: its last frame taken first where it is to be saved
    /// (what shows stays as it is until then: the screenshot is of the
    /// frame drawn last, with the widgets that drew it).
    fn leave(&mut self) -> Task<Message> {
        let last = match std::mem::replace(&mut self.phase, Phase::Leaving(Last::Nothing)) {
            Phase::Running(app) => Last::App(app),
            Phase::Setup { setup, theme, .. } => Last::Setup(setup.status(), theme),
            Phase::Leaving(_) => Last::Nothing,
        };
        self.phase = Phase::Leaving(last);
        match (&self.save_frame, self.window) {
            (Some(_), Some(id)) => window::screenshot(id).map(Message::Shot),
            (Some(path), None) => {
                self.fail(format!("{}: no window to save a frame of", path.display()));
                self.quit()
            }
            (None, _) => self.quit(),
        }
    }

    /// The window is hidden first, still showing its last frame, then the
    /// player ends ([`Gui::end`]). Hidden before anything stops: the
    /// window's surface goes when iced ends, but on Windows the window
    /// itself only when the process does (winit destroys it through a
    /// message its loop, ended by then, never reads), so a window still
    /// shown would close on an empty, white surface and Windows would fade
    /// that out. Hidden, the app's stopping is not seen either. Every way
    /// out comes here ([`Gui::leave`]), Karaoke mode's full screen too.
    fn quit(&mut self) -> Task<Message> {
        match self.window {
            Some(id) => hide(id).chain(Task::done(Message::Hidden)),
            None => self.end(),
        }
    }

    /// Whether the player is ending: the window hidden or being hidden.
    pub fn leaving(&self) -> bool {
        matches!(self.phase, Phase::Leaving(_))
    }

    /// The app stops (the session and the singing kept saved, the engine
    /// stopped), the window closes.
    fn end(&mut self) -> Task<Message> {
        self.phase = Phase::Leaving(Last::Nothing);
        iced::exit()
    }

    /// `--save-frame`: the window's last frame into the file.
    fn save(&mut self, shot: &window::Screenshot) -> Task<Message> {
        if let Some(path) = self.save_frame.clone() {
            if let Err(e) = save_png(&path, shot) {
                self.fail(format!("{}: {e}", path.display()));
            }
        }
        self.quit()
    }

    /// An error the window ends with, for [`super::run`] to return.
    fn fail(&self, error: String) {
        *self.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
    }

    pub(super) fn subscription(&self) -> Subscription<Message> {
        // A finger's too: the window takes it as the mouse's.
        let events = event::listen_with(|event, _status, id| match &event {
            iced::Event::Touch(
                touch::Event::FingerPressed { .. }
                | touch::Event::FingerLifted { .. }
                | touch::Event::FingerLost { .. },
            ) => Some(Message::Event(event, id)),
            iced::Event::Keyboard(_)
            | iced::Event::Mouse(
                mouse::Event::ButtonPressed(mouse::Button::Left) | mouse::Event::ButtonReleased(_),
            ) => Some(Message::Event(event, id)),
            iced::Event::Window(
                window::Event::Opened { .. }
                | window::Event::Resized(_)
                | window::Event::Rescaled(_)
                | window::Event::CloseRequested
                | window::Event::Focused
                | window::Event::Unfocused,
            ) => Some(Message::Event(event, id)),
            #[cfg(target_os = "macos")]
            iced::Event::Window(window::Event::Moved(_)) => Some(Message::Event(event, id)),
            _ => None,
        });
        // While a press holds the pointer, its moves anywhere.
        let moves = if self.pointer.grabbed() {
            event::listen_with(|event, _status, id| match event {
                iced::Event::Mouse(mouse::Event::CursorMoved { .. })
                | iced::Event::Touch(touch::Event::FingerMoved { .. }) => {
                    Some(Message::Event(event, id))
                }
                _ => None,
            })
        } else {
            Subscription::none()
        };
        let rest = iced::time::every(REST).map(Message::Rest);
        let pace = match &self.phase {
            Phase::Running(app) if self.size.width > 0.0 && self.size.height > 0.0 => {
                self.paint.plan(app, self.seen(), Instant::now()).pace
            }
            _ => Pace::Every(REST),
        };
        // At the refresh the pacer ticks, from inside each redraw.
        self.pacer.tick_every_redraw(pace == Pace::Refresh);
        let frames = match pace {
            Pace::Refresh => Subscription::none(),
            Pace::Every(every) if every != REST => iced::time::every(every).map(Message::Frame),
            Pace::Every(_) => Subscription::none(),
        };
        Subscription::batch([events, moves, rest, frames])
    }

    /// What the window shows ([`super::screens`]), ticked at the refresh
    /// ([`super::pacer`]).
    pub fn view(&self) -> Element<'_, Message> {
        let shown = match &self.phase {
            Phase::Setup { setup, theme, .. } => Shown::Setup(setup.status(), theme),
            Phase::Leaving(Last::Setup(status, theme)) => Shown::Setup(status.clone(), theme),
            _ => Shown::Player(self.app().map(|app| &app.state)),
        };
        let parts = super::screens::Parts {
            stage: &self.stage,
            carried: self.pointer.carried(),
            caps: &self.caps,
            covers: &self.covers,
            lanes: &self.lanes,
            heard: &self.paint.spectrum,
            size: self.size,
            scale: self.scale,
        };
        // The stage's passes asked for from the start: made on their own
        // thread long before Karaoke mode first shows.
        let screen = iced::widget::stack![super::screens::view(shown, &parts), StageView::warm()];
        self.pacer.view(iced::Widget::boxed(screen))
    }
}

/// What a step of the wheel `up` (or down) over a widget that scrolls
/// what the screen scrolls does: the help's text or the list scroll by
/// three lines.
fn scrolled(state: &State, up: bool) -> Option<Action> {
    let step = if up { -3 } else { 3 };
    match state.screen {
        Screen::Help => Some(Action::HelpScroll(step)),
        Screen::Main if state.palette.is_none() => Some(Action::Scroll(step)),
        _ => None,
    }
}

/// Hides the window as it is, full screen or not ([`Gui::quit`]).
///
/// Windows: not as iced's `Mode::Hidden`, which leaves full screen as well,
/// after hiding: winit, leaving full screen, puts the window back where it
/// was before Karaoke mode, and that shows it again, windowed, to go white
/// as the surface goes. Hidden here, the window keeps its place and mode.
#[cfg(windows)]
fn hide(id: window::Id) -> Task<Message> {
    window::run(id, |w| {
        use iced::window::raw_window_handle::RawWindowHandle;
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_HIDE};
        let raw = w.window_handle().map(|handle| handle.as_raw());
        if let Ok(RawWindowHandle::Win32(handle)) = raw {
            // SAFETY: the window iced holds, on its own (the main) thread.
            let _ = unsafe { ShowWindow(HWND(handle.hwnd.get() as *mut _), SW_HIDE) };
        }
    })
    .discard()
}

/// Hides the window ([`Gui::quit`]) as iced does: on macOS Karaoke mode
/// covers the screen without a fullscreen mode ([`super::cover`]), so
/// nothing is put back as it hides.
#[cfg(not(windows))]
fn hide(id: window::Id) -> Task<Message> {
    window::set_mode(id, window::Mode::Hidden)
}

/// A screenshot of the window as a PNG file.
fn save_png(path: &Path, shot: &window::Screenshot) -> Result<(), String> {
    let image = image::RgbaImage::from_raw(shot.size.width, shot.size.height, shot.rgba.to_vec())
        .ok_or("the screenshot's size")?;
    let mut png = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    durable::write_atomic(path, &png).map_err(|e| e.to_string())
}
