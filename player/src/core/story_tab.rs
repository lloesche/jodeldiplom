//! The Story tab ([`Side::Story`]): a workbench for karaoke's generated
//! stories. For the song the queue is about ([`super::karaoke::song_index`])
//! or another queued song whose story is made (`page up`, `page down`), its
//! story read whole as soon as its scenes are drawn
//! ([`crate::work::story::inspect`]; read again as it goes on, [`Along`],
//! what a scene still waits for said per scene): the scenes as a strip
//! of thumbnails, the one selected's span, lyric lines and prompts, and a
//! row of views of it ([`View::all`]): the FLUX.2 klein picture, its depth,
//! and each maker's Gaussians ([`Maker::ALL`]) drawn as the karaoke backdrop
//! draws them, its camera moved by the pointer instead of the Ken Burns
//! ([`Orbit`]); and the song's moods as CLAP2-S heard them
//! ([`View::Moods`], [`crate::work::moods::panel`]), shown even where its
//! story is not made. The tab only reads the song's files.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::keymap::Op;
use super::story_limits::Limits;
use super::{Effect, Side, State, StoryFact};
use crate::gui::backdrop::scenes::ARC_DEGREES;
use crate::work::moods::panel::Panel;
use crate::work::scenes::splats::Maker;
use crate::work::story::inspect::Inspected;

/// How far the camera turns for a drag across the whole viewer, degrees
/// (and down it, [`PITCH_ACROSS`]).
pub const YAW_ACROSS: f32 = 30.0;
/// How far the camera tips for a drag down the whole viewer, degrees.
pub const PITCH_ACROSS: f32 = 20.0;
/// How far a wheel notch moves the camera in, a share of the way to the
/// scene's middle depth.
pub const DOLLY_STEP: f32 = 0.05;
/// The nearest the camera comes to the middle depth, a share of the way.
pub const DOLLY_MOST: f32 = 0.95;

/// What the tab shows of the scene selected: its picture, its depth, or a
/// maker's Gaussians.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    /// The picture FLUX.2 klein drew.
    #[default]
    Picture,
    /// Its depth, as the scene's job made it.
    Depth,
    /// A maker's Gaussians, in the viewer.
    Gaussians(Maker),
    /// The whole song's moods: its energy and brightness over time, its
    /// sections' words and its wheel of moods.
    Moods,
}

impl View {
    /// The views, in their tabs' order: the picture, its depth, every
    /// maker's Gaussians (a maker added is a tab more), then the moods.
    pub fn all() -> Vec<View> {
        [View::Picture, View::Depth]
            .into_iter()
            .chain(Maker::ALL.map(View::Gaussians))
            .chain([View::Moods])
            .collect()
    }

    /// Its tab's name.
    pub fn label(self) -> &'static str {
        match self {
            View::Picture => "FLUX.2 klein",
            View::Depth => "Depth",
            View::Gaussians(m) => m.label(),
            View::Moods => "Moods",
        }
    }

    /// Whose Gaussians it shows (none: a picture).
    pub fn maker(self) -> Option<Maker> {
        match self {
            View::Gaussians(m) => Some(m),
            View::Picture | View::Depth | View::Moods => None,
        }
    }
}

/// The viewer's camera, from the picture's own: turned about the scene's
/// middle depth (degrees: to its right for a positive `yaw`, from above
/// for a positive `pitch`), moved across (`pan`, shares of the picture the
/// scene moves on screen) and in (`dolly`, a share of the way to the middle
/// depth; back while negative). Never held to the game's turn ([`WIDEST`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Orbit {
    /// The turn, degrees.
    pub yaw: f32,
    /// The tip, degrees.
    pub pitch: f32,
    /// The move across, shares of the picture.
    pub pan: [f32; 2],
    /// The move in.
    pub dolly: f32,
}

/// The camera a scene's Gaussians are previewed at in the queue the
/// moment a maker made them (`crate::gui::backdrop::preview`), the tab's
/// on a key too: turned 20° to the right, tipped 15° to look
/// down on the scene, pulled back to twice the middle depth (the picture
/// behind it at half its size, black past its edges). From there the
/// scene's layers stand apart in space and the holes behind them show,
/// all of the picture's middle depth in the frame.
pub const PREVIEW_CAMERA: Orbit = Orbit {
    yaw: 20.0,
    pitch: 15.0,
    pan: [0.0, 0.0],
    dolly: -1.0,
};

/// The game's camera at its widest turn either side of the picture's own,
/// degrees: half its turn over a scene at the most ([`ARC_DEGREES`]).
pub const WIDEST: f32 = ARC_DEGREES / 2.0;

impl Orbit {
    /// The turn against the game's widest ([`WIDEST`]): 1 there.
    pub fn turn(self) -> f32 {
        self.yaw / WIDEST
    }
}

/// The least and most of [`Move::zoom`], and a step of it.
pub const MOVE_ZOOM: (f32, f32, f32) = (1.0, 1.3, 0.05);
/// The least and most of [`Move::strength`], and a step of it.
pub const MOVE_STRENGTH: (f32, f32, f32) = (1.0, 3.0, 0.25);

/// The viewer playing the scene's 3D Ken Burns over and over, to try how
/// it could look (the game's is never touched by it; where the Gaussians
/// leave a hole the tab always shows the picture blurred far away,
/// [`crate::gui::backdrop::skybox`]): whether it plays, the zoom the scene is
/// drawn at ([`MOVE_ZOOM`]: the game's 1.3 at the most) and how far the
/// camera travels and turns against the game's ([`MOVE_STRENGTH`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    /// Whether the move plays.
    pub playing: bool,
    /// The zoom.
    pub zoom: f32,
    /// The travel and turn, times the game's.
    pub strength: f32,
}

impl Default for Move {
    fn default() -> Move {
        Move {
            playing: false,
            zoom: MOVE_ZOOM.1,
            strength: MOVE_STRENGTH.0,
        }
    }
}

/// `v` moved `by` steps of `step` within `least` and `most`, to a
/// hundredth.
fn stepped(v: f32, by: i8, (least, most, step): (f32, f32, f32)) -> f32 {
    ((v + f32::from(by) * step).clamp(least, most) * 100.0).round() / 100.0
}

/// A drag on the viewer: turning the camera or moving it across, from the
/// camera at its press.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Held {
    /// Turning it about the middle depth.
    Turning(Orbit),
    /// Moving it across.
    Panning(Orbit),
}

/// What the viewer measured: how many Gaussians the scene has (none: not
/// read, or none made), how long they took to read, milliseconds between
/// its frames, and why it draws none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Readout {
    /// The Gaussians' count.
    pub count: Option<usize>,
    /// How long they took to read, milliseconds.
    pub read_ms: Option<f32>,
    /// The time between frames, milliseconds.
    pub frame_ms: f32,
    /// Why none are drawn (none: they are).
    pub note: Option<&'static str>,
    /// The frame's bad share at the camera (none: Quality is off, or not
    /// measured yet: [`super::story_limits`]).
    pub score: Option<f32>,
    /// The scene's limits as measured and kept as its story was prepared
    /// (none: not measured yet, [`crate::work::scenes::limits`]).
    pub stored: Option<Limits>,
}

/// A scene of a song as a maker's Gaussians show it: its song, its place
/// in the story, the maker.
pub type SceneKey = (PathBuf, usize, Maker);

/// How far a song's story is along, as far as the tab reads it again for:
/// whether it is made (taken apart, its Gaussians and cameras made), and
/// how many of its scenes are drawn this run (a story drawn shows before it
/// is made: [`crate::work::story::inspect`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Along {
    /// Whether it is made.
    pub made: bool,
    /// How many of its scenes are drawn this run.
    pub drawn: usize,
}

/// The Story tab.
#[derive(Clone, Debug, Default)]
pub struct StoryTab {
    /// The song picked (none, or one no longer queued: the queue's).
    pub picked: Option<PathBuf>,
    /// The song whose story was asked to be read, and how far along its
    /// story was then (further since, it is read again).
    pub asked: Option<(PathBuf, Along)>,
    /// Its story as read, or why not.
    pub read: Option<(PathBuf, Result<Arc<Inspected>, String>)>,
    /// The scene selected.
    pub scene: usize,
    /// What shows of it.
    pub view: View,
    /// Where the Gaussians leave a hole, shown in magenta.
    pub holes: bool,
    /// The viewer's camera.
    pub camera: Orbit,
    /// The scene's move played in the viewer (in place of the camera).
    pub moving: Move,
    /// A drag on the viewer going on.
    pub held: Option<Held>,
    /// What the viewer measured.
    pub readout: Readout,
    /// Whether the bad pixels show orange (and the frame's bad share is
    /// measured, [`Readout::score`]).
    pub quality: bool,
    /// Whether the camera is held to the scene's limits, each move on its
    /// own (measured first where they are not).
    pub safe: bool,
    /// The scene's limits as measured last, and how long that took,
    /// milliseconds.
    pub limits: Option<(SceneKey, Limits, f32)>,
    /// The scene whose limits are asked to be measured.
    pub measuring: Option<SceneKey>,
    /// The last camera Safe let through whole: the frame measured no worse
    /// than the limits allow (all moves together).
    pub fine: Option<Orbit>,
    /// The song whose moods were asked to be read, and whether they were
    /// heard this run then (heard since, they are read again).
    pub moods_asked: Option<(PathBuf, bool)>,
    /// Its moods as read (none: none kept).
    pub moods: Option<(PathBuf, Option<Arc<Panel>>)>,
}

/// The pointer and the window on the tab.
#[derive(Clone, Debug)]
pub enum StoryAction {
    /// A scene's thumbnail clicked.
    Scene(usize),
    /// A view's tab clicked.
    View(View),
    /// The viewer pressed: panning (the secondary button), else turning.
    Hold {
        /// Panning.
        pan: bool,
    },
    /// The press dragged, shares of the viewer across and down since it.
    Drag([f32; 2]),
    /// The press let go of.
    Release,
    /// The wheel over the viewer: in while positive.
    Dolly(i32),
    /// The camera back at the picture's own.
    Reset,
    /// The camera at the game's widest turn, to the left (-1) or right
    /// (1).
    Widest(i8),
    /// The holes shown or not.
    Holes,
    /// The scene's move played or not ([`Move`]).
    Play,
    /// The move's zoom a step up (1) or down (-1).
    Zoom(i8),
    /// The move's strength a step up (1) or down (-1).
    Strength(i8),
    /// The song `by` songs with a story on (back while negative).
    Song(i32),
    /// What the viewer measured.
    Readout(Readout),
    /// The bad pixels shown or not ([`StoryTab::quality`]).
    Quality,
    /// The camera held to the scene's limits or not ([`StoryTab::safe`]).
    Safe,
    /// The scene's limits measured.
    Measure,
    /// A scene's limits measured, in so many milliseconds.
    Limits(SceneKey, Limits, f32),
    /// The frame's bad share measured at a camera.
    Scored(Orbit, f32),
}

/// Whether the tab shows.
pub fn shows(state: &State) -> bool {
    state.showing(Side::Story)
}

/// Whether the tab shows a maker's Gaussians in its viewer (the backdrop
/// draws them then).
pub fn viewer_shows(state: &State) -> bool {
    shows(state) && state.story_tab.view.maker().is_some() && inspected(state).is_some()
}

/// The scene the viewer shows (none: no maker's Gaussians shown).
pub fn scene_key(state: &State) -> Option<SceneKey> {
    let maker = state.story_tab.view.maker()?;
    Some((song(state)?.to_path_buf(), state.story_tab.scene, maker))
}

/// The limits of the scene the viewer shows, where they were measured:
/// here ([`measured`]), else as its story was prepared ([`Readout::stored`]).
pub fn limits(state: &State) -> Option<&Limits> {
    measured(state).or(state.story_tab.readout.stored.as_ref())
}

/// The limits of the scene the viewer shows, where Measure measured them.
pub fn measured(state: &State) -> Option<&Limits> {
    let key = scene_key(state)?;
    match &state.story_tab.limits {
        Some((k, l, _)) if *k == key => Some(l),
        _ => None,
    }
}

/// How far the camera may move in from where the limits were measured
/// before they are measured again (the other moves' limits hold at one
/// zoom).
pub const DOLLY_AGAIN: f32 = 0.02;

/// The camera held to the scene's limits where it is to be and they are
/// measured, each move on its own; measured again once it moved in or out
/// past [`DOLLY_AGAIN`] from where they were (held to these till then).
fn hold_safe(state: &mut State) {
    if !state.story_tab.safe {
        return;
    }
    if let Some(l) = limits(state).copied() {
        let key = scene_key(state);
        let tab = &mut state.story_tab;
        tab.camera = l.clamp(tab.camera);
        if (tab.camera.dolly - l.dolly).abs() > DOLLY_AGAIN && tab.measuring.is_none() {
            tab.measuring = key;
        }
    }
}

/// The frame's bad share `s` measured at the camera `at`: while Safe holds
/// the camera and it is still there, one whose share rose past the
/// threshold over the limits' own camera's (all its moves together, though each
/// is within its limit) goes back to the last one that did not.
fn judge(state: &mut State, at: Orbit, s: f32) {
    let Some(l) = limits(state).copied() else {
        return;
    };
    let tab = &mut state.story_tab;
    if !tab.safe || tab.camera != at {
        return;
    }
    if s - l.from > super::story_limits::THRESHOLD {
        tab.camera = tab.fine.map_or(Orbit::default(), |f| l.clamp(f));
    } else {
        tab.fine = Some(at);
    }
}

/// Whether the queued song at `path` has its story made.
fn made(state: &State, path: &Path) -> bool {
    (state.facts.get(path)).is_some_and(|f| f.story == Some(StoryFact::Made))
}

/// How far the story of the queued song at `path` is along.
fn along(state: &State, path: &Path) -> Along {
    Along {
        made: made(state, path),
        drawn: state.prep.song(path).map_or(0, |s| s.story.scenes.len()),
    }
}

/// The song the tab is about: the one picked while queued, else the one
/// the queue is about.
pub fn song(state: &State) -> Option<&Path> {
    let queued = |p: &PathBuf| state.queue.paths.contains(p);
    match &state.story_tab.picked {
        Some(p) if queued(p) => Some(p),
        _ => super::karaoke::song_index(state).map(|i| state.queue.paths[i].as_path()),
    }
}

/// The song's story as read (none: not yet, or another song's).
pub fn inspected(state: &State) -> Option<&Arc<Inspected>> {
    match (&state.story_tab.read, song(state)) {
        (Some((p, Ok(i))), Some(s)) if p == s => Some(i),
        _ => None,
    }
}

/// The song's moods as read (none: not yet, none kept, or another song's).
pub fn moods(state: &State) -> Option<&Arc<Panel>> {
    match (&state.story_tab.moods, song(state)) {
        (Some((p, Some(m))), Some(s)) if p == s => Some(m),
        _ => None,
    }
}

/// Why the song's moods are not shown (none: they are).
pub fn moods_missing(state: &State) -> Option<&'static str> {
    let song = song(state)?;
    match &state.story_tab.moods {
        Some((p, Some(_))) if p == song => None,
        Some((p, None)) if p == song => Some("Its moods are not heard yet"),
        _ => Some("Reading its moods..."),
    }
}

/// Whether the moods of `path` were heard whole this run.
fn moods_heard(state: &State, path: &Path) -> bool {
    (state.prep.song(path))
        .and_then(|s| s.story.moods.as_ref())
        .is_some_and(|m| m.of > 0 && m.done == m.of)
}

/// Why the song's story is not shown (none: it is).
pub fn missing(state: &State) -> Option<String> {
    let Some(song) = song(state) else {
        return Some("Nothing queued: queue a song whose story is made".into());
    };
    match &state.story_tab.read {
        Some((p, Ok(_))) if p == song => None,
        Some((p, Err(why))) if p == song => Some(format!("No story to show: {why}")),
        _ => Some("Reading its story...".into()),
    }
}

/// The song `by` on from the tab's among the queued songs whose story is
/// made, picked.
fn step_song(state: &mut State, by: i32) {
    let with: Vec<&PathBuf> = (state.queue.paths.iter())
        .filter(|p| made(state, p))
        .collect();
    if with.is_empty() {
        state.info("No queued song has its story made yet");
        return;
    }
    let now = song(state).and_then(|s| with.iter().position(|p| p.as_path() == s));
    let n = with.len() as i32;
    let to = match now {
        Some(k) => (k as i32 + by).rem_euclid(n),
        None if by < 0 => n - 1,
        None => 0,
    };
    state.story_tab.picked = Some(with[to as usize].clone());
    state.story_tab.scene = 0;
}

/// The scene `by` on from the one selected, within the story's.
fn step_scene(state: &mut State, by: isize) {
    let n = inspected(state).map_or(0, |i| i.scenes.len());
    let last = n.saturating_sub(1) as isize;
    let at = state.story_tab.scene as isize;
    state.story_tab.scene = at.saturating_add(by).clamp(0, last) as usize;
}

/// The view `by` tabs on from the one shown, round.
fn step_view(state: &mut State, by: i32) {
    let all = View::all();
    let at = all
        .iter()
        .position(|v| *v == state.story_tab.view)
        .unwrap_or(0) as i32;
    let n = all.len() as i32;
    state.story_tab.view = all[(at + by).rem_euclid(n) as usize];
}

/// What the pointer and the window do on the tab.
pub fn act(state: &mut State, what: StoryAction) {
    match what {
        StoryAction::Measure => {
            state.story_tab.measuring = scene_key(state);
            return;
        }
        StoryAction::Scored(at, s) => return judge(state, at, s),
        _ => {}
    }
    let tab = &mut state.story_tab;
    match what {
        StoryAction::Scene(k) => {
            tab.scene = k;
            step_scene(state, 0);
        }
        StoryAction::View(v) => tab.view = v,
        StoryAction::Hold { pan } => {
            tab.held = Some(if pan {
                Held::Panning(tab.camera)
            } else {
                Held::Turning(tab.camera)
            });
        }
        StoryAction::Drag([dx, dy]) => {
            tab.camera = match tab.held {
                Some(Held::Panning(at)) => Orbit {
                    pan: [at.pan[0] + dx, at.pan[1] + dy],
                    ..at
                },
                Some(Held::Turning(at)) => Orbit {
                    yaw: at.yaw - dx * YAW_ACROSS,
                    pitch: at.pitch + dy * PITCH_ACROSS,
                    ..at
                },
                None => return,
            };
        }
        StoryAction::Release => tab.held = None,
        StoryAction::Dolly(steps) => {
            let to = tab.camera.dolly + steps as f32 * DOLLY_STEP;
            tab.camera.dolly = to.min(DOLLY_MOST);
        }
        StoryAction::Reset => tab.camera = Orbit::default(),
        StoryAction::Widest(side) => {
            tab.camera = Orbit {
                yaw: f32::from(side.signum()) * WIDEST,
                ..Orbit::default()
            };
        }
        StoryAction::Holes => tab.holes = !tab.holes,
        StoryAction::Play => tab.moving.playing = !tab.moving.playing,
        StoryAction::Zoom(by) => tab.moving.zoom = stepped(tab.moving.zoom, by, MOVE_ZOOM),
        StoryAction::Strength(by) => {
            tab.moving.strength = stepped(tab.moving.strength, by, MOVE_STRENGTH);
        }
        StoryAction::Song(by) => step_song(state, by),
        StoryAction::Measure | StoryAction::Scored(..) => {}
        StoryAction::Readout(r) => tab.readout = r,
        StoryAction::Quality => tab.quality = !tab.quality,
        StoryAction::Safe => tab.safe = !tab.safe,
        StoryAction::Limits(key, limits, ms) => {
            if tab.measuring.as_ref() == Some(&key) {
                tab.measuring = None;
            }
            tab.limits = Some((key, limits, ms));
            tab.fine = None;
        }
    }
    hold_safe(state);
}

/// What a key does on the tab; whether it was the tab's.
pub(crate) fn apply(state: &mut State, op: Op) -> bool {
    match op {
        Op::Up => step_scene(state, -1),
        Op::Down => step_scene(state, 1),
        Op::Top => step_scene(state, isize::MIN),
        Op::Bottom => step_scene(state, isize::MAX),
        Op::PageUp => step_song(state, -1),
        Op::PageDown => step_song(state, 1),
        Op::StoryView(by) => step_view(state, i32::from(by)),
        Op::StoryReset => act(state, StoryAction::Reset),
        Op::StoryWidest(side) => act(state, StoryAction::Widest(side)),
        Op::StoryHoles => act(state, StoryAction::Holes),
        _ => return false,
    }
    true
}

/// The song's story read where the tab shows and it was not asked for
/// (or was before it was as far along: [`Along`]); a drag let go of once
/// the tab is left.
pub(crate) fn settle(state: &mut State, fx: &mut Vec<Effect>) {
    if !shows(state) {
        state.story_tab.held = None;
        return;
    }
    // Held to the scene's limits: measured first where they are not.
    if state.story_tab.safe && limits(state).is_none() {
        let key = scene_key(state);
        if state.story_tab.measuring != key {
            state.story_tab.measuring = key;
        }
    }
    let Some(song) = song(state).map(Path::to_path_buf) else {
        return;
    };
    let now = (song.clone(), along(state, &song));
    if state.story_tab.asked.as_ref() != Some(&now) {
        if state
            .story_tab
            .asked
            .as_ref()
            .is_some_and(|(p, _)| *p != song)
        {
            state.story_tab.scene = 0;
        }
        state.story_tab.asked = Some(now);
        fx.push(Effect::ReadStory(song.clone()));
    }
    let heard = (song.clone(), moods_heard(state, &song));
    if state.story_tab.moods_asked.as_ref() != Some(&heard) {
        state.story_tab.moods_asked = Some(heard);
        fx.push(Effect::ReadMoods(song, state.rhythm_recipe.clone()));
    }
}

/// Its moods read (none: none kept): kept for the song they were read for.
pub(crate) fn moods_read(state: &mut State, song: PathBuf, read: Option<Arc<Panel>>) {
    state.story_tab.moods = Some((song, read));
}

/// Its story read, or why not: kept for the song it was read for.
pub(crate) fn read(state: &mut State, song: PathBuf, read: Result<Arc<Inspected>, String>) {
    state.story_tab.read = Some((song, read));
    step_scene(state, 0);
}
