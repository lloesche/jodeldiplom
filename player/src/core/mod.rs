//! The UI core: everything the window shows and does, and nothing that
//! draws.
//!
//! - [`State`]: what the player shows and knows.
//! - [`Action`]: every input, from keys (through [`keymap`]) and the
//!   pointer, and from the engine and the background workers.
//! - [`update`]: `(state, action) -> effects`, pure. The [`Effect`]s are
//!   carried out by [`crate::app::App`].
//! - [`Fit`]: what the window's size does to the keys and the pointer, as
//!   the window reports it; the core keeps no geometry of its own.
//! - [`keymap`]: the one table of key bindings, from which the help screen
//!   and the command palette are generated.
//! - [`text`]: the strings the screens show (the signal path, the list
//!   toggle, the status light).
//!
//! The window translates its input into [`Action`]s and draws [`State`]
//! with the [`crate::view`] widgets.

pub mod action;
pub mod book;
mod browse;
pub mod bubbles;
pub mod desk;
mod fit;
pub mod grid;
pub mod header;
mod help;
pub mod history;
pub mod karaoke;
pub mod key;
pub mod keymap;
pub mod lag;
pub mod lanes;
pub mod look_strengths;
pub mod lyric_edit;
pub mod mic;
pub mod mics;
pub mod pick;
pub mod play_gate;
pub mod prep;
pub mod preview;
pub(crate) mod queue;
pub mod sequencer;
pub(crate) mod settings;
pub mod shader_tab;
pub mod shine;
pub mod singing;
pub mod sliders;
pub mod stems;
pub mod story;
pub mod story_limits;
pub mod story_tab;
pub mod sync;
pub mod synth_tab;
#[cfg(test)]
mod test_disk;
pub mod text;
pub mod themes_tab;
pub mod timeview;
pub mod transition;
mod update;
pub mod voice_curve;
pub mod voice_time;
pub(crate) mod work;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use jodel_output::StreamInfo;
use jodel_playback::{PlayState, Route, TrackInfo};

pub use action::{
    Action, Bench, Effect, Facts, GaussiansTold, Heard, Job, LyricsFacts, Placing, QueueFacts,
    RhythmFacts, SettledLyrics, StemOutlines, StoryFact, StoryTold, Struck, Took, WalkPurpose,
    OUTLINE_POINTS, STORY_THUMB_WIDTH,
};
pub use browse::{browser_rows, list_cursor, list_height, list_len, row_entry, shown_title, Row};
pub use fit::Fit;
pub use help::{help_line_count, help_shown, palette_window};
pub use look_strengths::{
    pending as look_strengths_pending, LookStrengthAsk, LookStrengthStamp, LookStrengthsState,
};
pub use play_gate::PendingPlay;
pub use settings::{list_window, FolderPick, FolderRow, SettingsList, SettingsState};
pub use update::update;
pub use work::{
    hydrate, job_done, job_words, readiness, still_to_do, visible_missing, Readiness, StorySong,
};

use crate::browser::{Details, Entry};
use crate::config::Config;
use crate::store::library::{Answered, ItemJob, LibraryJob};

/// The beat analysis of a file, as far as it has come.
#[derive(Clone, Debug)]
pub enum Rhythm {
    /// Asked for, not done yet.
    Pending,
    /// Done.
    Ready(Arc<Rhythmed>),
    /// The file could not be analysed.
    Failed,
}

/// What the analysis of a file gave: its beats (with the grid fixed by
/// hand, where it was) and its waveform.
#[derive(Clone, Debug)]
pub struct Rhythmed {
    /// The beats as they count: the analysis, with a grid fixed by hand
    /// in place of its own.
    pub analysis: Arc<jodel_rhythm::Analysis>,
    /// The analysis as it found the beats.
    pub found: Arc<jodel_rhythm::Analysis>,
    /// The mix's waveform and the stems', when they were made.
    pub waveform: Option<Arc<jodel_rhythm::waveform::Waveform>>,
    /// Precomputed look strengths for this song, loaded/measured in background
    /// preparation ([`crate::work::look_strengths`]).
    pub look_strengths: Arc<crate::work::look_strengths::LookStrengths>,
}

impl Rhythmed {
    /// The analysis as found, nothing fixed.
    pub fn new(
        analysis: jodel_rhythm::Analysis,
        waveform: Option<jodel_rhythm::waveform::Waveform>,
    ) -> Rhythmed {
        let analysis = Arc::new(analysis);
        Rhythmed {
            found: Arc::clone(&analysis),
            analysis,
            waveform: waveform.map(Arc::new),
            look_strengths: Arc::default(),
        }
    }

    /// Attaches precomputed look strengths loaded during background preparation.
    pub fn with_look_strengths(
        mut self,
        look_strengths: Arc<crate::work::look_strengths::LookStrengths>,
    ) -> Rhythmed {
        self.look_strengths = look_strengths;
        self
    }

    /// The analysis with `grid` fixed by hand in place of its own.
    pub fn with_grid(mut self, grid: &grid::Grid) -> Rhythmed {
        self.analysis = Arc::new(grid.apply(&self.found));
        self
    }

    /// Whether the grid was fixed by hand.
    pub fn fixed(&self) -> bool {
        !Arc::ptr_eq(&self.analysis, &self.found)
    }

    /// The track's length as its analysis and waveform know it, in seconds.
    pub fn length(&self) -> f64 {
        self.analysis
            .duration
            .max(self.waveform.as_ref().map_or(0.0, |w| w.duration()))
    }
}

/// Below this agreement among the beat trackers, no BPM is shown.
pub const MIN_CONFIDENCE: f64 = 0.5;
/// Tracks after the playing one whose beats are analysed ahead.
pub const RHYTHM_AHEAD: usize = 2;

/// How far `←`/`→` seek, in seconds.
pub const SEEK_STEP: f64 = 5.0;
/// How long a message stays in the status line, in milliseconds.
pub const MESSAGE_MS: u64 = 6_000;
/// Two clicks on the same row within this many milliseconds do what
/// `enter` does on it.
pub const DOUBLE_CLICK_MS: u64 = 450;
/// Settings changed with keys or clicks reach the engine this many
/// milliseconds after the last change ([`State::settings_due`]), so
/// stepping through values moves the track to its new route once, not at
/// each step (the output stays open).
pub const SETTINGS_DELAY_MS: u64 = 400;

/// Which screen fills the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Screen {
    /// The list pane, the right column and the bottom bar.
    Main,
    /// The cover as large as the window holds it, the track's title,
    /// artist, album, format and tempo over its bottom.
    NowPlaying,
    /// The output device, the headroom and the player's other settings.
    Settings,
    /// Every key binding, from the keymap.
    Help,
    /// Karaoke mode ([`karaoke`]): the lyrics over the cover, fullscreen in
    /// the window.
    Karaoke,
}

/// What the list pane shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The file browser.
    Browser,
    /// The play queue.
    Queue,
    /// The track playing and the next one, their waveforms and bars
    /// ([`transition::tab`]); it takes the whole width.
    Transition,
    /// Karaoke set up: the voice's and the microphone's levels, and the
    /// way into Karaoke mode ([`karaoke`]); the whole width too.
    Karaoke,
    /// The mixer as a desk: the strips with their faders and meters, the
    /// microphone's strip and the master ([`desk`]); the whole width too.
    Mixer,
    /// A synth: the sound library, a sound's patch edited, loaded and
    /// saved, a keyboard ([`synth_tab`]); the whole width too.
    Synth,
    /// The jingles' library and the sequencer a jingle is made in, its
    /// tracks each playing an instrument ([`sequencer`]); the whole width
    /// too.
    Sequencer,
    /// The themes: each one's instruments' swaps and events' jingles
    /// ([`themes_tab`]); the whole width too.
    Themes,
    /// Karaoke mode's looks as a workbench: the song's pictures drawn
    /// through a look, its presets, passes, knobs and drivers
    /// ([`shader_tab`]); the whole width too.
    Shader,
    /// A song's generated story as a workbench: its scenes, their words,
    /// pictures, depth and Gaussians in a viewer moved by the pointer
    /// ([`story_tab`]); the whole width too.
    Story,
}

impl Side {
    /// The tabs, in the order `tab` goes through them.
    pub const ALL: [Side; 10] = [
        Side::Browser,
        Side::Queue,
        Side::Transition,
        Side::Karaoke,
        Side::Mixer,
        Side::Synth,
        Side::Sequencer,
        Side::Themes,
        Side::Shader,
        Side::Story,
    ];

    /// The list it is, if it is one (the browser, the queue); the other
    /// tabs are none, each taking the whole width.
    pub fn list(self) -> Option<ListKind> {
        match self {
            Side::Browser => Some(ListKind::Browser),
            Side::Queue => Some(ListKind::Queue),
            Side::Transition
            | Side::Karaoke
            | Side::Mixer
            | Side::Synth
            | Side::Sequencer
            | Side::Themes
            | Side::Shader
            | Side::Story => None,
        }
    }

    /// Its name on its tab.
    pub fn label(self) -> &'static str {
        match self {
            Side::Browser => "Browser",
            Side::Queue => "Queue",
            Side::Transition => "Transition",
            Side::Karaoke => "Karaoke",
            Side::Mixer => "Mixer",
            Side::Synth => "Synth",
            Side::Sequencer => "Sequencer",
            Side::Themes => "Themes",
            Side::Shader => "Shader",
            Side::Story => "Story",
        }
    }

    /// Whether it takes the whole width (no right column): no list.
    pub fn wide(self) -> bool {
        self.list().is_none()
    }
}

/// The tabs that are lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListKind {
    /// The file browser.
    Browser,
    /// The play queue.
    Queue,
}

/// The file browser's state.
#[derive(Clone, Debug, Default)]
pub struct BrowserState {
    /// The folder shown.
    pub dir: PathBuf,
    /// Its parent row, folders and playable files, sorted folders first.
    pub entries: Vec<Entry>,
    /// The folder is being listed.
    pub loading: bool,
    /// Why the folder could not be listed.
    pub error: Option<String>,
    /// The selected row.
    pub cursor: usize,
    /// The first row shown.
    pub scroll: usize,
    /// The filter typed after `/`.
    pub filter: Option<Filter>,
    /// The recursive filename search below [`BrowserState::dir`].
    pub search: Option<Search>,
    /// Ids for searches, so late results of a cancelled one are ignored.
    pub next_search: u64,
    /// The child last selected in each folder, to reselect it on the way
    /// back up.
    pub last_child: HashMap<PathBuf, PathBuf>,
    /// What was typed to jump to a name (lowercase), and when the last key
    /// came ([`State::now_ms`]); a pause of [`TYPE_AHEAD_MS`] starts anew.
    pub typed: String,
    /// When the last type-ahead key came.
    pub typed_at: u64,
    /// Where to go when the folder shown at the start (the one the session
    /// remembered) cannot be listed.
    pub fallback: Option<PathBuf>,
}

/// How long a pause in typing starts a new type-ahead jump, in ms.
pub const TYPE_AHEAD_MS: u64 = 1000;

/// The filter of the current folder (or the search of the help).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    /// What was typed.
    pub text: String,
    /// Keys go to the filter line (until `enter` or `esc`).
    pub editing: bool,
}

/// A recursive filename search.
#[derive(Clone, Debug, Default)]
pub struct Search {
    /// Matches results to the search that produced them.
    pub id: u64,
    /// The text searched for.
    pub query: String,
    /// Files and folders whose name contains the query, as found.
    pub hits: Vec<Entry>,
    /// The walk has finished.
    pub done: bool,
}

/// The play queue, as the engine reports it.
#[derive(Clone, Debug, Default)]
pub struct QueueState {
    /// The files, in play order.
    pub paths: Vec<PathBuf>,
    /// The track being heard.
    pub current: Option<usize>,
    /// The selected row.
    pub cursor: usize,
    /// The first row shown.
    pub scroll: usize,
    /// Changes sent to the engine whose queue has not come back yet (the
    /// user's edits, [`queue::edit`], an undo's or redo's arrangement, a
    /// load), which the queue here has already: the engine's queues from
    /// before the last are not taken.
    pub pending: usize,
    /// The songs as the history's last snapshot of them holds them, shared
    /// with the next while they are the same.
    pub shared: Option<std::sync::Arc<Vec<PathBuf>>>,
    /// A row is being dragged to another place with the mouse.
    pub dragging: bool,
}

/// The track being heard, from the engine's `TrackStarted`.
#[derive(Clone, Debug)]
pub struct NowTrack {
    /// Its index in the queue.
    pub index: usize,
    /// The file: format, tags, cover.
    pub info: Arc<TrackInfo>,
    /// The route the rate policy chose.
    pub route: Route,
    /// What the output was opened at.
    pub output: StreamInfo,
    /// The output's name.
    pub device: String,
}

/// What is playing.
#[derive(Clone, Debug)]
pub struct Playing {
    /// The track being heard.
    pub track: Option<NowTrack>,
    /// Playing, paused or stopped.
    pub state: PlayState,
    /// Seconds into the track, as heard.
    pub position: f64,
    /// The last position the engine told: where a head's output frames are
    /// in the song. None since a track started, a seek or a jump, until the
    /// next.
    pub anchor: Option<Anchor>,
    /// Output frames a second of the track took between the last two
    /// positions told (a transition's next track goes at another speed for
    /// a while); `None` before two.
    pub speed: Option<f64>,
    /// How many times the anchor was forgotten ([`Playing::forget_anchor`]):
    /// a frame worked out before one is not a frame of the same song's
    /// place after it.
    pub anchors_forgotten: u64,
    /// Samples the resampler clipped, as heard, since the track (or the
    /// last seek) started.
    pub clipped: u64,
    /// The key the song plays in, in semitones from its own, as asked
    /// (shown at once; the engine's word on it, [`super::key`]).
    pub key: i8,
    /// How fast the song goes by as last told, in its seconds a second
    /// ([`jodel_playback::Position::pace`]): 1 playing, a scrub's speed.
    pub pace: f64,
    /// A scrub is heard ([`jodel_playback::Event::Scrubbing`]): the
    /// positions told are where it reads, no anchor for what follows.
    pub scrubbing: bool,
}

impl Default for Playing {
    fn default() -> Self {
        Playing {
            track: None,
            state: PlayState::Stopped,
            position: 0.0,
            anchor: None,
            speed: None,
            anchors_forgotten: 0,
            clipped: 0,
            key: 0,
            pace: 1.0,
            scrubbing: false,
        }
    }
}

/// A frame of the player's output: stream frame `frame` of head `head`
/// ([`jodel_playback::TrackStart::head`]). A transition's next track plays
/// on the player's other head, and from its hand-over the output frames
/// told are that head's, counted from its first: a frame is a frame of the
/// head it was told with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadFrame {
    /// The head.
    pub head: usize,
    /// Its output's stream frame.
    pub frame: u64,
}

/// A position the engine told ([`jodel_playback::Position`]): track `index`
/// heard at `at`, `seconds` into it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    /// The track's index in the queue.
    pub index: usize,
    /// The output frame heard, and its head.
    pub at: HeadFrame,
    /// Seconds into the track there.
    pub seconds: f64,
}

impl Playing {
    /// A position the engine told, of the track heard: where it is, how
    /// fast it goes, and the anchor there (none while it is scrubbed: its
    /// frames are not the song's at a speed).
    pub fn told(&mut self, position: &jodel_playback::Position) {
        if self
            .track
            .as_ref()
            .is_some_and(|t| t.index == position.index)
        {
            self.position = position.seconds;
            self.pace = position.pace;
            if self.scrubbing {
                return;
            }
            let (head, frame) = (position.head, position.output_frame);
            self.anchor_at(Anchor {
                index: position.index,
                at: HeadFrame { head, frame },
                seconds: position.seconds,
            });
        }
    }

    /// A position told: the output's speed through the track since the
    /// last (of the same track on the same head: none across a hand-over),
    /// and the anchor there.
    pub fn anchor_at(&mut self, at: Anchor) {
        if let Some(was) = self.anchor {
            let dt = at.seconds - was.seconds;
            let same = was.index == at.index && was.at.head == at.at.head;
            if same && dt > 0.01 && at.at.frame > was.at.frame {
                self.speed = Some((at.at.frame - was.at.frame) as f64 / dt);
            }
        }
        self.anchor = Some(at);
    }

    /// The positions told before say nothing of what follows (another
    /// track, a seek, a jump).
    pub fn forget_anchor(&mut self) {
        self.anchor = None;
        self.speed = None;
        self.anchors_forgotten += 1;
    }

    /// The frame of the playing track's output where `seconds` into it is
    /// heard: from the last position told, at the output's speed through
    /// the track. `None` before two positions of it were told since it
    /// started (or a seek, or a jump), and for a time before the output's
    /// first frame.
    pub fn frame_at(&self, seconds: f64) -> Option<HeadFrame> {
        let track = self.track.as_ref()?;
        let anchor = self.anchor.filter(|a| a.index == track.index)?;
        let frame = anchor.at.frame as f64 + (seconds - anchor.seconds) * self.speed?;
        (frame >= 0.0).then(|| HeadFrame {
            head: anchor.at.head,
            frame: frame.round() as u64,
        })
    }

    /// The track's length in seconds, when known.
    pub fn duration(&self) -> Option<f64> {
        let track = self.track.as_ref()?;
        track.info.duration().map(|d| d.as_secs_f64())
    }
}

/// An output device the settings offer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceChoice {
    /// The id to store; `None` is "the system default".
    pub id: Option<String>,
    /// The name.
    pub name: String,
    /// What it takes (its mix format), in a few words.
    pub summary: String,
}

/// The settings rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsRow {
    /// The output device.
    Device,
    /// The gain below full scale on resampled routes.
    Headroom,
    /// Tempo, beat pulse and beat analysis on or off.
    Tempo,
    /// The beat methods vote, or one decides.
    Voting,
    /// A beat method: a checkbox while voting, else a radio button.
    Method(jodel_rhythm::Method),
    /// A stem turned on or off is heard from the next bar, or at once.
    StemSwitch,
    /// What the next-track key does: cut, or mix in.
    SkipMix,
    /// The preset it mixes in by: the Transition tab's, or one of its own.
    SkipPreset,
    /// Prepare story backgrounds for the queue.
    StoryMode,
    /// The karaoke game's theme ([`crate::theme::THEMES`]).
    Theme,
    /// An installed lyrics aligner, by its version
    /// ([`crate::work::lyrics::aligners::INSTALLED`]): off, run on new
    /// songs, or the default.
    Aligner(u32),
    /// Where the player's data is kept (chosen in a folder list; moved there).
    DataFolder,
}

impl SettingsRow {
    /// Every row, top to bottom: an aligner's for each installed
    /// ([`crate::work::lyrics::aligners::INSTALLED`]), in their order;
    /// made once.
    pub fn all() -> &'static [SettingsRow] {
        static ALL: std::sync::LazyLock<Vec<SettingsRow>> = std::sync::LazyLock::new(rows);
        &ALL
    }
}

/// The settings rows, top to bottom ([`SettingsRow::all`]).
fn rows() -> Vec<SettingsRow> {
    let mut rows = vec![
        SettingsRow::Device,
        SettingsRow::Headroom,
        SettingsRow::Tempo,
        SettingsRow::Voting,
        SettingsRow::Method(jodel_rhythm::Method::Flux),
        SettingsRow::Method(jodel_rhythm::Method::Network),
        SettingsRow::StemSwitch,
        SettingsRow::SkipMix,
        SettingsRow::SkipPreset,
        SettingsRow::Theme,
        SettingsRow::StoryMode,
    ];
    let aligners = crate::work::lyrics::aligners::INSTALLED.iter();
    rows.extend(aligners.map(|a| SettingsRow::Aligner(a.version())));
    rows.push(SettingsRow::DataFolder);
    rows
}

impl SettingsRow {
    /// The row's label (the next-track key's from the keymap).
    pub fn label(self) -> String {
        let label = match self {
            SettingsRow::Device => "Output device",
            SettingsRow::Headroom => "Headroom",
            SettingsRow::Tempo => "Tempo and beats",
            SettingsRow::Voting => "Beat voting",
            SettingsRow::Method(jodel_rhythm::Method::Flux) => "Spectral flux",
            SettingsRow::Method(jodel_rhythm::Method::Network) => "Beat This! network",
            SettingsRow::StemSwitch => "Stem switching",
            SettingsRow::SkipMix => {
                return format!(
                    "Next track ({})",
                    keymap::hint(keymap::Context::Global, keymap::Op::Skip)
                )
            }
            SettingsRow::SkipPreset => "Its transition",
            SettingsRow::Theme => "Karaoke theme",
            SettingsRow::StoryMode => "Story Mode",
            SettingsRow::Aligner(v) => {
                let installed = crate::work::lyrics::aligners::INSTALLED.iter();
                return match installed.into_iter().find(|a| a.version() == v) {
                    Some(a) => format!("Aligner v{v} · {}", a.name()),
                    None => format!("Aligner v{v}"),
                };
            }
            SettingsRow::DataFolder => "Data folder",
        };
        label.to_owned()
    }

    /// Whether it belongs to the row above it (shown set in under it).
    pub fn under(self) -> bool {
        matches!(self, SettingsRow::Method(_) | SettingsRow::SkipPreset)
    }
}

/// What the beat analysis runs: its methods, and whether its cues listen
/// to stems separated on the GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RhythmRecipe {
    /// The beat methods.
    pub methods: Vec<jodel_rhythm::Method>,
    /// Stems for the cues.
    pub stems: bool,
}

/// What the files of the queue were last asked to be got ready by
/// ([`Effect::PrepareRhythm`], [`Effect::PrepareLyrics`], [`Effect::WantStories`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prepared {
    /// The files, from the one playing on, round the queue.
    pub order: Vec<PathBuf>,
    /// The analysis's recipe; `None`: no analysis (the tempo is off).
    pub recipe: Option<RhythmRecipe>,
    /// The songs whose analyses were last asked for (checked, owing them).
    pub rhythm_order: Vec<PathBuf>,
    /// The songs whose lyrics were last asked for (checked, owing them).
    pub lyrics_order: Vec<PathBuf>,
    /// The songs whose stories were last asked for, in order
    /// ([`Effect::WantStories`]).
    pub stories: Vec<StorySong>,
    /// Whether the first of them was asked for as the song held to play.
    pub held: bool,
}

/// The GPU: checked at startup (at least 8 GB of video memory), its name
/// reported to the core once the background worker starts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Gpu {
    /// Still being looked for.
    #[default]
    Looking,
    /// This one.
    Present(String),
}

/// A move of the data folder, as the settings show it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DataMove {
    /// Where it goes.
    pub to: PathBuf,
    /// The share moved (0 to 1).
    pub share: f64,
    /// Bytes moved, and in all.
    pub done: u64,
    /// See [`DataMove::done`].
    pub total: u64,
    /// Why it stopped (a full disk): `enter` on the row tries again.
    pub failure: Option<String>,
    /// It is done.
    pub finished: bool,
}

/// The command palette.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Palette {
    /// What was typed.
    pub text: String,
    /// The selected command among the matches.
    pub cursor: usize,
}

/// How a message is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Something happened.
    Info,
    /// Something failed.
    Error,
}

/// A line in the status bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    /// The text.
    pub text: String,
    /// Info or error.
    pub level: Level,
    /// When it goes away ([`State::now_ms`] clock).
    pub until_ms: u64,
}

/// What the last press landed on and when ([`State::now_ms`]), to tell a
/// second press on the same within [`DOUBLE_CLICK_MS`]: a double click.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoubleClick<T>(Option<(T, u64)>);

impl<T> Default for DoubleClick<T> {
    fn default() -> Self {
        DoubleClick(None)
    }
}

impl<T: PartialEq + Copy> DoubleClick<T> {
    /// A press on `what` at `now`: whether it is the second of a double
    /// click (the press after it is a first again).
    pub fn press(&mut self, what: T, now: u64) -> bool {
        let double = self
            .0
            .is_some_and(|(was, at)| was == what && now.saturating_sub(at) <= DOUBLE_CLICK_MS);
        self.0 = (!double).then_some((what, now));
        double
    }

    /// The last press forgotten: the next is a first.
    pub fn forget(&mut self) {
        self.0 = None;
    }
}

/// Everything the UI shows and knows.
#[derive(Clone, Debug)]
pub struct State {
    /// What the window's size does to the keys and the pointer, as last
    /// reported ([`Action::Fit`]).
    pub fit: Fit,
    /// Milliseconds since the start, from [`Action::Tick`].
    pub now_ms: u64,
    /// Whether the window has the keyboard's focus, as last reported
    /// ([`Action::Focused`]): the preparation's sounds keep quiet without it.
    pub focused: bool,
    /// The screen shown.
    pub screen: Screen,
    /// What the list pane shows.
    pub side: Side,
    /// The file browser.
    pub browser: BrowserState,
    /// The queue.
    pub queue: QueueState,
    /// What each file is, read in the background, for this session.
    pub details: HashMap<PathBuf, Details>,
    /// Where queues are saved as playlists (`ctrl+s`, `ctrl+l`); `None`:
    /// nowhere.
    pub queues_dir: Option<PathBuf>,
    /// Files whose details were asked for and have not arrived.
    pub pending: HashSet<PathBuf>,
    /// What is playing.
    pub playing: Playing,
    /// The settings screen.
    pub settings: SettingsState,
    /// The settings in force (and in the config file).
    pub config: Config,
    /// Where settings changed in the UI are saved, if anywhere.
    pub config_file: Option<PathBuf>,
    /// The data folder in use ([`crate::store::dirs::Data`]), if there is one.
    pub data_dir: Option<PathBuf>,
    /// A move of the data folder, while one is under way (and once it has
    /// ended this run).
    pub data_move: Option<DataMove>,
    /// The help screen's first line.
    pub help_scroll: usize,
    /// The search of the help typed after `/` there.
    pub help_search: Option<Filter>,
    /// The open command palette.
    pub palette: Option<Palette>,
    /// The status line.
    pub message: Option<Message>,
    /// The seek bar is being dragged: the fraction under the pointer.
    pub seek_drag: Option<f64>,
    /// The last click on a list row: its side and row.
    pub last_click: DoubleClick<(Side, usize)>,
    /// A file to play as soon as its folder is listed (the `path` argument).
    pub autoplay: Option<PathBuf>,
    /// This run plays into the null output whatever the device setting.
    pub null_output: bool,
    /// When changed settings are to be sent to the engine ([`State::now_ms`]
    /// clock; [`SETTINGS_DELAY_MS`] after the last change).
    pub settings_due: Option<u64>,
    /// Quit was asked for.
    pub quit: bool,
    /// The beat analyses of the playing track and the next ones.
    pub rhythm: HashMap<PathBuf, Rhythm>,
    /// The files last asked to be analysed, in order.
    pub rhythm_wanted: Vec<PathBuf>,
    /// The recipe they were asked for with.
    pub rhythm_recipe: RhythmRecipe,
    /// The files last asked to be got ready ahead, and the recipe.
    pub prepared: Prepared,
    /// The files a worker is busy with, and with what.
    pub working: HashMap<PathBuf, Vec<Job>>,
    /// The work done for each file, its results in the caches
    /// ([`Action::Ready`]); the analysis by the recipe in `prepared`.
    pub ready: HashMap<PathBuf, Vec<Job>>,
    /// What each file's finished work found, for the queue's icons.
    pub facts: HashMap<PathBuf, QueueFacts>,
    /// The work each file of the queue is got ready by (a worker for
    /// each): the analysis always, the lyrics and the story where the app
    /// has their workers. A file is ready when all of it is done.
    pub preparing: Vec<Job>,
    /// The GPU for stems.
    pub gpu: Gpu,
    /// What the engine and the mixer were last given of the stems
    /// ([`stems::follow`]).
    pub stems_sent: stems::StemsSent,
    /// The Transition tab.
    pub transition: transition::tab::TransitionTab,
    /// The Karaoke tab and mode.
    pub karaoke: karaoke::KaraokeState,
    /// The Mixer tab: the desk's settings and what it shows.
    pub desk: desk::DeskState,
    /// The Synth tab: the sound selected, the search, the name being
    /// written, the keys held.
    pub synth: synth_tab::SynthTab,
    /// The instruments edited on the Synth tab and kept in the data
    /// folder: what the effects play, each as the theme in force swaps it.
    pub instruments: book::InstrumentBook,
    /// Whether the libraries are not written this session (the user's data
    /// not all taken into their layout: [`crate::themes::migrate`]):
    /// keeping and setting back are refused up front.
    pub library_read_only: bool,
    /// The jingles edited on the Sequencer tab and kept in the data folder
    /// (each kept, else as built, is what the game plays).
    pub jingles: book::JingleBook,
    /// What was edited on the tabs that keep a history ([`history`]).
    pub history: history::History,
    /// The Sequencer tab: the jingle selected, its grid, the search, the
    /// header's prompt, the previews' own.
    pub sequencer: sequencer::SequencerTab,
    /// Every theme with its tables, and the libraries' lists, as the tabs
    /// list them (read where the files are).
    pub catalog: crate::themes::catalog::Catalog,
    /// The Themes tab: the theme selected, its section, the event or swap
    /// selected, the list open.
    pub themes_tab: themes_tab::ThemesTab,
    /// The Shader tab: the look selected, the search, the pass selected.
    pub shader: shader_tab::ShaderTab,
    /// The Story tab: the song and scene shown, the view, the camera.
    pub story_tab: story_tab::StoryTab,
    /// The looks edited on the Shader tab, the presets beneath and the
    /// ones kept in the data folder over them or their own.
    pub looks: book::LookBook,
    /// The microphone as last read (once a drawn frame), while one is
    /// open.
    pub mic: Option<mic::MicReading>,
    /// Seconds into the playing track as heard when the last frame was
    /// drawn (a frontend's smoothed position), so the Transition tab's keys and
    /// clicks act on what was seen; `None`: the position reported.
    pub drawn_heard: Option<f64>,
    /// The clock ([`State::now_ms`]) when the last frame was drawn: what
    /// moves by itself between ticks (a block sliding) is drawn by it.
    pub drawn_ms: Option<u64>,
    /// The preview while Ctrl is held in the browser ([`preview`]).
    pub preview: preview::PreviewState,
    /// A queued track waiting to play until its preparation finishes
    /// ([`play_gate`]).
    pub pending_play: Option<PendingPlay>,
    /// Whether the engine was last told [`jodel_playback::Command::HoldAtEnd`].
    pub hold_sent: bool,
    /// Queue row just started via `Command::Play`, before `Event::TrackStarted`
    /// arrives, so `HoldAtEnd` tracking knows its successor immediately.
    pub(crate) hold_for: Option<usize>,
    /// Whether background preparation separates stems (always `true` in the
    /// shipped player; tests without a GPU may set this `false`).
    pub separate_stems: bool,
    /// Background theme look-strength preparation state ([`look_strengths`]).
    pub look_strengths: LookStrengthsState,
    /// What the songs' work found as it went, for the queue's captions
    /// and the preparation view ([`prep`]).
    pub prep: prep::Prep,
    /// What this session knows of the songs' kept work ([`work::VerifyState`]).
    pub verify: work::VerifyState,
}

impl State {
    /// The milliseconds of the frame being drawn (never behind [`State::now_ms`]).
    pub fn frame_ms(&self) -> u64 {
        self.drawn_ms.unwrap_or(0).max(self.now_ms)
    }

    /// The earliest completion time across active right-click viewport eases
    /// (Edit Mode and currently active Transition blocks).
    pub(crate) fn active_ease_due(&self) -> Option<u64> {
        let edit_due = karaoke::edit::edit_mode(self).and_then(|e| e.inspector.view.ease_due());
        let transition_due = [lanes::Block::Now, lanes::Block::Next, lanes::Block::Prev]
            .into_iter()
            .filter_map(|b| transition::tab::block(self, b).view.ease_due())
            .min();
        [edit_due, transition_due].into_iter().flatten().min()
    }

    /// Forgets finished viewport eases across Edit Mode and Transition blocks.
    pub(crate) fn tick_eases(&mut self) {
        let now = self.frame_ms();
        if let Some(e) = self.karaoke.edit.as_mut() {
            e.inspector.view.tick(now);
        }
        self.transition.now.view.tick(now);
        self.transition.next.view.tick(now);
        self.transition.prev.view.tick(now);
    }

    /// The engine confirmed a seek to `seconds`: drop matching pending seek
    /// targets on playback-following views so active eases track live playback.
    pub(crate) fn seeked_eases(&mut self, seconds: f64) {
        if let Some(e) = self.karaoke.edit.as_mut() {
            e.inspector.view.seeked(seconds);
        }
        self.transition.now.view.seeked(seconds);
    }

    /// Cancels active eases on views that follow the playing track.
    pub(crate) fn cancel_playback_eases(&mut self) {
        if let Some(e) = self.karaoke.edit.as_mut() {
            e.inspector.view.cancel_ease();
        }
        self.transition.now.view.cancel_ease();
    }

    /// Cancels active eases on every viewport (Edit Mode and all Transition
    /// blocks).
    pub(crate) fn cancel_all_eases(&mut self) {
        self.cancel_playback_eases();
        self.transition.next.view.cancel_ease();
        self.transition.prev.view.cancel_ease();
    }

    /// When the soonest thing is due ([`State::now_ms`] clock): changed
    /// settings to send, a paused song's count-in, a song waited for no
    /// longer waiting on its check, a preview to start (Ctrl held long enough), Karaoke mode's controls to fade out, its
    /// pointer to hide.
    pub fn due(&self) -> Option<u64> {
        [
            self.settings_due,
            self.karaoke.resume_at,
            karaoke::check_due(self),
            self.preview.due,
            karaoke::controls::due(self),
            karaoke::pointer::due(self),
            self.active_ease_due(),
            prep::due(self),
            work::unread_due(self),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// A state with the browser in `dir` and the given settings, before the
    /// window has reported its size ([`State::fit`]).
    pub fn new(dir: PathBuf, config: Config) -> State {
        let desk = desk::DeskState::new(&config);
        let themes_tab = themes_tab::ThemesTab::on(config.karaoke_theme.name);
        let transition =
            transition::tab::TransitionTab::with(config.transition_preset, config.transition_tempo);
        State {
            fit: Fit::default(),
            now_ms: 0,
            focused: true,
            screen: Screen::Main,
            side: Side::Browser,
            browser: BrowserState {
                dir,
                loading: true,
                ..BrowserState::default()
            },
            queue: QueueState::default(),
            details: HashMap::new(),
            queues_dir: None,
            pending: HashSet::new(),
            playing: Playing::default(),
            settings: SettingsState::default(),
            config,
            config_file: None,
            data_dir: None,
            data_move: None,
            help_scroll: 0,
            help_search: None,
            palette: None,
            message: None,
            seek_drag: None,
            last_click: DoubleClick::default(),
            autoplay: None,
            null_output: false,
            settings_due: None,
            quit: false,
            rhythm: HashMap::new(),
            rhythm_wanted: Vec::new(),
            prepared: Prepared::default(),
            working: HashMap::new(),
            ready: HashMap::new(),
            facts: HashMap::new(),
            preparing: vec![Job::Rhythm],
            rhythm_recipe: RhythmRecipe::default(),
            gpu: Gpu::Looking,
            stems_sent: stems::StemsSent::default(),
            transition,
            karaoke: karaoke::KaraokeState::default(),
            desk,
            synth: synth_tab::SynthTab::default(),
            instruments: book::InstrumentBook::default(),
            library_read_only: false,
            jingles: book::JingleBook::default(),
            history: history::History::default(),
            sequencer: sequencer::SequencerTab::default(),
            catalog: crate::themes::catalog::Catalog::default(),
            themes_tab,
            shader: shader_tab::ShaderTab::default(),
            story_tab: story_tab::StoryTab::default(),
            looks: book::LookBook::default(),
            mic: None,
            drawn_heard: None,
            drawn_ms: None,
            preview: preview::PreviewState::default(),
            pending_play: None,
            hold_sent: false,
            hold_for: None,
            separate_stems: true,
            look_strengths: LookStrengthsState::default(),
            prep: prep::Prep::default(),
            verify: work::VerifyState::default(),
        }
    }

    /// Whether the main screen shows `side` (a palette over it included).
    pub fn showing(&self, side: Side) -> bool {
        self.screen == Screen::Main && self.side == side
    }

    /// The libraries and the themes' tables as read (at the start, and
    /// after each of the library's jobs): the instruments' and the jingles'
    /// books (the edits not kept carried onto them), the catalog (the tabs'
    /// list of them), and the job it answers.
    pub fn take_library(&mut self, fresh: crate::store::library::Reloaded) {
        self.instruments = self.instruments.carried_onto(fresh.instruments);
        self.jingles = self.jingles.carried_onto(fresh.jingles);
        self.catalog = fresh.catalog;
        // An instrument renamed: the jingles' edits not kept yet play it
        // under its new name, as the library's files do now.
        if let Some(Answered {
            job: LibraryJob::Instrument(ItemJob::Rename { from, to }),
            done: Ok(()),
        }) = &fresh.answered
        {
            self.jingles.rename_instrument(from, to);
        }
        self.history.follow(fresh.answered.as_ref());
        // The job it answers, if any: a failure said once, by the tab
        // waiting for it, else here.
        let answered = fresh.answered;
        let said = header::answered::<synth_tab::InstrumentLibrary>(self, answered.as_ref())
            || header::answered::<sequencer::JingleLibrary>(self, answered.as_ref());
        if let Some(Answered {
            job,
            done: Err(why),
        }) = answered.as_ref().filter(|_| !said)
        {
            self.error(header::failure(job, why));
        }
    }

    /// The looks kept as read (at the start, and after each of their
    /// writer's jobs): the book read over them (the edits not kept carried
    /// over: a keep that did not land is an edit again), the history
    /// following a look deleted, a failure said.
    pub fn take_looks(&mut self, read: crate::store::looks::LooksRead) {
        self.looks = self.looks.reloaded(read.kept);
        self.history.follow(read.answered.as_ref());
        if let Some(Err(why)) = read.answered.map(|a| a.done) {
            self.error(why);
        }
    }

    /// Whether the keys act on `side`: it shows, and no palette is over it.
    pub fn keys_on(&self, side: Side) -> bool {
        self.showing(side) && self.palette.is_none()
    }

    /// A message for the status line, as information.
    pub(crate) fn info(&mut self, text: impl Into<String>) {
        self.say(Level::Info, text);
    }

    /// A message for the status line, as a failure.
    pub(crate) fn error(&mut self, text: impl Into<String>) {
        self.say(Level::Error, text);
    }

    fn say(&mut self, level: Level, text: impl Into<String>) {
        self.message = Some(Message {
            text: text.into(),
            level,
            until_ms: self.now_ms + MESSAGE_MS,
        });
    }

    /// Seconds into the playing track as last drawn ([`State::drawn_heard`]),
    /// else as reported.
    pub fn heard(&self) -> f64 {
        self.drawn_heard.unwrap_or(self.playing.position)
    }

    /// The karaoke game's theme in force now: what its tiers' colours, its
    /// effects' dress, the backdrop's grade and its sounds' patches are
    /// read from, frame by frame (the settings' theme). The game's looks
    /// and sounds are always in it (the Themes tab shows and hears any
    /// theme: [`themes_tab`]).
    pub fn theme(&self) -> &'static crate::theme::Theme {
        self.config.karaoke_theme
    }

    /// The look drawn over Karaoke mode's backdrop now: the Shader tab's
    /// while it shows (as edited), else the theme's preset as the user kept
    /// it, or as built ([`crate::theme::Theme::look`], from the looks'
    /// book: edits not kept are the tab's alone), else none. A song has no
    /// look of its own.
    pub fn look(&self) -> Option<&jodel_looks::Look> {
        if shader_tab::shows(self) {
            return Some(shader_tab::look(self));
        }
        self.theme().look.and_then(|id| self.looks.stored(id))
    }

    /// The selected settings row.
    pub fn settings_row(&self) -> SettingsRow {
        let all = SettingsRow::all();
        all[self.settings.row.min(all.len() - 1)]
    }

    /// The device the settings name, for people.
    pub fn device_label(&self) -> String {
        if self.null_output {
            return "null output (--null)".into();
        }
        match &self.config.device {
            None => "system default".into(),
            Some(id) => self
                .settings
                .devices
                .as_ref()
                .and_then(|list| list.iter().find(|d| d.id.as_deref() == Some(id)))
                .map_or_else(|| id.clone(), |d| d.name.clone()),
        }
    }
}
