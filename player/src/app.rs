//! The running player behind the window: the [`State`], the
//! playback engine, the background workers, the spectrum and the cover.
//!
//! The engine plays on the Lead input of a mixer that owns the device
//! ([`crate::desk_wiring`]): its main alone at gain 1 reaches the device
//! bit for bit, its stems on strips of their own. The preview's players
//! ([`crate::preview`]) are guests on it, and the spectrum is the mixer's:
//! what the device plays.
//!
//! The window creates an [`App`], feeds it [`Action`]s from its input
//! ([`App::dispatch`]), calls [`App::pump`] to take in what the engine and
//! the workers sent, and draws [`App::state`] with [`crate::view`].
//!
//! The app is a composition of subsystems, each owning its own fields:
//! the microphone and the singing ([`mic::MicSession`]), the cover heard
//! ([`crate::work::art::ArtWorker`]), the spectrum ([`SpectrumGate`]), the
//! session kept ([`SessionKeeper`]) and a data folder's move
//! ([`MoveView`]). The workers send their results through an [`Outbox`].

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use image::RgbImage;
use jodel_output::mixer::DeskView;
use jodel_playback::{Command, Event, PlayState, PlayerOptions, SpectrumTap};

use crate::browser::DetailsWorker;
pub use crate::clock::AppClock;
use crate::config::Config;
use crate::core::{self, Action, DeviceChoice, Effect, State};
use crate::desk_wiring::Engine;
pub use crate::desk_wiring::{MemoryOutput, Output};
use crate::spectrum::SpectrumGate;
use crate::store::mover::MoveView;
use crate::store::session::{Session, SessionKeeper};
use crate::store::song::Songs;
use crate::work::art::{Art, ArtWorker};
use crate::work::outbox::{Notify, Outbox};
use crate::work::rhythm::{GpuLookup, RhythmWorker};

mod effects;
mod frame;
pub mod mic;
mod status;
#[cfg(test)]
mod tests;

use mic::{MicLister, MicOpener, MicSession};

/// Seconds of the playing track the engine keeps behind what is heard and
/// decodes ahead of it, so that a bar jump within is heard at once.
const JUMP_WINDOW: f64 = 24.0;

/// Lists the output devices with a summary of what each takes.
pub type DeviceLister = Arc<dyn Fn() -> Result<Vec<DeviceChoice>, String> + Send + Sync>;

/// How an [`App`] starts.
pub struct AppOptions {
    /// The folder the browser starts in.
    pub dir: PathBuf,
    /// A file to play at once (in `dir`).
    pub autoplay: Option<PathBuf>,
    /// The settings for this run.
    pub config: Config,
    /// The settings as the file has them (without the command line's
    /// overrides, which are not saved).
    pub saved: Config,
    /// Where settings changed in the UI are saved.
    pub config_file: Option<PathBuf>,
    /// Where the engine plays.
    pub output: Output,
    /// Called after a background result arrives (wakes a waiting loop).
    pub notify: Notify,
    /// Lists the devices for the settings.
    pub devices: DeviceLister,
    /// Messages to show at the start (config warnings).
    pub notes: Vec<String>,
    /// The songs' folders, where everything about a song is kept (its beat
    /// analysis, stems, loudness and shine: [`crate::store::dirs::Data::songs`]);
    /// `None`: not kept.
    pub songs: Option<Songs>,
    /// The settings folder ([`crate::store::dirs::Folders::settings`]):
    /// the journal of a data move, the session and the queues saved.
    pub settings: Option<PathBuf>,
    /// Where the session is kept ([`crate::store::dirs::Folders::session`]):
    /// the queue and the browser's place come back from it and are saved to it;
    /// `None`: not kept.
    pub session: Option<PathBuf>,
    /// The browser starts where the session left it (no folder was given).
    pub restore_browser: bool,
    /// Where queues are saved as playlists
    /// ([`crate::store::dirs::Folders::queues`]).
    pub queues: Option<PathBuf>,
    /// How lyrics are looked up ([`crate::work::lyrics::Options`]); `None`: in
    /// the files' tags and `.lrc` files only, nothing cached or fetched.
    pub lyrics: Option<crate::work::lyrics::Options>,
    /// The speech model for the word timing, where it is or is fetched to
    /// ([`crate::work::lyrics::models::Models`]); `None`: nowhere, the words
    /// shown untimed.
    pub model: Option<PathBuf>,
    /// How the microphone is opened (the real ones: [`mic::open_mic`]).
    pub mic: MicOpener,
    /// How the microphones are listed (the real ones: [`mic::list_mics`]).
    pub mics: MicLister,
    /// The data folder ([`crate::store::dirs::Data`]); `None`: none (tests).
    pub data: Option<crate::store::dirs::Data>,
    /// A move of the data folder under way ([`crate::store::mover`]), shown on
    /// the settings page.
    pub mover: Option<Arc<crate::store::mover::Mover>>,
    /// How the GPU is looked for, the answer told as [`Action::Gpu`] (the
    /// real one: [`jodel_gpu::gpu_name`]); `None`: not looked for, the
    /// state's GPU left as it is (tests that set it, on any machine).
    pub gpu: Option<GpuLookup>,
    /// The GPU already verified at startup (e.g. by
    /// [`crate::gui::check_system_gpu`]): when `Some`, `State::gpu` starts as
    /// [`crate::core::Gpu::Present`] and `RhythmWorker` skips re-probing.
    pub gpu_known: Option<String>,
    /// Whether background preparation separates stems (always `true` in the
    /// shipped player; tests without a GPU may set this `false`).
    pub separate_stems: bool,
    /// The story scenes' depth model, as setup found it
    /// ([`crate::setup::Found`]); `None`: no stories are made.
    pub scenes: Option<crate::work::scenes::SceneModels>,
    /// Karaoke story mode's models, as setup found them
    /// ([`crate::setup::Found`]); `None` (or no data folder, or no scenes'
    /// models): no stories are made, and the game is played over the
    /// blurred cover as plain lyrics karaoke is.
    pub story: Option<crate::work::story_models::StoryModels>,
    /// What checks a model that cannot be read while the player runs and
    /// says on the status line where it is gone or damaged, for the next
    /// start's setup to get ([`crate::setup::Repair`]); `None`: nothing does.
    pub repair: Option<Arc<crate::setup::Repair>>,
    /// What the app times by ([`AppClock`]): the wall clock but in tests
    /// that step it.
    pub clock: AppClock,
}

impl AppOptions {
    /// Options for `dir` with the defaults: the system default device, the
    /// real device list, no config file.
    pub fn new(dir: PathBuf) -> AppOptions {
        AppOptions {
            dir,
            autoplay: None,
            config: Config::default(),
            saved: Config::default(),
            config_file: None,
            output: Output::Device(None),
            notify: Arc::new(|| {}),
            devices: Arc::new(crate::desk_wiring::list_devices),
            notes: Vec::new(),
            songs: None,
            settings: None,
            session: None,
            restore_browser: false,
            queues: None,
            lyrics: None,
            model: None,
            mic: Arc::new(mic::open_mic),
            mics: Arc::new(mic::list_mics),
            data: None,
            mover: None,
            gpu: Some(jodel_gpu::gpu_name),
            gpu_known: None,
            separate_stems: true,
            scenes: None,
            story: None,
            repair: None,
            clock: AppClock::default(),
        }
    }
}

/// The running player.
pub struct App {
    /// What the UI shows.
    pub state: State,
    engine: Option<Engine>,
    generation: Arc<AtomicU64>,
    output: Output,
    /// The id of the device the engine plays on, once it has found it.
    playing_on: Option<String>,
    /// Where the workers send to, and what they sent.
    outbox: Outbox,
    rx: Receiver<Action>,
    devices: DeviceLister,
    saved: Config,
    baseline: Config,
    details: DetailsWorker,
    rhythm: RhythmWorker,
    lyrics: crate::work::lyrics::LyricsWorker,
    /// The microphone, open while Karaoke shows, and the singing heard
    /// through it.
    mic: MicSession,
    /// Keeps the beat grids fixed by hand, where they are kept.
    grids: Option<crate::store::grids::GridStore>,
    /// Keeps the user's instruments and jingles and their themes' tables
    /// naming them, in the data folder.
    library: Option<crate::store::library::LibraryStore>,
    /// Keeps the Shader tab's looks, in the data folder.
    looks: Option<crate::store::looks::LookStore>,
    /// Precomputes and persists theme look strengths in the background once
    /// songs' analyses and lyrics are ready.
    look_strengths: Option<crate::work::look_strengths::LookStrengthsWorker>,
    /// When the last position event arrived, for [`App::heard`].
    position_at: Instant,
    /// The track and position the last frame drew, and when
    /// ([`App::heard_for_frame`]).
    last_drawn: Option<frame::Drawn>,
    /// The sync's clicks playing ([`crate::sync`]).
    clicks: Option<crate::sync::Clicks>,
    /// Where the tracks' stems are kept, for the engine to play them from.
    stem_store: Option<Arc<dyn jodel_playback::StemStore>>,
    /// The songs' folders: the keys the queue's songs carry, for the
    /// queues saved and read.
    songs: Option<Songs>,
    search: Option<Arc<AtomicBool>>,
    spectrum: SpectrumGate,
    /// The cover of the track heard.
    art: ArtWorker,
    /// The cover of the song whose preparation or cover alone shows
    /// ([`crate::view::prep::shown_path`]).
    prep_art: ArtWorker,
    /// The cover of the song Karaoke mode waits to start
    /// ([`core::karaoke::awaited`]), read from its file: the backdrop
    /// while it waits.
    awaited_art: ArtWorker,
    /// The song playing's story, made ready for the backdrop
    /// ([`crate::work::scenes::PlayingStory`]): none without a data folder.
    playing_story: Option<crate::work::scenes::PlayingStory>,
    /// Where the songs' scenes are kept, for the Story tab's reads (none
    /// without a data folder).
    scene_store: Option<crate::work::scenes::SceneStore>,
    /// The story's step of the preparation, every song of the queue's
    /// story planned, drawn and taken apart ([`crate::work::story::worker`]):
    /// none without a data folder or the story's and the scenes' models.
    stories: Option<crate::work::story::worker::StoryWorker>,
    /// When the app started, on its clock ([`AppClock`]): every time it
    /// keeps but the trace's is on that clock.
    started: Instant,
    clock: AppClock,
    session: SessionKeeper,
    /// A move of the data folder, for the settings' row.
    moving: MoveView,
    /// Karaoke mode holding the GPU's card, as its stages are told
    /// ([`crate::work::stages::sing`], [`core::karaoke::holds_the_card`]).
    singing: Option<crate::work::stages::Singing<'static>>,
    /// The queue status cache, its checker and the display payloads
    /// ([`status::StatusSubsystem`]).
    status: status::StatusSubsystem,
}

/// The steps of the player's start ([`App::start`]), in order, as the
/// setup screen tells them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Starting {
    /// The workers started, the session and what is kept read.
    Session,
    /// The output device opened, the queue loaded on it.
    Device,
}

impl Starting {
    /// Every step, in order.
    pub const ALL: [Starting; 2] = [Starting::Session, Starting::Device];

    /// What it does, as the setup screen says it.
    pub fn title(self) -> &'static str {
        match self {
            Starting::Session => "Loading the session",
            Starting::Device => "Opening the sound device",
        }
    }

    /// Why, as the setup screen says it.
    pub fn why(self) -> &'static str {
        match self {
            Starting::Session => "The queue and the browser come back as you left them.",
            Starting::Device => {
                "It is opened once, shared with the system's other sounds, and stays open \
                 until the player quits."
            }
        }
    }
}

impl App {
    /// Starts the engine and the workers, and lists the start folder.
    pub fn new(options: AppOptions) -> App {
        App::start(options, &mut |_| {})
    }

    /// [`App::new`], telling `begins` as each step of it after the first
    /// ([`Starting`]) begins.
    pub fn start(options: AppOptions, begins: &mut dyn FnMut(Starting)) -> App {
        let began = Instant::now();
        let (tx, rx) = mpsc::channel();
        let outbox = Outbox::new(tx, options.notify.clone());
        let details = DetailsWorker::with_songs(16, outbox.clone(), options.songs.clone());
        let gpu_lookup = if options.gpu_known.is_some() {
            None
        } else {
            options.gpu
        };
        let rhythm = RhythmWorker::new(outbox.clone(), options.songs.clone(), gpu_lookup);
        // The lyrics' options: their worker's, and what a song's story
        // reads them by (as that worker settled them).
        let story_lyrics =
            (options.lyrics.clone()).unwrap_or_else(|| crate::work::lyrics::Options::new(false));
        let lyrics = {
            let mut lyrics_options = story_lyrics.clone();
            lyrics_options.online &= options.config.karaoke_online;
            let working = outbox.clone();
            lyrics_options.working = Some(Arc::new(move |path: &Path, on: bool| {
                working.send(Action::Working {
                    path: path.to_owned(),
                    job: core::Job::Lyrics,
                    on,
                });
            }));
            let done = outbox.clone();
            lyrics_options.done = Some(Arc::new(move |path: &Path, facts| {
                done.send(Action::Ready {
                    path: path.to_owned(),
                    job: core::Job::Lyrics,
                    facts: Some(core::Facts::Lyrics(facts)),
                });
            }));
            let told = outbox.clone();
            lyrics_options.told = Some(Arc::new(move |path: &Path, words| {
                told.send(Action::Heard {
                    path: path.to_owned(),
                    part: core::Heard::Lyrics(words),
                });
            }));
            let audited = outbox.clone();
            lyrics_options.audited = Some(Arc::new(move |path: &Path, on: bool| {
                audited.send(Action::Audited {
                    path: path.to_owned(),
                    audited: on,
                });
            }));
            let written = outbox.clone();
            lyrics_options.written = Some(Arc::new(move |path, ack| {
                written.send(Action::LyricsWritten(path, ack));
            }));
            let prepared = outbox.clone();
            lyrics_options.prepared = Some(Arc::new(move |path: &Path, outcome| {
                prepared.send(Action::TracksPrepared(path.to_owned(), outcome));
            }));
            let shone = outbox.clone();
            lyrics_options.shone = Some(Arc::new(move |path: &Path| {
                shone.send(Action::ShinePrepared(path.to_owned()));
            }));
            let extras_done = outbox.clone();
            lyrics_options.extras_done = Some(Arc::new(move |path: &Path, cleared, failed| {
                extras_done.send(Action::ExtrasDone {
                    path: path.to_owned(),
                    cleared,
                    failed,
                });
            }));
            let answers = outbox.clone();
            let worker =
                crate::work::lyrics::LyricsWorker::new(lyrics_options, move |path, answer| {
                    answers.send(Action::Lyrics(path, answer));
                });
            worker.set_aligners(&options.config.karaoke_aligners);
            worker
        };

        let grids = (options.songs.clone())
            .map(|songs| crate::store::grids::GridStore::new(songs, outbox.clone()));
        // The user's instruments, jingles and themes' tables kept in an
        // older layout, taken into this one (once) before anything reads
        // them. Not all taken, the libraries are not written this session (a
        // plan left half done would replay over what was written since).
        let mut notes = options.notes.clone();
        // A change of the libraries a crash cut short made whole first,
        // before anything reads them (the migration too), written this
        // session or not.
        if let Some(data) = options.data.as_ref() {
            notes.extend(crate::library::recover(data));
        }
        let migrated = (options.data.as_ref()).is_none_or(crate::themes::migrate::run);
        if !migrated {
            notes.push(
                "Your instruments and jingles could not all be taken into their new \
                 places: nothing is kept in them this session (see the trace)"
                    .to_owned(),
            );
        }
        let library = (options.data.as_ref())
            .filter(|_| migrated)
            .map(|d| crate::store::library::LibraryStore::new(d, outbox.clone()));

        let looks = (options.data.as_ref())
            .map(|d| crate::store::looks::LookStore::new(d.looks(), outbox.clone()));
        // The session: the browser where it was (when no folder was
        // given), the queue as it was (when nothing plays at once).
        let restored = (options.session.as_deref())
            .and_then(|path| Session::load(path, options.songs.as_ref()));
        // Not checked here (a network drive waking up would hold the window
        // up): a folder that cannot be listed gives way to the start one.
        let remembered = restored
            .as_ref()
            .filter(|_| options.restore_browser)
            .and_then(|s| s.browser.clone())
            .filter(|d| *d != options.dir);
        let dir = remembered.clone().unwrap_or_else(|| options.dir.clone());
        let mut state = State::new(dir.clone(), options.config.clone());
        state.separate_stems = options.separate_stems;
        if let Some(name) = options.gpu_known.clone() {
            state.gpu = core::Gpu::Present(name);
        }
        state.browser.fallback = remembered.map(|_| options.dir.clone());
        if let Some(selected) = restored.as_ref().and_then(|s| s.selected.clone()) {
            state.browser.last_child.insert(dir.clone(), selected);
        }
        state.queues_dir = options.queues.clone();
        // There is always a lyrics worker (one without the web or a cache
        // where the options give none): the queue waits for it too.
        state.preparing.push(core::Job::Lyrics);
        // The songs' story scenes are in the data folder; the song
        // playing's are made ready there.
        let scenes = (options.songs.clone()).map(crate::work::scenes::SceneStore::new);
        let playing_story =
            (scenes.clone()).map(|s| crate::work::scenes::PlayingStory::start(s, outbox.clone()));
        let scene_store = scenes.clone();
        // A model gone or damaged while the player runs is said on the
        // status line.
        if let Some(repair) = &options.repair {
            let told = outbox.clone();
            repair.tell_to(Box::new(move |line| {
                told.send(match line {
                    Ok(info) => Action::Info(info),
                    Err(failure) => Action::Failed(failure),
                });
            }));
        }
        let unreadable = (options.repair.as_ref()).map_or_else(
            crate::setup::Unreadable::none,
            crate::setup::Repair::unreadable,
        );
        // Stories are made where there is a data folder to keep them and
        // the models, for every song of the queue once its lyrics are
        // settled; the song playing's story told of each one finished.
        let models = (options.story.clone()).zip(options.scenes.clone());
        let look_lyrics = story_lyrics.clone();
        let look_strengths = options.songs.clone().map(|songs| {
            let lyrics: crate::work::story::worker::LyricsOf =
                Arc::new(move |path| crate::work::lyrics::settled(&look_lyrics, path));
            crate::work::look_strengths::LookStrengthsWorker::new(songs, lyrics, outbox.clone())
        });
        state.look_strengths.enabled = look_strengths.is_some();
        let stories = (options.songs.clone().zip(models))
            .zip(scenes.zip(playing_story.as_ref()))
            .map(|((songs, (files, nets)), (scenes, playing))| {
                use crate::work::story::worker::{GpuModels, Places, StoryWorker};
                let places = Places {
                    songs,
                    scenes,
                    lyrics: Arc::new(move |path| crate::work::lyrics::settled(&story_lyrics, path)),
                };
                // Each scene's Gaussians previewed, and their limits
                // measured, on the stories' thread, on its own device
                // (`crate::gui::backdrop::preview`).
                let previews = Arc::new(std::sync::Mutex::new(
                    crate::gui::backdrop::preview::SplatPreviews::default(),
                ));
                let measuring = Arc::clone(&previews);
                let measure: crate::work::scenes::limits::Measure = Arc::new(move |what| {
                    let mut previews = measuring.lock().unwrap_or_else(|e| e.into_inner());
                    previews.measure(what)
                });
                let models = Arc::new(GpuModels::new(&files, nets, unreadable).measuring(measure));
                let preview: crate::work::story::worker::Preview = Arc::new(move |made| {
                    let mut previews = previews.lock().unwrap_or_else(|e| e.into_inner());
                    previews.preview(made)
                });
                let told = (Arc::new(playing.on_drawn()) as _, preview);
                StoryWorker::start(models, places, outbox.clone(), told)
            });
        if stories.is_some() {
            state.preparing.push(core::Job::Story);
        }
        state.karaoke.model = match &options.model {
            Some(path) if path.is_file() => core::karaoke::ModelState::Ready,
            Some(_) => core::karaoke::ModelState::Coming,
            None => core::karaoke::ModelState::Missing,
        };
        state.config_file = options.config_file.clone();
        state.null_output = matches!(options.output, Output::Null(_));
        state.autoplay = options.autoplay.clone();
        // The karaoke reads the shine's yardsticks in, and asks their
        // preparation for one not kept.
        let shine_asker = lyrics.shine_asker();
        let lyrics_timer = options.lyrics.as_ref().and_then(|l| l.timer.clone());
        let has_asr_model = options
            .data
            .as_ref()
            .is_some_and(|d| crate::work::lyrics::models::asr_model_path(&d.0).is_some());
        let status = status::StatusSubsystem::new(
            options.songs.as_ref(),
            &outbox,
            lyrics_timer,
            has_asr_model,
        );
        let mut app = App {
            state,
            engine: None,
            generation: Arc::new(AtomicU64::new(0)),
            output: options.output.clone(),
            playing_on: None,
            mic: MicSession::new(
                options.mic.clone(),
                options.mics.clone(),
                options.songs.as_ref(),
                shine_asker,
                outbox.clone(),
            ),
            art: ArtWorker::new(options.notify.clone()),
            outbox: outbox.clone(),
            rx,
            devices: options.devices.clone(),
            saved: options.saved.clone(),
            baseline: options.config.clone(),
            details,
            rhythm,
            lyrics,
            grids,
            library,
            looks,
            look_strengths,
            position_at: options.clock.now(),
            last_drawn: None,
            clicks: None,
            stem_store: (options.songs.as_ref())
                .map(|songs| crate::store::stems::Store::shared(songs.clone(), outbox.clone())),
            search: None,
            spectrum: SpectrumGate::new(),
            prep_art: ArtWorker::new(options.notify.clone()),
            awaited_art: ArtWorker::new(options.notify.clone()),
            playing_story,
            scene_store,
            stories,
            started: options.clock.now(),
            clock: options.clock.clone(),
            session: SessionKeeper::new(
                options.session.clone(),
                restored.clone(),
                options.songs.clone(),
            ),
            songs: options.songs.clone(),
            moving: MoveView::new(
                options.mover.clone(),
                options.data.as_ref().map(|d| d.0.clone()),
            ),
            singing: None,
            status,
        };
        app.state.data_dir = options.data.as_ref().map(|d| d.0.clone());
        // The delays kept, from beside the settings.
        app.state.karaoke.lag.kept =
            crate::store::delays::load_beside(options.config_file.as_deref());
        // The best scores sung, from the data folder (while it moves, from
        // where the file is: [`crate::store::scores::load`]).
        if let Some(data) = &options.data {
            app.state.karaoke.bests = crate::store::scores::load(&data.scores());
            // The instruments, the jingles and the themes' tables, the
            // user's kept over the built-in ones: what the game plays.
            (app.state).take_library(crate::store::library::Reloaded::read(data));
            app.state.library_read_only = !migrated;
            // The Shader tab's looks kept, over the presets.
            let kept = crate::store::looks::load_all(&data.looks());
            (app.state).take_looks(crate::store::looks::LooksRead {
                kept,
                answered: None,
            });
        }
        crate::trace::took("app: the session read", began, true);
        begins(Starting::Device);
        let output = app.output.clone();
        let started = Instant::now();
        app.start_engine(&output);
        crate::trace::took("app: engine started", started, true);
        if let Some(session) =
            restored.filter(|s| !s.queue.is_empty() && options.autoplay.is_none())
        {
            app.state.queue.cursor = session.current.unwrap_or(0);
            let load = core::queue::session(&mut app.state, session.queue);
            app.engine_command(load);
            app.follow_status();
            let mut fx = Vec::new();
            core::work::prepare(&mut app.state, &mut fx);
            core::work::want_verify(&mut app.state, &mut fx);
            core::work::want_display_payloads(&mut app.state, &mut fx);
            for effect in fx {
                app.run(effect);
            }
        }
        for note in notes {
            app.dispatch(Action::Failed(note));
        }
        app.run(Effect::ListDir(dir));
        app
    }

    fn start_engine(&mut self, output: &Output) {
        // A sync's clicks played on the mixer going: it ends, said so.
        if self.clicks.take().is_some() {
            let why = "the output changed while the clicks played".to_owned();
            self.dispatch(Action::Sync(core::sync::SyncEvent::Failed(why)));
        }
        self.engine = None;
        self.playing_on = None;
        let mut target = match output.target() {
            Ok((target, device)) => {
                self.playing_on = device;
                target
            }
            Err(error) => {
                self.dispatch(Action::Failed(format!(
                    "No output device ({error}); choose one in the settings (,)"
                )));
                return;
            }
        };
        // What the device takes (its mix format), asked here once.
        let capabilities = target.capabilities().ok();
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let options = PlayerOptions {
            settings: self.state.config.settings(),
            position_interval: Duration::from_millis(100),
            stem_store: self.stem_store.clone(),
            ..PlayerOptions::default()
        };
        let (engine, events) = Engine::start(target, capabilities, options);
        // The bars a jump can reach are kept ([`Op::JumpBar`]): four either
        // side of the one heard down to 48 BPM, and that one.
        let _ = engine.player.jump_window(JUMP_WINDOW, JUMP_WINDOW);
        // Whatever the old engine had armed or mixing is gone with it.
        core::transition::draft::engine_restarted(&mut self.state);
        let (outbox, current) = (self.outbox.clone(), self.generation.clone());
        thread::spawn(move || {
            for event in events {
                if current.load(Ordering::SeqCst) != generation
                    || !outbox.send(Action::Engine(event))
                {
                    return;
                }
            }
            // The engine's thread ended while it was still the one in use:
            // it failed.
            if current.load(Ordering::SeqCst) == generation {
                outbox.send(Action::EngineGone(generation));
            }
        });
        // A new mixer's strips start at 0 dB: the Mixer tab's settings are
        // made on them again, and the engine told of the stems.
        engine.set_up(&self.state);
        self.engine = Some(engine);
        let mut fx = Vec::new();
        core::stems::engine_started(&mut self.state, &mut fx);
        for effect in fx {
            self.run(effect);
        }
        // A new mixer takes the microphone over.
        self.mic.give(self.engine.as_ref().map(|e| &e.mixer));
    }

    /// Applies an action and carries out its effects: what the app takes
    /// from it itself first ([`App::take_in`]), then the core's update and
    /// the effects it asks for, then what follows from the state it left
    /// ([`App::follow`]).
    pub fn dispatch(&mut self, action: Action) {
        let gone = match action {
            // An engine already replaced.
            Action::EngineGone(generation)
                if generation != self.generation.load(Ordering::SeqCst) =>
            {
                return;
            }
            Action::EngineGone(_) => true,
            _ => false,
        };
        self.pre_hydrate_incoming(&action);
        self.take_in(&action);
        let started = Instant::now();
        let what =
            crate::trace::on().then(|| format!("{action:?}").chars().take(120).collect::<String>());
        for effect in core::update(&mut self.state, action) {
            self.run(effect);
        }
        if let Some(what) = what {
            crate::trace::took(format_args!("update {what}"), started, false);
        }
        self.follow();
        if gone {
            self.restart_engine();
        }
    }

    /// What the app takes from an action before the core does: a track
    /// started brings its cover and its song's key ([`App::key_of`]), the
    /// engine's news of the position when it
    /// was heard of ([`App::heard`]); and the pair of devices in use.
    fn take_in(&mut self, action: &Action) {
        if let Action::Engine(Event::TrackStarted(start)) = action {
            self.art.want(start.info.cover.as_ref());
            if let Some(playing) = &self.playing_story {
                playing.want(&start.info.path);
            }
            self.key_of(&start.info.path);
        }
        // Ended before its key was known (its song read for it since):
        // looked up again, so its best is kept.
        if let Action::Engine(Event::TrackEnded {
            index,
            finished: true,
        }) = action
        {
            let path = self.state.queue.paths.get(*index).cloned();
            if let Some(path) = path.filter(|p| !self.state.karaoke.keys.contains_key(p)) {
                self.key_of(&path);
            }
        }
        if let Action::Engine(
            Event::Position(_)
            | Event::TrackStarted(_)
            | Event::Seeked { .. }
            | Event::Jumped { .. }
            | Event::State(_),
        ) = action
        {
            self.position_at = self.clock.now();
        }
        self.note_pair();
    }

    /// The key of the song at `path` handed to the core, for its best
    /// ([`core::karaoke::KaraokeState::keys`]): as the songs know it (the
    /// queue's song carries it, checked once a run), out of the reducer.
    /// One not known (its file changed since, say) has none, so no best is
    /// kept under an old key: said in the trace in Karaoke mode.
    fn key_of(&mut self, path: &Path) {
        let Some(songs) = &self.songs else {
            return;
        };
        let keys = &mut self.state.karaoke.keys;
        match songs.lookup(path) {
            Some(key) => {
                keys.insert(path.to_owned(), key);
            }
            None => {
                keys.remove(path);
                if core::karaoke::in_mode(&self.state) {
                    crate::trace::note(format_args!(
                        "karaoke: {}: its key not known, its best not kept",
                        path.display()
                    ));
                }
            }
        }
    }

    /// What follows from the state an update left: the session noted as
    /// out of date, the microphone opened or closed, the delays and the
    /// best scores kept where the core changed them.
    fn follow(&mut self) {
        if let Some(why) = self
            .engine
            .as_mut()
            .and_then(|e| e.follow_word(&self.state))
        {
            self.state.info(format!("Word preview: {why}"));
        }
        self.session.note(&self.state, self.clock.now());
        self.follow_status();
        // The songs' keys: only the queue's kept.
        let karaoke = &mut self.state.karaoke;
        if karaoke.keys.len() > self.state.queue.paths.len() {
            let queued: std::collections::HashSet<&PathBuf> =
                self.state.queue.paths.iter().collect();
            karaoke.keys.retain(|path, _| queued.contains(path));
        }
        self.mic_turn();
        // Karaoke mode takes the card.
        let holds = core::karaoke::holds_the_card(&self.state);
        if holds != self.singing.is_some() {
            self.singing = holds.then(crate::work::stages::sing);
        }
        // The delays changed: kept beside the settings at once.
        if std::mem::take(&mut self.state.karaoke.lag.changed) {
            let lag = &self.state.karaoke.lag;
            if let Some(why) =
                crate::store::delays::save_beside(self.state.config_file.as_deref(), &lag.kept)
            {
                self.dispatch(Action::Failed(why));
            }
        }
        // A best score beaten: kept in the data folder at once.
        if std::mem::take(&mut self.state.karaoke.bests_changed) {
            if let Some(dir) = &self.state.data_dir {
                let file = crate::store::dirs::Data(dir.clone()).scores();
                if let Err(e) = crate::store::scores::save(&file, &self.state.karaoke.bests) {
                    self.dispatch(Action::Failed(format!(
                        "The best scores were not saved: {e}"
                    )));
                }
            }
        }
    }

    /// Opens the microphone while Karaoke shows and closes it after
    /// ([`MicSession::turn`]).
    fn mic_turn(&mut self) {
        let mixer = self.engine.as_ref().map(|e| &e.mixer);
        self.mic.turn(&mut self.state, mixer);
    }

    /// The mixer's desk as it stands (none without an engine), for tests
    /// to see what the strips were set to. Looking changes nothing; the
    /// player itself looks once a frame ([`App::heard_for_frame`]).
    pub fn desk(&self) -> Option<DeskView> {
        self.engine.as_ref().map(|e| e.mixer.desk())
    }

    /// The desk's peaks since the last look, taking them as the Mixer
    /// tab's look does (none without an engine), for tests: a peak stays
    /// until it is looked at, so a strip heard for a moment is seen
    /// however late.
    pub fn meters(&self) -> Option<jodel_output::mixer::Meters> {
        self.engine.as_ref().map(|e| e.mixer.meters())
    }

    /// What the desk's effects input took and dropped (none without an
    /// engine), for tests to see the game's sounds and the Synth tab's
    /// reach it.
    pub fn effects(&self) -> Option<jodel_output::mixer::EffectsView> {
        self.engine.as_ref().map(|e| e.effects())
    }

    /// The output device and the microphone in use, for the delays kept
    /// for them ([`crate::core::lag`]).
    fn note_pair(&mut self) {
        let output = match &self.output {
            Output::Null(_) => "null".to_owned(),
            Output::Memory(_) => "memory".to_owned(),
            Output::Device(query) => self
                .playing_on
                .clone()
                .or_else(|| query.clone())
                .unwrap_or_else(|| "default".to_owned()),
        };
        let mic = self.mic.input().map_or("", |m| m.info().id.as_str());
        core::lag::set_pair(&mut self.state, &output, mic);
    }

    /// The sync's clicks' clock, while they play (tests: what the output is
    /// at).
    pub fn sync_clock(&self) -> Option<jodel_output::Clock> {
        self.clicks.as_ref().and_then(crate::sync::Clicks::clock)
    }

    /// Starts the engine again on the same output after it failed, with
    /// the queue loaded and nothing playing.
    fn restart_engine(&mut self) {
        self.engine = None;
        let first = core::key::for_new_engine(&mut self.state);
        let output = self.output.clone();
        self.start_engine(&output);
        if let Some(engine) = &self.engine {
            first.into_iter().for_each(|c| drop(engine.player.send(c)));
        }
    }

    /// Takes in everything the engine and the workers sent. Returns whether
    /// anything arrived.
    pub fn pump(&mut self) -> bool {
        self.session.save_when_due(&self.state, &self.clock);
        self.flush_status_cache_if_due();
        let mut any = false;
        while let Ok(action) = self.rx.try_recv() {
            any = true;
            self.dispatch(action);
        }
        let mixer = self.engine.as_ref().map(|e| &e.mixer);
        let mic = self.mic.pump(&mut self.state, mixer);
        any |= mic.any;
        if let Some(picked) = mic.picked {
            self.mic_picked(picked);
        }
        any |= self.pump_previews();
        // A device that refused the microphone's tap is told, each time.
        if let Some(why) = self.engine.as_mut().and_then(Engine::mic_refused) {
            any = true;
            self.dispatch(Action::Info(format!(
                "The microphone cannot hear this output (its echo stays in): {why}"
            )));
        }
        any |= self.moving.pump(&mut self.state.data_move);
        any |= self.art.pump();
        self.prep_art
            .want_song(crate::view::prep::shown_path(&self.state));
        any |= self.prep_art.pump();
        // The cover of the song waited for, kept once it starts (its fade
        // out of the backdrop has it already).
        if let Some(path) = awaited_path(&self.state) {
            self.awaited_art.want_song(Some(path));
        }
        any |= self.awaited_art.pump();
        self.follow_story();
        let now = self.now_ms();
        // A tick every 250 ms, and one as soon as something is due (which
        // then shows).
        let due = self.state.due().is_some_and(|due| due <= now);
        if now / 250 != self.state.now_ms / 250 || due {
            self.dispatch(Action::Tick(now));
            any |= due;
        }
        any
    }

    /// Waits up to `timeout` for something from the engine or the workers,
    /// then takes it in (for headless use and tests).
    pub fn pump_wait(&mut self, timeout: Duration) -> bool {
        match self.rx.recv_timeout(timeout) {
            Ok(action) => {
                self.dispatch(action);
                self.pump();
                true
            }
            Err(_) => self.pump(),
        }
    }

    /// The milliseconds since the start (the core's clock).
    pub fn now_ms(&self) -> u64 {
        self.clock.since(self.started).as_millis() as u64
    }

    /// The cover of the track heard, once decoded.
    pub fn art(&self) -> Option<&Art> {
        self.art.art()
    }

    /// The cover of the song whose preparation or cover alone shows, once
    /// decoded.
    pub fn prep_art(&self) -> Option<&Art> {
        self.prep_art.art()
    }

    /// The cover of the song Karaoke mode waits to start, once decoded
    /// (none: it waits for none, or that song's cover is not here: never
    /// another song's).
    pub fn awaited_art(&self) -> Option<&Art> {
        self.awaited_art.art_of(awaited_path(&self.state)?)
    }

    /// The track heard's story scenes, once ready, while the game's
    /// backdrop or the Shader tab shows
    /// ([`crate::work::scenes::PlayingStory::story`]);
    /// `None` where it has none (or not yet).
    pub fn story(&self) -> Option<Arc<crate::work::scenes::Story>> {
        (self.playing_story.as_ref()).and_then(crate::work::scenes::PlayingStory::story)
    }

    /// The track heard's story's scenes are wanted while the game's
    /// backdrop or the Shader tab shows ([`core::karaoke::scenes_shown`]);
    /// the window is told once they are held.
    fn follow_story(&self) {
        if let Some(playing) = &self.playing_story {
            playing.show_scenes(core::karaoke::scenes_shown(&self.state));
        }
    }

    /// Sets the cover directly, or none (tests and screenshots).
    pub fn set_art(&mut self, image: Option<RgbImage>) {
        self.art.set(image);
    }

    /// The engine's spectrum tap, if an engine runs.
    pub fn tap(&self) -> Option<SpectrumTap> {
        self.engine.as_ref().map(|e| e.tap.clone())
    }

    /// What the preview's players said; once they are done, they go (on a
    /// thread of their own: a player stopping can take a while).
    fn pump_previews(&mut self) -> bool {
        let Some(engine) = &mut self.engine else {
            return false;
        };
        let Some(previews) = &mut engine.previews else {
            return false;
        };
        let said = previews.pump(&engine.mixer);
        if previews.done() {
            engine.previews = None;
        }
        let any = !said.is_empty();
        for text in said {
            self.dispatch(Action::Failed(text));
        }
        any
    }

    fn engine_command(&mut self, command: Command) {
        if matches!(command, Command::Seek(_)) {
            self.position_at = self.clock.now();
        }
        if matches!(
            command,
            Command::Resume
                | Command::Stop
                | Command::Seek(_)
                | Command::Play(_)
                | Command::PlayIn { .. }
                | Command::PlayAt { .. }
                | Command::Load(_)
        ) {
            if let Some(engine) = &mut self.engine {
                engine.stop_word();
            }
        }
        match &self.engine {
            Some(engine) => {
                if engine.player.send(command.clone()).is_err() {
                    self.engine_lost(command);
                }
            }
            None => self.dispatch(Action::Failed(
                "No output device; choose one in the settings (,)".into(),
            )),
        }
    }

    /// The engine's thread gone as `command` was sent to it: a new engine
    /// started (the queue loaded into it as the rows here hold it), and
    /// `command` sent to it, but for a change of the queue: the rows hold it
    /// already, and the new engine loaded them.
    fn engine_lost(&mut self, command: Command) {
        let generation = self.generation.load(Ordering::SeqCst);
        self.dispatch(Action::EngineGone(generation));
        let loaded = matches!(
            command,
            Command::Enqueue(_)
                | Command::Load(_)
                | Command::Remove(_)
                | Command::Move { .. }
                | Command::Arrange(_)
        );
        if let (Some(engine), false) = (&self.engine, loaded) {
            if let Err(error) = engine.player.send(command) {
                self.dispatch(Action::Failed(format!("The engine stopped: {error}")));
            }
        }
    }

    /// Plays on `output` from now on (another device, or the same at
    /// another rate: its mixer opens it once, at the rate set), carrying
    /// the queue and the position over.
    fn restart_on(&mut self, output: Output) {
        let current = self.state.queue.current;
        let position = self.state.playing.position;
        let was = self.state.playing.state;
        self.output = output.clone();
        // The old engine stops (and its late events are ignored) first.
        if let Some(engine) = self.engine.take() {
            let _ = engine.player.stop();
        }
        self.generation.fetch_add(1, Ordering::SeqCst);
        let first = core::key::for_new_engine(&mut self.state);
        self.start_engine(&output);
        if first.is_empty() || self.engine.is_none() {
            return;
        }
        first.into_iter().for_each(|c| self.engine_command(c));
        if let (Some(index), PlayState::Playing | PlayState::Paused) = (current, was) {
            self.engine_command(Command::Play(index));
            if position > 0.5 {
                self.engine_command(Command::Seek(position));
            }
            if was == PlayState::Paused {
                // This pause is the device's, not the game's: Resume counts
                // in only as it would have before.
                core::karaoke::restarting_paused(&mut self.state);
                self.engine_command(Command::Pause);
            }
        }
    }

    /// Saves any in-progress singing take and the session, and stops playback
    /// and the workers cleanly.
    pub fn shutdown(&mut self) {
        self.flush_status_cache();
        self.status.stop_writing();
        self.mic.save_kept(&self.state, true);
        self.mic.shutdown();
        self.session.save(&self.state);
        self.cancel_search();
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.engine = None;
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The path of the song Karaoke mode waits to start
/// ([`core::karaoke::awaited`]).
fn awaited_path(state: &State) -> Option<&Path> {
    let index = core::karaoke::awaited(state)?;
    state.queue.paths.get(index).map(PathBuf::as_path)
}
