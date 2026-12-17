//! The core's effects carried out by the [`App`]: the engine told, the
//! workers asked, the background jobs started (each sends its answer
//! through the [`crate::work::outbox::Outbox`]), the files written.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use super::App;
use crate::browser;
use crate::core::{self, Action, Effect};
use crate::desk_wiring::Output;
use crate::store::library::{Answered, Reloaded};
use crate::work::status::StatusVerifier;

impl App {
    /// Carries out one effect.
    pub fn run(&mut self, effect: Effect) {
        match effect {
            Effect::Engine(command) => self.engine_command(command),
            Effect::Preview(what) => self.preview(what),
            Effect::ListDir(dir) => self.outbox.spawn(move || {
                let result = browser::list_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()));
                Action::Listed { dir, result }
            }),
            Effect::Jump { text, from } => {
                self.outbox
                    .spawn(move || match browser::resolve_jump(&text, &from) {
                        Some((dir, select)) => Action::JumpTo { dir, select },
                        None => Action::JumpMissed { text },
                    });
            }
            Effect::WantDetails(paths) => self.details.want(paths),
            Effect::WantRhythm(paths, recipe) => self.rhythm.want(paths, recipe),
            Effect::WantLyrics(paths) => self.lyrics.want(paths),
            Effect::Analysed(path) => self.lyrics.analysed(&path),
            Effect::WantStories { songs, held } => {
                if let Some(stories) = &self.stories {
                    stories.want(songs, held);
                }
            }
            Effect::WantLookStrengths(asks, looks) => {
                if let Some(worker) = &self.look_strengths {
                    worker.want(asks, looks);
                }
            }
            Effect::SaveLyricEdits(path, edits) => self.lyrics.edited(path, edits),
            Effect::Audition(path, clip) => {
                if let Some(engine) = &mut self.engine {
                    let options = jodel_playback::PlayerOptions {
                        settings: self.state.config.settings(),
                        stem_store: self.stem_store.clone(),
                        ..Default::default()
                    };
                    engine.audition(&self.state, options, path, clip);
                } else {
                    self.state.info("No audio output for word preview");
                }
            }
            Effect::InspectVoice(path, id) => {
                let (outbox, asked) = (self.outbox.clone(), path.clone());
                self.lyrics.inspect(path, move |tracks| {
                    use core::karaoke::edit::inspect::Evidence;
                    let result = tracks.map(|t| Arc::new(Evidence::of(t)));
                    outbox.send(Action::InspectRead(asked, id, result));
                });
            }
            Effect::ReadDetected(path, id) => {
                let songs = self.songs.clone();
                self.outbox.spawn(move || {
                    let song = songs.as_ref().and_then(|s| s.folder(&path));
                    let detected = detected(&path, song.as_deref());
                    Action::DetectedRead(path, id, detected)
                })
            }
            Effect::LyricVersions(path, id) => {
                let songs = self.songs.clone();
                self.outbox.spawn(move || {
                    use crate::work::lyrics::{edits, versions};
                    let takes = versions::load(songs.as_ref(), &path);
                    let song = songs.as_ref().and_then(|s| s.folder(&path));
                    let labels = song.as_ref().and_then(|song| edits::labels(song));
                    let detected = detected(&path, song.as_deref());
                    let read = core::karaoke::edit::takes::Read {
                        path,
                        id,
                        takes,
                        labels,
                        detected,
                    };
                    Action::EditRead(Box::new(read))
                })
            }
            Effect::VoiceCurve(curve) => {
                if let Some(engine) = &self.engine {
                    engine.voice_curve(curve);
                }
            }
            Effect::PrepareRhythm(paths, recipe) => self.rhythm.prepare(paths, recipe),
            Effect::PrepareLyrics(paths) => self.lyrics.prepare(paths),
            Effect::VerifyUrgent(asks) => self.ask_verify(asks, StatusVerifier::set_urgent),
            Effect::VerifyVisible(asks) => self.ask_verify(asks, StatusVerifier::set_visible),
            Effect::VerifyBackground(asks) => {
                self.ask_verify(asks, StatusVerifier::set_background);
            }
            Effect::WantDisplayPayloads(asks) => self.dispatch_display_payloads(asks),
            Effect::CacheVerified(verified) => self.cache_verified(&verified),
            Effect::RetryStory(path) => {
                if let Some(stories) = &self.stories {
                    stories.forget(&path);
                }
            }
            Effect::CheckStems(path) => {
                // The engine's store checks the file as it opens it (one
                // broken is removed and told).
                if let Some(store) = self.stem_store.clone() {
                    thread::spawn(move || drop(store.open(&path)));
                }
            }
            Effect::ChooseMic(pick) => self.choose_mic(&pick),
            Effect::ListMics => {
                let list = self.mic.lister();
                self.outbox.spawn(move || {
                    let mics = list().map(|all| {
                        all.into_iter()
                            .map(|(id, name)| core::mics::MicChoice { id, name })
                            .collect()
                    });
                    Action::Mics(mics)
                });
            }
            Effect::RecordEcho => {
                let said = self.mic.record_echo(&self.state);
                self.dispatch(said);
            }
            Effect::Sync(command) => {
                let engine = self
                    .engine
                    .as_ref()
                    .map(|e| (&e.mixer, e.strip(core::desk::StripKind::Player)));
                if let Some(action) = crate::sync::command(command, engine, &mut self.clicks) {
                    self.dispatch(action);
                }
            }
            Effect::Desk(change) => self.desk_change(change),
            Effect::Bench(ask) => {
                if let Some(engine) = &mut self.engine {
                    engine.bench(&self.state, ask);
                }
            }
            Effect::Hear(ask) => {
                if let Some(engine) = &mut self.engine {
                    engine.hear(&self.state, ask);
                }
            }
            Effect::Library(job) => match &self.library {
                Some(store) => store.send(*job),
                None => {
                    let why = "Not kept: the libraries are not written this session";
                    // The library as the state has it, answering the job
                    // with its failure (the one way a wait for it ends).
                    let s = &self.state;
                    let answer = Reloaded {
                        instruments: s.instruments.clone(),
                        jingles: s.jingles.clone(),
                        catalog: s.catalog.clone(),
                        answered: Some(Answered {
                            job: *job,
                            done: Err(why.to_owned()),
                        }),
                    };
                    self.dispatch(Action::LibraryChanged(Box::new(answer)));
                }
            },

            Effect::Look(job) => match &self.looks {
                Some(store) => store.send(job),
                None => {
                    // With no data folder none is kept on disk: the job
                    // answered with its failure (a keep an edit again).
                    let kept = Vec::new();
                    let why = "Not kept: there is no data folder".to_owned();
                    let read = crate::store::looks::LooksRead {
                        kept,
                        answered: Some(crate::store::looks::LookAnswered {
                            job,
                            done: Err(why),
                        }),
                    };
                    self.dispatch(Action::LooksChanged(Box::new(read)));
                }
            },
            Effect::ReadStory(song) => {
                let store = self.scene_store.clone();
                self.outbox.spawn(move || {
                    let read = store
                        .ok_or_else(|| "there is no data folder".to_owned())
                        .and_then(|store| {
                            let scenes = store.folder(&song).ok_or("the song is not known yet")?;
                            let folder = scenes.parent().ok_or("no song folder")?.to_path_buf();
                            crate::work::story::inspect::inspect(&folder)
                        })
                        .map(Arc::new);
                    Action::StoryRead(song, read)
                });
            }
            Effect::ReadMoods(song, recipe) => {
                let store = self.scene_store.clone();
                self.outbox.spawn(move || {
                    let folder = (store.as_ref())
                        .and_then(|s| s.folder(&song))
                        .and_then(|scenes| scenes.parent().map(Path::to_path_buf));
                    let panel = folder.and_then(|folder| {
                        let moods = crate::work::moods::load(&folder)?;
                        let starts = sections_kept(&folder, &recipe);
                        crate::work::moods::panel::Panel::of(&moods, &starts)
                    });
                    Action::MoodsRead(song, panel.map(Arc::new))
                });
            }
            Effect::Search { id, root, query } => {
                self.cancel_search();
                let cancel = Arc::new(AtomicBool::new(false));
                self.search = Some(cancel.clone());
                let outbox = self.outbox.clone();
                thread::spawn(move || {
                    browser::search(&root, &query, &cancel, |hits| {
                        outbox.send(Action::SearchHits { id, hits });
                    });
                    outbox.send(Action::SearchDone { id });
                });
            }
            Effect::CancelSearch => self.cancel_search(),
            Effect::Walk { root, purpose } => self.outbox.spawn(move || {
                let paths = browser::walk_playable(&root);
                Action::Walked { purpose, paths }
            }),
            Effect::ListDevices => {
                let devices = self.devices.clone();
                self.outbox.spawn(move || Action::Devices(devices()));
            }
            Effect::ListFolders(dir) => self.outbox.spawn(move || {
                let folders = browser::list_folders(dir.as_deref());
                Action::FoldersListed(dir, folders)
            }),
            Effect::MoveData(parent) => self.move_data(parent),
            Effect::RetryMove => self.moving.retry(),
            Effect::SwitchDevice(id) => {
                if !matches!(self.output, Output::Null(_)) {
                    self.restart_on(Output::Device(id));
                }
            }
            Effect::SaveGrid(path, grid) => {
                if let Some(store) = &self.grids {
                    store.save(path, grid);
                }
            }
            Effect::ResetGrid(path) => {
                if let Some(store) = &self.grids {
                    store.remove(path);
                }
            }
            Effect::ReadClipboard => {
                let text = arboard::Clipboard::new().and_then(|mut c| c.get_text());
                match text {
                    Ok(text) => self.dispatch(Action::Paste(text)),
                    Err(e) => self.dispatch(Action::Failed(format!("Nothing to paste: {e}"))),
                }
            }
            Effect::SaveQueue(tracks) => {
                let result = match &self.state.queues_dir {
                    Some(dir) => {
                        let path = crate::store::session::queue_name(dir, &tracks);
                        crate::store::session::write_playlist(
                            &path,
                            &tracks,
                            &[],
                            self.songs.as_ref(),
                        )
                        .map(|()| path)
                        .map_err(|e| e.to_string())
                    }
                    None => Err("no folder to save queues in".into()),
                };
                self.dispatch(Action::QueueSaved(result));
            }
            Effect::ReadPlaylist { path, how } => {
                let songs = self.songs.clone();
                self.outbox.spawn(move || {
                    let tracks = crate::store::session::read_playlist(&path, songs.as_ref())
                        .map_err(|e| e.to_string());
                    Action::PlaylistRead { path, tracks, how }
                });
            }
            Effect::SaveConfig => {
                if self.state.config.karaoke_aligners != self.baseline.karaoke_aligners {
                    self.lyrics
                        .set_aligners(&self.state.config.karaoke_aligners);
                }
                // Only what was changed in the player is saved; the command
                // line's overrides stay out of the file.
                let now = self.state.config.clone();
                let file = self.saved.merge_changes(&self.baseline, &now);
                self.saved = file.clone();
                self.baseline = now;
                if let Some(path) = self.state.config_file.clone() {
                    if let Err(error) = file.save(&path) {
                        self.dispatch(Action::Failed(format!(
                            "Could not save {}: {error}",
                            path.display()
                        )));
                    }
                }
            }
            Effect::Quit => {
                self.flush_status_cache();
                if let Some(engine) = &self.engine {
                    let _ = engine.player.stop();
                }
            }
        }
    }

    /// The search under way, if any, cancelled.
    pub(super) fn cancel_search(&mut self) {
        if let Some(cancel) = self.search.take() {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    /// The data folder goes into `parent`: the move written down (from now
    /// on what is written goes there), the settings saved, the files moved
    /// in the background ([`crate::store::mover`]).
    fn move_data(&mut self, parent: PathBuf) {
        if self.moving.busy() {
            return self.dispatch(Action::Failed(
                "The data folder is moving already: choose another once it is there".into(),
            ));
        }
        let Some(from) = self.state.data_dir.clone() else {
            return;
        };
        let to = crate::store::dirs::Data::in_parent(&parent).0;
        // The journal beside the settings file in use ([`crate::store::dirs::Folders`]).
        let settings = self
            .state
            .config_file
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        let Some(settings) = settings else {
            return self.dispatch(Action::Failed(
                "No settings folder to note the move in".into(),
            ));
        };
        let notify = self.outbox.notify();
        let shown = &mut self.state.data_move;
        if let Err(why) = self
            .moving
            .begin(&settings, (from, to.clone()), notify, shown)
        {
            return self.dispatch(Action::Failed(why));
        }
        // The system's place is kept as none, so it follows the system.
        let default = crate::store::dirs::default_data_parent();
        self.state.config.data_folder = (default.as_ref() != Some(&parent)).then_some(parent);
        self.run(Effect::SaveConfig);
        self.state.data_dir = Some(to.clone());
        self.dispatch(Action::Info(format!(
            "The data folder is now {}",
            to.display()
        )));
    }

    /// The microphone `pick` names (the next one for `i`, or one chosen
    /// from the list), kept in the settings and opened.
    fn choose_mic(&mut self, pick: &core::mics::MicPick) {
        let mixer = self.engine.as_ref().map(|e| &e.mixer);
        match self.mic.choose(pick, &mut self.state, mixer) {
            super::mic::ChooseOutcome::Chosen(name) => self.mic_picked(Ok(name)),
            super::mic::ChooseOutcome::Pending => {}
        }
    }

    /// Applies the outcome of a microphone selection (either immediate from
    /// the list, or returned asynchronously by [`core::mics::MicPick::Next`]).
    pub(super) fn mic_picked(&mut self, result: Result<String, String>) {
        match result {
            Ok(name) => {
                self.run(Effect::SaveConfig);
                self.mic_turn();
                self.state.message = Some(core::Message {
                    text: format!("Microphone: {name}"),
                    level: core::Level::Info,
                    until_ms: self.state.now_ms + core::MESSAGE_MS,
                });
            }
            Err(why) => {
                self.mic_turn();
                self.dispatch(Action::Failed(why));
            }
        }
    }

    /// Tells the preview's players, made for the first file of a preview.
    fn preview(&mut self, what: core::preview::Preview) {
        use core::preview::Preview;
        let Some(engine) = &mut self.engine else {
            return;
        };
        let (song, strip) = (
            engine.song_faders(),
            engine.strip(core::desk::StripKind::Preview).clone(),
        );
        match (what, &mut engine.previews) {
            (Preview::Play { path }, previews) => previews
                .get_or_insert_with(|| {
                    crate::preview::Previews::new(song, strip, self.state.config.settings())
                })
                .play(&engine.mixer, path),
            (Preview::Silent, Some(p)) => p.silent(),
            (Preview::End, Some(p)) => p.end(),
            (_, None) => {}
        }
    }

    /// Sets a strip of the mixer as the Mixer tab has it.
    fn desk_change(&self, change: core::desk::DeskChange) {
        if let Some(engine) = &self.engine {
            engine.apply(change);
        }
    }
}

/// Where the song in `folder` lifts into a section (seconds), as the
/// backdrop finds it on its bars, from its analysis kept by `recipe`; none
/// without one.
fn sections_kept(folder: &Path, recipe: &core::RhythmRecipe) -> Vec<f64> {
    let Some((analysis, waveform)) = crate::work::rhythm::load(folder, recipe) else {
        return Vec::new();
    };
    let bars: Vec<f64> = (analysis.downbeats.iter())
        .filter_map(|&i| analysis.beats.get(i).copied())
        .collect();
    crate::gui::backdrop::music::sections(&waveform.mix, &bars)
}

/// The timing as detected of the song at `path`, kept in its folder `song`
/// ([`crate::work::lyrics::detected`]), or why it cannot be read.
fn detected(path: &Path, song: Option<&Path>) -> Result<Arc<jodel_lyrics::Lyrics>, String> {
    let song = song.ok_or("no song folder for it")?;
    let track = crate::work::lyrics::track_of(path).ok_or("the file cannot be read")?;
    crate::work::lyrics::detected(&track, song).map(Arc::new)
}
