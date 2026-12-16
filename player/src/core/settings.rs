//! The settings screen: its rows stepped and opened, the device list, the
//! theme list, the song version list and the data folder's list; the settings
//! saved, and sent to the engine a moment after the last change.

use std::path::{Path, PathBuf};

use jodel_playback::{Command, Headroom};

use crate::core::transition::Preset;
use crate::core::update::offset;
use crate::core::{DeviceChoice, Effect, Screen, SettingsRow, State, SETTINGS_DELAY_MS};
use crate::theme::THEMES;
use crate::work::lyrics::aligners;

/// The settings screen's state.
#[derive(Clone, Debug, Default)]
pub struct SettingsState {
    /// The selected row ([`SettingsRow::all`] index).
    pub row: usize,
    /// The list open under its row, if one is.
    pub open: Option<SettingsList>,
    /// The devices, once listed.
    pub devices: Option<Vec<DeviceChoice>>,
}

/// The versions of the aligners the settings run, the one songs are timed
/// by first ([`aligners::selected`]).
pub fn enabled(state: &State) -> Vec<u32> {
    let run = aligners::selected(&state.config.karaoke_aligners);
    run.iter().map(|a| a.version()).collect()
}

/// How an installed aligner is set: its settings row's choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Run {
    /// Not run.
    Off,
    /// Run on new songs, beside the default.
    On,
    /// The default: run on new songs, its timing the one shown.
    Default,
}

impl Run {
    /// Every choice, in the row's order.
    pub const ALL: [Run; 3] = [Run::Off, Run::On, Run::Default];

    /// How the aligner of version `v` is set.
    pub fn of(state: &State, v: u32) -> Run {
        let ids = enabled(state);
        if ids.first() == Some(&v) {
            Run::Default
        } else if ids.contains(&v) {
            Run::On
        } else {
            Run::Off
        }
    }
}

/// The aligner of version `v` set to `run`; the settings saved. One always
/// runs, the default (another made the default first to set it otherwise).
pub(crate) fn aligner(state: &mut State, v: u32, run: Run, fx: &mut Vec<Effect>) {
    if !aligners::INSTALLED.iter().any(|a| a.version() == v) {
        return;
    }
    let mut ids = enabled(state);
    let default = ids.first() == Some(&v);
    match run {
        Run::Default => {
            ids.retain(|i| *i != v);
            ids.insert(0, v);
        }
        _ if default => return state.info("Make another aligner the default first"),
        Run::On if !ids.contains(&v) => ids.push(v),
        Run::Off => ids.retain(|i| *i != v),
        Run::On => return,
    }
    state.config.karaoke_aligners = aligners::chosen(&ids);
    fx.push(Effect::SaveConfig);
}

/// A list open on the settings screen, with the entry the keys are on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SettingsList {
    /// The output devices: the one selected ([`SettingsState::devices`]).
    Devices {
        /// The device selected.
        cursor: usize,
    },
    /// The karaoke game's themes: the one selected (its place in
    /// [`crate::theme::THEMES`]).
    Themes {
        /// The theme selected.
        cursor: usize,
    },
    /// The current song's saved timing takes: the song it was opened for and
    /// the take selected (`None` until takes arrive).
    Takes {
        /// The song the list was opened for.
        path: Option<PathBuf>,
        /// The take selected, once loaded.
        cursor: Option<usize>,
    },
    /// The folders the data folder is chosen in.
    Folders(FolderPick),
}

/// The folder list the data folder is chosen in: a folder's subfolders,
/// or (above a Windows drive) the drives. The data folder is made inside
/// the folder chosen ([`crate::store::dirs::DATA`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FolderPick {
    /// The folder shown; `None`: the drives.
    pub dir: Option<PathBuf>,
    /// Its subfolders (or the drives), once listed.
    pub folders: Option<Vec<PathBuf>>,
    /// The row selected ([`FolderPick::rows`]).
    pub cursor: usize,
}

/// A row of the folder list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FolderRow {
    /// Make the data folder in this folder.
    Choose(PathBuf),
    /// Up a folder (or to the drives).
    Up,
    /// A subfolder (or a drive): opened.
    Folder(PathBuf),
}

impl FolderPick {
    /// Its rows: the choice of the folder shown, up, then its folders.
    pub fn rows(&self) -> Vec<FolderRow> {
        let mut rows = Vec::new();
        if let Some(dir) = &self.dir {
            rows.push(FolderRow::Choose(dir.clone()));
            rows.push(FolderRow::Up);
        }
        rows.extend(
            self.folders
                .iter()
                .flatten()
                .cloned()
                .map(FolderRow::Folder),
        );
        rows
    }
}

/// The first entry shown of the list open, in `height` rows (the
/// selected one in view); none open, the first.
pub fn list_window(state: &State, height: usize) -> usize {
    let cursor = match &state.settings.open {
        Some(SettingsList::Devices { cursor } | SettingsList::Themes { cursor }) => *cursor,
        Some(SettingsList::Takes { cursor, .. }) => cursor.unwrap_or(0),
        Some(SettingsList::Folders(pick)) => pick.cursor,
        None => 0,
    };
    cursor.saturating_sub(height.max(1) - 1)
}

/// The settings screen, its devices listed the first time.
pub(crate) fn open(state: &mut State, fx: &mut Vec<Effect>) {
    state.screen = Screen::Settings;
    state.palette = None;
    if state.settings.devices.is_none() {
        fx.push(Effect::ListDevices);
    }
}

/// [`crate::core::Action::OpenSettings`]: the settings screen on `row`
/// (the device list open, for the device's; any other list closed).
pub(crate) fn open_at(state: &mut State, row: SettingsRow, fx: &mut Vec<Effect>) {
    open(state, fx);
    state.settings.row = SettingsRow::all()
        .iter()
        .position(|r| *r == row)
        .unwrap_or(0);
    state.settings.open = None;
    if row == SettingsRow::Device {
        pick_device(state, fx);
    }
}

/// [`crate::core::Action::SettingsClick`]: row `row` clicked, opened
/// (`step` 0) or stepped `step` values on; the list open closes.
pub(crate) fn click(state: &mut State, row: usize, step: i32, fx: &mut Vec<Effect>) {
    state.settings.row = row.min(SettingsRow::all().len() - 1);
    state.settings.open = None;
    if step == 0 {
        open_row(state, fx);
    } else {
        step_row(state, step, fx);
    }
}

/// `enter` on the settings screen: the entry selected in the list open,
/// else the row opened.
pub(crate) fn enter(state: &mut State, fx: &mut Vec<Effect>) {
    match &state.settings.open {
        Some(SettingsList::Devices { cursor }) => choose_device(state, *cursor, fx),
        Some(SettingsList::Themes { cursor }) => choose_theme(state, *cursor, fx),
        Some(SettingsList::Takes {
            cursor: Some(cursor),
            ..
        }) => choose_take(state, *cursor),
        Some(SettingsList::Takes { cursor: None, .. }) => {}
        Some(SettingsList::Folders(_)) => folder_open(state, fx),
        None => open_row(state, fx),
    }
}

/// [`crate::core::Action::SettingsChoose`]: entry `index` of the list open
/// clicked, as `enter` on it.
pub(crate) fn choose(state: &mut State, index: usize, fx: &mut Vec<Effect>) {
    match &mut state.settings.open {
        Some(SettingsList::Devices { cursor } | SettingsList::Themes { cursor }) => {
            *cursor = index;
        }
        Some(SettingsList::Takes { cursor, .. }) => *cursor = Some(index),
        Some(SettingsList::Folders(pick)) => pick.cursor = index,
        None => return,
    }
    enter(state, fx);
}

/// `esc` on the settings screen: the list open closes, else the screen.
pub(crate) fn back(state: &mut State) {
    if state.settings.open.take().is_none() {
        state.screen = Screen::Main;
    }
}

/// `↑` `↓` on the settings screen, `delta` rows: in the list open, else
/// through the rows.
pub(crate) fn move_by(state: &mut State, delta: i32) {
    let takes_len = crate::core::karaoke::edit::takes::current(state).map_or(0, <[_]>::len);
    let s = &mut state.settings;
    let (cursor, n) = match &mut s.open {
        Some(SettingsList::Devices { cursor }) => (cursor, s.devices.as_ref().map_or(0, Vec::len)),
        Some(SettingsList::Themes { cursor }) => (cursor, THEMES.len()),
        Some(SettingsList::Takes {
            cursor: Some(cursor),
            ..
        }) => (cursor, takes_len),
        Some(SettingsList::Takes { cursor: None, .. }) => return,
        Some(SettingsList::Folders(pick)) => {
            let n = pick.rows().len();
            (&mut pick.cursor, n)
        }
        None => (&mut s.row, SettingsRow::all().len()),
    };
    *cursor = offset(*cursor, delta).min(n.saturating_sub(1));
}

/// Keeps any open Settings list consistent with the screen and the current
/// song: closes `Takes` when Settings closes or the current song changes, and
/// initializes or clamps its cursor once takes arrive.
pub(crate) fn settle(state: &mut State) {
    let Some(SettingsList::Takes { path, cursor }) = &state.settings.open else {
        return;
    };
    if state.screen != Screen::Settings || crate::core::karaoke::song_path(state) != path.as_deref()
    {
        state.settings.open = None;
        return;
    }
    let blocked = path
        .as_deref()
        .is_some_and(|p| state.karaoke.written.contains_key(p));
    let len = if blocked {
        0
    } else {
        crate::core::karaoke::edit::takes::current(state).map_or(0, <[_]>::len)
    };
    let next = if len == 0 {
        None
    } else {
        Some(match *cursor {
            Some(c) => c.min(len - 1),
            None => crate::core::karaoke::edit::takes::active_index(state).min(len - 1),
        })
    };
    if let Some(SettingsList::Takes { cursor, .. }) = &mut state.settings.open {
        *cursor = next;
    }
}

/// `enter` (or a click) on the selected row: the data folder's list, the
/// device list, the theme list or the song version list opens; any other row
/// steps on.
fn open_row(state: &mut State, fx: &mut Vec<Effect>) {
    match state.settings_row() {
        SettingsRow::DataFolder => open_folders(state, fx),
        SettingsRow::Device => pick_device(state, fx),
        SettingsRow::Theme => {
            let cursor = state.config.karaoke_theme.place();
            state.settings.open = Some(SettingsList::Themes { cursor });
        }
        SettingsRow::SongTake => pick_take(state, fx),
        _ => step_row(state, 1, fx),
    }
}

/// The current song's version list opens on the active take (reading takes if
/// lyrics are loaded and no read is already in flight).
fn pick_take(state: &mut State, fx: &mut Vec<Effect>) {
    use crate::core::karaoke::edit::takes;
    let path = crate::core::karaoke::song_path(state).map(Path::to_path_buf);
    let blocked = path
        .as_deref()
        .is_some_and(|p| state.karaoke.written.contains_key(p));
    let cursor = (!blocked && takes::current(state).is_some_and(|items| !items.is_empty()))
        .then(|| takes::active_index(state));
    state.settings.open = Some(SettingsList::Takes {
        path: path.clone(),
        cursor,
    });
    if let Some(path) = path {
        takes::ensure_read(state, &path, fx);
    }
}

/// Take `index` of the current song's saved takes is chosen; the list closes
/// once the choice is applied (or reports why Edit Mode edits block it).
fn choose_take(state: &mut State, index: usize) {
    use crate::core::karaoke::edit::takes::{self, ChooseOutcome};
    match takes::choose(state, index) {
        ChooseOutcome::Chosen => state.settings.open = None,
        ChooseOutcome::BlockedByEdits => {
            state.settings.open = None;
            state.info("Save or discard pending Edit Mode changes first");
        }
        ChooseOutcome::Unavailable => {}
    }
}

/// Theme `index` chosen from the theme list: saved, in force from the
/// next frame drawn; the list closes.
fn choose_theme(state: &mut State, index: usize, fx: &mut Vec<Effect>) {
    state.settings.open = None;
    if let Some(theme) = THEMES.get(index) {
        if state.config.karaoke_theme != *theme {
            state.config.karaoke_theme = theme;
            fx.push(Effect::SaveConfig);
        }
    }
}

/// The device list opens on the device set (the devices listed the first
/// time).
fn pick_device(state: &mut State, fx: &mut Vec<Effect>) {
    let cursor = device_set(state);
    state.settings.open = Some(SettingsList::Devices { cursor });
    if state.settings.devices.is_none() {
        fx.push(Effect::ListDevices);
    }
}

/// The device set's place among those listed (none listed, or not among
/// them: the first).
fn device_set(state: &State) -> usize {
    (state.settings.devices.iter().flatten())
        .position(|c| c.id == state.config.device)
        .unwrap_or(0)
}
/// The one of `all` `step` away from `current` (from the first, where it
/// is not among them), going round; `current` itself where `all` is empty.
fn cycle<T: PartialEq + Copy>(all: &[T], current: T, step: i32) -> T {
    let n = all.len() as i32;
    if n == 0 {
        return current;
    }
    let at = all.iter().position(|x| *x == current).unwrap_or(0) as i32;
    all[((at + step) % n + n) as usize % n as usize]
}

/// `←` `→` (and a click) on the selected row: its value `step` on. The
/// headroom reaches the engine too; the other rows are the player's,
/// saved only.
pub(crate) fn step_row(state: &mut State, step: i32, fx: &mut Vec<Effect>) {
    let row = state.settings_row();
    let config = &mut state.config;
    match row {
        SettingsRow::Device => return pick_device(state, fx),
        SettingsRow::Headroom => config.headroom = cycle(&Headroom::CHOICES, config.headroom, step),
        // The tempo rows are not the engine's: saved, not sent.
        SettingsRow::Tempo => {
            config.bpm = !config.bpm;
            fx.push(Effect::SaveConfig);
            return;
        }
        SettingsRow::Voting => {
            config.beat_voting = !config.beat_voting;
            fx.push(Effect::SaveConfig);
            return;
        }
        SettingsRow::Method(method) => {
            if !config.beat_voting {
                config.beat_method = method;
            } else if !config.beat_methods.contains(&method) {
                config.beat_methods.push(method);
                config.beat_methods.sort_unstable();
            } else if config.beat_methods.len() > 1 {
                config.beat_methods.retain(|m| *m != method);
            } else {
                state.info("One beat method stays on");
                return;
            }
            fx.push(Effect::SaveConfig);
            return;
        }
        // Not the engine's either: how the player sends stem changes.
        SettingsRow::SkipMix => {
            config.skip_mix = !config.skip_mix;
            fx.push(Effect::SaveConfig);
            return;
        }
        SettingsRow::DataFolder => return open_folders(state, fx),
        SettingsRow::SkipPreset => {
            // The Transition tab's, then each preset, either way round.
            let choices: Vec<Option<Preset>> = std::iter::once(None)
                .chain(Preset::ALL.into_iter().map(Some))
                .collect();
            config.skip_preset = cycle(&choices, config.skip_preset, step);
            fx.push(Effect::SaveConfig);
            return;
        }
        SettingsRow::StemSwitch => {
            config.stems_on_bar = !config.stems_on_bar;
            fx.push(Effect::SaveConfig);
            return;
        }
        SettingsRow::StoryMode => {
            config.story_mode = !config.story_mode;
            if !config.story_mode {
                // The worker can still be finishing a GPU turn. Drop only
                // its progress indicator, preserving completed song facts.
                state.working.retain(|_, jobs| {
                    jobs.retain(|j| *j != crate::core::Job::Story);
                    !jobs.is_empty()
                });
            }
            fx.push(Effect::SaveConfig);
            return;
        }
        SettingsRow::SongTake => return pick_take(state, fx),
        SettingsRow::Aligner(v) => {
            let run = cycle(&Run::ALL, Run::of(state, v), step);
            aligner(state, v, run, fx);
            return;
        }
        // The game's: in force from the next frame drawn.
        SettingsRow::Theme => {
            config.karaoke_theme = cycle(&THEMES, config.karaoke_theme, step);
            fx.push(Effect::SaveConfig);
            return;
        }
    }
    changed(state, fx);
}

/// The settings changed: the UI shows them at once and the file gets them;
/// the engine gets them [`SETTINGS_DELAY_MS`] after the last change (on
/// [`crate::core::Action::Tick`]), so stepping through values reroutes the
/// track once.
fn changed(state: &mut State, fx: &mut Vec<Effect>) {
    state.settings_due = Some(state.now_ms + SETTINGS_DELAY_MS);
    fx.push(Effect::SaveConfig);
}

/// Sends the settings in force to the engine now.
pub(crate) fn send(state: &mut State, fx: &mut Vec<Effect>) {
    state.settings_due = None;
    fx.push(Effect::Engine(Command::SetSettings(
        state.config.settings(),
    )));
}

/// `T`: tempo and the beat pulse on or off, kept in the settings.
pub(crate) fn toggle_bpm(state: &mut State, fx: &mut Vec<Effect>) {
    state.config.bpm = !state.config.bpm;
    let what = if state.config.bpm { "on" } else { "off" };
    state.info(format!("Tempo and beat pulse {what}"));
    fx.push(Effect::SaveConfig);
}

/// `X` (or the setting's row): the next-track key cuts or mixes in, the
/// other way from now; kept in the settings. Which preset it mixes by is a
/// row of its own (the Transition tab's, or one set there).
pub(crate) fn cycle_skip_mix(state: &mut State, fx: &mut Vec<Effect>) {
    state.config.skip_mix = !state.config.skip_mix;
    let what = if state.config.skip_mix {
        format!("mixes into it: {}", skip_preset_name(state))
    } else {
        "cuts to it".to_owned()
    };
    state.info(format!("Next track {what}"));
    fx.push(Effect::SaveConfig);
}

/// The preset the next-track key mixes by, named: its own, or the Transition
/// tab's as set now.
pub(crate) fn skip_preset_name(state: &State) -> String {
    match state.config.skip_preset {
        Some(p) => p.name().to_owned(),
        None => format!(
            "{} (the Transition tab's)",
            state.transition.draft.preset.name()
        ),
    }
}

/// [`crate::core::Action::Devices`]: the devices to choose from, "System
/// default" first, the one in the settings selected; or why there are
/// none.
pub(crate) fn devices(state: &mut State, result: Result<Vec<DeviceChoice>, String>) {
    match result {
        Ok(list) => {
            let mut choices = vec![DeviceChoice {
                id: None,
                name: "System default".into(),
                summary: "whatever the system's default output is".into(),
            }];
            choices.extend(list);
            state.settings.devices = Some(choices);
            let set = device_set(state);
            if let Some(SettingsList::Devices { cursor }) = &mut state.settings.open {
                *cursor = set;
            }
        }
        Err(error) => {
            state.settings.devices = Some(Vec::new());
            state.error(format!("Listing devices failed: {error}"));
        }
    }
}

/// Device `index` of the list is chosen: saved, and played on from now
/// (unless this run plays into the null output); the list closes.
fn choose_device(state: &mut State, index: usize, fx: &mut Vec<Effect>) {
    let Some(choice) = (state.settings.devices.as_ref())
        .and_then(|list| list.get(index))
        .cloned()
    else {
        return;
    };
    state.settings.open = None;
    state.config.device = choice.id.clone();
    fx.push(Effect::SaveConfig);
    if state.null_output {
        state.info(format!(
            "Saved {}; this run keeps playing into the null output",
            choice.name
        ));
    } else {
        state.info(format!("Playing on {}", choice.name));
        fx.push(Effect::SwitchDevice(choice.id));
    }
}

/// The data folder's list opens on the folder the data folder is in. While
/// a move is under way it does not: one that stopped goes on instead.
fn open_folders(state: &mut State, fx: &mut Vec<Effect>) {
    if let Some(m) = state.data_move.as_ref().filter(|m| !m.finished) {
        if m.failure.is_some() {
            fx.push(Effect::RetryMove);
            state.info("Moving the data folder again");
        } else {
            state.info("The data folder is moving: choose another once it is there");
        }
        return;
    }
    let dir = state
        .data_dir
        .as_deref()
        .and_then(Path::parent)
        .map(Path::to_path_buf);
    folder_go(state, dir, fx);
}

/// The data folder's list shows `dir` (`None`: the drives).
fn folder_go(state: &mut State, dir: Option<PathBuf>, fx: &mut Vec<Effect>) {
    state.settings.open = Some(SettingsList::Folders(FolderPick {
        dir: dir.clone(),
        folders: None,
        cursor: 0,
    }));
    fx.push(Effect::ListFolders(dir));
}

/// Up a folder in the data folder's list (from a drive's top, to the drives).
pub(crate) fn folder_parent(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(SettingsList::Folders(pick)) = &state.settings.open else {
        return;
    };
    let Some(dir) = &pick.dir else {
        return;
    };
    let up = dir.parent().map(Path::to_path_buf);
    folder_go(state, up, fx);
}

/// `enter` on the data folder's list: the row selected.
fn folder_open(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(SettingsList::Folders(pick)) = &state.settings.open else {
        return;
    };
    match pick.rows().get(pick.cursor).cloned() {
        Some(FolderRow::Choose(dir)) => {
            state.settings.open = None;
            choose_data_folder(state, dir, fx);
        }
        Some(FolderRow::Up) => folder_parent(state, fx),
        Some(FolderRow::Folder(dir)) => folder_go(state, Some(dir), fx),
        None => {}
    }
}

/// [`crate::core::Action::FoldersListed`]: the subfolders of `dir` (or the
/// drives), while the list still shows it.
pub(crate) fn folders_listed(state: &mut State, dir: Option<PathBuf>, folders: Vec<PathBuf>) {
    if let Some(SettingsList::Folders(pick)) = &mut state.settings.open {
        if pick.dir == dir {
            pick.folders = Some(folders);
            pick.cursor = pick.cursor.min(pick.rows().len().saturating_sub(1));
        }
    }
}

/// The data folder is to be made in `dir` (or is `dir`, when that is a data
/// folder already): the app moves it there.
fn choose_data_folder(state: &mut State, dir: PathBuf, fx: &mut Vec<Effect>) {
    let parent = if dir
        .file_name()
        .is_some_and(|n| n == crate::store::dirs::DATA)
    {
        dir.parent().map(Path::to_path_buf).unwrap_or(dir)
    } else {
        dir
    };
    let to = parent.join(crate::store::dirs::DATA);
    if let Some(from) = &state.data_dir {
        if &to == from {
            return state.info("The data folder is there already");
        }
        if to.starts_with(from) {
            return state.info("Not inside the data folder itself: choose a folder outside it");
        }
    }
    fx.push(Effect::MoveData(parent));
}
