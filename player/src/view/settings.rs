//! The settings screen's model ([`Settings`]): the rows in their sections
//! (each row's label, what it is set to in words, and its control: a
//! switch, a check, a choice of a few, or a value that opens a list), the
//! device list, the theme list, the song version list or the data folder's
//! list under its row while it is open,
//! the notes (where the settings are saved, what went wrong) and the keys
//! that move about. The window draws it (`gui::screens::settings`); a
//! click on a row is [`crate::core::Action::SettingsClick`] with the step
//! its control asks for ([`Control::step_to`]).

use std::fmt;

use jodel_playback::Headroom;

use crate::core::keymap::{self, Context, Op};
use crate::core::transition::Preset;
use crate::core::{list_window, FolderPick, FolderRow, SettingsList, SettingsRow, State};
use crate::view::choices::{self, Entry, List, Mark};

/// The rows a list open on the settings shows at most.
pub const LIST_ROWS: usize = 8;

/// The screen's title.
pub const TITLE: &str = "Settings";

/// The keys that move about the settings, and what they do (from the
/// keymap).
pub fn hints() -> [(String, &'static str); 4] {
    let key = |op| keymap::hint(Context::Settings, op);
    [
        (key(Op::Up) + &key(Op::Down), "select"),
        (key(Op::ValueDown) + &key(Op::ValueUp), "change"),
        (key(Op::Open), "open"),
        (key(Op::Back), "back"),
    ]
}

/// How a row is set.
#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    /// On or off.
    Switch {
        /// It is on.
        on: bool,
        /// It can be turned on (stems cannot while the GPU is still looked for).
        usable: bool,
    },
    /// One of the beat methods.
    Check {
        /// It is checked: it votes, or it is the one that decides.
        on: bool,
        /// A radio button (one decides), not a box (they vote).
        round: bool,
    },
    /// One of a few.
    Choice {
        /// What each is, in words.
        options: Vec<String>,
        /// The one set (none: a value of the config file's that is not
        /// among them).
        chosen: Option<usize>,
    },
    /// A value that opens a list to choose another in.
    Open(String),
    /// The data folder moving.
    Moving {
        /// The share of it moved.
        share: f64,
        /// It stopped.
        failed: bool,
    },
}

impl Control {
    /// The step [`crate::core::Action::SettingsClick`] takes to get from
    /// what a choice is now to its option `option` (the steps go round);
    /// `None` for the chosen one, where there is nothing to do.
    pub fn step_to(&self, option: usize) -> Option<i32> {
        let Control::Choice { options, chosen } = self else {
            return None;
        };
        match *chosen {
            Some(c) if c == option => None,
            Some(c) => Some(option as i32 - c as i32),
            // Not among the options: the steps count from the first, and
            // the first is the whole way round (a step of none opens).
            None if option == 0 => Some(options.len() as i32),
            None => Some(option as i32),
        }
    }
}

/// A row of the settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// Its place among [`SettingsRow::all`].
    pub index: usize,
    /// Its label.
    pub label: String,
    /// It belongs to the row above it (set in under it).
    pub under: bool,
    /// The keys are on it.
    pub selected: bool,
    /// What it is set to, in words.
    pub about: Option<String>,
    /// How it is set.
    pub control: Control,
    /// Its list, while open (the device list, the theme list, the song
    /// version list or the data folder's: the entries shown, [`LIST_ROWS`] at
    /// most, the selected one in view).
    pub list: Option<List>,
}

/// A section: its title and rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    /// Its title.
    pub title: &'static str,
    /// Its rows, in order.
    pub rows: Vec<Row>,
}

/// How a note is coloured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    /// Where the settings are saved.
    Dim,
    /// What needs knowing (this run plays into the null output).
    Warn,
    /// What went wrong.
    Fail,
}

/// What the settings screen shows now.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The sections, top to bottom.
    pub sections: Vec<Section>,
    /// The notes under them.
    pub notes: Vec<(String, Tone)>,
}

/// The section `row` is in.
fn section(row: SettingsRow) -> &'static str {
    match row {
        SettingsRow::Device | SettingsRow::Headroom => "Output",
        SettingsRow::Tempo | SettingsRow::Voting | SettingsRow::Method(_) => "Tempo and beats",
        SettingsRow::StemSwitch => "Stems",
        SettingsRow::SkipMix | SettingsRow::SkipPreset => "Next track",
        SettingsRow::Theme | SettingsRow::StoryMode => "Karaoke",
        SettingsRow::SongTake | SettingsRow::Aligner(_) => "Lyrics aligners",
        SettingsRow::DataFolder => "Data",
    }
}

impl Settings {
    /// The settings for `state`.
    pub fn of(state: &State) -> Settings {
        let mut sections: Vec<Section> = Vec::new();
        for (index, &row) in SettingsRow::all().iter().enumerate() {
            let (about, control) = set(state, row);
            let open = &state.settings.open;
            let selected = index == state.settings.row && open.is_none();
            let list = match (row, open) {
                (SettingsRow::Device, Some(SettingsList::Devices { cursor })) => {
                    Some(devices(state, *cursor))
                }
                (SettingsRow::Theme, Some(SettingsList::Themes { cursor })) => {
                    Some(choices::themes(state.theme(), *cursor))
                }
                (SettingsRow::SongTake, Some(SettingsList::Takes { cursor, .. })) => {
                    Some(takes(state, cursor.unwrap_or(0)))
                }
                (SettingsRow::DataFolder, Some(SettingsList::Folders(pick))) => {
                    Some(folders(state, pick))
                }
                _ => None,
            };
            let made = Row {
                index,
                label: row.label(),
                under: row.under(),
                selected,
                about,
                control,
                list,
            };
            let title = section(row);
            match sections.last_mut().filter(|s| s.title == title) {
                Some(s) => s.rows.push(made),
                None => sections.push(Section {
                    title,
                    rows: vec![made],
                }),
            }
        }
        let mut notes = vec![(
            match &state.config_file {
                Some(path) => format!("Saved to {}", path.display()),
                None => "Not saved: no config file".to_owned(),
            },
            Tone::Dim,
        )];
        if let Some(why) = state.data_move.as_ref().and_then(|m| m.failure.as_ref()) {
            notes.push((why.clone(), Tone::Fail));
        }
        if state.null_output {
            notes.push((
                "--null: this run plays into the null output, whatever device is set".to_owned(),
                Tone::Warn,
            ));
        }
        Settings { sections, notes }
    }
}

/// What `row` is set to, in words, and how it is set.
fn set(state: &State, row: SettingsRow) -> (Option<String>, Control) {
    let c = &state.config;
    let switch = |on: bool, yes: &str, no: &str| {
        (
            Some(if on { yes } else { no }.to_owned()),
            Control::Switch { on, usable: true },
        )
    };
    let choice = |options: Vec<String>, chosen: Option<usize>, about: String| {
        (Some(about), Control::Choice { options, chosen })
    };
    match row {
        SettingsRow::Device => (None, Control::Open(state.device_label())),
        SettingsRow::Headroom => {
            let about = match c.headroom {
                Headroom::NONE => "lossy files -1.5 dB, for their overs",
                h if h < jodel_playback::LOSSY_HEADROOM => {
                    "where the samples change, lossy files -1.5 dB"
                }
                _ => "where the samples change",
            };
            let options = Headroom::CHOICES
                .iter()
                .map(|h| match *h {
                    Headroom::NONE => "none".to_owned(),
                    h => format!("{} dB", h.value()),
                })
                .collect();
            let chosen = Headroom::CHOICES.iter().position(|h| *h == c.headroom);
            choice(options, chosen, about.to_owned())
        }
        SettingsRow::Tempo => switch(
            c.bpm,
            "tempo, beat pulse and beat analysis",
            "no tempo, no beat pulse, nothing analysed (no stems prepared)",
        ),
        SettingsRow::Voting => switch(
            c.beat_voting,
            "the checked methods vote",
            "one method decides",
        ),
        SettingsRow::Method(method) => {
            let on = if c.beat_voting {
                c.beat_methods.contains(&method)
            } else {
                c.beat_method == method
            };
            let what = match method {
                jodel_rhythm::Method::Flux => "onsets through two trackers",
                jodel_rhythm::Method::Network => "a neural network, our own inference",
            };
            (
                Some(what.to_owned()),
                Control::Check {
                    on,
                    round: !c.beat_voting,
                },
            )
        }
        SettingsRow::StemSwitch => choice(
            vec!["on the next bar".to_owned(), "instantly".to_owned()],
            Some(usize::from(!c.stems_on_bar)),
            if c.stems_on_bar {
                "stems go on and off on the beat"
            } else {
                "within a second or so"
            }
            .to_owned(),
        ),
        SettingsRow::SkipMix => choice(
            vec!["cut".to_owned(), "mix in".to_owned()],
            Some(usize::from(c.skip_mix)),
            if c.skip_mix {
                "beat-matched, by its transition below"
            } else {
                "the next track starts at once"
            }
            .to_owned(),
        ),
        SettingsRow::SkipPreset => {
            let options = std::iter::once("the tab's".to_owned())
                .chain(Preset::ALL.iter().map(|p| p.name().to_owned()))
                .collect();
            let chosen = match c.skip_preset {
                None => Some(0),
                Some(p) => Preset::ALL.iter().position(|q| *q == p).map(|i| i + 1),
            };
            let about = match c.skip_preset {
                None => format!(
                    "the Transition tab's: {}",
                    state.transition.draft.preset.name()
                ),
                Some(p) => format!("{} (its own)", p.name()),
            };
            choice(options, chosen, about)
        }
        SettingsRow::StoryMode => switch(
            c.story_mode,
            "Prepare stories, images and 3D scenes for the queue",
            "Skip story preparation and sing over the blurred cover",
        ),
        SettingsRow::SongTake => song_take_row(state),
        SettingsRow::Aligner(v) => {
            use crate::core::settings::Run;
            let run = Run::of(state, v);
            let about = match run {
                Run::Off => "not run",
                Run::On => "run on new songs",
                Run::Default => "run on new songs, its timing shown (saved audits come first)",
            };
            let options = ["off", "run", "default"].map(str::to_owned).to_vec();
            choice(
                options,
                Run::ALL.iter().position(|r| *r == run),
                about.to_owned(),
            )
        }
        SettingsRow::Theme => {
            let theme = state.theme();
            (
                Some(theme.about.to_owned()),
                Control::Open(theme.title.to_owned()),
            )
        }
        SettingsRow::DataFolder => match (&state.data_move, &state.data_dir) {
            (Some(m), _) if m.failure.is_some() => (
                Some("the move stopped: enter tries again".to_owned()),
                Control::Moving {
                    share: m.share,
                    failed: true,
                },
            ),
            (Some(m), _) if !m.finished => (
                Some(format!(
                    "{:.0} % moving to {}",
                    m.share * 100.0,
                    m.to.display()
                )),
                Control::Moving {
                    share: m.share,
                    failed: false,
                },
            ),
            (_, Some(dir)) => (None, Control::Open(dir.display().to_string())),
            (_, None) => (None, Control::Open("none".to_owned())),
        },
    }
}

/// The current song's saved timing takes, the active one marked and `cursor`
/// selected.
fn takes(state: &State, cursor: usize) -> List {
    use crate::core::karaoke::edit::takes::{song_takes, NoLyrics, SongTakes};
    use crate::core::karaoke::TakeName;
    let empty = |note: String| List {
        entries: Vec::new(),
        note: Some(note),
    };
    let (active, items) = match song_takes(state) {
        SongTakes::NoSong => return empty("no song in the queue".to_owned()),
        SongTakes::Blocked { .. } => {
            return empty("save or discard pending Edit Mode changes first".to_owned());
        }
        SongTakes::LookingUp { .. } => return empty("looking up lyrics…".to_owned()),
        SongTakes::NoLyrics { why, .. } => {
            return empty(match why {
                NoLyrics::Instrumental => "instrumental song".to_owned(),
                NoLyrics::NotFound => "no lyrics found for this song".to_owned(),
                NoLyrics::Failed(why) => format!("lyrics unavailable: {why}"),
            });
        }
        SongTakes::Loading { .. } => return empty("loading saved versions…".to_owned()),
        SongTakes::Unavailable { .. } => return empty("saved versions unavailable".to_owned()),
        SongTakes::Empty { .. } => return empty("no saved versions for this song".to_owned()),
        SongTakes::Ready { shown, items, .. } => (shown, items),
    };
    let start = list_window(state, LIST_ROWS);
    let entries = items
        .iter()
        .enumerate()
        .skip(start)
        .take(LIST_ROWS)
        .map(|(index, item)| {
            let take = TakeName::of(item);
            Entry {
                index,
                mark: if take == active {
                    Mark::Chosen
                } else {
                    Mark::Other
                },
                name: take.label(),
                detail: take_detail(take),
                selected: index == cursor,
            }
        })
        .collect();
    List {
        entries,
        note: None,
    }
}

/// What the song-version row shows before its list opens.
fn song_take_row(state: &State) -> (Option<String>, Control) {
    use crate::core::karaoke::edit::takes::{song_takes, NoLyrics, SongTakes};
    let song_name = |index: usize| {
        let (title, artist) = crate::view::karaoke::title_and_artist(state, index);
        if artist.is_empty() {
            title
        } else {
            format!("{title} — {artist}")
        }
    };
    match song_takes(state) {
        SongTakes::NoSong => (
            Some("no song in the queue".to_owned()),
            Control::Open("none".to_owned()),
        ),
        SongTakes::Blocked { index, shown } => (
            Some(song_name(index)),
            Control::Open(shown.map_or_else(|| "none".to_owned(), |t| t.label())),
        ),
        SongTakes::LookingUp { index } => (
            Some(format!("{} · looking up lyrics…", song_name(index))),
            Control::Open("loading…".to_owned()),
        ),
        SongTakes::NoLyrics { index, why } => {
            let note = match why {
                NoLyrics::Instrumental => "instrumental",
                NoLyrics::NotFound => "no lyrics found",
                NoLyrics::Failed(_) => "lyrics unavailable",
            };
            (
                Some(format!("{} · {note}", song_name(index))),
                Control::Open("none".to_owned()),
            )
        }
        SongTakes::Loading { index, shown }
        | SongTakes::Unavailable { index, shown }
        | SongTakes::Empty { index, shown }
        | SongTakes::Ready { index, shown, .. } => {
            (Some(song_name(index)), Control::Open(shown.label()))
        }
    }
}

/// Short description beside a take entry in Settings.
fn take_detail(take: crate::core::karaoke::TakeName) -> String {
    use crate::core::karaoke::TakeName;
    match take {
        TakeName::Audited => "your audited timing".to_owned(),
        TakeName::Saved => "your saved timing".to_owned(),
        TakeName::Aligner(v) => crate::work::lyrics::aligners::INSTALLED
            .iter()
            .find(|a| a.version() == v)
            .map(|a| a.name().to_owned())
            .unwrap_or_default(),
        TakeName::Original => "source timing".to_owned(),
    }
}

/// The output devices to choose from, the chosen one marked, the one at
/// `cursor` selected.
fn devices(state: &State, cursor: usize) -> List {
    let Some(list) = &state.settings.devices else {
        return List {
            entries: Vec::new(),
            note: Some("listing devices…".to_owned()),
        };
    };
    if list.is_empty() {
        return List {
            entries: Vec::new(),
            note: Some("no output devices found".to_owned()),
        };
    }
    let start = list_window(state, LIST_ROWS);
    let entries = list
        .iter()
        .enumerate()
        .skip(start)
        .take(LIST_ROWS)
        .map(|(index, choice)| Entry {
            index,
            mark: if choice.id == state.config.device {
                Mark::Chosen
            } else {
                Mark::Other
            },
            name: choice.name.clone(),
            detail: choice.summary.clone(),
            selected: index == cursor,
        })
        .collect();
    List {
        entries,
        note: None,
    }
}

/// The data folder's list `pick`: the choice of the folder shown, up, its
/// subfolders.
fn folders(state: &State, pick: &FolderPick) -> List {
    let start = list_window(state, LIST_ROWS);
    let entries = pick
        .rows()
        .into_iter()
        .enumerate()
        .skip(start)
        .take(LIST_ROWS)
        .map(|(index, row)| {
            let (mark, name) = match row {
                FolderRow::Choose(dir) => (
                    Mark::Here,
                    format!(
                        "move the data folder here: {}",
                        dir.join(crate::store::dirs::DATA).display()
                    ),
                ),
                FolderRow::Up => (Mark::Up, "..".to_owned()),
                FolderRow::Folder(dir) => (
                    Mark::Folder,
                    dir.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| dir.display().to_string()),
                ),
            };
            Entry {
                index,
                mark,
                name,
                detail: String::new(),
                selected: index == pick.cursor,
            }
        })
        .collect();
    List {
        entries,
        note: pick.folders.is_none().then(|| "listing…".to_owned()),
    }
}

/// An outline of the screen, one line a piece with its kind in brackets:
/// for the snapshots.
impl fmt::Display for Settings {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "[title] {TITLE}")?;
        for section in &self.sections {
            writeln!(f, "[section] {}", section.title)?;
            for row in &section.rows {
                let selected = if row.selected { " selected" } else { "" };
                let under = if row.under { "  " } else { "" };
                write!(f, "{under}[row{selected}] {}", row.label)?;
                match &row.control {
                    Control::Switch { on, usable } => {
                        let state = match (on, usable) {
                            (_, false) => "unusable",
                            (true, true) => "on",
                            (false, true) => "off",
                        };
                        write!(f, " [switch {state}]")?;
                    }
                    Control::Check { on, round } => {
                        let mark = match (on, round) {
                            (true, true) => "(●)",
                            (false, true) => "( )",
                            (true, false) => "[x]",
                            (false, false) => "[ ]",
                        };
                        write!(f, " {mark}")?;
                    }
                    Control::Choice { options, chosen } => {
                        let options: Vec<String> = options
                            .iter()
                            .enumerate()
                            .map(|(i, o)| {
                                if Some(i) == *chosen {
                                    format!("<{o}>")
                                } else {
                                    o.clone()
                                }
                            })
                            .collect();
                        write!(f, " [choice] {}", options.join(" | "))?;
                    }
                    Control::Open(value) => write!(f, " [open] {value} ▾")?,
                    Control::Moving { share, failed } => {
                        let failed = if *failed { " stopped" } else { "" };
                        write!(f, " [moving{failed}] {:.0} %", share * 100.0)?;
                    }
                }
                writeln!(f)?;
                if let Some(about) = &row.about {
                    writeln!(f, "{under}  {about}")?;
                }
                if let Some(list) = &row.list {
                    list.outline(f, under)?;
                }
            }
        }
        for (note, tone) in &self.notes {
            let tone = match tone {
                Tone::Dim => "dim",
                Tone::Warn => "warn",
                Tone::Fail => "fail",
            };
            writeln!(f, "[{tone}] {note}")?;
        }
        let hints: Vec<String> = hints().iter().map(|(k, w)| format!("{k} {w}")).collect();
        writeln!(f, "[hints] {}", hints.join("   "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{update, Action, Screen};

    /// Each installed aligner is a row of the settings, its choice (off,
    /// run, default) stepped with the keys or a click on a segment like
    /// any other row's: one always runs, the default.
    #[test]
    fn the_aligners_are_rows_stepped_like_any() {
        let mut state = State::new("/m".into(), crate::config::Config::default());
        state.screen = Screen::Settings;
        let versions: Vec<u32> = (crate::work::lyrics::aligners::INSTALLED.iter())
            .map(|a| a.version())
            .collect();
        let row = |k: usize| {
            (SettingsRow::all().iter()).position(|r| *r == SettingsRow::Aligner(versions[k]))
        };
        let (first, second) = (row(0).unwrap(), row(1).unwrap());
        let chosen = |state: &State, index: usize| {
            let settings = Settings::of(state);
            let row = (settings.sections.iter().flat_map(|s| &s.rows))
                .find(|r| r.index == index)
                .cloned()
                .unwrap();
            match row.control {
                Control::Choice { chosen, .. } => chosen,
                _ => panic!("a choice"),
            }
        };
        assert_eq!(
            (chosen(&state, first), chosen(&state, second)),
            (Some(2), Some(0))
        );
        // The keys onto the second, a step right: run.
        state.settings.row = second;
        update(&mut state, Action::SettingsClick(second, 1));
        assert_eq!(chosen(&state, second), Some(1));
        // A click on its default segment: the first runs beside it.
        let step = Control::Choice {
            options: vec![],
            chosen: Some(1),
        }
        .step_to(2)
        .unwrap();
        update(&mut state, Action::SettingsClick(second, step));
        assert_eq!(
            (chosen(&state, first), chosen(&state, second)),
            (Some(1), Some(2))
        );
        // The default is neither turned off (a step right, round) nor made
        // only run (a step left): another is made the default first.
        update(&mut state, Action::SettingsClick(second, 1));
        assert_eq!(chosen(&state, second), Some(2));
        update(&mut state, Action::SettingsClick(second, -1));
        assert_eq!(chosen(&state, second), Some(2));
        assert_eq!(chosen(&state, first), Some(1));
    }

    /// The current song's saved takes are chosen from Settings under Lyrics
    /// aligners using the standard dropdown list, without changing any audit,
    /// and the choice survives leaving Settings from a non-Karaoke tab and
    /// later entering Karaoke.
    #[test]
    fn song_take_is_chosen_in_settings_and_persists_across_tabs() {
        use crate::core::karaoke::{SongLyrics, TakeName};
        use crate::core::keymap::Op;
        use crate::core::{Effect, Side};
        use jodel_lyrics::{Hand, Lyrics, Maker, Origin, Source};
        use std::path::PathBuf;
        use std::sync::Arc;

        let mut state = State::new("/m".into(), crate::config::Config::default());
        let song = PathBuf::from("/m/track.flac");
        state.queue.paths = vec![song.clone()];
        state.queue.current = Some(0);
        state.side = Side::Queue;

        let mut audited = Lyrics::parse_text("hello world\n", Source::Lrclib);
        audited.timing.origin = Origin::Hand {
            status: Hand::Audited,
            corrected: None,
            audit_kept: false,
        };
        let mut v44 = Lyrics::parse_text("hello world\n", Source::Lrclib);
        v44.timing.origin = Origin::Aligner(Maker::new("ctc", 44));
        let mut v35 = Lyrics::parse_text("hello world\n", Source::Lrclib);
        v35.timing.origin = Origin::Aligner(Maker::new("ctc", 35));

        // Opening Settings from the Queue tab asks for the current song's lyrics.
        let fx = update(&mut state, Action::Op(Op::Settings));
        assert_eq!(state.screen, Screen::Settings);
        assert!(
            fx.contains(&Effect::WantLyrics(vec![song.clone()])),
            "{fx:?}"
        );

        let row = SettingsRow::all()
            .iter()
            .position(|r| *r == SettingsRow::SongTake)
            .unwrap();

        // While lyrics are pending, opening the dropdown shows a note and Enter
        // does not dismiss it prematurely.
        update(&mut state, Action::SettingsClick(row, 0));
        let open_list = |s: &State| {
            Settings::of(s)
                .sections
                .into_iter()
                .flat_map(|sec| sec.rows)
                .find(|r| r.index == row)
                .unwrap()
        };
        assert_eq!(
            open_list(&state).list.unwrap().note.as_deref(),
            Some("looking up lyrics…")
        );
        update(&mut state, Action::Op(Op::Open));
        assert!(state.settings.open.is_some());

        // Lyrics arrive -> ReadTakes emitted; a failed read shows unavailable
        // (never stuck on loading), and clicking the row retries it.
        let fx = update(
            &mut state,
            Action::Lyrics(
                song.clone(),
                crate::work::lyrics::Answer::Found {
                    lyrics: audited.clone(),
                    timed: None,
                    found: None,
                },
            ),
        );
        let read_id = fx
            .iter()
            .find_map(|e| match e {
                Effect::ReadTakes(p, id) if p == &song => Some(*id),
                _ => None,
            })
            .expect("ReadTakes emitted when lyrics arrive");
        update(
            &mut state,
            Action::Takes(song.clone(), read_id, Err("disk read failed".into())),
        );
        assert_eq!(
            open_list(&state).list.unwrap().note.as_deref(),
            Some("saved versions unavailable")
        );
        let retry_fx = update(&mut state, Action::SettingsClick(row, 0));
        let read_id = retry_fx
            .iter()
            .find_map(|e| match e {
                Effect::ReadTakes(p, id) if p == &song => Some(*id),
                _ => None,
            })
            .expect("reopening retries ReadTakes");
        update(
            &mut state,
            Action::Takes(
                song.clone(),
                read_id,
                Ok(vec![Arc::new(v44.clone()), Arc::new(v35.clone())]),
            ),
        );
        let rendered = open_list(&state);
        assert_eq!(rendered.control, Control::Open("Audited".to_owned()));
        let list = rendered.list.unwrap();
        assert_eq!(list.entries.len(), 3);
        assert_eq!(list.entries[0].name, "Audited");
        assert_eq!(list.entries[0].mark, Mark::Chosen);
        assert_eq!(list.entries[1].name, "Aligner v44");
        assert_eq!(list.entries[2].name, "Aligner v35");

        // Choose Aligner v44 (index 1): switches shown without writing, closes
        // list, and marks the run edited so swapping mid-song is not a whole run.
        state.karaoke.run_edited = false;
        update(&mut state, Action::SettingsChoose(1));
        assert!(state.settings.open.is_none());
        assert!(state.karaoke.written.is_empty());
        assert!(state.karaoke.run_edited);
        // Re-selecting the already-active take does not mark a fresh run edited.
        state.karaoke.run_edited = false;
        update(&mut state, Action::SettingsClick(row, 0));
        update(&mut state, Action::SettingsChoose(1));
        assert!(!state.karaoke.run_edited);
        assert_eq!(
            open_list(&state).control,
            Control::Open("Aligner v44".to_owned())
        );
        match state.karaoke.lyrics.get(&song) {
            Some(SongLyrics::Found { lyrics, shown, .. }) => {
                assert_eq!(TakeName::of(lyrics), TakeName::Audited);
                assert_eq!(TakeName::of(shown), TakeName::Aligner(44));
            }
            other => panic!("expected Found, got {other:?}"),
        }

        // Leave Settings back to Queue (drops in-memory lyrics), then switch to
        // Karaoke and reload: the chosen Aligner v44 take is re-applied.
        update(&mut state, Action::Op(Op::Back));
        assert_eq!(state.screen, Screen::Main);
        assert!(state.karaoke.lyrics.is_empty());

        let fx = update(&mut state, Action::ShowSide(Side::Karaoke));
        assert!(
            fx.contains(&Effect::WantLyrics(vec![song.clone()])),
            "{fx:?}"
        );
        let fx = update(
            &mut state,
            Action::Lyrics(
                song.clone(),
                crate::work::lyrics::Answer::Found {
                    lyrics: audited,
                    timed: None,
                    found: None,
                },
            ),
        );
        let read_id = fx
            .iter()
            .find_map(|e| match e {
                Effect::ReadTakes(p, id) if p == &song => Some(*id),
                _ => None,
            })
            .unwrap();
        update(
            &mut state,
            Action::Takes(
                song.clone(),
                read_id,
                Ok(vec![Arc::new(v44), Arc::new(v35)]),
            ),
        );
        match state.karaoke.lyrics.get(&song) {
            Some(SongLyrics::Found { shown, .. }) => {
                assert_eq!(TakeName::of(shown), TakeName::Aligner(44));
            }
            other => panic!("expected Found, got {other:?}"),
        }

        // Opening the dropdown and closing Settings via Op::Settings settles it closed.
        update(&mut state, Action::Op(Op::Settings));
        update(&mut state, Action::SettingsClick(row, 0));
        assert!(matches!(
            state.settings.open,
            Some(SettingsList::Takes {
                cursor: Some(1),
                ..
            })
        ));
        update(&mut state, Action::Op(Op::Settings));
        assert_eq!(state.screen, Screen::Main);
        assert!(state.settings.open.is_none());

        // With no song in the queue, clicking Song version leaves the list closed.
        let mut empty = State::new("/m".into(), crate::config::Config::default());
        empty.screen = Screen::Settings;
        update(&mut empty, Action::SettingsClick(row, 0));
        assert!(empty.settings.open.is_none());
        let empty_row = Settings::of(&empty)
            .sections
            .into_iter()
            .flat_map(|sec| sec.rows)
            .find(|r| r.index == row)
            .unwrap();
        assert_eq!(empty_row.control, Control::Open("none".to_owned()));
        assert_eq!(empty_row.about.as_deref(), Some("no song in the queue"));
    }
}
