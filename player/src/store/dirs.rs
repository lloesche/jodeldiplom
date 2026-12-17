//! Where the player keeps things: two folders.
//!
//! - **Settings** ([`settings_dir`]): the settings file, the session and
//!   the queues, and the record of a data move under way. Small, and what one would hate to lose. Where the system
//!   keeps an app's settings, and not to be changed: `%APPDATA%\Jodeldiplom`,
//!   `~/Library/Application Support/Jodeldiplom`, `~/.config/Jodeldiplom`.
//! - **Data** ([`Data`]): what the player makes or fetches and could make
//!   again: the speech models and a folder a song ([`Data::songs`]: its
//!   beat analysis and waveforms, stems, lyrics found and our timings,
//!   loudness, shine, story and scenes, and the lyrics edited and beat grid
//!   fixed by hand); and
//!   the user's own: the best scores sung, the instruments and jingles
//!   and looks kept. Large. It is the folder [`DATA`] inside a parent
//!   the settings name (`data_folder`), by default the system's place for
//!   an app's own data ([`default_data_parent`]): `%LOCALAPPDATA%`,
//!   `~/Library/Application Support`, `~/.local/share`.
//!
//! A player started with `--config` has the settings folder of that file,
//! and the data folder its settings choose. Both are decided once, at the
//! start ([`Folders`]), and handed to every part that reads or writes
//! there; while the data folder moves, each goes through
//! [`crate::store::mover`].

use std::path::{Path, PathBuf};

/// The player's name, as its settings folder is named.
pub const NAME: &str = "Jodeldiplom";
/// The data folder's name, inside the parent chosen.
pub const DATA: &str = "Jodeldiplom Data";
/// The settings file's name.
pub const SETTINGS_FILE: &str = "config.toml";
/// The user's themes' folder's name, in the data folder.
pub const THEMES: &str = "themes";

/// The user's instruments' folder's name, in the data folder.
pub const INSTRUMENTS: &str = "instruments";

/// The user's jingles' folder's name, in the data folder.
pub const JINGLES: &str = "jingles";

fn var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn home() -> Option<PathBuf> {
    var("HOME").or_else(|| var("USERPROFILE"))
}

/// The system's folder for apps' settings.
fn settings_base() -> Option<PathBuf> {
    if cfg!(windows) {
        var("APPDATA")
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Application Support"))
    } else {
        var("XDG_CONFIG_HOME")
            .filter(|p| p.is_absolute())
            .or_else(|| home().map(|h| h.join(".config")))
    }
}

/// The settings folder.
pub fn settings_dir() -> Option<PathBuf> {
    settings_base().map(|b| b.join(NAME))
}

/// The settings file, in [`settings_dir`].
pub fn settings_file() -> Option<PathBuf> {
    settings_dir().map(|d| d.join(SETTINGS_FILE))
}

/// Where the data folder is made when the settings name none.
pub fn default_data_parent() -> Option<PathBuf> {
    if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Application Support"))
    } else {
        var("XDG_DATA_HOME")
            .filter(|p| p.is_absolute())
            .or_else(|| home().map(|h| h.join(".local/share")))
    }
}

/// The data folder, and what is in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Data(pub PathBuf);

impl Data {
    /// The data folder inside `parent`.
    pub fn in_parent(parent: &Path) -> Data {
        Data(parent.join(DATA))
    }

    /// The data folder the settings choose (`data_folder`, the parent),
    /// else the default one.
    pub fn chosen(parent: Option<&Path>) -> Option<Data> {
        match parent {
            Some(p) => Some(Data::in_parent(p)),
            None => default_data_parent().map(|p| Data::in_parent(&p)),
        }
    }

    /// The speech models.
    pub fn models(&self) -> PathBuf {
        self.0.join("models")
    }

    /// Every song's folder ([`crate::store::song`]): its analysis and
    /// waveforms, stems, lyrics (found, timed, edited by hand), loudness,
    /// shine, story and scenes; and the index of the songs known.
    pub fn songs(&self) -> PathBuf {
        self.0.join(crate::store::song::SONGS)
    }

    /// The user's themes, a folder each ([`crate::themes`]): their
    /// `theme.toml`s, the jingles their events play and the instruments
    /// they swap, over the built-in themes' files. The user's work.
    pub fn themes(&self) -> PathBuf {
        self.0.join(THEMES)
    }

    /// The user's instruments ([`crate::instruments`]): the built-in ones
    /// edited, and the user's own. The user's work.
    pub fn instruments(&self) -> PathBuf {
        self.0.join(INSTRUMENTS)
    }

    /// The user's jingles ([`crate::jingle`]): the built-in ones edited,
    /// and the user's own. The user's work.
    pub fn jingles(&self) -> PathBuf {
        self.0.join(JINGLES)
    }

    /// The looks kept on the Shader tab ([`crate::store::looks`]): the
    /// user's own presets.
    pub fn looks(&self) -> PathBuf {
        self.0.join("looks")
    }
    /// The best scores sung.
    pub fn scores(&self) -> PathBuf {
        self.0.join("scores.txt")
    }

    /// The folders a crash may have left a file half written in (never
    /// under a file's name, so never read): the models', the looks', the
    /// user's instruments' and jingles', every folder in the user's themes,
    /// the songs' (the index), each song's folder, its scenes', its
    /// pieces' manifests' and its other aligners' timings', as they are
    /// now.
    pub fn swept(&self) -> Vec<PathBuf> {
        let mut dirs = vec![
            self.models(),
            self.looks(),
            self.instruments(),
            self.jingles(),
            self.songs(),
        ];
        let mut under = vec![self.themes()];
        while let Some(dir) = under.pop() {
            let entries = std::fs::read_dir(&dir).into_iter().flatten().flatten();
            for entry in entries.filter(|e| e.file_type().is_ok_and(|t| t.is_dir())) {
                under.push(entry.path());
            }
            dirs.push(dir);
        }
        for song in crate::store::song::folders(&self.songs()) {
            dirs.push(song.join(crate::store::song::SCENES));
            dirs.push(song.join(crate::store::song::PIECES));
            dirs.push(song.join(crate::store::song::ALIGNMENTS));
            dirs.push(song);
        }
        dirs
    }
}
/// Where one player keeps things, decided once at its start from its
/// settings file (the usual one, or `--config`'s) and given to every part
/// that reads or writes there: nothing looks a folder up on its own, so two
/// parts never disagree, and a player with settings of its own touches
/// nothing of the usual one's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Folders {
    /// The settings folder: the settings file's.
    pub settings: PathBuf,
    /// The data folder its settings choose.
    pub data: Data,
}

impl Folders {
    /// The folders of the settings file `file`, whose settings name the
    /// data folder's parent `data_parent` (`None`: the system's place).
    pub fn new(file: &Path, data_parent: Option<&Path>) -> Option<Folders> {
        Some(Folders {
            settings: file.parent()?.to_path_buf(),
            data: Data::chosen(data_parent)?,
        })
    }

    /// The session kept between runs ([`crate::store::session`]).
    pub fn session(&self) -> PathBuf {
        self.settings.join("session.m3u8")
    }

    /// The queues saved ([`crate::store::session`]).
    pub fn queues(&self) -> PathBuf {
        self.settings.join("queues")
    }

    /// The data folders of these settings: the one in use, and every folder
    /// that a chain of moves in the settings folder's journal is still taking
    /// it from ([`crate::store::mover`]), guarded against cycles.
    fn every_data(&self) -> Vec<Data> {
        let moves = crate::store::mover::journal(&self.settings);
        let mut all = vec![self.data.clone()];
        let mut seen = std::collections::HashSet::new();
        seen.insert(self.data.0.clone());
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(self.data.0.clone());
        while let Some(target) = queue.pop_front() {
            for (from, to) in &moves {
                if *to == target && seen.insert(from.clone()) {
                    all.push(Data(from.clone()));
                    queue.push_back(from.clone());
                }
            }
        }
        all
    }
}

/// The record of the last analyses `--diag` shows, in the songs' folder.
const RECENT: &str = "recent-analyses.txt";

/// Forgets what the player made and can make again (`--clean-cache`): in
/// every song's folder, what its pieces' registry says is made again
/// ([`crate::store::song::is_cache`]: not the lyrics edited, the beat grid
/// fixed by hand, the lyrics found nor the scenes drawn, long to make
/// again; their parts go); in the data folder, and in
/// the one a move is still taking it from (left there, it would come
/// over); the index of the songs too (it only saves reading a song again
/// for its key). The models and the record `--diag`
/// shows stay. What it did, a line a folder.
pub fn forget_cache(folders: &Folders) -> Vec<String> {
    folders
        .every_data()
        .iter()
        .map(|data| {
            let songs = data.songs();
            // Delete status-cache.bin and index.txt first so an interrupted
            // clean never leaves stale hints or index entries pointing at
            // partially deleted song folders.
            let mut count = usize::from(
                std::fs::remove_file(songs.join(crate::store::song::STATUS_CACHE)).is_ok(),
            );
            count +=
                usize::from(std::fs::remove_file(songs.join(crate::store::song::INDEX)).is_ok());
            count += crate::store::song::forget_caches(&songs);
            format!(
                "Forgot {count} files of the songs' analyses, stems, lyrics, loudness, shine, \
                 stories and scenes' parts in {}",
                songs.display()
            )
        })
        .collect()
}

/// Forgets the record of the last analyses `--diag` shows (`--clean-diag`),
/// in the data folder and in the one a move is still taking it from. What
/// it did, a line a folder.
pub fn forget_diag(folders: &Folders) -> Vec<String> {
    folders
        .every_data()
        .iter()
        .map(|data| {
            let file = data.songs().join(RECENT);
            match std::fs::remove_file(&file) {
                Ok(()) => format!(
                    "Forgot the record of the last analyses in {}",
                    file.display()
                ),
                Err(_) => format!("No record of the last analyses in {}", file.display()),
            }
        })
        .collect()
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: a data folder's caches as a run left them"
)]
mod tests {
    use super::*;
    use crate::store::song::{SongKey, BEATS, GRID, LYRIC_EDITS, SCENES};

    /// `--clean-cache` forgets every cache in every song's folder, the
    /// original singer's phrases too, in the data folder and in the one a
    /// move is still taking it from; the models, the record `--diag` shows,
    /// the lyrics edited and the grid fixed by hand, the best scores and the
    /// scenes drawn stay.
    #[test]
    fn clean_cache_forgets_every_cache_in_both_places() {
        let dir = jodel_testkit::TempDir::new("forget");
        let folders = Folders {
            settings: dir.join("settings"),
            data: Data(dir.join("new")),
        };
        let old = Data(dir.join("old"));
        let mut kept = Vec::new();
        let mut made = Vec::new();
        for data in [&folders.data, &old] {
            let song = SongKey(1).folder(&data.songs());
            std::fs::create_dir_all(song.join(SCENES)).unwrap();
            for name in [BEATS, "shine.0123456789abcdef.txt"] {
                std::fs::write(song.join(name), b"made").unwrap();
                made.push(song.join(name));
            }
            std::fs::write(song.join(SCENES).join("a.parts"), b"made").unwrap();
            made.push(song.join(SCENES).join("a.parts"));
            std::fs::write(song.join(LYRIC_EDITS), b"edits").unwrap();
            std::fs::write(song.join(GRID), b"grid").unwrap();
            std::fs::write(data.scores(), b"scores").unwrap();
            std::fs::write(song.join(SCENES).join("a.png"), b"drawn").unwrap();
            std::fs::create_dir_all(data.models()).unwrap();
            std::fs::write(data.models().join("m.bin"), b"model").unwrap();
            std::fs::write(data.songs().join(RECENT), b"record").unwrap();
            std::fs::write(data.songs().join(crate::store::song::INDEX), b"index").unwrap();
            made.push(data.songs().join(crate::store::song::INDEX));
            kept.extend([
                data.models().join("m.bin"),
                data.songs().join(RECENT),
                song.join(LYRIC_EDITS),
                song.join(GRID),
                data.scores(),
                song.join(SCENES).join("a.png"),
            ]);
        }
        crate::store::mover::begin(
            &folders.settings,
            &[(old.0.clone(), folders.data.0.clone())],
        )
        .unwrap();
        let said = forget_cache(&folders);
        assert_eq!(said.len(), 2);
        assert!(
            said.iter().all(|l| l.starts_with("Forgot 4 files")),
            "{said:?}"
        );
        for file in made {
            assert!(!file.exists(), "{}", file.display());
        }
        for file in kept {
            assert!(file.is_file(), "{}", file.display());
        }
        // The crash sweep goes over every song's folder and its scenes, and
        // every folder of the user's themes.
        let theme = folders.data.themes().join("mine");
        durable::write_atomic(&theme.join("assets/deep/x.png"), b"x").unwrap();
        let song = SongKey(1).folder(&folders.data.songs());
        let swept = folders.data.swept();
        assert!(swept.contains(&song) && swept.contains(&song.join(SCENES)));
        for dir in [
            theme.clone(),
            theme.join("assets"),
            theme.join("assets/deep"),
        ] {
            assert!(swept.contains(&dir), "{}", dir.display());
        }
    }

    /// `forget_cache` removes `status-cache.bin` and `index.txt` across all
    /// chained `moving.txt` hops and terminates cleanly if the journal has a
    /// cycle.
    #[test]
    fn clean_cache_follows_chained_moves_and_guards_cycles() {
        let dir = jodel_testkit::TempDir::new("forget-chained");
        let settings = dir.join("settings");
        let a = Data(dir.join("a"));
        let b = Data(dir.join("b"));
        let c = Data(dir.join("c"));
        let unrelated = Data(dir.join("other"));
        for d in [&a, &b, &c, &unrelated] {
            let song = SongKey(2).folder(&d.songs());
            std::fs::create_dir_all(&song).unwrap();
            std::fs::write(song.join(BEATS), b"beats").unwrap();
            std::fs::write(d.songs().join(crate::store::song::INDEX), b"idx").unwrap();
            std::fs::write(d.songs().join(crate::store::song::STATUS_CACHE), b"hint").unwrap();
        }
        // Chained journal A -> B -> C plus a cycle C -> A.
        durable::create_dir_all(&settings).unwrap();
        let journal = format!(
            "{}\t{}\n{}\t{}\n{}\t{}\n",
            a.0.display(),
            b.0.display(),
            b.0.display(),
            c.0.display(),
            c.0.display(),
            a.0.display(),
        );
        std::fs::write(settings.join(crate::store::mover::JOURNAL), journal).unwrap();

        let folders = Folders {
            settings,
            data: c.clone(),
        };
        let said = forget_cache(&folders);
        assert_eq!(said.len(), 3, "{said:?}");
        assert!(
            said.iter().all(|l| l.starts_with("Forgot 3 files")),
            "{said:?}"
        );
        for d in [&a, &b, &c] {
            assert!(!d.songs().join(crate::store::song::STATUS_CACHE).exists());
            assert!(!d.songs().join(crate::store::song::INDEX).exists());
            assert!(!SongKey(2).folder(&d.songs()).join(BEATS).exists());
        }
        // Unrelated folder is untouched.
        assert!(unrelated
            .songs()
            .join(crate::store::song::STATUS_CACHE)
            .is_file());
    }
}
