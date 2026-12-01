//! Beat grids fixed by hand, one a song: [`song::GRID`] in its folder.
//!
//! The Transition tab's fixes ([`crate::core::grid`]) are the user's work:
//! never forgotten with the caches (`--clean-cache`: [`song::is_cache`]),
//! and they outlast any new analysis. The file holds the beats as tick
//! deltas and the indices of the beats that start a bar, as in the rhythm
//! cache. [`GridStore`] writes them on a thread of its own, one at a time
//! and in order, so the last fix is the one kept.
//!
//! Version 1 was kept beside the settings ([`OLD`]), a file a track named
//! by a hash of its path and size, the two on a key line; the start-up
//! take-over moves each into its song's folder ([`crate::store::rekey`]),
//! where its key line is read past.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::core::grid::Grid;
use crate::store::cache;
use crate::store::song::{self, Songs};
use crate::store::writer::Writer;
use crate::work::outbox::Outbox;
use crate::work::rhythm::{beats_text, parse_beats};

/// Where version 1 kept the grids, in the settings folder.
pub const OLD: &str = "grids";

/// A grid as its file's text, in [`cache::GRID`]'s version.
pub fn to_text(grid: &Grid) -> String {
    let mut s = "beats".to_owned();
    beats_text(&mut s, &grid.beats);
    s.push_str("\ndownbeats");
    for i in &grid.downbeats {
        let _ = write!(s, " {i}");
    }
    s.push('\n');
    cache::GRID.wrap(&s)
}

/// The grid in a file's text (in any version of [`cache::GRID`] up to this
/// player's: the user's work is kept).
pub fn from_text(text: &str) -> Option<Grid> {
    let (version, text) = cache::GRID.open(text)?;
    if version > cache::GRID.version {
        return None;
    }
    let mut lines = text.lines();
    if version == 1 {
        // Its format line and its track's path and size: the folder it is
        // in says whose it is.
        (lines.next()? == "jodel-grid 1").then_some(())?;
        lines.next()?.strip_prefix("key ")?;
    }
    let mut grid = Grid::default();
    for line in lines {
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        match word {
            "beats" => grid.beats = parse_beats(rest)?,
            "downbeats" => {
                for i in rest.split_whitespace() {
                    let i: usize = i.parse().ok()?;
                    if i >= grid.beats.len() {
                        return None;
                    }
                    grid.downbeats.push(i);
                }
            }
            _ => return None,
        }
    }
    Some(grid)
}

/// The track a version 1 file's `text` was kept for: its path and size.
pub fn old_key(text: &str) -> Option<(PathBuf, u64)> {
    let (1, text) = cache::GRID.open(text)? else {
        return None;
    };
    let key = text.lines().nth(1)?.strip_prefix("key ")?;
    let (path, size) = key.rsplit_once(' ')?;
    Some((path.into(), size.parse().ok()?))
}

/// The grid fixed by hand kept in the song's folder `song`, if there is one
/// (where it is while the data folder moves).
pub fn load(song: &Path) -> Option<Grid> {
    let bytes = crate::store::mover::read(&song.join(song::GRID)).ok()?;
    from_text(std::str::from_utf8(&bytes).ok()?)
}

/// Keeps `grid` in the song's folder `song` (written whole, durably, where
/// it goes while the data folder moves).
pub fn save(song: &Path, grid: &Grid) -> std::io::Result<()> {
    let file = crate::store::mover::current(&song.join(song::GRID));
    durable::write_atomic(&file, to_text(grid).as_bytes())
}

/// Forgets the grid fixed by hand in the song's folder `song`.
pub fn remove(song: &Path) -> std::io::Result<()> {
    crate::store::mover::remove(&song.join(song::GRID))
}

/// What the store's thread does next.
enum Job {
    Save(PathBuf, Grid),
    Remove(PathBuf),
}

/// Keeps and forgets grids in the songs' folders, on a thread of its own:
/// in the order asked, one at a time ([`Writer`]). A failure is said with
/// [`crate::core::Action::Failed`].
pub struct GridStore {
    jobs: Writer<Job>,
}

impl GridStore {
    /// A store in the folders of `songs`, saying failures to `outbox`.
    pub fn new(songs: Songs, outbox: Outbox) -> GridStore {
        let unread = |path: &Path| format!("{} could not be read", path.display());
        let jobs = Writer::new(outbox, move |job| match job {
            Job::Save(path, grid) => {
                let folder = songs.folder(&path).ok_or_else(|| unread(&path))?;
                save(&folder, &grid).map_err(|e| format!("The grid was not saved: {e}"))
            }
            Job::Remove(path) => {
                let folder = songs.folder(&path).ok_or_else(|| unread(&path))?;
                remove(&folder).map_err(|e| format!("The fixed grid was not removed: {e}"))
            }
        });
        GridStore { jobs }
    }

    /// Keeps `grid` for the song at `path`.
    pub fn save(&self, path: PathBuf, grid: Grid) {
        self.jobs.send(Job::Save(path, grid));
    }

    /// Forgets the grid of the song at `path`.
    pub fn remove(&self, path: PathBuf) {
        self.jobs.send(Job::Remove(path));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid is kept in its song's folder: found again there, forgotten,
    /// and a version 1 file moved in is read past its key line.
    #[test]
    fn a_grid_is_kept_in_its_songs_folder() {
        let dir = jodel_testkit::TempDir::new("grids");
        let grid = Grid {
            beats: vec![0.5, 1.0, 1.5, 2.0001, 2.5],
            downbeats: vec![1],
        };
        let song = dir.join("songs/ab/cd/abcd");
        assert_eq!(load(&song), None);
        save(&song, &grid).unwrap();
        let back = load(&song).unwrap();
        assert_eq!(back.downbeats, grid.downbeats);
        assert!(back
            .beats
            .iter()
            .zip(&grid.beats)
            .all(|(a, b)| (a - b).abs() < 1e-4));
        remove(&song).unwrap();
        assert_eq!(load(&song), None);
        remove(&song).unwrap();
        assert_eq!(from_text("beats 1\ndownbeats 3\n"), None);
        let old = "jodel-grid 1\nkey Z:/a b.flac 10\nbeats 1 1\ndownbeats 0\n";
        assert_eq!(from_text(old).map(|g| g.downbeats), Some(vec![0]));
        assert_eq!(old_key(old), Some(("Z:/a b.flac".into(), 10)));
        assert_eq!(old_key(&to_text(&grid)), None, "this version has none");
    }
}
