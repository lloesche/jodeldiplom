//! What a test needs of this machine: a GPU, the player's models and the
//! songs the player has prepared. Where one is missing the test skips,
//! with a note, unless a variable asks for it:
//!
//! - `JODEL_REQUIRE_GPU=1`: no usable GPU is a failure ([`no_gpu`]; `make
//!   test` sets it, the player needs a GPU);
//! - `JODEL_REQUIRE_MODELS=1`: no model and no song is a failure
//!   ([`missing`]; for a run that must cover everything, `make test` leaves
//!   it unset: not every machine has every model).
//!
//! A skip is also written as a line to the file `JODEL_SKIPS` names, where
//! it is set: cargo shows no passing test's notes, so `make test` names
//! that file and lists it after the run (the test, and what it wanted).
//!
//! The models and the songs are the player's data folder's: the folder
//! `JODEL_DATA` names ([`data_folder`]). `make test` asks the player for it
//! (`jodeldiplom --data-folder`: its settings' choice, else the system's
//! place), so the tests read what the player's setup fetched and what it
//! made of the songs it played. A test only reads there: whatever it
//! changes, it changes in a copy in a temporary folder.

use std::fmt::Display;
use std::path::{Path, PathBuf};

/// Whether the variable `name` is `1`.
fn asked(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// A test finds no usable GPU (`why`): it fails where `JODEL_REQUIRE_GPU=1`
/// asks for one, else it notes the skip (the caller returns).
pub fn no_gpu(why: impl Display) {
    assert!(
        !asked("JODEL_REQUIRE_GPU"),
        "no usable GPU ({why}), and JODEL_REQUIRE_GPU=1 asks for one"
    );
    eprintln!("no usable GPU ({why}): skipped");
    skipped(&format!("no usable GPU ({why})"));
}

/// A test finds no `what` (a model, a song): it fails where
/// `JODEL_REQUIRE_MODELS=1` asks for every one, else it notes the skip (the
/// caller returns). `how` says how the player comes by it.
pub fn missing(what: impl Display, how: &str) {
    assert!(
        !asked("JODEL_REQUIRE_MODELS"),
        "{what} is missing, and JODEL_REQUIRE_MODELS=1 asks for it: {how}"
    );
    eprintln!("{what} is missing: skipped ({how})");
    skipped(&format!("{what} is missing"));
}

/// A skip's line in the file `JODEL_SKIPS` names, where it is set: the
/// test's program (its name without cargo's hash) and the test (its
/// thread's name: libtest runs each test on a thread of its name), then
/// `what` it wanted. Nothing where the file cannot be written (the note
/// stands).
#[expect(
    clippy::disallowed_methods,
    reason = "a scratch list every test process appends a line to, read once by make test; \
              not data to keep"
)]
fn skipped(what: &str) {
    use std::io::Write;
    let Some(file) = var("JODEL_SKIPS") else {
        return;
    };
    let program = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .map(|stem| match stem.rsplit_once('-') {
            Some((name, hash)) if hash.chars().all(|c| c.is_ascii_hexdigit()) => name.to_owned(),
            _ => stem,
        })
        .unwrap_or_default();
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("?");
    let line = format!("{program} {test}: {}\n", what.replace('\n', " "));
    // One write of the whole line, appended: lines from tests running at
    // once do not mix.
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
        .and_then(|mut f| f.write_all(line.as_bytes()));
}

/// How the player comes by its models.
const SETUP: &str = "the player's setup fetches every model into its data folder's \
                     `models` (start the player once)";

/// The player's data folder: the folder `JODEL_DATA` names, where it is
/// set (`make test` sets it).
pub fn data_folder() -> Option<PathBuf> {
    var("JODEL_DATA")
}

/// How a test comes by the data folder.
pub const DATA: &str = "make test asks the player for it (jodeldiplom --data-folder)";

/// The variable `name`'s path, where it is set.
fn var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The model `file` (a file or a folder, as the player's setup names it in
/// the data folder's `models`): where the variable `var` names it, else
/// the data folder's. `None` (or a failure: [`missing`]) where it is not
/// there.
pub fn model(var: &str, file: &str) -> Option<PathBuf> {
    match self::var(var) {
        Some(path) if path.exists() => Some(path),
        Some(path) => {
            missing(format!("the model {} ({var})", path.display()), SETUP);
            None
        }
        None => model_in(&models(var)?, file),
    }
}

/// The models' folder: the one the variable `var` names, else the data
/// folder's (every model the player's setup fetched is in it). `None` (or
/// a failure: [`missing`]) where neither is set.
pub fn models(var: &str) -> Option<PathBuf> {
    let dir = self::var(var).or_else(|| data_folder().map(|d| d.join("models")));
    if dir.is_none() {
        missing(
            format!("the models' folder (neither {var} nor JODEL_DATA is set)"),
            SETUP,
        );
    }
    dir
}

/// The model `file` in the models' folder `dir`; `None` (or a failure:
/// [`missing`]) where it is not there.
pub fn model_in(dir: &Path, file: &str) -> Option<PathBuf> {
    let path = dir.join(file);
    if path.exists() {
        return Some(path);
    }
    missing(format!("the model {}", path.display()), SETUP);
    None
}

/// How deep a song's folder lies under the data folder's `songs`: a folder
/// for the key's first two hex digits, one for the next two, then the
/// song's own.
const SONG_DEPTH: usize = 3;

/// A song's folder in the data folder (the player's `songs/ab/cd/<key>`):
/// the one the variable `var` names, else the first (in the order of their
/// names) for which `has` holds, `what` it says it needs. `None` (or a
/// failure: [`missing`]) where there is none.
pub fn song(var: &str, what: &str, has: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    if let Some(folder) = self::var(var) {
        return Some(folder);
    }
    let how = "the player makes a song's analyses, lyrics, story and scenes as it \
               prepares the song (queue it, its models set up)";
    let Some(data) = data_folder() else {
        missing(
            format!("a song with {what} (neither {var} nor JODEL_DATA is set)"),
            how,
        );
        return None;
    };
    let songs = data.join("songs");
    let found = first_at(&songs, SONG_DEPTH, &has);
    if found.is_none() {
        missing(
            format!("a song with {what} in {} ({var})", songs.display()),
            how,
        );
    }
    found
}

/// The first folder `depth` folders below `dir` (in the order of their
/// names, one level at a time) for which `has` holds.
fn first_at(dir: &Path, depth: usize, has: &impl Fn(&Path) -> bool) -> Option<PathBuf> {
    if depth == 0 {
        return has(dir).then(|| dir.to_path_buf());
    }
    let mut under: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    under.sort();
    under.into_iter().find_map(|d| first_at(&d, depth - 1, has))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first song's folder by name that has what is asked for, three
    /// folders down; none where none has it.
    #[test]
    fn the_first_song_with_what_is_needed_is_found() {
        let dir = crate::TempDir::new("needs");
        for key in ["ab/cd/abcd1", "ab/ce/abce1", "01/02/01021"] {
            std::fs::create_dir_all(dir.join(key)).unwrap();
        }
        std::fs::create_dir_all(dir.join("ab/cd/abcd1/scenes")).unwrap();
        std::fs::create_dir_all(dir.join("ab/ce/abce1/scenes")).unwrap();
        let scenes = |f: &Path| f.join("scenes").is_dir();
        assert_eq!(first_at(&dir, 3, &scenes), Some(dir.join("ab/cd/abcd1")));
        let none = |f: &Path| f.join("story").is_dir();
        assert_eq!(first_at(&dir, 3, &none), None);
        assert_eq!(first_at(&dir.join("gone"), 3, &scenes), None);
    }
}
