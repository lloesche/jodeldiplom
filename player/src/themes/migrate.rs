//! The user's data kept in an older layout taken into this one, once, at
//! the start, before anything reads or writes the libraries ([`run`]):
//!
//! - **The sound library and the themes' moments** (layout version 6,
//!   [`layout`]): the user's sounds (`sounds/`) become their instruments
//!   (`instruments/`), each theme's `sounds.toml` its `swaps.toml`, and
//!   each theme's moments edited (`themes/<theme>/moments/`) the user's
//!   jingles (`jingles/`), mapped to the events that played them.
//! - **The themes' instruments** kept before there was a library (version
//!   5, [`instruments`]): taken into the instruments, a theme's own one
//!   swapped in.
//!
//! What cannot be taken is kept apart in `unmatched/themes/` (or
//! `unmatched/<folder>/`): a file that did not read (so was as if it were
//! not there), one of a folder that is no theme, one whose name is taken.
//!
//! Each step is journaled: its plan (every file written, then every old
//! one removed, each by its path in the data folder, which may move) is
//! written whole ([`Step`], a plan file each) before the first step, then
//! carried out; every step can be done again, so a start that finds a plan
//! goes through it again, and only then removes it (and the old folders,
//! once empty). A plan an older player left (`sounds-plan.json`, its
//! paths the old layout's) is gone through first, the layout's taken over
//! after it. Until all is through, the libraries are not written ([`run`]
//! says whether they are). Every file is written whole or not at all
//! ([`durable`]), where the data folder is now ([`crate::store::mover`]).

mod instruments;
mod layout;
mod moments;

pub use instruments::OLD;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::store::dirs::Data;

/// Where files that cannot be taken over are kept apart, in the data folder.
const UNMATCHED: &str = "unmatched";

/// The plan an older player left of taking the themes' instruments into
/// the sound library (its paths the old layout's): carried out, never
/// made anew.
pub const LEGACY_PLAN: &str = "sounds-plan.json";

/// The plan of taking the sound library and the moments into this layout.
pub const LAYOUT_PLAN: &str = "layout-plan.json";

/// The plan of taking the themes' old instruments into the instruments.
pub const INSTRUMENTS_PLAN: &str = "instruments-plan.json";

/// A step of a plan, each file by its path in the data folder (`/`
/// between its names).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Step {
    /// A file written with these bytes.
    Write(String, Vec<u8>),
    /// A file removed.
    Remove(String),
}

/// `file`'s path in the data folder `data`, `/` between its names.
fn relative(data: &Data, file: &Path) -> String {
    let rel = file.strip_prefix(&data.0).unwrap_or(file);
    let names: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    names.join("/")
}

/// The file at `rel` (as [`relative`] has it) in the data folder `data`.
fn absolute(data: &Data, rel: &str) -> PathBuf {
    let mut file = data.0.clone();
    file.extend(rel.split('/'));
    file
}

/// A file of the data folder `data` kept apart: where in `unmatched/`
/// (`under` it: `themes/<theme>/moments`), under a name nothing there has
/// (nor is planned to: `taken`).
fn apart(data: &Data, under: &[&str], file: &Path, taken: &mut Vec<PathBuf>) -> PathBuf {
    let mut dir = data.0.join(UNMATCHED);
    dir.extend(under);
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    let mut at = dir.join(&*name);
    let mut n = 2;
    while crate::store::mover::locate(&at).exists() || taken.contains(&at) {
        at = dir.join(format!("{name}.{n}"));
        n += 1;
    }
    taken.push(at.clone());
    at
}

/// `theme` capitalised, as a name of the user's made for it starts with
/// it (`Halloween Nib`).
fn capitalised(theme: &str) -> String {
    let mut chars = theme.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}

/// Takes the user's data kept in an older layout in the data folder `data`
/// into this one, if there is any (see the module): whether it is all
/// through (or there was nothing to take). What goes amiss is noted in the
/// trace and tried again at the next start; until then the libraries must
/// not be written (a plan would be carried out again over them).
pub fn run(data: &Data) -> bool {
    carry_out(data, LEGACY_PLAN, Vec::new)
        && carry_out(data, LAYOUT_PLAN, || layout::plan(data))
        && carry_out(data, INSTRUMENTS_PLAN, || instruments::plan(data))
}

/// The plan in the data folder `data`'s file `name` carried out (one there
/// already: again; else the one `plan` makes, written first, if it has
/// steps), the plan then removed and the old folders with it once empty:
/// whether it is through.
fn carry_out(data: &Data, name: &str, plan: impl FnOnce() -> Vec<Step>) -> bool {
    let plan_file = data.0.join(name);
    let steps = match crate::store::mover::read(&plan_file) {
        Ok(bytes) => match serde_json::from_slice::<Vec<Step>>(&bytes) {
            Ok(steps) => steps,
            Err(e) => {
                crate::trace::note(format_args!("migrate: {name} does not read: {e}"));
                return false;
            }
        },
        Err(_) => {
            let steps = plan();
            if steps.is_empty() {
                return true;
            }
            let json = match serde_json::to_vec_pretty(&steps) {
                Ok(json) => json,
                Err(e) => {
                    crate::trace::note(format_args!("migrate: {name} is not written: {e}"));
                    return false;
                }
            };
            let at = crate::store::mover::current(&plan_file);
            if let Err(e) = durable::write_atomic(&at, &json) {
                crate::trace::note(format_args!("migrate: {}: {e}: later", at.display()));
                return false;
            }
            steps
        }
    };
    for step in &steps {
        let done = match step {
            Step::Write(file, bytes) => {
                let at = crate::store::mover::current(&absolute(data, file));
                durable::write_atomic(&at, bytes)
            }
            Step::Remove(file) => crate::store::mover::remove(&absolute(data, file)),
        };
        if let Err(e) = done {
            crate::trace::note(format_args!("migrate: {step:?}: {e}: later"));
            return false;
        }
    }
    let mut emptied: Vec<PathBuf> = (steps.iter())
        .filter_map(|s| match s {
            Step::Remove(file) => absolute(data, file).parent().map(Path::to_path_buf),
            Step::Write(..) => None,
        })
        .collect();
    emptied.sort();
    emptied.dedup();
    for dir in emptied {
        // Only once empty: what else is there stays.
        let _ = std::fs::remove_dir(crate::store::mover::current(&dir));
        let _ = std::fs::remove_dir(&dir);
    }
    if let Err(e) = crate::store::mover::remove(&plan_file) {
        crate::trace::note(format_args!("migrate: {name}: {e}"));
        return false;
    }
    true
}

#[cfg(test)]
mod tests;
