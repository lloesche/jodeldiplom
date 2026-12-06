//! The sound library and the themes' tables of layout version 6 taken
//! into version 7's places ([`plan`]): each of the user's sounds
//! (`sounds/<name>.txt`) is an instrument of theirs (`instruments/`), each
//! theme's `sounds.toml` its `swaps.toml` (the same lines: a role was an
//! instrument swapped), and each theme's moments edited become jingles
//! ([`super::moments`]). A file whose new place holds another already is
//! kept apart, and so is a layered sound (`sounds/<name>.layers`: no
//! player reads one now).

use std::path::{Path, PathBuf};

use super::{apart, relative, Step};
use crate::store::dirs::Data;
use crate::themes::{swaps, user_file};

/// The user's sounds' old folder, in the data folder.
pub const OLD_SOUNDS: &str = "sounds";

/// A theme's old file of the sounds it played its roles on.
pub const OLD_MAP: &str = "sounds.toml";

/// The steps of taking the data folder `data`'s files of version 6 into
/// version 7's places (none: there are none): every file written, then
/// every old one removed.
pub(super) fn plan(data: &Data) -> Vec<Step> {
    let mut writes = Vec::new();
    let mut removes = Vec::new();
    let mut taken = Vec::new();
    let old = data.0.join(OLD_SOUNDS);
    for file in crate::store::mover::names(&old) {
        if durable::is_temporary(&file) {
            continue;
        }
        let from = old.join(&file);
        let to = match file.ends_with(".txt") {
            true => data.instruments().join(&file),
            false => apart(data, &[OLD_SOUNDS], &from, &mut taken),
        };
        moved(
            data,
            (&from, &to),
            &[OLD_SOUNDS],
            (&mut writes, &mut removes, &mut taken),
        );
    }
    let themes = data.themes();
    for theme in crate::store::mover::names(&themes) {
        let files =
            user_file(&themes, &theme, OLD_MAP).zip(user_file(&themes, &theme, swaps::FILE));
        if let Some((from, to)) = files {
            let under = [crate::store::dirs::THEMES, &theme];
            moved(
                data,
                (&from, &to),
                &under,
                (&mut writes, &mut removes, &mut taken),
            );
        }
    }
    let (jingles, gone) = super::moments::plan(data, &mut taken);
    writes.extend(jingles);
    removes.extend(gone);
    writes.extend(removes);
    writes
}

/// The steps of moving `from` (if it is there) to `to`: written there
/// (where `to` holds another file already, kept apart `under` the
/// unmatched folder instead), and removed.
fn moved(
    data: &Data,
    (from, to): (&Path, &Path),
    under: &[&str],
    (writes, removes, taken): (&mut Vec<Step>, &mut Vec<Step>, &mut Vec<PathBuf>),
) {
    let Ok(bytes) = crate::store::mover::read(from) else {
        return;
    };
    let there = crate::store::mover::read(to).ok();
    let at = match there {
        Some(other) if other != bytes => {
            crate::trace::note(format_args!(
                "migrate: {} is there already: {} is kept apart",
                to.display(),
                from.display()
            ));
            apart(data, under, from, taken)
        }
        _ => to.to_path_buf(),
    };
    writes.push(Step::Write(relative(data, &at), bytes));
    removes.push(Step::Remove(relative(data, from)));
}
