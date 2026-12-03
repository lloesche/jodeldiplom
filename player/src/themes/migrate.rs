//! The instruments the user kept in their themes before there was a sound
//! library (`themes/<theme>/instruments/<atom>.txt`, and `<name>.layers`),
//! taken into it once, at the start, before anything reads the library
//! ([`run`]):
//!
//! - **Plain's** becomes the user's edit of the built-in sound of its
//!   name (`sounds/<atom>.txt`), as it is: it was read over Plain's
//!   built-in instrument, which is that sound.
//! - **Another theme's** becomes a sound of the user's named after the
//!   theme (`Halloween Nib`, the theme's name capitalised; the user's edit
//!   of the built-in sound where there is one of that name, `Halloween
//!   Pop`), whole: read over what it stood on, as it sounded. The theme's
//!   `theme.toml` in the user's themes maps the role to it (`[sounds] Nib =
//!   "Halloween Nib"`), unless the theme maps it there already.
//! - **What cannot be taken** (a file that did not read, so was as if it
//!   were not there; one of a folder that is no theme; one whose sound's
//!   file is there already) is kept apart in `unmatched/themes/`.
//!
//! It is journaled: the plan (every file written, then every old one
//! removed) is written whole ([`PLAN`]) before the first step, then carried
//! out; every step can be done again, so a start that finds the plan goes
//! through it again, and only then removes it (and the old folders, once
//! empty). Every file is written whole or not at all ([`durable`]), where
//! the data folder is now ([`crate::store::mover`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use jodel_synth::Patch;
use serde::{Deserialize, Serialize};

use super::{user_file, Mapped, Themes, MANIFEST, PLAIN, SOUNDS};
use crate::sounds::{self, Kind, Sounds};
use crate::store::dirs::Data;

/// The old folder of a user's theme the instruments were kept in.
pub const OLD: &str = "instruments";

/// The plan's file, in the data folder.
pub const PLAN: &str = "sounds-plan.json";

/// A step of the plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Step {
    /// A file written with these bytes.
    Write(PathBuf, Vec<u8>),
    /// A file removed.
    Remove(PathBuf),
}

/// An old instrument's file: its theme, its name (the role), its kind,
/// where it is and what it holds.
struct Old {
    theme: String,
    name: String,
    kind: Option<Kind>,
    file: PathBuf,
    bytes: Vec<u8>,
}

/// Whether the data folder `data` has instruments kept the old way, or a
/// plan of taking them in under way.
pub fn needed(data: &Data) -> bool {
    data.0.join(PLAN).exists() || !old_files(&data.themes()).is_empty()
}

/// Takes the old instruments in the data folder `data` into the sound
/// library, if there are any (see the module). What goes amiss is noted in
/// the trace and tried again at the next start.
pub fn run(data: &Data) {
    let plan_file = data.0.join(PLAN);
    let steps = match crate::store::mover::read(&plan_file) {
        Ok(bytes) => match serde_json::from_slice::<Vec<Step>>(&bytes) {
            Ok(steps) => steps,
            Err(e) => {
                crate::trace::note(format_args!("sounds: {PLAN} does not read: {e}"));
                return;
            }
        },
        Err(_) => {
            let steps = plan(data);
            if steps.is_empty() {
                return;
            }
            let json = serde_json::to_vec_pretty(&steps).unwrap_or_default();
            let at = crate::store::mover::current(&plan_file);
            if let Err(e) = durable::write_atomic(&at, &json) {
                crate::trace::note(format_args!("sounds: {}: {e}: later", at.display()));
                return;
            }
            steps
        }
    };
    for step in &steps {
        let done = match step {
            Step::Write(file, bytes) => {
                durable::write_atomic(&crate::store::mover::current(file), bytes)
            }
            Step::Remove(file) => crate::store::mover::remove(file),
        };
        if let Err(e) = done {
            crate::trace::note(format_args!("sounds: {step:?}: {e}: later"));
            return;
        }
    }
    for theme in crate::store::mover::names(&data.themes()) {
        if let Some(dir) = user_file(&data.themes(), &theme, OLD) {
            // Only once empty: what else is there stays.
            let _ = std::fs::remove_dir(crate::store::mover::current(&dir));
            let _ = std::fs::remove_dir(&dir);
        }
    }
    if let Err(e) = crate::store::mover::remove(&plan_file) {
        crate::trace::note(format_args!("sounds: {PLAN}: {e}"));
    }
}

/// Every old instrument's file in the user's themes' folder `themes`.
fn old_files(themes: &Path) -> Vec<Old> {
    let mut found = Vec::new();
    for theme in crate::store::mover::names(themes) {
        let Some(dir) = user_file(themes, &theme, OLD) else {
            continue;
        };
        for file in crate::store::mover::names(&dir) {
            if durable::is_temporary(&file) {
                continue;
            }
            let path = dir.join(&file);
            let Ok(bytes) = crate::store::mover::read(&path) else {
                continue;
            };
            let (name, kind) = match file.rsplit_once('.') {
                Some((name, ext)) => (name, Kind::ALL.into_iter().find(|k| k.extension() == ext)),
                None => (file.as_str(), None),
            };
            found.push(Old {
                theme: theme.clone(),
                name: name.to_owned(),
                kind,
                file: path,
                bytes,
            });
        }
    }
    found
}

/// `theme` capitalised, as a sound's name starts with it.
fn capitalised(theme: &str) -> String {
    let mut chars = theme.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}

/// The patch `role` had in the theme at `chain[0]` beneath the user's own
/// file there, as the instruments were read: each theme of `chain` the
/// user's old file (but the first's), then its built-in instrument (the
/// built-in theme's own sound for it; Plain's, the sound named like it),
/// each read over the one beneath, from the bottom up.
fn beneath(old: &[Old], chain: &[String], role: &str) -> Option<Patch> {
    let built = Themes::built_in();
    let library = Sounds::built_in();
    let mut under = None;
    for (k, theme) in chain.iter().enumerate().rev() {
        // Its built-in instrument: a whole patch.
        let first = built.mappings(theme, role).into_iter().next();
        let sound = match first {
            Some(m) if m.from == Mapped::Own(super::Source::BuiltIn) => Some(m.sound),
            _ if theme == PLAIN => Some(role.to_owned()),
            _ => None,
        };
        if let Some(patch) = sound.and_then(|s| library.as_built(&s)?.patch().copied()) {
            under = Some(patch);
        }
        // The user's old file over it.
        let mine = (old.iter())
            .find(|o| k > 0 && o.theme == *theme && o.name == role && o.kind == Some(Kind::Patch));
        if let Some(text) = mine.and_then(|o| std::str::from_utf8(&o.bytes).ok()) {
            under = sounds::from_text(text, under).or(under);
        }
    }
    under
}
/// A file of the data folder `data` kept apart: where in `unmatched/`,
/// under a name nothing there has (nor is planned to).
fn apart(data: &Data, old: &Old, taken: &mut Vec<PathBuf>) -> PathBuf {
    let dir = (data.0.join(crate::store::rekey::UNMATCHED))
        .join(crate::store::dirs::THEMES)
        .join(&old.theme)
        .join(OLD);
    let file = old.file.file_name().unwrap_or_default().to_string_lossy();
    let mut at = dir.join(&*file);
    let mut n = 2;
    while crate::store::mover::locate(&at).exists() || taken.contains(&at) {
        at = dir.join(format!("{file}.{n}"));
        n += 1;
    }
    taken.push(at.clone());
    at
}

/// The steps of taking the old instruments in the data folder `data`
/// into the library (none: there are none).
fn plan(data: &Data) -> Vec<Step> {
    let old = old_files(&data.themes());
    if old.is_empty() {
        return Vec::new();
    }
    let themes = Themes::over(data.themes());
    let library = Sounds::over(data.sounds());
    let mut writes: Vec<Step> = Vec::new();
    let mut named: Vec<String> = Vec::new();
    let mut maps: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut taken = Vec::new();
    for o in &old {
        match take(&themes, &library, &old, o, &mut named) {
            Some((name, bytes, map)) => {
                let kind = o.kind.unwrap_or(Kind::Patch);
                let file = data.sounds().join(format!("{name}.{}", kind.extension()));
                writes.push(Step::Write(file, bytes));
                if map {
                    let entry = maps.entry(o.theme.clone()).or_default();
                    entry.push((o.name.clone(), name));
                }
            }
            None => writes.push(Step::Write(apart(data, o, &mut taken), o.bytes.clone())),
        }
    }
    for (theme, entries) in maps {
        let Ok((mut table, _)) = super::roles::manifest_table(&data.themes(), &theme) else {
            crate::trace::note(format_args!(
                "sounds: {theme}/{MANIFEST} does not read: its old instruments are not mapped"
            ));
            continue;
        };
        let sounds =
            (table.entry(SOUNDS)).or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let Some(sounds) = sounds.as_table_mut() else {
            continue;
        };
        for (role, sound) in entries {
            sounds.insert(role, toml::Value::String(sound));
        }
        let (Some(file), Ok(text)) = (
            user_file(&data.themes(), &theme, MANIFEST),
            toml::to_string(&table),
        ) else {
            continue;
        };
        writes.push(Step::Write(file, text.into_bytes()));
    }
    writes.extend(old.into_iter().map(|o| Step::Remove(o.file)));
    writes
}

/// What the old file `o` becomes in the library: its sound's name, its
/// file's bytes, and whether its theme maps its role to it anew; none if
/// it cannot be taken (kept apart). `named` holds the sounds' names this
/// plan has given, so no two are given one.
fn take(
    themes: &Themes,
    library: &Sounds,
    old: &[Old],
    o: &Old,
    named: &mut Vec<String>,
) -> Option<(String, Vec<u8>, bool)> {
    let kind = o.kind?;
    let chain = themes.chain(&o.theme);
    if chain.is_empty() {
        crate::trace::note(format_args!(
            "sounds: {} is no theme: its {} is kept apart",
            o.theme, o.name
        ));
        return None;
    }
    let free = |name: &str, named: &[String]| {
        let lower = name.to_lowercase();
        sounds::check_name(name).is_ok()
            && !named.iter().any(|n| n.to_lowercase() == lower)
            && library
                .entry(name)
                .is_none_or(|e| e.origin == sounds::Origin::BuiltIn)
            && library.clash(name).is_none_or(|n| n == name)
    };
    let built_kind = |name: &str| library.as_built(name).map(|s| s.kind());
    if o.theme == PLAIN {
        // As it is, over the built-in sound of its name.
        let fits = built_kind(&o.name).is_none_or(|k| k == kind);
        if !(fits && free(&o.name, named)) {
            return None;
        }
        named.push(o.name.clone());
        return Some((o.name.clone(), o.bytes.clone(), false));
    }
    let text = std::str::from_utf8(&o.bytes).ok()?;
    let bytes = match kind {
        Kind::Patch => {
            let under = beneath(old, chain, &o.name);
            sounds::to_text(&sounds::from_text(text, under)?).into_bytes()
        }
        Kind::Layered => {
            sounds::layers_from_text(text)?;
            o.bytes.clone()
        }
    };
    let base = format!("{} {}", capitalised(&o.theme), o.name);
    let name = (1..100)
        .map(|n| match n {
            1 => base.clone(),
            _ => format!("{base} {n}"),
        })
        .find(|n| built_kind(n).is_none_or(|k| k == kind) && free(n, named))?;
    named.push(name.clone());
    let mapped = themes.mappings(&o.theme, &o.name).into_iter().next();
    let map = mapped.is_none_or(|m| m.sound != name);
    Some((name, bytes, map))
}

#[cfg(test)]
mod tests;
