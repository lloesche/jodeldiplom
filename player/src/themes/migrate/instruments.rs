//! The instruments the user kept in their themes before there was a
//! library (`themes/<theme>/instruments/<atom>.txt`, and `<name>.layers`),
//! taken into the instruments ([`plan`]):
//!
//! - **Plain's** becomes the user's edit of the built-in instrument of its
//!   name (`instruments/<atom>.txt`): it was read over Plain's built-in
//!   instrument, which is that one (one named like no built-in instrument,
//!   an instrument of the user's own).
//! - **Another theme's**, a built-in instrument's (`Nib`, `Brass`),
//!   becomes an instrument of the user's named after the theme (`Halloween
//!   Nib`, the theme's name capitalised; the user's edit of the built-in
//!   one where there is one of that name, `Halloween Pop`), read over what
//!   it stood on, as it sounded. The theme's `swaps.toml` in the user's
//!   themes swaps it in (`Nib = "Halloween Nib"`), unless the theme swaps
//!   it so already.
//! - **What cannot be taken** is kept apart: a file that did not read, one
//!   of a folder that is no theme, one of another theme's that is no
//!   built-in instrument's, one whose instrument's name is taken, and a
//!   theme's every file where its `swaps.toml` does not read (it could not
//!   swap it in).
//!
//! A patch is written whole, in this player's version (read past version
//! 1's theme and atom lines: [`crate::instruments::from_v1_text`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use jodel_synth::Patch;

use super::{apart, capitalised, relative, Step};
use crate::instruments::{self, Instruments, Kind};
use crate::library::Origin;
use crate::store::dirs::Data;
use crate::themes::table::{self, Mapped};
use crate::themes::{swaps, user_file, Source, Themes, PLAIN};

/// The old folder of a user's theme the instruments were kept in.
pub const OLD: &str = "instruments";

/// An old instrument's file: its theme, its name, its kind, where it is and
/// what it holds.
struct Old {
    theme: String,
    name: String,
    kind: Option<Kind>,
    file: PathBuf,
    bytes: Vec<u8>,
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
            let (name, kind) = match Kind::of_file(&file) {
                Some((name, kind)) => (name.to_owned(), Some(kind)),
                None => (file.clone(), None),
            };
            found.push(Old {
                theme: theme.clone(),
                name,
                kind,
                file: path,
                bytes,
            });
        }
    }
    found
}

/// The patch `name` had in the theme at `chain[0]` beneath the user's own
/// file there, as the instruments were read: each theme of `chain` the
/// user's old file (but the first's), then its built-in instrument (the
/// built-in theme's own swap for it; Plain's, the one named like it), each
/// read over the one beneath, from the bottom up.
fn beneath(old: &[Old], chain: &[String], name: &str) -> Option<Patch> {
    let built = Themes::built_in();
    let library = Instruments::built_in();
    let mut under = None;
    for (k, theme) in chain.iter().enumerate().rev() {
        // Its built-in instrument: a whole patch.
        let first = swaps::maps(&built, theme).mappings(name).into_iter().next();
        let instrument = match first {
            Some(m) if m.from == Mapped::Own(Source::BuiltIn) => Some(m.value),
            _ if theme == PLAIN => Some(name.to_owned()),
            _ => None,
        };
        if let Some(patch) = instrument.and_then(|i| library.patch(&i)) {
            under = Some(patch);
        }
        // The user's old file over it.
        let mine = (old.iter())
            .find(|o| k > 0 && o.theme == *theme && o.name == name && o.kind == Some(Kind::Patch));
        if let Some(text) = mine.and_then(|o| std::str::from_utf8(&o.bytes).ok()) {
            under = instruments::from_v1_text(text, under).or(under);
        }
    }
    under
}

/// The steps of taking the old instruments in the data folder `data` into
/// the instruments (none: there are none).
pub(super) fn plan(data: &Data) -> Vec<Step> {
    let old = old_files(&data.themes());
    if old.is_empty() {
        return Vec::new();
    }
    let themes = Themes::over(data.themes());
    let library = Instruments::over(data.instruments());
    let mut writes: Vec<Step> = Vec::new();
    let mut named: Vec<String> = Vec::new();
    // Each theme's user's swaps (Plain's are none), refused where they do
    // not read.
    let mut maps: BTreeMap<String, Option<toml::Table>> = BTreeMap::new();
    for o in old.iter().filter(|o| o.theme != PLAIN) {
        maps.entry(o.theme.clone()).or_insert_with(|| {
            table::user_table(&data.themes(), &o.theme, swaps::FILE)
                .map_err(|e| {
                    crate::trace::note(format_args!(
                        "migrate: {}'s old instruments are kept apart: {e}",
                        o.theme
                    ));
                })
                .ok()
        });
    }
    let mut taken = Vec::new();
    let mut mapped: BTreeMap<String, toml::Table> = BTreeMap::new();
    for o in &old {
        let mappable = o.theme == PLAIN || maps.get(&o.theme).is_some_and(Option::is_some);
        let took = mappable
            .then(|| take(&themes, &library, &old, o, &mut named))
            .flatten();
        match took {
            Some((name, bytes, map)) => {
                let kind = o.kind.unwrap_or(Kind::Patch);
                let file = data
                    .instruments()
                    .join(format!("{name}.{}", kind.extension()));
                writes.push(Step::Write(relative(data, &file), bytes));
                if map {
                    let table = (mapped.entry(o.theme.clone())).or_insert_with(|| {
                        maps.get(&o.theme).cloned().flatten().unwrap_or_default()
                    });
                    table.insert(o.name.clone(), toml::Value::String(name));
                }
            }
            None => {
                let under = [crate::store::dirs::THEMES, &o.theme, OLD];
                let at = apart(data, &under, &o.file, &mut taken);
                writes.push(Step::Write(relative(data, &at), o.bytes.clone()));
            }
        }
    }
    for (theme, table) in mapped {
        let file = user_file(&data.themes(), &theme, swaps::FILE);
        match (file, table::table_text(&table)) {
            (Some(file), Ok(text)) => {
                writes.push(Step::Write(relative(data, &file), text.into_bytes()));
            }
            // Its names were checked: it is written.
            _ => crate::trace::note(format_args!("migrate: {theme}'s swaps are not written")),
        }
    }
    writes.extend((old.iter()).map(|o| Step::Remove(relative(data, &o.file))));
    writes
}

/// What the old file `o` becomes among the instruments: its name, its
/// file's bytes, and whether its theme swaps it in anew; none if it cannot
/// be taken (kept apart). `named` holds the names this plan has given, so
/// no two are given one.
fn take(
    themes: &Themes,
    library: &Instruments,
    old: &[Old],
    o: &Old,
    named: &mut Vec<String>,
) -> Option<(String, Vec<u8>, bool)> {
    let kind = o.kind?;
    let chain = themes.chain(&o.theme);
    if chain.is_empty() {
        crate::trace::note(format_args!(
            "migrate: {} is no theme: its {} is kept apart",
            o.theme, o.name
        ));
        return None;
    }
    let built_kind = |name: &str| {
        library
            .as_built(name)
            .map(|i| crate::library::Item::kind(&i))
    };
    if o.theme != PLAIN && built_kind(&o.name).is_none() {
        crate::trace::note(format_args!(
            "migrate: {}'s {} is no built-in instrument's: it is kept apart",
            o.theme, o.name
        ));
        return None;
    }
    let text = std::str::from_utf8(&o.bytes).ok()?;
    let bytes = match kind {
        Kind::Patch => {
            let under = beneath(old, chain, &o.name);
            instruments::to_text(&instruments::from_v1_text(text, under)?).into_bytes()
        }
        Kind::Layered => {
            instruments::layers_from_text(text)?;
            o.bytes.clone()
        }
    };
    // A name no instrument of the user's has (case aside), nor one
    // planned; a built-in instrument's of its kind (its edit).
    let free = |name: &str, named: &[String]| {
        let lower = name.to_lowercase();
        crate::library::check_name(name).is_ok()
            && !named.iter().any(|n| n.to_lowercase() == lower)
            && built_kind(name).is_none_or(|k| k == kind)
            && library
                .entry(name)
                .is_none_or(|e| e.origin == Origin::BuiltIn)
            && library.clash(name).is_none_or(|n| n == name)
    };
    if o.theme == PLAIN {
        if !free(&o.name, named) {
            return None;
        }
        named.push(o.name.clone());
        return Some((o.name.clone(), bytes, false));
    }
    let base = format!("{} {}", capitalised(&o.theme), o.name);
    let name = (1..100)
        .map(|n| match n {
            1 => base.clone(),
            _ => format!("{base} {n}"),
        })
        .find(|n| free(n, named))?;
    named.push(name.clone());
    let first = swaps::maps(themes, &o.theme).mappings(&o.name);
    let map = first.first().is_none_or(|m| m.value != name);
    Some((name, bytes, map))
}
