//! The instruments the user kept in their themes before there was a
//! library (`themes/<theme>/instruments/<atom>.txt`), taken into the
//! instruments ([`plan`]):
//!
//! - **Plain's** becomes the user's edit of the built-in instrument of its
//!   name (`instruments/<atom>.txt`): it was read over Plain's built-in
//!   instrument, which is that one (one named like no built-in instrument,
//!   an instrument of the user's own).
//! - **Another theme's**, a built-in instrument's (`Nib`),
//!   becomes an instrument of the user's named after the theme (`Halloween
//!   Nib`, the theme's name capitalised; the user's edit of the built-in
//!   one where there is one of that name, `Halloween Pop`), read over what
//!   it stood on, as it sounded. The theme's `swaps.toml` in the user's
//!   themes swaps it in (`Nib = "Halloween Nib"`), unless the theme swaps
//!   it so already.
//! - **What cannot be taken** is kept apart: a file that did not read or
//!   is no patch (a layered one's `.layers`, which no player reads now), one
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
use crate::instruments::{self, Instrument, Instruments};
use crate::store::dirs::Data;
use crate::themes::table::{self, Mapped};
use crate::themes::{swaps, user_file, Source, Themes, PLAIN};

/// The old folder of a user's theme the instruments were kept in.
pub const OLD: &str = "instruments";

/// An old instrument's file: its theme, its name (none: no patch's file),
/// where it is and what it holds.
struct Old {
    theme: String,
    name: Option<String>,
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
            let name = crate::library::of_file::<Instrument>(&file).map(str::to_owned);
            found.push(Old {
                theme: theme.clone(),
                name,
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
    let mut under = None;
    for (k, theme) in chain.iter().enumerate().rev() {
        // Its built-in instrument: a whole patch.
        let first = swaps::maps(&built, theme).mappings(name).into_iter().next();
        let instrument = match first {
            Some(m) if m.from == Mapped::Own(Source::BuiltIn) => Some(m.value),
            _ if theme == PLAIN => Some(name.to_owned()),
            _ => None,
        };
        if let Some(patch) = instrument.and_then(|i| instruments::built_in_patch(&i)) {
            under = Some(patch);
        }
        // The user's old file over it.
        let mine =
            (old.iter()).find(|o| k > 0 && o.theme == *theme && o.name.as_deref() == Some(name));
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
            Some((old_name, name, bytes, map)) => {
                let file = data.instruments().join(format!("{name}.txt"));
                writes.push(Step::Write(relative(data, &file), bytes));
                if map {
                    let table = (mapped.entry(o.theme.clone())).or_insert_with(|| {
                        maps.get(&o.theme).cloned().flatten().unwrap_or_default()
                    });
                    table.insert(old_name, toml::Value::String(name));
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

/// What the old file `o` becomes among the instruments: its old name, its
/// new one, its file's bytes, and whether its theme swaps it in anew; none
/// if it cannot be taken (kept apart). `named` holds the names this plan
/// has given, so no two are given one.
fn take(
    themes: &Themes,
    library: &Instruments,
    old: &[Old],
    o: &Old,
    named: &mut Vec<String>,
) -> Option<(String, String, Vec<u8>, bool)> {
    let Some(old_name) = o.name.clone() else {
        crate::trace::note(format_args!(
            "migrate: {}: {} is no patch: it is kept apart",
            o.theme,
            o.file.display()
        ));
        return None;
    };
    let chain = themes.chain(&o.theme);
    if chain.is_empty() {
        crate::trace::note(format_args!(
            "migrate: {} is no theme: its {old_name} is kept apart",
            o.theme
        ));
        return None;
    }
    if o.theme != PLAIN && library.as_built(&old_name).is_none() {
        crate::trace::note(format_args!(
            "migrate: {}'s {old_name} is no built-in instrument's: it is kept apart",
            o.theme
        ));
        return None;
    }
    let text = std::str::from_utf8(&o.bytes).ok()?;
    let under = beneath(old, chain, &old_name);
    let patch = instruments::from_v1_text(text, under)?;
    // A name no instrument of the user's has (case aside), nor one
    // planned; a built-in instrument's (its edit).
    let (name, map) = if o.theme == PLAIN {
        if !library.is_free(&old_name, true, named) {
            return None;
        }
        named.push(old_name.clone());
        (old_name.clone(), false)
    } else {
        let base = format!("{} {old_name}", capitalised(&o.theme));
        let name = library.free_name(&base, true, named)?;
        let first = swaps::maps(themes, &o.theme).mappings(&old_name);
        let map = first.first().is_none_or(|m| m.value != name);
        (name, map)
    };
    // Over a built-in instrument, its layer's id: the same sound, as a
    // file of it without an id reads.
    let built = library.as_built(&name);
    let bytes = Instrument::plain_over(&name, patch, built.as_ref())
        .to_text()
        .into_bytes();
    Some((old_name, name, bytes, map))
}
