//! A theme's table of names to names, a TOML file of `key = "value"` lines
//! read through the theme's layers ([`Maps`]): the events' jingles
//! (`events.toml`, [`super::events`]) and the instruments' swaps
//! (`swaps.toml`, [`super::swaps`]). Key by key, the user's file stands
//! over the built-in theme's, which stands over its base's, up its chain;
//! a key none of them names is the default ([`Mapped::Default`]: the event
//! plays the jingle named like it, the instrument is not swapped).
//!
//! The user's file of a theme holds the user's own lines alone
//! ([`set`]); a name renamed in the library is renamed in every user's
//! file that names it ([`rename`]). Every file is written whole or
//! not at all ([`durable`]), where the data folder is now
//! ([`crate::store::mover`]).

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use super::{built_in_file, user_file, Source, Themes, MANIFEST};
use crate::store::names;

/// A key's value as one theme's file names it ([`Maps::mappings`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// The value: a name.
    pub value: String,
    /// Where the line is.
    pub from: Mapped,
}

/// Where a key's line is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mapped {
    /// In the theme's own file: the user's or the built-in one.
    Own(Source),
    /// In a base's (`theme`), up the theme's chain.
    Base {
        /// The base.
        theme: String,
        /// Its user's or its built-in file.
        source: Source,
    },
    /// No theme names it: the default.
    Default,
}

/// A key of a theme's table resolved ([`Maps::resolve`]): the value it
/// takes and where its line is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The key.
    pub key: String,
    /// Its value.
    pub value: String,
    /// Where the line naming it is.
    pub from: Mapped,
    /// Whether there is what it names (none of its lines' is: the first
    /// is said, and nothing is taken).
    pub found: bool,
    /// The lines that stood over it and were passed over: there is none of
    /// what they name.
    pub passed: Vec<Mapping>,
}

impl Resolved {
    /// Whether the user's file of its theme names it (the line standing,
    /// or one passed over): what a set-back takes away.
    pub fn user_mapped(&self) -> bool {
        let mine = Mapped::Own(Source::User);
        self.from == mine || self.passed.iter().any(|m| m.from == mine)
    }
}

/// The lines in `bytes` (a theme's file `file`): each key and its value, in
/// the file's order; one that is not a name, and a file that does not
/// read, noted in the trace and passed over.
fn parse(theme: &str, file: &str, bytes: &[u8]) -> Vec<(String, String)> {
    let table = std::str::from_utf8(bytes)
        .map_err(|e| e.to_string())
        .and_then(|t| toml::from_str::<toml::Table>(t).map_err(|e| e.to_string()));
    let table = table.unwrap_or_else(|e| {
        crate::trace::note(format_args!("themes: {theme}/{file} does not read: {e}"));
        toml::Table::new()
    });
    (table.into_iter())
        .filter_map(|(key, value)| match value.as_str() {
            Some(v) if names::check(&key).is_ok() && names::check(v).is_ok() => {
                Some((key, v.to_owned()))
            }
            _ => {
                crate::trace::note(format_args!(
                    "themes: {theme}/{file}: {key} does not name a name: passed over"
                ));
                None
            }
        })
        .collect()
}

/// One file's lines: each key and its value, in the file's order.
type Lines = Vec<(String, String)>;

/// A theme's table as its layers have it: each layer's file (the one that
/// stands first first) read once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maps {
    /// The theme.
    theme: String,
    /// Each file: its theme, where it is, its lines.
    files: Vec<(String, Source, Lines)>,
}

impl Maps {
    /// `theme`'s table `file` in `themes`.
    pub fn of(themes: &Themes, theme: &str, file: &str) -> Maps {
        let files = (themes.layers(theme, file).into_iter())
            .map(|l| {
                let lines = parse(&l.theme, file, &l.bytes);
                (l.theme, l.source, lines)
            })
            .collect();
        Maps {
            theme: theme.to_owned(),
            files,
        }
    }

    /// The theme it is of.
    pub fn theme(&self) -> &str {
        &self.theme
    }

    /// Every line naming `key`, the one that stands first first; last the
    /// default ([`Mapped::Default`], its value `key` itself).
    pub fn mappings(&self, key: &str) -> Vec<Mapping> {
        let mut found: Vec<Mapping> = (self.files.iter())
            .filter_map(|(theme, source, lines)| {
                let (_, value) = lines.iter().find(|(k, _)| k == key)?;
                let from = if *theme == self.theme {
                    Mapped::Own(*source)
                } else {
                    Mapped::Base {
                        theme: theme.clone(),
                        source: *source,
                    }
                };
                Some(Mapping {
                    value: value.clone(),
                    from,
                })
            })
            .collect();
        found.push(Mapping {
            value: key.to_owned(),
            from: Mapped::Default,
        });
        found
    }

    /// `key` resolved: the first of its lines whose value `there` says
    /// there is (the default last: `key` itself), the lines before it
    /// passed over (each noted in the trace); none's there, the first.
    pub fn resolve(&self, key: &str, there: impl Fn(&str) -> bool) -> Resolved {
        let mut mappings = self.mappings(key);
        let found = mappings.iter().position(|m| there(&m.value));
        let k = found.unwrap_or(0);
        for passed in &mappings[..k] {
            crate::trace::note(format_args!(
                "themes: {} names {key} {}, which there is none of: passed over",
                self.theme, passed.value
            ));
        }
        let taken = mappings.remove(k);
        mappings.truncate(k);
        Resolved {
            key: key.to_owned(),
            value: taken.value,
            from: taken.from,
            found: found.is_some(),
            passed: mappings,
        }
    }

    /// Whether a line of any of its layers maps a key to `value`.
    pub fn maps_to(&self, value: &str) -> bool {
        (self.files.iter()).any(|(_, _, lines)| lines.iter().any(|(_, v)| v == value))
    }

    /// Every key named, each once, in order.
    pub fn keys(&self) -> BTreeSet<String> {
        (self.files.iter())
            .flat_map(|(_, _, lines)| lines.iter().map(|(k, _)| k.clone()))
            .collect()
    }

    /// Every value named, each once, in order.
    pub fn values(&self) -> BTreeSet<String> {
        (self.files.iter())
            .flat_map(|(_, _, lines)| lines.iter().map(|(_, v)| v.clone()))
            .collect()
    }
}

/// The user's lines of `theme`'s `file` in the user's themes' folder
/// `user`, as a table (none there: an empty one); refused if the file does
/// not read (it is left as it is).
pub(crate) fn user_table(user: &Path, theme: &str, file: &str) -> io::Result<toml::Table> {
    let path = user_file(user, theme, file)
        .ok_or_else(|| io::Error::other(format!("{theme:?} cannot be a theme's name")))?;
    match crate::store::mover::read(&path) {
        Ok(bytes) => {
            let text = std::str::from_utf8(&bytes).map_err(io::Error::other)?;
            toml::from_str(text).map_err(|e| {
                io::Error::other(format!("{theme}/{file} does not read ({e}): left as it is"))
            })
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(toml::Table::new()),
        Err(e) => Err(e),
    }
}

/// The text of a theme's file holding the lines `table`.
pub(crate) fn table_text(table: &toml::Table) -> io::Result<String> {
    toml::to_string(table).map_err(io::Error::other)
}

/// Writes `table` as the user's lines of `theme`'s `file`, whole or not at
/// all; an empty one removes the user's file.
fn write_table(user: &Path, theme: &str, file: &str, table: &toml::Table) -> io::Result<()> {
    let path = user_file(user, theme, file)
        .ok_or_else(|| io::Error::other(format!("{theme:?} cannot be a theme's name")))?;
    if table.is_empty() {
        return crate::store::mover::remove(&path);
    }
    let at = crate::store::mover::current(&path);
    durable::write_atomic(&at, table_text(table)?.as_bytes())
}

/// Names `key` `value` in the user's file `file` of `theme` in the user's
/// themes' folder `user`; `None` takes the user's line away (the one
/// beneath stands: the built-in theme's, a base's, or the default). A
/// value there is none of may be named: it is passed over until there is
/// one.
pub fn set(user: &Path, theme: &str, file: &str, key: &str, value: Option<&str>) -> io::Result<()> {
    let name = |n: &str| {
        names::check(n).map_err(|why| io::Error::other(format!("{n:?} cannot be a name: {why}")))
    };
    name(key)?;
    if let Some(v) = value {
        name(v)?;
    }
    let mine =
        user_file(user, theme, MANIFEST).is_some_and(|f| crate::store::mover::read(&f).is_ok());
    if !mine && built_in_file(theme, MANIFEST).is_none() {
        return Err(io::Error::other(format!("there is no theme {theme}")));
    }
    let mut table = user_table(user, theme, file)?;
    match value {
        Some(v) => {
            table.insert(key.to_owned(), toml::Value::String(v.to_owned()));
        }
        None => {
            table.remove(key);
        }
    }
    write_table(user, theme, file, &table)
}

/// What names an item in a table: its values alone (an event's jingle),
/// or its keys too (an instrument swapped, or swapped in).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Names {
    /// The values.
    Values,
    /// The keys and the values.
    KeysAndValues,
}

/// Every value `from` (and, as `names` says, every key) in the user's
/// files `file` of the user's themes in `user` made `to` (the item
/// renamed), each line where it was, each theme's file whole or not at
/// all. A theme whose file does not read or cannot be written is noted and
/// let be; they are given at the end (each theme's name).
pub fn rename(
    user: &Path,
    file: &str,
    (from, to): (&str, &str),
    names: Names,
) -> Result<(), Vec<String>> {
    let mut failed = Vec::new();
    for theme in crate::store::mover::names(user) {
        let Some(path) = user_file(user, &theme, file) else {
            continue;
        };
        if crate::store::mover::read(&path).is_err() {
            continue;
        }
        let done = user_table(user, &theme, file).and_then(|old| {
            // A key moved onto one the file has already: refused, never
            // one line written over the other.
            let keys = names == Names::KeysAndValues;
            if keys && old.contains_key(from) && old.contains_key(to) {
                return Err(io::Error::other(format!("it has a line of {to} already")));
            }
            let mut changed = false;
            let mut table = toml::Table::new();
            for (key, mut value) in old {
                let key = match key == from && keys {
                    true => {
                        changed = true;
                        to.to_owned()
                    }
                    false => key,
                };
                if value.as_str() == Some(from) {
                    value = toml::Value::String(to.to_owned());
                    changed = true;
                }
                table.insert(key, value);
            }
            if changed {
                write_table(user, &theme, file, &table)?;
            }
            Ok(())
        });
        if let Err(e) = done {
            crate::trace::note(format_args!("themes: {theme}/{file}: {e}"));
            failed.push(theme);
        }
    }
    match failed.is_empty() {
        true => Ok(()),
        false => Err(failed),
    }
}
