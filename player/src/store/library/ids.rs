//! The user's instruments' sound ids made durable ([`IdLedger`]): every id
//! a file reads with but does not hold is written into it, once, so that
//! no id depends on a name or on the order of the list again
//! ([`crate::instruments::links`]).
//!
//! - **What is written:** an id an older file's layer takes from the
//!   built-in layer beneath it or works out from the names
//!   ([`crate::instruments::SoundId::stable`]), and another given to a
//!   sound read under an id another instrument holds
//!   ([`crate::instruments::links::Ids`]). Only the files that need it,
//!   their remarks kept ([`crate::instruments::with_ids`]); one whose ids
//!   cannot be written in so that it reads back the same is left as it is
//!   (never written whole: a partial edit of a built-in instrument stays
//!   one), and noted in the trace. A name the library refuses is passed
//!   over; the rest are written, all in one change.
//! - **Who keeps an id two files hold:** the ledger remembers, from pass to
//!   pass, which instrument holds each id, so a file that appears later
//!   under it (one copied by hand) gives way to the one that held it, even
//!   where that one changed since (a save makes its file anew): a changed
//!   file is read with the owners in place, and lets go only of the ids it
//!   no longer holds. Between two files new to it (at the start, with
//!   nothing remembered), the older keeps it (by when it was made: a copy
//!   keeps its source's modified time, never its making), then the first
//!   by name. The book applies these decisions rather than its own
//!   ([`IdLedger::ids`], [`crate::core::book::InstrumentBook::reloaded_by`]).
//! - **When:** at the start, before anything reads the library, then after
//!   each job; a file read already, unchanged since (its length, modified
//!   and made times), is not read again.

use std::collections::HashMap;
use std::path::Path;
use std::time::SystemTime;

use crate::instruments::{links, with_ids, Instrument, Instruments};
use crate::library::{Item, Library, Origin};

/// A file as the ledger last saw it: its length, when it was modified and
/// when it was made (where the system says).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: Option<SystemTime>,
    made: Option<SystemTime>,
}

impl Stamp {
    /// The user's file of the instrument `name` in `dir`, if it is there.
    fn of(dir: &Path, name: &str) -> Option<Stamp> {
        let file = dir.join(format!("{name}.{}", Instrument::EXTENSION));
        let meta = std::fs::metadata(crate::store::mover::locate(&file)).ok()?;
        Some(Stamp {
            len: meta.len(),
            modified: meta.modified().ok(),
            made: meta.created().ok(),
        })
    }
}

/// What a pass did: how many files it wrote, and the names it left as
/// they are (their ids could not be written in) or the library refused.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Pass {
    /// The files written.
    pub written: usize,
    /// The files left as they are: their rewrite would not read back.
    pub left: Vec<String>,
    /// The names the library refused.
    pub refused: Vec<String>,
}

/// The ids of the user's instruments as the last pass left them, and each
/// file as it was then.
#[derive(Debug, Default)]
pub(crate) struct IdLedger {
    ids: links::Ids,
    seen: HashMap<String, Stamp>,
    built: bool,
}

impl IdLedger {
    /// The ids as the last pass left them, each with its instrument: what
    /// the book starts from as it reads the library.
    pub(crate) fn ids(&self) -> &links::Ids {
        &self.ids
    }

    /// A pass over the user's instruments in `library`: each file new or
    /// changed since the last read, in the order they were made (then by
    /// name), its ids made apart from those the others hold and written in
    /// where it needs it, all in one change. What it did, or what failed,
    /// said.
    pub(crate) fn pass(&mut self, library: &mut Library<Instrument>) -> Result<Pass, String> {
        let items = library.items();
        if !self.built {
            for e in Instruments::built_in().list() {
                if let Some(built) = items.as_built(&e.name) {
                    self.ids.built_in(&e.name, &built);
                }
            }
            self.built = true;
        }
        let dir = library.folder();
        let now: HashMap<String, Stamp> = (items.list().into_iter())
            .filter(|e| e.origin != Origin::BuiltIn)
            .filter_map(|e| Some((e.name.clone(), Stamp::of(dir, &e.name)?)))
            .collect();
        let gone: Vec<String> = (self.seen.keys())
            .filter(|n| !now.contains_key(*n))
            .cloned()
            .collect();
        for name in gone {
            self.ids.forget(&name);
            self.seen.remove(&name);
        }
        // Changed files first (they keep what they held: the owners stay in
        // place as they are read), then the new ones, the older first.
        let mut fresh: Vec<(&String, &Stamp)> = (now.iter())
            .filter(|(n, s)| self.seen.get(*n) != Some(s))
            .collect();
        let new = |n: &String| !self.seen.contains_key(n);
        fresh.sort_by(|a, b| (new(a.0), a.1.made, a.0).cmp(&(new(b.0), b.1.made, b.0)));
        let mut pass = Pass::default();
        let mut files = Vec::new();
        for (name, _) in &fresh {
            let (built, mine) = items.split(name);
            let Some(mut kept) = mine else {
                self.ids.forget(name);
                continue;
            };
            self.ids.apart(name, &mut kept);
            self.ids.keep_only(name, &kept);
            let Some(bytes) = items.user_bytes(name) else {
                continue;
            };
            let Ok(text) = std::str::from_utf8(&bytes) else {
                continue;
            };
            match with_ids(name, text, &kept, built.as_ref()) {
                Some(written) if written == text => {}
                Some(written) => files.push(((*name).clone(), written.into_bytes())),
                None => pass.left.push((*name).clone()),
            }
        }
        let (files, refused): (Vec<_>, Vec<_>) = files
            .into_iter()
            .partition(|(name, _)| library.may_save(name));
        pass.refused = refused.into_iter().map(|(name, _)| name).collect();
        let fresh: Vec<String> = fresh.into_iter().map(|(n, _)| n.clone()).collect();
        if !files.is_empty() {
            library
                .save_texts(&files)
                .map_err(|e| format!("The instruments' ids were not written: {e}"))?;
            pass.written = files.len();
        }
        let dir = library.folder();
        for name in fresh {
            if let Some(stamp) = Stamp::of(dir, &name) {
                self.seen.insert(name, stamp);
            }
        }
        Ok(pass)
    }
}
