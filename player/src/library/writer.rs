//! A library's user's folder written ([`Library`]): each change whole or
//! not at all, through one journal ([`journal`]: every file of it written
//! or removed durably, every write before every removal, a crash finished
//! at the next start), where the data folder is now
//! ([`crate::store::mover`]), the folder listed again after it.

use std::io;
use std::path::{Path, PathBuf};

use super::{check_name, journal, Collection, Item, LibraryError, Origin};

/// A library with its user's folder, written.
#[derive(Debug)]
pub struct Library<T: Item> {
    /// The user's folder.
    dir: PathBuf,
    /// The library as last read.
    items: Collection<T>,
}

/// `name` checked, as the library refuses it.
fn checked(name: &str) -> Result<(), LibraryError> {
    check_name(name).map_err(|why| LibraryError::Name(name.to_owned(), why))
}

impl<T: Item> Library<T> {
    /// The library over the user's items in the folder `dir` (a change a
    /// crash cut short there is finished at the start, before anything
    /// reads the folder: [`super::recover`]).
    pub fn open(dir: impl Into<PathBuf>) -> Library<T> {
        let dir = dir.into();
        Library {
            items: Collection::over(&dir),
            dir,
        }
    }

    /// The library as it is now.
    pub fn items(&self) -> &Collection<T> {
        &self.items
    }

    /// The user's folder.
    pub fn folder(&self) -> &Path {
        &self.dir
    }

    /// The name of the user's file of `name`.
    pub(super) fn file_name(name: &str) -> String {
        format!("{name}.{}", T::EXTENSION)
    }

    /// Where the user's file of `name` is (there or not).
    fn file(&self, name: &str) -> PathBuf {
        self.dir.join(Self::file_name(name))
    }

    /// The steps that make the user's file of `name` hold `bytes` (none:
    /// gone). A file there that cannot be read refuses the change
    /// ([`journal::Step::of`]).
    fn steps(&self, name: &str, bytes: Option<&[u8]>) -> io::Result<Vec<journal::Step>> {
        let new = bytes.map(<[u8]>::to_vec);
        let step = journal::Step::of(&self.dir, Self::file_name(name), new)?;
        Ok(step.into_iter().collect())
    }

    /// `steps` made, all or none ([`journal::run`]), the folder listed
    /// again.
    fn run(&mut self, steps: Vec<journal::Step>) -> Result<(), LibraryError> {
        let done = journal::run(&self.dir, steps);
        self.items.scan();
        Ok(done?)
    }

    /// Removes the user's file of `name`.
    fn remove(&mut self, name: &str) -> Result<(), LibraryError> {
        let steps = self.steps(name, None)?;
        self.run(steps)
    }

    /// Whether an item may be kept as the item `name` ([`Library::save`]):
    /// a name a file can have, not another item's but for case.
    fn check_save(&self, name: &str) -> Result<(), LibraryError> {
        checked(name)?;
        let other = self.items.clash(name).filter(|n| n != name);
        if let Some(there) = other.or_else(|| self.items.user_clash(name)) {
            return Err(LibraryError::Taken(there));
        }
        Ok(())
    }

    /// Whether an item may be kept under `name` ([`Library::save`] refuses
    /// what this refuses).
    pub fn may_save(&self, name: &str) -> bool {
        self.check_save(name).is_ok()
    }

    /// Keeps `item` as the item `name`: an edit of the built-in one of that
    /// name, or the user's own (new, or kept again). A name that is another
    /// item's but for case is refused.
    pub fn save(&mut self, name: &str, item: &T) -> Result<(), LibraryError> {
        self.save_text(name, item.to_text().as_bytes())
    }

    /// The same, the item written as `bytes` (its file as it was, changed
    /// where it changed: its remarks kept), which must read as it.
    pub fn save_text(&mut self, name: &str, bytes: &[u8]) -> Result<(), LibraryError> {
        self.save_texts(&[(name.to_owned(), bytes.to_vec())])
    }

    /// Keeps each of `items` as the item of its name ([`Library::save`]),
    /// all of them or none, through one journal: a sync of copied sounds
    /// that writes several instruments in one change ([`Library::save_texts`]).
    pub fn save_all(&mut self, items: &[(String, T)]) -> Result<(), LibraryError> {
        let texts: Vec<(String, Vec<u8>)> = (items.iter())
            .map(|(name, item)| (name.clone(), item.to_text().into_bytes()))
            .collect();
        self.save_texts(&texts)
    }

    /// Each of `files` (an item's name and its file's bytes, which must
    /// read as it) kept, all of them or none, through one journal. A name
    /// that is another item's but for case refuses the whole change,
    /// nothing written; a name given twice is written once, the last.
    pub fn save_texts(&mut self, files: &[(String, Vec<u8>)]) -> Result<(), LibraryError> {
        let mut by_name: std::collections::BTreeMap<&str, &[u8]> = Default::default();
        for (name, bytes) in files {
            self.check_save(name)?;
            by_name.insert(name, bytes);
        }
        let mut steps = Vec::new();
        for (name, bytes) in by_name {
            steps.extend(self.steps(name, Some(bytes))?);
        }
        self.run(steps)
    }

    /// Keeps `item` as a new item of the user's named `name`: refused if an
    /// item has that name (case aside) already.
    pub fn save_as(&mut self, name: &str, item: &T) -> Result<(), LibraryError> {
        self.items.check_new(name)?;
        let steps = self.steps(name, Some(item.to_text().as_bytes()))?;
        self.run(steps)
    }

    /// The built-in item `name` as built again: the user's file of it gone
    /// (none there is no failure). The user's own has nothing to be set
    /// back to.
    pub fn revert(&mut self, name: &str) -> Result<(), LibraryError> {
        match self.items.entry(name).map(|e| e.origin) {
            None => Err(LibraryError::Missing(name.to_owned())),
            Some(Origin::Own) => Err(LibraryError::Own(name.to_owned())),
            Some(Origin::BuiltIn | Origin::Edited) => self.remove(name),
        }
    }

    /// Deletes the user's own item `name` (a built-in one can only be set
    /// back as built).
    pub fn delete(&mut self, name: &str) -> Result<(), LibraryError> {
        match self.items.entry(name).map(|e| e.origin) {
            None => Err(LibraryError::Missing(name.to_owned())),
            Some(Origin::BuiltIn | Origin::Edited) => Err(LibraryError::BuiltIn(name.to_owned())),
            Some(Origin::Own) => self.remove(name),
        }
    }

    /// Renames the user's own item `from` to `to` (a name no other item
    /// has, case aside), `between` done once the new name is there and
    /// before the old one goes (the themes' tables moved to it), so a crash
    /// anywhere leaves an item under every name a theme names; one that
    /// fails keeps the old name. A rename in case alone renames its file in
    /// place, what the rename keeps ([`Item::renamed`]: a jingle's seed)
    /// written into it first (under its old name it reads as it did), so
    /// the file is never under its new name without it; `between` after
    /// it: a crash between the two leaves the themes naming the old
    /// spelling, which is then none (as if it were not named, until named
    /// again).
    pub fn rename(
        &mut self,
        from: &str,
        to: &str,
        between: impl FnOnce() -> Result<(), LibraryError>,
    ) -> Result<(), LibraryError> {
        self.items.check_rename(from, to)?;
        if from == to {
            return Ok(());
        }
        let Some(bytes) = self.items.user_bytes(from) else {
            return Err(LibraryError::Missing(from.to_owned()));
        };
        // Its bytes as they are (its remarks kept), but for what it keeps
        // through a rename.
        let renamed = T::renamed(&bytes, from, to);
        if from.to_lowercase() == to.to_lowercase() {
            let old = crate::store::mover::locate(&self.file(from));
            let new = old.with_file_name(Self::file_name(to));
            let done = match renamed == bytes {
                true => Ok(()),
                false => durable::write_atomic(&old, &renamed),
            };
            let done = done.and_then(|()| durable::rename_durable(&old, &new));
            self.items.scan();
            done?;
            return between();
        }
        let new = crate::store::mover::current(&self.file(to));
        let done = durable::write_atomic(&new, &renamed);
        self.items.scan();
        done?;
        between()?;
        self.remove(from)
    }
}
