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

    /// The name of the user's file of kind `kind` for `name`.
    pub(super) fn file_name(name: &str, kind: T::Kind) -> String {
        format!("{name}.{}", T::extension(kind))
    }

    /// Where the user's file of kind `kind` for `name` is (there or not).
    fn file(&self, name: &str, kind: T::Kind) -> PathBuf {
        self.dir.join(Self::file_name(name, kind))
    }

    /// The steps that make the user's files of `name` hold `file` (a kind
    /// and its bytes; none: no file of it), its files of every other kind
    /// gone. A file there that cannot be read refuses the change
    /// ([`journal::Step::of`]).
    fn steps(&self, name: &str, file: Option<(T::Kind, &[u8])>) -> io::Result<Vec<journal::Step>> {
        let mut steps = Vec::new();
        for k in T::kinds() {
            let new = file.filter(|(kind, _)| kind == k).map(|(_, b)| b.to_vec());
            steps.extend(journal::Step::of(
                &self.dir,
                Self::file_name(name, *k),
                new,
            )?);
        }
        Ok(steps)
    }

    /// The steps that write `item` as the user's file of `name` (its files
    /// of other kinds gone).
    fn write_steps(&self, name: &str, item: &T) -> io::Result<Vec<journal::Step>> {
        self.steps(name, Some((item.kind(), item.to_text().as_bytes())))
    }

    /// `steps` made, all or none ([`journal::run`]), the folder listed
    /// again.
    fn run(&mut self, steps: Vec<journal::Step>) -> Result<(), LibraryError> {
        let done = journal::run(&self.dir, steps);
        self.items.scan();
        Ok(done?)
    }

    /// Removes the user's files of `name`, of every kind.
    fn remove(&mut self, name: &str) -> Result<(), LibraryError> {
        let steps = self.steps(name, None)?;
        self.run(steps)
    }

    /// Whether `item` may be kept as the item `name` ([`Library::save`]): a
    /// name a file can have, of the built-in item's kind if there is one,
    /// not another item's but for case, and whole ([`Item::whole`]).
    fn check_save(&self, name: &str, item: &T) -> Result<(), LibraryError> {
        checked(name)?;
        if T::built_in()
            .file(name)
            .is_some_and(|(kind, _)| kind != item.kind())
        {
            return Err(LibraryError::Kind(name.to_owned()));
        }
        let other = self.items.clash(name).filter(|n| n != name);
        if let Some(there) = other.or_else(|| self.items.user_clash(name)) {
            return Err(LibraryError::Taken(there));
        }
        if !item.whole() {
            return Err(LibraryError::Empty(name.to_owned()));
        }
        Ok(())
    }

    /// Keeps `item` as the item `name`: an edit of the built-in one of that
    /// name (of its kind), or the user's own (new, or kept again). A name
    /// that is another item's but for case is refused.
    pub fn save(&mut self, name: &str, item: &T) -> Result<(), LibraryError> {
        self.save_text(name, item, item.to_text().as_bytes())
    }

    /// The same, `item` written as `bytes` (its file as it was, changed
    /// where it changed: its remarks kept), which must read as `item`.
    pub fn save_text(&mut self, name: &str, item: &T, bytes: &[u8]) -> Result<(), LibraryError> {
        self.check_save(name, item)?;
        let steps = self.steps(name, Some((item.kind(), bytes)))?;
        self.run(steps)
    }

    /// Keeps `item` as a new item of the user's named `name`: refused if an
    /// item has that name (case aside) already.
    pub fn save_as(&mut self, name: &str, item: &T) -> Result<(), LibraryError> {
        self.save_with_copies(name, item, &[])
    }

    /// Keeps `item` as a new item of the user's named `name`, with the
    /// items it copies (`copies`: each its new name and the item, a new one
    /// of the user's too): all of it written, or none. Each name is refused
    /// as [`Library::save_as`] refuses it, and a name given twice.
    pub fn save_with_copies(
        &mut self,
        name: &str,
        item: &T,
        copies: &[(String, T)],
    ) -> Result<(), LibraryError> {
        let names: Vec<&str> = (copies.iter().map(|(n, _)| n.as_str()))
            .chain([name])
            .collect();
        self.items.check_new_all(&names)?;
        let all = (copies.iter().map(|(n, i)| (n.as_str(), i))).chain([(name, item)]);
        if let Some((n, _)) = (all.clone()).find(|(_, i)| !i.whole()) {
            return Err(LibraryError::Empty(n.to_owned()));
        }
        let mut steps = Vec::new();
        for (n, i) in all {
            steps.extend(self.write_steps(n, i)?);
        }
        self.run(steps)
    }

    /// Keeps the items `with` (each its name and the item) with `item`, the
    /// item `name` naming them (none: it is as it is, `with` alone kept),
    /// each as [`Library::save`] keeps it (an edit of a built-in one, the
    /// user's own, new or kept again) and refused as it refuses it, and a
    /// name given twice: all of it written or none. Each item's files of
    /// its other kinds go with it (an instrument made layered: its patch's
    /// file, removed once its layers' file is written).
    pub fn save_all(
        &mut self,
        name: &str,
        item: Option<&T>,
        with: &[(String, T)],
    ) -> Result<(), LibraryError> {
        let all: Vec<(&str, &T)> = (with.iter().map(|(n, i)| (n.as_str(), i)))
            .chain(item.map(|i| (name, i)))
            .collect();
        for (k, (n, i)) in all.iter().enumerate() {
            self.check_save(n, i)?;
            let lower = n.to_lowercase();
            if all[..k].iter().any(|(m, _)| m.to_lowercase() == lower) {
                return Err(LibraryError::Twice((*n).to_owned()));
            }
        }
        let mut steps = Vec::new();
        for (n, i) in &all {
            steps.extend(self.write_steps(n, i)?);
        }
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
        let Some((kind, bytes)) = self.items.user_bytes(from) else {
            return Err(LibraryError::Missing(from.to_owned()));
        };
        // Its bytes as they are (its remarks kept), but for what it keeps
        // through a rename.
        let renamed = T::renamed(&bytes, from, to);
        if from.to_lowercase() == to.to_lowercase() {
            let old = crate::store::mover::locate(&self.file(from, kind));
            let new = old.with_file_name(Self::file_name(to, kind));
            let done = match renamed == bytes {
                true => Ok(()),
                false => durable::write_atomic(&old, &renamed),
            };
            let done = done.and_then(|()| durable::rename_durable(&old, &new));
            self.items.scan();
            done?;
            return between();
        }
        let new = crate::store::mover::current(&self.file(to, kind));
        let done = durable::write_atomic(&new, &renamed);
        self.items.scan();
        done?;
        between()?;
        self.remove(from)
    }
}
