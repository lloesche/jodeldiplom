//! A library's user's folder written ([`Library`]): each change whole or
//! not at all ([`durable`]), where the data folder is now
//! ([`crate::store::mover`]), the folder listed again after it.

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
    /// The library over the user's items in the folder `dir`, a change a
    /// crash cut short made whole first ([`journal::finish`]).
    pub fn open(dir: impl Into<PathBuf>) -> Library<T> {
        let dir = dir.into();
        if let Err(e) = journal::finish(&dir) {
            crate::trace::note(format_args!(
                "{}s: the journal in {} was not finished: {e}",
                T::WHAT,
                dir.display()
            ));
        }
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

    /// Where the user's file of kind `kind` for `name` is (there or not).
    fn file(&self, name: &str, kind: T::Kind) -> PathBuf {
        self.dir.join(format!("{name}.{}", T::extension(kind)))
    }

    /// Writes `item` as the user's file of `name`, and removes the user's
    /// files of its other kinds if there are any.
    fn write(&mut self, name: &str, item: &T) -> Result<(), LibraryError> {
        self.write_bytes(name, item.kind(), item.to_text().as_bytes())
    }

    /// Writes `bytes` as the user's file of `name` of `kind`, and removes
    /// the user's files of its other kinds if there are any.
    fn write_bytes(&mut self, name: &str, kind: T::Kind, bytes: &[u8]) -> Result<(), LibraryError> {
        let file = crate::store::mover::current(&self.file(name, kind));
        let done = durable::write_atomic(&file, bytes);
        let done = done.and_then(|()| {
            (T::kinds().iter().filter(|k| **k != kind))
                .try_for_each(|other| crate::store::mover::remove(&self.file(name, *other)))
        });
        self.items.scan();
        Ok(done?)
    }

    /// Removes the user's files of `name`, of every kind.
    fn remove(&mut self, name: &str) -> Result<(), LibraryError> {
        let done = (T::kinds().iter())
            .try_for_each(|kind| crate::store::mover::remove(&self.file(name, *kind)));
        self.items.scan();
        Ok(done?)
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
        self.write_bytes(name, item.kind(), bytes)
    }

    /// Keeps `item` as a new item of the user's named `name`: refused if an
    /// item has that name (case aside) already.
    pub fn save_as(&mut self, name: &str, item: &T) -> Result<(), LibraryError> {
        self.save_with_copies(name, item, &[])
    }

    /// Keeps `item` as a new item of the user's named `name`, after the
    /// items it copies (`copies`: each its new name and the item, a new one
    /// of the user's too): all of it written, or none (the copies written
    /// before a failure removed again). Each name is refused as
    /// [`Library::save_as`] refuses it, and a name given twice.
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
        let mut written = Vec::new();
        let mut done = Ok(());
        for (copy, copied) in copies {
            done = self.write(copy, copied);
            if done.is_err() {
                break;
            }
            written.push(copy.as_str());
        }
        if done.is_ok() {
            done = self.write(name, item);
        }
        if done.is_err() {
            for copy in written {
                // A copy that does not go stays an item of its own: the
                // failure said is the write's.
                let _ = self.remove(copy);
            }
        }
        done
    }

    /// Keeps `item` as the item `name` with the items it names (`with`:
    /// each its name and the item), each as [`Library::save`] keeps it
    /// (an edit of a built-in one, the user's own, new or kept again) and
    /// refused as it refuses it, and a name given twice: all of it written
    /// or none, through a journal ([`journal::run`]). Each item's files of
    /// its other kinds go with it (an instrument made layered: its patch's
    /// file).
    pub fn save_all(
        &mut self,
        name: &str,
        item: &T,
        with: &[(String, T)],
    ) -> Result<(), LibraryError> {
        let all: Vec<(&str, &T)> = (with.iter().map(|(n, i)| (n.as_str(), i)))
            .chain([(name, item)])
            .collect();
        for (k, (n, i)) in all.iter().enumerate() {
            checked(n)?;
            if T::built_in()
                .file(n)
                .is_some_and(|(kind, _)| kind != i.kind())
            {
                return Err(LibraryError::Kind((*n).to_owned()));
            }
            let other = self.items.clash(n).filter(|there| there != n);
            if let Some(there) = other.or_else(|| self.items.user_clash(n)) {
                return Err(LibraryError::Taken(there));
            }
            let lower = n.to_lowercase();
            if all[..k].iter().any(|(m, _)| m.to_lowercase() == lower) {
                return Err(LibraryError::Twice((*n).to_owned()));
            }
        }
        let mut steps = Vec::new();
        for (n, i) in &all {
            for kind in T::kinds() {
                let old = crate::store::mover::read(&self.file(n, *kind)).ok();
                let new = (*kind == i.kind()).then(|| i.to_text().into_bytes());
                if new.is_some() || old.is_some() {
                    steps.push(journal::Step {
                        file: format!("{n}.{}", T::extension(*kind)),
                        new,
                        old,
                    });
                }
            }
        }
        let done = journal::run(&self.dir, &steps);
        self.items.scan();
        Ok(done?)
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
            let new = old.with_file_name(format!("{to}.{}", T::extension(kind)));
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
