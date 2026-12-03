//! A library as the window lists it ([`Shelf`]): read once, off the
//! window's thread, after each change (at the start, and by the library's
//! writer after every job: [`crate::store::library::Reloaded`]), so a tab
//! lists, checks names and sees what plays what without reading a file
//! while it draws.

use std::collections::HashMap;
use std::fmt;

use super::{Collection, Entry, Item, LibraryError};

/// Every item of a library, as last read: its entries in the list's order
/// ([`Collection::list`]), the names each plays of its own library
/// ([`Item::names`]: an instrument's layers, a jingle's jingles), and the
/// names a new item cannot have (checked as the library checks them).
pub struct Shelf<T: Item> {
    /// The library it was read from (its folder's index: names alone).
    items: Collection<T>,
    /// Every item, in the list's order.
    entries: Vec<Entry<T::Kind>>,
    /// What each item that plays others plays, by its name.
    names: HashMap<String, Vec<String>>,
}

impl<T: Item> Clone for Shelf<T> {
    fn clone(&self) -> Shelf<T> {
        Shelf {
            items: self.items.clone(),
            entries: self.entries.clone(),
            names: self.names.clone(),
        }
    }
}

impl<T: Item> fmt::Debug for Shelf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shelf")
            .field("what", &T::WHAT)
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl<T: Item> PartialEq for Shelf<T> {
    fn eq(&self, other: &Shelf<T>) -> bool {
        self.items == other.items && self.entries == other.entries && self.names == other.names
    }
}

impl<T: Item> Eq for Shelf<T> {}

impl<T: Item> Shelf<T> {
    /// `items` read: its list, and what each plays (its file read now).
    pub fn of(items: &Collection<T>) -> Shelf<T> {
        Shelf::read_by(items, |name| items.get(name))
    }

    /// `items`' list, and what each plays as `read` has it (none: it does
    /// not read): an item read already, not read again.
    pub fn read_by(items: &Collection<T>, read: impl Fn(&str) -> Option<T>) -> Shelf<T> {
        let entries = items.list();
        let names = (entries.iter())
            .filter_map(|e| {
                let names = read(&e.name)?.names();
                (!names.is_empty()).then(|| (e.name.clone(), names))
            })
            .collect();
        Shelf {
            items: items.clone(),
            entries,
            names,
        }
    }

    /// Every item, in the list's order: the built-in ones, then the user's
    /// own.
    pub fn entries(&self) -> &[Entry<T::Kind>] {
        &self.entries
    }

    /// The item `name`, if there is one.
    pub fn entry(&self, name: &str) -> Option<&Entry<T::Kind>> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// What the item `name` plays of its library, in order (none: it plays
    /// none, it is not there, or its file did not read).
    pub fn names(&self, name: &str) -> Option<&[String]> {
        self.names.get(name).map(Vec::as_slice)
    }

    /// The items that play the item `name`, in the list's order: it cannot
    /// be deleted or renamed while they do.
    pub fn used_by(&self, name: &str) -> Vec<&str> {
        (self.entries.iter())
            .filter(|e| {
                self.names(&e.name)
                    .is_some_and(|l| l.iter().any(|n| n == name))
            })
            .map(|e| e.name.as_str())
            .collect()
    }

    /// The item `name` listed as playing `names` (a test's library, without
    /// its files).
    #[cfg(test)]
    pub(crate) fn with_names(&mut self, name: &str, kind: T::Kind, names: &[&str]) {
        let names: Vec<String> = names.iter().map(|l| (*l).to_owned()).collect();
        self.entries.push(Entry {
            name: name.to_owned(),
            kind,
            origin: super::Origin::Own,
        });
        self.names.insert(name.to_owned(), names);
    }

    /// Whether a new item may be named `name`, as the library checks it
    /// ([`Collection::check_new`]).
    pub fn check_new(&self, name: &str) -> Result<(), LibraryError> {
        self.items.check_new(name)
    }

    /// Whether new items may be named `names`, written together, as the
    /// library checks them ([`Collection::check_new_all`]).
    pub fn check_new_all(&self, names: &[&str]) -> Result<(), LibraryError> {
        self.items.check_new_all(names)
    }

    /// Whether the user's own item `from` may be renamed `to`, as the
    /// library checks it ([`Collection::check_rename`]).
    pub fn check_rename(&self, from: &str, to: &str) -> Result<(), LibraryError> {
        self.items.check_rename(from, to)
    }
}
