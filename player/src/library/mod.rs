//! A library of named things the user makes on top of the built-in ones:
//! the instruments ([`crate::instruments`]) and the jingles
//! ([`crate::jingle`]), each a file by its name, with its item's extension
//! ([`Item`]). The same rules hold for every library:
//!
//! - **The built-in items**, compiled into the player (`player/<folder>/`,
//!   embedded by the build script). Each is whole.
//! - **The user's items**, in the data folder (`<folder>/`). One named
//!   like a built-in item is the user's edit of it ([`Origin::Edited`]):
//!   read over the built-in one (where the item reads so: an instrument's
//!   layers, a parameter one leaves out the built-in one's), else standing
//!   in its place; removed, the item is as built again. One with a name of
//!   its own is the user's own ([`Origin::Own`]). A file that does not read
//!   is as if it were not there (an edit's built-in item stands).
//!
//! An item's name is exactly its file's: names differing in case alone
//! are one item's to the library (a new one is refused:
//! [`Collection::clash`]), but a file the user makes by hand under another
//! case than the built-in item's is an item of its own, not an edit.
//!
//! [`Collection`] reads a library (the user's folder listed once:
//! [`Collection::scan`]); [`Library`] writes the user's folder, each
//! change whole or not at all through one journal ([`journal`]; a change a
//! crash cut short is finished at the start, before anything reads the
//! folders: [`recover`]), where the data folder is now
//! ([`crate::store::mover`]); [`Shelf`] is the library as last read, for
//! the window to list and check names by without reading a file.

mod journal;
mod shelf;
mod writer;

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub use shelf::Shelf;
pub use writer::Library;

/// A thing a library holds: how its files are named and read.
pub trait Item: Clone + PartialEq + fmt::Debug + Send + 'static {
    /// What one is called in what the player says ("instrument").
    const WHAT: &'static str;

    /// The extension of its files.
    const EXTENSION: &'static str;

    /// The built-in items, as the build script embeds them (read once).
    fn built_in() -> &'static BuiltIn<Self>;

    /// The item named `name` in a file holding `bytes`, read over `under`
    /// (the built-in item of its name, where there is one), if it reads.
    fn read(name: &str, bytes: &[u8], under: Option<&Self>) -> Option<Self>;

    /// It as its file has it.
    fn to_text(&self) -> String;

    /// The names of the items of its own library it plays (a jingle's
    /// jingles inside it): it cannot be named away from under them
    /// ([`Shelf::used_by`]).
    fn names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Its file's `bytes` as the item renamed from `from` to `to` keeps
    /// them (its remarks kept): as they are, unless renaming changes what
    /// it is (a jingle's seed: [`crate::jingle::Jingle::named`]).
    fn renamed(bytes: &[u8], _from: &str, _to: &str) -> Vec<u8> {
        bytes.to_vec()
    }
}

/// The name of the item in the file named `file`, if it is one's.
pub(crate) fn of_file<T: Item>(file: &str) -> Option<&str> {
    let (name, extension) = file.rsplit_once('.')?;
    (extension == T::EXTENSION).then_some(name)
}

/// Where an item comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Built in, not edited.
    BuiltIn,
    /// Built in, with the user's file over it.
    Edited,
    /// The user's own: no built-in item of its name.
    Own,
}

/// An item in a library's list ([`Collection::list`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Its name.
    pub name: String,
    /// Where it comes from.
    pub origin: Origin,
}

/// Why a library refused a change.
#[derive(Debug)]
pub enum LibraryError {
    /// The name cannot be an item's: why.
    Name(String, &'static str),
    /// An item of that name is there already (its name as it is there:
    /// names differing only in case are one item's).
    Taken(String),
    /// There is no item of that name.
    Missing(String),
    /// It is built in: it can be edited and set back as built, not deleted
    /// or renamed.
    BuiltIn(String),
    /// It is the user's own: there is nothing to set it back to.
    Own(String),
    /// The file system's.
    Io(io::Error),
    /// Renamed, but these files naming it (they did not read or could not
    /// be written: a theme's table, a jingle) still name the old name.
    Remap(Vec<String>),
}

impl fmt::Display for LibraryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LibraryError::Name(name, why) => write!(f, "{name:?} cannot be a name: {why}"),
            LibraryError::Taken(name) => write!(f, "there is one named {name} already"),
            LibraryError::Missing(name) => write!(f, "there is none named {name}"),
            LibraryError::BuiltIn(name) => write!(f, "{name} is built in"),
            LibraryError::Own(name) => {
                write!(f, "{name} is your own: nothing is built in under it")
            }
            LibraryError::Io(e) => e.fmt(f),
            LibraryError::Remap(files) => {
                write!(f, "these still name its old name: {}", files.join(", "))
            }
        }
    }
}

impl std::error::Error for LibraryError {}

impl From<io::Error> for LibraryError {
    fn from(e: io::Error) -> LibraryError {
        LibraryError::Io(e)
    }
}

/// The changes of the libraries a crash cut short made whole, in the user's
/// instruments' and jingles' folders in the data folder `data`
/// ([`journal::finish`]): once, at the start, before anything reads them
/// (the older layout's migration among them), whether the libraries are
/// written this session or not (finishing a change of an earlier session
/// writes only what it wrote then). What there is to tell the user: a
/// journal that did not read and was set aside, one that could not be
/// finished.
pub fn recover(data: &crate::store::dirs::Data) -> Vec<String> {
    let mut notes = Vec::new();
    for dir in [data.instruments(), data.jingles()] {
        match journal::finish(&dir) {
            Ok(journal::Finished::Nothing) => {}
            Ok(journal::Finished::Done) => crate::trace::note(format_args!(
                "library: a change in {} cut short was finished",
                dir.display()
            )),
            Ok(journal::Finished::SetAside) => notes.push(format!(
                "A change of your library in {} could not be read: it is kept as {} \
                 and nothing of it was done",
                dir.display(),
                journal::SET_ASIDE
            )),
            Err(e) => notes.push(format!(
                "A change of your library in {} was not finished: {e}",
                dir.display()
            )),
        }
    }
    notes
}

/// A revision nothing has had before (a book's, a catalog's: what is made
/// of one is made again when it moves).
pub fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Whether `name` may be an item's ([`crate::store::names::check`]); else
/// why not.
pub fn check_name(name: &str) -> Result<(), &'static str> {
    crate::store::names::check(name)
}

/// A library's built-in items: each name and its bytes, in their files'
/// order, and each name by its lower case.
pub struct BuiltIn<T: Item> {
    items: Vec<(&'static str, &'static [u8])>,
    lower: HashMap<String, &'static str>,
    item: std::marker::PhantomData<T>,
}

impl<T: Item> BuiltIn<T> {
    /// The built-in items in `files` (each a file's name and bytes, as the
    /// build script embeds them).
    pub fn of(files: &'static [(&'static str, &'static [u8])]) -> BuiltIn<T> {
        let items: Vec<(&'static str, &'static [u8])> = (files.iter())
            .filter_map(|(file, bytes)| Some((of_file::<T>(file)?, *bytes)))
            .collect();
        let lower = (items.iter())
            .map(|(name, _)| (name.to_lowercase(), *name))
            .collect();
        BuiltIn {
            items,
            lower,
            item: std::marker::PhantomData,
        }
    }

    /// Every built-in item's file: its name and bytes, in their files'
    /// order.
    #[cfg(test)]
    pub(crate) fn files(&self) -> impl Iterator<Item = (&'static str, &'static [u8])> + '_ {
        self.items.iter().copied()
    }

    /// The built-in item `name`'s file's bytes.
    pub(crate) fn file(&self, name: &str) -> Option<&'static [u8]> {
        (self.items.iter())
            .find(|(n, _)| *n == name)
            .map(|(_, bytes)| *bytes)
    }
}

/// The user's folder as last listed ([`Collection::scan`]): each item's
/// name, and the names by their lower case (more than one on a file system
/// that tells case apart).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Index {
    names: std::collections::HashSet<String>,
    lower: HashMap<String, Vec<String>>,
}

impl Index {
    /// The folder `dir` listed, wherever it is now.
    fn of<T: Item>(dir: &Path) -> Index {
        let mut index = Index::default();
        for file in crate::store::mover::names(dir) {
            if durable::is_temporary(&file) {
                continue;
            }
            let Some(name) = of_file::<T>(&file) else {
                continue;
            };
            if check_name(name).is_err() {
                continue;
            }
            index.names.insert(name.to_owned());
            let spelled = index.lower.entry(name.to_lowercase()).or_default();
            if !spelled.iter().any(|n| n == name) {
                spelled.push(name.to_owned());
            }
        }
        index
    }
}

/// A library as read: the built-in items, and the user's over them
/// ([`Collection::over`]), their folder listed when it is made
/// ([`Collection::scan`]); their files are read when asked for, wherever
/// the data folder is now. [`Library`] writes them.
pub struct Collection<T: Item> {
    /// The user's folder, if there is one.
    user: Option<PathBuf>,
    /// It as last listed.
    index: Index,
    item: std::marker::PhantomData<T>,
}

impl<T: Item> Clone for Collection<T> {
    fn clone(&self) -> Collection<T> {
        Collection {
            user: self.user.clone(),
            index: self.index.clone(),
            item: std::marker::PhantomData,
        }
    }
}

impl<T: Item> fmt::Debug for Collection<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Collection")
            .field("what", &T::WHAT)
            .field("user", &self.user)
            .finish_non_exhaustive()
    }
}

impl<T: Item> PartialEq for Collection<T> {
    fn eq(&self, other: &Collection<T>) -> bool {
        self.user == other.user && self.index == other.index
    }
}

impl<T: Item> Eq for Collection<T> {}

impl<T: Item> Default for Collection<T> {
    fn default() -> Collection<T> {
        Collection {
            user: None,
            index: Index::default(),
            item: std::marker::PhantomData,
        }
    }
}

impl<T: Item> Collection<T> {
    /// The built-in items alone: as built.
    pub fn built_in() -> Collection<T> {
        Collection::default()
    }

    /// The user's items in the folder `user` over the built-in ones, the
    /// folder listed now.
    pub fn over(user: impl Into<PathBuf>) -> Collection<T> {
        let mut items = Collection {
            user: Some(user.into()),
            ..Collection::default()
        };
        items.scan();
        items
    }

    /// The user's folder listed again (after it changed).
    pub fn scan(&mut self) {
        self.index = (self.user.as_deref())
            .map(Index::of::<T>)
            .unwrap_or_default();
    }

    /// The user's folder, if there is one.
    pub fn folder(&self) -> Option<&Path> {
        self.user.as_deref()
    }

    /// Whether the user has a file of `name`.
    fn has_user(&self, name: &str) -> bool {
        self.index.names.contains(name)
    }

    /// Where the user's file of `name` is (there or not).
    fn user_path(&self, name: &str) -> Option<PathBuf> {
        let dir = self.user.as_deref()?;
        Some(dir.join(format!("{name}.{}", T::EXTENSION)))
    }

    /// The user's file of `name`'s bytes.
    pub(crate) fn user_bytes(&self, name: &str) -> Option<Vec<u8>> {
        if !self.has_user(name) {
            return None;
        }
        crate::store::mover::read(&self.user_path(name)?).ok()
    }

    /// Every item there is: the built-in ones (edited or not) in their
    /// files' order, then the user's own in their names' (case aside).
    pub fn list(&self) -> Vec<Entry> {
        let mut list: Vec<Entry> = (T::built_in().items.iter())
            .map(|(name, _)| Entry {
                name: (*name).to_owned(),
                origin: match self.has_user(name) {
                    true => Origin::Edited,
                    false => Origin::BuiltIn,
                },
            })
            .collect();
        let mut own: Vec<Entry> = (self.index.names.iter())
            .filter(|name| T::built_in().file(name).is_none())
            .map(|name| Entry {
                name: name.clone(),
                origin: Origin::Own,
            })
            .collect();
        own.sort_by_cached_key(|e| (e.name.to_lowercase(), e.name.clone()));
        list.extend(own);
        list
    }

    /// The item `name` in the list, if there is one.
    pub fn entry(&self, name: &str) -> Option<Entry> {
        let built = T::built_in().file(name).is_some();
        let origin = match (built, self.has_user(name)) {
            (true, true) => Origin::Edited,
            (true, false) => Origin::BuiltIn,
            (false, true) => Origin::Own,
            (false, false) => return None,
        };
        Some(Entry {
            name: name.to_owned(),
            origin,
        })
    }

    /// The name of an item there is whose name is `name` but for case
    /// (`name` itself if it is one), if there is one: a new item cannot
    /// have it.
    pub fn clash(&self, name: &str) -> Option<String> {
        if self.entry(name).is_some() {
            return Some(name.to_owned());
        }
        let lower = name.to_lowercase();
        let built = T::built_in().lower.get(&lower).map(|n| (*n).to_owned());
        built.or_else(|| self.index.lower.get(&lower)?.first().cloned())
    }

    /// The name of a user's file spelled otherwise than `name` but for
    /// case, if there is one (`chime.txt` beside the built-in `Chime`: on
    /// a file system that does not tell case apart, writing `Chime.txt`
    /// would write over it).
    pub(crate) fn user_clash(&self, name: &str) -> Option<String> {
        let spelled = self.index.lower.get(&name.to_lowercase())?;
        spelled.iter().find(|n| *n != name).cloned()
    }

    /// Whether a new item of the user's may be named `name`: a name a file
    /// can have that no item has, case aside ([`Library::save_as`] refuses
    /// what this refuses).
    pub fn check_new(&self, name: &str) -> Result<(), LibraryError> {
        check_name(name).map_err(|why| LibraryError::Name(name.to_owned(), why))?;
        match self.clash(name) {
            Some(there) => Err(LibraryError::Taken(there)),
            None => Ok(()),
        }
    }

    /// Whether the user's own item `from` may be renamed `to` (to its own
    /// name, or the same in another case, too: [`Library::rename`] refuses
    /// what this refuses).
    pub fn check_rename(&self, from: &str, to: &str) -> Result<(), LibraryError> {
        check_name(to).map_err(|why| LibraryError::Name(to.to_owned(), why))?;
        match self.entry(from).map(|e| e.origin) {
            None => return Err(LibraryError::Missing(from.to_owned())),
            Some(Origin::BuiltIn | Origin::Edited) => {
                return Err(LibraryError::BuiltIn(from.to_owned()))
            }
            Some(Origin::Own) => {}
        }
        if from == to {
            return Ok(());
        }
        let other = self.clash(to).filter(|n| n != from);
        let user = self.user_clash(to).filter(|n| n != from);
        match other.or(user) {
            Some(there) => Err(LibraryError::Taken(there)),
            None => Ok(()),
        }
    }

    /// Whether an item made for the user may be named `name`: a name a file
    /// can have, none of `named` (names given already, case aside), no
    /// item's (case aside) but, where `edit_of_built_in`, a built-in one's
    /// not edited yet, which it then edits.
    pub fn is_free(&self, name: &str, edit_of_built_in: bool, named: &[String]) -> bool {
        let lower = name.to_lowercase();
        check_name(name).is_ok()
            && !named.iter().any(|n| n.to_lowercase() == lower)
            && (self.entry(name)).is_none_or(|e| edit_of_built_in && e.origin == Origin::BuiltIn)
            && self.clash(name).is_none_or(|n| n == name)
    }

    /// A name for an item made for the user like `wish`: itself if it is
    /// free ([`Collection::is_free`]), else numbered (`wish 2` … `wish 99`);
    /// none if none is. The name given is added to `named`.
    pub fn free_name(
        &self,
        wish: &str,
        edit_of_built_in: bool,
        named: &mut Vec<String>,
    ) -> Option<String> {
        let name = (1..100)
            .map(|n| match n {
                1 => wish.to_owned(),
                _ => format!("{wish} {n}"),
            })
            .find(|n| self.is_free(n, edit_of_built_in, named))?;
        named.push(name.clone());
        Some(name)
    }

    /// The item `name` as built, if it is a built-in one.
    pub fn as_built(&self, name: &str) -> Option<T> {
        let bytes = T::built_in().file(name)?;
        let item = T::read(name, bytes, None);
        if item.is_none() {
            crate::trace::note(format_args!(
                "{}s: the built-in {name} does not read",
                T::WHAT
            ));
        }
        item
    }

    /// The item `name` split at the user's file: as built (none: it is the
    /// user's own), and the user's file read over that (none: there is
    /// none, or it does not read).
    pub fn split(&self, name: &str) -> (Option<T>, Option<T>) {
        let built = self.as_built(name);
        let Some(bytes) = self.user_bytes(name) else {
            return (built, None);
        };
        let mine = T::read(name, &bytes, built.as_ref());
        if mine.is_none() {
            crate::trace::note(format_args!(
                "{}s: the user's {name} does not read: passed over",
                T::WHAT
            ));
        }
        (built, mine)
    }

    /// The item `name` as it stands: the user's file over the built-in one,
    /// or either alone; none if neither reads.
    pub fn get(&self, name: &str) -> Option<T> {
        let (built, mine) = self.split(name);
        mine.or(built)
    }
}
