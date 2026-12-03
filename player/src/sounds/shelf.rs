//! The library as the synth lists it ([`Shelf`]): read once, off the
//! window's thread, after each change (at the start, and by the library's
//! writer after every job: [`crate::store::library::Reloaded`]), so the
//! Synth tab lists, checks names and opens layered sounds without reading a
//! file while it draws.

use std::collections::HashMap;
use std::sync::LazyLock;

use super::{Entry, Kind, Sound, SoundError, Sounds};

/// Every sound of the library, as last read: its entries in the list's
/// order ([`Sounds::list`]), each layered sound's layers, and the names a
/// new sound cannot have (checked as the library checks them).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shelf {
    /// The library it was read from (its folder's index: names alone).
    sounds: Sounds,
    /// Every sound, in the list's order.
    entries: Vec<Entry>,
    /// Each layered sound's layers, by its name.
    layers: HashMap<String, Vec<String>>,
}

/// The built-in sounds' shelf.
static BUILT_IN: LazyLock<Shelf> = LazyLock::new(|| Shelf::of(&Sounds::built_in()));

impl Default for Shelf {
    /// The built-in sounds alone.
    fn default() -> Shelf {
        BUILT_IN.clone()
    }
}

impl Shelf {
    /// `sounds` read: its list, and each layered sound's layers (its file
    /// read now).
    pub fn of(sounds: &Sounds) -> Shelf {
        let entries = sounds.list();
        let layers = (entries.iter())
            .filter(|e| e.kind == Kind::Layered)
            .filter_map(|e| match sounds.sound(&e.name)? {
                Sound::Layers(names) => Some((e.name.clone(), names)),
                Sound::Patch(_) => None,
            })
            .collect();
        Shelf {
            sounds: sounds.clone(),
            entries,
            layers,
        }
    }

    /// Every sound, in the list's order: the built-in ones, then the
    /// user's own.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The sound `name`, if there is one.
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The layers of the layered sound `name`, in order (none: it is no
    /// layered sound, or its file did not read).
    pub fn layers(&self, name: &str) -> Option<&[String]> {
        self.layers.get(name).map(Vec::as_slice)
    }

    /// The layered sounds that strike the sound `name` as a layer, in the
    /// list's order: it cannot be deleted or renamed while they do.
    pub fn used_by(&self, name: &str) -> Vec<&str> {
        (self.entries.iter())
            .filter(|e| {
                self.layers(&e.name)
                    .is_some_and(|l| l.iter().any(|n| n == name))
            })
            .map(|e| e.name.as_str())
            .collect()
    }

    /// The layered sound `name` listed as striking `layers` (a test's
    /// library, without its files).
    #[cfg(test)]
    pub(crate) fn with_layers(&mut self, name: &str, layers: &[&str]) {
        let layers: Vec<String> = layers.iter().map(|l| (*l).to_owned()).collect();
        self.entries.push(Entry {
            name: name.to_owned(),
            kind: Kind::Layered,
            origin: crate::sounds::Origin::Own,
        });
        self.layers.insert(name.to_owned(), layers);
    }

    /// Whether a new sound may be named `name`, as the library checks it
    /// ([`Sounds::check_new`]).
    pub fn check_new(&self, name: &str) -> Result<(), SoundError> {
        self.sounds.check_new(name)
    }

    /// Whether new sounds may be named `names`, written together, as the
    /// library checks them ([`Sounds::check_new_all`]).
    pub fn check_new_all(&self, names: &[&str]) -> Result<(), SoundError> {
        self.sounds.check_new_all(names)
    }

    /// Whether the user's own sound `from` may be renamed `to`, as the
    /// library checks it ([`Sounds::check_rename`]).
    pub fn check_rename(&self, from: &str, to: &str) -> Result<(), SoundError> {
        self.sounds.check_rename(from, to)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::{Library, Origin};

    /// The shelf lists what the library lists, with the layered sounds'
    /// layers and what strikes each layer; a new name is checked as the
    /// library checks it (case aside), a rename too.
    #[test]
    fn the_shelf_lists_and_checks_names_as_the_library() {
        let dir = jodel_testkit::TempDir::new("shelf");
        let mut library = Library::open(dir.join("sounds"));
        let pop = library.sounds().patch("Pop").unwrap();
        library.save_as("Mine", &Sound::Patch(pop)).unwrap();
        let shelf = Shelf::of(library.sounds());
        assert_eq!(shelf.entries(), &library.sounds().list()[..]);
        assert_eq!(shelf.entry("Mine").unwrap().origin, Origin::Own);
        assert_eq!(
            shelf.layers("Brass"),
            Some(&["BrassSaw".to_owned(), "BrassPd".to_owned()][..])
        );
        assert_eq!(shelf.layers("Pop"), None);
        assert!(shelf.check_new("Yours").is_ok());
        let why = shelf.check_new("pop").unwrap_err().to_string();
        assert!(why.contains("Pop"), "case aside: {why}");
        assert!(shelf.check_new("mine").is_err());
        assert!(shelf.check_new("").is_err());
        assert!(shelf.check_rename("Mine", "MINE").is_ok(), "case alone");
        assert!(shelf.check_rename("Mine", "Chime").is_err());
        assert!(shelf.check_rename("Chime", "Mine 2").is_err(), "built in");
        assert_eq!(shelf.used_by("BrassPd"), ["Brass"]);
        assert!(shelf.used_by("Mine").is_empty());
    }
}
