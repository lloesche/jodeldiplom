//! The library as the synth lists it ([`Shelf`]): read once, off the
//! window's thread, after each change (at the start, and by the library's
//! writer after every job: [`crate::store::library::Reloaded`]), so the
//! Synth tab lists, checks names and opens layered sounds without reading a
//! file while it draws.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

use super::{check_name, Entry, Kind, Sound, SoundError, Sounds};

/// Every sound of the library, as last read: its entries in the list's
/// order ([`Sounds::list`]), each layered sound's layers, and the names a
/// new sound cannot have.
#[derive(Clone, Debug, PartialEq)]
pub struct Shelf {
    /// The library it was read from (its folder's index: names alone).
    sounds: Sounds,
    /// Every sound, in the list's order.
    entries: Vec<Entry>,
    /// Each layered sound's layers, by its name.
    layers: HashMap<String, Vec<String>>,
    /// Its reading: new at every one, never one another shelf had.
    generation: u64,
}

/// A reading no shelf has had before.
fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The built-in sounds' shelf.
static BUILT_IN: LazyLock<Shelf> = LazyLock::new(|| Shelf::of(&Sounds::built_in()));

impl Default for Shelf {
    /// The built-in sounds alone.
    fn default() -> Shelf {
        Shelf {
            generation: next_generation(),
            ..BUILT_IN.clone()
        }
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
            generation: next_generation(),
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

    /// Its reading ([`next_generation`]): what waits for the library to
    /// change looks for a new one.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Why a new sound cannot be named `name`, as the library would refuse
    /// it ([`crate::sounds::Library::save_as`]); none: it can.
    pub fn new_name(&self, name: &str) -> Option<String> {
        if let Err(why) = check_name(name) {
            return Some(SoundError::Name(name.to_owned(), why).to_string());
        }
        let there = (self.sounds.clash(name)).or_else(|| self.sounds.user_clash(name));
        there.map(|there| SoundError::Taken(there).to_string())
    }

    /// Why the user's own sound `from` cannot be renamed `to`, as the
    /// library would refuse it ([`crate::sounds::Library::rename`]); none:
    /// it can (a change of case alone too).
    pub fn rename(&self, from: &str, to: &str) -> Option<String> {
        if let Err(why) = check_name(to) {
            return Some(SoundError::Name(to.to_owned(), why).to_string());
        }
        if from == to {
            return Some("it has that name already".to_owned());
        }
        let other = self.sounds.clash(to).filter(|n| n != from);
        let user = self.sounds.user_clash(to).filter(|n| n != from);
        other
            .or(user)
            .map(|there| SoundError::Taken(there).to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::{Library, Origin};

    /// The shelf lists what the library lists, with the layered sounds'
    /// layers; a new name is checked as the library checks it (case
    /// aside), a rename too; every reading is a new generation.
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
        assert!(shelf.new_name("Yours").is_none());
        assert!(shelf.new_name("pop").unwrap().contains("Pop"), "case aside");
        assert!(shelf.new_name("mine").unwrap().contains("Mine"));
        assert!(shelf.new_name("").is_some());
        assert!(shelf.rename("Mine", "MINE").is_none(), "case alone");
        assert!(shelf.rename("Mine", "Mine").is_some());
        assert!(shelf.rename("Mine", "Chime").unwrap().contains("Chime"));
        assert_ne!(Shelf::of(library.sounds()).generation(), shelf.generation());
        assert_ne!(Shelf::default().generation(), Shelf::default().generation());
    }
}
