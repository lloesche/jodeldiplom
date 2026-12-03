//! The sound library's patches as the synth holds them ([`SoundBook`]),
//! by the sound's name and knowing nothing of themes: each sound beneath
//! the user's file (as built; none: the user's own sound), what is kept of
//! it (the user's file), and what is edited and not kept yet. The Synth
//! tab edits, keeps and reverts them ([`crate::core::synth_tab`]), the
//! library writes what is kept ([`crate::store::library`]) and the book
//! is read again once it has ([`SoundBook::reloaded`]), and the effects
//! play each theme's atoms on the sounds the themes map them to
//! ([`crate::themes::roles::RoleBank`]) as the book has them
//! ([`crate::sfx`]: its revision says when one changed).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use jodel_synth::Patch;

use crate::sounds::{Kind, Shelf, Sound, Sounds};

/// Where a sound's patch stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchStatus {
    /// As built.
    AsBuilt,
    /// Edited, nothing kept.
    Edited,
    /// Kept, as it is (the user's own sound: as it is in its file).
    Kept,
    /// Kept, and edited since.
    KeptEdited,
}

impl PatchStatus {
    /// It said.
    pub fn name(self) -> &'static str {
        match self {
            PatchStatus::AsBuilt => "as built",
            PatchStatus::Edited => "edited",
            PatchStatus::Kept => "kept",
            PatchStatus::KeptEdited => "kept, edited since",
        }
    }

    /// Whether it has an edit not kept yet.
    pub fn is_edited(self) -> bool {
        matches!(self, PatchStatus::Edited | PatchStatus::KeptEdited)
    }
}

/// A sound's patch: beneath the user's file, the user's file, the edit.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Page {
    /// As built; none for the user's own sound.
    beneath: Option<Patch>,
    /// What the user's file holds, read over it.
    kept: Option<Patch>,
    /// What it is edited to, not kept yet.
    edited: Option<Patch>,
}

impl Page {
    /// It as kept or built.
    fn stored(&self) -> Option<Patch> {
        self.kept.or(self.beneath)
    }
}

/// The library's patches, edited or kept, by their sounds' names.
#[derive(Clone, Debug, PartialEq)]
pub struct SoundBook {
    pages: Arc<BTreeMap<String, Page>>,
    /// Its revision: new at every change, never one another book had.
    revision: u64,
}

/// A revision no book has had before (of all the player's books).
fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The built-in sounds' book.
static BUILT_IN: LazyLock<SoundBook> = LazyLock::new(|| SoundBook::load(&Sounds::built_in()));

impl Default for SoundBook {
    /// The built-in sounds, as built.
    fn default() -> SoundBook {
        SoundBook {
            revision: next_revision(),
            ..BUILT_IN.clone()
        }
    }
}

impl SoundBook {
    /// Every patch of `sounds` as it is read: beneath the user's file (as
    /// built), and the user's file.
    pub fn load(sounds: &Sounds) -> SoundBook {
        let patch = |s: Option<Sound>| s.as_ref().and_then(Sound::patch).copied();
        let pages = (sounds.list().into_iter())
            .filter_map(|entry| {
                let (built, mine) = sounds.split(&entry.name);
                let page = Page {
                    beneath: patch(built),
                    kept: patch(mine),
                    edited: None,
                };
                page.stored().map(|_| (entry.name, page))
            })
            .collect();
        SoundBook {
            pages: Arc::new(pages),
            revision: next_revision(),
        }
    }

    /// The book read again from `sounds` (after the library changed), what
    /// this one has that is not on disk carried over ([`SoundBook::carried_onto`]).
    pub fn reloaded(&self, sounds: &Sounds) -> SoundBook {
        self.carried_onto(SoundBook::load(sounds))
    }

    /// `fresh` (the book as read from disk after the library changed) with
    /// what this one has that is not on disk carried over, where its sound
    /// is still there: each edit not kept yet, and a keep the disk does not
    /// hold (not written yet, or failed) as an edit: a keep is a keep once
    /// it is on disk.
    pub fn carried_onto(&self, mut fresh: SoundBook) -> SoundBook {
        let pages = Arc::make_mut(&mut fresh.pages);
        for (name, was) in self.pages.iter() {
            let Some(now) = pages.get_mut(name) else {
                continue;
            };
            let carried = match (was.edited, was.kept) {
                (Some(edit), _) => Some(edit),
                (None, Some(kept)) if now.kept != Some(kept) => Some(kept),
                _ => None,
            };
            now.edited = carried.filter(|p| Some(*p) != now.stored());
        }
        fresh
    }

    /// The sound `name`'s patch: edited, kept, or as built; none if the
    /// book has no such patch.
    pub fn patch(&self, name: &str) -> Option<Patch> {
        let page = self.pages.get(name)?;
        page.edited.or(page.stored())
    }

    /// What the sound `name` strikes, each by its sound's name, with its
    /// patch as the book has it: a patch's itself, a layered sound's each
    /// layer as `shelf` lists them (one that is no patch here: none); none
    /// at all for a sound `shelf` does not list.
    pub fn struck(&self, shelf: &Shelf, name: &str) -> Vec<(String, Option<Patch>)> {
        let names: Vec<&str> = match shelf.entry(name).map(|e| e.kind) {
            Some(Kind::Patch) => vec![name],
            Some(Kind::Layered) => (shelf.layers(name).unwrap_or_default().iter())
                .map(String::as_str)
                .collect(),
            None => Vec::new(),
        };
        (names.into_iter())
            .map(|n| (n.to_owned(), self.patch(n)))
            .collect()
    }

    /// The sound `name`'s patch as built: what "As built" goes back to
    /// (none: it is the user's own, or no sound).
    pub fn beneath(&self, name: &str) -> Option<Patch> {
        self.pages.get(name)?.beneath
    }

    /// What is kept of the sound `name` (the user's file), if anything.
    pub fn kept(&self, name: &str) -> Option<Patch> {
        self.pages.get(name)?.kept
    }

    /// Where the sound `name`'s patch stands.
    pub fn status(&self, name: &str) -> PatchStatus {
        let Some(page) = self.pages.get(name) else {
            return PatchStatus::AsBuilt;
        };
        match (page.kept.is_some(), page.edited.is_some()) {
            (false, false) => PatchStatus::AsBuilt,
            (false, true) => PatchStatus::Edited,
            (true, false) => PatchStatus::Kept,
            (true, true) => PatchStatus::KeptEdited,
        }
    }

    /// Whether nothing is edited or kept over a built-in sound.
    pub fn is_empty(&self) -> bool {
        (self.pages.values())
            .all(|p| p.edited.is_none() && (p.kept.is_none() || p.beneath.is_none()))
    }

    /// Its revision, new at each change (an edit, a keep, a revert, a
    /// reload) and never one of another book's: what plays from it looks
    /// again when it moves.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The sound `name`'s patch changed by `change` (none made of a
    /// change that leaves it as kept or built).
    pub fn edit(&mut self, name: &str, change: impl FnOnce(&mut Patch)) {
        let Some(mut patch) = self.patch(name) else {
            return;
        };
        let before = patch;
        change(&mut patch);
        if patch == before {
            return;
        }
        let Some(page) = Arc::make_mut(&mut self.pages).get_mut(name) else {
            return;
        };
        page.edited = (Some(patch) != page.stored()).then_some(patch);
        self.revision = next_revision();
    }

    /// The sound `name`'s patch kept as it is now: what to write, or where
    /// it stands when there is nothing to (as built, or kept already).
    pub fn keep(&mut self, name: &str) -> Result<Patch, PatchStatus> {
        let status = self.status(name);
        let edited = self.pages.get(name).and_then(|p| p.edited);
        let (Some(patch), Some(page)) = (edited, Arc::make_mut(&mut self.pages).get_mut(name))
        else {
            return Err(status);
        };
        page.kept = Some(patch);
        page.edited = None;
        self.revision = next_revision();
        Ok(patch)
    }

    /// The sound `name`'s edit not kept yet dropped: it is as kept, or as
    /// built, again; whether there was one.
    pub fn undo(&mut self, name: &str) -> bool {
        if self.pages.get(name).is_none_or(|p| p.edited.is_none()) {
            return false;
        }
        if let Some(page) = Arc::make_mut(&mut self.pages).get_mut(name) {
            page.edited = None;
        }
        self.revision = next_revision();
        true
    }

    /// The sound `name`'s patch back to as built, what was kept of it
    /// forgotten: whether something was kept (none: it was as built). The
    /// user's own sound has nothing beneath it: its edit alone goes
    /// (nothing kept is forgotten).
    pub fn revert(&mut self, name: &str) -> Option<bool> {
        let page = *self.pages.get(name)?;
        let own = page.beneath.is_none();
        if page.edited.is_none() && (own || page.kept.is_none()) {
            return None;
        }
        let at = Arc::make_mut(&mut self.pages).get_mut(name)?;
        at.edited = None;
        if !own {
            at.kept = None;
        }
        self.revision = next_revision();
        Some(!own && page.kept.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::Library;

    /// An edit is its sound's alone; kept, it stands kept until edited
    /// again; reverted, the sound as built is back; each change moves the
    /// revision, an edit to the same patch does not.
    #[test]
    fn a_patch_is_edited_kept_and_reverted_by_sound() {
        let mut book = SoundBook::default();
        let pop = book.patch("Pop").unwrap();
        let louder = |p: &mut Patch| p.level += 3.0;
        book.edit("Pop", louder);
        let edited = book.patch("Pop").unwrap();
        assert_eq!(edited.level, pop.level + 3.0);
        assert_eq!(
            book.patch("Halloween Pop"),
            SoundBook::default().patch("Halloween Pop")
        );
        assert_eq!(book.status("Pop"), PatchStatus::Edited);
        let at = book.revision();
        book.edit("Pop", |_| {});
        assert_eq!(book.revision(), at);
        assert_eq!(book.keep("Pop"), Ok(edited));
        assert_eq!(book.keep("Pop"), Err(PatchStatus::Kept));
        assert_eq!(book.keep("Halloween Pop"), Err(PatchStatus::AsBuilt));
        book.edit("Pop", louder);
        assert_eq!(book.status("Pop"), PatchStatus::KeptEdited);
        assert_eq!(book.kept("Pop"), Some(edited));
        // The edit since dropped: as kept; dropped again, nothing.
        assert!(book.undo("Pop"));
        assert!(!book.undo("Pop"));
        assert_eq!(book.patch("Pop"), Some(edited));
        book.edit("Pop", louder);
        assert_eq!(book.revert("Pop"), Some(true));
        assert_eq!(book.revert("Pop"), None);
        assert_eq!(book.patch("Pop"), Some(pop));
        assert!(book.is_empty());
        assert!(book.revision() > at);
        // An edit back to as built is none.
        book.edit("Pop", louder);
        book.edit("Pop", |p| p.level -= 3.0);
        assert_eq!(book.status("Pop"), PatchStatus::AsBuilt);
        assert_eq!(book.patch("Brass"), None);
        assert_ne!(SoundBook::default().revision(), book.revision());
    }

    /// The user's own sound: kept as its file holds it, nothing beneath
    /// it to revert to (an edit of it alone goes); a reload keeps the
    /// edits not kept yet, where their sounds still are.
    #[test]
    fn the_user_s_own_sound_and_a_reload() {
        let dir = jodel_testkit::TempDir::new("sound-book");
        let mut library = Library::open(dir.join("sounds"));
        let mut pop = SoundBook::default().patch("Pop").unwrap();
        pop.reverb = 0.5;
        library.save_as("Mine", &Sound::Patch(pop)).unwrap();
        let mut book = SoundBook::load(library.sounds());
        assert_eq!(book.status("Mine"), PatchStatus::Kept);
        assert_eq!(book.beneath("Mine"), None);
        book.edit("Mine", |p| p.level -= 2.0);
        book.edit("Chime", |p| p.level -= 2.0);
        let (mine, chime) = (book.patch("Mine"), book.patch("Chime"));
        let again = book.reloaded(library.sounds());
        assert_eq!((again.patch("Mine"), again.patch("Chime")), (mine, chime));
        // A keep the disk does not hold (not written, or failed) is an
        // edit again; one it holds is kept.
        let mut kept = again.clone();
        kept.keep("Chime").unwrap();
        let unwritten = kept.reloaded(library.sounds());
        assert_eq!(unwritten.status("Chime"), PatchStatus::Edited);
        assert_eq!(unwritten.patch("Chime"), chime);
        library
            .save("Chime", &Sound::Patch(chime.unwrap()))
            .unwrap();
        let written = kept.reloaded(library.sounds());
        assert_eq!(written.status("Chime"), PatchStatus::Kept);
        assert_eq!(book.revert("Mine"), Some(false));
        assert_eq!(book.patch("Mine"), Some(pop));
        assert_eq!(book.revert("Mine"), None);
        library.delete("Mine").unwrap();
        let gone = again.reloaded(library.sounds());
        assert_eq!(gone.patch("Mine"), None);
        assert_eq!(gone.patch("Chime"), chime);
    }
}
