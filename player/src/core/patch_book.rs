//! The game's sounds' patches as edited on the Synth tab and kept in the
//! sound library ([`PatchBook`]): every theme's atoms, each played on the
//! sound its theme maps it to ([`crate::themes::roles`]), each sound what
//! it is beneath the user's edit (as built; the user's own sound as it
//! is) unless it is edited or kept. Atoms played on the same sound share
//! its edits. The tab edits, keeps and reverts them by a theme and an
//! atom ([`crate::core::synth_tab`]), the themes' roles load the book
//! ([`crate::themes::roles::load`]) and the library writes what is kept
//! ([`crate::store::library`]), and the effects play every theme's as the
//! book has them ([`crate::sfx`]: its revision says when one changed).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use jodel_synth::Patch;

use crate::sfx::conductor::Atom;
use crate::theme::Theme;

/// Where an atom's patch stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchStatus {
    /// Its sound as built (or the user's own sound as kept).
    AsBuilt,
    /// Edited, nothing kept.
    Edited,
    /// Kept, as it is.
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
}

/// A sound the book's atoms are played on, beneath the user's edit.
#[derive(Clone, Debug, PartialEq)]
pub struct Under {
    /// Its name in the library.
    pub name: String,
    /// Its patch beneath the user's edit: as built, or the user's own
    /// sound as kept.
    pub patch: Patch,
    /// Whether it is the user's own sound (nothing beneath it: what is
    /// kept of it is it).
    pub own: bool,
}

/// A sound off what is beneath it: which (its place among the book's
/// sounds), what it is now, and what is kept of it (none: nothing, the
/// built-in one at the start).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Page {
    sound: usize,
    patch: Patch,
    kept: Option<Patch>,
}

/// The sounds edited or kept, over what each is beneath the user's edit,
/// and the sound every theme's atom is played on.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchBook {
    pages: Vec<Page>,
    /// Every theme's atom's sound (its place in `sounds`), in the synth's
    /// bank's order ([`crate::sfx::conductor::id`]).
    slots: Arc<[usize]>,
    /// The sounds the atoms are played on.
    sounds: Arc<[Under]>,
    /// Its revision: new at every change, never one another book had.
    revision: u64,
}

/// A revision no book has had before (of all the player's books).
fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Default for PatchBook {
    /// None edited or kept, each the built-in theme's own.
    fn default() -> PatchBook {
        let mut book = crate::themes::roles::built_in_book();
        book.revision = next_revision();
        book
    }
}

impl PatchBook {
    /// A book of every theme's atoms played on the sounds `sounds` (each
    /// atom's place there in `slots`, in the synth's bank's order), with
    /// the user's edits `kept` over them (each a sound's name and patch).
    pub fn of(
        slots: Vec<usize>,
        sounds: Vec<Under>,
        kept: impl IntoIterator<Item = (String, Patch)>,
    ) -> PatchBook {
        let pages = (kept.into_iter())
            .filter_map(|(name, patch)| {
                let sound = sounds.iter().position(|u| u.name == name)?;
                Some(Page {
                    sound,
                    patch,
                    kept: Some(patch),
                })
            })
            .collect();
        PatchBook {
            pages,
            slots: slots.into(),
            sounds: sounds.into(),
            revision: next_revision(),
        }
    }

    /// The place among the book's sounds of `theme`'s `atom`'s.
    fn slot(&self, theme: &Theme, atom: Atom) -> usize {
        self.slots[crate::sfx::conductor::id(theme.place(), atom).index()]
    }

    /// Where the page of `theme`'s `atom`'s sound is, if it has one.
    fn find(&self, theme: &Theme, atom: Atom) -> Option<usize> {
        let sound = self.slot(theme, atom);
        (self.pages.iter()).position(|p| p.sound == sound)
    }

    /// The name of the sound `theme`'s `atom` is played on.
    pub fn sound(&self, theme: &Theme, atom: Atom) -> &str {
        &self.sounds[self.slot(theme, atom)].name
    }

    /// Whether `theme`'s `atom` is played on a sound of the user's own.
    pub fn own(&self, theme: &Theme, atom: Atom) -> bool {
        self.sounds[self.slot(theme, atom)].own
    }

    /// `theme`'s `atom`'s patch beneath the user's edit (its sound as
    /// built, the user's own sound as kept): what "As built" goes back to.
    pub fn under(&self, theme: &Theme, atom: Atom) -> Patch {
        self.sounds[self.slot(theme, atom)].patch
    }

    /// `theme`'s `atom`'s patch: edited, kept, or as built.
    pub fn patch(&self, theme: &Theme, atom: Atom) -> Patch {
        self.find(theme, atom)
            .map_or_else(|| self.under(theme, atom), |k| self.pages[k].patch)
    }

    /// Where `theme`'s `atom`'s patch stands.
    pub fn status(&self, theme: &Theme, atom: Atom) -> PatchStatus {
        match self.find(theme, atom).map(|k| self.pages[k]) {
            None => PatchStatus::AsBuilt,
            Some(p) if p.kept == Some(p.patch) => PatchStatus::Kept,
            Some(p) if p.kept.is_some() => PatchStatus::KeptEdited,
            Some(_) => PatchStatus::Edited,
        }
    }

    /// What is kept of `theme`'s `atom`'s patch over its sound, if
    /// anything.
    pub fn kept(&self, theme: &Theme, atom: Atom) -> Option<Patch> {
        self.find(theme, atom).and_then(|k| self.pages[k].kept)
    }

    /// Whether nothing is edited or kept.
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Its revision, new at each change (an edit, a keep, a revert) and
    /// never one of another book's: what plays from it looks again when it
    /// moves.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// `theme`'s `atom`'s patch changed by `change` (none made of a
    /// change that leaves it as it is beneath): every atom played on its
    /// sound with it.
    pub fn edit(&mut self, theme: &'static Theme, atom: Atom, change: impl FnOnce(&mut Patch)) {
        let mut patch = self.patch(theme, atom);
        change(&mut patch);
        match self.find(theme, atom) {
            Some(k) if self.pages[k].patch == patch => return,
            Some(k) => self.pages[k].patch = patch,
            None if patch == self.under(theme, atom) => return,
            None => self.pages.push(Page {
                sound: self.slot(theme, atom),
                patch,
                kept: None,
            }),
        }
        self.revision = next_revision();
    }

    /// `theme`'s `atom`'s patch kept as it is now: what to write as its
    /// sound, or where it stands when there is nothing to (as built, or
    /// kept already). The user's own sound kept is it: as built from then
    /// on.
    pub fn keep(&mut self, theme: &Theme, atom: Atom) -> Result<Patch, PatchStatus> {
        let status = self.status(theme, atom);
        let Some(k) = self
            .find(theme, atom)
            .filter(|_| status != PatchStatus::Kept)
        else {
            return Err(status);
        };
        let page = self.pages[k];
        if self.sounds[page.sound].own {
            Arc::make_mut(&mut self.sounds)[page.sound].patch = page.patch;
            self.pages.remove(k);
        } else {
            self.pages[k].kept = Some(page.patch);
        }
        self.revision = next_revision();
        Ok(page.patch)
    }

    /// `theme`'s `atom`'s patch back to what is beneath it, what was kept
    /// of it over its sound forgotten: whether something was kept (none:
    /// it was as built).
    pub fn revert(&mut self, theme: &Theme, atom: Atom) -> Option<bool> {
        let k = self.find(theme, atom)?;
        let gone = self.pages.remove(k);
        self.revision = next_revision();
        Some(gone.kept.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{CLASSIC, HALLOWEEN, SPRING};

    /// An edit is its sound's alone (Classic's pop is Plain's sound,
    /// Halloween's its own, Spring's Plain's nib too); kept, it stands kept
    /// until edited again; reverted, the sound as built is back; each
    /// change moves the revision, an edit to the same patch does not.
    #[test]
    fn a_patch_is_edited_kept_and_reverted_by_sound() {
        let mut book = PatchBook::default();
        assert_eq!(book.sound(&CLASSIC, Atom::Pop), "Pop");
        assert_eq!(book.sound(&HALLOWEEN, Atom::Pop), "Halloween Pop");
        let louder = |p: &mut Patch| p.level += 3.0;
        book.edit(&CLASSIC, Atom::Pop, louder);
        let edited = book.patch(&CLASSIC, Atom::Pop);
        assert_eq!(edited.level, CLASSIC.patch(Atom::Pop).level + 3.0);
        assert_eq!(
            book.patch(&HALLOWEEN, Atom::Pop),
            HALLOWEEN.patch(Atom::Pop)
        );
        assert_eq!(book.status(&CLASSIC, Atom::Pop), PatchStatus::Edited);
        let at = book.revision();
        book.edit(&CLASSIC, Atom::Pop, |_| {});
        assert_eq!(book.revision(), at);
        assert_eq!(book.keep(&CLASSIC, Atom::Pop), Ok(edited));
        assert_eq!(book.keep(&CLASSIC, Atom::Pop), Err(PatchStatus::Kept));
        assert_eq!(book.keep(&HALLOWEEN, Atom::Pop), Err(PatchStatus::AsBuilt));
        book.edit(&CLASSIC, Atom::Pop, louder);
        assert_eq!(book.status(&CLASSIC, Atom::Pop), PatchStatus::KeptEdited);
        assert_eq!(book.kept(&CLASSIC, Atom::Pop), Some(edited));
        assert_eq!(book.revert(&CLASSIC, Atom::Pop), Some(true));
        assert_eq!(book.revert(&CLASSIC, Atom::Pop), None);
        assert_eq!(book.patch(&CLASSIC, Atom::Pop), CLASSIC.patch(Atom::Pop));
        assert!(book.is_empty());
        assert!(book.revision() > at);
        // One sound, two themes: Plain's nib under Classic and Spring.
        book.edit(&SPRING, Atom::Nib, louder);
        assert_eq!(
            book.patch(&CLASSIC, Atom::Nib),
            book.patch(&SPRING, Atom::Nib)
        );
        assert_eq!(book.status(&CLASSIC, Atom::Nib), PatchStatus::Edited);
        // Another book, at whatever revision, is never at this one's.
        assert_ne!(PatchBook::default().revision(), book.revision());
    }

    /// The user's own sound kept is it: as built from then on, nothing
    /// to revert to beneath it.
    #[test]
    fn the_user_s_own_sound_kept_is_as_built() {
        let mut book = PatchBook::default();
        let k = book.slot(&HALLOWEEN, Atom::Nib);
        Arc::make_mut(&mut book.sounds)[k].own = true;
        book.edit(&HALLOWEEN, Atom::Nib, |p| p.level -= 2.0);
        let edited = book.patch(&HALLOWEEN, Atom::Nib);
        assert_eq!(book.keep(&HALLOWEEN, Atom::Nib), Ok(edited));
        assert_eq!(book.status(&HALLOWEEN, Atom::Nib), PatchStatus::AsBuilt);
        assert_eq!(book.under(&HALLOWEEN, Atom::Nib), edited);
        book.edit(&HALLOWEEN, Atom::Nib, |p| p.level -= 2.0);
        assert_eq!(book.revert(&HALLOWEEN, Atom::Nib), Some(false));
        assert_eq!(book.patch(&HALLOWEEN, Atom::Nib), edited);
    }
}
