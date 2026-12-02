//! The game's moments as the Synth tab's sequencer edits them and the
//! user's themes keep them ([`MomentBooks`]): by a theme and a moment's
//! name, each what the theme's layers have beneath the user's file (as
//! built), unless it is kept (the user's file) or edited (a draft, heard
//! on the tab's Play, not yet in the game). The book in force of each
//! theme (each moment kept, else as built: [`MomentBooks::book`]) is what
//! the game's conductor plays ([`crate::sfx`]); keeping or forgetting a
//! moment makes it anew. The files are read and written by
//! [`crate::themes::moments`].

use std::sync::Arc;

use super::patch_book::PatchStatus;
use crate::moment::edit::Edit;
use crate::moment::{self, Book, Moment};
use crate::theme::{Theme, THEMES};
use crate::themes::moments::{split, Split};
use crate::themes::Themes;

/// A moment of a theme: as built, kept, and its draft.
#[derive(Clone, Debug, PartialEq)]
struct Page {
    name: String,
    /// What stands beneath the user's file (none: the user's alone).
    under: Option<Moment>,
    /// The user's file.
    kept: Option<Moment>,
    /// As edited, not kept.
    draft: Option<Moment>,
}

impl Page {
    /// It as the game plays it: kept, else as built.
    fn in_force(&self) -> &Moment {
        self.kept
            .as_ref()
            .or(self.under.as_ref())
            .expect("a page has a moment")
    }

    /// It as the tab shows it: edited, kept, or as built.
    fn shown(&self) -> &Moment {
        self.draft.as_ref().unwrap_or_else(|| self.in_force())
    }
}

/// A theme's moments, and its book in force.
#[derive(Clone, Debug, PartialEq)]
struct Shelf {
    pages: Vec<Page>,
    book: Arc<Book>,
}

impl Shelf {
    fn of(splits: Vec<Split>, built: Option<Arc<Book>>) -> Shelf {
        let pages = (splits.into_iter())
            .map(|s| Page {
                name: s.name,
                under: s.under,
                kept: s.own,
                draft: None,
            })
            .collect();
        let mut shelf = Shelf {
            pages,
            book: Arc::default(),
        };
        shelf.book = built.unwrap_or_else(|| shelf.linked(None));
        shelf
    }

    /// Its moments in force linked into a book, the page at `draft` (if
    /// any) as edited.
    fn linked(&self, draft: Option<usize>) -> Arc<Book> {
        let moments = (self.pages.iter().enumerate())
            .map(|(k, p)| {
                if Some(k) == draft {
                    p.shown().clone()
                } else {
                    p.in_force().clone()
                }
            })
            .collect();
        Arc::new(Book::linked(moments))
    }
}

/// Every theme's moments (by [`THEMES`]' places), each edited, kept or as
/// built.
#[derive(Clone, Debug, PartialEq)]
pub struct MomentBooks {
    shelves: Vec<Shelf>,
}

impl Default for MomentBooks {
    /// None edited or kept: each theme's as built, its book the built-in
    /// one.
    fn default() -> MomentBooks {
        let themes = Themes::built_in();
        MomentBooks {
            shelves: (THEMES.iter())
                .map(|t| Shelf::of(split(&themes, t.name), Some(moment::shared(t.place()))))
                .collect(),
        }
    }
}

impl MomentBooks {
    /// The game's themes' moments as `themes` have them: each beneath the
    /// user's file, and the user's file over it, kept.
    pub fn of(themes: &Themes) -> MomentBooks {
        MomentBooks {
            shelves: (THEMES.iter())
                .map(|t| Shelf::of(split(themes, t.name), None))
                .collect(),
        }
    }

    fn shelf(&self, theme: &Theme) -> &Shelf {
        &self.shelves[theme.place().min(self.shelves.len() - 1)]
    }

    fn shelf_mut(&mut self, theme: &Theme) -> &mut Shelf {
        let last = self.shelves.len() - 1;
        &mut self.shelves[theme.place().min(last)]
    }

    /// `theme`'s moments' names, in their order.
    pub fn names(&self, theme: &Theme) -> impl Iterator<Item = &str> {
        self.shelf(theme).pages.iter().map(|p| p.name.as_str())
    }

    /// How many moments `theme` has.
    pub fn len(&self, theme: &Theme) -> usize {
        self.shelf(theme).pages.len()
    }

    /// `theme`'s moment at `k` as the tab shows it: edited, kept, or as
    /// built.
    pub fn moment(&self, theme: &Theme, k: usize) -> Option<&Moment> {
        self.shelf(theme).pages.get(k).map(Page::shown)
    }

    /// Where `theme`'s moment at `k` stands.
    pub fn status(&self, theme: &Theme, k: usize) -> PatchStatus {
        match self.shelf(theme).pages.get(k) {
            None => PatchStatus::AsBuilt,
            Some(p) => match (&p.kept, &p.draft) {
                (None, None) => PatchStatus::AsBuilt,
                (None, Some(_)) => PatchStatus::Edited,
                (Some(_), None) => PatchStatus::Kept,
                (Some(_), Some(_)) => PatchStatus::KeptEdited,
            },
        }
    }

    /// What the game plays in `theme`: each moment kept, else as built.
    pub fn book(&self, theme: &Theme) -> &Arc<Book> {
        &self.shelf(theme).book
    }

    /// The book the tab plays `theme`'s moment at `k` from (it as edited,
    /// the others in force) and its place there (none: it is not in it,
    /// playing one that is not there).
    pub fn playing(&self, theme: &Theme, k: usize) -> Option<(Arc<Book>, usize)> {
        let shelf = self.shelf(theme);
        let page = shelf.pages.get(k)?;
        let book = match page.draft {
            Some(_) => shelf.linked(Some(k)),
            None => Arc::clone(&shelf.book),
        };
        let place = book.find(&page.name)?;
        Some((book, place))
    }

    /// `theme`'s moment at `k` changed by `edit` (a draft of it; none left
    /// where it comes back to what plays): whether it changed, or why the
    /// edit was refused.
    pub fn edit(&mut self, theme: &Theme, k: usize, edit: &Edit) -> Result<bool, String> {
        let page = (self.shelf_mut(theme).pages.get_mut(k)).ok_or("no such moment")?;
        let mut draft = page.shown().clone();
        let changed = draft.apply(edit)?;
        page.draft = (draft != *page.in_force()).then_some(draft);
        Ok(changed)
    }

    /// `theme`'s moment at `k` kept as it is now (the book in force made
    /// anew): its name and what to write, or where it stands when there is
    /// nothing to (as built, or kept already).
    pub fn keep(&mut self, theme: &Theme, k: usize) -> Result<(String, Moment), PatchStatus> {
        let status = self.status(theme, k);
        if !matches!(status, PatchStatus::Edited | PatchStatus::KeptEdited) {
            return Err(status);
        }
        let shelf = self.shelf_mut(theme);
        let page = &mut shelf.pages[k];
        let kept = page.draft.take().expect("an edited moment has a draft");
        page.kept = Some(kept.clone());
        let name = page.name.clone();
        shelf.book = shelf.linked(None);
        Ok((name, kept))
    }

    /// `theme`'s moment at `k` back as built, its draft and what was kept
    /// of it forgotten: its name and whether something was kept (none: it
    /// was as built, or the user's alone).
    pub fn revert(&mut self, theme: &Theme, k: usize) -> Option<(String, bool)> {
        let shelf = self.shelf_mut(theme);
        let page = shelf.pages.get_mut(k)?;
        if page.under.is_none() || (page.kept.is_none() && page.draft.is_none()) {
            return None;
        }
        page.draft = None;
        let kept = page.kept.take().is_some();
        let name = page.name.clone();
        if kept {
            shelf.book = shelf.linked(None);
        }
        Some((name, kept))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moment::edit::Edit;
    use crate::moment::Lands;
    use crate::theme::{CLASSIC, HALLOWEEN};

    /// An edit is a draft of its theme's moment alone, not what the game
    /// plays; kept, the book in force has it; reverted, as built again;
    /// the tab's Play plays the draft.
    #[test]
    fn a_moment_is_edited_kept_and_reverted_by_theme() {
        let mut books = MomentBooks::default();
        let zap = books.names(&CLASSIC).position(|n| n == "zap").unwrap();
        let built = books.moment(&CLASSIC, zap).unwrap().clone();
        assert!(Arc::ptr_eq(
            books.book(&CLASSIC),
            &moment::shared(CLASSIC.place())
        ));
        assert_eq!(
            books.edit(&CLASSIC, zap, &Edit::Lands(Lands::Beat)),
            Ok(true)
        );
        assert_eq!(books.status(&CLASSIC, zap), PatchStatus::Edited);
        assert_eq!(books.status(&HALLOWEEN, zap), PatchStatus::AsBuilt);
        assert_eq!(books.book(&CLASSIC).named("zap"), Some(&built));
        let (book, place) = books.playing(&CLASSIC, zap).unwrap();
        assert_eq!(book.at(place).lands, Lands::Beat);
        let (name, kept) = books.keep(&CLASSIC, zap).unwrap();
        assert_eq!((name.as_str(), kept.lands), ("zap", Lands::Beat));
        assert_eq!(books.keep(&CLASSIC, zap), Err(PatchStatus::Kept));
        assert_eq!(
            books.book(&CLASSIC).named("zap").unwrap().lands,
            Lands::Beat
        );
        // Edited back to what is kept: no draft.
        books.edit(&CLASSIC, zap, &Edit::Lands(Lands::Now)).unwrap();
        assert_eq!(books.status(&CLASSIC, zap), PatchStatus::KeptEdited);
        books
            .edit(&CLASSIC, zap, &Edit::Lands(Lands::Beat))
            .unwrap();
        assert_eq!(books.status(&CLASSIC, zap), PatchStatus::Kept);
        assert_eq!(books.revert(&CLASSIC, zap), Some(("zap".into(), true)));
        assert_eq!(books.revert(&CLASSIC, zap), None);
        assert_eq!(books.book(&CLASSIC).named("zap"), Some(&built));
        assert!(books.edit(&CLASSIC, 999, &Edit::Lands(Lands::Now)).is_err());
    }
}
