//! The game's moments as the Themes tab's sequencer edits them and the
//! user's themes keep them ([`MomentBooks`]): by a theme and a moment's
//! name, each what the theme's layers have beneath the user's file (as
//! built), unless it is kept (the user's file) or edited (a draft, heard
//! on the tab's Play, not yet in the game). A moment the user's theme has
//! alone (nothing beneath it) is its own: kept is its file, and "As
//! built" only drops its draft. The book in force of each theme (each
//! moment kept, else as built: [`MomentBooks::book`]) is what the game's
//! conductor plays ([`crate::sfx`]); keeping or forgetting a moment makes
//! it anew. The files are read and written by [`crate::themes::moments`].

use std::sync::{Arc, LazyLock};

use crate::moment::edit::Edit;
use crate::moment::{Book, Moment};
use crate::sounds::Sounds;
use crate::theme::{Theme, THEMES};
use crate::themes::moments::{split, Split};
use crate::themes::roles::RoleBank;
use crate::themes::Themes;

/// Where a moment stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// As built (the theme's layers beneath the user's file).
    AsBuilt,
    /// The user's theme's alone: nothing beneath it.
    Own,
    /// Edited, nothing kept.
    Edited,
    /// Kept, as it is.
    Kept,
    /// Kept (or the user's own), edited since.
    KeptEdited,
}

impl Status {
    /// It said.
    pub fn name(self) -> &'static str {
        match self {
            Status::AsBuilt => "as built",
            Status::Own => "the theme's own",
            Status::Edited => "edited",
            Status::Kept => "kept",
            Status::KeptEdited => "kept, edited since",
        }
    }

    /// Whether there is a draft to keep.
    pub fn edited(self) -> bool {
        matches!(self, Status::Edited | Status::KeptEdited)
    }
}

/// A moment of a theme: what it stands on, what is kept, its draft.
#[derive(Clone, Debug, PartialEq)]
struct Page {
    name: String,
    /// What stands beneath the user's file; the user's own file where
    /// there is nothing beneath it ([`Page::own`]).
    base: Moment,
    /// Whether `base` is the user's own file (nothing beneath it).
    own: bool,
    /// The user's file over `base`.
    kept: Option<Moment>,
    /// As edited, not kept.
    draft: Option<Moment>,
}

impl Page {
    /// The page of `s`, if it has a moment.
    fn of(s: Split) -> Option<Page> {
        let (base, own, kept) = match (s.under, s.own) {
            (Some(under), kept) => (under, false, kept),
            (None, Some(own)) => (own, true, None),
            (None, None) => return None,
        };
        Some(Page {
            name: s.name,
            base,
            own,
            kept,
            draft: None,
        })
    }

    /// It as the game plays it: kept, else as built.
    fn in_force(&self) -> &Moment {
        self.kept.as_ref().unwrap_or(&self.base)
    }

    /// It as the tab shows it: edited, kept, or as built.
    fn shown(&self) -> &Moment {
        self.draft.as_ref().unwrap_or_else(|| self.in_force())
    }

    fn status(&self) -> Status {
        match (self.kept.is_some() || self.own, self.draft.is_some()) {
            (false, false) => Status::AsBuilt,
            (false, true) => Status::Edited,
            (true, true) => Status::KeptEdited,
            (true, false) if self.own => Status::Own,
            (true, false) => Status::Kept,
        }
    }
}

/// A theme's moments, and its book in force.
#[derive(Clone, Debug, PartialEq)]
struct Shelf {
    pages: Vec<Page>,
    book: Arc<Book>,
}

impl Shelf {
    fn of(splits: Vec<Split>) -> Shelf {
        let pages: Vec<Page> = splits.into_iter().filter_map(Page::of).collect();
        let book = linked(&pages, None);
        Shelf { pages, book }
    }
}

/// `pages`' moments in force linked into a book, the page at `draft` (if
/// any) as edited.
fn linked(pages: &[Page], draft: Option<usize>) -> Arc<Book> {
    let moments = (pages.iter().enumerate())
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

/// Every theme's moments (by [`THEMES`]' places), each edited, kept or as
/// built.
#[derive(Clone, Debug, PartialEq)]
pub struct MomentBooks {
    shelves: Vec<Shelf>,
}

/// The built-in themes' moments, read once.
static BUILT_IN: LazyLock<MomentBooks> =
    LazyLock::new(|| MomentBooks::of(&Themes::built_in(), &Sounds::built_in()));

impl Default for MomentBooks {
    /// None edited or kept: each theme's as built.
    fn default() -> MomentBooks {
        BUILT_IN.clone()
    }
}

impl MomentBooks {
    /// The game's themes' moments as `themes` have them: each beneath the
    /// user's file, and the user's file over it, kept; their layered
    /// instruments played on `sounds`.
    pub fn of(themes: &Themes, sounds: &Sounds) -> MomentBooks {
        MomentBooks {
            shelves: (THEMES.iter())
                .map(|t| Shelf::of(split(themes, sounds, t.name)))
                .collect(),
        }
    }

    /// The same moments, their layered instruments found again as `roles`
    /// has them (the themes' mappings changed: [`RoleBank::layered`]), each
    /// theme's book linked again; nothing is read from disk, so nothing
    /// kept, forgotten or edited is touched.
    pub fn relinked(&self, roles: &RoleBank) -> MomentBooks {
        let mut books = self.clone();
        for (shelf, theme) in books.shelves.iter_mut().zip(THEMES.iter()) {
            let layers = |name: &str| roles.layered(theme, name).map(<[_]>::to_vec);
            for page in &mut shelf.pages {
                let moments = [
                    Some(&mut page.base),
                    page.kept.as_mut(),
                    page.draft.as_mut(),
                ];
                for moment in moments.into_iter().flatten() {
                    moment.refind_instruments(layers);
                }
            }
            shelf.book = linked(&shelf.pages, None);
        }
        books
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
    pub fn status(&self, theme: &Theme, k: usize) -> Status {
        self.shelf(theme)
            .pages
            .get(k)
            .map_or(Status::AsBuilt, Page::status)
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
            Some(_) => linked(&shelf.pages, Some(k)),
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
        let next = page.shown().applied(edit)?;
        let changed = next != *page.shown();
        page.draft = (next != *page.in_force()).then_some(next);
        Ok(changed)
    }

    /// `theme`'s moment at `k` kept as it is now (the book in force made
    /// anew): its name and what to write, or where it stands when there is
    /// nothing to.
    pub fn keep(&mut self, theme: &Theme, k: usize) -> Result<(String, Moment), Status> {
        let shelf = self.shelf_mut(theme);
        let page = shelf.pages.get_mut(k).ok_or(Status::AsBuilt)?;
        let Some(draft) = page.draft.take() else {
            return Err(page.status());
        };
        if page.own {
            page.base = draft.clone();
        } else {
            page.kept = Some(draft.clone());
        }
        let name = page.name.clone();
        shelf.book = linked(&shelf.pages, None);
        Ok((name, draft))
    }

    /// `theme`'s moment at `k`'s draft dropped: back to what plays (kept,
    /// or as built). Its name; none where there was no draft.
    pub fn undo(&mut self, theme: &Theme, k: usize) -> Option<String> {
        let page = self.shelf_mut(theme).pages.get_mut(k)?;
        page.draft.take()?;
        Some(page.name.clone())
    }

    /// `theme`'s moment at `k` back as built: its draft dropped, and what
    /// was kept of it forgotten (a moment the user's own: its draft
    /// alone). Its name and whether a file of it is to go; none where it
    /// was as built already.
    pub fn revert(&mut self, theme: &Theme, k: usize) -> Option<(String, bool)> {
        let shelf = self.shelf_mut(theme);
        let page = shelf.pages.get_mut(k)?;
        if page.status() == Status::AsBuilt || page.status() == Status::Own {
            return None;
        }
        page.draft = None;
        let kept = page.kept.take().is_some();
        let name = page.name.clone();
        if kept {
            shelf.book = linked(&shelf.pages, None);
        }
        Some((name, kept))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moment::Lands;
    use crate::theme::{CLASSIC, HALLOWEEN};

    /// Undone, a draft is dropped and the kept moment stands again (still
    /// kept); with no draft there is nothing to undo.
    #[test]
    fn edits_are_undone_back_to_what_was_kept() {
        let mut books = MomentBooks::default();
        let zap = books.names(&CLASSIC).position(|n| n == "zap").unwrap();
        books
            .edit(&CLASSIC, zap, &Edit::Lands(Lands::Beat))
            .unwrap();
        books.keep(&CLASSIC, zap).unwrap();
        let kept = books.moment(&CLASSIC, zap).unwrap().clone();
        assert_eq!(books.undo(&CLASSIC, zap), None);
        books.edit(&CLASSIC, zap, &Edit::Lands(Lands::Now)).unwrap();
        assert_eq!(books.status(&CLASSIC, zap), Status::KeptEdited);
        assert_eq!(books.undo(&CLASSIC, zap), Some("zap".into()));
        assert_eq!(books.status(&CLASSIC, zap), Status::Kept);
        assert_eq!(books.moment(&CLASSIC, zap), Some(&kept));
    }

    /// An edit is a draft of its theme's moment alone, not what the game
    /// plays; kept, the book in force has it; reverted (kept and edited
    /// since), as built again; the tab's Play plays the draft.
    #[test]
    fn a_moment_is_edited_kept_and_reverted_by_theme() {
        let mut books = MomentBooks::default();
        let zap = books.names(&CLASSIC).position(|n| n == "zap").unwrap();
        let built = books.moment(&CLASSIC, zap).unwrap().clone();
        assert_eq!(
            books.edit(&CLASSIC, zap, &Edit::Lands(Lands::Beat)),
            Ok(true)
        );
        assert_eq!(books.status(&CLASSIC, zap), Status::Edited);
        assert_eq!(books.status(&HALLOWEEN, zap), Status::AsBuilt);
        assert_eq!(books.book(&CLASSIC).named("zap"), Some(&built));
        let (book, place) = books.playing(&CLASSIC, zap).unwrap();
        assert_eq!(book.at(place).lands, Lands::Beat);
        let (name, kept) = books.keep(&CLASSIC, zap).unwrap();
        assert_eq!((name.as_str(), kept.lands), ("zap", Lands::Beat));
        assert_eq!(books.keep(&CLASSIC, zap), Err(Status::Kept));
        assert_eq!(
            books.book(&CLASSIC).named("zap").unwrap().lands,
            Lands::Beat
        );
        // Edited back to what is kept: no draft.
        books.edit(&CLASSIC, zap, &Edit::Lands(Lands::Now)).unwrap();
        assert_eq!(books.status(&CLASSIC, zap), Status::KeptEdited);
        books
            .edit(&CLASSIC, zap, &Edit::Lands(Lands::Beat))
            .unwrap();
        assert_eq!(books.status(&CLASSIC, zap), Status::Kept);
        // Kept and edited since: as built goes back past both.
        books
            .edit(&CLASSIC, zap, &Edit::Lands(Lands::Downbeat))
            .unwrap();
        assert_eq!(books.revert(&CLASSIC, zap), Some(("zap".into(), true)));
        assert_eq!(books.status(&CLASSIC, zap), Status::AsBuilt);
        assert_eq!(books.revert(&CLASSIC, zap), None);
        assert_eq!(books.book(&CLASSIC).named("zap"), Some(&built));
        assert!(books.edit(&CLASSIC, 999, &Edit::Lands(Lands::Now)).is_err());
    }

    /// A moment the user's theme has alone stands as its own: keeping a
    /// draft of it makes that its own, as built drops the draft alone.
    #[test]
    fn a_moment_of_the_user_s_own_is_kept_as_its_own() {
        let dir = jodel_testkit::TempDir::new("moments-own");
        let user = dir.join("themes");
        let text = "lands = \"now\"\n[[track]]\nkind = \"notes\"\ninstrument = \"Pop\"\nnotes = [{ degree = 1 }]\n";
        let file = crate::themes::user_file(&user, "classic", "moments/mine.toml").unwrap();
        durable::write_atomic(&file, text.as_bytes()).unwrap();
        let mut books = MomentBooks::of(&Themes::over(&user), &Sounds::built_in());
        let mine = books.names(&CLASSIC).position(|n| n == "mine").unwrap();
        assert_eq!(books.status(&CLASSIC, mine), Status::Own);
        assert!(books.book(&CLASSIC).named("mine").is_some());
        books
            .edit(&CLASSIC, mine, &Edit::Lands(Lands::Beat))
            .unwrap();
        assert_eq!(books.status(&CLASSIC, mine), Status::KeptEdited);
        assert_eq!(books.revert(&CLASSIC, mine), Some(("mine".into(), false)));
        assert_eq!(books.status(&CLASSIC, mine), Status::Own);
        books
            .edit(&CLASSIC, mine, &Edit::Lands(Lands::Beat))
            .unwrap();
        assert!(books.keep(&CLASSIC, mine).is_ok());
        assert_eq!(books.status(&CLASSIC, mine), Status::Own);
        assert_eq!(
            books.book(&CLASSIC).named("mine").unwrap().lands,
            Lands::Beat
        );
    }

    /// The user's kept moments are read with the theme's at the start (as
    /// the app does: [`MomentBooks::of`] over the user's themes), the game's
    /// book playing them.
    #[test]
    fn kept_moments_are_read_at_the_start() {
        let dir = jodel_testkit::TempDir::new("moments-start");
        let user = dir.join("themes");
        let mut books = MomentBooks::default();
        let zap = books.names(&CLASSIC).position(|n| n == "zap").unwrap();
        books
            .edit(&CLASSIC, zap, &Edit::Lands(Lands::Beat))
            .unwrap();
        let (name, kept) = books.keep(&CLASSIC, zap).unwrap();
        crate::themes::moments::save(&user, "classic", &name, Some(&kept)).unwrap();
        let read = MomentBooks::of(&Themes::over(&user), &Sounds::built_in());
        assert_eq!(read.status(&CLASSIC, zap), Status::Kept);
        assert_eq!(read.book(&CLASSIC).named("zap"), Some(&kept));
        assert_eq!(read.status(&HALLOWEEN, zap), Status::AsBuilt);
    }

    /// A theme's layered role mapped anew (the library changed) is played
    /// so by the moments in memory, kept and drafts alike, without reading
    /// them again.
    #[test]
    fn a_layered_role_mapped_anew_is_played_without_a_restart() {
        use crate::sfx::conductor::Atom;
        use crate::sounds::{Library, Sound};
        let dir = jodel_testkit::TempDir::new("moments-relinked");
        let data = crate::store::dirs::Data(dir.join("data"));
        let mut library = Library::open(data.sounds());
        library
            .save_as("Thin Brass", &Sound::Layers(vec!["BrassPd".into()]))
            .unwrap();
        crate::themes::roles::set_sound(&data.themes(), "classic", "Brass", Some("Thin Brass"))
            .unwrap();
        let roles = crate::themes::roles::load(&Themes::over(data.themes()), library.sounds());
        let brass = |books: &MomentBooks, theme: &Theme| -> Vec<Vec<Atom>> {
            (books.book(theme).moments.iter())
                .flat_map(|m| m.tracks().iter())
                .flat_map(|t| t.instruments())
                .filter(|i| i.name == "Brass")
                .map(|i| i.atoms.clone())
                .collect()
        };
        let books = MomentBooks::default();
        let was = brass(&books, &CLASSIC);
        assert!(!was.is_empty(), "a moment plays Brass");
        assert!(was.iter().all(|a| a == &[Atom::BrassSaw, Atom::BrassPd]));
        let now = books.relinked(&roles);
        assert!(brass(&now, &CLASSIC).iter().all(|a| a == &[Atom::BrassPd]));
        assert_eq!(brass(&now, &HALLOWEEN), brass(&books, &HALLOWEEN));
    }
}
