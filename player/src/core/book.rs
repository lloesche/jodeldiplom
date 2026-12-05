//! A library's items as the window edits them ([`Book`]), by name: each
//! item beneath the user's file (as built; none: the user's own), what is
//! kept of it (the user's file), and what is edited and not kept yet. The
//! instruments' patches are one ([`InstrumentBook`]: the Synth tab edits,
//! keeps and reverts them, and the game plays each as the book has it,
//! edits heard at once), the jingles another ([`JingleBook`]: the
//! sequencer's; the game plays each kept or as built, a draft heard on its
//! Play alone), the looks a third ([`LookBook`]: the Shader tab's, by id;
//! the built-in presets beneath, the user's kept presets over them or their
//! own, written by [`crate::store::looks`]). The instruments' layers are a
//! fourth ([`LayerBook`]: each instrument's layers by name, none for a
//! patch alone; the Synth tab adds, takes out, moves and swaps them). The
//! library writes what is kept
//! ([`crate::store::library`]) and the book is read again once it has
//! ([`Book::reloaded`]); its revision says when anything changed. Every
//! edit (an edit, an edit dropped, one set back as built) is noted in the
//! history as it is made ([`crate::core::history`]): undone, the item's
//! value is put back as its edit ([`Book::put`]).
//!
//! A book may hold a **draft**: an item the library does not have yet,
//! nothing beneath it and nothing kept ([`Book::draft`]: a layer made new
//! on the Synth tab, an instrument of the user's own once it is saved). Its
//! making is a step of the history ([`InstrumentBook::draft`]); it belongs
//! to the layers that name it, taken out (a step too) once none does
//! ([`InstrumentBook::drop_drafts`]); an edit of it is never dropped
//! (there is nothing beneath it to drop it to). It is carried over every
//! reload, the library not having it, until an item of its name is read.

use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use jodel_looks::{presets, Look};
use jodel_synth::Patch;

use super::history::{History, Recorded, Snapshot};
use crate::instruments::{Instrument, Instruments};
use crate::jingle::{Jingle, JingleSet, Jingles};
use crate::library::{next_revision, Collection, Item, Origin};

/// Where an item stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// As built.
    AsBuilt,
    /// Edited, nothing kept.
    Edited,
    /// Kept, as it is (the user's own: as it is in its file).
    Kept,
    /// Kept, and edited since.
    KeptEdited,
}

impl Status {
    /// It said.
    pub fn name(self) -> &'static str {
        match self {
            Status::AsBuilt => "as built",
            Status::Edited => "edited",
            Status::Kept => "kept",
            Status::KeptEdited => "kept, edited since",
        }
    }

    /// Whether it has an edit not kept yet.
    pub fn is_edited(self) -> bool {
        matches!(self, Status::Edited | Status::KeptEdited)
    }
}

/// What setting a built-in item back as built takes away.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loss {
    /// Its edits not saved yet.
    pub unsaved: bool,
    /// The user's file over it.
    pub saved: bool,
}

impl Loss {
    /// Whether it takes anything (none: as built, or the user's own).
    pub fn any(self) -> bool {
        self.unsaved || self.saved
    }

    /// What this and `other` take together (a layered instrument's
    /// layers).
    pub fn with(self, other: Loss) -> Loss {
        Loss {
            unsaved: self.unsaved || other.unsaved,
            saved: self.saved || other.saved,
        }
    }
}

/// An item: beneath the user's file, the user's file, the edit.
#[derive(Clone, Debug, PartialEq)]
struct Page<V> {
    /// As built; none for the user's own.
    beneath: Option<V>,
    /// What the user's file holds, read over it.
    kept: Option<V>,
    /// What it is edited to, not kept yet.
    edited: Option<V>,
}

impl<V> Page<V> {
    /// A built-in item, as built.
    fn built(value: V) -> Page<V> {
        Page {
            beneath: Some(value),
            kept: None,
            edited: None,
        }
    }

    /// The user's own item, as its file holds it.
    fn own(value: V) -> Page<V> {
        Page {
            beneath: None,
            kept: Some(value),
            edited: None,
        }
    }

    /// It as kept or built.
    fn stored(&self) -> Option<&V> {
        self.kept.as_ref().or(self.beneath.as_ref())
    }

    /// Whether it is a draft: nothing beneath it, nothing kept.
    fn is_draft(&self) -> bool {
        self.beneath.is_none() && self.kept.is_none()
    }
}

/// A library's items (each as a `V`), edited or kept, by their names.
#[derive(Clone, Debug, PartialEq)]
pub struct Book<V> {
    pages: Arc<BTreeMap<String, Page<V>>>,
    /// Its revision: new at every change, never one another book had.
    revision: u64,
    /// Its revision of what is stored (kept or built): new where that
    /// changes (a keep, a revert, a reload), not at an edit.
    stored_revision: u64,
}

/// The instruments' patches (a layered instrument has none of its own).
pub type InstrumentBook = Book<Patch>;

/// The instruments' layers, by their instruments' names, in order: every
/// instrument has a page, a layered one's its layers' names. An empty list
/// means **a patch alone** (never a layered instrument of no layers: the
/// tab keeps one layer at least, and the library refuses to write a layered
/// file of none, [`crate::library::Item::whole`]); a patch's page is there
/// so that making it layered is an edit like any other.
/// [`LayerBook::layered`] reads it so.
pub type LayerBook = Book<Vec<String>>;

/// The jingles.
pub type JingleBook = Book<Jingle>;

/// The looks, by id: the built-in presets (and every pass as a look of its
/// own), the user's kept presets over them or their own.
pub type LookBook = Book<Look>;

/// The patch of an instrument, if it is one.
fn patch_of(i: Instrument) -> Option<Patch> {
    i.patch().copied()
}

/// The built-in instruments' book.
static INSTRUMENTS: LazyLock<InstrumentBook> =
    LazyLock::new(|| Book::load(&Instruments::built_in(), patch_of));

/// The built-in instruments' layers.
static LAYERS: LazyLock<LayerBook> = LazyLock::new(|| LayerBook::read(&Instruments::built_in()));

/// The built-in jingles' book.
static JINGLES: LazyLock<JingleBook> = LazyLock::new(|| Book::load(&Jingles::built_in(), Some));

/// The built-in looks' book.
static LOOKS: LazyLock<LookBook> = LazyLock::new(|| {
    let built = (presets::families().iter())
        .chain(presets::pass_families())
        .flat_map(|f| f.looks.iter())
        .map(|l| (l.id.clone(), l.clone()));
    Book::of(built, [])
});

impl Default for LookBook {
    /// The built-in looks, as built.
    fn default() -> LookBook {
        LOOKS.renewed()
    }
}

impl Default for InstrumentBook {
    /// The built-in instruments, as built.
    fn default() -> InstrumentBook {
        INSTRUMENTS.renewed()
    }
}

impl Default for JingleBook {
    /// The built-in jingles, as built.
    fn default() -> JingleBook {
        JINGLES.renewed()
    }
}

impl Default for LayerBook {
    /// The built-in instruments' layers, as built.
    fn default() -> LayerBook {
        LAYERS.renewed()
    }
}

impl<V: Clone + PartialEq> Book<V> {
    /// Every item of `items` as it is read, each made a `V` by `value`
    /// (none: not in the book): beneath the user's file (as built), and the
    /// user's file.
    pub fn load<T: Item>(items: &Collection<T>, value: impl Fn(T) -> Option<V>) -> Book<V> {
        let (mut built, mut kept) = (Vec::new(), Vec::new());
        for entry in items.list() {
            let (b, mine) = items.split(&entry.name);
            built.extend(b.and_then(&value).map(|v| (entry.name.clone(), v)));
            kept.extend(mine.and_then(&value).map(|v| (entry.name, v)));
        }
        Book::of(built, kept)
    }
    /// The items `built` (each name's value as built) with `kept` (what the
    /// user's files hold) over them, or their own where nothing is built
    /// under their names: a library that is not a [`Collection`].
    fn of(
        built: impl IntoIterator<Item = (String, V)>,
        kept: impl IntoIterator<Item = (String, V)>,
    ) -> Book<V> {
        let mut pages: BTreeMap<String, Page<V>> = (built.into_iter())
            .map(|(name, v)| (name, Page::built(v)))
            .collect();
        for (name, v) in kept {
            match pages.entry(name) {
                Entry::Occupied(mut page) => page.get_mut().kept = Some(v),
                Entry::Vacant(page) => {
                    page.insert(Page::own(v));
                }
            }
        }
        Book {
            pages: Arc::new(pages),
            revision: next_revision(),
            stored_revision: next_revision(),
        }
    }

    /// The same, under revisions of its own (what is made of another book
    /// with these items is made again of it).
    fn renewed(&self) -> Book<V> {
        Book {
            pages: Arc::clone(&self.pages),
            revision: next_revision(),
            stored_revision: next_revision(),
        }
    }

    /// `fresh` (the book as read from disk after the library changed) with
    /// what this one has that is not on disk carried over, where its item
    /// is still there: each edit not kept yet, and a keep the disk does not
    /// hold (not written yet, or failed) as an edit: a keep is a keep once
    /// it is on disk. A draft is carried over while no item of its name is
    /// read (one read is another's: a draft saved is kept first).
    pub fn carried_onto(&self, mut fresh: Book<V>) -> Book<V> {
        let pages = Arc::make_mut(&mut fresh.pages);
        for (name, was) in self.pages.iter() {
            let draft = was.is_draft() && was.edited.is_some();
            let Some(now) = pages.get_mut(name) else {
                if draft {
                    pages.insert(name.clone(), was.clone());
                }
                continue;
            };
            if draft && now.stored().is_some() {
                continue;
            }
            let carried = match (&was.edited, &was.kept) {
                (Some(edit), _) => Some(edit.clone()),
                (None, Some(kept)) if now.kept.as_ref() != Some(kept) => Some(kept.clone()),
                _ => None,
            };
            now.edited = carried.filter(|v| Some(v) != now.stored());
        }
        fresh
    }

    /// Every item's name, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.pages.keys().map(String::as_str)
    }

    /// The item `name`: edited, kept, or as built; none if the book has no
    /// such item.
    pub fn get(&self, name: &str) -> Option<&V> {
        let page = self.pages.get(name)?;
        page.edited.as_ref().or(page.stored())
    }

    /// The item `name` kept, or as built: what plays where edits are not
    /// heard yet.
    pub fn stored(&self, name: &str) -> Option<&V> {
        self.pages.get(name)?.stored()
    }

    /// The item `name` as built: what "As built" goes back to (none: it is
    /// the user's own, or none).
    pub fn beneath(&self, name: &str) -> Option<&V> {
        self.pages.get(name)?.beneath.as_ref()
    }

    /// What is kept of the item `name` (the user's file), if anything.
    pub fn kept(&self, name: &str) -> Option<&V> {
        self.pages.get(name)?.kept.as_ref()
    }

    /// Where the item `name` stands.
    pub fn status(&self, name: &str) -> Status {
        let Some(page) = self.pages.get(name) else {
            return Status::AsBuilt;
        };
        match (page.kept.is_some(), page.edited.is_some()) {
            (false, false) => Status::AsBuilt,
            (false, true) => Status::Edited,
            (true, false) => Status::Kept,
            (true, true) => Status::KeptEdited,
        }
    }

    /// Whether nothing is edited or kept over a built-in item.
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

    /// Its revision of what is stored (each item kept, or as built): new at
    /// a keep, a revert of something kept and a reload, never at an edit;
    /// what plays the stored items alone (the game) looks again when it
    /// moves.
    pub fn stored_revision(&self) -> u64 {
        self.stored_revision
    }

    /// What setting the item `name` back as built takes away (`origin`:
    /// where the library's list has it from, if it lists it): nothing for
    /// the user's own.
    pub fn loss(&self, name: &str, origin: Option<Origin>) -> Loss {
        let built_in = self.beneath(name).is_some() || origin.is_some_and(|o| o != Origin::Own);
        if !built_in {
            return Loss::default();
        }
        Loss {
            unsaved: self.status(name).is_edited(),
            saved: self.kept(name).is_some() || origin == Some(Origin::Edited),
        }
    }

    /// The item `name` edited to `value` (none made of one that is as it
    /// is kept or built), recorded nowhere: what an undo puts back
    /// ([`crate::core::history::restore`]); whether it changed.
    pub(crate) fn put(&mut self, name: &str, value: V) -> bool {
        if self.get(name) == Some(&value) {
            return false;
        }
        let Some(page) = Arc::make_mut(&mut self.pages).get_mut(name) else {
            return false;
        };
        page.edited = (Some(&value) != page.stored()).then_some(value);
        self.revision = next_revision();
        true
    }

    /// A new item `name`, `value`, the library does not have yet: a draft
    /// (an edit with nothing beneath it, nothing kept), recorded nowhere
    /// (what an undo puts back: [`InstrumentBook::draft`] records it); none
    /// made where the book has an item of that name. Whether it was made.
    pub(crate) fn put_draft(&mut self, name: &str, value: V) -> bool {
        if self.get(name).is_some() {
            return false;
        }
        let page = Page {
            beneath: None,
            kept: None,
            edited: Some(value),
        };
        Arc::make_mut(&mut self.pages).insert(name.to_owned(), page);
        self.revision = next_revision();
        true
    }

    /// Whether the item `name` is a draft ([`Book::put_draft`]).
    pub fn is_draft(&self, name: &str) -> bool {
        self.pages.get(name).is_some_and(Page::is_draft)
    }

    /// The draft `name` taken out of the book, recorded nowhere: its value,
    /// if it was one (an item of the library is never taken out).
    pub(crate) fn take_draft(&mut self, name: &str) -> Option<V> {
        if !self.is_draft(name) {
            return None;
        }
        let page = Arc::make_mut(&mut self.pages).remove(name)?;
        self.revision = next_revision();
        page.edited
    }

    /// The names of its drafts.
    pub fn drafts(&self) -> Vec<String> {
        (self.pages.iter())
            .filter(|(_, p)| p.is_draft())
            .map(|(n, _)| n.clone())
            .collect()
    }

    /// The item `name` kept as it is now: what to write, or where it stands
    /// when there is nothing to (as built, or kept already). A draft stays
    /// one until the library is read with it ([`Book::carried_onto`]): one
    /// whose write fails is still there, not kept.
    pub fn keep(&mut self, name: &str) -> Result<V, Status> {
        let status = self.status(name);
        if self.is_draft(name) {
            return self.get(name).cloned().ok_or(status);
        }
        let edited = self.pages.get(name).and_then(|p| p.edited.clone());
        let (Some(value), Some(page)) = (edited, Arc::make_mut(&mut self.pages).get_mut(name))
        else {
            return Err(status);
        };
        page.kept = Some(value.clone());
        page.edited = None;
        self.revision = next_revision();
        self.stored_revision = next_revision();
        Ok(value)
    }
}

/// The edits, each noted in the history as it is made (one step an
/// action, [`History::close`]): what can be undone.
impl<V: Recorded> Book<V> {
    /// The item `name` edited to `value` (none made of one that is as it
    /// is kept or built); whether it changed.
    pub fn set(&mut self, history: &mut History, name: &str, value: V) -> bool {
        let before = self.get(name).cloned();
        let changed = self.put(name, value);
        self.noted(history, name, before);
        changed
    }

    /// The item `name` changed by `change` (none made of a change that
    /// leaves it as kept or built).
    pub fn edit(&mut self, history: &mut History, name: &str, change: impl FnOnce(&mut V)) {
        let Some(mut value) = self.get(name).cloned() else {
            return;
        };
        change(&mut value);
        self.set(history, name, value);
    }

    /// The item `name`'s edit not kept yet dropped: it is as kept, or as
    /// built, again; whether there was one (a draft has nothing to go back
    /// to: it stays).
    pub fn discard(&mut self, history: &mut History, name: &str) -> bool {
        if (self.pages.get(name)).is_none_or(|p| p.edited.is_none() || p.is_draft()) {
            return false;
        }
        let before = self.get(name).cloned();
        if let Some(page) = Arc::make_mut(&mut self.pages).get_mut(name) {
            page.edited = None;
        }
        self.revision = next_revision();
        self.noted(history, name, before);
        true
    }

    /// The item `name` back to as built, what was kept of it forgotten:
    /// whether something was kept (none: it was as built). The user's own
    /// item has nothing beneath it: its edit alone goes (nothing kept is
    /// forgotten). Undone, it comes back as an edit (the file stays gone
    /// until it is saved).
    pub fn revert(&mut self, history: &mut History, name: &str) -> Option<bool> {
        let before = self.get(name).cloned();
        let page = self.pages.get(name)?;
        let own = page.beneath.is_none();
        let kept = page.kept.is_some();
        if (page.edited.is_none() && (own || !kept)) || page.is_draft() {
            return None;
        }
        let at = Arc::make_mut(&mut self.pages).get_mut(name)?;
        at.edited = None;
        if !own {
            at.kept = None;
        }
        self.revision = next_revision();
        if !own && kept {
            self.stored_revision = next_revision();
        }
        self.noted(history, name, before);
        Some(!own && kept)
    }

    /// The item `name`'s change since it was `before`, if it changed,
    /// noted in `history`.
    fn noted(&self, history: &mut History, name: &str, before: Option<V>) {
        let (Some(before), Some(after)) = (before, self.get(name)) else {
            return;
        };
        if before != *after {
            history.note(V::snapshot(name, before), V::snapshot(name, after.clone()));
        }
    }
}

impl InstrumentBook {
    /// The book read again from `instruments` (after the library changed),
    /// what this one has that is not on disk carried over
    /// ([`Book::carried_onto`]).
    pub fn reloaded(&self, instruments: &Instruments) -> InstrumentBook {
        self.carried_onto(Book::load(instruments, patch_of))
    }

    /// The instrument `name`'s patch: edited, kept, or as built.
    pub fn patch(&self, name: &str) -> Option<Patch> {
        self.get(name).copied()
    }

    /// A new layer's patch `patch` made a draft named `name` (none made
    /// where the book has that name), noted in `history`: undone, it is
    /// gone again; whether it was made.
    pub(crate) fn draft(&mut self, history: &mut History, name: &str, patch: Patch) -> bool {
        let made = self.put_draft(name, patch);
        if made {
            history.note(
                Snapshot::Instrument {
                    name: name.to_owned(),
                    patch: None,
                },
                Patch::snapshot(name, patch),
            );
        }
        made
    }

    /// Every draft no layers name (`named` says which are) taken out,
    /// each noted in `history`: undone, it is back. A new layer belongs to
    /// the layers that name it, so none outlives them (nor holds its name).
    pub(crate) fn drop_drafts(&mut self, history: &mut History, named: impl Fn(&str) -> bool) {
        for name in self.drafts() {
            if named(&name) {
                continue;
            }
            if let Some(patch) = self.take_draft(&name) {
                let gone = Snapshot::Instrument {
                    name: name.clone(),
                    patch: None,
                };
                history.note(Patch::snapshot(&name, patch), gone);
            }
        }
    }

    /// What the instrument `name` strikes, each by its instrument's name,
    /// with its patch as the book has it: a layered one's each layer as
    /// `layers` has them, edited or not (one that is no patch here: none);
    /// a patch's (a draft's too) itself; none at all for one neither has.
    pub fn struck(&self, layers: &LayerBook, name: &str) -> Vec<(String, Option<Patch>)> {
        let names: Vec<&str> = match layers.layered(name) {
            Some(l) => l.iter().map(String::as_str).collect(),
            None if self.get(name).is_some() => vec![name],
            None => Vec::new(),
        };
        (names.into_iter())
            .map(|n| (n.to_owned(), self.patch(n)))
            .collect()
    }
}

impl LayerBook {
    /// Every instrument of `instruments`' layers as read: a layered one's
    /// names, a patch's none; beneath the user's file (as built), and the
    /// user's file (a built-in patch's edit, a patch too, is none here:
    /// its layers are as built).
    pub fn read(instruments: &Instruments) -> LayerBook {
        let layers = |i: Instrument| match i {
            Instrument::Layers(names) => names,
            Instrument::Patch(_) => Vec::new(),
        };
        let (mut built, mut kept) = (Vec::new(), Vec::new());
        for entry in instruments.list() {
            let (b, mine) = instruments.split(&entry.name);
            let built_in = b.is_some();
            built.extend(b.map(layers).map(|l| (entry.name.clone(), l)));
            let mine = mine.map(layers).filter(|l| !built_in || !l.is_empty());
            kept.extend(mine.map(|l| (entry.name, l)));
        }
        Book::of(built, kept)
    }

    /// The book read again from `instruments` (after the library changed),
    /// what this one has that is not on disk carried over
    /// ([`Book::carried_onto`]).
    pub fn reloaded(&self, instruments: &Instruments) -> LayerBook {
        self.carried_onto(LayerBook::read(instruments))
    }

    /// The instrument `name`'s layers as the book has them (edited, kept or
    /// as built), if it is layered (a patch alone: none).
    pub fn layered(&self, name: &str) -> Option<&[String]> {
        self.get(name).filter(|l| !l.is_empty()).map(Vec::as_slice)
    }

    /// Whether any instrument's layers (as the book has them, edits too)
    /// hold `name`.
    pub fn names_it(&self, name: &str) -> bool {
        (self.names()).any(|n| self.layered(n).is_some_and(|l| l.iter().any(|m| m == name)))
    }

    /// The instruments whose layers (as the book has them, edits too) hold
    /// `name`, in their names' order.
    pub fn users(&self, name: &str) -> Vec<String> {
        (self.names())
            .filter(|n| self.layered(n).is_some_and(|l| l.iter().any(|m| m == name)))
            .map(str::to_owned)
            .collect()
    }
}

impl JingleBook {
    /// The book read again from `jingles` (after the library changed),
    /// what this one has that is not on disk carried over
    /// ([`Book::carried_onto`]).
    pub fn reloaded(&self, jingles: &Jingles) -> JingleBook {
        self.carried_onto(Book::load(jingles, Some))
    }

    /// Each edit not kept yet that plays the instrument `from` made to
    /// play `to` in its place (the instrument renamed: the library renamed
    /// it in the user's files, [`crate::jingle::rename_instrument`]); one
    /// that is then as kept or built is an edit no more.
    pub fn rename_instrument(&mut self, from: &str, to: &str) {
        let plays = |j: &Jingle| j.instruments().contains(&from);
        if !(self.pages.values()).any(|p| p.edited.as_ref().is_some_and(plays)) {
            return;
        }
        for page in Arc::make_mut(&mut self.pages).values_mut() {
            let Some(draft) = page.edited.as_mut().filter(|j| plays(j)) else {
                continue;
            };
            draft.rename_instrument(from, to);
            if page.edited.as_ref() == page.stored() {
                page.edited = None;
            }
        }
        self.revision = next_revision();
    }

    /// The jingles as the game plays them (each kept, else as built), put
    /// together; with `draft` (a name) that one as edited.
    pub fn set_of(&self, draft: Option<&str>) -> JingleSet {
        let jingles = (self.pages.iter())
            .filter_map(|(name, page)| {
                let shown = (Some(name.as_str()) == draft)
                    .then_some(page.edited.as_ref())
                    .flatten();
                shown.or(page.stored()).cloned()
            })
            .collect();
        JingleSet::linked(jingles)
    }
}

impl LookBook {
    /// The book with `kept` (the looks kept in the data folder, as
    /// [`crate::store::looks::load_all`] reads them) over the built-in
    /// ones, what this one has that is not on disk carried over
    /// ([`Book::carried_onto`]).
    pub fn reloaded(&self, kept: Vec<Look>) -> LookBook {
        let built = LOOKS.pages.iter().filter_map(|(id, p)| {
            let look = p.beneath.clone()?;
            Some((id.clone(), look))
        });
        let kept = kept.into_iter().map(|l| (l.id.clone(), l));
        self.carried_onto(Book::of(built, kept))
    }
}

#[cfg(test)]
mod tests;
