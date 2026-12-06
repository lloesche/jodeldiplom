//! The libraries' and the themes' tables' changes kept in the data folder
//! ([`LibraryStore`]): the user's instruments ([`crate::instruments`]) and
//! jingles ([`crate::jingle`]), and the swaps and events their themes name
//! them in ([`crate::themes::swaps`], [`crate::themes::events`]), on one
//! thread, in the order asked, so an item kept under a new name is there
//! before a theme names it, and an item renamed takes the themes' lines
//! naming it along (an instrument the user's jingles playing it too).

use std::path::PathBuf;

pub(crate) mod ids;

use crate::core::book::{InstrumentBook, JingleBook};
use crate::core::Action;
use crate::instruments::Instrument;
use crate::jingle::Jingle;
use crate::library::{Collection, Item, Library, LibraryError};
use crate::store::dirs::Data;
use crate::store::writer::Writer;
use crate::themes::catalog::Catalog;
use crate::themes::{events, swaps, Themes};
use crate::work::outbox::Outbox;

/// A change to one of the libraries' items.
#[derive(Clone, Debug, PartialEq)]
pub enum ItemJob<T> {
    /// Items kept as they are, each an edit of the built-in one of its
    /// name or the user's own, all of them or none
    /// ([`Library::save_all`]): one item ([`ItemJob::save`]), or a saved
    /// instrument with the copies (or the original) of its sounds it
    /// updates.
    Save {
        /// Each one's name, and it.
        items: Vec<(String, T)>,
    },
    /// An item kept under a name no item has ([`Library::save_as`]).
    SaveAs {
        /// The new name.
        name: String,
        /// It.
        item: T,
    },
    /// A built-in item set back as built ([`Library::revert`]).
    Revert {
        /// Its name.
        name: String,
    },
    /// The user's own item deleted ([`Library::delete`]).
    Delete {
        /// Its name.
        name: String,
    },
    /// The user's own item renamed ([`Library::rename`]), the user's
    /// themes' lines naming it with it (and an instrument's, the user's
    /// jingles playing it).
    Rename {
        /// Its name.
        from: String,
        /// Its new name.
        to: String,
    },
}

/// A change to a library or to a theme's tables.
#[derive(Clone, Debug, PartialEq)]
pub enum LibraryJob {
    /// One of the instruments'.
    Instrument(ItemJob<Instrument>),
    /// One of the jingles'.
    Jingle(ItemJob<Jingle>),
    /// A theme's instrument swapped, or its user's swap taken away
    /// (`None`: [`crate::themes::swaps::set`]).
    Swap {
        /// The theme.
        theme: String,
        /// The instrument.
        instrument: String,
        /// What it is swapped for.
        to: Option<String>,
    },
    /// A theme's event mapped to a jingle, or its user's line taken away
    /// (`None`: [`crate::themes::events::set`]).
    Event {
        /// The theme.
        theme: String,
        /// The event.
        event: String,
        /// The jingle.
        jingle: Option<String>,
    },
}

impl<T: Item> ItemJob<T> {
    /// The item `item` kept as the item `name`.
    pub fn save(name: &str, item: T) -> ItemJob<T> {
        ItemJob::Save {
            items: vec![(name.to_owned(), item)],
        }
    }

    /// Does it in `library`, a rename taking the lines naming the item in
    /// the user's themes along (`renamed`: from, to); what failed, said.
    fn run(
        self,
        library: &mut Library<T>,
        renamed: impl FnOnce(&str, &str) -> Result<(), Vec<String>>,
    ) -> Result<(), String> {
        let what = T::WHAT;
        let (done, failed) = match self {
            ItemJob::Save { items } => {
                let names: Vec<&str> = items.iter().map(|(n, _)| n.as_str()).collect();
                let failed = match names.as_slice() {
                    [one] => format!("The {what} {one} was not kept"),
                    all => format!("The {what}s {} were not kept", all.join(", ")),
                };
                (library.save_all(&items), failed)
            }
            ItemJob::SaveAs { name, item } => (
                library.save_as(&name, &item),
                format!("The {what} {name} was not kept"),
            ),
            ItemJob::Revert { name } => (
                library.revert(&name),
                format!("The {what} {name} was not set back"),
            ),
            ItemJob::Delete { name } => (
                library.delete(&name),
                format!("The {what} {name} was not deleted"),
            ),
            ItemJob::Rename { from, to } => {
                // The new name written, the themes' lines moved to it, then
                // the old one gone: a crash anywhere leaves every line
                // naming an item there is.
                let between = || renamed(&from, &to).map_err(LibraryError::Remap);
                let done = library.rename(&from, &to, between);
                (done, format!("The {what} {from} was not renamed"))
            }
        };
        done.map_err(|e| format!("{failed}: {e}"))
    }
}

/// The libraries the store writes, over the user's folders.
pub(crate) struct Libraries {
    /// The instruments.
    pub(crate) instruments: Library<Instrument>,
    /// The jingles.
    pub(crate) jingles: Library<Jingle>,
    /// The user's themes' folder.
    themes: PathBuf,
    /// The instruments' ids as the last pass left them.
    ids: ids::IdLedger,
}

impl Libraries {
    /// The libraries over the user's folders in the data folder `data`.
    pub(crate) fn open(data: &Data) -> Libraries {
        Libraries {
            instruments: Library::open(data.instruments()),
            jingles: Library::open(data.jingles()),
            themes: data.themes(),
            ids: ids::IdLedger::default(),
        }
    }

    /// Every sound's id the user's instruments read with but their files do
    /// not hold written into its file, once ([`ids::IdLedger`]): at the
    /// start, before anything reads the library, and after each job. What
    /// it did, or what failed, said.
    pub(crate) fn write_ids(&mut self) -> Result<ids::Pass, String> {
        self.ids.pass(&mut self.instruments)
    }

    /// [`Libraries::write_ids`], what it did noted in the trace (a failure
    /// is tried again after the next job; the ids read the same meanwhile).
    pub(crate) fn note_ids(&mut self) {
        let pass = match self.write_ids() {
            Ok(pass) => pass,
            Err(why) => {
                crate::trace::note(format_args!("library: {why}"));
                return;
            }
        };
        if pass.written > 0 {
            crate::trace::note(format_args!(
                "library: ids written into {} instruments",
                pass.written
            ));
        }
        if !pass.left.is_empty() {
            crate::trace::note(format_args!(
                "library: ids not written into {} (they would not read back the same): \
                 left as they are",
                pass.left.join(", ")
            ));
        }
        if !pass.refused.is_empty() {
            crate::trace::note(format_args!(
                "library: ids not written into {} (the library refuses the names)",
                pass.refused.join(", ")
            ));
        }
    }
    /// Everything they and the user's themes hold, as read now.
    pub(crate) fn reloaded(&self) -> Reloaded {
        let themes = Themes::over(&self.themes);
        let (instruments, jingles) = (self.instruments.items(), self.jingles.items());
        // The ids as the ledger decided them, not by the list's order: the
        // same where its pass wrote them, and for a file it left too.
        Reloaded::of_by(&themes, instruments, jingles, self.ids.ids().clone())
    }
}

impl LibraryJob {
    /// Does it, in `libraries` and the user's themes; what failed, said.
    pub(crate) fn run(self, libraries: &mut Libraries) -> Result<(), String> {
        let themes = libraries.themes.clone();
        match self {
            LibraryJob::Instrument(job) => {
                let jingles = &mut libraries.jingles;
                job.run(&mut libraries.instruments, |from, to| {
                    // The swaps and the jingles naming it, both tried.
                    let swaps = swaps::rename(&themes, from, to);
                    let played = crate::jingle::rename_instrument(jingles, from, to);
                    let mut failed: Vec<String> = swaps.err().unwrap_or_default();
                    failed.iter_mut().for_each(|t| *t = format!("{t}'s swaps"));
                    failed.extend(
                        played
                            .err()
                            .into_iter()
                            .flatten()
                            .map(|j| format!("the jingle {j}")),
                    );
                    match failed.is_empty() {
                        true => Ok(()),
                        false => Err(failed),
                    }
                })
            }
            LibraryJob::Jingle(job) => job.run(&mut libraries.jingles, |from, to| {
                events::rename(&themes, from, to)
            }),
            LibraryJob::Swap {
                theme,
                instrument,
                to,
            } => swaps::set(&themes, &theme, &instrument, to.as_deref())
                .map_err(|e| format!("{theme}'s {instrument} was not swapped: {e}")),
            LibraryJob::Event {
                theme,
                event,
                jingle,
            } => events::set(&themes, &theme, &event, jingle.as_deref())
                .map_err(|e| format!("{theme}'s {event} was not mapped: {e}")),
        }
    }
}

/// The libraries and the themes' tables as on disk after a job, read on
/// the store's thread for the app to take ([`Action::LibraryChanged`]):
/// the instruments' and the jingles' books, and the catalog.
#[derive(Clone, Debug)]
pub struct Reloaded {
    /// The instruments as on disk.
    pub instruments: InstrumentBook,
    /// The jingles as on disk.
    pub jingles: JingleBook,
    /// Every theme with its tables, and the libraries' lists (the tabs').
    pub catalog: Catalog,
    /// The job this reading answers, and how it went (none: read for no
    /// job).
    pub answered: Option<Answered>,
}

/// A job of the library's writer answered: the job, and how it went (what
/// failed, said).
#[derive(Clone, Debug, PartialEq)]
pub struct Answered {
    /// The job.
    pub job: LibraryJob,
    /// How it went.
    pub done: Result<(), String>,
}

impl Reloaded {
    /// Everything the data folder `data` holds.
    pub fn read(data: &Data) -> Reloaded {
        Reloaded::of(
            &Themes::over(data.themes()),
            &Collection::over(data.instruments()),
            &Collection::over(data.jingles()),
        )
    }

    /// Everything `themes`, `instruments` and `jingles` hold: the catalog
    /// and the books (each jingle read once, for the book: the catalog
    /// lists them as the book has them).
    pub fn of(
        themes: &Themes,
        instruments: &Collection<Instrument>,
        jingles: &Collection<Jingle>,
    ) -> Reloaded {
        Reloaded::of_by(themes, instruments, jingles, Default::default())
    }

    /// The same, the instruments' ids made apart from `ids` on (who holds
    /// each as the library's writer decided it:
    /// [`InstrumentBook::reloaded_by`]).
    pub(crate) fn of_by(
        themes: &Themes,
        instruments: &Collection<Instrument>,
        jingles: &Collection<Jingle>,
        ids: crate::instruments::links::Ids,
    ) -> Reloaded {
        let book = JingleBook::default().reloaded(jingles);
        let set = book.set_of(None);
        Reloaded {
            instruments: InstrumentBook::default().reloaded_by(instruments, ids),
            catalog: Catalog::read(themes, instruments, (jingles, &set)),
            jingles: book,
            answered: None,
        }
    }
}

/// Does the library's jobs in the data folder, on a thread of its own: in
/// the order asked, one at a time ([`Writer`]). Each job done (or failed),
/// what is on disk is read again there and sent to the app
/// ([`Action::LibraryChanged`], which carries the edits not kept yet over
/// it), with the job and how it went (a failure said there, once).
pub struct LibraryStore {
    writer: Writer<LibraryJob>,
}

impl LibraryStore {
    /// A store in the data folder `data`, saying what it did to `outbox`.
    pub fn new(data: &Data, outbox: Outbox) -> LibraryStore {
        let mut libraries = Libraries::open(data);
        // Before anything reads the library (the app reads it after).
        libraries.note_ids();
        let told = outbox.clone();
        let writer = Writer::new(outbox, move |job: LibraryJob| {
            let asked = job.clone();
            let done = job.run(&mut libraries);
            libraries.note_ids();
            let mut fresh = libraries.reloaded();
            fresh.answered = Some(Answered { job: asked, done });
            // Its failure goes with its answer, said there once.
            told.send(Action::LibraryChanged(Box::new(fresh)));
            Ok(())
        });
        LibraryStore { writer }
    }

    /// Asks for `job`, done after those asked before it.
    pub fn send(&self, job: LibraryJob) {
        self.writer.send(job);
    }
}
