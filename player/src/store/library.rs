//! The sound library's and the themes' sounds' changes kept in the data
//! folder ([`LibraryStore`]): the user's sounds ([`crate::sounds`]) and
//! the roles their themes map to them ([`crate::themes::roles`]), on one
//! thread, in the order asked, so a sound kept under a new name is there
//! before a theme is mapped to it, and a sound renamed takes the themes'
//! mappings to it along.

use std::path::{Path, PathBuf};

use crate::core::sound_book::SoundBook;
use crate::core::Action;
use crate::sounds::{Library, Sound, SoundError, Sounds};
use crate::store::dirs::Data;
use crate::store::writer::Writer;
use crate::themes::catalog::Catalog;
use crate::themes::roles::RoleBank;
use crate::themes::Themes;
use crate::work::outbox::Outbox;

/// A change to the library or to a theme's sounds.
#[derive(Clone, Debug, PartialEq)]
pub enum LibraryJob {
    /// A sound kept as it is: an edit of the built-in one of its name, or
    /// the user's own ([`Library::save`]).
    Save {
        /// Its name.
        name: String,
        /// It.
        sound: Sound,
    },
    /// A sound kept under a name no sound has ([`Library::save_as`]), with
    /// the patches its layers copy, each under a name no sound has, written
    /// first, all of it or none ([`Library::save_with_copies`]).
    SaveAs {
        /// The new name.
        name: String,
        /// It.
        sound: Sound,
        /// The copies of a layered sound's layers it names: each name and
        /// patch (none for a patch, or layers all copied before).
        copies: Vec<(String, jodel_synth::Patch)>,
    },
    /// A built-in sound set back as built ([`Library::revert`]).
    Revert {
        /// Its name.
        name: String,
    },
    /// The user's own sound deleted ([`Library::delete`]).
    Delete {
        /// Its name.
        name: String,
    },
    /// The user's own sound renamed ([`Library::rename`]), the user's
    /// themes' mappings to it with it.
    Rename {
        /// Its name.
        from: String,
        /// Its new name.
        to: String,
    },
    /// A theme's role mapped to a sound, or its user's mapping taken away
    /// (`None`: [`crate::themes::roles::set_sound`]).
    Map {
        /// The theme.
        theme: String,
        /// The role.
        role: String,
        /// The sound.
        sound: Option<String>,
    },
}

impl LibraryJob {
    /// Does it, in `library` and the user's themes in `themes`; what
    /// failed, said.
    pub fn run(self, library: &mut Library, themes: &Path) -> Result<(), String> {
        use crate::themes::roles;
        let (done, what) = match self {
            LibraryJob::Save { name, sound } => (
                library.save(&name, &sound),
                format!("The sound {name} was not kept"),
            ),
            LibraryJob::SaveAs {
                name,
                sound,
                copies,
            } => (
                library.save_with_copies(&name, &sound, &copies),
                format!("The sound {name} was not kept"),
            ),
            LibraryJob::Revert { name } => (
                library.revert(&name),
                format!("The sound {name} was not set back"),
            ),
            LibraryJob::Delete { name } => (
                library.delete(&name),
                format!("The sound {name} was not deleted"),
            ),
            LibraryJob::Rename { from, to } => {
                // The new name written, the themes' mappings moved to it,
                // then the old one gone: a crash anywhere leaves every
                // mapping naming a sound there is.
                let remap = || roles::rename_sound(themes, &from, &to).map_err(SoundError::Remap);
                let done = library.rename(&from, &to, remap);
                (done, format!("The sound {from} was not renamed"))
            }
            LibraryJob::Map { theme, role, sound } => (
                roles::set_sound(themes, &theme, &role, sound.as_deref()).map_err(Into::into),
                format!("{theme}'s {role} was not mapped"),
            ),
        };
        done.map_err(|e| format!("{what}: {e}"))
    }
}

/// The library and the themes' mappings as on disk after a job, read on
/// the store's thread for the app to take ([`Action::LibraryChanged`]):
/// the sounds' book, and each theme's atoms' sounds and layered roles
/// (which the moments in memory are played through again: the moments
/// themselves are not read here, their own store writes them).
#[derive(Clone, Debug)]
pub struct Reloaded {
    /// The sounds' book as on disk.
    pub sounds: SoundBook,

    /// Each theme's atom's sound, and its layered roles.
    pub roles: RoleBank,
    /// Every theme with its roles' sounds, and the library's list (the
    /// Synth tab's and the Themes tab's).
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
    /// The library as `state` has it, answering `job` with `done`: for a
    /// job no writer does (no data folder).
    pub fn unchanged(
        state: &crate::core::State,
        job: LibraryJob,
        done: Result<(), String>,
    ) -> Reloaded {
        Reloaded {
            sounds: state.patches.clone(),
            roles: state.roles.clone(),
            catalog: state.catalog.clone(),
            answered: Some(Answered { job, done }),
        }
    }

    /// Everything read from `sounds` and the user's themes in `themes`.
    pub fn read(sounds: &Sounds, themes: &Path) -> Reloaded {
        Reloaded::of(&Themes::over(themes), sounds)
    }

    /// Everything `themes` and `sounds` hold: each theme resolved once
    /// (the catalog), the game's bank made of that, and the sounds' book.
    pub fn of(themes: &Themes, sounds: &Sounds) -> Reloaded {
        let catalog = Catalog::read(themes, sounds);
        Reloaded {
            sounds: SoundBook::load(sounds),
            roles: RoleBank::from_catalog(&catalog),
            catalog,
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
        let mut library = Library::open(data.sounds());
        let themes: PathBuf = data.themes();
        let told = outbox.clone();
        let writer = Writer::new(outbox, move |job: LibraryJob| {
            let asked = job.clone();
            let done = job.run(&mut library, &themes);
            let mut fresh = Reloaded::read(library.sounds(), &themes);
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
