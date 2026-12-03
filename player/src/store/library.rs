//! The sound library's and the themes' sounds' changes kept in the data
//! folder ([`LibraryStore`]): the user's sounds ([`crate::sounds`]) and
//! the roles their themes map to them ([`crate::themes::roles`]), on one
//! thread, in the order asked, so a sound kept under a new name is there
//! before a theme is mapped to it, and a sound renamed takes the themes'
//! mappings to it along.

use std::path::{Path, PathBuf};

use crate::sounds::{self, Sound, Sounds};
use crate::store::dirs::Data;
use crate::store::writer::Writer;
use crate::work::outbox::Outbox;

/// A change to the library or to a theme's sounds.
#[derive(Clone, Debug, PartialEq)]
pub enum LibraryJob {
    /// A sound kept as it is: an edit of the built-in one of its name, or
    /// the user's own ([`sounds::save`]).
    Save {
        /// Its name.
        name: String,
        /// It.
        sound: Sound,
    },
    /// A sound kept under a name no sound has ([`sounds::save_as`]).
    SaveAs {
        /// The new name.
        name: String,
        /// It.
        sound: Sound,
    },
    /// A built-in sound set back as built ([`sounds::revert`]).
    Revert {
        /// Its name.
        name: String,
    },
    /// The user's own sound deleted ([`sounds::delete`]).
    Delete {
        /// Its name.
        name: String,
    },
    /// The user's own sound renamed ([`sounds::rename`]), the user's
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
    /// Does it, in the library in `sounds` and the user's themes in
    /// `themes`; what failed, said.
    pub fn run(self, sounds: &Sounds, themes: &Path) -> Result<(), String> {
        use crate::themes::roles;
        let (done, what) = match self {
            LibraryJob::Save { name, sound } => (
                sounds::save(sounds, &name, &sound),
                format!("The sound {name} was not kept"),
            ),
            LibraryJob::SaveAs { name, sound } => (
                sounds::save_as(sounds, &name, &sound),
                format!("The sound {name} was not kept"),
            ),
            LibraryJob::Revert { name } => (
                sounds::revert(sounds, &name),
                format!("The sound {name} was not set back"),
            ),
            LibraryJob::Delete { name } => (
                sounds::delete(sounds, &name),
                format!("The sound {name} was not deleted"),
            ),
            LibraryJob::Rename { from, to } => {
                // A crash between the two leaves a theme mapped to the old
                // name: passed over (its base's plays) until mapped again.
                let done = sounds::rename(sounds, &from, &to)
                    .and_then(|()| Ok(roles::rename_sound(themes, &from, &to)?));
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
/// Does the library's jobs in the data folder, on a thread of its own: in
/// the order asked, one at a time ([`Writer`]). A failure is said with
/// [`crate::core::Action::Failed`].
pub struct LibraryStore {
    writer: Writer<LibraryJob>,
}

impl LibraryStore {
    /// A store in the data folder `data`, saying failures to `outbox`.
    pub fn new(data: &Data, outbox: Outbox) -> LibraryStore {
        let sounds = Sounds::over(data.sounds());
        let themes: PathBuf = data.themes();
        let writer = Writer::new(outbox, move |job: LibraryJob| job.run(&sounds, &themes));
        LibraryStore { writer }
    }

    /// Asks for `job`, done after those asked before it.
    pub fn send(&self, job: LibraryJob) {
        self.writer.send(job);
    }
}
