//! The user's sounds written ([`Library`]): the library's folder in the
//! data folder, each change whole or not at all ([`durable`]), where the
//! data folder is now ([`crate::store::mover`]), the folder listed again
//! after it.

use std::path::{Path, PathBuf};

use jodel_synth::Patch;

use super::{built_in_file, check_name, Kind, Origin, Sound, SoundError, Sounds};

/// The sound library with its user's folder, written.
#[derive(Debug)]
pub struct Library {
    /// The user's sounds' folder.
    dir: PathBuf,
    /// The library as last read.
    sounds: Sounds,
}

/// `name` checked, as the library refuses it.
fn checked(name: &str) -> Result<(), SoundError> {
    check_name(name).map_err(|why| SoundError::Name(name.to_owned(), why))
}

impl Library {
    /// The library over the user's sounds in the folder `dir`.
    pub fn open(dir: impl Into<PathBuf>) -> Library {
        let dir = dir.into();
        Library {
            sounds: Sounds::over(&dir),
            dir,
        }
    }

    /// The library as it is now.
    pub fn sounds(&self) -> &Sounds {
        &self.sounds
    }

    /// The user's folder.
    pub fn folder(&self) -> &Path {
        &self.dir
    }

    /// Where the user's file of kind `kind` for `name` is (there or not).
    fn file(&self, name: &str, kind: Kind) -> PathBuf {
        self.dir.join(format!("{name}.{}", kind.extension()))
    }

    /// Writes `sound` as the user's file of `name`, and removes the
    /// user's file of the other kind if there is one.
    fn write(&mut self, name: &str, sound: &Sound) -> Result<(), SoundError> {
        let kind = sound.kind();
        let file = crate::store::mover::current(&self.file(name, kind));
        let done = durable::write_atomic(&file, sound.to_text().as_bytes());
        let done = done.and_then(|()| {
            (Kind::ALL.into_iter().filter(|k| *k != kind))
                .try_for_each(|other| crate::store::mover::remove(&self.file(name, other)))
        });
        self.sounds.scan();
        Ok(done?)
    }

    /// Removes the user's files of `name`, of both kinds.
    fn remove(&mut self, name: &str) -> Result<(), SoundError> {
        let done = (Kind::ALL.into_iter())
            .try_for_each(|kind| crate::store::mover::remove(&self.file(name, kind)));
        self.sounds.scan();
        Ok(done?)
    }

    /// Keeps `sound` as the sound `name`: an edit of the built-in sound of
    /// that name (of its kind), or the user's own sound (new, or kept
    /// again). A name that is another sound's but for case is refused.
    pub fn save(&mut self, name: &str, sound: &Sound) -> Result<(), SoundError> {
        checked(name)?;
        if built_in_file(name).is_some_and(|(kind, _)| kind != sound.kind()) {
            return Err(SoundError::Kind(name.to_owned()));
        }
        let other = self.sounds.clash(name).filter(|n| n != name);
        if let Some(there) = other.or_else(|| self.sounds.user_clash(name)) {
            return Err(SoundError::Taken(there));
        }
        self.write(name, sound)
    }

    /// Keeps `sound` as a new sound of the user's named `name`: refused if
    /// a sound has that name (case aside) already.
    pub fn save_as(&mut self, name: &str, sound: &Sound) -> Result<(), SoundError> {
        self.sounds.check_new(name)?;
        self.write(name, sound)
    }

    /// Keeps `sound` as a new sound of the user's named `name`, after the
    /// patches it copies (`copies`: each its new name and patch, a new
    /// sound of the user's too): all of it written, or none (the copies
    /// written before a failure removed again). Each name is refused as
    /// [`Library::save_as`] refuses it, and a name given twice.
    pub fn save_with_copies(
        &mut self,
        name: &str,
        sound: &Sound,
        copies: &[(String, Patch)],
    ) -> Result<(), SoundError> {
        let names = copies.iter().map(|(n, _)| n.as_str()).chain([name]);
        for (k, n) in names.clone().enumerate() {
            self.sounds.check_new(n)?;
            if names
                .clone()
                .skip(k + 1)
                .any(|m| m.to_lowercase() == n.to_lowercase())
            {
                return Err(SoundError::Taken(n.to_owned()));
            }
        }
        let mut written = Vec::new();
        let mut done = Ok(());
        for (copy, patch) in copies {
            done = self.write(copy, &Sound::Patch(*patch));
            if done.is_err() {
                break;
            }
            written.push(copy.as_str());
        }
        if done.is_ok() {
            done = self.write(name, sound);
        }
        if done.is_err() {
            for copy in written {
                // A copy that does not go stays a sound of its own: the
                // failure said is the write's.
                let _ = self.remove(copy);
            }
        }
        done
    }

    /// The built-in sound `name` as built again: the user's file of it
    /// gone (none there is no failure). The user's own sound has nothing
    /// to be set back to.
    pub fn revert(&mut self, name: &str) -> Result<(), SoundError> {
        match self.sounds.entry(name).map(|e| e.origin) {
            None => Err(SoundError::Missing(name.to_owned())),
            Some(Origin::Own) => Err(SoundError::Own(name.to_owned())),
            Some(Origin::BuiltIn | Origin::Edited) => self.remove(name),
        }
    }

    /// Deletes the user's own sound `name` (a built-in one can only be set
    /// back as built).
    pub fn delete(&mut self, name: &str) -> Result<(), SoundError> {
        match self.sounds.entry(name).map(|e| e.origin) {
            None => Err(SoundError::Missing(name.to_owned())),
            Some(Origin::BuiltIn | Origin::Edited) => Err(SoundError::BuiltIn(name.to_owned())),
            Some(Origin::Own) => self.remove(name),
        }
    }

    /// Renames the user's own sound `from` to `to` (a name no other sound
    /// has, case aside), `between` done once the new name is there and
    /// before the old one goes (the themes' mappings moved to it), so a
    /// crash anywhere leaves a sound under every name a theme maps; one
    /// that fails keeps the old name. A rename in case alone renames its
    /// file in place, `between` after it: a crash between the two leaves
    /// the themes naming the old spelling, which is then no sound (they
    /// play the sound beneath until mapped again).
    pub fn rename(
        &mut self,
        from: &str,
        to: &str,
        between: impl FnOnce() -> Result<(), SoundError>,
    ) -> Result<(), SoundError> {
        self.sounds.check_rename(from, to)?;
        if from == to {
            return Ok(());
        }
        let Some((kind, bytes)) = self.sounds.user_bytes(from) else {
            return Err(SoundError::Missing(from.to_owned()));
        };
        if from.to_lowercase() == to.to_lowercase() {
            let old = crate::store::mover::locate(&self.file(from, kind));
            let new = old.with_file_name(format!("{to}.{}", kind.extension()));
            let done = durable::rename_durable(&old, &new);
            self.sounds.scan();
            done?;
            return between();
        }
        // Its bytes as they are (its remarks kept).
        let new = crate::store::mover::current(&self.file(to, kind));
        let done = durable::write_atomic(&new, &bytes);
        self.sounds.scan();
        done?;
        between()?;
        self.remove(from)
    }
}
