//! A theme's moments as files (`docs/moments.md`): `moments/<name>.toml`
//! ([`path`]), each read through the theme's layers and split at the
//! user's own file of that theme ([`split`], as a sound is at the user's
//! edit of it: [`crate::sounds`]): what stands beneath it (what "As built" goes
//! back to) and the user's file over it, where it reads. The Synth tab's
//! sequencer keeps a moment as the user's file of its theme (the model's
//! own writer: [`Moment::to_toml`]) and forgets it by removing that
//! ([`MomentStore`]), whole or not at all ([`durable`]), where the data
//! folder is now, on a thread of its own, one at a time and in order.

use std::io;
use std::path::{Path, PathBuf};

use super::{Layer, Source, Themes};
use crate::moment::{Moment, FOLDER};
use crate::sounds::Sounds;
use crate::store::writer::Writer;
use crate::theme::Theme;
use crate::work::outbox::Outbox;

/// The path of the moment `name` in a theme.
pub fn path(name: &str) -> String {
    format!("{FOLDER}/{name}.toml")
}

/// A moment of a theme as its layers have it: what stands beneath the
/// user's own file of the theme, and that file (each where it reads).
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// Its name.
    pub name: String,
    /// The first of its layers beneath the user's own that reads.
    pub under: Option<Moment>,
    /// The user's own file of the theme, if there is one that reads.
    pub own: Option<Moment>,
}

/// The moment `layer` holds, named `name`, if it reads ([`crate::moment::read`]:
/// its layered instruments found in `theme`'s layers); one that does not
/// is noted in the trace, the one beneath it taken.
fn read(themes: (&Themes, &Sounds), theme: &str, layer: &Layer, name: &str) -> Option<Moment> {
    let text = String::from_utf8_lossy(&layer.bytes);
    crate::moment::read(themes, theme, name, &text)
        .map_err(|e| {
            crate::trace::note(format_args!(
                "moments: {}/{} does not read ({e}), the one beneath it is taken",
                layer.theme,
                path(name)
            ));
        })
        .ok()
}

/// `theme`'s moments in `themes`, each split at the user's own file of
/// it, in their files' order.
pub fn split(themes: &Themes, sounds: &Sounds, theme: &str) -> Vec<Split> {
    let own = |l: &Layer| l.theme == theme && l.source == Source::User;
    (themes.files(theme, FOLDER).into_iter())
        .filter_map(|file| {
            let name = file.strip_suffix(".toml")?.to_owned();
            let layers = themes.layers(theme, &path(&name));
            let under = (layers.iter().filter(|l| !own(l)))
                .find_map(|l| read((themes, sounds), theme, l, &name));
            let mine = layers
                .iter()
                .find(|l| own(l))
                .and_then(|l| read((themes, sounds), theme, l, &name));
            (under.is_some() || mine.is_some()).then_some(Split {
                name,
                under,
                own: mine,
            })
        })
        .collect()
}

/// Keeps `moment` as the user's file of `theme`'s moment `name` in the
/// user's themes' folder `user`, whole or not at all; `None` removes the
/// user's file (the one beneath it stands again).
pub fn save(user: &Path, theme: &str, name: &str, moment: Option<&Moment>) -> io::Result<()> {
    let Some(file) = super::user_file(user, theme, &path(name)) else {
        return Err(io::Error::other(format!(
            "no file for the moment {name} of {theme}"
        )));
    };
    match moment {
        Some(m) => {
            durable::write_atomic(&crate::store::mover::current(&file), m.to_toml().as_bytes())
        }
        None => crate::store::mover::remove(&file),
    }
}

/// Keeps and forgets moments in the user's themes' folder, on a thread of
/// its own: in the order asked, one at a time ([`Writer`]). A failure is
/// said with [`crate::core::Action::Failed`].
pub struct MomentStore {
    writer: Writer<Job>,
}

/// A store's job: a moment kept (or forgotten: none).
type Job = (&'static Theme, String, Option<Box<Moment>>);

impl MomentStore {
    /// A store in the user's themes' folder `dir`, saying failures to
    /// `outbox`.
    pub fn new(dir: PathBuf, outbox: Outbox) -> MomentStore {
        let writer = Writer::new(outbox, move |(theme, name, moment): Job| {
            save(&dir, theme.name, &name, moment.as_deref()).map_err(|e| {
                let what = if moment.is_some() {
                    "kept"
                } else {
                    "forgotten"
                };
                format!("The moment {name} was not {what}: {e}")
            })
        });
        MomentStore { writer }
    }

    /// Keeps `moment` as `theme`'s moment `name` (`None`: forgets the
    /// user's).
    pub fn keep(&self, theme: &'static Theme, name: String, moment: Option<Moment>) {
        self.writer.send((theme, name, moment.map(Box::new)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A moment kept is the user's file of its theme, read back as the
    /// same moment over the one beneath it; forgotten, the one beneath
    /// stands alone again (forgetting one not there is no failure).
    #[test]
    fn a_kept_moment_reads_back_over_the_one_beneath_it() {
        let dir = jodel_testkit::TempDir::new("moments-kept");
        let user = dir.join("themes");
        let built = split(&Themes::built_in(), &Sounds::built_in(), "halloween");
        let zap = built.iter().find(|s| s.name == "zap").unwrap();
        assert!(zap.own.is_none());
        let mut louder = zap.under.clone().unwrap();
        louder.length = 960;
        save(&user, "halloween", "zap", Some(&louder)).unwrap();
        let file = crate::themes::user_file(&user, "halloween", &path("zap")).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(!text.contains('\r'), "LF line endings");
        let again = split(&Themes::over(&user), &Sounds::built_in(), "halloween");
        let zap2 = again.iter().find(|s| s.name == "zap").unwrap();
        assert_eq!(zap2.own.as_ref(), Some(&louder));
        assert_eq!(zap2.under, zap.under);
        assert_eq!(
            split(&Themes::over(&user), &Sounds::built_in(), "fall"),
            split(&Themes::built_in(), &Sounds::built_in(), "fall")
        );
        save(&user, "halloween", "zap", None).unwrap();
        save(&user, "halloween", "zap", None).unwrap();
        assert_eq!(
            split(&Themes::over(&user), &Sounds::built_in(), "halloween"),
            built
        );
    }
}
