//! The themes as data (`docs/themes.md`): a theme is a folder of files,
//! its `theme.toml` ([`MANIFEST`]: its name and the theme it is based
//! on), the sounds it plays the game's roles on (`sounds.toml`:
//! [`roles`]) and its moments ([`moments`]) side by side, more of it in
//! later stages. The sounds themselves are the sound library's
//! ([`crate::sounds`]), which knows nothing of themes.
//!
//! The files come in layers, read one file at a time:
//!
//! - **The built-in themes**, compiled into the player in exactly that
//!   layout (`player/themes/<name>/…`, embedded by the build script).
//! - **The user's themes**, folders in the data folder (`themes/<name>/`,
//!   [`crate::store::dirs::Data::themes`]): a file there stands over the
//!   built-in file at the same path; the built-in one is back once the
//!   user's copy is gone.
//! - **Its base**: a theme names it in its `theme.toml` (`base = "plain"`),
//!   and a file it lacks (in either layer) is its base's, and so on up the
//!   chain (one named twice ends it).
//!
//! [`Themes`] is the one way theme data is read: every file at a path in a
//! theme's layers ([`Themes::layers`]), the files of a folder there
//! ([`Themes::files`]), where the user's copy of one is kept
//! ([`user_file`]), and the sound library the themes play
//! ([`Themes::sounds`]). The themes' `theme.toml`s are read once, when it
//! is made; the user's other files are read wherever the data folder is
//! now (it may be moving: [`crate::store::mover`]).

pub mod migrate;
pub mod moments;
pub mod roles;

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::sounds::Sounds;
use crate::store::dirs::Data;
use crate::store::names::plain as plain_name;

/// The built-in themes' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/themes.rs"));
}

/// A theme's own description: its name and its base.
pub const MANIFEST: &str = "theme.toml";

/// The built-in theme every other built-in theme is based on: the game as
/// made ([`crate::theme::Theme::PLAIN`]), every role played on the sound
/// named like it. Classic is Plain under its own name: it maps no role.
pub const PLAIN: &str = "plain";

/// Where a layer's file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// In the user's theme, in the data folder.
    User,
    /// In the built-in theme, in the player.
    BuiltIn,
}

/// A file found in a theme's layers: whose theme it is in (the theme
/// asked for, or one of its bases), where, and what it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    /// The theme it is in.
    pub theme: String,
    /// Where.
    pub source: Source,
    /// What it holds (a built-in file's bytes as the player holds them).
    pub bytes: Cow<'static, [u8]>,
}

/// What a theme's `theme.toml` says of it so far: its name and its base
/// (the rest is later stages', let be).
#[derive(Debug, Default, Deserialize, PartialEq, Eq)]
struct Manifest {
    /// Its name.
    name: Option<String>,
    /// The theme it is based on.
    base: Option<String>,
}

impl Manifest {
    /// The manifest of `theme` in `bytes`; one that does not read is noted
    /// in the trace and taken for none (no base), and so is a name in it
    /// that is not its folder's (the folder's is the theme's).
    fn read(theme: &str, bytes: &[u8]) -> Manifest {
        let text = String::from_utf8_lossy(bytes);
        let manifest: Manifest = toml::from_str(&text).unwrap_or_else(|e| {
            crate::trace::note(format_args!(
                "themes: {theme}/{MANIFEST} does not read, so the theme has no base: {e}"
            ));
            Manifest::default()
        });
        if let Some(name) = manifest.name.as_ref().filter(|n| *n != theme) {
            crate::trace::note(format_args!(
                "themes: {theme}/{MANIFEST} names it {name:?}: it is {theme:?}, its folder's name"
            ));
        }
        manifest
    }
}

/// Whether `path` is a path in a theme: names ([`plain_name`]) joined by
/// `/`.
fn theme_path(path: &str) -> bool {
    path.split('/').all(plain_name)
}

/// Where the user's copy of `theme`'s file at `path` is kept in the user's
/// themes' folder `user` (whether there is one or not), if both are names
/// it can have.
pub fn user_file(user: &Path, theme: &str, path: &str) -> Option<PathBuf> {
    (plain_name(theme) && theme_path(path)).then(|| {
        let mut file = user.join(theme);
        file.extend(path.split('/'));
        file
    })
}

/// The themes, built in and the user's ([`Themes::over`]): the layers a
/// theme's files are read through, and the sound library they play.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Themes {
    /// The user's themes' folder, if there is one.
    user: Option<PathBuf>,
    /// Every theme there is (one with a `theme.toml`, in either layer) by
    /// its name: it, then its base, then that one's, as far as they go (to
    /// a theme without a base, or one not there, or one named already: a
    /// circle ends there).
    chains: HashMap<String, Vec<String>>,
    /// The sound library.
    sounds: Sounds,
}

impl Themes {
    /// The built-in themes alone, playing the built-in sounds: as built.
    pub fn built_in() -> Themes {
        Themes::with(None, Sounds::built_in())
    }

    /// The user's themes in the folder `user` over the built-in ones,
    /// playing the built-in sounds ([`Themes::of`]: the user's too).
    pub fn over(user: impl Into<PathBuf>) -> Themes {
        Themes::with(Some(user.into()), Sounds::built_in())
    }

    /// The user's themes in the data folder `data` over the built-in
    /// ones, playing the user's sounds there over the built-in ones: what
    /// the game plays.
    pub fn of(data: &Data) -> Themes {
        Themes::with(Some(data.themes()), Sounds::over(data.sounds()))
    }

    /// The same themes playing `sounds`.
    pub fn with_sounds(self, sounds: Sounds) -> Themes {
        Themes { sounds, ..self }
    }

    /// The themes with the user's in `user`, their `theme.toml`s read,
    /// playing `sounds`.
    fn with(user: Option<PathBuf>, sounds: Sounds) -> Themes {
        let mut themes = Themes {
            user,
            chains: HashMap::new(),
            sounds,
        };
        let mut names: BTreeSet<String> = (built_in::FILES.iter())
            .filter_map(|(path, _)| path.split_once('/').map(|(t, _)| t.to_owned()))
            .collect();
        if let Some(dir) = &themes.user {
            names.extend(crate::store::mover::names(dir));
        }
        let bases: HashMap<String, Option<String>> = (names.into_iter())
            .filter(|t| plain_name(t))
            .filter_map(|t| {
                let top = themes.own(&t, MANIFEST).into_iter().next()?;
                let base = Manifest::read(&t, &top.bytes).base;
                Some((t, base))
            })
            .collect();
        for theme in bases.keys() {
            let mut chain: Vec<String> = Vec::new();
            let mut next = Some(theme);
            while let Some(at) = next.take() {
                if chain.contains(at) || !bases.contains_key(at) {
                    break;
                }
                next = bases[at].as_ref();
                chain.push(at.clone());
            }
            themes.chains.insert(theme.clone(), chain);
        }
        themes
    }

    /// The sound library the themes play.
    pub fn sounds(&self) -> &Sounds {
        &self.sounds
    }

    /// The user's themes' folder, if there is one.
    pub fn folder(&self) -> Option<&Path> {
        self.user.as_deref()
    }

    /// Whether there is a theme named `theme` (in either layer).
    pub fn has(&self, theme: &str) -> bool {
        self.chains.contains_key(theme)
    }

    /// Every theme's name, in order.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.chains.keys().cloned().collect();
        names.sort();
        names
    }

    /// `theme`'s own files at `path`, the user's first: its two layers,
    /// without its base's.
    fn own(&self, theme: &str, path: &str) -> Vec<Layer> {
        let layer = |source, bytes| Layer {
            theme: theme.to_owned(),
            source,
            bytes,
        };
        let user = (self.user.as_deref())
            .and_then(|dir| user_file(dir, theme, path))
            .and_then(|f| crate::store::mover::read(&f).ok())
            .map(|b| layer(Source::User, Cow::Owned(b)));
        let built = built_in_file(theme, path).map(|b| layer(Source::BuiltIn, Cow::Borrowed(b)));
        user.into_iter().chain(built).collect()
    }

    /// `theme` and its bases ([`Themes::chains`]); none if it is not
    /// there.
    pub fn chain(&self, theme: &str) -> &[String] {
        self.chains.get(theme).map_or(&[], Vec::as_slice)
    }

    /// Every file at `path` in `theme`'s layers, the one that stands
    /// first: the theme's own (the user's, then the built-in one), then
    /// its base's the same way, up its chain.
    pub fn layers(&self, theme: &str, path: &str) -> Vec<Layer> {
        (self.chain(theme).iter())
            .flat_map(|t| self.own(t, path))
            .collect()
    }

    /// The names of the files in `folder` in `theme`'s layers (its own,
    /// the user's and built in, and its bases' up its chain), each once,
    /// in their order: what [`Themes::layers`] finds a file of at
    /// `folder/<name>`.
    pub fn files(&self, theme: &str, folder: &str) -> Vec<String> {
        let mut names = BTreeSet::new();
        for t in self.chain(theme) {
            let prefix = format!("{t}/{folder}/");
            names.extend((built_in::FILES.iter()).filter_map(|(path, _)| {
                let name = path.strip_prefix(&prefix)?;
                plain_name(name).then(|| name.to_owned())
            }));
            let user = (self.user.as_deref()).and_then(|dir| user_file(dir, t, folder));
            if let Some(dir) = user {
                names.extend(
                    crate::store::mover::names(&dir)
                        .into_iter()
                        .filter(|n| plain_name(n) && !durable::is_temporary(n)),
                );
            }
        }
        names.into_iter().collect()
    }
}

/// The built-in theme `theme`'s file at `path`, if it has one.
fn built_in_file(theme: &str, path: &str) -> Option<&'static [u8]> {
    let whole = format!("{theme}/{path}");
    (built_in::FILES.iter())
        .find(|(p, _)| *p == whole)
        .map(|(_, bytes)| *bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(path: &Path, text: &str) {
        durable::write_atomic(path, text.as_bytes()).unwrap();
    }

    /// A `theme.toml` naming `name` on `base`.
    fn on(name: &str, base: &str) -> String {
        format!("name = \"{name}\"\nbase = \"{base}\"\n")
    }

    /// The built-in themes are the game's (the settings' themes, and the
    /// plain one they are all based on), each named in its own
    /// `theme.toml`, on the plain one but for it.
    #[test]
    fn the_built_in_themes_are_the_game_s() {
        let themes = Themes::built_in();
        let mut names: Vec<&str> = themes.chains.keys().map(String::as_str).collect();
        names.sort_unstable();
        let mut want: Vec<&str> = (crate::theme::THEMES.iter()).map(|t| t.name).collect();
        want.push(PLAIN);
        want.sort_unstable();
        assert_eq!(names, want);
        for name in names {
            let manifest = Manifest::read(name, built_in_file(name, MANIFEST).unwrap());
            assert_eq!(manifest.name.as_deref(), Some(name));
            let base = (name != PLAIN).then(|| PLAIN.to_owned());
            assert_eq!(manifest.base, base, "{name}");
            assert_eq!(themes.chain(name).last().map(String::as_str), Some(PLAIN));
        }
        assert!(themes.chain("fabulous").is_empty());
        assert!(themes.chain("../plain").is_empty() && themes.chain("").is_empty());
    }

    /// A user's file stands over the built-in one at its path, its base's
    /// under both; gone, the built-in one is back. A user's theme on a
    /// built-in one is a folder with a `theme.toml` alone; a circle of
    /// bases ends where it closes.
    #[test]
    fn the_user_s_files_stand_over_the_built_in_ones_one_at_a_time() {
        let dir = jodel_testkit::TempDir::new("themes-layers");
        let user = dir.join("themes");
        let themes = Themes::over(&user);
        let pop = MANIFEST;
        let built = Themes::built_in().layers("halloween", pop);
        let sources: Vec<(&str, Source)> = (built.iter())
            .map(|l| (l.theme.as_str(), l.source))
            .collect();
        assert_eq!(
            sources,
            [("halloween", Source::BuiltIn), ("plain", Source::BuiltIn)]
        );
        assert_eq!(themes.layers("halloween", pop), built);
        let mine = user_file(&user, "halloween", pop).unwrap();
        put(&mine, "engine analog\n");
        let layers = themes.layers("halloween", pop);
        assert_eq!(layers.len(), 3);
        assert_eq!(
            (layers[0].source, &*layers[0].bytes),
            (Source::User, &b"engine analog\n"[..])
        );
        crate::store::mover::remove(&mine).unwrap();
        assert_eq!(themes.layers("halloween", pop), built);
        // A theme of the user's own, on Fall: Fall's files for what it lacks.
        assert!(Themes::over(&user).chain("mine").is_empty());
        put(
            &user_file(&user, "mine", MANIFEST).unwrap(),
            &on("mine", "fall"),
        );
        let themes = Themes::over(&user);
        assert_eq!(themes.chain("mine"), ["mine", "fall", "plain"]);
        let nib = "moments/zap.toml";
        let first = |t: &Themes, theme: &str| t.layers(theme, nib).first().cloned();
        let fall = first(&Themes::built_in(), "fall").unwrap();
        assert_eq!(first(&themes, "mine"), Some(fall.clone()));
        assert_eq!(fall.theme, PLAIN);
        // A circle: mine on yours on mine.
        put(
            &user_file(&user, "mine", MANIFEST).unwrap(),
            &on("mine", "yours"),
        );
        put(
            &user_file(&user, "yours", MANIFEST).unwrap(),
            &on("yours", "mine"),
        );
        let themes = Themes::over(&user);
        assert_eq!(themes.chain("mine"), ["mine", "yours"]);
        assert!(themes.layers("mine", nib).is_empty());
    }

    /// A `theme.toml` read: its name and base, other keys and tables let
    /// be; one that does not read has no base (and is noted in the trace).
    #[test]
    fn a_manifest_reads_its_name_and_base() {
        let text =
            "# Mine.\nname = \"mine\"\nbase = \"fall\" \ncolors = 3\n[grade]\nbase = \"x\"\n";
        let m = Manifest::read("mine", text.as_bytes());
        assert_eq!(
            (m.name.as_deref(), m.base.as_deref()),
            (Some("mine"), Some("fall"))
        );
        assert_eq!(Manifest::read("mine", b""), Manifest::default());
        // Named otherwise than its folder: noted, its base read all the same.
        let other = Manifest::read("mine", b"name = \"yours\"\nbase = \"fall\"\n");
        assert_eq!(other.base.as_deref(), Some("fall"));
        assert_eq!(
            Manifest::read("mine", b"base = fall\n"),
            Manifest::default()
        );
    }
}
