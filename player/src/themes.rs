//! The themes as data (`docs/themes.md`): a theme is a folder of files,
//! its `theme.toml` ([`MANIFEST`]: its name, the theme it is based on,
//! and the sounds it plays the game's roles on, [`roles`]) and its moments
//! ([`moments`]) side by side, more of it in later stages. The sounds
//! themselves are the sound library's ([`crate::sounds`]), which knows
//! nothing of themes.
//!
//! The files come in layers, read one file at a time:
//!
//! - **The built-in themes**, compiled into the player in exactly that
//!   layout (`player/themes/<name>/…`, embedded by the build script).
//! - **The user's themes**, folders in the data folder (`themes/<name>/`,
//!   [`crate::store::dirs::Data::themes`]): a file there stands over the
//!   built-in file at the same path; the built-in one is back once the
//!   user's copy is gone. A `theme.toml`'s `[sounds]` table is the one
//!   exception: the user's and the built-in one are both read, the user's
//!   first, role by role ([`Themes::mappings`]).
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

/// The built-in themes' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/themes.rs"));
}

/// A theme's own description: its name, its base and its sounds.
pub const MANIFEST: &str = "theme.toml";

/// The table of a theme's `theme.toml` that maps the game's roles to
/// sounds (`[sounds] Chime = "Winter Chime"`).
pub const SOUNDS: &str = "sounds";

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

/// A role's sound as one `theme.toml` maps it ([`Themes::mappings`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// The sound's name.
    pub sound: String,
    /// Where the mapping is.
    pub from: Mapped,
}

/// Where a role's mapping is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mapped {
    /// In the theme's own `theme.toml`: the user's or the built-in one.
    Own(Source),
    /// In a base's (`theme`), up the theme's chain.
    Base {
        /// The base.
        theme: String,
        /// Its user's or its built-in `theme.toml`.
        source: Source,
    },
    /// No theme maps it: the sound named like the role.
    Default,
}

/// What a theme's `theme.toml` says of it so far: its name, its base and
/// its sounds (the rest is later stages', let be).
#[derive(Debug, Default, Deserialize, PartialEq)]
struct Manifest {
    /// Its name.
    name: Option<String>,
    /// The theme it is based on.
    base: Option<String>,
    /// Its `[sounds]` table, read apart ([`Manifest::sounds`]) so a wrong
    /// entry there costs that entry alone.
    sounds: Option<toml::Value>,
}

impl Manifest {
    /// The manifest of `theme` in `bytes`; one that does not read is noted
    /// in the trace and taken for none (no base, no sounds), and so is a
    /// name in it that is not its folder's (the folder's is the theme's).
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

    /// Its `[sounds]` table: each role and the sound's name it maps it
    /// to, in the file's order; an entry that is not a name (or a table
    /// that is not one) is noted in the trace and passed over.
    fn sounds(&self, theme: &str) -> Vec<(String, String)> {
        let Some(value) = &self.sounds else {
            return Vec::new();
        };
        let Some(table) = value.as_table() else {
            crate::trace::note(format_args!(
                "themes: {theme}/{MANIFEST}: [{SOUNDS}] is not a table: passed over"
            ));
            return Vec::new();
        };
        (table.iter())
            .filter_map(|(role, sound)| match sound.as_str() {
                Some(s) if plain_name(role) && plain_name(s) => {
                    Some((role.clone(), s.to_owned()))
                }
                _ => {
                    crate::trace::note(format_args!(
                        "themes: {theme}/{MANIFEST}: [{SOUNDS}] {role} is not a sound's name: passed over"
                    ));
                    None
                }
            })
            .collect()
    }
}

/// Whether `name` may be a theme's or a file's name: not empty, no
/// folder in it, not hidden, no character a file system refuses.
pub(crate) fn plain_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        })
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

/// A `[sounds]` table: each role and its sound's name, in the file's
/// order.
type RoleMap = Vec<(String, String)>;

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
    /// Every theme's `[sounds]` tables, by its name: the user's
    /// `theme.toml`'s, then the built-in one's (either may be missing),
    /// each its roles and their sounds' names.
    maps: HashMap<String, Vec<(Source, RoleMap)>>,
    /// The sound library.
    sounds: Sounds,
}

impl Themes {
    /// The built-in themes alone, playing the built-in sounds: as built.
    pub fn built_in() -> Themes {
        Themes::with(None, Sounds::built_in())
    }

    /// The user's themes in the folder `user` over the built-in ones,
    /// playing the user's sounds in the folder beside it (`sounds`, as in
    /// the data folder: [`crate::store::dirs::Data::sounds`]) over the
    /// built-in ones.
    pub fn over(user: impl Into<PathBuf>) -> Themes {
        let user: PathBuf = user.into();
        let sounds = (user.parent()).map_or_else(Sounds::built_in, |data| {
            Sounds::over(data.join(crate::store::dirs::SOUNDS))
        });
        Themes::with(Some(user), sounds)
    }

    /// The themes with the user's in `user`, their `theme.toml`s read,
    /// playing `sounds`.
    fn with(user: Option<PathBuf>, sounds: Sounds) -> Themes {
        let mut themes = Themes {
            user,
            chains: HashMap::new(),
            maps: HashMap::new(),
            sounds,
        };
        let mut names: BTreeSet<String> = (built_in::FILES.iter())
            .filter_map(|(path, _)| path.split_once('/').map(|(t, _)| t.to_owned()))
            .collect();
        if let Some(dir) = &themes.user {
            names.extend(crate::store::mover::names(dir));
        }
        let mut bases: HashMap<String, Option<String>> = HashMap::new();
        for theme in names.into_iter().filter(|t| plain_name(t)) {
            let manifests: Vec<(Source, Manifest)> = (themes.own(&theme, MANIFEST).into_iter())
                .map(|l| (l.source, Manifest::read(&theme, &l.bytes)))
                .collect();
            let Some((_, top)) = manifests.first() else {
                continue;
            };
            bases.insert(theme.clone(), top.base.clone());
            let maps = (manifests.iter())
                .map(|(source, m)| (*source, m.sounds(&theme)))
                .collect();
            themes.maps.insert(theme, maps);
        }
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

    /// Every mapping of `role` in `theme`'s layers, the one that stands
    /// first: the theme's own `theme.toml`s' (the user's, then the
    /// built-in one), then its base's the same way, up its chain; last the
    /// sound named like the role ([`Mapped::Default`]).
    pub fn mappings(&self, theme: &str, role: &str) -> Vec<Mapping> {
        let mut found: Vec<Mapping> = Vec::new();
        for (k, t) in self.chain(theme).iter().enumerate() {
            for (source, map) in self.maps.get(t).into_iter().flatten() {
                let Some((_, sound)) = map.iter().find(|(r, _)| r == role) else {
                    continue;
                };
                let from = match k {
                    0 => Mapped::Own(*source),
                    _ => Mapped::Base {
                        theme: t.clone(),
                        source: *source,
                    },
                };
                found.push(Mapping {
                    sound: sound.clone(),
                    from,
                });
            }
        }
        found.push(Mapping {
            sound: role.to_owned(),
            from: Mapped::Default,
        });
        found
    }

    /// The roles `theme`'s `theme.toml`s map, its bases' with them, each
    /// once, in order.
    pub fn mapped_roles(&self, theme: &str) -> Vec<String> {
        let mut roles = BTreeSet::new();
        for t in self.chain(theme) {
            for (_, map) in self.maps.get(t).into_iter().flatten() {
                roles.extend(map.iter().map(|(r, _)| r.clone()));
            }
        }
        roles.into_iter().collect()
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
