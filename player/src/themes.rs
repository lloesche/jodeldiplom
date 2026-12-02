//! The themes as data (`docs/themes.md`): a theme is a folder of files,
//! its `theme.toml` ([`MANIFEST`]: its name and the theme it is based on)
//! and its instruments ([`INSTRUMENTS`]: the game's sounds' patches, a
//! file each, [`instruments`]) side by side, more of it in later stages.
//!
//! The files come in layers, read one file at a time:
//!
//! - **The built-in themes**, compiled into the player in exactly that
//!   layout (`player/themes/<name>/…`, embedded by the build script): what
//!   "As built" goes back to.
//! - **The user's themes**, folders in the data folder (`themes/<name>/`,
//!   [`crate::store::dirs::Data::themes`]): a file there stands over the
//!   built-in file at the same path; the built-in one is back once the
//!   user's copy is gone.
//! - **Its base**: a theme names it in its `theme.toml` (`base = "plain"`),
//!   and a file it lacks (in either layer) is its base's, and so on up the
//!   chain ([`Themes::chain`]: one named twice ends it).
//!
//! [`Themes`] is the one way theme data is read: a file by its path in a
//! theme ([`Themes::layers`], [`Themes::read`]), a theme's files of a kind
//! ([`Themes::files`]), the themes there are ([`Themes::names`]). The
//! user's files are read wherever the data folder is now (it may be
//! moving: [`crate::store::mover`]).

pub mod instruments;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The built-in themes' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/themes.rs"));
}

/// A theme's own description: its name and its base ([`Manifest`]).
pub const MANIFEST: &str = "theme.toml";

/// The kind of a theme's instruments: the folder they are in.
pub const INSTRUMENTS: &str = "instruments";

/// The theme every built-in theme is based on: the game as made
/// ([`crate::theme::Theme::PLAIN`]), every instrument its own.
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
    /// What it holds.
    pub bytes: Vec<u8>,
}

/// What a theme's `theme.toml` says: its name and its base. It is TOML,
/// of which this reads `key = "string"` lines (comments, other keys and
/// tables let be: later stages' colours and effects).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    /// Its name.
    pub name: Option<String>,
    /// The theme it is based on.
    pub base: Option<String>,
}

impl Manifest {
    /// The manifest in `text`.
    pub fn parse(text: &str) -> Manifest {
        let mut manifest = Manifest::default();
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                // A table: later stages', not the theme's own keys.
                break;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let value = value.trim();
            let Some(value) = (value.strip_prefix('"')).and_then(|v| v.strip_suffix('"')) else {
                continue;
            };
            match key.trim() {
                "name" => manifest.name = Some(value.to_owned()),
                "base" => manifest.base = Some(value.to_owned()),
                _ => {}
            }
        }
        manifest
    }

    /// It as its file has it.
    pub fn to_text(&self) -> String {
        let mut text = String::new();
        for (key, value) in [("name", &self.name), ("base", &self.base)] {
            if let Some(v) = value {
                text += &format!("{key} = \"{v}\"\n");
            }
        }
        text
    }
}

/// Whether `name` may be a theme's or a file's name: not empty, no
/// folder in it, not hidden, no character a file system refuses.
fn plain_name(name: &str) -> bool {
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

/// The themes, built in and the user's ([`Themes::over`]): the layers a
/// theme's files are read through.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Themes {
    /// The user's themes' folder, if there is one.
    user: Option<PathBuf>,
}

impl Themes {
    /// The built-in themes alone: as built.
    pub fn built_in() -> Themes {
        Themes { user: None }
    }

    /// The user's themes in the folder `user` over the built-in ones.
    pub fn over(user: impl Into<PathBuf>) -> Themes {
        Themes {
            user: Some(user.into()),
        }
    }

    /// The user's themes' folder, if there is one.
    pub fn user_dir(&self) -> Option<&Path> {
        self.user.as_deref()
    }

    /// Where the user's copy of `theme`'s file at `path` is kept (whether
    /// there is one or not), if there is a user's layer and both are
    /// names it can have.
    pub fn user_file(&self, theme: &str, path: &str) -> Option<PathBuf> {
        let dir = self.user.as_ref()?;
        (plain_name(theme) && theme_path(path)).then(|| {
            let mut file = dir.join(theme);
            file.extend(path.split('/'));
            file
        })
    }

    /// `theme`'s own files at `path`, the user's first: its two layers,
    /// without its base's.
    fn own(&self, theme: &str, path: &str) -> Vec<Layer> {
        let layer = |source, bytes| Layer {
            theme: theme.to_owned(),
            source,
            bytes,
        };
        let user = (self.user_file(theme, path))
            .and_then(|f| crate::store::mover::read(&f).ok())
            .map(|b| layer(Source::User, b));
        let built = built_in_file(theme, path).map(|b| layer(Source::BuiltIn, b.to_vec()));
        user.into_iter().chain(built).collect()
    }

    /// What `theme`'s own `theme.toml` says (the user's over the built-in
    /// one; never its base's), if it has one.
    pub fn manifest(&self, theme: &str) -> Option<Manifest> {
        let top = self.own(theme, MANIFEST).into_iter().next()?;
        Some(Manifest::parse(&String::from_utf8_lossy(&top.bytes)))
    }

    /// Whether there is a theme named `theme`: one with a `theme.toml`, in
    /// either layer.
    pub fn exists(&self, theme: &str) -> bool {
        plain_name(theme) && !self.own(theme, MANIFEST).is_empty()
    }

    /// `theme`, then its base, then that one's, as far as they go: to a
    /// theme without a base, or one that is not there, or one named
    /// already (a circle: it ends there). Empty if `theme` is not there.
    pub fn chain(&self, theme: &str) -> Vec<String> {
        let mut chain: Vec<String> = Vec::new();
        let mut next = Some(theme.to_owned());
        while let Some(at) = next.take() {
            if chain.contains(&at) || !self.exists(&at) {
                break;
            }
            next = self.manifest(&at).and_then(|m| m.base);
            chain.push(at);
        }
        chain
    }

    /// Every file at `path` in `theme`'s layers, the one that stands
    /// first: the theme's own (the user's, then the built-in one), then
    /// its base's the same way, up its chain.
    pub fn layers(&self, theme: &str, path: &str) -> Vec<Layer> {
        (self.chain(theme).iter())
            .flat_map(|t| self.own(t, path))
            .collect()
    }

    /// The file at `path` in `theme`, as it stands ([`Themes::layers`]'
    /// first), if there is one.
    pub fn read(&self, theme: &str, path: &str) -> Option<Vec<u8>> {
        self.layers(theme, path).into_iter().next().map(|l| l.bytes)
    }

    /// The names of `theme`'s files of the kind `kind` (`instruments`):
    /// those in its folder of that kind in any of its layers, its bases'
    /// too, each once, in order.
    pub fn files(&self, theme: &str, kind: &str) -> Vec<String> {
        let mut names = BTreeSet::new();
        for t in self.chain(theme) {
            let prefix = format!("{t}/{kind}/");
            for (path, _) in built_in::FILES {
                if let Some(name) = path.strip_prefix(&prefix).filter(|n| !n.contains('/')) {
                    names.insert(name.to_owned());
                }
            }
            if let Some(dir) = self.user_file(&t, kind) {
                let files = crate::store::mover::names(&dir).into_iter();
                let files = files.filter(|n| plain_name(n) && !durable::is_temporary(n));
                names.extend(files.filter(|n| crate::store::mover::locate(&dir.join(n)).is_file()));
            }
        }
        names.into_iter().collect()
    }

    /// The themes there are: the built-in ones and the user's (a folder
    /// with a `theme.toml`), each once, in order.
    pub fn names(&self) -> Vec<String> {
        let mut names: BTreeSet<String> = (built_in::FILES.iter())
            .filter_map(|(path, _)| path.split_once('/').map(|(t, _)| t.to_owned()))
            .collect();
        if let Some(dir) = &self.user {
            let folders = crate::store::mover::names(dir).into_iter();
            names.extend(folders.filter(|t| self.exists(t)));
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

    /// The built-in themes are the game's (the settings' themes, and the
    /// plain one they are all based on), each named in its own
    /// `theme.toml`, on the plain one but for it.
    #[test]
    fn the_built_in_themes_are_the_game_s() {
        let themes = Themes::built_in();
        let mut want: Vec<&str> = (crate::theme::THEMES.iter()).map(|t| t.name).collect();
        want.push(PLAIN);
        want.sort_unstable();
        assert_eq!(themes.names(), want);
        for name in themes.names() {
            let manifest = themes.manifest(&name).unwrap();
            assert_eq!(manifest.name.as_deref(), Some(&*name));
            let base = (name != PLAIN).then(|| PLAIN.to_owned());
            assert_eq!(manifest.base, base, "{name}");
            assert_eq!(themes.chain(&name).last().map(String::as_str), Some(PLAIN));
        }
        assert!(themes.chain("fabulous").is_empty());
        assert!(!themes.exists("../plain") && !themes.exists(""));
    }

    /// A user's file stands over the built-in one at its path, its base's
    /// under both; gone, the built-in one is back. A user's theme on a
    /// built-in one is a folder with a `theme.toml` alone, and lists its
    /// own files with its base's; a circle of bases ends where it closes.
    #[test]
    fn the_user_s_files_stand_over_the_built_in_ones_one_at_a_time() {
        let dir = jodel_testkit::TempDir::new("themes-layers");
        let themes = Themes::over(dir.join("themes"));
        let pop = "instruments/Pop.txt";
        let built = Themes::built_in().layers("halloween", pop);
        let sources: Vec<(&str, Source)> = (built.iter())
            .map(|l| (l.theme.as_str(), l.source))
            .collect();
        assert_eq!(
            sources,
            [("halloween", Source::BuiltIn), ("plain", Source::BuiltIn)]
        );
        assert_eq!(themes.layers("halloween", pop), built);
        let mine = themes.user_file("halloween", pop).unwrap();
        put(&mine, "engine analog\n");
        let layers = themes.layers("halloween", pop);
        assert_eq!(layers.len(), 3);
        assert_eq!(
            (layers[0].source, &*layers[0].bytes),
            (Source::User, &b"engine analog\n"[..])
        );
        assert_eq!(
            themes.read("halloween", pop),
            Some(b"engine analog\n".to_vec())
        );
        crate::store::mover::remove(&mine).unwrap();
        assert_eq!(themes.layers("halloween", pop), built);
        // A theme of the user's own, on Fall: its file, Fall's for the rest.
        assert!(!themes.exists("mine"));
        let manifest = Manifest {
            name: Some("mine".into()),
            base: Some("fall".into()),
        };
        put(
            &themes.user_file("mine", MANIFEST).unwrap(),
            &manifest.to_text(),
        );
        assert!(themes.exists("mine"));
        assert_eq!(themes.chain("mine"), ["mine", "fall", "plain"]);
        assert!(themes.names().contains(&"mine".to_owned()));
        put(
            &themes.user_file("mine", "instruments/Kazoo.txt").unwrap(),
            "x",
        );
        let files = themes.files("mine", INSTRUMENTS);
        assert!(files.contains(&"Kazoo.txt".to_owned()) && files.contains(&"Nib.txt".to_owned()));
        assert_eq!(files, {
            let mut all = Themes::built_in().files("fall", INSTRUMENTS);
            all.push("Kazoo.txt".into());
            all.sort();
            all
        });
        assert_eq!(
            themes.read("mine", "instruments/Nib.txt"),
            Themes::built_in().read("plain", "instruments/Nib.txt")
        );
        // A circle: mine on yours on mine.
        let on = |name: &str, base: &str| Manifest {
            name: Some(name.into()),
            base: Some(base.into()),
        };
        put(
            &themes.user_file("mine", MANIFEST).unwrap(),
            &on("mine", "yours").to_text(),
        );
        put(
            &themes.user_file("yours", MANIFEST).unwrap(),
            &on("yours", "mine").to_text(),
        );
        assert_eq!(themes.chain("mine"), ["mine", "yours"]);
        assert_eq!(themes.read("mine", "instruments/Nib.txt"), None);
    }

    /// A `theme.toml` read: its name and base, comments, other keys and
    /// tables let be; written, read back.
    #[test]
    fn a_manifest_reads_its_name_and_base() {
        let text =
            "# Mine.\nname = \"mine\"\nbase = \"fall\" \ncolors = 3\n[grade]\nbase = \"x\"\n";
        let m = Manifest::parse(text);
        assert_eq!(
            (m.name.as_deref(), m.base.as_deref()),
            (Some("mine"), Some("fall"))
        );
        assert_eq!(Manifest::parse(&m.to_text()), m);
        assert_eq!(Manifest::parse(""), Manifest::default());
    }
}
