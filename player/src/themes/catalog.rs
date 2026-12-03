//! The themes as the Themes tab lists them ([`Catalog`]): every theme
//! there is, built in and the user's, each with its base, whether it is
//! built in and whether the user has a folder of it, every role of it
//! with the sound it plays, and its layered roles' atoms (one pass:
//! [`roles::resolve_theme`]; the game's bank is made of it too,
//! [`roles::RoleBank::from_catalog`]). Beside them the sound library's
//! sounds by kind, which a role's sound is chosen from, and the library as
//! the Synth tab lists it ([`Shelf`]: each layered sound's layers too).
//! It is read once where the themes and the sounds are (at the start, and
//! on the library's thread after each of its jobs), so the window never
//! reads a file to draw it.

use std::sync::{Arc, LazyLock};

use super::roles::{self, LayeredRoles, RoleSound};
use super::{built_in_file, Source, Themes, MANIFEST};
use crate::sounds::{Entry, Kind, Shelf, Sounds};

/// A theme as the tab lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThemeEntry {
    /// Its name (its folder's).
    pub name: String,
    /// The theme it is based on, if it has one there is.
    pub base: Option<String>,
    /// Whether it is built into the player.
    pub built_in: bool,
    /// Whether the user's themes have a folder of it (a theme of the
    /// user's own, or files over a built-in one).
    pub mine: bool,
    /// Every role in it with the sound it plays, the atoms' first.
    pub roles: Vec<RoleSound>,
    /// Its layered roles a sound plays, each with the atoms it strikes.
    pub layered: LayeredRoles,
}

/// The themes and the sound library as the tab lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Catalog {
    /// Every theme, by its name's order.
    pub themes: Arc<[ThemeEntry]>,
    /// The sound library's patches, by their names' order: what an
    /// atom's role is chosen from.
    pub patches: Arc<[Entry]>,
    /// Its layered sounds, the same way: what a layered role is chosen
    /// from.
    pub layered: Arc<[Entry]>,
    /// The library as the Synth tab lists it: every sound in the list's
    /// order, each layered sound's layers, the names a new sound cannot
    /// have ([`Shelf`]).
    pub shelf: Shelf,
}

impl Default for Catalog {
    /// The built-in themes and sounds.
    fn default() -> Catalog {
        static BUILT_IN: LazyLock<Catalog> =
            LazyLock::new(|| Catalog::read(&Themes::built_in(), &Sounds::built_in()));
        BUILT_IN.clone()
    }
}

impl Catalog {
    /// Every theme of `themes`, its roles played on `sounds`, and
    /// `sounds`' list.
    pub fn read(themes: &Themes, sounds: &Sounds) -> Catalog {
        let entries = (themes.names().into_iter())
            .map(|name| {
                let mine = (themes.layers(&name, MANIFEST).iter())
                    .any(|l| l.theme == name && l.source == Source::User);
                let (roles, layered) = roles::resolve_theme(themes, sounds, &name);
                ThemeEntry {
                    base: themes.chain(&name).get(1).cloned(),
                    built_in: built_in_file(&name, MANIFEST).is_some(),
                    mine,
                    roles,
                    layered,
                    name,
                }
            })
            .collect();
        let shelf = Shelf::of(sounds);
        let mut list = shelf.entries().to_vec();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        let (patches, layered): (Vec<Entry>, Vec<Entry>) =
            list.into_iter().partition(|e| e.kind == Kind::Patch);
        Catalog {
            themes: entries,
            patches: patches.into(),
            layered: layered.into(),
            shelf,
        }
    }

    /// The sounds of `kind`, by name.
    pub fn sounds(&self, kind: Kind) -> &[Entry] {
        match kind {
            Kind::Patch => &self.patches,
            Kind::Layered => &self.layered,
        }
    }

    /// The layered sound `name`'s layers (roles' names), in order.
    pub fn layers(&self, name: &str) -> Option<&[String]> {
        self.shelf.layers(name)
    }

    /// The theme named `name`, if there is one.
    pub fn theme(&self, name: &str) -> Option<&ThemeEntry> {
        self.themes.iter().find(|t| t.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::themes::roles::Mapped;

    /// The built-in catalog: every built-in theme, Plain without a base
    /// and the rest on it, none the user's; Winter's chime its own, and
    /// Classic's every role on the sound named like it.
    #[test]
    fn the_built_in_catalog_lists_every_theme_and_its_roles() {
        let c = Catalog::default();
        let names: Vec<&str> = c.themes.iter().map(|t| t.name.as_str()).collect();
        assert!(
            names.contains(&"plain") && names.contains(&"winter"),
            "{names:?}"
        );
        for t in c.themes.iter() {
            assert!(t.built_in && !t.mine, "{}", t.name);
            let base = (t.name != super::super::PLAIN).then(|| "plain".to_owned());
            assert_eq!(t.base, base, "{}", t.name);
        }
        let chime = |theme: &str| {
            (c.theme(theme).unwrap().roles.iter())
                .find(|r| r.role == "Chime")
                .cloned()
                .unwrap()
        };
        assert_eq!(chime("winter").from, Mapped::Own(Source::BuiltIn));
        let classic = c.theme("classic").unwrap();
        assert!(classic.roles.iter().all(|r| r.from == Mapped::Default));
        assert!(c.patches.iter().any(|e| e.name == "Chime"));
        assert!(c.patches.windows(2).all(|w| w[0].name <= w[1].name));
        assert!(c.layered.iter().all(|e| e.kind == Kind::Layered));
        assert_eq!(c.layers("Brass").unwrap(), ["BrassSaw", "BrassPd"]);
        let winter = c.theme("winter").unwrap();
        assert!(winter.layered.iter().any(|(r, _)| r == "Brass"));
    }
}
