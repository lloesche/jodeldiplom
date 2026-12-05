//! The themes and the libraries as the tabs list them ([`Catalog`]): every
//! theme there is, built in and the user's, each with its base, whether it
//! is built in and whether the user has a folder of it, its tables read
//! (its events' jingles and its instruments' swaps: [`super::table`]), the
//! jingle each event plays and the instrument each one the game plays is
//! swapped for there; beside them the instruments ([`Shelf`]: each
//! layered one's layers too, and by kind, what a swap is chosen from) and
//! the jingles ([`crate::jingle::Shelf`]). It is read once where the
//! themes and the libraries are (at the start, and on the library's
//! thread after each of its jobs), so the window never reads a file to
//! draw it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock};

use super::table::{Maps, Resolved};
use super::{built_in_file, events, swaps, Source, Themes, MANIFEST};
use crate::events::EventId;
use crate::instruments::{Entry, Instruments, Kind, Shelf};
use crate::jingle::{JingleSet, Jingles};
use crate::sfx::conductor::Atom;

/// A theme as the tabs list it.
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
    /// Its events' table, as its layers have it.
    pub events: Maps,
    /// Its swaps' table, as its layers have it.
    pub swaps: Maps,
    /// Every event, in order, with the jingle it plays there.
    pub jingles: Vec<Resolved>,
    /// Every instrument the game plays (the jingles' and the code's) or
    /// the theme swaps, by name, with what it is swapped for there.
    pub swapped: Vec<Resolved>,
}

/// The themes and the libraries as the tabs list them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Catalog {
    /// Every theme, by its name's order.
    pub themes: Arc<[ThemeEntry]>,
    /// The instruments' patches, by their names' order: what a swap of
    /// one is chosen from.
    pub patches: Arc<[Entry]>,
    /// Its layered instruments, the same way.
    pub layered: Arc<[Entry]>,
    /// The instruments as the Synth tab lists them: every one in the
    /// list's order, each layered one's layers, the names a new one cannot
    /// have.
    pub shelf: Shelf,
    /// The jingles the same way.
    pub jingles: crate::jingle::Shelf,
    /// The jingles (as the game plays them) that play each instrument, by
    /// its name.
    pub played_by: Arc<BTreeMap<String, Vec<String>>>,
    /// Every theme's dough, through its layers ([`super::dough::look`]):
    /// what Karaoke mode's words are made of.
    pub doughs: Doughs,
    /// Its revision: new at every read, never one another catalog had
    /// (what is made of it is made again when it moves).
    pub revision: u64,
}

impl Default for Catalog {
    /// The built-in themes and libraries.
    fn default() -> Catalog {
        static BUILT_IN: LazyLock<Catalog> = LazyLock::new(|| {
            Catalog::read(
                &Themes::built_in(),
                &Instruments::built_in(),
                (&Jingles::built_in(), &crate::jingle::built_in()),
            )
        });
        BUILT_IN.clone()
    }
}

/// The jingles of `jingles` that play each instrument, by its name.
fn played_by(jingles: &JingleSet) -> BTreeMap<String, Vec<String>> {
    let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for j in &jingles.jingles {
        for i in j.instruments() {
            by.entry(i.to_owned()).or_default().push(j.name.clone());
        }
    }
    by
}

/// What plays an instrument: the layered instruments it is a layer of, the
/// jingles that play it, the themes that swap it in ([`Catalog::instrument_users`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Users {
    /// The layered instruments.
    pub layered: Vec<String>,
    /// The jingles.
    pub jingles: Vec<String>,
    /// The themes.
    pub themes: Vec<String>,
}

impl Users {
    /// Whether nothing plays it.
    pub fn is_empty(&self) -> bool {
        self.layered.is_empty() && self.jingles.is_empty() && self.themes.is_empty()
    }

    /// What plays it, said (`a layer of Big Brass; played by the jingle
    /// zap; swapped in by winter`).
    pub fn said(&self) -> String {
        let parts = [
            ("a layer of", &self.layered),
            ("played by the jingles", &self.jingles),
            ("swapped in by the themes", &self.themes),
        ];
        (parts.iter())
            .filter(|(_, names)| !names.is_empty())
            .map(|(what, names)| format!("{what} {}", names.join(", ")))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// What plays a jingle: the jingles that play it inside them, the themes
/// whose events play it ([`Catalog::jingle_users`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JingleUsers {
    /// The jingles.
    pub jingles: Vec<String>,
    /// The themes.
    pub themes: Vec<String>,
}

impl JingleUsers {
    /// Whether nothing plays it.
    pub fn is_empty(&self) -> bool {
        self.jingles.is_empty() && self.themes.is_empty()
    }

    /// What plays it, said (`played inside the jingles fanfare; played by
    /// the themes winter`).
    pub fn said(&self) -> String {
        let parts = [
            ("played inside the jingles", &self.jingles),
            ("played by the themes", &self.themes),
        ];
        (parts.iter())
            .filter(|(_, names)| !names.is_empty())
            .map(|(what, names)| format!("{what} {}", names.join(", ")))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// Every theme's dough by its name ([`Catalog::doughs`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Doughs(pub Arc<BTreeMap<String, crate::dough::Look>>);

// A dough's numbers are read in their ranges (never NaN): equal to
// themselves.
impl Eq for Doughs {}

impl Doughs {
    /// `theme`'s dough (one not there: the built-in one, Plain's if it is
    /// not built in either).
    pub fn of(&self, theme: &str) -> &crate::dough::Look {
        self.0
            .get(theme)
            .unwrap_or_else(|| super::dough::built_in(theme))
    }
}

impl Catalog {
    /// Every theme of `themes`, its tables resolved over `instruments` and
    /// `jingles` (the library, and its jingles as read already: as the
    /// game plays them), and both libraries' lists.
    pub fn read(
        themes: &Themes,
        instruments: &Instruments,
        (jingles, set): (&Jingles, &JingleSet),
    ) -> Catalog {
        let shelf = Shelf::of(instruments);
        let jingle_shelf = crate::jingle::Shelf::read_by(jingles, |name| {
            set.find(name).map(|k| set.at(k).clone())
        });
        let played_by = played_by(set);
        // Every instrument the game plays: each atom (the code's), and each
        // one a jingle plays.
        let atoms = Atom::ALL.iter().map(|a| a.name().to_owned());
        let played: BTreeSet<String> = atoms.chain(played_by.keys().cloned()).collect();
        let entries = (themes.names().into_iter())
            .map(|name| {
                let mine = (themes.layers(&name, MANIFEST).iter())
                    .any(|l| l.theme == name && l.source == Source::User);
                let events = events::maps(themes, &name);
                let swaps = swaps::maps(themes, &name);
                let jingles = (EventId::all())
                    .map(|e| events::resolve(&events, &jingle_shelf, e.name()))
                    .collect();
                let mut named = played.clone();
                named.extend(swaps.keys());
                let swapped = (named.iter())
                    .map(|i| swaps::resolve(&swaps, &shelf, i))
                    .collect();
                ThemeEntry {
                    base: themes.chain(&name).get(1).cloned(),
                    built_in: built_in_file(&name, MANIFEST).is_some(),
                    mine,
                    events,
                    swaps,
                    jingles,
                    swapped,
                    name,
                }
            })
            .collect();
        let doughs = (themes.names().into_iter())
            .map(|name| {
                let look = super::dough::look(themes, &name);
                (name, look)
            })
            .collect();
        let mut list = shelf.entries().to_vec();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        let (patches, layered): (Vec<Entry>, Vec<Entry>) =
            list.into_iter().partition(|e| e.kind == Kind::Patch);
        Catalog {
            themes: entries,
            patches: patches.into(),
            layered: layered.into(),
            shelf,
            jingles: jingle_shelf,
            played_by: Arc::new(played_by),
            doughs: Doughs(Arc::new(doughs)),
            revision: crate::library::next_revision(),
        }
    }

    /// The instruments of `kind`, by name.
    pub fn instruments(&self, kind: Kind) -> &[Entry] {
        match kind {
            Kind::Patch => &self.patches,
            Kind::Layered => &self.layered,
        }
    }

    /// The layered instrument `name`'s layers, in order.
    pub fn layers(&self, name: &str) -> Option<&[String]> {
        self.shelf.names(name)
    }

    /// What plays the instrument `name`: the layered instruments it is a
    /// layer of, the jingles that play it, and the themes whose swaps (any
    /// of their layers') swap it in. It cannot be deleted while any does,
    /// nor renamed while a layered one does (the jingles and the user's
    /// swaps are renamed with it: [`crate::store::library`]).
    pub fn instrument_users(&self, name: &str) -> Users {
        Users {
            layered: (self.shelf.used_by(name).into_iter().map(str::to_owned)).collect(),
            jingles: self.played_by.get(name).cloned().unwrap_or_default(),
            themes: (self.themes.iter())
                .filter(|t| t.swaps.maps_to(name))
                .map(|t| t.name.clone())
                .collect(),
        }
    }

    /// What plays the jingle `name`: the jingles that play it inside them,
    /// and the themes whose events (any of their layers') play it. It
    /// cannot be deleted while any does, nor renamed while a jingle does
    /// (the user's events are renamed with it: [`crate::store::library`]).
    pub fn jingle_users(&self, name: &str) -> JingleUsers {
        JingleUsers {
            jingles: (self.jingles.used_by(name).into_iter().map(str::to_owned)).collect(),
            themes: (self.themes.iter())
                .filter(|t| t.events.maps_to(name))
                .map(|t| t.name.clone())
                .collect(),
        }
    }

    /// The theme named `name`, if there is one.
    pub fn theme(&self, name: &str) -> Option<&ThemeEntry> {
        self.themes.iter().find(|t| t.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::themes::table::Mapped;

    /// The built-in catalog: every built-in theme, Plain without a base
    /// and the rest on it, none the user's; Winter's chime its own, and
    /// Classic's every instrument itself; every event listed with its
    /// jingle (the diploma's points on the phrases' chimes, Plain's).
    #[test]
    fn the_built_in_catalog_lists_every_theme_its_swaps_and_events() {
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
            assert_eq!(t.jingles.len(), crate::events::COUNT);
        }
        let swap = |theme: &str, instrument: &str| {
            (c.theme(theme).unwrap().swapped.iter())
                .find(|r| r.key == instrument)
                .cloned()
                .unwrap()
        };
        assert_eq!(swap("winter", "Chime").from, Mapped::Own(Source::BuiltIn));
        assert_eq!(swap("winter", "Brass").from, Mapped::Default);
        let classic = c.theme("classic").unwrap();
        assert!(classic.swapped.iter().all(|r| r.from == Mapped::Default));
        assert!(
            classic.swapped.iter().any(|r| r.key == "Glitter"),
            "a jingle's"
        );
        let points = (classic.jingles.iter())
            .find(|r| r.key == "points-good")
            .unwrap();
        assert_eq!(points.value, "chime-good");
        assert!(c.patches.iter().any(|e| e.name == "Chime"));
        assert!(c.patches.windows(2).all(|w| w[0].name <= w[1].name));
        assert!(c.layered.iter().all(|e| e.kind == Kind::Layered));
        assert_eq!(c.layers("Brass").unwrap(), ["BrassSaw", "BrassPd"]);
        assert!(c.jingles.entry("rung-x32").is_some());
    }
}
