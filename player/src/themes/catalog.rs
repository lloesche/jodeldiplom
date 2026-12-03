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

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use super::table::{Maps, Resolved};
use super::{built_in_file, events, swaps, Source, Themes, MANIFEST};
use crate::instruments::{Entry, Instruments, Kind, Shelf};
use crate::jingle::{JingleSet, Jingles};
use crate::sfx::conductor::events::EventId;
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
    /// Its revision: new at every read, never one another catalog had
    /// (what is made of it is made again when it moves).
    pub revision: u64,
}

/// A revision no catalog has had before.
fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Default for Catalog {
    /// The built-in themes and libraries.
    fn default() -> Catalog {
        static BUILT_IN: LazyLock<Catalog> = LazyLock::new(|| {
            Catalog::read(
                &Themes::built_in(),
                &Instruments::built_in(),
                &Jingles::built_in(),
            )
        });
        BUILT_IN.clone()
    }
}

/// Every instrument the game plays: each atom (the code's), and each one
/// a jingle of `jingles` plays.
fn played(jingles: &JingleSet) -> BTreeSet<String> {
    let atoms = Atom::ALL.iter().map(|a| a.name().to_owned());
    let tracks =
        (jingles.jingles.iter()).flat_map(|j| j.instruments().into_iter().map(str::to_owned));
    atoms.chain(tracks).collect()
}

impl Catalog {
    /// Every theme of `themes`, its tables resolved over `instruments` and
    /// `jingles`, and both libraries' lists.
    pub fn read(themes: &Themes, instruments: &Instruments, jingles: &Jingles) -> Catalog {
        let shelf = Shelf::of(instruments);
        let jingle_shelf = crate::jingle::Shelf::of(jingles);
        let played = played(&JingleSet::of(jingles));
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
            revision: next_revision(),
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
            assert_eq!(t.jingles.len(), crate::sfx::conductor::events::COUNT);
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
