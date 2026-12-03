//! What a theme plays, made ready for the conductor ([`Stage`]): the
//! jingles (as the game plays them, or with a draft), the jingle each
//! event plays there ([`crate::themes::events`]), and the synth's slots
//! each track's instruments and each atom strike there (swaps and layers
//! resolved: [`crate::themes::swaps::struck`]). Made where the theme or the
//! libraries change, so planning reads nothing and allocates nothing.
//!
//! The synth's bank is a slot an instrument ([`Slots`], [`SLOTS`] of them,
//! then the bench's [`AUDITION`]): every patch a stage plays is given one,
//! by its name, and keeps it while it is played; one no stage plays any
//! more gives its slot to the next one needed. A user's instrument plays
//! in the game once a jingle or a swap names it.

use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock};

use jodel_synth::{Bank, Patch, PatchId};

use super::events::EventId;
use super::palette::Atom;
use crate::jingle::JingleSet;
use crate::theme::{Theme, THEMES};
use crate::themes::catalog::{Catalog, ThemeEntry};
use crate::themes::{events, swaps};

/// The bank's slots for instruments.
pub const SLOTS: usize = 256;

/// The slots the bench plays an instrument on ([`audition`]): a patch's on
/// the first, a layered one's each layer on one of its own (layers past
/// these are not played: [`crate::sfx::bench::Audition`] says so).
pub const AUDITION: usize = 8;

/// The bench's `k`th slot in the bank (`k` under [`AUDITION`]), after the
/// instruments'.
pub fn audition(k: usize) -> PatchId {
    debug_assert!(k < AUDITION, "slot {k} of {AUDITION}");
    PatchId::nth(SLOTS + k)
}

/// The bank of every slot, each as `patch` has its instrument (none there:
/// `idle`), then the bench's slots, each `idle` until it is told a patch.
pub fn bank(slots: &Slots, patch: impl Fn(&str) -> Option<Patch>, idle: Patch) -> Bank {
    let mut bank = Bank::new();
    for name in &slots.names {
        bank.add(name.as_deref().and_then(&patch).unwrap_or(idle));
    }
    for _ in 0..AUDITION {
        bank.add(idle);
    }
    bank
}

/// The instruments' slots in the synth's bank: the patch instrument each
/// holds, by its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slots {
    names: Vec<Option<String>>,
    /// Its revision: new at every change of what a slot holds.
    revision: u64,
}

impl Default for Slots {
    fn default() -> Slots {
        Slots {
            names: vec![None; SLOTS],
            revision: 0,
        }
    }
}

impl Slots {
    /// Its revision, new at every change of what a slot holds: what tells
    /// the synth the slots' patches looks again when it moves.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The slot holding the instrument `name`, if one does.
    pub fn slot(&self, name: &str) -> Option<PatchId> {
        (self.names.iter())
            .position(|n| n.as_deref() == Some(name))
            .map(PatchId::nth)
    }

    /// The instrument the slot `id` holds, if it is one of these and holds
    /// one.
    pub fn named(&self, id: PatchId) -> Option<&str> {
        self.names.get(id.index())?.as_deref()
    }

    /// Every slot holding an instrument, and its name.
    pub fn held(&self) -> impl Iterator<Item = (PatchId, &str)> {
        (self.names.iter().enumerate()).filter_map(|(k, n)| Some((PatchId::nth(k), n.as_deref()?)))
    }

    /// A slot for each of `needed` (one it has, kept; else one holding
    /// nothing `keep` keeps nor `needed` needs). Those past the last free
    /// slot get none (and are noted).
    fn place(&mut self, needed: &BTreeSet<String>, keep: &dyn Fn(&str) -> bool) {
        for name in needed {
            if self.slot(name).is_some() {
                continue;
            }
            let free = (self.names.iter())
                .position(|n| n.as_deref().is_none_or(|n| !needed.contains(n) && !keep(n)));
            match free {
                Some(k) => {
                    self.names[k] = Some(name.clone());
                    self.revision += 1;
                }
                None => crate::trace::note(format_args!(
                    "sfx: more than {SLOTS} instruments at once: {name} is not played"
                )),
            }
        }
    }
}

/// What a theme plays, ready for the conductor (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    /// The jingles.
    jingles: Arc<JingleSet>,
    /// The jingle each event plays (its place), by [`EventId`].
    events: Vec<Option<usize>>,
    /// Each jingle's (by place) tracks' instruments' slots: a track's
    /// instruments in their order, each the slots it strikes.
    strikes: Vec<Vec<Vec<Vec<PatchId>>>>,
    /// Each atom's slots, by [`Atom::ALL`]'s order.
    atoms: Vec<Vec<PatchId>>,
    /// The patch instruments it strikes, by name.
    names: BTreeSet<String>,
}

impl Stage {
    /// What `theme` (as `catalog` lists it) plays from `jingles`: the
    /// jingles its events play and those `more` names (by place), and what
    /// they play inside them, their instruments and the atoms given slots
    /// in `slots` (a slot an instrument `keep` keeps is not taken).
    pub fn build(
        jingles: Arc<JingleSet>,
        (theme, catalog): (&ThemeEntry, &Catalog),
        more: &[usize],
        (slots, keep): (&mut Slots, &dyn Fn(&str) -> bool),
    ) -> Stage {
        let events: Vec<Option<usize>> = (EventId::all())
            .map(|e| {
                let r = events::resolve(&theme.events, &catalog.jingles, e.name());
                r.found.then(|| jingles.find(&r.value)).flatten()
            })
            .collect();
        let mut played: Vec<usize> = Vec::new();
        for &root in events.iter().flatten().chain(more) {
            for k in jingles.played_from(root) {
                if !played.contains(&k) {
                    played.push(k);
                }
            }
        }
        let struck = |name: &str| swaps::struck(&theme.swaps, &catalog.shelf, name);
        let mut patches: Vec<Vec<Vec<Vec<String>>>> = vec![Vec::new(); jingles.jingles.len()];
        for &k in &played {
            patches[k] = (jingles.at(k).tracks().iter())
                .map(|t| t.instruments().iter().map(|i| struck(i)).collect())
                .collect();
        }
        let atoms: Vec<Vec<String>> = Atom::ALL.iter().map(|a| struck(a.name())).collect();
        let names: BTreeSet<String> = (patches.iter().flatten().flatten().flatten())
            .chain(atoms.iter().flatten())
            .cloned()
            .collect();
        slots.place(&names, keep);
        let ids = |names: &[String]| -> Vec<PatchId> {
            names.iter().filter_map(|n| slots.slot(n)).collect()
        };
        Stage {
            strikes: (patches.iter())
                .map(|tracks| {
                    (tracks.iter())
                        .map(|track| track.iter().map(|i| ids(i)).collect())
                        .collect()
                })
                .collect(),
            atoms: atoms.iter().map(|a| ids(a)).collect(),
            events,
            jingles,
            names,
        }
    }

    /// The built-in `theme`'s stage, as built, and the slots it was made in
    /// (fresh ones: the bank of a synth of its own).
    pub fn built_in(theme: &Theme) -> (Arc<Stage>, Slots) {
        static BUILT_IN: LazyLock<Vec<(Arc<Stage>, Slots)>> = LazyLock::new(|| {
            let catalog = Catalog::default();
            (THEMES.iter())
                .map(|t| {
                    let mut slots = Slots::default();
                    let entry = catalog.theme(t.name).expect("a built-in theme");
                    let jingles = crate::jingle::built_in();
                    let stage =
                        Stage::build(jingles, (entry, &catalog), &[], (&mut slots, &|_| false));
                    (Arc::new(stage), slots)
                })
                .collect()
        });
        let (stage, slots) = &BUILT_IN[theme.place().min(BUILT_IN.len() - 1)];
        (Arc::clone(stage), slots.clone())
    }

    /// Its jingles.
    pub fn jingles(&self) -> &Arc<JingleSet> {
        &self.jingles
    }

    /// The place of the jingle `event` plays, if it plays one.
    pub fn jingle(&self, event: EventId) -> Option<usize> {
        self.events.get(event.index()).copied().flatten()
    }

    /// The slots instrument `k` of track `track` of the jingle at `place`
    /// strikes (none: it is not played here).
    pub fn strikes(&self, place: usize, track: usize, k: usize) -> &[PatchId] {
        (self.strikes.get(place))
            .and_then(|t| t.get(track)?.get(k))
            .map_or(&[], Vec::as_slice)
    }

    /// The slots `atom` strikes.
    pub fn atom(&self, atom: Atom) -> &[PatchId] {
        &self.atoms[atom as usize]
    }

    /// The patch instruments it strikes, by name.
    pub fn names(&self) -> &BTreeSet<String> {
        &self.names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{CLASSIC, WINTER};

    /// A built-in stage: every event that plays a jingle has one, every
    /// track of a jingle an event plays strikes slots of the instruments
    /// its theme swaps in (Winter's chime its own), the atoms too; every
    /// slot holds a patch instrument there is.
    #[test]
    fn a_built_in_stage_strikes_its_theme_s_instruments() {
        let (winter, slots) = Stage::built_in(&WINTER);
        let chime = slots.slot("Winter Chime").unwrap();
        assert!(slots.slot("Chime").is_none(), "swapped away");
        let place = winter.jingle(EventId::points(None)).unwrap();
        assert_eq!(winter.jingles().at(place).name, "chime");
        assert_eq!(winter.strikes(place, 0, 0), [chime]);
        assert!(winter.jingle(EventId::trail(None)).is_none());
        assert_eq!(
            winter.atom(Atom::Singer),
            [slots.slot("Winter Singer").unwrap()]
        );
        let instruments = crate::instruments::Instruments::built_in();
        for (_, name) in slots.held() {
            assert!(instruments.patch(name).is_some(), "{name}");
        }
        let (classic, slots) = Stage::built_in(&CLASSIC);
        let brass = (classic.jingles().jingles.iter().enumerate())
            .find_map(|(k, j)| {
                let t = j
                    .tracks()
                    .iter()
                    .position(|t| t.instruments() == ["Brass"])?;
                Some(classic.strikes(k, t, 0).to_vec())
            })
            .unwrap();
        let layers = ["BrassSaw", "BrassPd"].map(|n| slots.slot(n).unwrap());
        assert_eq!(brass, layers);
    }

    /// Slots kept as they are where their instruments are still needed (or
    /// kept), a new one in a slot no stage needs.
    #[test]
    fn a_slot_stays_with_its_instrument() {
        let mut slots = Slots::default();
        let names = |n: &[&str]| n.iter().map(|s| (*s).to_owned()).collect::<BTreeSet<_>>();
        slots.place(&names(&["A", "B"]), &|_| false);
        let (a, b) = (slots.slot("A").unwrap(), slots.slot("B").unwrap());
        slots.place(&names(&["B", "C"]), &|n| n == "A");
        assert_eq!((slots.slot("A"), slots.slot("B")), (Some(a), Some(b)));
        let c = slots.slot("C").unwrap();
        assert!(c != a && c != b);
        slots.place(&names(&["D"]), &|_| false);
        assert_eq!(slots.held().count(), 3, "D in a slot none needs");
        assert_eq!(slots.named(slots.slot("D").unwrap()), Some("D"));
    }
}
