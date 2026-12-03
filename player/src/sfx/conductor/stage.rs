//! What a theme plays, made ready for the conductor ([`Stage`]): the
//! jingles (as the game plays them, or with a draft), the jingle each
//! event plays there ([`crate::themes::events`]), and the synth's slots
//! each track's instruments and each atom strike there (swaps and layers
//! resolved: [`crate::themes::swaps::struck`]). Made where the theme or the
//! libraries change, so planning reads nothing and allocates nothing.
//!
//! The synth's bank is a slot an instrument ([`Slots`], [`SLOTS`] of them,
//! then the bench's [`AUDITION`]), held by one owner ([`Stages`]: the
//! game's stage, the sequencer's preview, and those they replaced that may
//! still ring). Every patch a stage plays is given a slot by its name and
//! keeps it while any of those plays it: a new one takes an empty slot,
//! and only with none left the one needed longest ago that none of them
//! plays. So a theme switched mid-song leaves what rings, and what is
//! cued, on the patches it started on. A user's instrument plays in the
//! game once a jingle or a swap names it.

use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock};

use jodel_synth::{Bank, Patch, PatchId};

use super::palette::Atom;
use crate::events::EventId;
use crate::jingle::JingleSet;
use crate::theme::{Theme, THEMES};
use crate::themes::catalog::{Catalog, ThemeEntry};
use crate::themes::swaps;

/// The bank's slots for instruments.
pub const SLOTS: usize = 256;

/// The slots the bench plays an instrument on ([`audition`]): a patch's on
/// the first, a layered one's each layer on one of its own (layers past
/// these are not played: [`crate::sfx::bench::Audition`] says so).
pub const AUDITION: usize = 8;

/// How many stages replaced (of the game's, and of the previews') are kept
/// as if they still played (their
/// slots not taken while they may ring: a theme switched, a preview
/// replaced).
const RINGING: usize = 2;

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
/// holds, by its name, and when a stage last needed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slots {
    names: Vec<Option<String>>,
    /// Each slot's last placing that needed it.
    needed: Vec<u64>,
    /// The placings so far.
    placings: u64,
    /// Its revision: new at every change of what a slot holds.
    revision: u64,
}

impl Default for Slots {
    fn default() -> Slots {
        Slots {
            names: vec![None; SLOTS],
            needed: vec![0; SLOTS],
            placings: 0,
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

    /// A slot for each of `needed`: the one it has, else an empty one, else
    /// (the bank full) the one needed longest ago of those neither `needed`
    /// nor kept by `keep` (a stage that may still ring). Those past that get
    /// none (and are noted).
    fn place(&mut self, needed: &BTreeSet<String>, keep: &dyn Fn(&str) -> bool) {
        self.placings += 1;
        for name in needed {
            if let Some(id) = self.slot(name) {
                self.needed[id.index()] = self.placings;
                continue;
            }
            let empty = self.names.iter().position(Option::is_none);
            let free = empty.or_else(|| {
                (self.names.iter().enumerate())
                    .filter(|(_, n)| {
                        n.as_deref()
                            .is_some_and(|n| !needed.contains(n) && !keep(n))
                    })
                    .min_by_key(|(k, _)| self.needed[*k])
                    .map(|(k, _)| k)
            });
            match free {
                Some(k) => {
                    self.names[k] = Some(name.clone());
                    self.needed[k] = self.placings;
                    self.revision += 1;
                }
                None => crate::trace::note(format_args!(
                    "sfx: more than {SLOTS} instruments at once: {name} is not played"
                )),
            }
        }
    }
}

/// What a stage is made of: a theme as the catalog lists it, the catalog,
/// and whether an instrument has a patch to play (the book's: one that has
/// none, a file that does not read, gets no slot).
#[derive(Clone, Copy)]
pub struct Made<'a> {
    /// The theme.
    pub theme: &'a ThemeEntry,
    /// The catalog it is of.
    pub catalog: &'a Catalog,
    /// Whether the instrument named has a patch.
    pub patch: &'a dyn Fn(&str) -> bool,
}

/// What a stage plays from: every event's jingle (the game's), or one
/// jingle by its place (a preview).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roots {
    /// The jingle each event plays.
    Events,
    /// The jingle at this place alone.
    Jingle(usize),
}

/// What a theme plays, ready for the conductor (see the module).
#[derive(Clone, Debug)]
pub struct Stage {
    /// The jingles.
    jingles: Arc<JingleSet>,
    /// The jingle each event plays (its place), by [`EventId`] (none for
    /// a preview).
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
    /// What `made`'s theme plays from `jingles`, from `roots` (and what
    /// they play inside them), their instruments and the atoms (the code's
    /// calls play them anywhere) given slots in `slots`, none taken that
    /// `keep` keeps.
    fn build(
        jingles: Arc<JingleSet>,
        made: Made<'_>,
        roots: Roots,
        (slots, keep): (&mut Slots, &dyn Fn(&str) -> bool),
    ) -> Stage {
        let events: Vec<Option<usize>> = match roots {
            Roots::Events => (EventId::all())
                .map(|e| {
                    let r = (made.theme.events).resolve(e.name(), |j| jingles.find(j).is_some());
                    r.found.then(|| jingles.find(&r.value)).flatten()
                })
                .collect(),
            Roots::Jingle(_) => Vec::new(),
        };
        let from: Vec<usize> = match roots {
            Roots::Events => events.iter().flatten().copied().collect(),
            Roots::Jingle(place) => vec![place],
        };
        let mut played: Vec<usize> = Vec::new();
        for root in from {
            for k in jingles.played_from(root) {
                if !played.contains(&k) {
                    played.push(k);
                }
            }
        }
        let struck = |name: &str| -> Vec<String> {
            let mut names = swaps::struck(&made.theme.swaps, &made.catalog.shelf, name);
            names.retain(|n| (made.patch)(n));
            names
        };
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

    /// The game's stage of `made` from `jingles` on slots of its own (a
    /// synth of its own: what a theme as read plays).
    pub fn alone(jingles: Arc<JingleSet>, made: Made<'_>) -> (Stage, Slots) {
        let mut slots = Slots::default();
        let stage = Stage::build(jingles, made, Roots::Events, (&mut slots, &|_| false));
        (stage, slots)
    }

    /// The built-in `theme`'s stage, as built, and the slots it was made in
    /// (fresh ones: the bank of a synth of its own).
    pub fn built_in(theme: &Theme) -> (Arc<Stage>, Slots) {
        static BUILT_IN: LazyLock<Vec<(Arc<Stage>, Slots)>> = LazyLock::new(|| {
            let catalog = Catalog::default();
            let patch = |n: &str| crate::instruments::built_in_patch(n).is_some();
            (THEMES.iter())
                .map(|t| {
                    let theme = catalog.theme(t.name).expect("a built-in theme");
                    let made = Made {
                        theme,
                        catalog: &catalog,
                        patch: &patch,
                    };
                    let (stage, slots) = Stage::alone(crate::jingle::built_in(), made);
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

/// What the game's stage was made of: the theme, the stored jingles'
/// revision, the catalog's, and which of the catalog's patches have none
/// to play ([`presence`]).
type GameOf = (String, u64, u64, u64);

/// Which of `made`'s catalog's patch instruments have no patch to play, as
/// a number (the same for the same ones, of one catalog).
fn presence(made: &Made<'_>) -> u64 {
    (made.catalog.patches.iter().enumerate())
        .filter(|(_, e)| !(made.patch)(&e.name))
        .fold(0u64, |h, (k, _)| {
            h.wrapping_mul(0x100_0000_01B3).wrapping_add(k as u64 + 1)
        })
}

/// The synth's slots and every stage playing on them (see the module): the
/// game's, and what it was made of; the sequencer's last preview; those
/// each replaced, newest last, that may still ring (the game's and the
/// previews' apart, so previews never push out a theme left mid-song).
#[derive(Default)]
pub struct Stages {
    slots: Slots,
    game: Option<(Arc<Stage>, GameOf)>,
    preview: Option<Arc<Stage>>,
    game_ringing: Vec<Arc<Stage>>,
    preview_ringing: Vec<Arc<Stage>>,
}

impl Stages {
    /// The slots.
    pub fn slots(&self) -> &Slots {
        &self.slots
    }

    /// The game's stage, if one is made.
    pub fn game_stage(&self) -> Option<&Arc<Stage>> {
        self.game.as_ref().map(|(s, _)| s)
    }

    /// The game's stage of `made`, from the stored jingles (`jingles`: their
    /// revision, and them put together), made again where the theme, the
    /// jingles, the catalog or a patch's presence changed (the one it
    /// replaces kept ringing).
    pub fn game(
        &mut self,
        made: Made<'_>,
        (revision, jingles): (u64, impl FnOnce() -> JingleSet),
    ) -> &Arc<Stage> {
        let present = presence(&made);
        let of = (
            made.theme.name.as_str(),
            revision,
            made.catalog.revision,
            present,
        );
        let fresh =
            (self.game.as_ref()).is_some_and(|(_, (t, r, c, p))| (t.as_str(), *r, *c, *p) == of);
        if !fresh {
            let was = self.game.take().map(|(s, _)| s);
            ringing_on(&mut self.game_ringing, was);
            let stage = self.build(Arc::new(jingles()), made, Roots::Events);
            let of = (
                made.theme.name.clone(),
                revision,
                made.catalog.revision,
                present,
            );
            self.game = Some((stage, of));
        }
        &self.game.as_ref().expect("made just now").0
    }

    /// The stage of a preview of the jingle at `place` of `jingles` in
    /// `made`'s theme (the last one it replaces kept ringing).
    pub fn preview(&mut self, made: Made<'_>, jingles: Arc<JingleSet>, place: usize) -> Arc<Stage> {
        let was = self.preview.take();
        ringing_on(&mut self.preview_ringing, was);
        let stage = self.build(jingles, made, Roots::Jingle(place));
        self.preview = Some(Arc::clone(&stage));
        stage
    }

    /// A stage built on the slots, none taken that a stage plays.
    fn build(&mut self, jingles: Arc<JingleSet>, made: Made<'_>, roots: Roots) -> Arc<Stage> {
        let Stages {
            slots,
            game,
            preview,
            game_ringing,
            preview_ringing,
        } = self;
        let playing: Vec<&Arc<Stage>> = (game.iter().map(|(s, _)| s))
            .chain(preview.iter())
            .chain(game_ringing.iter())
            .chain(preview_ringing.iter())
            .collect();
        let keep = |n: &str| playing.iter().any(|s| s.names.contains(n));
        Arc::new(Stage::build(jingles, made, roots, (slots, &keep)))
    }
}

/// `was` (a stage replaced) kept `ringing`, the oldest let go past
/// [`RINGING`].
fn ringing_on(ringing: &mut Vec<Arc<Stage>>, was: Option<Arc<Stage>>) {
    ringing.extend(was);
    let over = ringing.len().saturating_sub(RINGING);
    ringing.drain(..over);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{CLASSIC, HALLOWEEN, WINTER};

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

    /// A slot stays with its instrument while it is needed or kept; a new
    /// one takes an empty slot first, and with none left the one needed
    /// longest ago that is neither needed nor kept; with none of those, it
    /// is not played.
    #[test]
    fn a_slot_stays_with_its_instrument() {
        let mut slots = Slots::default();
        let names = |n: &[&str]| n.iter().map(|s| (*s).to_owned()).collect::<BTreeSet<_>>();
        slots.place(&names(&["A", "B"]), &|_| false);
        let (a, b) = (slots.slot("A").unwrap(), slots.slot("B").unwrap());
        slots.place(&names(&["B", "C"]), &|_| false);
        assert_eq!((slots.slot("A"), slots.slot("B")), (Some(a), Some(b)));
        let c = slots.slot("C").unwrap();
        assert!(c != a && c != b, "an empty slot, A's left as it is");
        // The bank full: the one needed longest ago that is not kept.
        let many: Vec<String> = (0..SLOTS - 3).map(|k| format!("n{k}")).collect();
        let many: BTreeSet<String> = many.into_iter().collect();
        slots.place(&many, &|_| false);
        assert_eq!(slots.held().count(), SLOTS);
        slots.place(&names(&["D"]), &|n| n == "A");
        assert_eq!(slots.slot("D"), Some(b), "B's: needed before C, A kept");
        assert_eq!(slots.slot("A"), Some(a));
        let before = slots.clone();
        let all: BTreeSet<String> = (slots.held().map(|(_, n)| n.to_owned())).collect();
        slots.place(&names(&["E"]), &|n| all.contains(n));
        assert_eq!(
            slots,
            Slots {
                placings: before.placings + 1,
                ..before
            },
            "none free"
        );
    }

    /// The game's stage switched to another theme leaves the one it
    /// replaced its slots (what rings and what is cued plays on as it
    /// started), the new theme's instruments in empty ones; it is made
    /// again only where what it is made of changed; a preview takes no slot
    /// a stage plays.
    #[test]
    fn a_theme_switched_leaves_the_slots_that_ring() {
        let catalog = Catalog::default();
        let patch = |n: &str| crate::instruments::built_in_patch(n).is_some();
        let made = |theme: &Theme| Made {
            theme: catalog.theme(theme.name).unwrap(),
            catalog: &catalog,
            patch: &patch,
        };
        let mut stages = Stages::default();
        let jingles = || (*crate::jingle::built_in()).clone();
        let classic = Arc::clone(stages.game(made(&CLASSIC), (1, jingles)));
        let held: Vec<(PatchId, String)> =
            (stages.slots().held().map(|(id, n)| (id, n.to_owned()))).collect();
        let again = stages.game(made(&CLASSIC), (1, || unreachable!("not made again")));
        assert!(Arc::ptr_eq(&classic, again));
        let halloween = Arc::clone(stages.game(made(&HALLOWEEN), (1, jingles)));
        for (id, name) in &held {
            assert_eq!(
                stages.slots().named(*id),
                Some(name.as_str()),
                "{name} kept"
            );
        }
        let pop = halloween.atom(Atom::Pop)[0];
        assert_eq!(stages.slots().named(pop), Some("Halloween Pop"));
        assert_ne!(classic.atom(Atom::Pop), [pop]);
        let set = crate::jingle::built_in();
        let zap = set.find("zap").unwrap();
        let preview = stages.preview(made(&WINTER), Arc::clone(&set), zap);
        assert!(preview.jingle(EventId::ZAP).is_none(), "one jingle alone");
        for (id, name) in &held {
            assert_eq!(
                stages.slots().named(*id),
                Some(name.as_str()),
                "{name} kept"
            );
        }
        assert!(preview.names().len() < halloween.names().len());
        // Previews after previews leave the theme left mid-song ringing.
        for _ in 0..3 {
            stages.preview(made(&WINTER), Arc::clone(&set), zap);
        }
        assert!(Arc::ptr_eq(&stages.game_ringing[0], &classic));
        // A patch gone (a file that no longer reads): made again, without it.
        let pop = |n: &str| n != "Halloween Pop" && patch(n);
        let without = Made {
            patch: &pop,
            ..made(&HALLOWEEN)
        };
        let again = stages.game(without, (1, jingles));
        assert!(!Arc::ptr_eq(again, &halloween) && again.atom(Atom::Pop).is_empty());
    }
}
