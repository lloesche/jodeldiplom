//! What a theme plays, made ready for the conductor ([`Stage`]): the
//! jingles (as the game plays them, or with a draft), the jingle each
//! event plays there ([`crate::themes::events`]), and the synth's slots
//! each track's instruments and each atom strike there (each swapped as
//! the theme swaps it, [`crate::themes::swaps::resolve`], then every layer
//! of it). Made where the theme or the libraries change, so planning reads
//! nothing and allocates nothing.
//!
//! The synth's bank is a slot a sound ([`Slots`], [`SLOTS`] of them, then
//! the bench's [`AUDITION`]): an instrument's layer ([`Sound`]), held by
//! one owner ([`Stages`]: the game's stage, the sequencer's preview, and
//! those they replaced that may still ring). Every sound a stage plays is
//! given a slot and keeps it while any of those plays it: a new one takes
//! an empty slot, and only with none left the one needed longest ago that
//! none of them plays. So a theme switched mid-song leaves what rings, and
//! what is cued, on the patches it started on. A user's instrument plays
//! in the game once a jingle or a swap names it.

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

/// The slots the bench plays an instrument on ([`audition`]): each layer
/// on one of its own, as many as an instrument has at most, so it always
/// plays every one, as the game does.
pub const AUDITION: usize = crate::instruments::MOST_LAYERS;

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

/// A sound the synth's bank holds in a slot: an instrument's layer, by
/// their names (in this order, so an instrument's layers sit together).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Sound {
    /// The instrument.
    pub instrument: String,
    /// Its layer's label.
    pub layer: String,
}

impl Sound {
    /// The plain instrument `name`'s one sound (its layer labelled as it).
    pub fn plain(name: &str) -> Sound {
        Sound {
            instrument: name.to_owned(),
            layer: name.to_owned(),
        }
    }
}

/// The bank of every slot, each as `patch` has its sound (none there:
/// `idle`), then the bench's slots, each `idle` until it is told a patch.
pub fn bank(slots: &Slots, patch: impl Fn(&Sound) -> Option<Patch>, idle: Patch) -> Bank {
    let mut bank = Bank::new();
    for sound in &slots.sounds {
        bank.add(sound.as_ref().and_then(&patch).unwrap_or(idle));
    }
    for _ in 0..AUDITION {
        bank.add(idle);
    }
    bank
}

/// The sounds' slots in the synth's bank: the sound each holds, and when a
/// stage last needed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slots {
    sounds: Vec<Option<Sound>>,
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
            sounds: vec![None; SLOTS],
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

    /// The slot holding `sound`, if one does.
    pub fn slot(&self, sound: &Sound) -> Option<PatchId> {
        (self.sounds.iter())
            .position(|s| s.as_ref() == Some(sound))
            .map(PatchId::nth)
    }

    /// The sound the slot `id` holds, if it is one of these and holds one.
    pub fn sound(&self, id: PatchId) -> Option<&Sound> {
        self.sounds.get(id.index())?.as_ref()
    }

    /// Every slot holding a sound, and the sound.
    pub fn held(&self) -> impl Iterator<Item = (PatchId, &Sound)> {
        (self.sounds.iter().enumerate()).filter_map(|(k, s)| Some((PatchId::nth(k), s.as_ref()?)))
    }

    /// A slot for each of `needed`: the one it has, else an empty one, else
    /// (the bank full) the one needed longest ago of those neither `needed`
    /// nor kept by `keep` (a stage that may still ring). Those past that get
    /// none (and are noted).
    fn place(&mut self, needed: &BTreeSet<Sound>, keep: &dyn Fn(&Sound) -> bool) {
        self.placings += 1;
        for sound in needed {
            if let Some(id) = self.slot(sound) {
                self.needed[id.index()] = self.placings;
                continue;
            }
            let empty = self.sounds.iter().position(Option::is_none);
            let free = empty.or_else(|| {
                (self.sounds.iter().enumerate())
                    .filter(|(_, s)| s.as_ref().is_some_and(|s| !needed.contains(s) && !keep(s)))
                    .min_by_key(|(k, _)| self.needed[*k])
                    .map(|(k, _)| k)
            });
            match free {
                Some(k) => {
                    self.sounds[k] = Some(sound.clone());
                    self.needed[k] = self.placings;
                    self.revision += 1;
                }
                None => crate::trace::note(format_args!(
                    "sfx: more than {SLOTS} sounds at once: {}'s {} is not played",
                    sound.instrument, sound.layer
                )),
            }
        }
    }
}

/// What a stage is made of: a theme as the catalog lists it, the catalog,
/// and the labels of an instrument's layers (the book's as stored: one
/// that has none, a file that does not read, gets no slot).
#[derive(Clone, Copy)]
pub struct Made<'a> {
    /// The theme.
    pub theme: &'a ThemeEntry,
    /// The catalog it is of.
    pub catalog: &'a Catalog,
    /// The labels of the layers of the instrument named.
    pub layers: &'a dyn Fn(&str) -> Vec<String>,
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
    /// The sounds it strikes.
    sounds: BTreeSet<Sound>,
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
        (slots, keep): (&mut Slots, &dyn Fn(&Sound) -> bool),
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
        let struck = |name: &str| -> Vec<Sound> {
            let to = swaps::resolve(&made.theme.swaps, &made.catalog.shelf, name).value;
            ((made.layers)(&to).into_iter())
                .map(|layer| Sound {
                    instrument: to.clone(),
                    layer,
                })
                .collect()
        };
        let mut sounds: Vec<Vec<Vec<Vec<Sound>>>> = vec![Vec::new(); jingles.jingles.len()];
        for &k in &played {
            sounds[k] = (jingles.at(k).tracks().iter())
                .map(|t| t.instruments().iter().map(|i| struck(i)).collect())
                .collect();
        }
        let atoms: Vec<Vec<Sound>> = Atom::ALL.iter().map(|a| struck(a.name())).collect();
        let all: BTreeSet<Sound> = (sounds.iter().flatten().flatten().flatten())
            .chain(atoms.iter().flatten())
            .cloned()
            .collect();
        slots.place(&all, keep);
        let ids = |sounds: &[Sound]| -> Vec<PatchId> {
            sounds.iter().filter_map(|s| slots.slot(s)).collect()
        };
        Stage {
            strikes: (sounds.iter())
                .map(|tracks| {
                    (tracks.iter())
                        .map(|track| track.iter().map(|i| ids(i)).collect())
                        .collect()
                })
                .collect(),
            atoms: atoms.iter().map(|a| ids(a)).collect(),
            events,
            jingles,
            sounds: all,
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
            (THEMES.iter())
                .map(|t| {
                    let theme = catalog.theme(t.name).expect("a built-in theme");
                    let made = Made {
                        theme,
                        catalog: &catalog,
                        layers: &built_in_labels,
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

    /// The sounds it strikes.
    pub fn sounds(&self) -> &BTreeSet<Sound> {
        &self.sounds
    }
}

/// The patch of `sound` as built, if there is such a built-in layer.
pub fn built_in_sound(sound: &Sound) -> Option<Patch> {
    Some(
        crate::instruments::built_in(&sound.instrument)?
            .layer(&sound.layer)?
            .patch,
    )
}

/// The labels of the built-in instrument `name`'s layers, as built (none:
/// there is no such instrument).
pub fn built_in_labels(name: &str) -> Vec<String> {
    crate::instruments::built_in(name).map_or_else(Vec::new, |i| i.labels())
}

/// What the game's stage was made of: the theme, the stored jingles'
/// revision, the catalog's, and the stored instruments' (which patches
/// there are to play: [`crate::core::book::Book::stored_revision`]).
type GameOf = (String, u64, u64, u64);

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
    /// revision, the stored instruments' (`patches`), and the jingles put
    /// together), made again where the theme, the jingles, the catalog or
    /// the instruments stored changed (the one it replaces kept ringing).
    pub fn game(
        &mut self,
        made: Made<'_>,
        (revision, patches, jingles): (u64, u64, impl FnOnce() -> JingleSet),
    ) -> &Arc<Stage> {
        let of = (
            made.theme.name.as_str(),
            revision,
            made.catalog.revision,
            patches,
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
                patches,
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
        let keep = |s: &Sound| playing.iter().any(|p| p.sounds.contains(s));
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
    /// its theme swaps in (Winter's chime its own), the atoms too, a slot
    /// each layer (Brass's two); every slot holds a layer there is.
    #[test]
    fn a_built_in_stage_strikes_its_theme_s_instruments() {
        let (winter, slots) = Stage::built_in(&WINTER);
        let chime = slots.slot(&Sound::plain("Winter Chime")).unwrap();
        assert!(slots.slot(&Sound::plain("Chime")).is_none(), "swapped away");
        let place = winter.jingle(EventId::points(None)).unwrap();
        assert_eq!(winter.jingles().at(place).name, "chime");
        assert_eq!(winter.strikes(place, 0, 0), [chime]);
        assert!(winter.jingle(EventId::trail(None)).is_none());
        assert_eq!(
            winter.atom(Atom::Singer),
            [slots.slot(&Sound::plain("Winter Singer")).unwrap()]
        );
        for (_, s) in slots.held() {
            let instrument = crate::instruments::built_in(&s.instrument).unwrap();
            assert!(instrument.layer(&s.layer).is_some(), "{s:?}");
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
        let layer = |layer: &str| Sound {
            instrument: "Brass".to_owned(),
            layer: layer.to_owned(),
        };
        let layers = ["BrassPd", "BrassSaw"].map(|l| slots.slot(&layer(l)).unwrap());
        assert_eq!(brass, layers);
        // The diploma's sheet's brass, the atom: the same slots.
        assert_eq!(classic.atom(Atom::Brass), layers);
    }

    /// A slot stays with its instrument while it is needed or kept; a new
    /// one takes an empty slot first, and with none left the one needed
    /// longest ago that is neither needed nor kept; with none of those, it
    /// is not played.
    #[test]
    fn a_slot_stays_with_its_instrument() {
        let mut slots = Slots::default();
        let names = |n: &[&str]| n.iter().map(|s| Sound::plain(s)).collect::<BTreeSet<_>>();
        slots.place(&names(&["A", "B"]), &|_| false);
        let at = |slots: &Slots, n: &str| slots.slot(&Sound::plain(n));
        let (a, b) = (at(&slots, "A").unwrap(), at(&slots, "B").unwrap());
        slots.place(&names(&["B", "C"]), &|_| false);
        assert_eq!((at(&slots, "A"), at(&slots, "B")), (Some(a), Some(b)));
        let c = at(&slots, "C").unwrap();
        assert!(c != a && c != b, "an empty slot, A's left as it is");
        // The bank full: the one needed longest ago that is not kept.
        let many: BTreeSet<Sound> = (0..SLOTS - 3)
            .map(|k| Sound::plain(&format!("n{k}")))
            .collect();
        slots.place(&many, &|_| false);
        assert_eq!(slots.held().count(), SLOTS);
        slots.place(&names(&["D"]), &|s| *s == Sound::plain("A"));
        assert_eq!(at(&slots, "D"), Some(b), "B's: needed before C, A kept");
        assert_eq!(at(&slots, "A"), Some(a));
        let before = slots.clone();
        let all: BTreeSet<Sound> = (slots.held().map(|(_, s)| s.clone())).collect();
        slots.place(&names(&["E"]), &|s| all.contains(s));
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
        let made = |theme: &Theme| Made {
            theme: catalog.theme(theme.name).unwrap(),
            catalog: &catalog,
            layers: &built_in_labels,
        };
        let mut stages = Stages::default();
        let jingles = || (*crate::jingle::built_in()).clone();
        let classic = Arc::clone(stages.game(made(&CLASSIC), (1, 1, jingles)));
        let held: Vec<(PatchId, Sound)> =
            (stages.slots().held().map(|(id, s)| (id, s.clone()))).collect();
        let again = stages.game(made(&CLASSIC), (1, 1, || unreachable!("not made again")));
        assert!(Arc::ptr_eq(&classic, again));
        let halloween = Arc::clone(stages.game(made(&HALLOWEEN), (1, 1, jingles)));
        for (id, sound) in &held {
            assert_eq!(stages.slots().sound(*id), Some(sound), "{sound:?} kept");
        }
        let pop = halloween.atom(Atom::Pop)[0];
        assert_eq!(
            stages.slots().sound(pop),
            Some(&Sound::plain("Halloween Pop"))
        );
        assert_ne!(classic.atom(Atom::Pop), [pop]);
        let set = crate::jingle::built_in();
        let zap = set.find("zap").unwrap();
        let preview = stages.preview(made(&WINTER), Arc::clone(&set), zap);
        assert!(preview.jingle(EventId::ZAP).is_none(), "one jingle alone");
        for (id, sound) in &held {
            assert_eq!(stages.slots().sound(*id), Some(sound), "{sound:?} kept");
        }
        assert!(preview.sounds().len() < halloween.sounds().len());
        // Previews after previews leave the theme left mid-song ringing.
        for _ in 0..3 {
            stages.preview(made(&WINTER), Arc::clone(&set), zap);
        }
        assert!(Arc::ptr_eq(&stages.game_ringing[0], &classic));
        // An instrument gone (a file that no longer reads: the instruments
        // read again, their stored revision new): made again, without it.
        let pop = |n: &str| match n {
            "Halloween Pop" => Vec::new(),
            _ => built_in_labels(n),
        };
        let without = Made {
            layers: &pop,
            ..made(&HALLOWEEN)
        };
        let again = stages.game(without, (1, 2, jingles));
        assert!(!Arc::ptr_eq(again, &halloween) && again.atom(Atom::Pop).is_empty());
    }
}
