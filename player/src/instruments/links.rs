//! Sound links: every layer of every instrument has an id of its own
//! ([`SoundId`]), and a layer copied from another instrument remembers
//! the sound it is a copy of ([`Link`]), so a later edit of either can be
//! taken to the other when it is saved ([`plan`]).
//!
//! - **An id** is 128 random bits, minted when a sound is made (a new
//!   instrument, a new layer, a copy, Save as) and never changed after:
//!   renaming the instrument or relabelling the layer keeps it. A file
//!   from before there were ids reads with an id worked out from its
//!   instrument's name and the layer's label ([`SoundId::stable`]; over a
//!   built-in layer, that layer's), and the library writes it into the
//!   file as soon as it is read
//!   ([`crate::store::library::Libraries::write_ids`]), so it never
//!   depends on the name again.
//! - **A link** points at an original, never at another copy: copying a
//!   linked copy links the new one to that copy's original
//!   ([`Layer::copy`]), so links are one step deep and nothing follows them
//!   further. A copy kept as its instrument's own (`own`) keeps its link
//!   for what it says, but counts as an original of its own: syncs pass it
//!   over, and a copy of it links to it. A link to the layer's own id (a
//!   file edited by hand) is no link.
//! - **Copies are found** by looking through the instruments in memory for
//!   layers linked to an id ([`copies`]); there is no index.
//! - **A sync** goes one hop and stops ([`plan`]): a saved layer's family
//!   is its root (itself, or the original it is a linked copy of) and the
//!   root's linked copies; saving it updates the members outside its own
//!   instrument (Down: its copies; Up: its original and the original's
//!   other copies), and nothing they hold is looked at again, so links a
//!   hand edit made into a ring end there too, and every other instrument
//!   is written at most once. An instrument with edits not saved yet is
//!   passed over, and said; where it holds the original, the original's
//!   other copies are left as they are too.
//! - **Two sounds with one id** (a file copied by hand): the one read
//!   second (the built-in ones first, then the user's in the list's order)
//!   is given another ([`Ids`]), written into its file at once with the
//!   ids worked out from names; the first keeps its id and its copies'
//!   links, whatever is renamed or deleted later.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::hash::{BuildHasher, Hasher};

use jodel_synth::Patch;

use super::{Instrument, Layer};

/// A sound's id: 128 bits, written as 32 lowercase hex characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SoundId(pub u128);

impl SoundId {
    /// An id nothing has had: random bits (the process's random hasher
    /// keys, the time and a count, mixed).
    pub fn mint() -> SoundId {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = (std::time::SystemTime::now())
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let half = |salt: u64| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u64(salt);
            h.write_u64(count);
            h.write_u128(nanos);
            h.write_u32(std::process::id());
            h.finish()
        };
        let bits = (u128::from(half(1)) << 64) | u128::from(half(2));
        SoundId(xxhash_rust::xxh3::xxh3_128(&bits.to_le_bytes()))
    }

    /// The id a layer labelled `label` of the instrument `instrument`
    /// reads with where its file gives none (one from before there were
    /// ids): the same at every reading, on every machine.
    pub fn stable(instrument: &str, label: &str) -> SoundId {
        SoundId(hashed(&["sound", instrument, label]))
    }

    /// Another id for the sound of this id read second (labelled `label`,
    /// in `instrument`), tried for the `n`th time: the same at every
    /// reading.
    fn again(self, instrument: &str, label: &str, n: u32) -> SoundId {
        let n = n.to_string();
        SoundId(hashed(&["again", &self.to_string(), instrument, label, &n]))
    }

    /// The id written as `text` (32 hex characters), if it is one.
    pub fn parse(text: &str) -> Option<SoundId> {
        let text = text.trim();
        let hex = text.len() == 32 && text.bytes().all(|b| b.is_ascii_hexdigit());
        hex.then(|| u128::from_str_radix(text, 16).ok())
            .flatten()
            .map(SoundId)
    }
}

/// The xxh3 of `parts`, each ended by a zero byte.
fn hashed(parts: &[&str]) -> u128 {
    let mut bytes = Vec::new();
    for p in parts {
        bytes.extend_from_slice(p.as_bytes());
        bytes.push(0);
    }
    xxhash_rust::xxh3::xxh3_128(&bytes)
}

impl fmt::Display for SoundId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// What a copied layer remembers: the original it was copied from, and
/// whether it was kept as its instrument's own since (syncs pass it over).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    /// The original's id.
    pub from: SoundId,
    /// Kept as its instrument's own.
    pub own: bool,
}

impl Layer {
    /// A new sound labelled `label` of `patch`: an id of its own, no link.
    pub fn new(label: impl Into<String>, patch: Patch) -> Layer {
        Layer {
            label: label.into(),
            patch,
            id: SoundId::mint(),
            link: None,
        }
    }

    /// The original it is a linked copy of: none for an original, a copy
    /// kept as its own, or a link to its own id.
    pub fn linked_to(&self) -> Option<SoundId> {
        (self.link)
            .filter(|l| !l.own && l.from != self.id)
            .map(|l| l.from)
    }

    /// The sound it was copied from, linked or kept as its own since (none:
    /// it is no copy).
    pub fn copied_from(&self) -> Option<SoundId> {
        (self.link).map(|l| l.from).filter(|from| *from != self.id)
    }

    /// Its copy: the same label and patch, an id of its own, linked to its
    /// original (itself, unless it is a linked copy: then the one it is a
    /// copy of), so links stay one step deep.
    pub fn copy(&self) -> Layer {
        Layer {
            label: self.label.clone(),
            patch: self.patch,
            id: SoundId::mint(),
            link: Some(Link {
                from: self.linked_to().unwrap_or(self.id),
                own: false,
            }),
        }
    }
}

/// An instrument as a sync looks at it: its name, how it is now (as
/// edited), and whether it has edits not saved yet
/// ([`crate::core::book::InstrumentBook::shelved`] makes them all).
#[derive(Clone, Copy, Debug)]
pub struct Shelved<'a> {
    /// Its name.
    pub name: &'a str,
    /// It as it is now.
    pub now: &'a Instrument,
    /// Whether it has edits not saved yet.
    pub edited: bool,
}

/// The instrument and the layer that is the sound `id`, if one is.
pub fn find<'a>(all: &[Shelved<'a>], id: SoundId) -> Option<(Shelved<'a>, &'a Layer)> {
    (all.iter()).find_map(|s| Some((*s, s.now.layers().iter().find(|l| l.id == id)?)))
}

/// Every linked copy of the sound `id` (not kept as its instrument's own),
/// each with its instrument, in the instruments' order.
pub fn copies<'a>(all: &[Shelved<'a>], id: SoundId) -> Vec<(Shelved<'a>, &'a Layer)> {
    (all.iter())
        .flat_map(|s| s.now.layers().iter().map(move |l| (*s, l)))
        .filter(|(_, l)| l.linked_to() == Some(id))
        .collect()
}

/// Which way a saved layer reaches its family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// It is the original: its copies elsewhere.
    Down,
    /// It is a linked copy: its original, and the original's other copies.
    Up,
}

/// One saved layer's reach: its label, which way, the instrument its
/// family's original is in (Down: the saved one), and the instruments an
/// update writes for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reach {
    /// The saved layer's label.
    pub label: String,
    /// Which way it reaches.
    pub role: Role,
    /// The instrument the original is in.
    pub original: String,
    /// The instruments an update writes for it.
    pub instruments: BTreeSet<String>,
}

/// What saving an instrument would take to the others ([`plan`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Each saved layer that reaches others, Down or Up.
    pub reaches: Vec<Reach>,
    /// Each other instrument as an update writes it, by name: each once.
    pub writes: BTreeMap<String, Instrument>,
    /// The instruments an update would have written but passes over for
    /// their edits not saved yet.
    pub skipped: BTreeSet<String>,
    /// Two of the saved layers in one family, edited apart: the labels
    /// (an update could not say which of them the family takes).
    pub clash: Option<(String, String)>,
    /// The layers an update changes, by instrument and id.
    changed: HashSet<(String, SoundId)>,
}

impl Plan {
    /// Whether there is anything to ask: another instrument an update
    /// would write (and no clash).
    pub fn asks(&self) -> bool {
        !self.writes.is_empty() && self.clash.is_none()
    }

    /// How many layers of other instruments an update changes.
    pub fn layers(&self) -> usize {
        self.changed.len()
    }

    /// The reaches of one way, in the saved instrument's order.
    pub fn reaches(&self, role: Role) -> impl Iterator<Item = &Reach> {
        self.reaches.iter().filter(move |r| r.role == role)
    }

    /// `value` as saved when the update is declined: each of its copies
    /// that reaches up kept as its own.
    pub fn kept_own(&self, mut value: Instrument) -> Instrument {
        for r in self.reaches(Role::Up) {
            let layer = value.layers.iter_mut().find(|l| l.label == r.label);
            if let Some(link) = layer.and_then(|l| l.link.as_mut()) {
                link.own = true;
            }
        }
        value
    }

    /// The layer `id` of `at` made `patch` in the update; whether it is
    /// (an instrument with edits not saved yet is passed over, noted).
    fn put(&mut self, at: Shelved<'_>, id: SoundId, patch: Patch) -> bool {
        if at.edited {
            self.skipped.insert(at.name.to_owned());
            return false;
        }
        let written = (self.writes)
            .entry(at.name.to_owned())
            .or_insert_with(|| at.now.clone());
        if let Some(l) = written.layers.iter_mut().find(|l| l.id == id) {
            l.patch = patch;
            self.changed.insert((at.name.to_owned(), id));
        }
        true
    }
}

/// What saving the instrument `name` as `value` (`stored`: as it was
/// kept or built before) would take to the other instruments of `all`
/// (the instrument itself among them or not: it is passed over). Only its
/// layers this save changes count (new, or another patch than stored).
///
/// Each such layer belongs to a family: its root (itself, or the original
/// it is a linked copy of: links are one step deep) and the root's linked
/// copies. Saving it makes every member outside its own instrument that is
/// not its patch already its patch: a sound's copies (Down), or a copy's
/// original and the original's other copies (Up). One walk, one hop:
/// nothing a member holds is looked at again, so a ring of links ends
/// there. A member in an instrument with edits not saved yet is passed
/// over (and named, where it would have been written); where that is the
/// original's instrument, the whole family is left as it is, the
/// original's other copies too, so that no copy moves past its original.
/// A copy whose original is gone reaches nothing. Two of the saved layers
/// in one family, edited apart, are a clash: nothing is asked (the tab
/// saves alone, and says why). Only a layer whose family it would change
/// counts: one that is already its original's patch reaches nothing, so
/// it is no clash; an update then takes the other's patch to the family,
/// and leaves that one apart from it (no longer its original's patch).
pub fn plan(
    name: &str,
    value: &Instrument,
    stored: Option<&Instrument>,
    all: &[Shelved<'_>],
) -> Plan {
    let others: Vec<Shelved<'_>> = (all.iter()).filter(|s| s.name != name).copied().collect();
    let changed = |l: &Layer| {
        let before = stored.and_then(|s| s.layers().iter().find(|m| m.id == l.id));
        before.is_none_or(|m| m.patch != l.patch)
    };
    let mut plan = Plan::default();
    let mut roots: HashMap<SoundId, &Layer> = HashMap::new();
    for l in value.layers().iter().filter(|l| changed(l)) {
        let (root, role) = match l.linked_to() {
            Some(from) => (from, Role::Up),
            None => (l.id, Role::Down),
        };
        let original = match role {
            Role::Down => None,
            Role::Up => match find(&others, root) {
                Some(found) => Some(found),
                None => continue,
            },
        };
        let mut members: Vec<(Shelved<'_>, &Layer)> = original.into_iter().collect();
        members.extend(copies(&others, root));
        let differing: Vec<_> = members
            .into_iter()
            .filter(|(_, m)| m.patch != l.patch)
            .collect();
        if differing.is_empty() {
            continue;
        }
        if let Some(other) = roots.insert(root, l).filter(|o| o.patch != l.patch) {
            plan.clash = Some((other.label.clone(), l.label.clone()));
            continue;
        }
        if let Some((holder, _)) = original.filter(|(h, _)| h.edited) {
            plan.skipped.insert(holder.name.to_owned());
            continue;
        }
        let mut instruments = BTreeSet::new();
        for (at, m) in differing {
            if plan.put(at, m.id, l.patch) {
                instruments.insert(at.name.to_owned());
            }
        }
        if !instruments.is_empty() {
            plan.reaches.push(Reach {
                label: l.label.clone(),
                role,
                original: original.map_or(name, |(h, _)| h.name).to_owned(),
                instruments,
            });
        }
    }
    plan
}

/// The ids read so far, each with the instrument it is in: a sound read
/// later under an id taken is given another ([`Ids::apart`]). The book
/// reads the library in its list's order; the library's writer keeps one
/// from pass to pass, so that an id stays with the instrument that held
/// it, and a file that appears later under it gives way
/// ([`crate::store::library::Libraries::write_ids`]).
#[derive(Clone, Debug, Default)]
pub struct Ids {
    owner: HashMap<SoundId, String>,
}

impl Ids {
    /// The ids of the built-in instrument `name` as built: theirs before
    /// anything the user has (a built-in sound is always read first).
    pub fn built_in(&mut self, name: &str, built: &Instrument) {
        for l in built.layers() {
            self.owner.entry(l.id).or_insert_with(|| name.to_owned());
        }
    }

    /// The ids the instrument `name` held forgotten (it is gone, or about
    /// to be read again).
    pub fn forget(&mut self, name: &str) {
        self.owner.retain(|_, o| o != name);
    }

    /// The ids the instrument `name` held and `now` no longer holds let go
    /// of (it was read again).
    pub fn keep_only(&mut self, name: &str, now: &Instrument) {
        let held: HashSet<SoundId> = now.layers().iter().map(|l| l.id).collect();
        self.owner.retain(|id, o| o != name || held.contains(id));
    }

    /// The user's file of the instrument `name`, `kept`, its ids made
    /// apart: one another instrument has, or one of its layers before it,
    /// given another (the same at every reading). An id its own built-in
    /// layer has is its own.
    pub fn apart(&mut self, name: &str, kept: &mut Instrument) {
        let mut here = HashSet::new();
        for l in &mut kept.layers {
            let taken = |id: &SoundId, here: &HashSet<SoundId>| {
                here.contains(id) || self.owner.get(id).is_some_and(|o| o != name)
            };
            let mut n = 0;
            let first = l.id;
            while taken(&l.id, &here) {
                n += 1;
                l.id = first.again(name, &l.label, n);
            }
            here.insert(l.id);
        }
        for id in here {
            self.owner.entry(id).or_insert_with(|| name.to_owned());
        }
    }
}

#[cfg(test)]
mod tests;
