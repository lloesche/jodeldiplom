//! The game's events as the themes map them to jingles ([`EventId`]): each
//! a name (`word-x4`, `phrase-diva`), fine-grained, so an event plays one
//! jingle and nothing of the game is in the jingles. Where the game's
//! sound differs by the rung the streak has reached (`-x2` … `-x32`, none:
//! under the first) or by a tier (`-good` … `-diva`), each is an event of
//! its own; where the conductor plays several at once (a word: its pop,
//! the rung it reaches or the riser into the next, the glitter after it,
//! the shimmer), it fires several ([`super::Conductor::event`]). A theme's
//! `events.toml` says the jingle each plays where it is not the one named
//! like it ([`crate::themes::events`]).

use std::sync::LazyLock;

use crate::tiers::Tier;

/// What a kind of event is reached by: nothing, the rung the streak has
/// reached (none: under the first), a rung, or a tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    /// One event.
    Once,
    /// One a rung, and one under the first (the kind's own name).
    Rungs,
    /// One a rung.
    Rung,
    /// One a tier.
    Tier,
    /// One a tier, and one under the first (the kind's own name).
    Tiers,
}

/// Every kind of event, its name and what it is reached by, in
/// [`EventId`]'s order.
const KINDS: [(&str, By); 15] = [
    ("word", By::Rungs),
    ("rung", By::Rung),
    ("riser", By::Rung),
    ("trail", By::Rungs),
    ("shimmer", By::Rungs),
    ("zap", By::Once),
    ("lost", By::Rung),
    ("phrase", By::Tier),
    ("jackpot", By::Once),
    ("payout", By::Once),
    ("tick", By::Once),
    ("gem", By::Tiers),
    ("points", By::Tiers),
    ("best", By::Rung),
    ("found", By::Once),
];

/// A kind's place in [`KINDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Kind {
    Word,
    Rung,
    Riser,
    Trail,
    Shimmer,
    Zap,
    Lost,
    Phrase,
    Jackpot,
    Payout,
    Tick,
    Gem,
    Points,
    Best,
    Found,
}

/// How many events a kind reached by `by` has.
const fn count(by: By) -> usize {
    match by {
        By::Once => 1,
        By::Rung | By::Tier => Tier::COUNT,
        By::Rungs | By::Tiers => Tier::COUNT + 1,
    }
}

/// The place of kind `kind`'s first event among all of them.
const fn first(kind: usize) -> usize {
    let mut at = 0;
    let mut k = 0;
    while k < kind {
        at += count(KINDS[k].1);
        k += 1;
    }
    at
}

/// How many events there are.
pub const COUNT: usize = first(KINDS.len());

/// Every event's name, in [`EventId`]'s order.
pub static NAMES: LazyLock<Vec<String>> = LazyLock::new(|| {
    let mut names = Vec::with_capacity(COUNT);
    for (kind, by) in KINDS {
        let tiers: Vec<Option<Tier>> = match by {
            By::Once => vec![None],
            By::Rung | By::Tier => Tier::ALL.map(Some).to_vec(),
            By::Rungs | By::Tiers => std::iter::once(None).chain(Tier::ALL.map(Some)).collect(),
        };
        for tier in tiers {
            names.push(match (by, tier) {
                (_, None) => kind.to_owned(),
                (By::Rung | By::Rungs, Some(t)) => format!("{kind}-x{}", t.multiplier()),
                (_, Some(t)) => format!("{kind}-{}", t.name().to_lowercase()),
            });
        }
    }
    names
});

/// An event of the game: its place among them all ([`NAMES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EventId(pub u16);

impl EventId {
    /// Kind `kind`'s event at `tier` (none: under the first, for a kind
    /// that has one).
    fn of(kind: Kind, tier: Option<Tier>) -> EventId {
        let k = kind as usize;
        let at = match (KINDS[k].1, tier) {
            (By::Once, _) => 0,
            (By::Rung | By::Tier, Some(t)) => t.index(),
            (By::Rung | By::Tier, None) => unreachable!("{} is a rung's or a tier's", KINDS[k].0),
            (By::Rungs | By::Tiers, t) => t.map_or(0, |t| t.index() + 1),
        };
        EventId((first(k) + at) as u16)
    }

    /// Its place.
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// Its name.
    pub fn name(self) -> &'static str {
        &NAMES[self.index()]
    }

    /// The event named `name`, if there is one.
    pub fn named(name: &str) -> Option<EventId> {
        NAMES
            .iter()
            .position(|n| n == name)
            .map(|k| EventId(k as u16))
    }

    /// Every event, in order.
    pub fn all() -> impl Iterator<Item = EventId> {
        (0..COUNT).map(|k| EventId(k as u16))
    }

    /// A word's bubble popped, the streak at the rung `reached` (none:
    /// under the first): its pop up the ladder.
    pub fn word(reached: Option<Tier>) -> EventId {
        EventId::of(Kind::Word, reached)
    }

    /// The rung of `tier` reached by a word.
    pub fn rung(tier: Tier) -> EventId {
        EventId::of(Kind::Rung, Some(tier))
    }

    /// The riser into the rung of `tier`, from the word before it.
    pub fn riser(tier: Tier) -> EventId {
        EventId::of(Kind::Riser, Some(tier))
    }

    /// The glitter after a word that reaches no new rung, the streak at
    /// `reached`.
    pub fn trail(reached: Option<Tier>) -> EventId {
        EventId::of(Kind::Trail, reached)
    }

    /// The shimmer held on by a word, the streak at `reached`.
    pub fn shimmer(reached: Option<Tier>) -> EventId {
        EventId::of(Kind::Shimmer, reached)
    }

    /// The rescue shot fired.
    pub const ZAP: EventId = EventId(first(Kind::Zap as usize) as u16);

    /// The streak lost from the rung of `tier`.
    pub fn lost(tier: Tier) -> EventId {
        EventId::of(Kind::Lost, Some(tier))
    }

    /// A phrase rated `tier`.
    pub fn phrase(tier: Tier) -> EventId {
        EventId::of(Kind::Phrase, Some(tier))
    }

    /// The top tier's jackpot.
    pub const JACKPOT: EventId = EventId(first(Kind::Jackpot as usize) as u16);

    /// The top rung's payout.
    pub const PAYOUT: EventId = EventId(first(Kind::Payout as usize) as u16);

    /// A tick of the diploma's count-up.
    pub const TICK: EventId = EventId(first(Kind::Tick as usize) as u16);

    /// A gem of `tier` (none: a plain one) popping in on the diploma.
    pub fn gem(tier: Option<Tier>) -> EventId {
        EventId::of(Kind::Gem, tier)
    }

    /// The diploma's points all counted, at `tier` (none: under the
    /// first).
    pub fn points(tier: Option<Tier>) -> EventId {
        EventId::of(Kind::Points, tier)
    }

    /// The diploma's best streak written in: the rung of `tier` it reached.
    pub fn best(tier: Tier) -> EventId {
        EventId::of(Kind::Best, Some(tier))
    }

    /// A step of a song's preparation found something.
    pub const FOUND: EventId = EventId(first(Kind::Found as usize) as u16);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every event is named apart, each kind's in a run, a rung's by its
    /// multiplier and a tier's by its name, and found by its name again.
    #[test]
    fn every_event_is_named_apart() {
        assert_eq!(NAMES.len(), COUNT);
        for (k, name) in NAMES.iter().enumerate() {
            assert_eq!(EventId::named(name), Some(EventId(k as u16)), "{name}");
            assert!(crate::store::names::check(name).is_ok(), "{name}");
        }
        assert_eq!(EventId::word(None).name(), "word");
        assert_eq!(EventId::word(Some(Tier::ALL[1])).name(), "word-x4");
        assert_eq!(EventId::rung(Tier::TOP).name(), "rung-x32");
        assert_eq!(EventId::phrase(Tier::TOP).name(), "phrase-diva");
        assert_eq!(EventId::points(None).name(), "points");
        assert_eq!(EventId::gem(Some(Tier::ALL[0])).name(), "gem-good");
        assert_eq!(EventId::ZAP.name(), "zap");
        assert_eq!(EventId::FOUND.name(), "found");
        assert_eq!(EventId::FOUND.index(), COUNT - 1);
        assert_eq!(EventId::best(Tier::ALL[0]).name(), "best-x2");
    }
}
