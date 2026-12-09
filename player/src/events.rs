//! The game's events as the themes map them to jingles ([`EventId`]): each
//! a name (`word-x4`, `phrase-diva`), fine-grained, so an event plays one
//! jingle and nothing of the game is in the jingles. Where the game's
//! sound differs by the rung the streak has reached (`-x2` … `-x32`, none:
//! under the first) or by a tier (`-good` … `-diva`), each is an event of
//! its own; where the conductor plays several at once (a word: its pop,
//! the rung it reaches or the riser into the next, the glitter after it,
//! the shimmer), it fires several (`Conductor::event` in
//! [`crate::sfx::conductor`]). A theme's `events.toml` says the jingle each
//! plays where it is not the one named like it ([`crate::themes::events`]).
//!
//! The vocabulary the data (the themes' tables, their migration) and the
//! game share, so neither depends on the other.

use std::sync::LazyLock;

use crate::tiers::Tier;

/// How the events of a kind that differ by rung or tier are named apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// By the rung the streak has reached: its multiplier (`word-x4`).
    Rung,
    /// By a tier: its name (`phrase-great`).
    Tier,
}

impl By {
    /// The ending of the name of the event at `tier`: its rung's multiplier
    /// (`-x4`) or its tier's name (`-great`); none for none (under the
    /// first: the kind's own name).
    pub fn suffix(self, tier: Option<Tier>) -> String {
        match (self, tier) {
            (_, None) => String::new(),
            (By::Rung, Some(t)) => format!("-x{}", t.multiplier()),
            (By::Tier, Some(t)) => format!("-{}", t.name().to_lowercase()),
        }
    }
}

/// A kind of event: its name, how its events differ (none: it is one),
/// whether it has one under the first rung or tier (named as the kind),
/// and what it is in the game.
struct Spec {
    name: &'static str,
    by: Option<By>,
    base: bool,
    title: &'static str,
}

/// The kinds, in [`EventId`]'s order, from one list: the enum, its order
/// and each one's [`Spec`] cannot drift apart.
macro_rules! kinds {
    ($($kind:ident: $name:literal, $by:expr, $base:literal, $title:literal;)*) => {
        /// A kind of event.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Kind {
            $($kind),*
        }

        impl Kind {
            /// Every kind, in order.
            const ALL: &[Kind] = &[$(Kind::$kind),*];

            /// What it is.
            const fn spec(self) -> Spec {
                match self {
                    $(Kind::$kind => Spec { name: $name, by: $by, base: $base, title: $title }),*
                }
            }
        }
    };
}

kinds! {
    Word: "word", Some(By::Rung), true, "A word's pop";
    Rung: "rung", Some(By::Rung), false, "A rung reached";
    Riser: "riser", Some(By::Rung), false, "Rising into a rung";
    Trail: "trail", Some(By::Rung), true, "Glitter after a word";
    Shimmer: "shimmer", Some(By::Rung), true, "A rung held";
    Zap: "zap", None, true, "The rescue shot";
    Saved: "saved", None, true, "A word saved";
    Lost: "lost", Some(By::Rung), false, "A streak lost";
    Phrase: "phrase", Some(By::Tier), false, "A phrase rated";
    Jackpot: "jackpot", None, true, "The jackpot";
    Payout: "payout", None, true, "The payout";
    Tick: "tick", None, true, "The count-up's tick";
    Gem: "gem", Some(By::Tier), true, "A gem";
    Points: "points", Some(By::Tier), true, "The points counted";
    Best: "best", Some(By::Rung), false, "The best streak's rung";
    Found: "found", None, true, "A result found";
}

impl Kind {
    /// How many events it has.
    const fn count(self) -> usize {
        let spec = self.spec();
        let tiers = match spec.by {
            Some(_) => Tier::COUNT,
            None => 0,
        };
        tiers + spec.base as usize
    }

    /// The place of its first event among all of them.
    const fn first(self) -> usize {
        let mut at = 0;
        let mut k = 0;
        while k < self as usize {
            at += Kind::ALL[k].count();
            k += 1;
        }
        at
    }

    /// The tiers of its events, in order (none: under the first, or its
    /// only one).
    fn tiers(self) -> impl Iterator<Item = Option<Tier>> {
        let spec = self.spec();
        let base = spec.base.then_some(None);
        let tiers = spec.by.map(|_| Tier::ALL.map(Some)).into_iter().flatten();
        base.into_iter().chain(tiers)
    }
}

/// How many events there are.
pub const COUNT: usize = {
    let last = Kind::ALL[Kind::ALL.len() - 1];
    last.first() + last.count()
};

/// Every event: its kind, its tier and its name, in [`EventId`]'s order.
static EVENTS: LazyLock<Vec<(Kind, Option<Tier>, String)>> = LazyLock::new(|| {
    let mut events = Vec::with_capacity(COUNT);
    for &kind in Kind::ALL {
        let spec = kind.spec();
        for tier in kind.tiers() {
            let suffix = spec.by.map(|by| by.suffix(tier)).unwrap_or_default();
            events.push((kind, tier, format!("{}{suffix}", spec.name)));
        }
    }
    events
});

/// An event of the game: its place among them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EventId(u16);

impl EventId {
    /// Kind `kind`'s event at `tier` (none: under the first, for a kind
    /// that has one; any, for one of none).
    const fn of(kind: Kind, tier: Option<Tier>) -> EventId {
        let spec = kind.spec();
        let at = match (spec.by, tier) {
            (None, _) => 0,
            (Some(_), Some(t)) => t.index() + spec.base as usize,
            (Some(_), None) if spec.base => 0,
            (Some(_), None) => panic!("an event of a rung or a tier, none given"),
        };
        EventId((kind.first() + at) as u16)
    }

    /// Its place.
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// Its name.
    pub fn name(self) -> &'static str {
        &EVENTS[self.index()].2
    }

    /// The rung or tier it is of (none: under the first, or of none).
    pub fn tier(self) -> Option<Tier> {
        EVENTS[self.index()].1
    }

    /// How it and the others of its kind are named apart (none: its kind
    /// is one event).
    pub fn by(self) -> Option<By> {
        EVENTS[self.index()].0.spec().by
    }

    /// What it is in the game, as a title (its kind's: "A word's pop").
    pub fn title(self) -> &'static str {
        EVENTS[self.index()].0.spec().title
    }

    /// The event named `name`, if there is one.
    pub fn named(name: &str) -> Option<EventId> {
        (EVENTS.iter())
            .position(|(_, _, n)| n == name)
            .map(|k| EventId(k as u16))
    }

    /// The events of the kind named `kind` (`word`, `phrase`), in order;
    /// none if there is no such kind.
    pub fn of_kind(kind: &str) -> impl Iterator<Item = EventId> {
        let kind = Kind::ALL.iter().find(|k| k.spec().name == kind).copied();
        kind.into_iter()
            .flat_map(|k| (k.first()..k.first() + k.count()).map(|e| EventId(e as u16)))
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
    pub const ZAP: EventId = EventId::of(Kind::Zap, None);

    /// The rescue shot landed: the word missed saved.
    pub const SAVED: EventId = EventId::of(Kind::Saved, None);

    /// The streak lost from the rung of `tier`.
    pub fn lost(tier: Tier) -> EventId {
        EventId::of(Kind::Lost, Some(tier))
    }

    /// A phrase rated `tier`.
    pub fn phrase(tier: Tier) -> EventId {
        EventId::of(Kind::Phrase, Some(tier))
    }

    /// The top tier's jackpot.
    pub const JACKPOT: EventId = EventId::of(Kind::Jackpot, None);

    /// The top rung's payout.
    pub const PAYOUT: EventId = EventId::of(Kind::Payout, None);

    /// A tick of the diploma's count-up.
    pub const TICK: EventId = EventId::of(Kind::Tick, None);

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
    pub const FOUND: EventId = EventId::of(Kind::Found, None);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every event is named apart, each kind's in a run, a rung's by its
    /// multiplier and a tier's by its name, and found by its name again;
    /// every kind's first event is named as the list says, so the kinds'
    /// order cannot drift from their names.
    #[test]
    fn every_event_is_named_apart() {
        assert_eq!(EVENTS.len(), COUNT);
        for (k, (_, tier, name)) in EVENTS.iter().enumerate() {
            let e = EventId::named(name).unwrap();
            assert_eq!(e, EventId(k as u16), "{name}");
            assert_eq!(e.tier(), *tier, "{name}");
            assert!(crate::store::names::check(name).is_ok(), "{name}");
        }
        let first = |e: EventId| e.name().to_owned();
        let top = Tier::TOP;
        let low = Tier::ALL[0];
        let firsts = [
            (first(EventId::word(None)), "word"),
            (first(EventId::rung(low)), "rung-x2"),
            (first(EventId::riser(low)), "riser-x2"),
            (first(EventId::trail(None)), "trail"),
            (first(EventId::shimmer(None)), "shimmer"),
            (first(EventId::ZAP), "zap"),
            (first(EventId::SAVED), "saved"),
            (first(EventId::lost(low)), "lost-x2"),
            (first(EventId::phrase(low)), "phrase-good"),
            (first(EventId::JACKPOT), "jackpot"),
            (first(EventId::PAYOUT), "payout"),
            (first(EventId::TICK), "tick"),
            (first(EventId::gem(None)), "gem"),
            (first(EventId::points(None)), "points"),
            (first(EventId::best(low)), "best-x2"),
            (first(EventId::FOUND), "found"),
        ];
        assert_eq!(firsts.len(), Kind::ALL.len());
        for (&kind, (name, want)) in Kind::ALL.iter().zip(&firsts) {
            assert_eq!(name, want);
            assert_eq!(EVENTS[kind.first()].2, *want);
            assert_eq!(
                EventId::of_kind(kind.spec().name).next().unwrap().name(),
                *want
            );
        }
        assert_eq!(EventId::word(Some(Tier::ALL[1])).name(), "word-x4");
        assert_eq!(EventId::rung(top).name(), "rung-x32");
        assert_eq!(EventId::phrase(top).name(), "phrase-diva");
        assert_eq!(EventId::gem(Some(low)).name(), "gem-good");
        assert_eq!(EventId::FOUND.index(), COUNT - 1);
        assert_eq!(EventId::phrase(top).tier(), Some(top));
        assert_eq!(EventId::phrase(top).by(), Some(By::Tier));
        assert_eq!(EventId::ZAP.by(), None);
        assert_eq!(EventId::of_kind("lost").count(), Tier::COUNT);
        assert_eq!(EventId::of_kind("nothing").count(), 0);
    }
}
