//! The game's moments as data (`docs/moments.md`): what the sound
//! conductor plays at each event, a file a moment in a theme's
//! `moments/` folder ([`Moment`]), read into a [`Book`] ([`book`]) and
//! played by the conductor ([`crate::sfx::conductor`]). The one model of a
//! moment: what its files are read into and written from (serde, derived
//! here), what the conductor plays, what an editor shows.
//!
//! A moment says where it lands (by one of the conductor's rules:
//! [`Lands`]) and its tracks ([`Track`]), a kind each with only its own
//! keys. A track of notes ([`Notes`]) is an instrument's part (an
//! [`Instrument`]: a patch of the theme), at the tiers it plays at
//! ([`Tiers`]), its notes on the song's grid in ticks ([`TICKS`] a
//! sixteenth: [`Note`]), each on a degree of the song's key in the track's
//! [`Scale`] over its register, or on the track's drum (a MIDI note, a
//! single row), its notes' tiers (chips) a few of its own, its level a
//! tier's. The other kinds are not a fixed grid ([`Track`]): the clinks
//! taken in turn, the glitter trailing a word, a coin shower, the payout's
//! climb, the announcer's call, and another moment played inside this
//! one.
//!
//! What a file may say is checked as it is read ([`Moment::check`]): no
//! two notes of a track on one pitch at once, its notes in time order,
//! every degree within its scale's rows, every velocity 0 to 1.
//!
//! A theme's moments are the files of its `moments/` folder, read through
//! its layers ([`crate::themes`]): the built-in ones are Plain's
//! (`player/themes/plain/moments/`), which every built-in theme is based
//! on, so every theme plays them, on its own instruments.

mod check;
#[cfg(test)]
mod tests;
mod write;

use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::sfx::conductor::{tags, Atom};
use crate::themes::Themes;
use crate::tiers::Tier;

/// Ticks a sixteenth: a note's step and length are counted in them (a
/// thirty-second is 120, a beat 960).
pub const TICKS: i32 = 240;

/// The folder of a theme a moment is a file in (`moments/<name>.toml`).
pub const FOLDER: &str = "moments";

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

fn one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

fn middle_c() -> i32 {
    60
}

fn is_middle_c(v: &i32) -> bool {
    *v == 60
}

/// Where a moment lands, by the conductor's rules (the grid's:
/// [`jodel_rhythm::grid::Grid::land`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Lands {
    /// At once, on the event's frame.
    #[default]
    Now,
    /// On the next beat (a rung's, a chime's).
    Beat,
    /// On a bar's first beat with room for a phrase's moment before the
    /// next sung line ([`crate::tiers::MOMENT_BEATS`]).
    Downbeat,
    /// On a bar's first beat with room for the payout's two bars (a bar
    /// of at least two beats), its lead-in's beat clear of the singing.
    Payout,
}

/// The tiers a track plays at: none (under the first) and each of
/// [`Tier::ALL`], a bit each; written as their names (`none`, `Good` …).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiers(u16);

// None's bit and a bit a tier.
const _: () = assert!(Tier::COUNT < 16);

impl Default for Tiers {
    fn default() -> Tiers {
        Tiers::ALL
    }
}

impl Tiers {
    /// Every tier, and none.
    pub const ALL: Tiers = Tiers((1 << (Tier::COUNT + 1)) - 1);

    /// No tier at all.
    pub const NONE: Tiers = Tiers(0);

    fn bit(tier: Option<Tier>) -> u16 {
        1 << tier.map_or(0, |t| t.index() + 1)
    }

    /// These and `tier`.
    pub fn with(self, tier: Option<Tier>) -> Tiers {
        Tiers(self.0 | Tiers::bit(tier))
    }

    /// Whether it plays at `tier` (none: under the first).
    pub fn has(self, tier: Option<Tier>) -> bool {
        self.0 & Tiers::bit(tier) != 0
    }

    /// The tiers it plays at, none (under the first) first.
    pub fn iter(self) -> impl Iterator<Item = Option<Tier>> {
        (std::iter::once(None).chain(Tier::ALL.map(Some))).filter(move |&t| self.has(t))
    }

    fn is_all(&self) -> bool {
        *self == Tiers::ALL
    }
}

impl Serialize for Tiers {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let names: Vec<&str> = self.iter().map(|t| t.map_or("none", Tier::name)).collect();
        names.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Tiers {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Tiers, D::Error> {
        let names = Vec::<String>::deserialize(d)?;
        let mut tiers = Tiers::NONE;
        for name in names {
            let tier = match name.as_str() {
                "none" => None,
                n => Some(
                    Tier::ALL
                        .into_iter()
                        .find(|t| t.name() == n)
                        .ok_or_else(|| {
                            let all: Vec<&str> = Tier::ALL.iter().map(|t| t.name()).collect();
                            serde::de::Error::custom(format!(
                                "no tier {n:?} (none, {})",
                                all.join(", ")
                            ))
                        })?,
                ),
            };
            tiers = tiers.with(tier);
        }
        Ok(tiers)
    }
}

/// An instrument: a patch of the theme, one of the conductor's atoms,
/// written as its name (`Pop`, `BrassSaw` …).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instrument(pub Atom);

impl Serialize for Instrument {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.name().serialize(s)
    }
}

impl<'de> Deserialize<'de> for Instrument {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Instrument, D::Error> {
        let name = String::deserialize(d)?;
        (Atom::named(&name).map(Instrument))
            .ok_or_else(|| serde::de::Error::custom(format!("no instrument {name:?}")))
    }
}

/// The scale a track's degrees count in, of the song's key (major, or
/// natural minor), 1 its tonic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scale {
    /// The key's own seven (1 the tonic, 3 the third, 5 the fifth, 8 the
    /// octave, 15 two octaves up): the chord tones (1, 3, 5, 8 …) are the
    /// tonic triad's in either mode.
    #[default]
    Diatonic,
    /// The key's pentatonic (1 the tonic, 6 the octave, 11 two octaves
    /// up): what nothing in the song clashes with. Its steps are diatonic
    /// degrees by the mode: in major 1 2 3 5 6, in minor 1 3 4 5 7.
    Pentatonic,
    /// The tonic triad's tones stacked (1 the tonic, 2 the third, 3 the
    /// fifth, 4 the octave: diatonic 1, 3, 5, 8): for notes that rise by
    /// chord tones.
    Chord,
}

impl Scale {
    /// Its degrees an octave.
    pub fn octave(self) -> i32 {
        match self {
            Scale::Diatonic => 7,
            Scale::Pentatonic => 5,
            Scale::Chord => 3,
        }
    }

    /// Its rows (an editor's): degrees 1 to this.
    pub fn top(self) -> i32 {
        match self {
            Scale::Diatonic | Scale::Pentatonic => 15,
            Scale::Chord => 8,
        }
    }
}

/// [`Keyless`]'s words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KeylessWord {
    /// Nothing: the note is silent with no key.
    None,
    /// The chord tone's high note.
    Chord,
}

/// What a track's notes play with no key known.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Keyless {
    /// Nothing (`"none"`), or (`"chord"`) the high note of its chord tone
    /// (96 103 108 115 in turn), an octave up for each its register is
    /// over C4.
    Word(KeylessWord),
    /// This MIDI note.
    Midi(f64),
    /// These, a note each in turn (by its place in the track).
    Cycle(Vec<f64>),
}

impl Keyless {
    /// None: silent with no key.
    pub const NONE: Keyless = Keyless::Word(KeylessWord::None);
}

impl Default for Keyless {
    fn default() -> Keyless {
        Keyless::NONE
    }
}

/// When a track plays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum When {
    /// Always.
    #[default]
    Always,
    /// Only with no key known (in place of what a key would pitch).
    Keyless,
}

/// What a track's notes are timed by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Time {
    /// The song's grid: steps and lengths in ticks.
    #[default]
    Grid,
    /// Seconds (`secs`, `hold`): sounds that are not music (a register's
    /// mechanism, the reels running down).
    Secs,
}

/// What a track's notes are called off and let go with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TagName {
    /// The payout: called off with the streak.
    Payout,
    /// The glitter over the top: called off with the streak.
    Streak,
    /// The riser: let go as its rung comes or the streak goes.
    Riser,
    /// The shimmer pad: let go with the streak.
    Shimmer,
}

impl TagName {
    /// Its tag on the synth.
    pub fn tag(self) -> jodel_synth::Tag {
        match self {
            TagName::Payout => tags::PAYOUT,
            TagName::Streak => tags::STREAK,
            TagName::Riser => tags::RISER,
            TagName::Shimmer => tags::SHIMMER,
        }
    }
}

/// A degree of the key, or a range to draw one from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Degree {
    /// This one (1 the tonic).
    Of(i32),
    /// One drawn at random from the first to the second (both in).
    Between([i32; 2]),
}

impl Degree {
    /// Its lowest and highest.
    pub fn span(self) -> (i32, i32) {
        match self {
            Degree::Of(d) => (d, d),
            Degree::Between([a, b]) => (a, b),
        }
    }
}

/// How long a note is held.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Len {
    /// Ticks.
    Ticks(i32),
    /// Bars (`{ bars = 2 }`).
    Bars {
        /// How many.
        bars: f64,
    },
}

/// A bounce after each note: so many seconds after it, so many semitones
/// over it, its velocity a share of the note's.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Echo {
    /// Seconds after.
    pub secs: f64,
    /// Semitones over.
    pub semitones: f64,
    /// Its velocity's share.
    pub vel: f64,
}

/// From where a moment inside another is played.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum From {
    /// The event's frame (it lands by its own rule; its end is the
    /// moment's).
    #[default]
    Now,
    /// Where what was played before it ends (it does not move the end).
    End,
}

/// A note of a [`Notes`] track.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Note {
    /// Ticks from the track's start (on the grid; negative: before it).
    #[serde(default, skip_serializing_if = "is_default")]
    pub step: i32,
    /// Seconds from the track's start (timed by seconds).
    #[serde(default, skip_serializing_if = "is_default")]
    pub secs: f64,
    /// Its degree in the track's scale (none: the track's drum).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degree: Option<Degree>,
    /// Its velocity, 0 to 1 (0: not played).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub vel: f64,
    /// Its pan, -1 to 1, added to the event's.
    #[serde(default, skip_serializing_if = "is_default")]
    pub pan: f64,
    /// Semitones added to its pitch: a hair (a bell detuned on its twin).
    #[serde(default, skip_serializing_if = "is_default")]
    pub detune: f64,
    /// How long it is held (on the grid; none: as its patch holds it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub len: Option<Len>,
    /// How long it is held, seconds (timed by seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold: Option<f64>,
    /// Its mono patch's voice.
    #[serde(default, skip_serializing_if = "is_default")]
    pub line: u8,
    /// The tiers it plays at, of its track's (a chip: none, all of them).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Tiers>,
}

/// A track of notes: an instrument's part.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Notes {
    /// Its name, if it is a layer a tier switches on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// When it plays.
    #[serde(default, skip_serializing_if = "is_default")]
    pub when: When,
    /// Its instrument.
    pub instrument: Instrument,
    /// Its level, 0 to 1: its notes' velocities are taken by it.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub level: f64,
    /// Its level at each tier it plays at, 0 to 1 (`{ Good = 0.6, … }`;
    /// none: 1 at every one): the bigger a tier, the louder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_level: Option<TierLevels>,
    /// What its start is counted from: where the moment lands (its hit),
    /// or the event (a lead-in to the hit, played only where the hit
    /// comes [`LEAD_MIN`] after the event at least).
    #[serde(default, skip_serializing_if = "is_default")]
    pub anchor: Anchor,
    /// Bars from there it starts at.
    #[serde(default, skip_serializing_if = "is_default")]
    pub at_bars: i32,
    /// Ticks from there (negative: a lead-in before the hit).
    #[serde(default, skip_serializing_if = "is_default")]
    pub at: i32,
    /// Seconds from there.
    #[serde(default, skip_serializing_if = "is_default")]
    pub at_secs: f64,
    /// What its notes are timed by.
    #[serde(default, skip_serializing_if = "is_default")]
    pub time: Time,
    /// The scale its degrees count in.
    #[serde(default, skip_serializing_if = "is_default")]
    pub scale: Scale,
    /// The lowest MIDI note the key's tonic is put at.
    #[serde(default = "middle_c", skip_serializing_if = "is_middle_c")]
    pub register: i32,
    /// Its drum: the MIDI note its notes without a degree play (a single
    /// row, whatever the key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drum: Option<f64>,
    /// What its notes play with no key known.
    #[serde(default, skip_serializing_if = "is_default")]
    pub keyless: Keyless,
    /// What its degrees follow: nothing, the word's ladder (1: the
    /// ladder's step), the moment's count (the count-up's tick, a
    /// preparation's step: so many degrees up).
    #[serde(default, skip_serializing_if = "is_default")]
    pub follows: Follows,
    /// How much louder a word's size (0 to 1) makes its notes (added to
    /// their velocities).
    #[serde(default, skip_serializing_if = "is_default")]
    pub size: f64,
    /// Following the ladder with no key known: brightness for pitch, its
    /// velocities taken by `(a + b × the ladder's step) × (1 + c × size)`,
    /// `[a, b, c]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bright: Option<[f64; 3]>,
    /// A pan drawn at random within it for each note (0: their own).
    #[serde(default, skip_serializing_if = "is_default")]
    pub spread: f64,
    /// A bounce after each note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub echo: Option<Echo>,
    /// What its notes are called off and let go with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<TagName>,
    /// Whether the moment lasts until its last note.
    #[serde(default, skip_serializing_if = "is_default")]
    pub lasts: bool,
    /// Its notes, in time order.
    #[serde(default)]
    pub notes: Vec<Note>,
}

/// What a track's start is counted from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Anchor {
    /// Where the moment lands.
    #[default]
    Hit,
    /// The event (a lead-in to the hit).
    Event,
}

/// A track anchored on the event plays only where the hit comes this
/// long after it at least, seconds (a lead-in needs room to lead in).
pub const LEAD_MIN: f64 = 0.08;

/// What a track's degrees follow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Follows {
    /// Nothing: as written.
    #[default]
    None,
    /// The word's ladder: a step up for each word in a row, the tonic an
    /// octave up at each rung (degree 1 is the ladder's step).
    Ladder,
    /// The moment's count.
    Count,
}

/// A level for each tier a track plays at, written as a table of their
/// names (`{ none = 0.5, Good = 0.58 }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierLevels(pub [Option<f64>; Tier::COUNT + 1]);

impl TierLevels {
    fn place(tier: Option<Tier>) -> usize {
        tier.map_or(0, |t| t.index() + 1)
    }

    /// The level at `tier` (none set: 1).
    pub fn at(&self, tier: Option<Tier>) -> f64 {
        self.0[TierLevels::place(tier)].unwrap_or(1.0)
    }

    /// Whether it has a level for `tier`.
    pub fn has(&self, tier: Option<Tier>) -> bool {
        self.0[TierLevels::place(tier)].is_some()
    }
}

impl Serialize for TierLevels {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = s.serialize_map(None)?;
        for tier in std::iter::once(None).chain(Tier::ALL.map(Some)) {
            if let Some(v) = self.0[TierLevels::place(tier)] {
                map.serialize_entry(tier.map_or("none", Tier::name), &v)?;
            }
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for TierLevels {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<TierLevels, D::Error> {
        let map = std::collections::BTreeMap::<String, f64>::deserialize(d)?;
        let mut levels = [None; Tier::COUNT + 1];
        for (name, v) in map {
            let tier = match name.as_str() {
                "none" => None,
                n => Some(
                    Tier::ALL
                        .into_iter()
                        .find(|t| t.name() == n)
                        .ok_or_else(|| {
                            serde::de::Error::custom(format!("tier_level: no tier {n:?}"))
                        })?,
                ),
            };
            levels[TierLevels::place(tier)] = Some(v);
        }
        Ok(TierLevels(levels))
    }
}

/// A coin's clink on each word, at `level`, at `thick` within `within`
/// seconds of the last; none while a rung's stinger rings. Its
/// instruments, degrees and keyless notes are each taken in turn by the
/// clink's count (`k`: the instrument `k mod` theirs, the degree `k mod`
/// theirs, …).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Clink {
    /// Its name, if it is a layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// The instruments, in turn.
    pub instruments: Vec<Instrument>,
    /// The scale.
    #[serde(default, skip_serializing_if = "is_default")]
    pub scale: Scale,
    /// The lowest MIDI note the key's tonic is put at.
    #[serde(default = "middle_c", skip_serializing_if = "is_middle_c")]
    pub register: i32,
    /// The degrees, in turn.
    pub degrees: Vec<i32>,
    /// The notes with no key known, in turn.
    #[serde(default, skip_serializing_if = "is_default")]
    pub keyless: Keyless,
    /// Its level.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub level: f64,
    /// Its level when they come thick.
    pub thick: f64,
    /// Seconds within which they come thick.
    pub within: f64,
    /// A bounce after each.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub echo: Option<Echo>,
}

/// Coins pouring from the track's start, `per_beat` a beat for `beats`
/// (or `bars`), each coin drawn at random (its instrument, degree and
/// keyless note taken by the number drawn, as a clink's by its count), at
/// `vel` thinning by `thin` to the end, a share `jitter` of it drawn, its
/// pan within `spread`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Shower {
    /// Its name, if it is a layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// The instruments drawn from.
    pub instruments: Vec<Instrument>,
    /// The scale.
    #[serde(default, skip_serializing_if = "is_default")]
    pub scale: Scale,
    /// The lowest MIDI note the key's tonic is put at.
    #[serde(default = "middle_c", skip_serializing_if = "is_middle_c")]
    pub register: i32,
    /// The degrees drawn from.
    pub degrees: Vec<i32>,
    /// The notes with no key known.
    #[serde(default, skip_serializing_if = "is_default")]
    pub keyless: Keyless,
    /// Bars from the hit it starts at.
    #[serde(default, skip_serializing_if = "is_default")]
    pub at_bars: i32,
    /// Ticks from there.
    #[serde(default, skip_serializing_if = "is_default")]
    pub at: i32,
    /// What its coins are called off with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<TagName>,
    /// Coins a beat.
    pub per_beat: u32,
    /// Beats it pours (or bars: one of them).
    #[serde(default, skip_serializing_if = "is_default")]
    pub beats: u32,
    /// Bars it pours.
    #[serde(default, skip_serializing_if = "is_default")]
    pub bars: u32,
    /// Their velocity.
    pub vel: f64,
    /// How much softer the last is.
    #[serde(default, skip_serializing_if = "is_default")]
    pub thin: f64,
    /// The share of the velocity drawn at random.
    #[serde(default, skip_serializing_if = "is_default")]
    pub jitter: f64,
    /// Their pans' width.
    #[serde(default, skip_serializing_if = "is_default")]
    pub spread: f64,
}

/// Glitter trailing a word that reaches no new rung: a grain on each of
/// the grid's next `count` sixteenths, each by `chance`, its degree drawn
/// from `degree`, its pan within `spread`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Trail {
    /// Its name, if it is a layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// Its instrument.
    pub instrument: Instrument,
    /// The scale.
    #[serde(default, skip_serializing_if = "is_default")]
    pub scale: Scale,
    /// The lowest MIDI note the key's tonic is put at.
    #[serde(default = "middle_c", skip_serializing_if = "is_middle_c")]
    pub register: i32,
    /// What its grains are called off with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<TagName>,
    /// The sixteenths.
    pub count: u32,
    /// The chance of a grain on each.
    pub chance: f64,
    /// The degrees drawn from (both in).
    pub degree: [i32; 2],
    /// Their notes with no key known, in turn.
    #[serde(default, skip_serializing_if = "is_default")]
    pub keyless: Keyless,
    /// Their velocity.
    pub vel: f64,
    /// Their pans' width.
    #[serde(default, skip_serializing_if = "is_default")]
    pub spread: f64,
}

/// The payout's count: bells up the chord from the tonic (its scale must
/// be the chord's, and its keyless notes too), one an eighth until two
/// beats before the bar ends (two at least), then `sixteenths` in
/// sixteenths, each `vel_step` louder and `pan_step` further across.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Climb {
    /// Its name, if it is a layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// Its instrument.
    pub instrument: Instrument,
    /// The scale: the chord.
    pub scale: Scale,
    /// The lowest MIDI note the key's tonic is put at.
    #[serde(default = "middle_c", skip_serializing_if = "is_middle_c")]
    pub register: i32,
    /// Its notes with no key: the chord's high notes.
    pub keyless: Keyless,
    /// What its bells are called off with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<TagName>,
    /// The first's velocity.
    pub vel: f64,
    /// Louder a bell.
    pub vel_step: f64,
    /// The first's pan.
    pub pan: f64,
    /// Further a bell.
    pub pan_step: f64,
    /// The quick ones.
    pub sixteenths: u32,
}

/// The announcer calling the moment's tier out.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    /// Its name, if it is a layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// What it says.
    pub says: Says,
}

/// What the announcer calls out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Says {
    /// The tier's name ("di-va!").
    Name,
    /// Its rung's multiplier ("times thir-ty-two!").
    Times,
}

/// A moment played inside another, at the same tier.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sub {
    /// Its name, if it is a layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tiers it plays at.
    #[serde(default, skip_serializing_if = "Tiers::is_all")]
    pub tiers: Tiers,
    /// The moment's name.
    pub moment: String,
    /// From where.
    #[serde(default, skip_serializing_if = "is_default")]
    pub from: From,
    /// Its place in the book (found as it is read).
    #[serde(skip)]
    pub index: usize,
}

/// A track: a kind each, with only its own keys (`kind = "notes"` …).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Track {
    /// Its notes on the grid (or in seconds).
    Notes(Notes),

    /// A coin's clink on each word.
    Clink(Clink),
    /// Glitter trailing a word.
    Trail(Trail),
    /// Coins pouring.
    Shower(Shower),
    /// The payout's count.
    Climb(Climb),
    /// The announcer's call.
    Call(Call),
    /// Another moment.
    Moment(Sub),
}

impl Track {
    /// Its name, if it is a layer a tier switches on.
    pub fn name(&self) -> Option<&str> {
        match self {
            Track::Notes(t) => t.name.as_deref(),
            Track::Clink(t) => t.name.as_deref(),
            Track::Trail(t) => t.name.as_deref(),
            Track::Shower(t) => t.name.as_deref(),
            Track::Climb(t) => t.name.as_deref(),
            Track::Call(t) => t.name.as_deref(),
            Track::Moment(t) => t.name.as_deref(),
        }
    }

    /// The tiers it plays at.
    pub fn tiers(&self) -> Tiers {
        match self {
            Track::Notes(t) => t.tiers,
            Track::Clink(t) => t.tiers,
            Track::Trail(t) => t.tiers,
            Track::Shower(t) => t.tiers,
            Track::Climb(t) => t.tiers,
            Track::Call(t) => t.tiers,
            Track::Moment(t) => t.tiers,
        }
    }
}

/// A moment: where it lands, how long it lasts at least, and its tracks.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Moment {
    /// Its name (its file's).
    #[serde(skip)]
    pub name: String,
    /// Where it lands.
    #[serde(default, skip_serializing_if = "is_default")]
    pub lands: Lands,
    /// Ticks from where it lands it lasts at least.
    #[serde(default, skip_serializing_if = "is_default")]
    pub length: i32,
    /// Ticks it lasts after the last note of its tracks that last (or
    /// its length).
    #[serde(default, skip_serializing_if = "is_default")]
    pub tail: i32,
    /// Its tracks, played in their order.
    #[serde(default, rename = "track")]
    pub tracks: Vec<Track>,
}

impl Moment {
    /// The moment named `name` in `text` (TOML), checked.
    pub fn read(name: &str, text: &str) -> Result<Moment, String> {
        let mut m: Moment = toml::from_str(text).map_err(|e| e.to_string())?;
        m.name = name.to_owned();
        m.check()?;
        Ok(m)
    }

    /// It as its file has it (read back, the same moment), its notes a
    /// line each.
    pub fn to_toml(&self) -> String {
        let value = toml::Table::try_from(self).expect("a moment is always TOML");
        write::document(&value, "track")
    }

    /// Whether any of its tracks plays at `tier`.
    pub fn plays_at(&self, tier: Option<Tier>) -> bool {
        self.tracks.iter().any(|t| t.tiers().has(tier))
    }
}

/// A theme's moments, by name.
#[derive(Debug, Default)]
pub struct Book {
    /// Every moment.
    pub moments: Vec<Moment>,
}

impl Book {
    /// The book of `files` (each a moment's name and its TOML), its
    /// moments inside others found; what is wrong with the first that is.
    pub fn parse<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Book, String> {
        let mut moments = Vec::new();
        for (name, text) in files {
            let m = Moment::read(name, text).map_err(|e| format!("{FOLDER}/{name}.toml: {e}"))?;
            moments.push(m);
        }
        let mut book = Book { moments };
        book.link().map_err(|(_, e)| e)?;
        Ok(book)
    }

    /// `theme`'s moments in `themes`: each file of its moments' folder,
    /// the first of its layers that reads (one that does not is noted in
    /// the trace, and the one beneath it read); a moment playing one that
    /// is not there, or itself, is noted and left out.
    pub fn of(themes: &Themes, theme: &str) -> Book {
        let mut moments = Vec::new();
        for file in themes.files(theme, FOLDER) {
            let Some(name) = file.strip_suffix(".toml") else {
                continue;
            };
            for layer in themes.layers(theme, &format!("{FOLDER}/{file}")) {
                let text = String::from_utf8_lossy(&layer.bytes);
                match Moment::read(name, &text) {
                    Ok(m) => {
                        moments.push(m);
                        break;
                    }
                    Err(e) => crate::trace::note(format_args!(
                        "moments: {}/{FOLDER}/{file} does not read ({e}), the one beneath it is taken",
                        layer.theme
                    )),
                }
            }
        }
        let mut book = Book { moments };
        while let Err((bad, e)) = book.link() {
            crate::trace::note(format_args!("moments: {e}, left out"));
            book.moments.remove(bad);
        }
        book
    }

    /// The moments inside others found by their names, none playing
    /// itself (even through others); else the place of the first that
    /// does not, and what is wrong.
    fn link(&mut self) -> Result<(), (usize, String)> {
        let names: Vec<String> = self.moments.iter().map(|m| m.name.clone()).collect();
        for (k, m) in self.moments.iter_mut().enumerate() {
            for t in &mut m.tracks {
                if let Track::Moment(sub) = t {
                    sub.index = (names.iter())
                        .position(|n| *n == sub.moment)
                        .ok_or_else(|| {
                            let e = format!("{FOLDER}/{}.toml: no moment {:?}", m.name, sub.moment);
                            (k, e)
                        })?;
                }
            }
        }
        for start in 0..self.moments.len() {
            let mut seen = vec![start];
            let mut next = vec![start];
            while let Some(k) = next.pop() {
                for t in &self.moments[k].tracks {
                    if let Track::Moment(sub) = t {
                        if sub.index == start {
                            let name = &self.moments[start].name;
                            return Err((start, format!("{FOLDER}/{name}.toml: it plays itself")));
                        }
                        if !seen.contains(&sub.index) {
                            seen.push(sub.index);
                            next.push(sub.index);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The moment at `place`.
    pub fn at(&self, place: usize) -> &Moment {
        &self.moments[place]
    }

    /// The place of the moment named `name`, if there is one.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.moments.iter().position(|m| m.name == name)
    }

    /// The moment named `name`.
    pub fn named(&self, name: &str) -> Option<&Moment> {
        self.find(name).map(|k| self.at(k))
    }

    /// The layers (named tracks) of the moments named `moments` playing at
    /// `tier`, each once, in their order: what a tier switches on in them,
    /// as the Synth tab shows it.
    pub fn layers_at(&self, moments: &[&str], tier: Option<Tier>) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for m in moments.iter().filter_map(|m| self.named(m)) {
            for t in (m.tracks.iter()).filter(|t| t.tiers().has(tier)) {
                if let Some(name) = t.name().filter(|n| !names.contains(n)) {
                    names.push(name);
                }
            }
        }
        names
    }
}

/// Every built-in theme's moments ([`crate::theme::THEMES`]' order: by
/// their places), as built: Plain's, unless a theme has its own.
static BUILT_IN: LazyLock<Vec<Book>> = LazyLock::new(|| {
    let themes = Themes::built_in();
    (crate::theme::THEMES.iter())
        .map(|t| Book::of(&themes, t.name))
        .collect()
});

/// The moments played in the theme at `place` ([`crate::theme::Theme::place`]),
/// as built (the user's own moments are a later stage's).
pub fn book(place: usize) -> &'static Book {
    &BUILT_IN[place.min(BUILT_IN.len() - 1)]
}
