//! The jingles (`docs/moments.md`): short tunes the game plays, each a
//! file of the jingles' library ([`crate::library`]: built in
//! `player/jingles/`, the user's in the data folder's `jingles/`), one
//! library every theme plays from (a theme says which jingle each of the
//! game's events plays: [`crate::themes::events`]; and which instrument it
//! plays in another's place: [`crate::themes::swaps`]). The one model of a
//! jingle ([`Jingle`]): what its files are read into and written from
//! (serde, derived here), what the conductor plays
//! ([`crate::sfx::conductor`]), what an editor shows. Nothing of the game
//! is in it: an event passes it a transpose (scale steps), which only the
//! tracks marked to follow it follow ([`Notes::transposes`]), and how big
//! it is (a word's size).
//!
//! A jingle says where it lands (by one of the conductor's rules:
//! [`Lands`]) and its tracks ([`Track`]), a kind each with only its own
//! keys. A track of notes ([`Notes`]) is an instrument's part (an
//! instrument of the library by its name), its notes on the song's grid in
//! ticks ([`TICKS`] a sixteenth: [`Note`]), each on a degree of the song's
//! key in the track's [`Scale`] over its register, or on the track's drum
//! (a MIDI note, a single row). The other kinds are not a fixed grid
//! ([`Track`]): the clinks taken in turn, the glitter trailing a word, a
//! coin shower, the payout's climb, the announcer's call, and another
//! jingle played inside this one.
//!
//! What a file may say is checked as it is read ([`Jingle::check`]): no
//! two notes of a track on one pitch at once, its notes in time order,
//! every degree within its scale's rows, every velocity 0 to 1. The
//! jingles a jingle plays inside it are found as the library's are put
//! together ([`JingleSet`]).

mod check;
pub mod cursor;
pub mod edit;
pub mod knobs;
mod set;
#[cfg(test)]
mod tests;
mod write;

use serde::{Deserialize, Serialize};

use crate::library::{BuiltIn, Collection, Item, Library, Origin};
use crate::sfx::conductor::tags;

pub use set::{built_in, JingleSet};

/// The built-in jingles' files, as the build script embeds them.
mod built_in {
    include!(concat!(env!("OUT_DIR"), "/jingles.rs"));
}

/// Ticks a sixteenth: a note's step and length are counted in them (a
/// thirty-second is 120, a beat 960).
pub const TICKS: i32 = 240;

/// `ticks` in beats.
pub fn beats(ticks: i32) -> f64 {
    f64::from(ticks) / f64::from(TICKS) / 4.0
}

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

/// Where a jingle lands, by the conductor's rules (the grid's:
/// [`jodel_rhythm::grid::Grid::land`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Lands {
    /// At once, on the event's frame.
    #[default]
    Now,
    /// On the next beat (a rung's, a chime's).
    Beat,
    /// On a bar's first beat with room for a phrase's jingle before the
    /// next sung line ([`crate::tiers::MOMENT_BEATS`]).
    Downbeat,
    /// On a bar's first beat with room for the payout's two bars (a bar
    /// of at least two beats), its lead-in's beat clear of the singing.
    Payout,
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
    /// Nothing (`"none"`), or (`"chord"`) the high note of its chord tone:
    /// 96 103 108 115 in turn up the chord from the track's tonic (its
    /// notes on chord tones: a diatonic track's 1, 3, 5, 8, 10 …).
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

    /// It `by` degrees up (under 0: down; a range as a whole).
    pub fn shifted(self, by: i32) -> Degree {
        match self {
            Degree::Of(d) => Degree::Of(d + by),
            Degree::Between([a, b]) => Degree::Between([a + by, b + by]),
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

/// From where a jingle inside another is played.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum From {
    /// The event's frame (it lands by its own rule; its end is the
    /// jingle's).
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
}

/// A track of notes: an instrument's part.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Notes {
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// When it plays.
    #[serde(default, skip_serializing_if = "is_default")]
    pub when: When,
    /// Its instrument, by its name.
    pub instrument: String,
    /// Its level, 0 to 1: its notes' velocities are taken by it.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub level: f64,
    /// What its start is counted from: where the jingle lands (its hit),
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
    /// Whether its degrees follow the event's transpose: so many degrees
    /// up (a word's step up the ladder, a count's tick).
    #[serde(default, skip_serializing_if = "is_default")]
    pub transposes: bool,
    /// Its level by how big the event is: `[at none, at full]`, between
    /// them as big as it is (0 to 1: a word held full the longest); its
    /// notes' velocities taken by it (a part at none heard only for a word
    /// held long).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_level: Option<[f64; 2]>,
    /// Following the transpose with no key known: brightness for pitch,
    /// its velocities taken by `(a + b × the transpose) × (1 + c × size)`,
    /// `[a, b, c]`, in place of its size's level.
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
    /// Whether the jingle lasts until its last note.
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
    /// Where the jingle lands.
    #[default]
    Hit,
    /// The event (a lead-in to the hit).
    Event,
}

/// A track anchored on the event plays only where the hit comes this
/// long after it at least, seconds (a lead-in needs room to lead in).
pub const LEAD_MIN: f64 = 0.08;

/// A coin's clink on each event, at `level`, at `thick` within `within`
/// seconds of the last; none while a stinger rings. Its instruments,
/// degrees and keyless notes are each taken in turn by the clink's count
/// (`k`: the instrument `k mod` theirs, the degree `k mod` theirs, …).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Clink {
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The instruments, in turn.
    pub instruments: Vec<String>,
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
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The instruments drawn from.
    pub instruments: Vec<String>,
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

/// Glitter trailing the event: a grain on each of the grid's next `count`
/// sixteenths, each by `chance`, its degree drawn from `degree`, its pan
/// within `spread`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Trail {
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Its instrument.
    pub instrument: String,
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
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Its instrument.
    pub instrument: String,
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

/// The announcer calling a word out (where the jingle's hit lands).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// What it says: one of the announcer's words
    /// ([`crate::sfx::conductor::call::WORDS`]: `"diva"`, `"times 32"`).
    pub says: String,
}

/// A jingle played inside another.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sub {
    /// Its name, if it is a layer of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The jingle's name.
    pub jingle: String,
    /// From where.
    #[serde(default, skip_serializing_if = "is_default")]
    pub from: From,
    /// Its place in the set it is played from (found as the set is put
    /// together: [`JingleSet`]).
    #[serde(skip)]
    pub index: usize,
}

/// A track: a kind each, with only its own keys (`kind = "notes"` …).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Track {
    /// Its notes on the grid (or in seconds).
    Notes(Box<Notes>),

    /// A coin's clink on each event.
    Clink(Clink),
    /// Glitter trailing the event.
    Trail(Trail),
    /// Coins pouring.
    Shower(Shower),
    /// The payout's count.
    Climb(Climb),
    /// The announcer's call.
    Call(Call),
    /// Another jingle.
    Jingle(Sub),
}

impl Track {
    /// Its name, if it is a layer of its own.
    pub fn name(&self) -> Option<&str> {
        match self {
            Track::Notes(t) => t.name.as_deref(),
            Track::Clink(t) => t.name.as_deref(),
            Track::Trail(t) => t.name.as_deref(),
            Track::Shower(t) => t.name.as_deref(),
            Track::Climb(t) => t.name.as_deref(),
            Track::Call(t) => t.name.as_deref(),
            Track::Jingle(t) => t.name.as_deref(),
        }
    }

    /// Its kind, as written.
    pub fn kind(&self) -> &'static str {
        match self {
            Track::Notes(_) => "notes",
            Track::Clink(_) => "clink",
            Track::Trail(_) => "trail",
            Track::Shower(_) => "shower",
            Track::Climb(_) => "climb",
            Track::Call(_) => "call",
            Track::Jingle(_) => "jingle",
        }
    }

    /// The instruments it plays, by their names.
    pub fn instruments(&self) -> &[String] {
        match self {
            Track::Notes(t) => std::slice::from_ref(&t.instrument),
            Track::Clink(t) => &t.instruments,
            Track::Trail(t) => std::slice::from_ref(&t.instrument),
            Track::Shower(t) => &t.instruments,
            Track::Climb(t) => std::slice::from_ref(&t.instrument),
            Track::Call(_) | Track::Jingle(_) => &[],
        }
    }

    /// The same, to change (an instrument renamed).
    fn instruments_mut(&mut self) -> &mut [String] {
        match self {
            Track::Notes(t) => std::slice::from_mut(&mut t.instrument),
            Track::Clink(t) => &mut t.instruments,
            Track::Trail(t) => std::slice::from_mut(&mut t.instrument),
            Track::Shower(t) => &mut t.instruments,
            Track::Climb(t) => std::slice::from_mut(&mut t.instrument),
            Track::Call(_) | Track::Jingle(_) => &mut [],
        }
    }
}

/// The most tracks a jingle has (a preview plays any one of them alone:
/// [`crate::sfx::conductor::TrackMask`]).
pub const MOST_TRACKS: usize = 64;

/// A jingle: where it lands, how long it lasts at least, and its tracks.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Jingle {
    /// Its name (its file's).
    #[serde(skip)]
    pub name: String,
    /// What its notes' variations are drawn by (none: its name): any
    /// string, hashed, naming nothing. A jingle copied or renamed keeps the
    /// one it had, so it sounds as it did ([`Jingle::named`],
    /// [`Jingle::key`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<String>,
    /// Where it lands (every file says).
    pub lands: Lands,
    /// Ticks from where it lands it lasts at least.
    #[serde(default, skip_serializing_if = "is_default")]
    pub length: i32,
    /// Ticks it lasts after the last note of its tracks that last (or
    /// its length).
    #[serde(default, skip_serializing_if = "is_default")]
    pub tail: i32,
    /// Its tracks, played in their order ([`Jingle::tracks`]; changed
    /// through [`Jingle::edit_tracks`], which keeps their keys).
    #[serde(default, rename = "track")]
    tracks: Vec<Track>,
    /// Its tracks' keys, kept with them ([`Jingle::keys`]).
    #[serde(skip)]
    keys: Keys,
}

/// What a jingle's tracks' notes' variations are keyed by (with its own
/// key, [`Jingle::key`]): each track by its kind, its name and its
/// instrument (and, of tracks alike in those, its place among them). A
/// track added, taken out or moved leaves every other's as it was; a note's
/// own is its place in its track.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Keys {
    /// Each track's, in their order.
    pub tracks: Vec<u64>,
}

/// `parts`' hash (FNV-1a, a part's end marked): the same every run.
pub(crate) fn hash(parts: &[&str]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for p in parts {
        for b in p.bytes().chain([0xFF]) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

impl Keys {
    /// The keys of `tracks`.
    fn of(tracks: &[Track]) -> Keys {
        let mut seen: Vec<u64> = Vec::new();
        let tracks = (tracks.iter())
            .map(|t| {
                let alike = hash(&[t.kind(), t.name().unwrap_or(""), &t.instruments().join("+")]);
                let before = seen.iter().filter(|&&s| s == alike).count();
                seen.push(alike);
                hash(&[&alike.to_string(), &before.to_string()])
            })
            .collect();
        Keys { tracks }
    }
}

impl Jingle {
    /// The jingle named `name` in `text` (TOML), checked.
    pub fn read(name: &str, text: &str) -> Result<Jingle, String> {
        let mut j: Jingle = toml::from_str(text).map_err(|e| e.to_string())?;
        j.name = name.to_owned();
        j.check()?;
        j.keys = Keys::of(&j.tracks);
        Ok(j)
    }

    /// Its tracks, in their order.
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Its tracks' keys (one a track, in their order).
    pub fn keys(&self) -> &Keys {
        &self.keys
    }

    /// Its own key: what its notes' variations are keyed by with its
    /// tracks' (its seed's, [`Jingle::seed`]; none: its name's).
    pub fn key(&self) -> u64 {
        hash(&[self.seed.as_deref().unwrap_or(&self.name)])
    }

    /// It named `name` (copied, or renamed), drawing its variations as it
    /// did: its seed kept, or (none) its old name made its seed. The one
    /// rule every copy and rename keeps to (the migration's; the
    /// sequencer's Save as and Rename are to as well).
    pub fn named(&self, name: &str) -> Jingle {
        let mut j = self.clone();
        if j.name != name && j.seed.is_none() {
            j.seed = Some(j.name.clone());
        }
        j.name = name.to_owned();
        j
    }

    /// Its tracks changed by `edit` (an editor's: one added, taken out,
    /// moved, its notes changed), their keys kept with them; what `edit`
    /// says. What it makes of them is checked by [`Jingle::check`].
    pub fn edit_tracks<R>(&mut self, edit: impl FnOnce(&mut Vec<Track>) -> R) -> R {
        let r = edit(&mut self.tracks);
        self.keys = Keys::of(&self.tracks);
        r
    }

    /// It as its file has it (read back, the same jingle), its notes a
    /// line each.
    pub fn to_toml(&self) -> String {
        let value = toml::Table::try_from(self).expect("a jingle is always TOML");
        write::document(&value, "track")
    }

    /// Every instrument it plays, by its name, each once, in the order
    /// its tracks play them first.
    pub fn instruments(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for i in self.tracks.iter().flat_map(Track::instruments) {
            if !names.contains(&i.as_str()) {
                names.push(i);
            }
        }
        names
    }
}

impl Item for Jingle {
    const WHAT: &'static str = "jingle";

    type Kind = Toml;

    fn kinds() -> &'static [Toml] {
        &[Toml]
    }

    fn extension(_: Toml) -> &'static str {
        "toml"
    }

    fn kind(&self) -> Toml {
        Toml
    }

    fn built_in() -> &'static BuiltIn<Jingle> {
        static BUILT_IN: std::sync::LazyLock<BuiltIn<Jingle>> =
            std::sync::LazyLock::new(|| BuiltIn::of(built_in::FILES));
        &BUILT_IN
    }

    /// The jingle in the file, whole (an edit of a built-in one stands in
    /// its place); one that does not read is noted, and taken for none.
    fn read(name: &str, _: Toml, bytes: &[u8], _under: Option<&Jingle>) -> Option<Jingle> {
        let text = String::from_utf8_lossy(bytes);
        Jingle::read(name, &text)
            .map_err(|e| crate::trace::note(format_args!("jingles: {name}.toml: {e}")))
            .ok()
    }

    fn to_text(&self) -> String {
        self.to_toml()
    }

    fn names(&self) -> Vec<String> {
        (self.tracks.iter())
            .filter_map(|t| match t {
                Track::Jingle(sub) => Some(sub.jingle.clone()),
                _ => None,
            })
            .collect()
    }
}

/// A jingle's file's one kind: TOML.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Toml;

/// The jingles as read: the built-in ones and the user's over them.
pub type Jingles = Collection<Jingle>;

/// Every jingle of the user's in `library` that plays the instrument
/// `from` made to play `to` in its place (the instrument renamed), kept
/// again ([`Library::save`]); the jingles not rewritten (their file could
/// not be written), if any. One whose file does not read plays nothing, and
/// is left as it is.
pub fn rename_instrument(
    library: &mut Library<Jingle>,
    from: &str,
    to: &str,
) -> Result<(), Vec<String>> {
    let mine: Vec<Jingle> = (library.items().list().into_iter())
        .filter(|e| e.origin != Origin::BuiltIn)
        .filter_map(|e| library.items().split(&e.name).1)
        .filter(|j| j.instruments().contains(&from))
        .collect();
    let mut failed = Vec::new();
    for mut j in mine {
        j.edit_tracks(|tracks| {
            for i in tracks.iter_mut().flat_map(Track::instruments_mut) {
                if i == from {
                    to.clone_into(i);
                }
            }
        });
        if let Err(e) = library.save(&j.name, &j) {
            crate::trace::note(format_args!("jingles: {}: {e}", j.name));
            failed.push(j.name);
        }
    }
    match failed.is_empty() {
        true => Ok(()),
        false => Err(failed),
    }
}

/// The jingles as the window lists them.
pub type Shelf = crate::library::Shelf<Jingle>;
