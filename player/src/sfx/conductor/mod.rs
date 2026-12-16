//! The sound conductor (an adaptive sound-effect scheduler): the karaoke
//! game's sounds, planned live in the
//! song's tempo and key, as timed notes for our own synthesizer
//! ([`jodel_synth::Synth`], made with the conductor: [`Conductor::new`];
//! its bank a slot a sound (an instrument's layer), [`stage::Slots`], so a theme is the
//! jingles and the instruments the conductor plays: [`Conductor::set_stage`]).
//!
//! The conductor plans on the thread that reads the game (where the
//! game's happenings are, [`super::happenings`]), in the frames its sounds are cued on:
//! the song's stream frames while it is sung, the desk's own after it (the
//! diploma). It is told the game's events with their frames
//! ([`Conductor::event`], which says where its hit lands, so a look can
//! land with it) and the music clock ([`Conductor::time_by`]: the song's
//! beat grid from the analysis and the sung lines, [`Clock`]; the synth
//! told its tempo by whoever plays on it, [`Tempo`]); it sends the
//! notes, the releases of the held ones and the calls to call some off
//! ([`jodel_synth::Command`]) to wherever they go
//! ([`jodel_synth::Commands`]): the synth itself when rendering offline,
//! else a queue to it on the effects path
//! ([`jodel_output::mixer::Effects::commands`]), which puts those frames on
//! the synth's as it hands them over.
//!
//! What the game plays at each event is a jingle, data ([`crate::jingle`]:
//! a file each, `docs/jingles.md`): its tracks, an instrument's part each,
//! its notes on the song's grid and in its key. A game event the conductor
//! is told ([`Event`]) fires the fine-grained events it is
//! ([`EventId`]: a word fires its pop at the rung reached, the
//! rung it reaches or the riser into the next and the glitter after it,
//! the shimmer), each the jingle the theme maps it to ([`stage::Stage`]),
//! passed a transpose (the ladder's step, the count) and how big it is.
//! The conductor keeps what is its own (the rules of where a jingle may
//! land, which events a game event fires, what the streak holds):
//!
//! - At once: a word's (`word…`: its pop on the pitch ladder, its clink,
//!   the glitter after it, `trail…`; a riser into the next rung from the
//!   word before it, `riser…`; the shimmer held at a high rung,
//!   `shimmer…`), the rescue shot (`zap`), a streak lost (`lost…`), the
//!   diploma's count-up and gems (`tick`, `gem…`), a preparation's result
//!   (`found`).
//! - On the next beat (its pickup at once): a rung reached (`rung…`: its
//!   stinger, its call and its payout where they play), a phrase rated
//!   (`phrase…`: its chime, its call), the diploma's points (`points…`)
//!   and best streak (`best…`).
//! - On a downbeat with room before the next sung line: the payout
//!   (`payout`), the jackpot (`jackpot`), a phrase's call.
//! - The announcer's calls ([`call`], a `call` track): a rung's multiplier
//!   from its stinger's hit, a phrase's tier's name where its slam lands;
//!   softer over a sung line.
//! - Held: the riser until its rung comes (let go a breath before its
//!   hit), the shimmer while the streak holds it on, the glitter after the
//!   words; a streak lost lets them go (and calls off a payout still to
//!   come).
//! - The diploma's sheet's own, its paper, pen, stamps and tunes, at once
//!   ([`Sheet`]: each on fixed notes in seconds, the same every time,
//!   written in code, on instruments the theme swaps: [`Atom`]).
//! - The Synth tab's ([`crate::sfx::bench`]): any of the sounds above on
//!   a click, by a conductor of its own on the same synth, and the keys of
//!   its keyboard, each note on its own tag ([`tags`]).
//!
//! Where a hit lands is the song's grid's one rule
//! ([`jodel_rhythm::grid::Grid::land`]), the one the looks land by too.
//! The rungs are reached by the words: a [`Event::Word`] whose run reaches
//! a rung higher than the last reached fires that rung's event after its
//! pop, so a word and its rung are one game event and a jump in the run
//! misses none. The tiers and their rungs are the tier table's rows
//! ([`crate::tiers::TIERS`]: how many, at how many words in a row each
//! rung is reached).
//!
//! The key is the song's as the analysis found it, shifted as it is heard;
//! with none, the sounds stay unpitched or high over the song. The sounds'
//! level follows the song's loudness where each is heard
//! ([`Conductor::set_level`], [`calibration`]): each sound (a jingle and
//! every note in it, a call, a sheet's sound) takes the level set when it
//! is started, carried on each of its notes
//! ([`jodel_synth::NoteOn::level`]), and keeps it while it sounds; the
//! next sound takes the level then. The synth's bus level is never moved
//! for it, so nothing sounding ever changes in level; the Effects strip's
//! fader stays the user's own on the bus. Telling it events, the clock and
//! the loudness allocates nothing.

pub mod calibration;
pub mod call;
mod clock;
mod key;
mod ladder;
mod palette;
mod pen;
mod playing;
mod sheet;
mod sounds;
pub mod stage;
pub(crate) mod tags;

#[cfg(test)]
mod tests;

use jodel_synth::chorus::ChorusSettings;
use jodel_synth::delay::DelaySettings;
use jodel_synth::dynamics::CompressorSettings;
use jodel_synth::hall::HallSettings;
use jodel_synth::maths;
use jodel_synth::{Bank, Command, Commands, Synth, Tag, GENTLE};

pub use crate::events::EventId;
pub use clock::Clock;
pub use palette::Atom;
pub use playing::{note_pitch, preview_first, preview_lead, Filter, Since, TrackMask};
pub use sheet::{Entry, Sheet};
pub(crate) use sounds::Score;
pub use stage::{audition, Made, Slots, Sound, Stage, Stages, AUDITION};

use crate::core::singing::rung;
use std::sync::Arc;

use crate::theme::Theme;
use crate::tiers::{self, Landing, Tier};
use key::Pentatonic;
use playing::{Cue, Played};
use sounds::Origin;
use tags::{MOMENT, PAYOUT, STREAK};

/// The synth's voices, and the notes that can wait in it.
const VOICES: usize = 96;
const CUES: usize = 1_024;
/// How far the synth's bus lifts the sounds at their full level (music at
/// [`calibration::REFERENCE`] or louder: a pop or dance track's
/// instrumental), dB: after its gentle compressor, into its limiter at -1
/// dBFS; quieter music takes each sound down by its own level as it
/// starts ([`calibration::Course`]), never up. The compressor (2:1 from
/// -10 dBFS before this lift, a knee of 8 dB, from -14) hears every sound
/// as at its full level ([`jodel_synth::dynamics::Compressor::hear_at`]),
/// so a sound's own level lands in full, the biggest's in the knee as a
/// word's pop under it. So the game sits under the song as a game's sounds
/// do under its music, the Effects strip at 0 dB: at full level a word's
/// pop peaks about -11.5 dBFS, the top phrase's chime and the jackpot
/// about -6; the limiter takes only the biggest pile-ups (the top rung's
/// stinger, its plucks struck together).
pub const LEVEL: f32 = 3.33;

/// The most commands one game event (or a clock or a cancel) sends: what a
/// queue to the synth must hold at least for one at a time (the top
/// rung's stinger with its payout is the most).
pub const MOST_COMMANDS: usize = 160;

/// What the diploma sounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Diploma {
    /// Tick `k` (from 0) of the points counting up in `of`.
    Tick {
        /// Its place.
        k: u32,
        /// The ticks in all.
        of: u32,
    },
    /// A gem popping in, of a tier (none: a plain one), where across the
    /// sheet (-1 to 1).
    Gem {
        /// Its tier.
        tier: Option<Tier>,
        /// Its pan.
        pan: f32,
    },
    /// The points all counted: the tier's chime (none: the smallest).
    Points(Option<Tier>),
    /// The best streak written in: the stinger of the rung it reached.
    Rung(Tier),
    /// One of the sheet's own sounds, at `gain` (1: at its level) and
    /// `pan` (-1 to 1, where on the sheet it lands).
    Sheet {
        /// Which.
        sound: Sheet,
        /// Its gain.
        gain: f32,
        /// Its pan.
        pan: f32,
    },
}

/// What the announcer calls out ([`Conductor::announce`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Called {
    /// A tier's name ("di-va!").
    Name(Tier),
    /// A tier's rung's multiplier ("times thir-ty-two!").
    Times(Tier),
}

impl Called {
    /// Its word: its tier's name, its row's
    /// ([`crate::tiers::TierSpec::call`]); its multiplier, the number's
    /// ([`call::times`]; none for a number with no word).
    fn word(self) -> Option<call::Word> {
        match self {
            Called::Name(tier) => Some(tier.spec().call),
            Called::Times(tier) => call::times(tier.multiplier()),
        }
    }
}

/// A game event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// A word's bubble popped: the words in a row with it (0: none, no
    /// pop; reaching a rung higher than the last: its stinger too), where
    /// across (-1 to 1) and how big (0 as any to 1: held full the longest,
    /// [`crate::core::singing::Burst::size`]).
    Word {
        /// Words in a row.
        streak: u32,
        /// Its pan.
        pan: f32,
        /// How big.
        size: f32,
    },
    /// The rescue shot fired, from where across.
    Zap {
        /// Its pan.
        pan: f32,
    },
    /// The rescue shot landed: the word missed saved.
    Saved,
    /// The streak lost from the rung of a tier.
    Lost(Tier),
    /// A phrase decided, whatever its tier (none too): the moments of the
    /// phrases before it still to land called off ([`tags::MOMENT`]), as
    /// their slams are; its own tier's events come after it.
    PhraseDecided,
    /// A phrase rated, its tier.
    Phrase(Tier),
    /// The top tier's jackpot.
    Jackpot,
    /// What the diploma sounds.
    Diploma(Diploma),
    /// A step of a song's preparation found something: its place among
    /// the steps (the beat 0 … the story's scenes,
    /// [`crate::core::prep::Found::step`]).
    Found {
        /// The step.
        step: u32,
    },
}

/// The sound conductor: the planner.
pub struct Conductor {
    /// What it plays: the jingles each event plays in its theme and the
    /// slots their instruments are on ([`Conductor::set_stage`]).
    stage: Arc<Stage>,
    clock: Clock,
    rate: u32,
    key: Option<Pentatonic>,

    seed: u32,
    /// The commands not taken.
    dropped: u64,
    /// The clinks played, the last one's frame, and the frame until which
    /// a stinger rings (no clinks).
    clinks: usize,
    /// The game's events told (and sounds played alone), counted: each
    /// note's variations are its event's own ([`playing`]).
    events: u32,
    last_clink: Option<u64>,
    quiet_until: u64,
    /// The rung the run has reached (none: under the first), and whether
    /// the riser into the next one sounds.
    rung: Option<Tier>,
    riser: bool,
    /// The level each sound started from now on takes, dB from [`LEVEL`]
    /// ([`Conductor::set_level`]).
    level: f32,
}

impl Conductor {
    /// A conductor planning at `rate` Hz what the built-in `theme` plays
    /// (at the free tempo, no key known, the song as at the reference
    /// loudness), and the synth its notes are for, its slots holding the
    /// instruments as built ([`stage::bank`]), made as [`Conductor::synth`]
    /// makes it.
    ///
    /// # Panics
    ///
    /// If the synth takes no such rate (32 to 192 kHz).
    pub fn new(rate: u32, theme: &Theme) -> (Conductor, Synth) {
        let (_, slots) = Stage::built_in(theme);
        let synth = Conductor::synth(rate, stage::bank(&slots, stage::built_in_sound, idle()));
        (Conductor::planner(rate, theme), synth)
    }

    /// The synth a conductor's notes are for, at `rate` Hz, playing `bank`
    /// (a slot a sound: [`stage::bank`]), its bus set (lifted by [`LEVEL`]:
    /// the effects path adds no gain of its own; to be moved to where it
    /// renders: a synth on the effects path, at the device's rate), at the
    /// free clock's tempo.
    ///
    /// # Panics
    ///
    /// If the synth takes no such rate (32 to 192 kHz).
    pub fn synth(rate: u32, bank: Bank) -> Synth {
        let mut synth = Synth::with_cues(rate, bank, VOICES, CUES);
        synth.set_reverb(HallSettings {
            size: 0.5,
            decay: 1.8,
            wet: 0.3,
            ..HallSettings::default()
        });
        synth.set_delay(DelaySettings {
            wet: 0.35,
            ..DelaySettings::default()
        });
        synth.set_chorus(ChorusSettings::default());
        synth.set_compressor(CompressorSettings {
            makeup: LEVEL,
            ..GENTLE
        });
        synth.set_tempo(Tempo::default().told as f32);
        synth
    }

    /// The conductor alone, as [`Conductor::new`] makes it (what it plans
    /// can be written down without a synth: which instruments a sound
    /// plays; or sent to a synth made apart, [`Conductor::synth`]).
    pub fn planner(rate: u32, theme: &Theme) -> Conductor {
        Conductor::on(rate, Stage::built_in(theme).0)
    }

    /// The same playing `stage`.
    pub fn on(rate: u32, stage: Arc<Stage>) -> Conductor {
        let clock = Clock::free(rate);
        Conductor {
            stage,
            clock,
            rate,
            key: None,
            seed: 0x9E37_79B9,
            dropped: 0,
            clinks: 0,
            events: 0,
            last_clink: None,
            quiet_until: 0,
            rung: None,
            riser: false,
            level: 0.0,
        }
    }

    /// What it plays from now on: another theme's stage, or the libraries
    /// read again (what sounds rings on); the same stage again changes
    /// nothing.
    pub fn set_stage(&mut self, stage: &Arc<Stage>) {
        if !Arc::ptr_eq(&self.stage, stage) {
            self.stage = Arc::clone(stage);
        }
    }

    /// What it plays.
    pub fn stage(&self) -> &Arc<Stage> {
        &self.stage
    }

    /// The jingle at `place` of its stage played alone, its hit on `hit`
    /// (a downbeat of its clock), what `filter` lets through (the
    /// sequencer's previews), at no transpose: its event cued early enough
    /// for its lead-ins ([`Conductor::preview`]). The frame its hit lands
    /// on.
    pub fn play_jingle(
        &mut self,
        out: &mut impl Commands,
        hit: u64,
        place: usize,
        filter: Filter,
    ) -> u64 {
        self.play_transposed(out, (hit, 0), place, filter)
    }

    /// The same, the tracks that follow a transpose `transpose` up (an
    /// event's preview).
    pub fn play_transposed(
        &mut self,
        out: &mut impl Commands,
        (hit, transpose): (u64, i32),
        place: usize,
        filter: Filter,
    ) -> u64 {
        self.events = self.events.wrapping_add(1);
        self.preview(out, (hit, transpose), (place, filter)).hit
    }

    /// The rate it plans at, Hz.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// The music clock its notes are timed by from now on (the synth is
    /// told its tempo by whoever plays on it: [`Tempo::time`]).
    pub fn time_by(&mut self, clock: Clock) {
        self.clock = clock;
    }

    /// The song's key as the analysis found it (none: unpitched and high),
    /// heard `shift` semitones up (down when negative).
    pub fn set_key(&mut self, key: Option<&jodel_rhythm::key::Key>, shift: i8) {
        self.key = key.map(|k| Pentatonic::of(k, shift));
    }

    /// The music's loudness as played, LUFS (minus infinity: silence): the
    /// level of the sounds started from now on set for it
    /// ([`calibration::level`]; a song rendered offline).
    pub fn set_loudness(&mut self, lufs: f64) {
        self.set_level(calibration::level(lufs));
    }

    /// The level each sound started from now on takes, `db` from
    /// [`LEVEL`] (the song's course where the sound is heard,
    /// [`calibration::Course::at`]), held from [`calibration::FLOOR`] to 0
    /// dB, never over it (not a number: the floor). Each of its notes
    /// carries it ([`jodel_synth::NoteOn::level`]): a sound keeps the level
    /// it started at while it sounds, the next takes the one set then.
    pub fn set_level(&mut self, db: f32) {
        self.level = if db.is_nan() {
            calibration::FLOOR
        } else {
            db.clamp(calibration::FLOOR, 0.0)
        };
    }

    /// The level the sounds started now take, dB from [`LEVEL`].
    pub fn level(&self) -> f32 {
        self.level
    }

    /// The commands sent that were not taken (a full queue): what was
    /// lost; a held sound let go by one ends on its own soon after.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Everything called off from `at` on (a seek, the song left): what
    /// waits is dropped, what is held let go; what sounds rings out.
    pub fn cancel(&mut self, out: &mut impl Commands, at: u64) {
        let mut s = self.score(out);
        s.send(Command::Cancel { tag: None });
        sounds::let_go(&mut s, at);
        self.rung = None;
        self.riser = false;
        self.quiet_until = 0;
        self.last_clink = None;
    }

    /// `event` on frame `at`, its notes sent to `out`; the frame its main
    /// hit lands on.
    pub fn event(&mut self, out: &mut impl Commands, at: u64, event: Event) -> u64 {
        self.events = self.events.wrapping_add(1);
        let once = Cue::at(at);
        match event {
            Event::Word { streak, pan, size } => self.word(out, at, streak, (pan, size)),
            Event::Zap { pan } => {
                self.fire(out, EventId::ZAP, Cue { pan, ..once });
                at
            }
            Event::Saved => {
                self.fire(out, EventId::SAVED, once);
                at
            }
            Event::Lost(from) => {
                self.lose(out, at);
                self.fire(out, EventId::lost(from), once);
                at
            }
            Event::PhraseDecided => {
                self.score(out).send(Command::Cancel { tag: Some(MOMENT) });
                at
            }
            Event::Phrase(tier) => self.fire(out, EventId::phrase(tier), once).hit,
            Event::Jackpot => self.fire(out, EventId::JACKPOT, once).hit,
            Event::Diploma(Diploma::Tick { k, of }) => {
                // A pip two octaves up over the whole count.
                let rise = (2 * key::DEGREES) as u32 * k / of.max(1);
                let cue = Cue {
                    transpose: rise as i32,
                    ..once
                };
                self.fire(out, EventId::TICK, cue);
                at
            }
            Event::Diploma(Diploma::Gem { tier, pan }) => {
                self.fire(out, EventId::gem(tier), Cue { pan, ..once });
                at
            }
            Event::Diploma(Diploma::Points(tier)) => {
                self.fire(out, EventId::points(tier), once).hit
            }
            Event::Diploma(Diploma::Rung(tier)) => self.fire(out, EventId::best(tier), once).hit,
            Event::Diploma(Diploma::Sheet { sound, gain, pan }) => {
                // Its notes' seeds its own: the same every time; its notes
                // from `at`, at its level and gain, panned by `pan`.
                let mut seed = sound.seed();
                let gain = gain * maths::db_gain(sound.level().min(0.0));
                let mut s = Score {
                    seed: &mut seed,
                    origin: Origin { at, gain, pan },
                    ..self.score(out)
                };
                sheet::sheet(&mut s, sound);
                at
            }
            Event::Found { step } => {
                // A step up the chord for each later step of the
                // preparation.
                let transpose = step.min(crate::core::prep::LAST_STEP) as i32;
                self.fire(out, EventId::FOUND, Cue { transpose, ..once });
                at
            }
        }
    }

    /// Where a tier's `landing` at `at` lands on the clock
    /// ([`tiers::lands`]): with the slam, a rung's on the next beat, a
    /// phrase's on a bar's first beat with room for it.
    fn lands(&self, at: u64, landing: Landing) -> u64 {
        self.clock
            .land(at, tiers::lands(landing, self.clock.beat_len()))
    }

    /// The streak gone at `at`: the payout to come and the glitter called
    /// off, what is held let go.
    fn lose(&mut self, out: &mut impl Commands, at: u64) {
        let mut s = self.score(out);
        s.send(Command::Cancel { tag: Some(PAYOUT) });
        s.send(Command::Cancel { tag: Some(STREAK) });
        sounds::let_go(&mut s, at);
        self.rung = None;
        self.riser = false;
    }

    /// A word's bubble popped on `at`, `streak` in a row with it, at `pan`
    /// and `size` big; the frame its pop (or the rung it reached) lands on.
    fn word(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        streak: u32,
        (pan, size): (f32, f32),
    ) -> u64 {
        if streak == 0 {
            return at;
        }
        // Only the streak lost lets go of the rung reached ([`Event::Lost`]):
        // a word a step lower (told late, or a word rescued after those past
        // it) climbs on from there.
        let reached = rung(streak);
        let climbs = reached.is_some() && reached > self.rung;
        let cue = Cue {
            pan,
            size,
            transpose: ladder::degree(streak, &ladder::rungs()),
            ..Cue::at(at)
        };
        self.fire(out, EventId::word(reached), cue);
        let mut lands = at;
        match reached {
            Some(tier) if climbs => lands = self.rung_up(out, at, tier),
            _ => {
                // The word before a rung a riser leads into: the riser,
                // until the rung comes.
                let next = (Tier::ALL.into_iter()).find(|t| t.spec().streak == streak + 1);
                let riser = next.and_then(|t| self.stage.jingle(EventId::riser(t)));
                if let (Some(place), false) = (riser, self.riser) {
                    self.play(out, (place, Filter::ALL), Cue::at(at));
                    self.riser = true;
                }
                // Glitter after a word that reaches no new rung.
                self.fire(out, EventId::trail(reached), cue);
            }
        }
        // Started on the rung's hit; each word after holds it on.
        self.fire(out, EventId::shimmer(reached), Cue::at(lands));
        lands
    }

    /// `tier`'s rung reached on `at`, above the last: its event (its
    /// stinger, its call and payout where they play); the frame its hit
    /// lands on. No clink rings over its stinger.
    fn rung_up(&mut self, out: &mut impl Commands, at: u64, tier: Tier) -> u64 {
        self.rung = Some(tier);
        let Some(place) = self.stage.jingle(EventId::rung(tier)) else {
            return at;
        };
        let landed = self.landing(at, self.stage.jingles().at(place).lands);
        if self.riser {
            sounds::riser_lands(&mut self.score(out), landed.hit);
            self.riser = false;
        }
        let played = self.play_landed(out, (place, Filter::ALL), Cue::at(at), landed);
        self.quiet_until = self.quiet_until.max(played.end);
        played.hit
    }

    /// The jingle `event` plays in the stage played for `cue` (none:
    /// nothing, landing at once).
    fn fire(&mut self, out: &mut dyn Commands, event: EventId, cue: Cue) -> Played {
        match self.stage.jingle(event) {
            Some(place) => self.play(out, (place, Filter::ALL), cue),
            None => Played {
                hit: cue.at,
                end: cue.at,
            },
        }
    }

    /// The top rung's payout from `at` (its stinger's end), on a downbeat
    /// with room for it, its lead-in where there is room for that too.
    pub fn payout(&mut self, out: &mut impl Commands, at: u64) {
        self.events = self.events.wrapping_add(1);
        self.fire(out, EventId::PAYOUT, Cue::at(at));
    }

    /// The announcer calling `called` out from `now`, its first vowel on
    /// `at`: as the game does where the slam lands (a phrase's [`Event::Phrase`]
    /// and a rung's [`Event::Word`] at the rows that call), softer where it
    /// would be sung over a line; a word it has none for, nothing.
    pub fn announce(&mut self, out: &mut dyn Commands, now: u64, at: u64, called: Called) {
        self.events = self.events.wrapping_add(1);
        self.seed = playing::announcer_seed(self.events);
        if let Some(word) = called.word() {
            self.call_out(out, (now, at), word, Tag::NONE);
        }
    }

    /// `word` called out the same way, inside a jingle (its seed set), its
    /// notes with `tag` (the jingle's: [`playing::moment_tag`]).
    pub(crate) fn call_out(
        &mut self,
        out: &mut dyn Commands,
        (now, at): (u64, u64),
        word: call::Word,
        tag: Tag,
    ) {
        let span = call::span(word, self.clock.beat_len(), f64::from(self.rate));
        let gain = if self.clock.clear(at, span) {
            1.0
        } else {
            call::DUCK
        };
        let mut s = self.score(out);
        s.untagged = tag;
        call::sing(&mut s, now, at, word, gain);
    }

    /// The score the sounds are written into, sending to `out`: its notes
    /// on their own frames, on the stage's slots, in the key, timed by the
    /// clock (a note written into it played as the conductor plays its
    /// own: the Synth tab's keys).
    pub(crate) fn score<'a>(&'a mut self, out: &'a mut dyn Commands) -> Score<'a> {
        Score {
            out,
            dropped: &mut self.dropped,
            stage: &self.stage,
            key: self.key,
            beat: self.clock.beat_len(),
            rate: f64::from(self.rate),
            seed: &mut self.seed,
            origin: Origin::NONE,
            level: self.level,
            untagged: Tag::NONE,
        }
    }
}

/// The patch a slot holds until it is told one: any patch (the built-in
/// Pop's), so the synth is never without one.
pub fn idle() -> jodel_synth::Patch {
    crate::instruments::built_in_patch(Atom::Pop.name()).expect("a built-in Pop")
}

/// A synth's tempo as it was told last, kept by whoever plays on it (the
/// one rule it is told by, however many planners play there: the game's
/// conductor and the Synth tab's, [`crate::sfx::Sfx`]). A synth starts at
/// the free clock's tempo ([`Conductor::synth`]), and so does this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tempo {
    told: f64,
}

impl Default for Tempo {
    fn default() -> Tempo {
        Tempo {
            told: jodel_rhythm::grid::FREE_TEMPO,
        }
    }
}

impl Tempo {
    /// `c` timing its notes by `clock` from now on, and the synth told its
    /// tempo ([`Tempo::tell`]).
    pub fn time(&mut self, c: &mut Conductor, out: &mut impl Commands, clock: Clock) {
        c.time_by(clock);
        self.tell(out, clock.tempo());
    }

    /// The synth told the tempo `bpm` when it is more than half a beat a
    /// minute off what it was told last (which it is then, taken or not:
    /// a command lost is counted by where it went).
    pub fn tell(&mut self, out: &mut impl Commands, bpm: f64) {
        if (bpm - self.told).abs() > 0.5 {
            self.told = bpm;
            out.send(Command::Tempo { bpm: bpm as f32 });
        }
    }
}
