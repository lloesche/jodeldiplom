//! The Synth tab's workbench ([`crate::core::synth_tab`]): every sound of
//! the game, listed by its group ([`SOUNDS`], [`groups`]), each played
//! as the game plays it, by a conductor of the bench's own on the game's
//! synth ([`Bench`]: the game's conductor is never touched): a word's pop,
//! a run of words climbing to the first rung, a rung reached (its stinger,
//! its call and its payout where it has them), the rescue shot, a streak
//! lost, a phrase's chime, the payout and the jackpot alone, the
//! announcer's calls, the diploma's count-up, gems, points, rungs and its
//! sheet's own sounds, and a result of a song's preparation found; a
//! jingle previewed (the sequencer's: [`Bench::jingle`]); and the keys of
//! the tab's keyboard, each note held on its own tag until its key is let
//! go of. Which instruments a sound plays is found by writing it down once
//! ([`Sound::instruments`]): what it sends the synth, its slots named.

use std::ops::Range;
use std::sync::{Arc, LazyLock};

use jodel_rhythm::key::Key;
use jodel_synth::{Command, Commands, Cue, NoteOn, Patch, PatchId, Tag};

use super::conductor::{
    self, tags, Called, Clock, Conductor, Diploma, Event, EventId, Filter, Sheet, Stage,
};
use crate::theme::Theme;
use crate::tiers::Tier;

/// A group of the game's sounds, as the tab lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// A word sung: its pop, the rescue shot, a streak lost.
    Words,
    /// A rung of the multiplier reached.
    Rungs,
    /// A phrase rated: its tier's chime.
    Chimes,
    /// The big wins: the payout, the jackpot.
    Wins,
    /// The announcer's calls.
    Announcer,
    /// The diploma's count-up, gems, points and rungs.
    Diploma,
    /// The diploma's sheet: its paper, pen, stamps and tunes.
    Sheet,
    /// A song got ready: a result found.
    Preparation,
}

impl Group {
    /// Its name, as the tab heads its sounds.
    pub fn name(self) -> &'static str {
        match self {
            Group::Words => "Words",
            Group::Rungs => "Rungs",
            Group::Chimes => "Chimes",
            Group::Wins => "Wins",
            Group::Announcer => "Announcer",
            Group::Diploma => "Diploma",
            Group::Sheet => "Diploma sheet",
            Group::Preparation => "Getting ready",
        }
    }
}

/// What a sound is to the conductor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum What {
    /// A game event, as the game tells it.
    Event(Event),
    /// The word that reaches a tier's rung, from none: its pop, the rung's
    /// stinger, its call and its payout where it has them.
    Rung(Tier),
    /// Words in a row up to the first rung, a quarter of a second apart.
    Run,
    /// The top rung's payout alone.
    Payout,
    /// The announcer calling out.
    Call(Called),
    /// The diploma's points counting up.
    CountUp,
}

/// A sound of the game, as the tab lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    /// Its group.
    pub group: Group,
    /// Its name.
    pub name: String,
    /// What it is to the conductor.
    pub what: What,
    /// The tier whose layers it plays, if a tier's row decides them.
    pub tier: Option<Tier>,
    /// The layers (named tracks) its jingles play at that tier, by name.
    pub layers: Vec<String>,
    /// The instruments it plays, in the order it first plays them.
    pub instruments: Vec<String>,
}

/// Every sound, by group.
pub static SOUNDS: LazyLock<Vec<Sound>> = LazyLock::new(catalogue);

/// Each group with its sounds' places in [`SOUNDS`], in their order.
pub fn groups() -> impl Iterator<Item = (Group, Range<usize>)> {
    let sounds = &*SOUNDS;
    let mut from = 0;
    std::iter::from_fn(move || {
        let group = sounds.get(from)?.group;
        let to = (sounds[from..].iter())
            .position(|s| s.group != group)
            .map_or(sounds.len(), |n| from + n);
        let span = from..to;
        from = to;
        Some((group, span))
    })
}

/// The sounds with their instruments, written down by a conductor of
/// their own.
fn catalogue() -> Vec<Sound> {
    let mut sounds = Vec::new();
    let mut add = |group, name: String, what, tier: Option<Tier>, layers| {
        sounds.push(Sound {
            group,
            name,
            what,
            tier,
            layers,
            instruments: instruments(what),
        });
    };
    let word = |streak, size| {
        What::Event(Event::Word {
            streak,
            pan: 0.0,
            size,
        })
    };
    add(
        Group::Words,
        "A word".into(),
        word(1, 0.3),
        None,
        Vec::new(),
    );
    add(
        Group::Words,
        "A word held long".into(),
        word(3, 1.0),
        None,
        Vec::new(),
    );
    add(
        Group::Words,
        "A run to the first rung".into(),
        What::Run,
        Some(Tier::ALL[0]),
        streak_layers(Tier::ALL[0]),
    );
    add(
        Group::Words,
        "The rescue shot".into(),
        What::Event(Event::Zap { pan: 0.0 }),
        None,
        Vec::new(),
    );
    add(
        Group::Words,
        "A word saved".into(),
        What::Event(Event::Saved),
        None,
        Vec::new(),
    );
    for tier in [Tier::ALL[0], Tier::TOP] {
        add(
            Group::Words,
            format!("Streak lost from {}", tier.name()),
            What::Event(Event::Lost(tier)),
            Some(tier),
            streak_layers(tier),
        );
    }
    for tier in Tier::ALL {
        let name = format!("{} ×{}", tier.name(), tier.multiplier());
        add(
            Group::Rungs,
            name,
            What::Rung(tier),
            Some(tier),
            streak_layers(tier),
        );
    }
    for tier in Tier::ALL {
        add(
            Group::Chimes,
            tier.name().into(),
            What::Event(Event::Phrase(tier)),
            Some(tier),
            chime_layers(tier),
        );
    }
    add(
        Group::Wins,
        "The payout".into(),
        What::Payout,
        None,
        Vec::new(),
    );
    add(
        Group::Wins,
        "The jackpot".into(),
        What::Event(Event::Jackpot),
        None,
        Vec::new(),
    );
    for tier in Tier::ALL {
        for (called, name) in [
            (Called::Name(tier), format!("“{}!”", tier.name())),
            (
                Called::Times(tier),
                format!("“Times {}!”", tier.multiplier()),
            ),
        ] {
            add(Group::Announcer, name, What::Call(called), None, Vec::new());
        }
    }
    add(
        Group::Diploma,
        "The count-up".into(),
        What::CountUp,
        None,
        Vec::new(),
    );
    let diploma = |d| What::Event(Event::Diploma(d));
    let tiers = std::iter::once(None).chain(Tier::ALL.map(Some));
    for tier in tiers.clone() {
        let name = tier.map_or("A gem", Tier::name);
        let gem = Diploma::Gem { tier, pan: 0.0 };
        add(
            Group::Diploma,
            format!("Gem: {name}"),
            diploma(gem),
            tier,
            Vec::new(),
        );
    }
    for tier in tiers {
        let name = tier.map_or("none", Tier::name);
        let layers = tier.map_or_else(Vec::new, chime_layers);
        add(
            Group::Diploma,
            format!("Points: {name}"),
            diploma(Diploma::Points(tier)),
            tier,
            layers,
        );
    }
    for tier in Tier::ALL {
        add(
            Group::Diploma,
            format!("Best streak: {}", tier.name()),
            diploma(Diploma::Rung(tier)),
            Some(tier),
            streak_layers(tier),
        );
    }
    for sheet in Sheet::ALL {
        let sound = Diploma::Sheet {
            sound: sheet,
            gain: 1.0,
            pan: 0.0,
        };
        add(
            Group::Sheet,
            sheet.title().into(),
            diploma(sound),
            None,
            Vec::new(),
        );
    }
    add(
        Group::Preparation,
        "A result found".into(),
        What::Event(Event::Found { step: 0 }),
        None,
        Vec::new(),
    );
    sounds
}

/// The layers a tier's rung plays, by name: the named tracks of the
/// jingles the streak's events play at it.
pub(crate) fn streak_layers(tier: Tier) -> Vec<String> {
    let at = Some(tier);
    layers(&[
        EventId::word(at),
        EventId::trail(at),
        EventId::rung(tier),
        EventId::lost(tier),
        EventId::riser(tier),
        EventId::shimmer(at),
    ])
}

/// The layers a tier's chime plays, by name.
pub(crate) fn chime_layers(tier: Tier) -> Vec<String> {
    layers(&[EventId::phrase(tier)])
}

/// The layers (named tracks) of the jingles `events` play in Classic as
/// built, and of the jingles inside them, each once, in their order.
fn layers(events: &[EventId]) -> Vec<String> {
    let (stage, _) = Stage::built_in(&crate::theme::CLASSIC);
    let set = stage.jingles();
    let mut names: Vec<String> = Vec::new();
    for place in events.iter().filter_map(|&e| stage.jingle(e)) {
        for k in set.played_from(place) {
            for name in set.at(k).tracks().iter().filter_map(|t| t.name()) {
                if !names.iter().any(|n| n == name) {
                    names.push(name.to_owned());
                }
            }
        }
    }
    names
}

/// The gap between the words of a run, and between the count-up's ticks,
/// seconds.
const RUN_GAP: f64 = 0.25;
const TICK_GAP: f64 = 0.06;
/// The count-up's ticks.
const TICKS: u32 = 16;

/// How long a key held on the keyboard holds its note at most, seconds
/// (it is let go of with the key).
const KEY_HOLD: f64 = 10.0;
/// How long the tab's `enter` holds its note, seconds.
const STRIKE: f64 = 0.4;
/// How long after the first of two compared the second is struck, seconds
/// ([`Bench::compare`]): the first's note held, and a breath of its tail.
const BETWEEN: f64 = STRIKE + 0.35;

/// How a key of the keyboard is held: by the pointer, or a computer key
/// at its place on the keyboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// The pointer.
    Pointer,
    /// The computer key at this place (0 up).
    Key(u8),
}

impl Held {
    /// Its notes' tag: its own ([`tags`]).
    fn tag(self) -> jodel_synth::Tag {
        match self {
            Held::Pointer => tags::POINTER,
            Held::Key(k) => tags::computer_key(k),
        }
    }
}

/// A jingle previewed ([`Bench::jingle`]): its place in the stage, what of
/// it plays, and the transpose an event would pass it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preview {
    /// The jingle's place.
    pub place: usize,
    /// Its tracks and the tick it plays from.
    pub filter: Filter,
    /// The transpose (scale steps the tracks that follow it go up).
    pub transpose: i32,
}

/// The workbench's player: a conductor of its own on the game's synth,
/// planning on the desk's frames, made anew for each sound (so a rung or a
/// run of words plays from none), on the stage it is played on. The
/// synth's tempo is kept by whoever plays the game's conductor and this
/// one on it ([`crate::sfx::Sfx`]): the bench's clock only times its notes
/// ([`Conductor::time_by`]).
pub struct Bench {
    conductor: Conductor,
    /// The keyboard's notes' variations' seed.
    seed: u32,
}

impl Bench {
    /// One at `rate` Hz.
    pub fn new(rate: u32) -> Bench {
        Bench {
            conductor: Conductor::planner(rate, &crate::theme::CLASSIC),
            seed: 0x5eed_1234,
        }
    }

    /// The rate it plans at, Hz.
    pub fn rate(&self) -> u32 {
        self.conductor.rate()
    }

    /// `what` from `at` as the built-in `theme` plays it, in `key` (none:
    /// unpitched) on a steady beat at `bpm`, sent to `out` (what the
    /// catalogue writes down: [`SOUNDS`]).
    pub fn play(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        what: What,
        (theme, key, bpm): (&Theme, Option<&Key>, f64),
    ) {
        self.fresh(at, (&Stage::built_in(theme).0, key, bpm));
        play(&mut self.conductor, out, at, what);
    }

    /// The jingle `preview` names on `stage` alone, in `key` on a steady
    /// beat at `bpm`, what it lets through (the sequencer's previews: as
    /// the game plays it, by its landing rule, its lead-ins given room),
    /// the first tick it plays (the one played from, or its earliest
    /// lead-in) heard at `at`.
    pub fn jingle(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        (stage, key, bpm): (&Arc<Stage>, Option<&Key>, f64),
        preview: Preview,
    ) {
        let (place, filter) = (preview.place, preview.filter);
        let first = conductor::preview_first(stage.jingles().at(place), filter, bpm);
        let frames = (first.abs() * 60.0 / bpm * f64::from(self.rate())).round() as u64;
        // The hit (on the clock's downbeat): `first` beats from it on `at`.
        let hit = match first < 0.0 {
            true => at + frames,
            false => at.saturating_sub(frames),
        };
        self.fresh(hit, (stage, key, bpm));
        (self.conductor).play_transposed(out, (hit, preview.transpose), place, filter);
    }

    /// A conductor of its own made anew from `at`: on `stage`, in `key`, on
    /// a steady beat at `bpm` from there.
    fn fresh(&mut self, at: u64, (stage, key, bpm): (&Arc<Stage>, Option<&Key>, f64)) {
        let rate = self.rate();
        let c = &mut self.conductor;
        *c = Conductor::on(rate, Arc::clone(stage));
        c.set_key(key, 0);
        c.time_by(Clock::steady(rate, bpm, at));
    }

    /// `note` struck on each of `patches` (a sound's layers, the Synth
    /// tab's: [`conductor::audition`]) from `at`, held by `held` until it
    /// lets go ([`Bench::up`], at most [`KEY_HOLD`]).
    pub fn down(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        (patches, note): (&[PatchId], f32),
        held: Held,
    ) {
        let hold = (KEY_HOLD * f64::from(self.rate())) as u64;
        self.strike(out, (at, held.tag()), (patches, note), hold);
    }

    /// `note` struck on each of `patches` from `at`, held [`STRIKE`]
    /// seconds (the tab's `enter`: the sound heard once, no key held).
    pub fn tap(&mut self, out: &mut impl Commands, at: u64, (patches, note): (&[PatchId], f32)) {
        let hold = (STRIKE * f64::from(self.rate())) as u64;
        self.strike(out, (at, Tag::NONE), (patches, note), hold);
    }

    /// `note` tapped on `first` from `at`, then on `then` [`BETWEEN`]
    /// seconds later: two heard one after the other to tell them apart (an
    /// instrument and what a theme swaps it for). The second waits tagged
    /// [`tags::COMPARE`], so the slots told again for anything struck
    /// before it sounds call it off ([`Bench::call_off_compare`]) rather
    /// than have it sound on another's patch.
    pub fn compare(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        (first, then): (&[PatchId], &[PatchId]),
        note: f32,
    ) {
        let rate = f64::from(self.rate());
        let (later, hold) = ((BETWEEN * rate) as u64, (STRIKE * rate) as u64);
        self.tap(out, at, (first, note));
        self.strike(out, (at + later, tags::COMPARE), (then, note), hold);
    }

    /// A compare's second note still to come called off (one sounding
    /// sounds on): what is told the slots before a strike asks first.
    pub fn call_off_compare(&mut self, out: &mut impl Commands) {
        out.send(Command::Cancel {
            tag: Some(tags::COMPARE),
        });
    }

    /// `note` on each of `patches` from `at` with `tag`, held `hold`
    /// frames. The notes are written here, not by the conductor's score:
    /// a score plays what a stage plays, these are the bench's own slots
    /// (and the keys want no variation of the score's).
    fn strike(
        &mut self,
        out: &mut impl Commands,
        (at, tag): (u64, Tag),
        (patches, note): (&[PatchId], f32),
        hold: u64,
    ) {
        for &patch in patches {
            out.send(Command::At {
                frame: at,
                tag,
                cue: Cue::Note {
                    patch,
                    note: NoteOn {
                        note,
                        velocity: 0.85,
                        seed: jodel_dsp::xorshift32(&mut self.seed),
                        pan: 0.0,
                        shape: 0.0,
                        glide: None,
                        level: 0.0,
                        line: 0,
                    },
                    length: Some(hold.max(1)),
                },
            });
        }
    }

    /// `held`'s note let go of on `at`, alone (whatever patch it was
    /// pressed on).
    pub fn up(&mut self, out: &mut impl Commands, at: u64, held: Held) {
        self.conductor.score(out).release(at, held.tag());
    }
}

/// The bench's slots in the synth's bank ([`conductor::audition`]) and the
/// patches the synth has in them: an instrument's patches are put in them
/// before it is struck there.
#[derive(Clone, Debug, PartialEq)]
pub struct Audition {
    told: Vec<Patch>,
}

impl Audition {
    /// The slots as the bank is made: each holding `first`
    /// ([`conductor::stage::bank`]).
    pub fn new(first: Patch) -> Audition {
        Audition {
            told: vec![first; conductor::AUDITION],
        }
    }

    /// `patches` in the slots, the first in the first, each told the synth
    /// by `tell` (whether it took it) where it has another there: the
    /// slots they are in. Patches past the slots are not played (and
    /// noted).
    pub fn tell(
        &mut self,
        patches: &[Patch],
        mut tell: impl FnMut(PatchId, Patch) -> bool,
    ) -> Vec<PatchId> {
        if patches.len() > conductor::AUDITION {
            crate::trace::note(format_args!(
                "bench: a sound of {} layers: those past {} are not played",
                patches.len(),
                conductor::AUDITION
            ));
        }
        let mut ids = Vec::new();
        for (k, (has, patch)) in self.told.iter_mut().zip(patches).enumerate() {
            let id = conductor::audition(k);
            if has != patch && tell(id, *patch) {
                *has = *patch;
            }
            ids.push(id);
        }
        ids
    }
}

/// `what` played from `at` on the conductor's frames, sent to `out`; its
/// clock and key as the caller set them, its streak as a song's start.
fn play(c: &mut Conductor, out: &mut impl Commands, at: u64, what: What) {
    let second = f64::from(c.rate());
    let after = |k: u32, gap: f64| at + (f64::from(k) * gap * second) as u64;
    match what {
        What::Event(event) => {
            c.event(out, at, event);
        }
        What::Rung(tier) => {
            let word = Event::Word {
                streak: tier.spec().streak,
                pan: 0.0,
                size: 0.5,
            };
            c.event(out, at, word);
        }
        What::Run => {
            for k in 1..=Tier::ALL[0].spec().streak {
                let pan = if k % 2 == 0 { 0.3 } else { -0.3 };
                let word = Event::Word {
                    streak: k,
                    pan,
                    size: 0.3,
                };
                c.event(out, after(k - 1, RUN_GAP), word);
            }
        }
        What::Payout => c.payout(out, at),
        What::Call(called) => c.announce(out, at, at, called),
        What::CountUp => {
            for k in 0..TICKS {
                let tick = Event::Diploma(Diploma::Tick { k, of: TICKS });
                c.event(out, after(k, TICK_GAP), tick);
            }
        }
    }
}

/// The instruments `what` plays (in A minor at 120 beats a minute, in
/// Classic as built), in the order it first plays them.
fn instruments(what: What) -> Vec<String> {
    let (_, slots) = Stage::built_in(&crate::theme::CLASSIC);
    let mut bench = Bench::new(48_000);
    let mut out: Vec<Command> = Vec::new();
    let key = Key::on(9, true);
    bench.play(
        &mut out,
        0,
        what,
        (&crate::theme::CLASSIC, Some(&key), 120.0),
    );
    let mut names: Vec<String> = Vec::new();
    for command in out {
        if let Command::At {
            cue: Cue::Note { patch, .. },
            ..
        } = command
        {
            let name = (slots.sound(patch).map(|s| &s.instrument))
                .filter(|n| !names.iter().any(|m| m == *n));
            if let Some(name) = name {
                names.push(name.clone());
            }
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfx::conductor::Atom;

    /// Every sound plays at least one instrument, and is named apart from
    /// the others of its group; every group has sounds, in the order the
    /// tab lists them; a rung's layers are its jingles' named tracks.
    #[test]
    fn every_sound_plays_and_is_named_apart() {
        let sounds = &*SOUNDS;
        assert!(sounds.len() > 40, "{}", sounds.len());
        for (i, s) in sounds.iter().enumerate() {
            assert!(!s.instruments.is_empty(), "{}: plays nothing", s.name);
            assert!(
                sounds[i + 1..]
                    .iter()
                    .all(|t| t.group != s.group || t.name != s.name),
                "{} twice",
                s.name
            );
        }
        let mut groups: Vec<Group> = sounds.iter().map(|s| s.group).collect();
        groups.dedup();
        assert_eq!(
            groups,
            [
                Group::Words,
                Group::Rungs,
                Group::Chimes,
                Group::Wins,
                Group::Announcer,
                Group::Diploma,
                Group::Sheet,
                Group::Preparation
            ]
        );
        let top = sounds.iter().find(|s| s.what == What::Rung(Tier::TOP));
        assert!(
            top.is_some_and(|s| s.instruments.iter().any(|i| i == "Singer")),
            "its call"
        );
        assert!(top.is_some_and(|s| s.layers.iter().any(|l| l == "payout")));
        // Each group's sounds together, in the order listed.
        let spans: Vec<Group> = super::groups().map(|(m, _)| m).collect();
        assert_eq!(spans, groups);
        assert!(super::groups().all(|(m, span)| sounds[span].iter().all(|s| s.group == m)));
    }

    /// Every track of every built-in jingle heard alone (the Sequencer
    /// tab's `H`, its "▶ Alone") strikes a note, as the bench plays it: a
    /// lead-in before the hit (the payout's whoosh, a stinger's pickup)
    /// and a track counted from the event too. Left out: a track that
    /// plays only with no key known (a preview always has one), and one
    /// silent on the smallest word (its level by the word's size from
    /// none: a preview is heard at none).
    #[test]
    fn every_built_in_track_heard_alone_strikes_a_note() {
        use crate::jingle::{Track, When};
        const RATE: u32 = 48_000;
        let (stage, _) = Stage::built_in(&crate::theme::CLASSIC);
        let key = Key::on(9, true);
        let mut silent = Vec::new();
        for (place, j) in stage.jingles().jingles.iter().enumerate() {
            for (t, track) in j.tracks().iter().enumerate() {
                let quiet = |n: &crate::jingle::Notes| {
                    n.when != When::Always || n.size_level.is_some_and(|[none, _]| none <= 0.0)
                };
                if matches!(track, Track::Notes(n) if quiet(n)) {
                    continue;
                }
                let mut out: Vec<Command> = Vec::new();
                let preview = Preview {
                    place,
                    filter: Filter {
                        tracks: conductor::TrackMask::only(t),
                        ..Filter::ALL
                    },
                    transpose: 0,
                };
                let at = 4 * RATE as u64;
                Bench::new(RATE).jingle(&mut out, at, (&stage, Some(&key), 120.0), preview);
                let struck = out.iter().any(|c| {
                    matches!(c, Command::At { frame, cue: Cue::Note { .. }, .. } if *frame >= at)
                });
                if !struck {
                    silent.push(format!("{} track {t}", j.name));
                }
            }
        }
        assert!(silent.is_empty(), "silent alone: {silent:?}");
    }

    /// The slots take a sound's patches, the first in the first, each told
    /// the synth once (again only where it changed, or was not taken); a
    /// sound of more layers than slots plays the first ones.
    #[test]
    fn the_slots_are_told_each_patch_once() {
        let p = |a: Atom| {
            crate::themes::swaps::built_in_theme_patch(&crate::theme::CLASSIC, a.name()).unwrap()
        };
        let (pop, chime) = (p(Atom::Pop), p(Atom::Bell));
        let mut slots = Audition::new(pop);
        let mut told = Vec::new();
        let ids = slots.tell(&[pop, chime], |id, p| {
            told.push((id, p));
            true
        });
        assert_eq!(ids, [conductor::audition(0), conductor::audition(1)]);
        assert_eq!(told, [(conductor::audition(1), chime)], "the first had it");
        assert_eq!(
            slots.tell(&[pop, chime], |_, _| panic!("told again")).len(),
            2
        );
        let mut refused = 0;
        slots.tell(&[chime], |_, _| {
            refused += 1;
            false
        });
        slots.tell(&[chime], |_, _| {
            refused += 1;
            true
        });
        assert_eq!(refused, 2, "one not taken is told again");
        let many = vec![pop; conductor::AUDITION + 3];
        assert_eq!(slots.tell(&many, |_, _| true).len(), conductor::AUDITION);
    }

    /// A key of the keyboard holds its note on the tab's patches until it
    /// is let go of, alone: the pointer and a computer key on the very
    /// same pitch are two notes, and the one let go of goes, the other
    /// held on; a layered sound's note is one on each of its layers, let
    /// go of together; the patch told the tab's slot plays (a Halloween
    /// choir there); `enter`'s tap holds no key and ends by itself.
    #[test]
    fn a_key_holds_its_note_until_it_is_let_go_of() {
        use crate::theme::{CLASSIC, HALLOWEEN};
        const RATE: u32 = 48_000;
        let (_, mut synth) = Conductor::new(RATE, &CLASSIC);
        let choir =
            crate::themes::swaps::built_in_theme_patch(&HALLOWEEN, Atom::Bell.name()).unwrap();
        let (one, two) = (conductor::audition(0), conductor::audition(1));
        assert!(synth.set_patch(one, choir) && synth.set_patch(two, choir));
        let mut bench = Bench::new(RATE);
        bench.down(&mut synth, 0, (&[one], 60.0), Held::Pointer);
        bench.down(&mut synth, 0, (&[one], 60.0), Held::Key(4));
        bench.down(&mut synth, 0, (&[one, two], 64.0), Held::Key(7));
        let mut out = vec![0.0f32; 2 * 24_000];
        synth.render_to(&mut out);
        let held = |synth: &jodel_synth::Synth| {
            let mut notes: Vec<f32> = synth.voices().filter(|v| v.held).map(|v| v.note).collect();
            notes.sort_by(f32::total_cmp);
            notes
        };
        assert_eq!(held(&synth), [60.0, 60.0, 64.0, 64.0]);
        assert!(synth.voices().all(|v| v.patch == one || v.patch == two));
        assert_eq!(synth.patch(one), Some(&choir));
        let at = synth.frame();
        bench.up(&mut synth, at, Held::Pointer);
        synth.render_to(&mut out);
        assert_eq!(held(&synth), [60.0, 64.0, 64.0]);
        let at = synth.frame();
        bench.up(&mut synth, at, Held::Key(4));
        synth.render_to(&mut out);
        assert_eq!(held(&synth), [64.0, 64.0]);
        let at = synth.frame();
        bench.up(&mut synth, at, Held::Key(7));
        synth.render_to(&mut out);
        assert!(held(&synth).is_empty(), "{:?}", held(&synth));
        // A tap: held a moment, then let go of by itself.
        let at = synth.frame();
        bench.tap(&mut synth, at, (&[one], 67.0));
        synth.render_to(&mut out[..2 * 4_800]);
        assert_eq!(held(&synth), [67.0]);
        synth.render_to(&mut out);
        assert!(held(&synth).is_empty(), "{:?}", held(&synth));
        assert_eq!(synth.dropped(), 0);
    }

    /// Two compared: the first tapped at once, the second only once the
    /// first's note is let go of, each on its own slot.
    #[test]
    fn two_compared_are_heard_one_after_the_other() {
        use crate::theme::{CLASSIC, HALLOWEEN};
        const RATE: u32 = 48_000;
        let (_, mut synth) = Conductor::new(RATE, &CLASSIC);
        let choir =
            crate::themes::swaps::built_in_theme_patch(&HALLOWEEN, Atom::Bell.name()).unwrap();
        let (one, two) = (conductor::audition(0), conductor::audition(1));
        assert!(synth.set_patch(one, choir) && synth.set_patch(two, choir));
        Bench::new(RATE).compare(&mut synth, 0, (&[one], &[two]), 67.0);
        let sounding = |synth: &jodel_synth::Synth| {
            let mut on: Vec<_> = synth.voices().filter(|v| v.held).map(|v| v.patch).collect();
            on.dedup();
            on
        };
        let frames = |s: f64| 2 * (s * f64::from(RATE)) as usize;
        let mut out = vec![0.0f32; frames(STRIKE / 2.0)];
        synth.render_to(&mut out);
        assert_eq!(sounding(&synth), [one]);
        let mut out = vec![0.0f32; frames(BETWEEN)];
        synth.render_to(&mut out);
        assert_eq!(sounding(&synth), [two]);
        assert_eq!(synth.dropped(), 0);
    }

    /// Two compares in a row: the second, its slots told again before the
    /// first's second note has sounded, calls that note off first, so the
    /// slot it was meant for never plays it on the patch told for the next;
    /// the next's second note sounds alone (its own pitch).
    #[test]
    fn a_compare_s_second_note_is_called_off_by_the_next() {
        use crate::theme::{CLASSIC, HALLOWEEN};
        const RATE: u32 = 48_000;
        let (_, mut synth) = Conductor::new(RATE, &CLASSIC);
        let choir =
            crate::themes::swaps::built_in_theme_patch(&HALLOWEEN, Atom::Bell.name()).unwrap();
        let (one, two) = (conductor::audition(0), conductor::audition(1));
        assert!(synth.set_patch(one, choir) && synth.set_patch(two, choir));
        let mut bench = Bench::new(RATE);
        bench.compare(&mut synth, 0, (&[one], &[two]), 67.0);
        let frames = |s: f64| 2 * (s * f64::from(RATE)) as usize;
        let mut out = vec![0.0f32; frames(0.2)];
        synth.render_to(&mut out);
        // The next compare, as the bench's player asks it: called off,
        // the slots told again, struck.
        bench.call_off_compare(&mut synth);
        assert!(synth.set_patch(two, choir));
        let at = synth.frame();
        bench.compare(&mut synth, at, (&[one], &[two]), 60.0);
        let on_two = |synth: &jodel_synth::Synth| {
            (synth.voices())
                .filter(|v| v.held && v.patch == two)
                .map(|v| v.note)
                .collect::<Vec<f32>>()
        };
        // Past where the first's second note was due, before the next's.
        let mut out = vec![0.0f32; frames(BETWEEN - 0.1)];
        synth.render_to(&mut out);
        assert_eq!(on_two(&synth), Vec::<f32>::new(), "called off");
        let mut out = vec![0.0f32; frames(0.2)];
        synth.render_to(&mut out);
        assert_eq!(on_two(&synth), [60.0], "the next's, alone");
        assert_eq!(synth.dropped(), 0);
    }
}
