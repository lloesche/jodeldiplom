//! The Synth tab's workbench ([`crate::core::synth_tab`]): every sound of
//! the game, listed by its moment ([`SOUNDS`], [`moments`]), each played
//! as the game plays it, by a conductor of the bench's own on the game's
//! synth ([`Bench`]: the game's conductor is never touched): a word's pop,
//! a run of words climbing to the first rung, a rung reached (its stinger,
//! its call and its payout where it has them), the rescue shot, a streak
//! lost, a phrase's chime, the payout and the jackpot alone, the
//! announcer's calls, the diploma's count-up, gems, points, rungs and its
//! sheet's own sounds, and a result of a song's preparation found; and the
//! keys of the tab's keyboard, each note held on its own tag until its key
//! is let go of. Which atoms a sound plays is found by writing it down
//! once ([`Sound::atoms`]): what it sends the synth, its patches named.

use std::ops::Range;
use std::sync::{Arc, LazyLock};

use jodel_rhythm::key::Key;
use jodel_synth::{Command, Commands, Cue, NoteOn, Patch, PatchId, Tag};

use super::conductor::{self, tags, Atom, Called, Clock, Conductor, Diploma, Event, Sheet};
use crate::moment::Book;
use crate::theme::Theme;
use crate::tiers::Tier;

/// A moment of the game, as the tab groups its sounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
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

impl Moment {
    /// Its name, as the tab heads its sounds.
    pub fn name(self) -> &'static str {
        match self {
            Moment::Words => "Words",
            Moment::Rungs => "Rungs",
            Moment::Chimes => "Chimes",
            Moment::Wins => "Wins",
            Moment::Announcer => "Announcer",
            Moment::Diploma => "Diploma",
            Moment::Sheet => "Diploma sheet",
            Moment::Preparation => "Getting ready",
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
    /// Its moment.
    pub moment: Moment,
    /// Its name.
    pub name: String,
    /// What it is to the conductor.
    pub what: What,
    /// The tier whose layers it plays, if a tier's row decides them.
    pub tier: Option<Tier>,
    /// The layers that tier switches on for it, by name.
    pub layers: Vec<&'static str>,
    /// The atoms it plays, in the order it first plays them.
    pub atoms: Vec<Atom>,
}

/// Every sound, by moment.
pub static SOUNDS: LazyLock<Vec<Sound>> = LazyLock::new(catalogue);

/// Each moment with its sounds' places in [`SOUNDS`], in their order.
pub fn moments() -> impl Iterator<Item = (Moment, Range<usize>)> {
    let sounds = &*SOUNDS;
    let mut from = 0;
    std::iter::from_fn(move || {
        let moment = sounds.get(from)?.moment;
        let to = (sounds[from..].iter())
            .position(|s| s.moment != moment)
            .map_or(sounds.len(), |n| from + n);
        let span = from..to;
        from = to;
        Some((moment, span))
    })
}

/// The sounds with their atoms, written down by a conductor of their own.
fn catalogue() -> Vec<Sound> {
    let mut sounds = Vec::new();
    let mut add = |moment, name: String, what, tier: Option<Tier>, layers| {
        sounds.push(Sound {
            moment,
            name,
            what,
            tier,
            layers,
            atoms: atoms(what),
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
        Moment::Words,
        "A word".into(),
        word(1, 0.3),
        None,
        Vec::new(),
    );
    add(
        Moment::Words,
        "A word held long".into(),
        word(3, 1.0),
        None,
        Vec::new(),
    );
    add(
        Moment::Words,
        "A run to the first rung".into(),
        What::Run,
        Some(Tier::ALL[0]),
        streak_layers(Tier::ALL[0]),
    );
    add(
        Moment::Words,
        "The rescue shot".into(),
        What::Event(Event::Zap { pan: 0.0 }),
        None,
        Vec::new(),
    );
    for tier in [Tier::ALL[0], Tier::TOP] {
        add(
            Moment::Words,
            format!("Streak lost from {}", tier.name()),
            What::Event(Event::Lost(tier)),
            Some(tier),
            streak_layers(tier),
        );
    }
    for tier in Tier::ALL {
        let name = format!("{} ×{}", tier.name(), tier.multiplier());
        add(
            Moment::Rungs,
            name,
            What::Rung(tier),
            Some(tier),
            streak_layers(tier),
        );
    }
    for tier in Tier::ALL {
        add(
            Moment::Chimes,
            tier.name().into(),
            What::Event(Event::Phrase(tier)),
            Some(tier),
            chime_layers(tier),
        );
    }
    add(
        Moment::Wins,
        "The payout".into(),
        What::Payout,
        None,
        Vec::new(),
    );
    add(
        Moment::Wins,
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
            add(
                Moment::Announcer,
                name,
                What::Call(called),
                None,
                Vec::new(),
            );
        }
    }
    add(
        Moment::Diploma,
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
            Moment::Diploma,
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
            Moment::Diploma,
            format!("Points: {name}"),
            diploma(Diploma::Points(tier)),
            tier,
            layers,
        );
    }
    for tier in Tier::ALL {
        add(
            Moment::Diploma,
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
            Moment::Sheet,
            sheet.title().into(),
            diploma(sound),
            None,
            Vec::new(),
        );
    }
    add(
        Moment::Preparation,
        "A result found".into(),
        What::Event(Event::Found { step: 0 }),
        None,
        Vec::new(),
    );
    sounds
}

/// The layers a tier's rung plays, by name: the named tracks playing at
/// it of the moments of the streak.
fn streak_layers(tier: Tier) -> Vec<&'static str> {
    layers(conductor::STREAK_MOMENTS, tier)
}

/// The layers a tier's chime plays, by name.
fn chime_layers(tier: Tier) -> Vec<&'static str> {
    layers(&["chime", "phrase"], tier)
}

/// The layers of `moments` (Classic's) playing at `tier`.
fn layers(moments: &[&str], tier: Tier) -> Vec<&'static str> {
    crate::moment::book(crate::theme::CLASSIC.place()).layers_at(moments, Some(tier))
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

/// The workbench's player: a conductor of its own on the game's synth,
/// planning on the desk's frames, made anew for each sound (so a rung or a
/// run of words plays from none), on the patches of the theme it is
/// played in. The synth's tempo is kept by whoever plays the game's
/// conductor and this one on it ([`crate::sfx::Sfx`]): the bench's clock
/// only times its notes ([`Conductor::time_by`]).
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

    /// `what` from `at` in `theme`'s patches, in `key` (none: unpitched)
    /// on a steady beat at `bpm`, sent to `out`.
    pub fn play(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        what: What,
        (theme, key, bpm): (&Theme, Option<&Key>, f64),
    ) {
        self.fresh(at, (theme, key, bpm));
        play(&mut self.conductor, out, at, what);
    }

    /// The same, the moments played as `book` has them (the theme's as the
    /// user keeps them).
    pub fn play_in(
        &mut self,
        out: &mut impl Commands,
        (at, what): (u64, What),
        (theme, key, bpm): (&Theme, Option<&Key>, f64),
        book: &Arc<Book>,
    ) {
        self.fresh(at, (theme, key, bpm));
        self.conductor.set_book(book);
        play(&mut self.conductor, out, at, what);
    }

    /// The moment at `place` of `book` alone from `at`, at `tier`, in
    /// `theme`'s patches, in `key` on a steady beat at `bpm` (the
    /// sequencer's Play: as the game plays it, by its landing rule).
    pub fn moment(
        &mut self,
        out: &mut impl Commands,
        at: u64,
        (theme, key, bpm): (&Theme, Option<&Key>, f64),
        (book, place, tier): (&Arc<Book>, usize, Option<Tier>),
    ) {
        self.fresh(at, (theme, key, bpm));
        self.conductor.set_book(book);
        self.conductor.play_moment(out, at, place, tier);
    }

    /// A conductor of its own made anew from `at`: in `theme`, `key`, on a
    /// steady beat at `bpm`.
    fn fresh(&mut self, at: u64, (theme, key, bpm): (&Theme, Option<&Key>, f64)) {
        let rate = self.rate();
        let c = &mut self.conductor;
        *c = Conductor::planner(rate, theme);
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

    /// `note` on each of `patches` from `at` with `tag`, held `hold`
    /// frames. The notes are written here, not by the conductor's score:
    /// a score plays atoms in a theme, these are slots of the bank that
    /// are no atom's (and the keys want no variation of the score's).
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
/// patches the synth has in them: a sound's patches are put in them before
/// it is struck there.
#[derive(Clone, Debug, PartialEq)]
pub struct Audition {
    told: Vec<Patch>,
}

impl Audition {
    /// The slots as the bank is made: each holding `first`
    /// ([`conductor::bank`]).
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

/// The atoms `what` plays (in A minor at 120 beats a minute), in the order
/// it first plays them.
fn atoms(what: What) -> Vec<Atom> {
    let mut bench = Bench::new(48_000);
    let mut out: Vec<Command> = Vec::new();
    let key = Key::on(9, true);
    bench.play(
        &mut out,
        0,
        what,
        (&crate::theme::CLASSIC, Some(&key), 120.0),
    );
    let mut atoms = Vec::new();
    for command in out {
        if let Command::At {
            cue: Cue::Note { patch, .. },
            ..
        } = command
        {
            if let Some((_, a)) = conductor::of(patch).filter(|(_, a)| !atoms.contains(a)) {
                atoms.push(a);
            }
        }
    }
    atoms
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every sound plays at least one atom, and is named apart from the
    /// others of its moment; every moment has sounds, in the order the
    /// tab lists them.
    #[test]
    fn every_sound_plays_and_is_named_apart() {
        let sounds = &*SOUNDS;
        assert!(sounds.len() > 40, "{}", sounds.len());
        for (i, s) in sounds.iter().enumerate() {
            assert!(!s.atoms.is_empty(), "{}: plays nothing", s.name);
            assert!(
                sounds[i + 1..]
                    .iter()
                    .all(|t| t.moment != s.moment || t.name != s.name),
                "{} twice",
                s.name
            );
        }
        let mut moments: Vec<Moment> = sounds.iter().map(|s| s.moment).collect();
        moments.dedup();
        assert_eq!(
            moments,
            [
                Moment::Words,
                Moment::Rungs,
                Moment::Chimes,
                Moment::Wins,
                Moment::Announcer,
                Moment::Diploma,
                Moment::Sheet,
                Moment::Preparation
            ]
        );
        let top = sounds.iter().find(|s| s.what == What::Rung(Tier::TOP));
        assert!(
            top.is_some_and(|s| s.atoms.contains(&Atom::Singer)),
            "its call"
        );
        // Each moment's sounds together, in the order listed.
        let spans: Vec<Moment> = super::moments().map(|(m, _)| m).collect();
        assert_eq!(spans, moments);
        assert!(super::moments().all(|(m, span)| sounds[span].iter().all(|s| s.moment == m)));
    }

    /// The slots take a sound's patches, the first in the first, each told
    /// the synth once (again only where it changed, or was not taken); a
    /// sound of more layers than slots plays the first ones.
    #[test]
    fn the_slots_are_told_each_patch_once() {
        use crate::theme::CLASSIC;
        let (pop, chime) = (CLASSIC.patch(Atom::Pop), CLASSIC.patch(Atom::Chime));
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
        let choir = HALLOWEEN.patch(Atom::Choir);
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
}
