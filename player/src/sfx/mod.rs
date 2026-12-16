//! The karaoke game's sound effects, played through the desk's effects
//! input on its Effects strip ([`jodel_output::mixer::Effects`]), all of
//! them live by our synth ([`conductor`]): the game's own in the song's
//! tempo and key, each on the frame of the song where its moment is seen
//! ([`happenings`]); the result screen's after it ([`reveal`]).
//!
//! The conductor is made for the device's rate (here, off the mixer
//! thread) and its synth handed to the effects input
//! ([`jodel_output::mixer::Effects::live`]), heard there at the level its
//! own bus sets ([`conductor::LEVEL`]), each sound taking its own level as
//! it starts from the sung song's loudness as the karaoke plays it, where
//! the song is heard then, never over that bus level
//! ([`conductor::calibration`]; the result after it and a preparation's
//! sound, the song's as a whole); each frame drawn
//! it is told the music clock (the song's beat grid about where it is
//! heard, and the next sung lines, [`conductor::Clock`]) and, as a song
//! comes, its key (the analysis's, shifted as the song is heard). A
//! moment's time is the singing's own (the song as heard less how late
//! the voice comes: [`crate::core::lag`]), so it is seen when the song as
//! heard is that much later: its event is planned on that frame of the
//! playing head's output ([`crate::core::Playing::frame_at`]), and the
//! desk puts it on the synth's frames as it mixes. One with no frame to time it by yet (no
//! position told since a seek or a jump) waits here until there is, or it
//! is too late. A moment for now (the streak lost, a phrase's tier) is
//! planned on the frame of the song the desk mixes next, or with none (the
//! song over: its last phrase's tier is decided then, as the next track
//! comes) on the desk's own frames, by a clock of no grid (at once). The
//! stream going back (a seek, the song sung again), the song's anchor
//! forgotten (a jump takes back frames and gives their numbers to other
//! music), the song paused or left call off what is planned and not heard
//! yet, and let go of what is held.
//!
//! With the Effects strip down (−∞ or muted) nothing is played.
//!
//! The synth's bank is a slot a sound, an instrument's layer
//! ([`conductor::Slots`]): what
//! the theme in force (the settings') plays is made ready for the game's
//! conductor ([`conductor::Stage`]: the jingle each event plays, the slots
//! its instruments are on, swaps and all) whenever the theme, the stored
//! jingles or the libraries change, so another theme is in force from the
//! next frame, mid-song too, and what sounds or is cued rings on as it
//! started: one owner keeps the slots and every stage on them
//! ([conductor::stage::Stages]), a new instrument in an empty slot. The Synth tab's keys are
//! played at once on the desk's frames by a player of the bench's own on
//! the same synth ([`Sfx::bench`], [`bench::Bench`]), on slots of the
//! bank of the bench's own ([`bench::Audition`]) told the patches of the
//! instrument each key or tap names as it plays them, and again as the
//! instrument the keys hold is edited; a jingle previewed (the
//! sequencer's) is made ready by the same owner, alone. The
//! patches as the state's book has them (edited, kept, or built in:
//! [`crate::core::book`]) are what the slots are told; an edit after is
//! told it as it plays, the patch changed alone (with nothing edited or
//! kept, nothing is). The synth's tempo is kept here, for both
//! ([`conductor::Tempo`]): the bench's sound plays at its tempo, the
//! song's own again on the game's next clock.
//!
//! The two planners share the one synth's tags and voices (a cancel of
//! all, a streak lost, a mono patch's lines): they are kept apart by the
//! screens, not by the synth. The game sounds in Karaoke mode alone
//! ([`crate::core::karaoke::in_mode`]) and the Synth tab is on the main
//! screen, so the two meet only as one hands over to the other (a sound
//! of the tab still ringing out as the mode starts). A use that plays
//! both at once needs a lane of its own in the tags first.
//!
//! A song's result revealed after it ([`reveal`]) sounds its beats at once,
//! each on the frame that reaches it, its paper and its music alike,
//! planned on the desk's own frames (the song is over then and its output
//! closed: the desk's device plays all along, so they sound all the same).
//! The game's live sounds go with its bubbles: with the notes hidden none
//! plays; the diploma shows all the same (the game scored the song), and
//! sounds.
//!
//! A result of a song's preparation found ([`crate::core::prep`]) sounds a
//! soft pluck at once on the desk's frames ([`Sfx::found`]), only while no
//! music plays and the window has the focus: with a track playing, a
//! preview on, or the player behind another window, none; one a frame
//! at most, and only for a result just found (a window that was not drawn
//! for a while plays none of what it missed).

pub mod bench;
pub mod conductor;
pub mod happenings;
pub mod reveal;

use std::borrow::Cow;
use std::sync::Arc;

use jodel_output::mixer::{Effects, Fader, LiveCommands, Timebase};
use jodel_playback::PlayState;
use jodel_synth::{Patch, PatchId};

pub use happenings::{Cued, Frame, Happenings};

use crate::core::desk::StripKind;
use crate::core::{Bench, HeadFrame, State, Struck};
use conductor::{Clock, Conductor, Event, Made, Stages};

// The queue to the desk's synth takes a frame's worth of the most an
// event sends, several times over (a ripple of pops, a rung and a phrase
// on one frame).
const _: () = assert!(jodel_output::mixer::LIVE_COMMANDS >= 8 * conductor::MOST_COMMANDS);

/// The desk as the effects play on it.
pub struct Desk<'a> {
    /// Its effects input.
    pub effects: &'a Effects,
    /// The engine's heads' input faders, by head id: the frames a moment
    /// is planned on are its head's.
    pub heads: [&'a Fader; 2],
    /// The mixer's clock (its rate 0: the device closed).
    pub timebase: Timebase,
}

/// The most events with a time kept waiting for a position of the song to
/// time them by.
const PENDING: usize = 64;

/// How long after a result of a song's preparation is found it may still
/// sound, ms (a frame comes within this while the window is drawn).
const FOUND_FRESH_MS: u64 = 1_000;

/// What the conductor was told of the song: which it is, its key as the
/// analysis found it and how far it is shifted, and whether its grid was
/// known (with none: no key and the free clock, so nothing of the song
/// before is played on).
#[derive(Clone, Debug, PartialEq)]
struct Told {
    song: Option<std::path::PathBuf>,
    key: Option<jodel_rhythm::key::Key>,
    shift: i8,
    grid: bool,
}

/// The game's sounds followed frame by frame.
#[derive(Default)]
pub struct Sfx {
    happenings: Happenings,
    /// The conductor at the device's rate, its synth on the desk.
    conductor: Option<Conductor>,
    /// The Synth tab's player on the same synth.
    bench: Option<bench::Bench>,
    /// The instruments' slots in the synth's bank and the stages playing
    /// on them (the game's, the sequencer's preview).
    stages: Stages,
    /// What each slot was told (none: nothing yet), and what that was made
    /// of: the instruments' book's revision and the slots' (none: not all
    /// told yet).
    told: Vec<Option<Patch>>,
    told_of: Option<(u64, u64)>,
    /// The bench's slots in the synth, and the patches it has in them.
    audition: Option<bench::Audition>,
    /// The keys of the bench held, and the sound they hold (its patches
    /// told the slots again as it is edited).
    held: Vec<bench::Held>,
    held_instrument: Option<String>,
    tempo: conductor::Tempo,
    /// Whether it planned on a song's frames since it was last called off,
    /// and what it was told of the song.
    on_song: bool,
    told_song: Option<Told>,
    /// The song's anchors forgotten as last seen
    /// ([`crate::core::Playing::anchors_forgotten`]).
    anchors: u64,
    /// Events with a time (the singing's) and no frame of the song's to
    /// time them by yet (no position told since a seek or a jump).
    pending: Vec<(Event, f64)>,
    /// The result's reveal as last heard.
    reveal: reveal::RevealSounds,
    /// The preparation's results found as last seen
    /// ([`crate::core::prep::Prep::found`]); none before the first frame.
    found: Option<u64>,
}

impl Sfx {
    /// A frame drawn: the conductor for the device's rate, then the game's
    /// new moments played on `desk`, then the result's reveal's (after what
    /// the moments call off, so it never calls them off).
    pub fn frame(&mut self, state: &State, desk: Desk<'_>) {
        self.in_theme(state);
        self.conductor_at(&desk, state);
        self.patches(state, &desk);
        self.happenings(state, &desk);
        self.reveal(state, &desk);
        self.found(state, &desk);
    }

    /// A result of a song's preparation found since the last frame: its
    /// sound on `desk`, at once, while no music plays (no track playing,
    /// no preview) and the window has the focus, the result just found and
    /// the Effects strip up.
    fn found(&mut self, state: &State, desk: &Desk<'_>) {
        let prep = &state.prep;
        let Some(seen) = self.found.replace(prep.found) else {
            return;
        };
        let music =
            state.playing.state == PlayState::Playing || crate::core::preview::active(state);
        let fresh =
            (prep.found_at).is_some_and(|at| state.now_ms.saturating_sub(at) <= FOUND_FRESH_MS);
        if prep.found == seen
            || music
            || !fresh
            || !state.focused
            || state.desk.setting(StripKind::Effects).gain() == 0.0
        {
            return;
        }
        let step = (prep.songs())
            .filter_map(|(_, s)| s.found.as_ref())
            .max_by_key(|(_, at)| *at)
            .map_or(0, |(found, _)| found.step());
        self.level_at(state, None);
        self.on_desk(desk, Event::Found { step });
    }

    /// The conductor at the device's rate, its synth sent to the desk, made
    /// again when the device opens at another (none at a rate the synth
    /// takes not: silent there), its slots holding the instruments as the
    /// book has them, and the bench's player on it. Another theme in force
    /// is not a new synth: the conductor plays its stage ([`Sfx::in_theme`]),
    /// so what sounds rings on and nothing planned is lost.
    fn conductor_at(&mut self, desk: &Desk<'_>, state: &State) {
        let rate = desk.timebase.rate;
        let at = self.conductor.as_ref().map(Conductor::rate);
        let takes = (jodel_synth::dsp::Rate::MIN..=jodel_synth::dsp::Rate::MAX).contains(&rate);
        let Some(stage) = self.stages.game_stage().cloned() else {
            return;
        };
        if rate == 0 || at == Some(rate) || !takes {
            return;
        }
        let book = &state.instruments;
        let idle = conductor::idle();
        let slots = self.stages.slots();
        let bank = conductor::stage::bank(slots, |s| book.sound_patch(s), idle);
        self.told = (0..conductor::stage::SLOTS)
            .map(|k| {
                slots
                    .sound(PatchId::nth(k))
                    .and_then(|s| book.sound_patch(s))
            })
            .collect();
        self.told_of = Some((book.revision(), slots.revision()));
        self.audition = Some(bench::Audition::new(idle));
        self.held.clear();
        self.held_instrument = None;
        desk.effects.live(Conductor::synth(rate, bank));
        self.conductor = Some(Conductor::on(rate, stage));
        self.bench = Some(bench::Bench::new(rate));
        self.tempo = conductor::Tempo::default();
        self.on_song = false;
        self.told_song = None;
    }

    /// What the game plays in the theme in force made ready (again where
    /// the theme, the stored jingles or the libraries changed: its
    /// instruments in slots no stage still rings on, [Stages::game]), and
    /// the game's conductor playing it.
    fn in_theme(&mut self, state: &State) {
        // A game theme is built in: the catalog always has it.
        let Some(theme) = state.catalog.theme(state.theme().name) else {
            return;
        };
        let layers = |n: &str| state.instruments.stored_labels(n);
        let made = Made {
            theme,
            catalog: &state.catalog,
            layers: &layers,
        };
        let jingles = &state.jingles;
        let revisions = (
            jingles.stored_revision(),
            state.instruments.stored_revision(),
        );
        let stage = (self.stages).game(made, (revisions.0, revisions.1, || jingles.set_of(None)));
        if let Some(c) = self.conductor.as_mut() {
            c.set_stage(stage);
        }
    }

    /// The instruments' slots told their patches as the book has them,
    /// once the book or the slots changed, where they are not what the
    /// synth has (one not taken, a full queue, on the next frame).
    fn patches(&mut self, state: &State, desk: &Desk<'_>) {
        if self.conductor.is_none() {
            return;
        }
        let book = &state.instruments;
        let slots = self.stages.slots();
        let now = (book.revision(), slots.revision());
        if self.told_of == Some(now) {
            return;
        }
        let mut out = desk.effects.commands(None);
        let patch = |id: PatchId| book.sound_patch(slots.sound(id)?);
        let all = tell_patches(&mut self.told, patch, |id, p| out.patch(id, p));
        // The instrument the keys hold, as edited: heard as it is edited.
        if let (Some(instrument), Some(slots)) = (&self.held_instrument, self.audition.as_mut()) {
            slots.tell(&struck(state, instrument), |id, p| out.patch(id, p));
        }
        self.told_of = all.then_some(now);
    }

    /// The bench ready on the desk's frames: the conductor and the synth
    /// made, in the theme in force, the patches as the book has them told
    /// it; with its slots, where its commands go and the frame they start
    /// on.
    fn on_bench<'a>(&'a mut self, state: &State, desk: &'a Desk<'_>) -> Option<OnBench<'a>> {
        self.in_theme(state);
        self.conductor_at(desk, state);
        self.patches(state, desk);
        Some(OnBench {
            bench: self.bench.as_mut()?,
            slots: self.audition.as_mut()?,
            tempo: &mut self.tempo,
            out: desk.effects.commands(None),
            at: desk.timebase.frame,
        })
    }

    /// What a tab asks the bench to play now, on the desk's frames: a key
    /// of the Synth tab's keyboard pressed on a sound (its patches told the
    /// bench's slots first) or let go of; a sound tapped (not over the one
    /// the keys hold: its notes keep its patches).
    pub fn bench(&mut self, state: &State, desk: Desk<'_>, ask: Bench) {
        let holding = self.held_instrument.clone();
        let Some(mut on) = self.on_bench(state, &desk) else {
            return;
        };
        match ask {
            Bench::Down {
                instrument,
                note,
                held,
            } => {
                on.strike(
                    state,
                    &Struck::Instrument(instrument.clone()),
                    note,
                    Some(held),
                );
                drop(on);
                if !self.held.contains(&held) {
                    self.held.push(held);
                }
                self.held_instrument = Some(instrument);
            }
            Bench::Tap { what, note } => {
                if holding.is_none_or(|h| what == Struck::Instrument(h)) {
                    on.strike(state, &what, note, None);
                }
            }
            Bench::Compare { first, then, note } => {
                if holding.is_none() {
                    on.compare(state, (&first, &then), note);
                }
            }
            Bench::Up { held } => {
                on.bench.up(&mut on.out, on.at, held);
                drop(on);
                self.held.retain(|h| *h != held);
                if self.held.is_empty() {
                    self.held_instrument = None;
                }
            }
        }
    }

    /// What the sequencer asks played now, on the desk's frames, by the
    /// bench's player: a jingle as edited, in a theme, what its preview
    /// lets through (the synth told its tempo, the slots its instruments'
    /// patches).
    pub fn hear(
        &mut self,
        state: &State,
        desk: Desk<'_>,
        ask: crate::core::sequencer::preview::Hear,
    ) {
        let crate::core::sequencer::preview::Hear {
            jingle,
            theme,
            filter,
            transpose,
            key,
            bpm,
        } = ask;
        let Some(theme) = state.catalog.theme(&theme) else {
            return;
        };
        let jingles = Arc::new(state.jingles.set_of(Some(&jingle)));
        let Some(place) = jingles.find(&jingle) else {
            return;
        };
        let layers = |n: &str| state.instruments.stored_labels(n);
        let made = Made {
            theme,
            catalog: &state.catalog,
            layers: &layers,
        };
        let stage = self.stages.preview(made, jingles, place);
        let Some(mut on) = self.on_bench(state, &desk) else {
            return;
        };
        on.tempo.tell(&mut on.out, bpm);
        let preview = bench::Preview {
            place,
            filter,
            transpose,
        };
        (on.bench).jingle(&mut on.out, on.at, (&stage, Some(&key), bpm), preview);
    }
    /// The level the sounds take that start at `heard` seconds into the
    /// sung song (none: the song as a whole, its result after it), set on
    /// the conductor ([`conductor::calibration`]): its course there, as
    /// measured when the song was prepared; at the floor while it is not
    /// read in yet (too quiet is never a problem). With no song sung the
    /// last one's stays (a preparation's sound after it).
    fn level_at(&mut self, state: &State, heard: Option<f64>) {
        let Some(song) = state.karaoke.singing.song() else {
            return;
        };
        let level = match (state.karaoke.loudness.get(song), heard) {
            (None, _) => conductor::calibration::FLOOR,
            (Some(course), Some(t)) => course.at(t),
            (Some(course), None) => course.whole(),
        };
        if let Some(c) = self.conductor.as_mut() {
            c.set_level(level);
        }
    }
    /// The conductor, and where its commands go: on the frames of `fader`'s
    /// output, or with none the desk's.
    fn conduct<'a>(
        &'a mut self,
        desk: &'a Desk<'_>,
        fader: Option<&'a Fader>,
    ) -> Option<(&'a mut Conductor, LiveCommands<'a>)> {
        let c = self.conductor.as_mut()?;
        Some((c, desk.effects.commands(fader)))
    }

    /// `event` now, on the desk's frames (and their clock, of no grid).
    fn on_desk(&mut self, desk: &Desk<'_>, event: Event) {
        let at = desk.timebase.frame;
        if let Some(c) = self.conductor.as_mut() {
            let mut out = desk.effects.commands(None);
            self.tempo.time(c, &mut out, Clock::free(c.rate()));
            c.event(&mut out, at, event);
        }
    }

    /// What is planned on the song's frames called off (they are of
    /// another place now, or the song is left or halted).
    fn call_off(&mut self, desk: &Desk<'_>) {
        if !self.on_song {
            return;
        }
        self.on_song = false;
        self.pending.clear();
        let at = desk.timebase.frame;
        if let Some((c, mut out)) = self.conduct(desk, None) {
            c.cancel(&mut out, at);
        }
    }

    /// The game's new moments played on `desk`.
    fn happenings(&mut self, state: &State, desk: &Desk<'_>) {
        let karaoke = &state.karaoke;
        // The song the singing is of, whatever plays now: its last
        // phrase's tier is decided as the next track comes.
        let sung = karaoke.singing.song().is_some() && !karaoke.singing.notes.lines.is_empty();
        // What is planned on the song's frames is called off when the game
        // is left (off, the mode left, nothing to sing, or its bubbles not
        // shown: the notes hidden), the song moved (a seek or a jump: its
        // anchor forgotten, its frames of another place now), halted
        // (paused or stopped, by hand or at its end), or its singing went
        // back (sought back, sung again), or is scrubbed (its frames are
        // not the song's at its speed then: nothing is planned on them).
        let shown = state.show().sounds;
        let left = !(sung && crate::core::karaoke::in_mode(state) && shown);
        if left {
            self.happenings.reset();
            self.call_off(desk);
            return;
        }
        let moved = state.playing.anchors_forgotten != self.anchors;
        self.anchors = state.playing.anchors_forgotten;
        let halted = state.playing.state != PlayState::Playing || state.playing.scrubbing;
        let clock = karaoke.sung_clock(state.heard());
        let frame = self.happenings.frame(&karaoke.singing, clock);
        if moved || halted || frame.sought {
            self.call_off(desk);
        }
        // Off, or scrubbed: what the moments passed over (either way) would
        // sound is not sounded.
        if state.desk.setting(StripKind::Effects).gain() == 0.0 || state.playing.scrubbing {
            self.pending.clear();
            return;
        }
        // The song's clock while it plays (not while a result shows: the
        // conductor is on the desk's frames then).
        let playing = state.playing.state == PlayState::Playing
            && !state.playing.scrubbing
            && !self.reveal.showing();
        let now = if playing {
            self.song_clock(state, desk)
        } else {
            None
        };
        let waited = std::mem::take(&mut self.pending);
        let waited = waited.into_iter().map(|(event, at)| Cued {
            event,
            at: Some(at),
        });
        for Cued { event, at } in waited.chain(frame.cues) {
            if at.is_some_and(|at| at < clock - happenings::STALE) {
                continue;
            }
            // Heard that much later than the singing's time; for now, on
            // the frame the desk mixes next.
            let on = match at {
                Some(at) => state.playing.frame_at(at + karaoke.sung_late()),
                None => now,
            };
            match (
                on.and_then(|f| Some((*desk.heads.get(f.head)?, f.frame))),
                at,
            ) {
                (Some((fader, f)), _) => {
                    self.on_song = true;
                    // Its level where the song is heard as it starts.
                    let heard = at.map_or_else(|| state.heard(), |at| at + karaoke.sung_late());
                    self.level_at(state, Some(heard));
                    if let Some((c, mut out)) = self.conduct(desk, Some(fader)) {
                        c.event(&mut out, f, event);
                    }
                }
                (None, None) => {
                    self.level_at(state, None);
                    self.on_desk(desk, event);
                }
                (None, Some(at)) if self.pending.len() < PENDING => self.pending.push((event, at)),
                (None, Some(_)) => {}
            }
        }
    }

    /// The music clock where the song is heard now told the conductor (and
    /// its key as a song comes; with no grid known for it yet, no key and
    /// the free clock, once): the frame of the playing head the desk mixes
    /// next, if there is one to time it by.
    fn song_clock(&mut self, state: &State, desk: &Desk<'_>) -> Option<HeadFrame> {
        let analysis = crate::core::karaoke::rhythm_of(state).map(|r| &*r.analysis);
        let told = Told {
            song: state
                .karaoke
                .singing
                .song()
                .map(std::path::Path::to_path_buf),
            key: analysis.and_then(|a| a.key),
            shift: state.playing.key,
            grid: analysis.is_some(),
        };
        if self.told_song.as_ref() != Some(&told) {
            if let Some(c) = self.conductor.as_mut() {
                c.set_key(told.key.as_ref(), told.shift);
                if !told.grid {
                    let mut out = desk.effects.commands(None);
                    self.tempo.time(c, &mut out, Clock::free(c.rate()));
                }
            }
            self.told_song = Some(told);
        }
        let a = analysis?;
        let t = state.heard();
        let heard = state.playing.frame_at(t)?;
        let speed = state.playing.speed?;
        let fader = *desk.heads.get(heard.head)?;
        let late = state.karaoke.sung_late();
        let mut lines = [None; Clock::LINES];
        let sung = (state.karaoke.singing.notes.lines.iter())
            .filter_map(|l| Some((l.notes.first()?.start, l.notes.last()?.end)))
            .filter(|&(_, end)| end + late > t)
            .filter_map(|(start, end)| {
                let frame = |s: f64| Some(state.playing.frame_at(s + late)?.frame);
                Some((frame(start.max(0.0))?, frame(end)?))
            });
        for (slot, line) in lines.iter_mut().zip(sung) {
            *slot = Some(line);
        }
        let clock = Clock::from_analysis(a, t, heard.frame, speed, lines);
        if let Some(c) = self.conductor.as_mut() {
            let mut out = desk.effects.commands(Some(fader));
            self.tempo.time(c, &mut out, clock);
        }
        // The desk mixes ahead of what is heard by its device's buffer.
        let ahead = desk.timebase.frame.saturating_sub(desk.timebase.heard);
        Some(HeadFrame {
            frame: heard.frame + ahead,
            ..heard
        })
    }

    /// The result's reveal's sounds of this frame played on `desk`, on the
    /// desk's frames (on a clock of their own: every hit as the reveal
    /// draws it).
    fn reveal(&mut self, state: &State, desk: &Desk<'_>) {
        let now = crate::core::karaoke::result_now(state).map(|(s, t)| (&**s, t));
        let heard = self.reveal.frame(now);
        if state.desk.setting(StripKind::Effects).gain() == 0.0 {
            return;
        }
        self.level_at(state, None);
        for d in heard {
            self.on_desk(desk, Event::Diploma(d));
        }
    }
}

/// The patches the instrument `name` strikes as the state's book has them
/// (each layer's, as edited; none for one there is none of).
fn struck(state: &State, name: &str) -> Vec<Patch> {
    (state.instruments.get(name)).map_or_else(Vec::new, |i| i.patches().collect())
}

/// The bench ready on the desk's frames ([`Sfx::on_bench`]).
struct OnBench<'a> {
    bench: &'a mut bench::Bench,
    slots: &'a mut bench::Audition,
    tempo: &'a mut conductor::Tempo,
    out: LiveCommands<'a>,
    at: u64,
}

/// The patches `what` strikes, as the book has them (patches given:
/// those, borrowed).
fn patches_of<'a>(state: &State, what: &'a Struck) -> Cow<'a, [Patch]> {
    match what {
        Struck::Instrument(name) => Cow::Owned(struck(state, name)),
        Struck::Patches(patches) => Cow::Borrowed(patches),
    }
}

impl OnBench<'_> {
    /// `patches` put in the slots, told the synth where it has another
    /// there: the slots they are in. A compare's second note still to come
    /// is called off first, so it never sounds on a patch told for another
    /// ([`bench::Bench::call_off_compare`]).
    fn tell(&mut self, patches: &[Patch]) -> Vec<PatchId> {
        let out = &mut self.out;
        self.bench.call_off_compare(out);
        self.slots.tell(patches, |id, p| out.patch(id, p))
    }

    /// `what` put in the slots and `note` struck on them: held by `held`
    /// until it lets go, or (none) tapped, held a moment.
    fn strike(&mut self, state: &State, what: &Struck, note: f32, held: Option<bench::Held>) {
        let ids = self.tell(&patches_of(state, what));
        let out = &mut self.out;
        match held {
            Some(held) => self.bench.down(out, self.at, (&ids, note), held),
            None => self.bench.tap(out, self.at, (&ids, note)),
        }
    }

    /// `note` tapped on `first`, then on `then` a moment later
    /// ([`bench::Bench::compare`]): both put in the slots at once, each in
    /// its own (the second told later would take the first's slots before
    /// its note is heard).
    fn compare(&mut self, state: &State, (first, then): (&Struck, &Struck), note: f32) {
        let first = patches_of(state, first);
        let both: Vec<Patch> = first
            .iter()
            .chain(patches_of(state, then).iter())
            .copied()
            .collect();
        let ids = self.tell(&both);
        let (a, b) = ids.split_at(first.len().min(ids.len()));
        self.bench.compare(&mut self.out, self.at, (a, b), note);
    }
}

/// Each slot's patch as `patch` has it (none: it holds no instrument,
/// nothing told) told by `tell` (a synth's patch set: whether it was
/// taken) where it is not what `told` says the synth has (in the bank's
/// order), which it then is; whether every one was taken.
fn tell_patches(
    told: &mut [Option<Patch>],
    patch: impl Fn(PatchId) -> Option<Patch>,
    mut tell: impl FnMut(PatchId, Patch) -> bool,
) -> bool {
    let mut all = true;
    for (k, has) in told.iter_mut().enumerate() {
        let id = PatchId::nth(k);
        let Some(patch) = patch(id) else {
            continue;
        };
        if *has != Some(patch) {
            if tell(id, patch) {
                *has = Some(patch);
            } else {
                all = false;
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::book::InstrumentBook;
    use crate::theme::HALLOWEEN;

    /// An edit told the synth is what it then plays, on its instrument's
    /// slot alone: the synth made of the book has its patches; the book
    /// edited, the edited patch is told once and is the synth's, the other
    /// slots untouched; one not taken is told again; a slot that holds no
    /// instrument is told nothing.
    #[test]
    fn an_edit_is_the_synth_s_patch() {
        let mut book = InstrumentBook::default();
        let (_, slots) = conductor::Stage::built_in(&HALLOWEEN);
        let (_, mut synth) = Conductor::new(48_000, &HALLOWEEN);
        let of = |book: &InstrumentBook| {
            let book = book.clone();
            let slots = slots.clone();
            move |id: PatchId| book.sound_patch(slots.sound(id)?)
        };
        let mut told: Vec<Option<Patch>> = (0..conductor::stage::SLOTS)
            .map(|k| of(&book)(PatchId::nth(k)))
            .collect();
        let mut sent = 0;
        let mut tell = |told: &mut [Option<Patch>], book: &InstrumentBook| {
            tell_patches(told, of(book), |id, p| {
                sent += 1;
                synth.set_patch(id, p)
            })
        };
        assert!(tell(&mut told, &book), "nothing to tell");
        let history = &mut crate::core::history::History::default();
        book.edit(history, "Halloween Pop", |i| {
            i.patch_mut(0).unwrap().level += 6.0;
        });
        assert!(
            !tell_patches(&mut told.clone(), of(&book), |_, _| false),
            "not taken"
        );
        assert!(tell(&mut told, &book));
        assert!(tell(&mut told, &book));
        assert_eq!(sent, 1, "told once");
        let plain = conductor::Sound::plain;
        let patch = |name: &str| book.sound_patch(&plain(name));
        let pop = slots.slot(&plain("Halloween Pop")).unwrap();
        assert_eq!(synth.patch(pop).copied(), patch("Halloween Pop"));
        assert_ne!(
            synth.patch(pop),
            crate::themes::swaps::built_in_theme_patch(&HALLOWEEN, "Pop").as_ref()
        );
        let singer = slots.slot(&plain("Halloween Singer")).unwrap();
        assert_eq!(synth.patch(singer).copied(), patch("Halloween Singer"));
        assert!(
            slots.slot(&plain("Pop")).is_none(),
            "Halloween plays its own"
        );
    }

    /// A layer swapped or taken out and not saved yet still sounds as
    /// kept: the game's slots hold the stored layers, and each is told its
    /// patch from the edit where it has the layer's label, else as stored,
    /// never nothing (Brass without its saws; Brass down to one layer,
    /// labelled as Brass then).
    #[test]
    fn a_layer_taken_out_unsaved_still_sounds_as_kept() {
        use crate::instruments::Instrument;
        let mut book = InstrumentBook::default();
        let brass = book.get("Brass").unwrap().clone();
        let layer = |label: &str| conductor::Sound {
            instrument: "Brass".to_owned(),
            layer: label.to_owned(),
        };
        let saws = brass.layer("BrassSaw").unwrap().patch;
        let mut pd = brass.layer("BrassPd").unwrap().patch;
        pd.level += 3.0;
        let history = &mut crate::core::history::History::default();
        let without = vec![crate::instruments::Layer::new("BrassPd", pd)];
        let louder = Instrument::new("Brass", without.clone()).unwrap();
        assert_eq!(louder.labels(), ["Brass"], "one: labelled as it");
        book.set(history, "Brass", louder);
        assert_eq!(book.sound_patch(&layer("BrassSaw")), Some(saws));
        assert_eq!(
            book.sound_patch(&layer("BrassPd")),
            Some(brass.layer("BrassPd").unwrap().patch)
        );
        // Two layers, the saws gone, the other edited: that one heard edited.
        let mut two = without;
        two.push(crate::instruments::Layer::new(
            "Air",
            crate::instruments::built_in_patch("Air").unwrap(),
        ));
        book.set(history, "Brass", Instrument::new("Brass", two).unwrap());
        assert_eq!(book.sound_patch(&layer("BrassSaw")), Some(saws));
        assert_eq!(book.sound_patch(&layer("BrassPd")), Some(pd));
        assert_eq!(book.sound_patch(&layer("Kazoo")), None);
    }

    /// The game's conductor plays the jingles as the user keeps them: the
    /// stage made anew as what the jingles' book stores changes (an edit
    /// not kept: not made again), and a jingle kept played as kept.
    #[test]
    fn the_game_plays_a_kept_jingle() {
        use crate::jingle::edit::{Edit, NoteOp};
        let mut state = State::new("/music".into(), crate::config::Config::default());
        let mut sfx = Sfx::default();
        sfx.in_theme(&state);
        sfx.conductor = Some(Conductor::on(
            48_000,
            sfx.stages.game_stage().cloned().unwrap(),
        ));
        let zap = |c: &mut Conductor| {
            let mut out: Vec<jodel_synth::Command> = Vec::new();
            c.event(&mut out, 1_000, Event::Zap { pan: 0.0 });
            out
        };
        let built = zap(sfx.conductor.as_mut().unwrap());
        let softer = (state.jingles.get("zap").unwrap())
            .applied(&Edit::note(0, 0, NoteOp::Vel(0.5)))
            .unwrap();
        let was = Arc::clone(sfx.stages.game_stage().unwrap());
        state.jingles.set(&mut state.history, "zap", softer);
        sfx.in_theme(&state);
        assert!(
            Arc::ptr_eq(&was, sfx.stages.game_stage().unwrap()),
            "not made again"
        );
        assert_eq!(zap(sfx.conductor.as_mut().unwrap()).len(), built.len());
        state.jingles.keep("zap").unwrap();
        sfx.in_theme(&state);
        let c = sfx.conductor.as_mut().unwrap();
        assert!(Arc::ptr_eq(c.stage(), sfx.stages.game_stage().unwrap()));
        assert_ne!(zap(c), built, "the kept zap, softer");
    }
}
