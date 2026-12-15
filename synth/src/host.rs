//! The host: the voices, the cues and the effects, rendered a block at a
//! time.
//!
//! A note is cued on the frame it is to start on ([`Synth::note`]), its
//! patch's random spreads all drawn from its seed as it is cued. The block
//! that frame falls in starts it there, to the sample: a voice's first
//! block is rendered from that sample on. A voice is taken from the pool:
//! a free one, else the oldest of those let go, else the oldest of all;
//! the one taken is rendered there and then for the rest of the block,
//! fading to silence, before the new note takes its place. A mono patch's
//! note retriggers its own sounding voice on its frame (one voice a line
//! of it: [`NoteOn::line`]): the voice plays up to that sample as it was,
//! then its engine starts the note on it (keeping what it keeps), its
//! envelope rises again from where it is, and its pitch and its note's
//! shape slide to the new note's over the patch's [`Patch::slide`].
//!
//! Each block a voice's envelope, glides and LFO are worked out once; the
//! engine renders it at unity level, and the host ramps its amplitude from
//! the last block's to this one's over the samples rendered. A voice ends
//! when its envelope's release is over, or its engine says so, on a last
//! block ramping to silence.
//!
//! The bus: each voice goes dry into the two sides and, by its patch's
//! sends, into a chorus (stereo, its chorused return alone), a tempo-synced
//! delay (stereo) and a hall (mono in, stereo out), whose returns are
//! added. Last, a gentle compressor (hearing the bus as at the lowest own
//! level of the voices sounding, [`NoteOn::level`]: a note's own level
//! lands in full, as if set after it; a voice at a higher level sounding
//! with it is heard louder than it is, so it is only ever reduced as much
//! or more, never less), the bus's level (0 dB at the start,
//! gliding to one a planner sets: [`Command::Level`]) and a look-ahead
//! limiter (ceiling -1 dBFS) keep stacked sounds from turning harsh or
//! clipping, however high the level; the limiter holds the output back by
//! [`Synth::latency`] frames.
//!
//! A planner tells it what to play in [`Command`]s ([`Synth::command`]):
//! notes, the held voices of a [`Tag`] (whatever their patch) let go on a frame of their
//! own (from the block that frame falls in), the notes and releases
//! waiting of a tag (or all of them) called off before they sound, the
//! tempo, the bus's level. The queue's size is set as the synth is made
//! ([`Synth::with_cues`]). A patch is changed as it plays by
//! [`Synth::set_patch`] (an edit on the Synth tab).
//!
//! The synth is driven from one thread: cue notes and render on the same
//! one. A planner on another thread hands it its commands through a
//! single-producer, single-consumer queue; on the same thread it gives
//! them straight to it ([`Commands`]). A command's frames are the
//! receiver's clock's, the synth's own ([`Synth::frame`]): a queue from a
//! planner on another clock (a stream's frames) translates them as it
//! hands them over.

use crate::chorus::{Chorus, ChorusSettings};
use crate::command::{Bank, Command, Commands, Cue, PatchId, Tag};
use crate::delay::{Delay, DelaySettings};
use crate::dsp::{self, Rate};
use crate::dynamics::{Compressor, CompressorSettings, Level, Limiter, LimiterSettings};
use crate::engines::{AnyVoice, Engines};
use crate::env::Envelope;
use crate::hall::{Hall, HallSettings};
use crate::maths;
use crate::patch::{Glide, Patch};
use crate::{NoteOn, VoiceMod, BLOCK};

/// The notes that can wait to start at once in a synth made by
/// [`Synth::new`]; more are dropped (and counted: [`Synth::dropped`]).
pub const CUES: usize = 256;

/// The level of a full-scale voice at velocity 1 and 0 dB: half scale, so
/// a few voices together still leave headroom.
const HEADROOM: f32 = 0.5;

/// The tempo a synth starts at (and takes for one that makes no sense),
/// beats a minute.
pub const TEMPO: f32 = 120.0;

/// The bus compressor's settings at the start: gentle, only taking the
/// edge off a pile of sounds (2:1 from -10 dBFS, a wide knee).
pub const GENTLE: CompressorSettings = CompressorSettings {
    threshold: -10.0,
    ratio: 2.0,
    knee: 8.0,
    attack: 0.005,
    release: 0.15,
    makeup: 0.0,
};

/// A sounding voice, as [`Synth::voices`] shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceView {
    /// Its patch.
    pub patch: PatchId,
    /// Its note.
    pub note: f32,
    /// Whether it is still held (not yet let go).
    pub held: bool,
    /// Its note's number: the count of notes started on the synth when it
    /// started (a new one on a mono patch's retrigger), the same while
    /// that note sounds.
    pub serial: u64,
    /// Its note's gain (its velocity, its patch's level and its own,
    /// [`NoteOn::level`]), set as the note starts and the same while it
    /// sounds (its envelope and the patch's tremolo apart).
    pub gain: f32,
}

impl Commands for Synth {
    fn send(&mut self, c: Command) -> bool {
        self.command(c)
    }
}

/// A note to start, its spreads drawn.
#[derive(Clone, Copy, Debug)]
struct Start {
    /// The note, its seed the engine's own (drawn from the note's).
    note: NoteOn,
    /// How long it is held, seconds.
    gate: f32,
    /// Its detune, semitones; its gain (velocity, level, headroom); its own
    /// level ([`NoteOn::level`], dB, finite); the LFO's starting phase.
    detune: f32,
    gain: f32,
    own: f32,
    lfo: u32,
}

/// What waits for a frame: a note of a patch to start, or a release of its tag's
/// voices.
#[derive(Clone, Copy, Debug)]
enum Due {
    Note(u16, Start),
    Release,
}

/// A cue waiting for its frame, tagged.
#[derive(Clone, Copy, Debug)]
struct Waiting {
    frame: u64,
    tag: Tag,
    due: Due,
}

/// A cue room is filled with.
const EMPTY: Waiting = Waiting {
    frame: 0,
    tag: Tag::NONE,
    due: Due::Release,
};

/// A voice sounding.
#[derive(Debug)]
struct Sounding {
    patch: u16,
    /// The tag its note was cued with (a release lets go of its own tag's
    /// voices), and its line (a mono patch's voice for it).
    tag: Tag,
    line: u8,
    voice: AnyVoice,
    env: Envelope,
    note: f32,
    detune: f32,
    /// Its note's own shape, and how long its pitch glide takes (none: as
    /// the patch says).
    shape: f32,
    glide: Option<f32>,
    /// How far its pitch (semitones) and its shape started from where they
    /// are, sliding there over its patch's slide (a mono retrigger's).
    slide: [f32; 2],
    gain: f32,
    /// Its note's own level ([`NoteOn::level`], dB).
    own: f32,
    /// Its gains left and right.
    pan: [f32; 2],
    /// Seconds since it started, and how long it is held.
    t: f32,
    gate: f32,
    /// The LFO's phase.
    lfo: u32,
    /// The last block's amplitude, and its modulation (none: it has not
    /// sounded a block yet, so a retrigger starts it anew; after, it plays
    /// on up to the retrigger's sample).
    amp: f32,
    last: Option<VoiceMod>,
    /// When it started, among all notes.
    serial: u64,
    /// The sample of the block it is rendered from (0 once it has sounded
    /// a block).
    start: usize,
}

/// What the voices add to in a block: the two sides and the sends.
struct Bus {
    left: [f32; BLOCK],
    right: [f32; BLOCK],
    reverb: [f32; BLOCK],
    delay: [[f32; BLOCK]; 2],
    chorus: [[f32; BLOCK]; 2],
}

impl Bus {
    fn new() -> Bus {
        Bus {
            left: [0.0; BLOCK],
            right: [0.0; BLOCK],
            reverb: [0.0; BLOCK],
            delay: [[0.0; BLOCK]; 2],
            chorus: [[0.0; BLOCK]; 2],
        }
    }

    /// `mono[from..to]` at an amplitude ramping from `a0` at `from` towards
    /// `a1` at `to`, at `pan`, with `patch`'s sends.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        mono: &[f32; BLOCK],
        from: usize,
        to: usize,
        a0: f32,
        a1: f32,
        pan: [f32; 2],
        patch: &Patch,
    ) {
        let a0 = dsp::finite_or(a0, 0.0);
        let a1 = dsp::finite_or(a1, 0.0);
        let reverb = dsp::finite_or(patch.reverb, 0.0);
        let delay = dsp::finite_or(patch.delay, 0.0);
        let chorus = dsp::finite_or(patch.chorus, 0.0);
        let step = (a1 - a0) / (to - from).max(1) as f32;
        for (k, i) in (from..to).enumerate() {
            let x = dsp::finite_or(mono[i], 0.0) * (a0 + step * k as f32);
            let (l, r) = (x * pan[0], x * pan[1]);
            self.left[i] += l;
            self.right[i] += r;
            self.reverb[i] += x * reverb;
            self.delay[0][i] += l * delay;
            self.delay[1][i] += r * delay;
            self.chorus[0][i] += l * chorus;
            self.chorus[1][i] += r * chorus;
        }
    }
}

/// The synthesizer.
pub struct Synth {
    rate: Rate,
    patches: Vec<Patch>,
    engines: Engines,
    /// The pool of voices, made once.
    voices: Box<[Option<Sounding>]>,
    /// The notes waiting, in the order of their frames.
    cues: Box<[Waiting]>,
    waiting: usize,
    dropped: u64,
    stolen: u64,
    serial: u64,
    tempo: f32,
    hall: Hall,
    delay: Delay,
    chorus: Chorus,
    /// The chorus's return level (its settings' mix).
    chorus_return: f32,
    compressor: Compressor,
    level: Level,
    limiter: Limiter,
    /// The last block rendered, and how much of it is still to hand out.
    block: [[f32; BLOCK]; 2],
    pending: usize,
    /// What the next block starts from: the voices let go by a patch
    /// changed to another engine, fading out ([`Synth::set_patch`]).
    carry: Bus,
    /// The frame of the next block's first sample.
    next: u64,
}

impl Synth {
    /// A synth at `rate` Hz playing `bank` on a pool of `voices` voices, at
    /// 120 beats a minute, the hall, the delay and the chorus at their
    /// defaults, the compressor gentle ([`GENTLE`]) and the limiter's
    /// ceiling -1 dBFS; [`CUES`] notes can wait.
    ///
    /// # Panics
    ///
    /// If `rate` is not one the engines take ([`Rate::MIN`] to
    /// [`Rate::MAX`]), or `voices` is 0.
    pub fn new(rate: u32, bank: Bank, voices: usize) -> Synth {
        Synth::with_cues(rate, bank, voices, CUES)
    }

    /// The same, `cues` notes and releases able to wait.
    ///
    /// # Panics
    ///
    /// As [`Synth::new`], or with `cues` 0.
    pub fn with_cues(rate: u32, bank: Bank, voices: usize, cues: usize) -> Synth {
        assert!(voices > 0, "a synth needs at least one voice");
        assert!(cues > 0, "a synth needs room for a cue");
        let rate = Rate::new(rate);
        Synth {
            rate,
            patches: bank.patches,
            engines: Engines::new(rate),
            voices: (0..voices).map(|_| None).collect(),
            cues: vec![EMPTY; cues].into_boxed_slice(),
            waiting: 0,
            dropped: 0,
            stolen: 0,
            serial: 0,
            tempo: TEMPO,
            hall: Hall::new(rate),
            delay: Delay::new(rate),
            chorus: {
                let mut c = Chorus::new(rate);
                c.set(ChorusSettings {
                    mix: 1.0,
                    ..ChorusSettings::default()
                });
                c
            },
            chorus_return: ChorusSettings::default().mix,
            compressor: {
                let mut c = Compressor::new(rate);
                c.set(GENTLE);
                c
            },
            level: Level::new(rate),
            limiter: Limiter::new(rate),
            block: [[0.0; BLOCK]; 2],
            pending: 0,
            carry: Bus::new(),
            next: 0,
        }
    }

    /// Its rate, Hz.
    pub fn rate(&self) -> f32 {
        self.rate.hz()
    }

    /// The frame [`Synth::render_to`] hands out next (0 at the start).
    pub fn frame(&self) -> u64 {
        self.next - self.pending as u64
    }

    /// Cues `note` of `patch` to start on frame `frame` (with the patch's
    /// start jitter), held for `length` frames (none: the patch's gate). A
    /// frame already rendered starts it as soon as it can. The note's seed
    /// draws its spreads and its engine's noise. Whether it was taken: not
    /// when the queue is full (it is counted then) or the patch is not in
    /// the bank.
    pub fn note(&mut self, frame: u64, patch: PatchId, note: NoteOn, length: Option<u64>) -> bool {
        self.cue_note(frame, patch, note, length, Tag::NONE)
    }

    /// The cues waiting of `tag` called off (none: all); [`Tag::NONE`] is
    /// never called off by its tag.
    fn cancel_waiting(&mut self, tag: Option<Tag>) {
        if tag == Some(Tag::NONE) {
            return;
        }
        let mut kept = 0;
        for k in 0..self.waiting {
            if tag.is_some_and(|t| self.cues[k].tag != t) {
                self.cues[kept] = self.cues[k];
                kept += 1;
            }
        }
        self.waiting = kept;
    }

    /// Carries out `c`; whether it was taken.
    pub fn command(&mut self, c: Command) -> bool {
        match c {
            Command::At {
                frame,
                tag,
                cue:
                    Cue::Note {
                        patch,
                        note,
                        length,
                    },
            } => self.cue_note(frame, patch, note, length, tag),
            Command::At {
                frame,
                tag,
                cue: Cue::Release,
            } => self.cue_release(frame, tag),
            Command::Cancel { tag } => {
                self.cancel_waiting(tag);
                true
            }
            Command::Tempo { bpm } => {
                self.set_tempo(bpm);
                true
            }
            Command::Level { db } if db.is_finite() => {
                if self.idle() {
                    self.level.set(db);
                } else {
                    self.level.glide(db);
                }
                true
            }
            Command::Level { .. } => false,
        }
    }

    /// A release of the voices of `tag` (any patch's) on `frame`, queued.
    fn cue_release(&mut self, frame: u64, tag: Tag) -> bool {
        self.queue(Waiting {
            frame,
            tag,
            due: Due::Release,
        })
    }

    /// `patch`'s place in the bank, if it is one of the bank's.
    fn slot(&self, patch: PatchId) -> Option<u16> {
        let k = patch.index();
        (k < self.patches.len()).then_some(k as u16)
    }

    /// `patch` (one of the bank's) is `to` from now on: its next notes, and
    /// those sounding on it as they go on (their spreads, drawn as they
    /// were cued, stay). A patch changed to another engine lets its
    /// sounding voices go first, fading out over the next block (they are
    /// the old engine's voices); one of the same engine plays on in the new
    /// sound. Whether it is one of the bank's. Nothing allocates.
    pub fn set_patch(&mut self, patch: PatchId, to: Patch) -> bool {
        let Some(slot) = self.slot(patch) else {
            return false;
        };
        let k = usize::from(slot);
        let old = self.patches[k];
        if std::mem::discriminant(&old.engine) != std::mem::discriminant(&to.engine) {
            let play = Play {
                rate: self.rate,
                tempo: self.tempo,
                patches: &self.patches,
                engines: &self.engines,
            };
            for voice in self.voices.iter_mut() {
                if let Some(v) = voice.as_mut().filter(|v| v.patch == slot) {
                    play.fade(v, &mut self.carry);
                    play.engines.free(&mut v.voice);
                    *voice = None;
                }
            }
        }
        self.patches[k] = to;
        true
    }

    /// The patch `patch` is now, if it is one of the bank's.
    pub fn patch(&self, patch: PatchId) -> Option<&Patch> {
        self.patches.get(patch.index())
    }

    /// [`Synth::note`], tagged `tag`.
    fn cue_note(
        &mut self,
        frame: u64,
        patch: PatchId,
        note: NoteOn,
        length: Option<u64>,
        tag: Tag,
    ) -> bool {
        let Some(slot) = self.slot(patch) else {
            return false;
        };
        if !note.note.is_finite() {
            return false;
        }
        let p = &self.patches[usize::from(slot)];
        let mut r = dsp::seed(note.seed);
        let spread_start = dsp::finite_or(p.spread.start, 0.0).max(0.0);
        let jitter = dsp::unit(&mut r) * spread_start * self.rate.hz();
        let detune = dsp::white(&mut r) * dsp::finite_or(p.spread.detune, 0.0) / 100.0;
        let own = dsp::finite_or(note.level, 0.0);
        let level = dsp::finite_or(p.level, 0.0)
            + dsp::white(&mut r) * dsp::finite_or(p.spread.level, 0.0)
            + own;
        let lfo = (dsp::unit(&mut r)
            * dsp::finite_clamp(p.spread.lfo_phase, 0.0, 1.0)
            * 4_294_967_296.0) as u32;
        let velocity = dsp::finite_clamp(note.velocity, 0.0, 1.0);
        let pan = dsp::finite_or(note.pan, 0.0).clamp(-1.0, 1.0);
        let shape = dsp::finite_or(note.shape, 0.0);
        let glide = note.glide.filter(|g| g.is_finite() && *g >= 0.0);
        let gate = length.map_or_else(
            || dsp::finite_or(p.gate, 0.0).max(0.0),
            |n| n as f32 / self.rate.hz(),
        );
        let gain = dsp::finite_or(velocity * maths::db_gain(level) * HEADROOM, 0.0);
        let start = Start {
            note: NoteOn {
                velocity,
                pan,
                shape,
                glide,
                level: own,
                seed: jodel_dsp::xorshift32(&mut r),
                ..note
            },
            gate,
            detune,
            gain,
            own,
            lfo,
        };
        let offset = if jitter.is_finite() && jitter > 0.0 {
            jitter as u64
        } else {
            0
        };
        self.queue(Waiting {
            frame: frame.saturating_add(offset),
            tag,
            due: Due::Note(slot, start),
        })
    }

    /// `cue` waiting for its frame; false (counted) when the queue is full.
    fn queue(&mut self, cue: Waiting) -> bool {
        if self.waiting == self.cues.len() {
            self.dropped += 1;
            return false;
        }
        // After those cued for the same frame, so they start in the order
        // they came.
        let at = self.cues[..self.waiting].partition_point(|c| c.frame <= cue.frame);
        self.cues.copy_within(at..self.waiting, at + 1);
        self.cues[at] = cue;
        self.waiting += 1;
        true
    }

    /// Whether nothing sounds and nothing waits: from here on it renders
    /// only what is left in its bus (the hall's and the delay's tails).
    pub fn idle(&self) -> bool {
        self.waiting == 0 && self.voices.iter().all(Option::is_none)
    }

    /// The notes dropped because the queue was full.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// The sounding voices taken for other notes.
    pub fn stolen(&self) -> u64 {
        self.stolen
    }

    /// The tempo the LFOs and the delay count beats at, beats a minute.
    pub fn set_tempo(&mut self, bpm: f32) {
        self.tempo = if bpm.is_finite() { bpm.max(1.0) } else { TEMPO };
        self.delay.retime(self.tempo);
    }

    /// The hall's settings (the patches' reverb send) from the next block
    /// on.
    pub fn set_reverb(&mut self, s: HallSettings) {
        self.hall.set(s);
    }

    /// The chorus's (the patches' chorus send). Its mix is the return's
    /// level: the chorused signal alone comes back, 0 none of it, 1 all.
    pub fn set_chorus(&mut self, s: ChorusSettings) {
        self.chorus_return = dsp::finite_clamp(s.mix, 0.0, 1.0);
        self.chorus.set(ChorusSettings { mix: 1.0, ..s });
    }

    /// The compressor's.
    pub fn set_compressor(&mut self, s: CompressorSettings) {
        self.compressor.set(s);
    }

    /// The bus's level, dB: the one it is at, or gliding to
    /// ([`Command::Level`]).
    pub fn level(&self) -> f32 {
        self.level.db()
    }

    /// The limiter's.
    pub fn set_limiter(&mut self, s: LimiterSettings) {
        self.limiter.set(s);
    }

    /// The frames the limiter holds the output back by: a note cued on
    /// frame f is heard from frame f plus this.
    pub fn latency(&self) -> usize {
        self.limiter.latency()
    }

    /// The delay's (for setting up: its time jumps; a tempo change glides).
    pub fn set_delay(&mut self, s: DelaySettings) {
        self.delay.set(s, self.tempo);
    }

    /// The voices sounding.
    pub fn voices(&self) -> impl Iterator<Item = VoiceView> + '_ {
        self.voices.iter().flatten().map(|v| VoiceView {
            patch: PatchId::nth(usize::from(v.patch)),
            note: v.note,
            held: v.env.held(),
            serial: v.serial,
            gain: v.gain,
        })
    }

    /// Renders `out.len() / 2` frames into `out`, interleaved stereo (an
    /// odd last sample is left as it is).
    pub fn render_to(&mut self, out: &mut [f32]) {
        for frame in out.as_chunks_mut::<2>().0 {
            if self.pending == 0 {
                self.render_block();
                self.pending = BLOCK;
            }
            let i = BLOCK - self.pending;
            frame[0] = self.block[0][i];
            frame[1] = self.block[1][i];
            self.pending -= 1;
        }
    }

    fn render_block(&mut self) {
        let mut bus = std::mem::replace(&mut self.carry, Bus::new());
        let end = self.next + BLOCK as u64;
        let due = self.cues[..self.waiting].partition_point(|c| c.frame < end);
        for k in 0..due {
            let cue = self.cues[k];
            match cue.due {
                Due::Release => {
                    for v in self.voices.iter_mut().flatten() {
                        if v.tag == cue.tag {
                            v.env.release();
                        }
                    }
                }
                Due::Note(patch, start) => {
                    let offset = cue.frame.saturating_sub(self.next) as usize;
                    self.start((patch, cue.tag), &start, offset, &mut bus);
                }
            }
        }
        self.cues.copy_within(due..self.waiting, 0);
        self.waiting -= due;
        let play = Play {
            rate: self.rate,
            tempo: self.tempo,
            patches: &self.patches,
            engines: &self.engines,
        };
        for slot in self.voices.iter_mut() {
            if let Some(v) = slot {
                if !play.block(v, &mut bus) {
                    play.engines.free(&mut v.voice);
                    *slot = None;
                }
            }
        }
        let [mut chorus_l, mut chorus_r] = bus.chorus;
        self.chorus.process(&mut chorus_l, &mut chorus_r);
        for i in 0..BLOCK {
            bus.left[i] += chorus_l[i] * self.chorus_return;
            bus.right[i] += chorus_r[i] * self.chorus_return;
        }
        let [send_l, send_r] = &bus.delay;
        self.delay
            .process([send_l, send_r], &mut bus.left, &mut bus.right);
        self.hall
            .process(&bus.reverb, &mut bus.left, &mut bus.right);
        // The compressor hears the bus as at the lowest own level of the
        // voices sounding (the last ones' while only tails ring): each
        // reduced as at its full level, or more, never less.
        if let Some(own) = (self.voices.iter().flatten().map(|v| v.own)).reduce(f32::min) {
            self.compressor.hear_at(own);
        }
        self.compressor.process(&mut bus.left, &mut bus.right);
        self.level.process(&mut bus.left, &mut bus.right);
        self.limiter.process(&mut bus.left, &mut bus.right);
        self.block = [bus.left, bus.right];
        self.next = end;
    }

    /// Starts `cue`, a note of `patch_id` tagged `tag`, at sample `offset`
    /// of the block.
    fn start(&mut self, (patch_id, tag): (u16, Tag), cue: &Start, offset: usize, bus: &mut Bus) {
        let offset = offset.min(BLOCK - 1);

        let play = Play {
            rate: self.rate,
            tempo: self.tempo,
            patches: &self.patches,
            engines: &self.engines,
        };
        let patch = &play.patches[usize::from(patch_id)];
        let angle = (dsp::finite_or(cue.note.pan, 0.0).clamp(-1.0, 1.0) + 1.0)
            * std::f32::consts::FRAC_PI_4;
        let pan = [maths::cos(angle), maths::sin(angle)];
        self.serial += 1;
        let own = if patch.mono {
            self.voices
                .iter_mut()
                .flatten()
                .find(|v| v.patch == patch_id && v.line == cue.note.line)
        } else {
            None
        };
        if let Some(v) = own {
            // A retrigger: as it was up to the note's sample, then the note
            // on it, its envelope rising again from where it is.
            play.until(v, offset, bus);
            play.engines.note_on(&patch.engine, &mut v.voice, &cue.note);
            v.env = Envelope::start(v.env.level());
            // Sliding from where it was (on its way from the note before,
            // if it still slid) to the new note.
            let [pitch, shape] = sliding(v, patch.slide);
            let to = cue.note.note + cue.detune;
            v.slide = [pitch - to, shape - cue.note.shape];
            v.tag = tag;
            v.note = cue.note.note;
            v.shape = cue.note.shape;
            v.glide = cue.note.glide;
            v.detune = cue.detune;
            v.gain = cue.gain;
            v.own = cue.own;
            v.pan = pan;
            v.t = 0.0;
            v.gate = cue.gate;
            v.serial = self.serial;
            return;
        }
        let k = free_or_oldest(&self.voices);
        if let Some(mut old) = self.voices[k].take() {
            play.fade(&mut old, bus);
            play.engines.free(&mut old.voice);
            self.stolen += 1;
        }
        let mut voice = play.engines.voice(&patch.engine);
        play.engines.note_on(&patch.engine, &mut voice, &cue.note);
        self.voices[k] = Some(Sounding {
            patch: patch_id,
            tag,
            line: cue.note.line,
            voice,
            env: Envelope::start(0.0),
            note: cue.note.note,
            detune: cue.detune,
            shape: cue.note.shape,
            glide: cue.note.glide,
            slide: [0.0; 2],
            gain: cue.gain,
            own: cue.own,
            pan,
            t: 0.0,
            gate: cue.gate,
            lfo: cue.lfo,
            amp: 0.0,
            last: None,
            serial: self.serial,
            start: offset,
        });
    }
}

/// Where `v`'s pitch (semitones, its detune in it) and its note's shape sit
/// now, sliding over `slide` seconds from where its last retrigger found
/// them (before its glides and its LFO).
fn sliding(v: &Sounding, slide: f32) -> [f32; 2] {
    let left = if slide.is_finite() && slide > 0.0 {
        (1.0 - v.t / slide).max(0.0)
    } else {
        0.0
    };
    [
        v.note + v.detune + v.slide[0] * left,
        v.shape + v.slide[1] * left,
    ]
}

/// A free voice, else the oldest let go, else the oldest.
fn free_or_oldest(voices: &[Option<Sounding>]) -> usize {
    if let Some(k) = voices.iter().position(Option::is_none) {
        return k;
    }
    let oldest = |held: bool| {
        voices
            .iter()
            .enumerate()
            .filter_map(|(k, s)| s.as_ref().map(|v| (k, v)))
            .filter(|(_, v)| held || !v.env.held())
            .min_by_key(|(_, v)| v.serial)
            .map(|(k, _)| k)
    };
    oldest(false).or_else(|| oldest(true)).unwrap_or(0)
}

/// What a block of voices plays with.
struct Play<'a> {
    rate: Rate,
    tempo: f32,
    patches: &'a [Patch],
    engines: &'a Engines,
}

impl Play<'_> {
    /// One block of `v` into `bus`, from its start on; whether it sounds on.
    fn block(&self, v: &mut Sounding, bus: &mut Bus) -> bool {
        let patch = &self.patches[usize::from(v.patch)];
        let n = BLOCK - v.start;
        let dt = n as f32 / self.rate.hz();
        if v.t >= v.gate {
            v.env.release();
        }
        let adsr = v.env.advance(&patch.adsr, dt);
        // The LFO, after its delay and coming in over its fade.
        let lfo = &patch.lfo;
        let depth = if lfo.fade.is_finite() && lfo.fade > 0.0 {
            dsp::finite_clamp((v.t - dsp::finite_or(lfo.delay, 0.0)) / lfo.fade, 0.0, 1.0)
        } else if v.t >= dsp::finite_or(lfo.delay, 0.0) {
            1.0
        } else {
            0.0
        };
        let raw = dsp::sine(v.lfo);
        let wave = raw * depth;
        let hz = lfo.rate.hz(self.tempo);
        v.lfo = v
            .lfo
            .wrapping_add(self.rate.inc_hz(hz).wrapping_mul(n as u32));
        let amp = self.engines.amp(&patch.engine, &mut v.voice, adsr);
        let ending = v.env.done() || self.engines.done(&v.voice);
        let tremolo = 1.0 - dsp::finite_or(lfo.amp, 0.0) * depth * (0.5 - 0.5 * raw);
        let amp1 = if ending { 0.0 } else { amp * v.gain * tremolo };
        let [sits, shape] = sliding(v, patch.slide);
        let glide = match v.glide {
            Some(time) => Glide {
                time,
                ..patch.pitch
            },
            None => patch.pitch,
        };
        let pitch =
            sits + dsp::finite_or(glide.at(v.t), 0.0) + wave * dsp::finite_or(lfo.pitch, 0.0);
        let m = VoiceMod {
            phase_inc: self.rate.inc(pitch),
            pitch,
            bright: dsp::finite_or(patch.filter_env * adsr + wave * lfo.bright, 0.0),
            shape: dsp::finite_or(shape + wave * lfo.shape + patch.shape.at(v.t), 0.0),
        };
        let mut mono = [0.0; BLOCK];
        self.engines
            .render(&patch.engine, &mut v.voice, &m, &mut mono[v.start..]);
        bus.add(&mono, v.start, BLOCK, v.amp, amp1, v.pan, patch);
        v.amp = amp1;
        v.last = Some(m);
        v.t += dt;
        v.start = 0;
        !ending
    }

    /// The rest of the block of `v`, taken for another note, fading to
    /// silence.
    fn fade(&self, v: &mut Sounding, bus: &mut Bus) {
        let Some(last) = v.last.filter(|_| v.amp != 0.0) else {
            return;
        };
        let patch = &self.patches[usize::from(v.patch)];
        let mut mono = [0.0; BLOCK];
        self.engines
            .render(&patch.engine, &mut v.voice, &last, &mut mono[v.start..]);
        bus.add(&mono, v.start, BLOCK, v.amp, 0.0, v.pan, patch);
    }

    /// `v` as it is up to sample `to` (a retrigger's), at its last block's
    /// modulation and amplitude: from where the block's last retrigger left
    /// it, so several in one block leave no gap.
    fn until(&self, v: &mut Sounding, to: usize, bus: &mut Bus) {
        let Some(last) = v.last.filter(|_| to > v.start) else {
            // Not sounded yet: it starts there anew.
            v.start = v.start.max(to);
            return;
        };
        let patch = &self.patches[usize::from(v.patch)];
        let mut mono = [0.0; BLOCK];
        self.engines
            .render(&patch.engine, &mut v.voice, &last, &mut mono[v.start..to]);
        bus.add(&mono, v.start, to, v.amp, v.amp, v.pan, patch);
        v.start = to;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::string;
    use crate::patch::Spread;

    #[test]
    fn a_voice_is_small() {
        // A slot of the pool stays under a kilobyte, so 128 voices take
        // about 100 KB (the strings' lines live in their engine's pool).
        let slot = std::mem::size_of::<Option<Sounding>>();
        println!("a voice slot: {slot} bytes");
        assert!(slot <= 1024, "{slot}");
    }

    #[test]
    fn non_finite_fuzz_through_host_and_effects_never_poisons_output() {
        let mut bank = Bank::new();
        let clean = bank.add(Patch {
            reverb: 0.5,
            delay: 0.5,
            chorus: 0.5,
            spread: Spread {
                start: 0.05,
                ..Spread::default()
            },
            ..Patch::new(string::PLUCK.into())
        });
        let hostile = bank.add(Patch {
            level: f32::NAN,
            reverb: f32::INFINITY,
            delay: f32::NAN,
            chorus: f32::NEG_INFINITY,
            gate: f32::NAN,
            spread: Spread {
                start: f32::INFINITY,
                detune: f32::NAN,
                level: f32::NAN,
                lfo_phase: f32::NAN,
            },
            ..Patch::new(string::PLUCK.into())
        });
        let mut s = Synth::new(48_000, bank, 8);

        // Non-finite MIDI notes are rejected at the host boundary.
        for bad_note in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let note = NoteOn {
                note: bad_note,
                velocity: 1.0,
                seed: 1,
                pan: 0.0,
                shape: 0.0,
                glide: None,
                level: 0.0,
                line: 0,
            };
            assert!(!s.note(0, clean, note, None));
        }

        // Near-u64::MAX frame with start jitter saturates instead of overflowing.
        let near_max = NoteOn {
            note: 60.0,
            velocity: 0.8,
            seed: 2,
            pan: 0.0,
            shape: 0.0,
            glide: None,
            level: 0.0,
            line: 0,
        };
        assert!(s.note(u64::MAX - 5, clean, near_max, None));

        // Non-finite parameters on notes and effects must stay finite.
        s.set_tempo(f32::NAN);
        s.set_chorus(ChorusSettings {
            rate: f32::NAN,
            depth: f32::INFINITY,
            delay: f32::NAN,
            mix: f32::NAN,
            spread: f32::NAN,
            ..ChorusSettings::default()
        });
        s.set_delay(DelaySettings {
            beats: f32::NAN,
            feedback: f32::INFINITY,
            damp: f32::NAN,
            wet: f32::NAN,
            ping_pong: true,
        });
        s.set_reverb(HallSettings {
            size: f32::NAN,
            decay: f32::INFINITY,
            damp: f32::NAN,
            predelay: f32::NAN,
            wet: f32::NAN,
            width: f32::NAN,
        });
        s.set_compressor(CompressorSettings {
            threshold: f32::NAN,
            ratio: f32::NAN,
            knee: f32::NAN,
            attack: f32::NAN,
            release: f32::NAN,
            makeup: f32::NAN,
        });
        s.set_limiter(LimiterSettings {
            ceiling: f32::NAN,
            release: f32::NAN,
        });
        for (k, &bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .iter()
            .enumerate()
        {
            let note = NoteOn {
                note: 60.0,
                velocity: bad,
                seed: k as u32 + 10,
                pan: bad,
                shape: bad,
                glide: Some(bad),
                level: bad,
                line: 0,
            };
            s.note(0, clean, note, None);
            s.note(0, hostile, note, None);
        }

        let mut buf = vec![0.0f32; 4_096];
        s.render_to(&mut buf);
        assert!(buf.iter().all(|x| x.is_finite()));

        // Restore valid settings and confirm the synth still produces clean audio.
        s.set_tempo(120.0);
        s.set_chorus(ChorusSettings::default());
        s.set_delay(DelaySettings::default());
        s.set_reverb(HallSettings::default());
        s.set_compressor(GENTLE);
        s.set_limiter(LimiterSettings::default());
        let at = s.frame();
        assert!(s.note(
            at,
            clean,
            NoteOn {
                note: 64.0,
                velocity: 0.9,
                seed: 99,
                pan: 0.0,
                shape: 0.0,
                glide: None,
                level: 0.0,
                line: 0,
            },
            None,
        ));
        let mut after = vec![0.0f32; 8_192];
        s.render_to(&mut after);
        assert!(after.iter().all(|x| x.is_finite()));
        assert!(after.iter().any(|x| x.abs() > 1e-3));
    }
}
