//! The notes the conductor sends the synth ([`Note`]) and what they are
//! written with ([`Score`]: where they go, the stage's slots, the key, the
//! tempo, the seed of their variations); what the game plays is its
//! jingles' ([`crate::jingle`]). Here too what stays the conductor's own:
//! how long the payout asks room for, and the held sounds let go (the
//! riser a breath before the hit it leads into, the riser and the shimmer
//! with the streak).

use jodel_synth::{Command, Commands, Cue, NoteOn, PatchId, Tag};

use super::key::Pentatonic;
use super::palette::Atom;
use super::stage::Stage;
use super::tags::{RISER, SHIMMER};

/// How long the payout is, beats (bars of `bar` beats), and the beat its
/// whoosh leads into it with: what it asks room for between the lines.
pub(super) fn payout_beats(bar: u32) -> f64 {
    2.0 * f64::from(bar.max(PAYOUT_MIN_BAR))
}

/// The fewest beats the payout counts a bar (a meter of one beat a bar
/// has no room for its climb before the win): its two bars at least four
/// beats, its win a bar of two in.
pub(super) const PAYOUT_MIN_BAR: u32 = 2;
pub(super) const PAYOUT_LEAD: f64 = 1.0;

/// The riser falls silent this long before the hit it leads into,
/// seconds.
const BREATH: f64 = 0.06;

/// What rings where no key is known: high over any song (a chord tone's,
/// in turn).
pub(super) const HIGH_NOTES: [f32; 4] = [96.0, 103.0, 108.0, 115.0];
/// When a note is: on a frame (a game's), or seconds from the score's
/// origin (a sheet's sound's, [`Origin`]).
#[derive(Clone, Copy, Debug)]
enum Time {
    Frame(u64),
    Secs(f64),
}

/// What a note is struck on: an atom (each slot the stage plays it on), or
/// a slot of the synth's bank (a jingle's track's, found by the stage).
#[derive(Clone, Copy, Debug)]
pub(crate) enum On {
    /// An atom, as the stage plays it.
    Atom(Atom),
    /// A slot.
    Slot(PatchId),
}

/// A note to send: when, what it is struck on, pitch (MIDI), velocity,
/// pan, shape (its own: a sung vowel), length (none: the patch's gate),
/// tag, its glide's time (0: the patch's) and its mono patch's line.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Note {
    at: Time,
    on: On,
    pitch: f32,
    velocity: f32,
    pan: f32,
    shape: f32,
    length: Option<Time>,
    tag: Tag,
    glide: Option<f32>,
    line: u8,
}

impl Note {
    /// `atom` on `pitch` at frame `at`: full, in the middle, as the patch
    /// holds it, a sound of its own.
    pub(crate) fn new(at: u64, atom: Atom, pitch: f32) -> Note {
        Note::on(at, On::Atom(atom), pitch)
    }

    /// The same, struck on `on`.
    pub(crate) fn on(at: u64, on: On, pitch: f32) -> Note {
        Note {
            at: Time::Frame(at),
            on,
            pitch,
            velocity: 1.0,
            pan: 0.0,
            shape: 0.0,
            length: None,
            tag: Tag::NONE,
            glide: None,
            line: 0,
        }
    }

    /// The same `t` seconds from the score's origin ([`Origin::at`]).
    pub(super) fn at_secs(t: f64, atom: Atom, pitch: f32) -> Note {
        Note {
            at: Time::Secs(t),
            ..Note::new(0, atom, pitch)
        }
    }

    pub(crate) fn vel(self, velocity: f32) -> Note {
        Note { velocity, ..self }
    }

    pub(super) fn pan(self, pan: f32) -> Note {
        Note { pan, ..self }
    }

    pub(super) fn shape(self, shape: f32) -> Note {
        Note { shape, ..self }
    }

    pub(crate) fn hold(self, frames: u64) -> Note {
        Note {
            length: Some(Time::Frame(frames)),
            ..self
        }
    }

    /// Held `seconds` (a frame at least).
    pub(super) fn hold_secs(self, seconds: f64) -> Note {
        Note {
            length: Some(Time::Secs(seconds)),
            ..self
        }
    }

    pub(crate) fn tag(self, tag: Tag) -> Note {
        Note { tag, ..self }
    }

    /// Its pitch's glide taking `seconds` (as long as what it follows).
    pub(super) fn glide(self, seconds: f64) -> Note {
        Note {
            glide: Some(seconds as f32),
            ..self
        }
    }

    /// On line `line` of its mono patch (a voice each).
    pub(super) fn line(self, line: u8) -> Note {
        Note { line, ..self }
    }
}

/// Where a score's notes are from: frames added to theirs, a gain their
/// velocities are taken by, a pan added to theirs; none of it for the
/// game's own ([`Origin::NONE`]), a sheet's sound's from where it plays.
#[derive(Clone, Copy, Debug)]
pub(super) struct Origin {
    pub(super) at: u64,
    pub(super) gain: f32,
    pub(super) pan: f32,
}

impl Origin {
    /// None: the notes as they are.
    pub(super) const NONE: Origin = Origin {
        at: 0,
        gain: 1.0,
        pan: 0.0,
    };
}

/// What the sounds are written with: where the commands go (and the count
/// of those not taken), the stage whose slots play, the key (if known),
/// frames a beat, frames a second, the variations' seed, where the
/// notes are from, and the level each note takes (dB, the song's where
/// the sound is heard: [`super::calibration`]), fixed as it starts.
pub(crate) struct Score<'a> {
    pub(super) out: &'a mut dyn Commands,
    pub(super) dropped: &'a mut u64,
    pub(super) stage: &'a Stage,
    pub(super) key: Option<Pentatonic>,
    pub(super) beat: f64,
    pub(super) rate: f64,
    pub(super) seed: &'a mut u32,
    pub(super) origin: Origin,
    pub(super) level: f32,
    /// The tag a note no track tags goes with ([`Tag::NONE`]: none; a
    /// phrase's moment: [`super::tags::MOMENT`]).
    pub(super) untagged: Tag,
}

impl Score<'_> {
    /// `c` sent, counted if it was not taken; whether it was.
    pub(super) fn send(&mut self, c: Command) -> bool {
        let taken = self.out.send(c);
        if !taken {
            *self.dropped += 1;
        }
        taken
    }

    /// `t` in frames from the origin.
    fn frames(&self, t: Time) -> u64 {
        match t {
            Time::Frame(f) => f,
            Time::Secs(s) => self.secs(s),
        }
    }

    /// `n` sent, from the origin: on each slot it is struck on, each its
    /// seed the next.
    pub(crate) fn play(&mut self, n: Note) {
        match n.on {
            On::Slot(patch) => self.play_on(n, patch),
            On::Atom(atom) => {
                let stage = self.stage;
                for &patch in stage.atom(atom) {
                    self.play_on(n, patch);
                }
            }
        }
    }

    /// `n` sent on `patch`, its seed the next, from the origin.
    fn play_on(&mut self, n: Note, patch: PatchId) {
        let seed = jodel_dsp::xorshift32(self.seed);
        let o = self.origin;
        let length = n.length.map(|l| match l {
            Time::Frame(f) => f,
            Time::Secs(s) => self.secs(s).max(1),
        });
        self.send(Command::At {
            frame: o.at + self.frames(n.at),
            tag: if n.tag == Tag::NONE {
                self.untagged
            } else {
                n.tag
            },
            cue: Cue::Note {
                patch,
                note: NoteOn {
                    note: n.pitch,
                    velocity: (n.velocity * o.gain).clamp(0.0, 1.0),
                    seed,
                    pan: (n.pan + o.pan).clamp(-1.0, 1.0),
                    shape: n.shape.clamp(-1.0, 1.0),
                    glide: n.glide,
                    level: self.level,
                    line: n.line,
                },
                length,
            },
        });
    }

    /// The held voices of `tag` let go at `at` (whatever their patch).
    pub(crate) fn release(&mut self, at: u64, tag: Tag) {
        self.send(Command::At {
            frame: at,
            tag,
            cue: Cue::Release,
        });
    }

    /// `beats` beats, in frames.
    pub(super) fn beats(&self, beats: f64) -> u64 {
        (beats * self.beat).round().max(0.0) as u64
    }

    /// `seconds` seconds, in frames.
    pub(super) fn secs(&self, seconds: f64) -> u64 {
        (seconds * self.rate).round().max(0.0) as u64
    }

    /// A number from the seed, 0 to 1.
    pub(super) fn unit(&mut self) -> f32 {
        jodel_synth::dsp::unit(self.seed)
    }

    /// The next seed of its own (a sound's part with a stream of its own:
    /// a hand's letters).
    pub(super) fn draw(&mut self) -> u32 {
        jodel_dsp::xorshift32(self.seed)
    }

    /// A pan anywhere in `-width` to `width`.
    pub(super) fn scatter(&mut self, width: f32) -> f32 {
        (2.0 * self.unit() - 1.0) * width
    }
}

/// The riser let go a breath before the hit at `hit` it led into.
pub(super) fn riser_lands(s: &mut Score, hit: u64) {
    let breath = s.secs(BREATH);
    s.release(hit.saturating_sub(breath), RISER);
}

/// The held sounds let go at `at`: the riser and the shimmer.
pub(super) fn let_go(s: &mut Score, at: u64) {
    s.release(at, RISER);
    s.release(at, SHIMMER);
}
