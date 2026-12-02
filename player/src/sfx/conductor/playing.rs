//! A moment played by the conductor ([`Conductor::play`]): where it
//! lands (the conductor's rule its file names), then its tracks in their
//! order, those of the tier it is played at, each note on its frame (the
//! hit, the track's start, the note's step and seconds, each counted in
//! frames by itself), pitched in the song's key, sent to the synth. A
//! note's seed is the next of the conductor's; what a note draws at
//! random (a degree, a pan) is drawn just before it, in that order.
//! Nothing here allocates: the book is read once, before.

use jodel_rhythm::grid::When;
use jodel_synth::{Commands, Tag};

use super::sounds::{self, Score, HIGH_NOTES};
use super::{Atom, Called, Conductor};
use crate::moment::{
    book, At, Climb, Clink, Degree, From, Keyless, Kind, Ladder, Lands, Len, Note, Part, Pour,
    Says, Scale, Shower, Trail,
};
use crate::tiers::{Landing, Tier};

/// A pickup needs this long before its hit, seconds; its notes before
/// the hit come this many beats after the event at least.
const PICKUP_MIN: f64 = 0.08;
const PICKUP_ROOM: f64 = 0.0625;

/// What a moment is played for: the event's frame, its tier (none: under
/// the first), its pan, how big it is (a word's size), the ladder's step
/// (a word's), how far its notes that rise rise (a count's), and whether
/// the word reaches a new rung.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cue {
    pub(crate) at: u64,
    pub(crate) tier: Option<Tier>,
    pub(crate) pan: f32,
    pub(crate) size: f32,
    pub(crate) ladder: i32,
    pub(crate) rise: i32,
    pub(crate) climbs: bool,
}

impl Cue {
    /// At `at`, at `tier`, nothing else.
    pub(crate) fn at(at: u64, tier: Option<Tier>) -> Cue {
        Cue {
            at,
            tier,
            pan: 0.0,
            size: 0.0,
            ladder: 0,
            rise: 0,
            climbs: false,
        }
    }
}

/// A moment played: where it landed and where it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Played {
    pub(crate) hit: u64,
    pub(crate) end: u64,
}

/// `beats` from `from` in frames (before it when negative).
fn shift(s: &Score, from: u64, beats: f64) -> u64 {
    if beats >= 0.0 {
        from + s.beats(beats)
    } else {
        from.saturating_sub(s.beats(-beats))
    }
}

/// Where a track at `at` starts from `hit`, bars of `bar` beats.
fn start(s: &Score, hit: u64, at: At, bar: u32) -> u64 {
    let f = shift(s, hit, at.bars * f64::from(bar));
    shift(s, f, at.steps / 4.0) + s.secs(at.secs)
}

/// The frame of `n` in a track starting at `from`.
fn frame(s: &Score, from: u64, n: &Note) -> u64 {
    shift(s, from, n.step / 4.0) + s.secs(n.secs)
}

/// `len` in frames, bars of `bar` beats.
fn held(s: &Score, len: Option<Len>, bar: u32) -> Option<u64> {
    len.map(|l| match l {
        Len::Steps(x) => s.beats(x / 4.0),
        Len::Bars(b) => s.beats(b * f64::from(bar)),
        Len::Secs(x) => s.secs(x),
    })
}

/// The note at `index` (from 0) of `scale` over the tonic at `register`
/// in the score's key, or with none what `keyless` says.
fn pitched(
    s: &Score,
    (scale, register): (Scale, i32),
    index: Option<i32>,
    keyless: Option<Keyless>,
) -> Option<f32> {
    match (s.key, index) {
        (Some(key), Some(i)) => {
            let home = key.home(register);
            Some(match scale {
                Scale::Diatonic => key.diatonic(i, home),
                Scale::Pentatonic => key.note(i, home),
                Scale::Chord => key.note(key.chord(i), home),
            })
        }
        (Some(_), None) => None,
        (None, _) => match keyless? {
            Keyless::Midi(m) => Some(m),
            Keyless::High => Some(HIGH_NOTES[index.unwrap_or(0).rem_euclid(4) as usize]),
        },
    }
}

/// `n`'s pitch in `part`, its degrees counted from `base` (from 0), risen
/// by `rise` where it rises; a degree drawn at random drawn here.
fn pitch(s: &mut Score, part: &Part, n: &Note, base: i32, rise: i32) -> Option<f32> {
    let rise = if n.rises { rise } else { 0 };
    let index = n.degree.map(|d| {
        let d = match d {
            Degree::Of(d) => d,
            Degree::Between(low, high) => low + (s.unit() * (high - low + 1) as f32) as i32,
        };
        d - 1 + base + rise
    });
    if let Some(p) = n.pitch {
        return Some(p + n.semitones);
    }
    let p = pitched(s, (part.scale, part.register), index, n.keyless)?;
    Some(p + n.semitones)
}

/// A note sent: `atom` at `at` on `pitch`, at `vel` and `pan`, held `len`
/// (none: as its patch holds it), with `tag` on `line`, and its echo.
#[allow(clippy::too_many_arguments)]
fn sound(
    s: &mut Score,
    at: u64,
    n: &Note,
    atom: Atom,
    (pitch, vel, pan): (f32, f32, f32),
    len: Option<u64>,
    tag: Tag,
) {
    let mut note = sounds::Note::new(at, atom, pitch)
        .vel(vel)
        .pan(pan)
        .tag(tag)
        .line(n.line);
    if let Some(len) = len {
        note = note.hold(len);
    }
    s.play(note);
    if let Some(e) = n.echo {
        let echo = sounds::Note::new(at + s.secs(e.secs), atom, pitch + e.semitones);
        s.play(echo.vel(e.vel * vel).pan(pan).tag(tag));
    }
}

/// A note's pan: drawn within its spread, else its own; the event's
/// added.
fn pan(s: &mut Score, n: &Note, cue: &Cue) -> f32 {
    let own = if n.spread > 0.0 {
        s.scatter(n.spread)
    } else {
        n.pan
    };
    own + cue.pan
}

/// The notes of `part` from `from`, played; the frame of the last.
fn notes(s: &mut Score, part: &Part, cue: &Cue, from: u64, bar: u32) -> Option<u64> {
    let mut last = None;
    for n in &part.notes {
        let pitch = pitch(s, part, n, 0, cue.rise);
        let pan = pan(s, n, cue);
        let vel = part.level * n.vel;
        let Some(pitch) = pitch.filter(|_| vel > 0.0) else {
            continue;
        };
        let at = frame(s, from, n);
        let atom = n.instrument.unwrap_or(part.instrument);
        let len = held(s, n.len, bar);
        sound(s, at, n, atom, (pitch, vel, pan), len, part.tag);
        last = Some(last.map_or(at, |l: u64| l.max(at)));
    }
    last
}

/// A pickup into `hit`: its first note at once, the others before the
/// hit where they come late enough; none with the hit too near.
fn pickup(s: &mut Score, part: &Part, cue: &Cue, hit: u64, bar: u32) {
    if hit < cue.at + s.secs(PICKUP_MIN) {
        return;
    }
    for (k, n) in part.notes.iter().enumerate() {
        let at = if k == 0 {
            cue.at + s.secs(n.secs)
        } else {
            frame(s, hit, n)
        };
        if k > 0 && at <= cue.at + s.beats(PICKUP_ROOM) {
            continue;
        }
        let pitch = pitch(s, part, n, 0, cue.rise);
        let pan = pan(s, n, cue);
        let vel = part.level * n.vel;
        let Some(pitch) = pitch.filter(|_| vel > 0.0) else {
            continue;
        };
        let atom = n.instrument.unwrap_or(part.instrument);
        let len = held(s, n.len, bar);
        sound(s, at, n, atom, (pitch, vel, pan), len, part.tag);
    }
}

/// A word's ladder: its notes over the ladder's step, louder by the
/// word's size; with no key on their keyless notes, as bright as the
/// step is high.
fn ladder(s: &mut Score, l: &Ladder, cue: &Cue, from: u64, bar: u32) {
    let big = cue.size.clamp(0.0, 1.0);
    let [b0, b1, b2] = l.bright;
    let bright = (b0 + b1 * cue.ladder as f32) * (1.0 + b2 * big);
    for n in &l.part.notes {
        let pitch = pitch(s, &l.part, n, cue.ladder, cue.rise);
        let pan = pan(s, n, cue);
        let vel = match s.key {
            Some(_) => l.part.level * (n.vel + n.size * big),
            None => l.part.level * (n.keyless_vel * bright),
        };
        let Some(pitch) = pitch.filter(|_| vel > 0.0) else {
            continue;
        };
        let at = frame(s, from, n);
        let atom = n.instrument.unwrap_or(l.part.instrument);
        let len = held(s, n.len, bar);
        sound(s, at, n, atom, (pitch, vel, pan), len, l.part.tag);
    }
}

/// Coins pouring from `from`.
fn shower(s: &mut Score, sh: &Shower, cue: &Cue, from: u64, bar: u32) {
    let beats = match sh.pour {
        Pour::Beats(b) => b,
        Pour::Bars(b) => b * bar,
    };
    let n = sh.per_beat * beats;
    let cycle = &sh.part.notes;
    for i in 0..n {
        let t = from + s.beats(f64::from(i) / f64::from(sh.per_beat));
        let thin = 1.0 - sh.thin * i as f32 / n.max(1) as f32;
        let k = (s.unit() * cycle.len() as f32) as usize;
        let pan = s.scatter(sh.spread) + cue.pan;
        let v = sh.vel * thin * ((1.0 - sh.jitter) + sh.jitter * s.unit());
        let coin = &cycle[k % cycle.len()];
        let Some(pitch) = pitch(s, &sh.part, coin, 0, cue.rise) else {
            continue;
        };
        let atom = coin.instrument.unwrap_or(sh.part.instrument);
        sound(s, t, coin, atom, (pitch, v, pan), None, sh.part.tag);
    }
}

/// The payout's climb from `from`, bars of `bar` beats.
fn climb(s: &mut Score, c: &Climb, from: u64, bar: u32) {
    let eighths = 2 * bar.saturating_sub(2).max(1);
    let times = (0..eighths)
        .map(|i| 0.5 * f64::from(i))
        .chain((0..c.sixteenths).map(|i| 0.5 * f64::from(eighths) + 0.25 * f64::from(i)));
    for (k, beats) in times.enumerate() {
        let k = k as i32;
        let t = from + s.beats(beats);
        let Some(note) = pitched(
            s,
            (Scale::Chord, c.part.register),
            Some(k),
            Some(Keyless::High),
        ) else {
            continue;
        };
        let vel = c.part.level * (c.vel + c.vel_step * k as f32);
        let bell = sounds::Note::new(t, c.part.instrument, note).vel(vel);
        s.play(bell.pan(c.pan + c.pan_step * k as f32).tag(c.part.tag));
    }
}

/// Glitter trailing a word on `at`: on the grid's next sixteenths (`first`
/// the first, `sixteenth` apart), each grain by chance.
fn trail(s: &mut Score, t: &Trail, (first, sixteenth): (u64, u64)) {
    let (low, high) = t.degree;
    for i in 0..t.count {
        let at = first + sixteenth * u64::from(i);
        if s.unit() < t.chance {
            let d = low - 1 + (s.unit() * (high - low + 1) as f32) as i32;
            let pan = 2.0 * t.spread * s.unit() - t.spread;
            let keyless = (!t.keyless.is_empty())
                .then(|| Keyless::Midi(t.keyless[i as usize % t.keyless.len()]));
            let Some(note) = pitched(s, (t.part.scale, t.part.register), Some(d), keyless) else {
                continue;
            };
            let grain = sounds::Note::new(at, t.part.instrument, note).vel(t.part.level * t.vel);
            s.play(grain.pan(pan).tag(t.part.tag));
        }
    }
}

impl Conductor {
    /// Where a moment for `at` lands by `lands`, and whether there is room
    /// for its lead-ins.
    pub(crate) fn landing(&self, at: u64, lands: Lands) -> (u64, bool) {
        match lands {
            Lands::Now => (at, true),
            Lands::Beat => (self.clock.land(at, When::Beat), true),
            Lands::Downbeat => (self.lands(at, Landing::Phrase), true),
            Lands::Payout => {
                let bar = self.clock.bar();
                let beat = self.clock.beat_len();
                let length = sounds::payout_beats(bar) * beat;
                let d = self.clock.land(at, When::Downbeat { length });
                let lead = (sounds::PAYOUT_LEAD * beat) as u64;
                let clear = d >= at + lead && self.clock.clear(d - lead, lead);
                let lead_len = (sounds::PAYOUT_LEAD * beat).round().max(0.0) as u64;
                (d, clear && d >= at + lead_len)
            }
        }
    }

    /// The moment at `place` in the theme's book played for `cue`: where
    /// it landed and where it ends.
    pub(crate) fn play(&mut self, out: &mut dyn Commands, place: usize, cue: Cue) -> Played {
        let landed = self.landing(cue.at, book(self.theme).at(place).lands);
        self.play_landed(out, place, cue, landed)
    }

    /// The same, landed already on `(hit, room)` (where its rule lands it).
    pub(crate) fn play_landed(
        &mut self,
        out: &mut dyn Commands,
        place: usize,
        cue: Cue,
        (hit, room): (u64, bool),
    ) -> Played {
        let m = book(self.theme).at(place);
        let bar = match m.lands {
            Lands::Payout => self.clock.bar().max(2),
            _ => self.clock.bar(),
        };
        let beats = |c: &Conductor, b: f64| (b * c.clock.beat_len()).round().max(0.0) as u64;
        let mut last = hit + beats(self, m.length / 4.0);
        let mut subs: Option<u64> = None;
        let end = |c: &Conductor, last: u64, subs: Option<u64>| {
            let own = last + beats(c, m.tail / 4.0);
            subs.map_or(own, |s| s.max(own))
        };
        for track in &m.tracks {
            if !track.tiers.has(cue.tier) {
                continue;
            }
            match &track.kind {
                Kind::Notes(part) => {
                    let mut s = self.score(out);
                    let from = start(&s, hit, part.at, bar);
                    let lead_in = part.at.bars < 0.0 || part.at.steps < 0.0;
                    if lead_in && !(room && from >= cue.at) {
                        continue;
                    }
                    let played = notes(&mut s, part, &cue, from, bar);
                    if let Some(t) = played.filter(|_| part.lasts) {
                        last = last.max(t);
                    }
                }
                Kind::Pickup(part) => pickup(&mut self.score(out), part, &cue, hit, bar),
                Kind::Ladder(l) => {
                    let mut s = self.score(out);
                    let from = start(&s, hit, l.part.at, bar);
                    ladder(&mut s, l, &cue, from, bar);
                }
                Kind::Clink(c) => self.clink(out, c, &cue),
                Kind::Trail(t) => {
                    if !cue.climbs {
                        let first = self.clock.next_step(cue.at + 1, 4);
                        let sixteenth = (self.clock.beat_len() / 4.0) as u64;
                        trail(&mut self.score(out), t, (first, sixteenth));
                    }
                }
                Kind::Shower(sh) => {
                    let mut s = self.score(out);
                    let from = start(&s, hit, sh.part.at, bar);
                    shower(&mut s, sh, &cue, from, bar);
                }
                Kind::Climb(c) => {
                    let mut s = self.score(out);
                    let from = start(&s, hit, c.part.at, bar);
                    climb(&mut s, c, from, bar);
                }
                Kind::Call(says) => {
                    if let Some(tier) = cue.tier {
                        let called = match says {
                            Says::Name => Called::Name(tier),
                            Says::Times => Called::Times(tier),
                        };
                        self.announce(out, cue.at, hit, called);
                    }
                }
                Kind::Moment(sub) => {
                    let at = match sub.from {
                        From::Now => cue.at,
                        From::End => end(self, last, subs),
                    };
                    let played = self.play(out, sub.index, Cue { at, ..cue });
                    if sub.from == From::Now {
                        subs = Some(subs.map_or(played.end, |s| s.max(played.end)));
                    }
                }
            }
        }
        Played {
            hit,
            end: end(self, last, subs),
        }
    }

    /// A clink on the word at `cue`, its note the next in turn: softer
    /// when it comes thick, none while a stinger rings.
    fn clink(&mut self, out: &mut dyn Commands, c: &Clink, cue: &Cue) {
        if cue.at < self.quiet_until {
            return;
        }
        let second = f64::from(self.rate);
        let thick = (self.last_clink)
            .is_some_and(|t| cue.at.saturating_sub(t) < (c.within * second) as u64);
        let level = if thick { c.thick } else { c.part.level };
        let n = &c.part.notes[self.clinks % c.part.notes.len()];
        let mut s = self.score(out);
        if let Some(pitch) = pitch(&mut s, &c.part, n, 0, cue.rise) {
            let pan = pan(&mut s, n, cue);
            let atom = n.instrument.unwrap_or(c.part.instrument);
            let at = frame(&s, cue.at, n);
            sound(
                &mut s,
                at,
                n,
                atom,
                (pitch, level * n.vel, pan),
                None,
                c.part.tag,
            );
        }
        self.clinks += 1;
        self.last_clink = Some(cue.at);
    }
}
