//! A moment played by the conductor ([`Conductor::play`]): where it
//! lands (the conductor's rule its file names), then its tracks in their
//! order, those of the tier it is played at, each note on its frame (the
//! hit, the track's start in bars, ticks and seconds, the note's step or
//! seconds, each counted in frames by itself), pitched in the song's key,
//! sent to the synth ([`strike`]). A track starting before the hit (a
//! lead-in) plays only where it starts at or after the event and the
//! landing rule found room for it. A note's seed is the next of the
//! conductor's; what a note draws at random (a degree, a pan) is drawn
//! just before it, in that order. Nothing here allocates: the book is
//! read once, before.

use jodel_rhythm::grid::When as Grid;
use jodel_synth::{Commands, Tag};

use super::sounds::{self, Score, HIGH_NOTES};
use super::{Atom, Called, Conductor};
use crate::moment::{
    book, Climb, Clink, Degree, Echo, From, Keyless, KeylessWord, Ladder, Lands, Len, Note, Notes,
    Says, Scale, Shower, TagName, Time, Track, Trail, When, TICKS,
};
use crate::tiers::{Landing, Tier};

/// A pickup needs this long before its hit, seconds; its notes before
/// the hit come this many beats after the event at least.
const PICKUP_MIN: f64 = 0.08;
const PICKUP_ROOM: f64 = 0.0625;

/// What a moment is played for: the event's frame, its tier (none: under
/// the first), its pan, how big it is (a word's size), the ladder's step
/// (a word's), how far its tracks that rise rise (a count's).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cue {
    pub(crate) at: u64,
    pub(crate) tier: Option<Tier>,
    pub(crate) pan: f32,
    pub(crate) size: f32,
    pub(crate) ladder: i32,
    pub(crate) rise: i32,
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
        }
    }
}

/// A moment played: where it landed and where it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Played {
    pub(crate) hit: u64,
    pub(crate) end: u64,
}

/// Ticks in beats.
fn ticks(t: i32) -> f64 {
    f64::from(t) / f64::from(TICKS) / 4.0
}

/// `beats` from `from` in frames (before it when negative).
fn shift(s: &Score, from: u64, beats: f64) -> u64 {
    if beats >= 0.0 {
        from + s.beats(beats)
    } else {
        from.saturating_sub(s.beats(-beats))
    }
}

/// Where a track starts from `hit`: `bars` of `bar` beats, `at` ticks
/// and `secs` seconds on, each counted in frames by itself.
fn start(s: &Score, hit: u64, (bars, at, secs): (i32, i32, f64), bar: u32) -> u64 {
    let f = shift(s, hit, f64::from(bars) * f64::from(bar));
    shift(s, f, ticks(at)) + s.secs(secs)
}

/// The note at `index` (from 0) of `scale` over the tonic at `register`
/// in the score's key; with none what `keyless` says for the `k`-th note
/// of its track.
fn pitched(
    s: &Score,
    (scale, register): (Scale, i32),
    index: i32,
    (keyless, k): (&Keyless, usize),
) -> Option<f32> {
    match s.key {
        Some(key) => {
            let home = key.home(register);
            Some(match scale {
                Scale::Diatonic => key.diatonic(index, home),
                Scale::Pentatonic => key.note(index, home),
                Scale::Chord => key.note(key.chord(index), home),
            })
        }
        None => match keyless {
            Keyless::Word(KeylessWord::None) => None,
            Keyless::Word(KeylessWord::Chord) => {
                let high = HIGH_NOTES[index.rem_euclid(4) as usize];
                Some(high + (register - 60) as f32)
            }
            Keyless::Midi(m) => Some(*m as f32),
            Keyless::Cycle(c) => Some(c[k % c.len()] as f32),
        },
    }
}

/// A degree's place in the scale (from 0), one drawn at random drawn here.
fn index(s: &mut Score, d: Degree) -> i32 {
    match d {
        Degree::Of(d) => d - 1,
        Degree::Between([low, high]) => low - 1 + (s.unit() * (high - low + 1) as f32) as i32,
    }
}

/// A note struck: `atom` at `at` on `pitch`, at `vel` and `pan`, held
/// `len` (none: as its patch holds it), with `tag` on `line`, and its
/// echo after it.
fn strike(
    s: &mut Score,
    (at, atom): (u64, Atom),
    (pitch, vel, pan): (f32, f32, f32),
    (len, tag, line): (Option<u64>, Tag, u8),
    echo: Option<Echo>,
) {
    let mut note = sounds::Note::new(at, atom, pitch)
        .vel(vel)
        .pan(pan)
        .tag(tag)
        .line(line);
    if let Some(len) = len {
        note = note.hold(len);
    }
    s.play(note);
    if let Some(e) = echo {
        let echo = sounds::Note::new(at + s.secs(e.secs), atom, pitch + e.semitones as f32);
        s.play(echo.vel(e.vel as f32 * vel).pan(pan).tag(tag));
    }
}

fn tag(t: Option<TagName>) -> Tag {
    t.map_or(Tag::NONE, TagName::tag)
}

/// A note's pan: drawn within the track's spread, else its own; the
/// event's added.
fn pan(s: &mut Score, spread: f64, own: f64, cue: &Cue) -> f32 {
    let own = if spread > 0.0 {
        s.scatter(spread as f32)
    } else {
        own as f32
    };
    own + cue.pan
}

/// `n` (the `k`-th of `t`) on its frame from the track's start `from`,
/// struck; its frame, if it was.
fn note(
    s: &mut Score,
    t: &Notes,
    (k, n): (usize, &Note),
    cue: &Cue,
    (from, bar): (u64, u32),
) -> Option<u64> {
    let rise = if t.rises { cue.rise } else { 0 };
    let index = n.degree.map(|d| index(s, d) + rise);
    let pan = pan(s, t.spread, n.pan, cue);
    let vel = t.level as f32 * n.vel as f32;
    let pitch = match index {
        Some(i) => pitched(s, (t.scale, t.register), i, (&t.keyless, k))?,
        None => t.drum? as f32,
    } + n.detune as f32;
    if vel <= 0.0 {
        return None;
    }
    let at = match t.time {
        Time::Grid => shift(s, from, ticks(n.step)),
        Time::Secs => from + s.secs(n.secs),
    };
    let len = match (n.len, n.hold) {
        (Some(Len::Ticks(l)), _) => Some(s.beats(ticks(l))),
        (Some(Len::Bars { bars }), _) => Some(s.beats(bars * f64::from(bar))),
        (None, Some(h)) => Some(s.secs(h)),
        (None, None) => None,
    };
    let atom = n.instrument.unwrap_or(t.instrument).0;
    strike(
        s,
        (at, atom),
        (pitch, vel, pan),
        (len, tag(t.tag), n.line),
        t.echo,
    );
    Some(at)
}

/// A pickup into `hit`: its first note at once, the others before the
/// hit where they come late enough; none with the hit too near.
fn pickup(s: &mut Score, t: &Notes, cue: &Cue, (hit, bar): (u64, u32)) {
    if hit < cue.at + s.secs(PICKUP_MIN) {
        return;
    }
    for (k, n) in t.notes.iter().enumerate() {
        let at = if k == 0 {
            cue.at
        } else {
            shift(s, hit, ticks(n.step))
        };
        if k > 0 && at <= cue.at + s.beats(PICKUP_ROOM) {
            continue;
        }
        note(s, t, (k, &Note { step: 0, ..*n }), cue, (at, bar));
    }
}

/// A word's ladder: its notes over the ladder's step, louder by the
/// word's size; with no key on its keyless note, as bright as the step is
/// high.
fn ladder(s: &mut Score, l: &Ladder, cue: &Cue, from: u64) {
    let big = cue.size.clamp(0.0, 1.0);
    let [b0, b1, b2] = l.bright.map(|b| b as f32);
    let bright = (b0 + b1 * cue.ladder as f32) * (1.0 + b2 * big);
    for (k, n) in l.notes.iter().enumerate() {
        let index = n.degree - 1 + cue.ladder;
        let Some(pitch) = pitched(s, (l.scale, l.register), index, (&l.keyless, k)) else {
            continue;
        };
        let vel = match s.key {
            Some(_) => n.vel as f32 + l.size as f32 * big,
            None => l.keyless_vel as f32 * bright,
        };
        if vel > 0.0 {
            strike(
                s,
                (from, l.instrument.0),
                (pitch, vel, cue.pan),
                (None, Tag::NONE, 0),
                None,
            );
        }
    }
}

/// Coins pouring from `from`, bars of `bar` beats.
fn shower(s: &mut Score, sh: &Shower, cue: &Cue, (from, bar): (u64, u32)) {
    let beats = if sh.bars > 0 { sh.bars * bar } else { sh.beats };
    let n = sh.per_beat * beats;
    let (thin, jitter) = (sh.thin as f32, sh.jitter as f32);
    for i in 0..n {
        let t = from + s.beats(f64::from(i) / f64::from(sh.per_beat));
        let thinned = 1.0 - thin * i as f32 / n.max(1) as f32;
        let k = (s.unit() * sh.degrees.len() as f32) as usize;
        let pan = s.scatter(sh.spread as f32) + cue.pan;
        let v = sh.vel as f32 * thinned * ((1.0 - jitter) + jitter * s.unit());
        let degree = sh.degrees[k % sh.degrees.len()];
        let atom = sh.instruments[k % sh.instruments.len()].0;
        let place = (sh.scale, sh.register);
        if let Some(pitch) = pitched(s, place, degree - 1, (&sh.keyless, k)) {
            strike(s, (t, atom), (pitch, v, pan), (None, tag(sh.tag), 0), None);
        }
    }
}

/// The payout's climb from `from`, bars of `bar` beats.
fn climb(s: &mut Score, c: &Climb, from: u64, bar: u32) {
    let eighths = 2 * bar.saturating_sub(2).max(1);
    let times = (0..eighths)
        .map(|i| 0.5 * f64::from(i))
        .chain((0..c.sixteenths).map(|i| 0.5 * f64::from(eighths) + 0.25 * f64::from(i)));
    for (k, beats) in times.enumerate() {
        let i = k as i32;
        let Some(note) = pitched(s, (c.scale, c.register), i, (&c.keyless, k)) else {
            continue;
        };
        let vel = c.vel as f32 + c.vel_step as f32 * i as f32;
        let pan = c.pan as f32 + c.pan_step as f32 * i as f32;
        let at = from + s.beats(beats);
        strike(
            s,
            (at, c.instrument.0),
            (note, vel, pan),
            (None, tag(c.tag), 0),
            None,
        );
    }
}

/// Glitter trailing a word: on the grid's next sixteenths (`first` the
/// first, `sixteenth` apart), each grain by chance.
fn trail(s: &mut Score, t: &Trail, (first, sixteenth): (u64, u64)) {
    let [low, high] = t.degree;
    let spread = t.spread as f32;
    for i in 0..t.count {
        let at = first + sixteenth * u64::from(i);
        if s.unit() < t.chance as f32 {
            let d = low - 1 + (s.unit() * (high - low + 1) as f32) as i32;
            let pan = 2.0 * spread * s.unit() - spread;
            let place = (t.scale, t.register);
            if let Some(note) = pitched(s, place, d, (&t.keyless, i as usize)) {
                let vel = t.vel as f32;
                strike(
                    s,
                    (at, t.instrument.0),
                    (note, vel, pan),
                    (None, tag(t.tag), 0),
                    None,
                );
            }
        }
    }
}

/// Where a track starts from the hit (bars, ticks, seconds), if it has a
/// start of its own.
fn offset(t: &Track) -> (i32, i32, f64) {
    match t {
        Track::Notes(n) | Track::Pickup(n) => (n.at_bars, n.at, n.at_secs),
        Track::Shower(s) => (s.at_bars, s.at, 0.0),
        _ => (0, 0, 0.0),
    }
}

/// Whether a track plays with the key as it is known.
fn keyed(t: &Track, key: bool) -> bool {
    let when = match t {
        Track::Notes(n) | Track::Pickup(n) => n.when,
        Track::Ladder(l) => l.when,
        _ => When::Always,
    };
    when == When::Always || !key
}

impl Conductor {
    /// Where a moment for `at` lands by `lands`, and whether there is room
    /// for its lead-ins.
    pub(crate) fn landing(&self, at: u64, lands: Lands) -> (u64, bool) {
        match lands {
            Lands::Now => (at, true),
            Lands::Beat => (self.clock.land(at, Grid::Beat), true),
            Lands::Downbeat => (self.lands(at, Landing::Phrase), true),
            Lands::Payout => {
                let bar = self.clock.bar();
                let beat = self.clock.beat_len();
                let length = sounds::payout_beats(bar) * beat;
                let d = self.clock.land(at, Grid::Downbeat { length });
                // Its lead-in's beat, clear of the singing.
                let lead = (sounds::PAYOUT_LEAD * beat).round() as u64;
                (d, d >= at + lead && self.clock.clear(d - lead, lead))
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
        let beats = |c: &Conductor, t: i32| (ticks(t) * c.clock.beat_len()).round().max(0.0) as u64;
        let mut last = hit + beats(self, m.length);
        let mut subs: Option<u64> = None;
        let end = |c: &Conductor, last: u64, subs: Option<u64>| {
            let own = last + beats(c, m.tail);
            subs.map_or(own, |s| s.max(own))
        };
        for track in &m.tracks {
            if !track.tiers().has(cue.tier) || !keyed(track, self.key.is_some()) {
                continue;
            }
            // Where it starts; a lead-in only where there is room.
            let (bars, at, secs) = offset(track);
            let from = start(&self.score(out), hit, (bars, at, secs), bar);
            if (bars < 0 || at < 0) && !(room && from >= cue.at) {
                continue;
            }
            match track {
                Track::Notes(t) => {
                    let mut s = self.score(out);
                    for kn in t.notes.iter().enumerate() {
                        let struck = note(&mut s, t, kn, &cue, (from, bar));
                        if let Some(at) = struck.filter(|_| t.lasts) {
                            last = last.max(at);
                        }
                    }
                }
                Track::Pickup(t) => pickup(&mut self.score(out), t, &cue, (hit, bar)),
                Track::Ladder(l) => ladder(&mut self.score(out), l, &cue, from),
                Track::Clink(c) => self.clink(out, c, &cue),
                Track::Trail(t) => {
                    let first = self.clock.next_step(cue.at + 1, 4);
                    let sixteenth = (self.clock.beat_len() / 4.0) as u64;
                    trail(&mut self.score(out), t, (first, sixteenth));
                }
                Track::Shower(sh) => shower(&mut self.score(out), sh, &cue, (from, bar)),
                Track::Climb(c) => climb(&mut self.score(out), c, from, bar),
                Track::Call(c) => {
                    if let Some(tier) = cue.tier {
                        let called = match c.says {
                            Says::Name => Called::Name(tier),
                            Says::Times => Called::Times(tier),
                        };
                        self.announce(out, cue.at, hit, called);
                    }
                }
                Track::Moment(sub) => {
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

    /// A clink on the word at `cue`, the next coin in turn: softer when it
    /// comes thick, none while a stinger rings.
    fn clink(&mut self, out: &mut dyn Commands, c: &Clink, cue: &Cue) {
        if cue.at < self.quiet_until {
            return;
        }
        let second = f64::from(self.rate);
        let thick = (self.last_clink)
            .is_some_and(|t| cue.at.saturating_sub(t) < (c.within * second) as u64);
        let level = if thick { c.thick } else { c.level } as f32;
        let k = self.clinks;
        let mut s = self.score(out);
        let degree = c.degrees[k % c.degrees.len()];
        if let Some(pitch) = pitched(&s, (c.scale, c.register), degree - 1, (&c.keyless, k)) {
            let atom = c.instruments[k % c.instruments.len()].0;
            strike(
                &mut s,
                (cue.at, atom),
                (pitch, level, cue.pan),
                (None, Tag::NONE, 0),
                c.echo,
            );
        }
        self.clinks += 1;
        self.last_clink = Some(cue.at);
    }
}
