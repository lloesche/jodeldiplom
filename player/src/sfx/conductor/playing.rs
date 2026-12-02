//! A moment played by the conductor ([`Conductor::play`]): where it
//! lands (the conductor's rule its file names), then its tracks in their
//! order, those of the tier it is played at, each note on its frame (the
//! hit or the event, the track's start in bars, ticks and seconds, the
//! note's step or seconds, each counted in frames by itself), pitched in
//! the song's key, sent to the synth ([`strike`]). A track starting before
//! the hit (a lead-in) plays only where it starts at or after the event
//! and the landing rule found room for it; one counted from the event
//! only where the hit comes [`LEAD_MIN`] after it.
//!
//! Each note's variations (its seed on the synth, what it draws at
//! random: a degree, a pan, a coin) come from a seed of its own, a hash of
//! the event's count, the moment's place, the track's and the note's
//! ([`seed`]): a note sounds the same whatever is played before it.
//! Nothing here allocates: the book is read once, before.

use jodel_rhythm::grid::When as Grid;
use jodel_synth::{Commands, Tag};

use super::sounds::{self, Score, HIGH_NOTES};
use super::{Atom, Called, Conductor};
use crate::moment::{
    book, Anchor, Climb, Clink, Degree, Echo, Follows, From, Keyless, KeylessWord, Lands, Len,
    Note, Notes, Says, Scale, Shower, TagName, Time, Track, Trail, When, LEAD_MIN, TICKS,
};
use crate::tiers::{Landing, Tier};

/// What a moment is played for: the event's frame, its tier (none: under
/// the first), its pan, how big it is (a word's size), the ladder's step
/// (a word's), the moment's count (how far notes following it go up).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cue {
    pub(crate) at: u64,
    pub(crate) tier: Option<Tier>,
    pub(crate) pan: f32,
    pub(crate) size: f32,
    pub(crate) ladder: i32,
    pub(crate) count: i32,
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
            count: 0,
        }
    }
}

/// A moment played: where it landed and where it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Played {
    pub(crate) hit: u64,
    pub(crate) end: u64,
}

/// Where a note is in what is played: the event's count, the moment's
/// place in the book, its track's in the moment, its own in the track.
#[derive(Clone, Copy, Debug)]
struct Whose {
    event: u32,
    moment: usize,
    track: usize,
}

/// The seed of note `note` of `w` (never 0: the generator's stream would
/// stay there).
fn seed(w: Whose, note: usize) -> u32 {
    let mut x = (u64::from(w.event) << 32)
        ^ ((w.moment as u64) << 24)
        ^ ((w.track as u64) << 12)
        ^ note as u64;
    // SplitMix64's finish.
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as u32) | 1
}

/// The seed of a sound played alone (the announcer called out), its
/// event's count vent.
pub(crate) fn seed_alone(event: u32) -> u32 {
    seed(
        Whose {
            event,
            moment: usize::MAX >> 40,
            track: 0,
        },
        0,
    )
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

/// Where a track starts from `from`: `bars` of `bar` beats, `at` ticks
/// and `secs` seconds on, each counted in frames by itself.
fn start(s: &Score, from: u64, (bars, at, secs): (i32, i32, f64), bar: u32) -> u64 {
    let f = shift(s, from, f64::from(bars) * f64::from(bar));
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

/// `n` (the `k`-th of `t`) on its frame from the track's start `from`,
/// struck where it plays at the cue's tier; its frame, if it was.
fn note(
    s: &mut Score,
    (t, w): (&Notes, Whose),
    (k, n): (usize, &Note),
    cue: &Cue,
    (from, bar): (u64, u32),
) -> Option<u64> {
    if n.tiers.is_some_and(|c| !c.has(cue.tier)) {
        return None;
    }
    *s.seed = seed(w, k);
    let base = match t.follows {
        Follows::None => 0,
        Follows::Ladder => cue.ladder,
        Follows::Count => cue.count,
    };
    let index = n.degree.map(|d| index(s, d) + base);
    let pan = if t.spread > 0.0 {
        s.scatter(t.spread as f32)
    } else {
        n.pan as f32
    } + cue.pan;
    let big = cue.size.clamp(0.0, 1.0);
    let level = t.level as f32 * t.tier_level.map_or(1.0, |l| l.at(cue.tier)) as f32;
    let vel = match (s.key, t.bright) {
        // The ladder with no key: as bright as its step is high.
        (None, Some([a, b, c])) => {
            let bright = (a as f32 + b as f32 * cue.ladder as f32) * (1.0 + c as f32 * big);
            level * n.vel as f32 * bright
        }
        _ => level * (n.vel as f32 + t.size as f32 * big),
    };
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
    strike(
        s,
        (at, t.instrument.0),
        (pitch, vel, pan),
        (len, tag(t.tag), n.line),
        t.echo,
    );
    Some(at)
}

/// Coins pouring from `from`, bars of `bar` beats.
fn shower(s: &mut Score, (sh, w): (&Shower, Whose), cue: &Cue, (from, bar): (u64, u32)) {
    let beats = if sh.bars > 0 { sh.bars * bar } else { sh.beats };
    let n = sh.per_beat * beats;
    let (thin, jitter) = (sh.thin as f32, sh.jitter as f32);
    for i in 0..n {
        *s.seed = seed(w, i as usize);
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
fn climb(s: &mut Score, (c, w): (&Climb, Whose), from: u64, bar: u32) {
    let eighths = 2 * bar.saturating_sub(2).max(1);
    let times = (0..eighths)
        .map(|i| 0.5 * f64::from(i))
        .chain((0..c.sixteenths).map(|i| 0.5 * f64::from(eighths) + 0.25 * f64::from(i)));
    for (k, beats) in times.enumerate() {
        *s.seed = seed(w, k);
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
fn trail(s: &mut Score, (t, w): (&Trail, Whose), (first, sixteenth): (u64, u64)) {
    let [low, high] = t.degree;
    let spread = t.spread as f32;
    for i in 0..t.count {
        *s.seed = seed(w, i as usize);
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

/// What a track's start is counted from, and from there (bars, ticks,
/// seconds).
fn offset(t: &Track) -> (Anchor, (i32, i32, f64)) {
    match t {
        Track::Notes(n) => (n.anchor, (n.at_bars, n.at, n.at_secs)),
        Track::Shower(s) => (Anchor::Hit, (s.at_bars, s.at, 0.0)),
        _ => (Anchor::Hit, (0, 0, 0.0)),
    }
}

/// Whether a track plays with the key as it is known.
fn keyed(t: &Track, key: bool) -> bool {
    match t {
        Track::Notes(n) => n.when == When::Always || !key,
        _ => true,
    }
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
        let lead_min = (LEAD_MIN * f64::from(self.rate)).round() as u64;
        for (ti, track) in m.tracks.iter().enumerate() {
            if !track.tiers().has(cue.tier) || !keyed(track, self.key.is_some()) {
                continue;
            }
            let w = Whose {
                event: self.events,
                moment: place,
                track: ti,
            };
            // Where it starts: from the hit, or (leading in) the event
            // where the hit is far enough; a lead-in only where there is
            // room.
            let (anchor, (bars, at, secs)) = offset(track);
            let origin = match anchor {
                Anchor::Hit => hit,
                Anchor::Event if hit >= cue.at + lead_min => cue.at,
                Anchor::Event => continue,
            };
            let from = start(&self.score(out), origin, (bars, at, secs), bar);
            if (bars < 0 || at < 0) && !(room && from >= cue.at) {
                continue;
            }
            match track {
                Track::Notes(t) => {
                    let mut s = self.score(out);
                    for kn in t.notes.iter().enumerate() {
                        let struck = note(&mut s, (t, w), kn, &cue, (from, bar));
                        if let Some(at) = struck.filter(|_| t.lasts) {
                            last = last.max(at);
                        }
                    }
                }
                Track::Clink(c) => self.clink(out, (c, w), &cue),
                Track::Trail(t) => {
                    let first = self.clock.next_step(cue.at + 1, 4);
                    let sixteenth = (self.clock.beat_len() / 4.0) as u64;
                    trail(&mut self.score(out), (t, w), (first, sixteenth));
                }
                Track::Shower(sh) => shower(&mut self.score(out), (sh, w), &cue, (from, bar)),
                Track::Climb(c) => climb(&mut self.score(out), (c, w), from, bar),
                Track::Call(c) => {
                    if let Some(tier) = cue.tier {
                        let called = match c.says {
                            Says::Name => Called::Name(tier),
                            Says::Times => Called::Times(tier),
                        };
                        self.seed = seed(w, 0);
                        self.call_out(out, cue.at, hit, called);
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
    fn clink(&mut self, out: &mut dyn Commands, (c, w): (&Clink, Whose), cue: &Cue) {
        if cue.at < self.quiet_until {
            return;
        }
        let second = f64::from(self.rate);
        let thick = (self.last_clink)
            .is_some_and(|t| cue.at.saturating_sub(t) < (c.within * second) as u64);
        let level = if thick { c.thick } else { c.level } as f32;
        let k = self.clinks;
        let mut s = self.score(out);
        *s.seed = seed(w, 0);
        let degree = c.degrees[k % c.degrees.len()];
        if let Some(pitch) = pitched(&s, (c.scale, c.register), degree - 1, (&c.keyless, k)) {
            let atom = c.instruments[k % c.instruments.len()].0;
            let at = (cue.at, atom);
            strike(
                &mut s,
                at,
                (pitch, level, cue.pan),
                (None, Tag::NONE, 0),
                c.echo,
            );
        }
        self.clinks += 1;
        self.last_clink = Some(cue.at);
    }
}
