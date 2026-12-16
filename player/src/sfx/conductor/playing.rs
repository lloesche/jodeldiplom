//! A jingle played by the conductor ([`Conductor::play`]): where it lands
//! (the conductor's rule its file names), then its tracks in their order
//! (those a preview asks for: [`Filter`]), each note on its frame (the hit
//! or the event, the track's start in bars, ticks and seconds, the note's
//! step or seconds, each counted in frames by itself), pitched in the
//! song's key (its degrees moved by the event's transpose where its track
//! follows it), sent to the synth on the slots the stage found for its
//! instrument ([`strike`]). A track starting before the hit (a lead-in)
//! plays only where it starts at or after the event and the landing rule
//! found room for it; one counted from the event only where the hit comes
//! [`LEAD_MIN`] after it. A preview ([`Conductor::preview`]) cues its
//! event early enough for both, with room.
//!
//! Each note's variations (its seed on the synth, what it draws at
//! random: a degree, a pan, a coin) come from a seed of its own, a hash of
//! the event's count, the jingle's key (its seed: [`crate::jingle::Jingle::key`]), its track's
//! identity (its kind, name and instrument: [`crate::jingle::Keys`]) and
//! the note's place in the track ([`seed`]): a note sounds the same
//! whatever else is played, and a track added or moved elsewhere changes
//! no other's. Nothing here allocates: the stage is made once, before, and
//! held.

use jodel_rhythm::grid::When as Grid;
use jodel_synth::{Commands, Tag};

use super::key::Pentatonic;
use super::sounds::{self, On, Score, HIGH_NOTES, PAYOUT_MIN_BAR};
use super::Conductor;
use crate::jingle::axis::MS;
use crate::jingle::{
    beats, hash, Anchor, Climb, Clink, Degree, Echo, From, Jingle, Keyless, KeylessWord, Lands,
    Len, Note, Notes, Scale, Shower, TagName, Time, Track, Trail, When, LEAD_MIN, TICKS,
};
use crate::tiers::Landing;
use jodel_synth::PatchId;

/// What a jingle is played for: the event's frame, its pan, how big it is
/// (a word's size), its transpose (scale steps the tracks that follow it
/// go up: a word's step up the ladder, a count's tick).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cue {
    pub(crate) at: u64,
    pub(crate) pan: f32,
    pub(crate) size: f32,
    pub(crate) transpose: i32,
}

impl Cue {
    /// At `at`, nothing else.
    pub(crate) fn at(at: u64) -> Cue {
        Cue {
            at,
            pan: 0.0,
            size: 0.0,
            transpose: 0,
        }
    }
}

/// Some of a jingle's tracks, by their places: of the first [`TrackMask::SOLOS`]
/// alone (a jingle has no more: [`crate::jingle::MOST_TRACKS`]), or all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackMask(u64);

impl TrackMask {
    /// How many tracks one can be picked out of.
    pub const SOLOS: usize = crate::jingle::MOST_TRACKS;

    /// Every track.
    pub const ALL: TrackMask = TrackMask(u64::MAX);

    /// Track `k` alone (`k` under [`TrackMask::SOLOS`]; past them, every
    /// track: one past them is never picked out).
    pub fn only(k: usize) -> TrackMask {
        debug_assert!(k < TrackMask::SOLOS, "track {k} of {}", TrackMask::SOLOS);
        1u64.checked_shl(k as u32).map_or(TrackMask::ALL, TrackMask)
    }

    /// Whether it has track `k`.
    pub fn has(self, k: usize) -> bool {
        self == TrackMask::ALL || (k < TrackMask::SOLOS && self.0 & (1 << k) != 0)
    }

    /// The tracks `tracks` (those under [`TrackMask::SOLOS`]); none: none
    /// plays.
    pub fn of(tracks: impl IntoIterator<Item = usize>) -> TrackMask {
        let bits = (tracks.into_iter())
            .filter(|&k| k < TrackMask::SOLOS)
            .fold(0, |bits, k| bits | 1 << k);
        TrackMask(bits)
    }
}

// A track's bit in a mask's word.
const _: () = assert!(TrackMask::SOLOS <= u64::BITS as usize);

/// From what instant of a jingle a preview plays ([`Filter`]): found as a
/// frame where the jingle lands, every note and track then held to it by
/// its own frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Since {
    /// From the earliest lead-in: all of it.
    All,
    /// From so many ticks from its hit (an editor's bars, of four beats).
    Tick(i32),
    /// From so many milliseconds into track `track`'s own time (from its
    /// start: a track timed by seconds').
    Track {
        /// The track.
        track: usize,
        /// Milliseconds from its start.
        ms: i32,
    },
    /// From this frame: the instant found already (what a jingle played
    /// inside one is played from).
    Frame(u64),
}

/// What of a jingle a preview plays: some of its tracks (or all), and
/// what starts at or after an instant ([`Since`]): a note by its own
/// frame, any other track by the frame it starts on; the jingles played
/// inside it from the same instant. The game plays all of it
/// ([`Filter::ALL`], lead-ins before the hit too).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Filter {
    /// The tracks played.
    pub tracks: TrackMask,
    /// The instant before which nothing plays.
    pub from: Since,
}

impl Default for Filter {
    fn default() -> Filter {
        Filter::ALL
    }
}

impl Filter {
    /// All of it: every track, from the earliest lead-in.
    pub const ALL: Filter = Filter {
        tracks: TrackMask::ALL,
        from: Since::All,
    };

    /// Whether track `k` plays.
    fn plays(self, k: usize) -> bool {
        self.tracks.has(k)
    }
}

/// A jingle played: where it landed and where it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Played {
    pub(crate) hit: u64,
    pub(crate) end: u64,
}

/// Where a note is in what is played: the event's count, the jingle's
/// key (its seed's), its track's (its identity's).
#[derive(Clone, Copy, Debug)]
struct Whose {
    event: u32,
    jingle: u64,
    track: u64,
}

/// The seed of note `note` of `w` (never 0: the generator's stream would
/// stay there).
fn seed(w: Whose, note: usize) -> u32 {
    let mut x = u64::from(w.event).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ w.jingle.rotate_left(17)
        ^ w.track.rotate_left(41)
        ^ (note as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    // SplitMix64's finish.
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as u32) | 1
}

/// The seed of the announcer called out alone (not in a jingle), its
/// event's count `event`: a domain of its own, no jingle's name.
pub(crate) fn announcer_seed(event: u32) -> u32 {
    let w = Whose {
        event,
        jingle: hash(&["the announcer, called alone"]),
        track: 0,
    };
    seed(w, 0)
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
    shift(s, f, beats(at)) + s.secs(secs)
}

/// The chord tone (from 0: the tonic, the third, the fifth, the octave …)
/// that place `index` (from 0) of `scale` is, if it is one.
fn chord_tone(scale: Scale, index: i32) -> Option<i32> {
    match scale {
        Scale::Chord => Some(index),
        Scale::Diatonic => {
            let tone = match index.rem_euclid(7) {
                0 => 0,
                2 => 1,
                4 => 2,
                _ => return None,
            };
            Some(3 * index.div_euclid(7) + tone)
        }
        Scale::Pentatonic => None,
    }
}

/// The note at `index` (from 0) of `scale` over the tonic at `register`
/// in `key`; with none what `keyless` says for the `k`-th note of its
/// track.
fn pitch(
    key: Option<Pentatonic>,
    (scale, register): (Scale, i32),
    index: i32,
    (keyless, k): (&Keyless, usize),
) -> Option<f32> {
    match key {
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
                let tone = chord_tone(scale, index)?;
                Some(HIGH_NOTES[tone.rem_euclid(4) as usize])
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

/// The pitch note `k` of the track of notes `t` sounds at, heard alone
/// (an editor's note pressed): as [`note`] pitches it, in `key`,
/// `transpose` degrees up where the track follows one, a degree drawn
/// from a range its lowest; none where it sounds at no pitch.
pub fn note_pitch(
    t: &Notes,
    k: usize,
    key: &jodel_rhythm::key::Key,
    transpose: i32,
) -> Option<f32> {
    let n = t.notes.get(k)?;
    let base = if t.transposes { transpose } else { 0 };
    let index = n.degree.map(|d| d.span().0 - 1 + base);
    sounding((t, n, k), index, Some(Pentatonic::of(key, 0)))
}

/// The pitch `n` (the `k`-th of `t`) sounds at in `key`: at `index` (its
/// degree's place in the scale, from 0, the transpose in it), or (none:
/// no degree) on the track's drum; its detune on it; none where it sounds
/// at no pitch.
fn sounding(
    (t, n, k): (&Notes, &Note, usize),
    index: Option<i32>,
    key: Option<Pentatonic>,
) -> Option<f32> {
    let pitch = match index {
        Some(i) => pitch(key, (t.scale, t.register), i, (&t.keyless, k))?,
        None => t.drum? as f32,
    };
    Some(pitch + n.detune as f32)
}

/// The slots each instrument of a track strikes, by its place among the
/// track's.
type SlotsOf<'s> = dyn Fn(usize) -> &'s [PatchId] + 's;

/// A note struck on each of `slots` (an instrument's layers): at `at` on
/// `pitch`, at `vel` and `pan`, held `len` (none: as its patch holds it),
/// with `tag` on `line`, and its echo after it.
fn strike(
    s: &mut Score,
    (at, slots): (u64, &[PatchId]),
    (pitch, vel, pan): (f32, f32, f32),
    (len, tag, line): (Option<u64>, Tag, u8),
    echo: Option<Echo>,
) {
    for &slot in slots {
        let mut note = sounds::Note::on(at, On::Slot(slot), pitch)
            .vel(vel)
            .pan(pan)
            .tag(tag)
            .line(line);
        if let Some(len) = len {
            note = note.hold(len);
        }
        s.play(note);
        if let Some(e) = echo {
            let echo = sounds::Note::on(
                at + s.secs(e.secs),
                On::Slot(slot),
                pitch + e.semitones as f32,
            );
            s.play(echo.vel(e.vel as f32 * vel).pan(pan).tag(tag));
        }
    }
}

/// The tag the notes of a jingle landing by `lands` go with where their
/// track tags none: a phrase's moment waiting for a bar's first beat with
/// room ([`Lands::Downbeat`]: the jackpot, its name called) goes with the
/// moment's, called off as the next phrase is decided
/// ([`super::Event::PhraseDecided`]); any other (a chime on the next beat,
/// already landed by then) with none, never cut short.
pub(crate) fn moment_tag(lands: Lands) -> Tag {
    match lands {
        Lands::Downbeat => super::tags::MOMENT,
        Lands::Now | Lands::Beat | Lands::Payout => Tag::NONE,
    }
}

/// The synth's tag of the one a track names ([`super::tags`]; none: none).
fn tag(t: Option<TagName>) -> Tag {
    match t {
        None => Tag::NONE,
        Some(TagName::Payout) => super::tags::PAYOUT,
        Some(TagName::Streak) => super::tags::STREAK,
        Some(TagName::Riser) => super::tags::RISER,
        Some(TagName::Shimmer) => super::tags::SHIMMER,
    }
}

/// `n` (the `k`-th of `t`) on its frame from the track's start `from`,
/// struck on `slots`; its frame, if it was (a note whose velocity comes to
/// 0 is not).
fn note(
    s: &mut Score,
    (t, w, slots): (&Notes, Whose, &[PatchId]),
    (k, n): (usize, &Note),
    cue: &Cue,
    (from, bar): (u64, u32),
) -> Option<u64> {
    *s.seed = seed(w, k);
    let base = if t.transposes { cue.transpose } else { 0 };
    let index = n.degree.map(|d| index(s, d) + base);
    let pan = if t.spread > 0.0 {
        s.scatter(t.spread as f32)
    } else {
        n.pan as f32
    } + cue.pan;
    let big = cue.size.clamp(0.0, 1.0);
    let level = t.level as f32;
    let vel = level
        * n.vel as f32
        * match (s.key, t.bright, t.size_level) {
            // The transpose with no key: as bright as it is high.
            (None, Some([a, b, c]), _) => {
                (a as f32 + b as f32 * cue.transpose as f32) * (1.0 + c as f32 * big)
            }
            (_, _, Some([none, full])) => none as f32 + (full - none) as f32 * big,
            _ => 1.0,
        };
    let pitch = sounding((t, n, k), index, s.key)?;
    if vel <= 0.0 {
        return None;
    }
    let at = note_at(s, (t, n), from);
    let len = match (n.len, n.hold) {
        (Some(Len::Ticks(l)), _) => Some(s.beats(beats(l))),
        (Some(Len::Bars { bars }), _) => Some(s.beats(bars * f64::from(bar))),
        (None, Some(h)) => Some(s.secs(h)),
        (None, None) => None,
    };
    strike(
        s,
        (at, slots),
        (pitch, vel, pan),
        (len, tag(t.tag), n.line),
        t.echo,
    );
    Some(at)
}

/// The frame note `n` of `t` falls on, its track starting on `from`.
fn note_at(s: &Score, (t, n): (&Notes, &Note), from: u64) -> u64 {
    match t.time {
        Time::Grid => shift(s, from, beats(n.step)),
        Time::Secs => from + s.secs(n.secs),
    }
}

/// Coins pouring from `from`, bars of `bar` beats, each on its
/// instrument's slots (`slots`, the track's instruments' in their order).
fn shower(
    s: &mut Score,
    (sh, w, slots): (&Shower, Whose, &SlotsOf<'_>),
    cue: &Cue,
    (from, bar): (u64, u32),
) {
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
        let slots = slots(k % sh.instruments.len());
        let place = (sh.scale, sh.register);
        if let Some(pitch) = pitch(s.key, place, degree - 1, (&sh.keyless, k)) {
            strike(s, (t, slots), (pitch, v, pan), (None, tag(sh.tag), 0), None);
        }
    }
}

/// The payout's climb from `from`, bars of `bar` beats, on `slots`.
fn climb(s: &mut Score, (c, w, slots): (&Climb, Whose, &[PatchId]), from: u64, bar: u32) {
    let eighths = 2 * bar.saturating_sub(2).max(1);
    let times = (0..eighths)
        .map(|i| 0.5 * f64::from(i))
        .chain((0..c.sixteenths).map(|i| 0.5 * f64::from(eighths) + 0.25 * f64::from(i)));
    for (k, beats) in times.enumerate() {
        *s.seed = seed(w, k);
        let i = k as i32;
        let Some(note) = pitch(s.key, (c.scale, c.register), i, (&c.keyless, k)) else {
            continue;
        };
        let vel = c.vel as f32 + c.vel_step as f32 * i as f32;
        let pan = c.pan as f32 + c.pan_step as f32 * i as f32;
        let at = (from + s.beats(beats), slots);
        strike(s, at, (note, vel, pan), (None, tag(c.tag), 0), None);
    }
}

/// Glitter trailing the event: on the grid's next sixteenths from
/// `first`, each grain by chance, on `slots`.
fn trail(s: &mut Score, (t, w, slots): (&Trail, Whose, &[PatchId]), first: u64) {
    let [low, high] = t.degree;
    for i in 0..t.count {
        *s.seed = seed(w, i as usize);
        let at = shift(s, first, 0.25 * f64::from(i));
        if s.unit() < t.chance as f32 {
            let d = low - 1 + (s.unit() * (high - low + 1) as f32) as i32;
            let pan = s.scatter(t.spread as f32);
            let place = (t.scale, t.register);
            if let Some(note) = pitch(s.key, place, d, (&t.keyless, i as usize)) {
                let vel = t.vel as f32;
                let at = (at, slots);
                strike(s, at, (note, vel, pan), (None, tag(t.tag), 0), None);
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

/// Where a track starts, ticks from the hit, as an editor draws it (its
/// bars of four beats and ticks; seconds and the anchor left out): how far
/// a preview cues its lead-in ([`preview_lead`]).
fn tick(t: &Track) -> i32 {
    let (_, (bars, at, _)) = offset(t);
    bars * crate::jingle::edit::BAR + at
}

/// How far before the hit a preview cues the event, ticks (none where
/// nothing it plays leads in): back to the earliest lead-in `filter` lets
/// through, a beat back at least where it lets a track counted from the
/// event through. A preview from an instant at or past the hit cues none;
/// one from a track's own time, back to that track's start.
pub fn preview_lead(m: &Jingle, filter: Filter) -> i32 {
    match filter.from {
        Since::All => {}
        Since::Tick(t) if t < 0 => {}
        Since::Track { track, .. } => {
            return m.tracks().get(track).map_or(0, |t| (-tick(t)).max(0))
        }
        Since::Tick(_) | Since::Frame(_) => return 0,
    }
    (m.tracks().iter().enumerate())
        .filter(|&(k, _)| filter.plays(k))
        .map(|(_, t)| match offset(t).0 {
            Anchor::Event => 4 * TICKS,
            Anchor::Hit => -tick(t),
        })
        .fold(0, i32::max)
}

/// The first instant a preview through `filter` plays of `m`, beats from
/// its hit at `bpm` (under 0: before it): the instant it plays from, its
/// earliest lead-in at the earliest; a track's milliseconds counted from
/// where that track starts.
pub fn preview_first(m: &Jingle, filter: Filter, bpm: f64) -> f64 {
    let lead = -preview_lead(m, filter);
    match filter.from {
        Since::All | Since::Frame(_) => beats(lead),
        Since::Tick(t) => beats(t.max(lead)),
        Since::Track { track, ms } => {
            let start = m.tracks().get(track).map_or(0, tick);
            beats(start.max(lead)) + f64::from(ms) / MS * bpm / 60.0
        }
    }
}

/// Where a jingle lands by its rule: its hit, whether there is room for
/// its lead-ins, and the bar it counts (beats).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Landed {
    pub(crate) hit: u64,
    pub(crate) room: bool,
    pub(crate) bar: u32,
}

impl Conductor {
    /// Where a jingle for `at` lands by `lands`.
    pub(crate) fn landing(&self, at: u64, lands: Lands) -> Landed {
        let bar = self.clock.bar();
        let landed = |hit| Landed {
            hit,
            room: true,
            bar,
        };
        match lands {
            Lands::Now => landed(at),
            Lands::Beat => landed(self.clock.land(at, Grid::Beat)),
            Lands::Downbeat => landed(self.lands(at, Landing::Phrase)),
            Lands::Payout => {
                let beat = self.clock.beat_len();
                let length = sounds::payout_beats(bar) * beat;
                let d = self.clock.land(at, Grid::Downbeat { length });
                // Its lead-in's beat, clear of the singing.
                let lead = (sounds::PAYOUT_LEAD * beat).round() as u64;
                Landed {
                    hit: d,
                    room: d >= at + lead && self.clock.clear(d - lead, lead),
                    bar: bar.max(PAYOUT_MIN_BAR),
                }
            }
        }
    }

    /// The jingle at `place` previewed (the sequencer's), what `filter`
    /// lets through, its hit on `hit` (a downbeat of the clock, where
    /// every landing rule lands it), the tracks that follow a transpose
    /// `transpose` up: its event cued [`preview_lead`] before the hit, with
    /// room for its lead-ins (a preview has no singing to keep clear of),
    /// so a lead-in and a track counted from the event are heard as the
    /// game plays them where it has room. Where it landed and where it
    /// ends.
    pub(crate) fn preview(
        &mut self,
        out: &mut dyn Commands,
        (hit, transpose): (u64, i32),
        (place, filter): (usize, Filter),
    ) -> Played {
        let m = self.stage.jingles().at(place);
        let (lead, lands) = (beats(preview_lead(m, filter)), m.lands);
        let landed = Landed {
            room: true,
            ..self.landing(hit, lands)
        };
        let early = (lead * self.clock.beat_len()).round().max(0.0) as u64;
        let cue = Cue {
            transpose,
            ..Cue::at(landed.hit.saturating_sub(early))
        };
        self.play_landed(out, (place, filter), cue, landed)
    }

    /// The jingle at `place` in the stage played for `cue`, what `filter`
    /// lets through: where it landed and where it ends.
    pub(crate) fn play(
        &mut self,
        out: &mut dyn Commands,
        (place, filter): (usize, Filter),
        cue: Cue,
    ) -> Played {
        let landed = self.landing(cue.at, self.stage.jingles().at(place).lands);
        self.play_landed(out, (place, filter), cue, landed)
    }

    /// The score written into ([`Conductor::score`]), its notes no track
    /// tags going with `tag`.
    fn tagged<'a>(&'a mut self, out: &'a mut dyn Commands, tag: Tag) -> Score<'a> {
        let mut s = self.score(out);
        s.untagged = tag;
        s
    }

    /// The same, landed already (where its rule lands it).
    pub(crate) fn play_landed(
        &mut self,
        out: &mut dyn Commands,
        (place, filter): (usize, Filter),
        cue: Cue,
        Landed { hit, room, bar }: Landed,
    ) -> Played {
        let stage = std::sync::Arc::clone(&self.stage);
        let m = stage.jingles().at(place);
        let frames =
            |c: &Conductor, t: i32| (beats(t) * c.clock.beat_len()).round().max(0.0) as u64;
        let mut last = hit + frames(self, m.length);
        let mut subs: Option<u64> = None;
        let end = |c: &Conductor, last: u64, subs: Option<u64>| {
            let own = last + frames(c, m.tail);
            subs.map_or(own, |s| s.max(own))
        };
        debug_assert_eq!(m.tracks().len(), m.keys().tracks.len(), "a key a track");
        let jingle = m.key();
        let tag = moment_tag(m.lands);
        // The instant a preview plays from, a frame: what starts at it (a
        // millisecond short, each rounded from its own beats and seconds)
        // or after it plays.
        let cut = self.cut(out, m, filter.from, (hit, cue.at, bar));
        let once = u64::from(self.rate) / 1000;
        let after = |at: u64| cut.is_none_or(|c| at + once >= c);
        for (k, (track, &key)) in m.tracks().iter().zip(&m.keys().tracks).enumerate() {
            if !filter.plays(k) || !keyed(track, self.key.is_some()) {
                continue;
            }
            let w = Whose {
                event: self.events,
                jingle,
                track: key,
            };
            let slots = |i: usize| stage.strikes(place, k, i);
            // Where it starts; a lead-in only where there is room.
            let Some(from) = self.track_from(out, track, (hit, cue.at, bar)) else {
                continue;
            };
            let (_, (bars, at, _)) = offset(track);
            if (bars < 0 || at < 0) && !(room && from >= cue.at) {
                continue;
            }
            // A track of notes is held to the instant by each note's frame,
            // any other by its start's.
            if !matches!(track, Track::Notes(_)) && !after(from) {
                continue;
            }
            match track {
                Track::Notes(t) => {
                    let mut s = self.tagged(out, tag);
                    for kn in t.notes.iter().enumerate() {
                        if !after(note_at(&s, (t, kn.1), from)) {
                            continue;
                        }
                        let struck = note(&mut s, (t, w, slots(0)), kn, &cue, (from, bar));
                        if let Some(at) = struck.filter(|_| t.lasts) {
                            last = last.max(at);
                        }
                    }
                }
                Track::Clink(c) => self.clink(out, (c, w, &slots), &cue),
                Track::Trail(t) => {
                    let first = self.clock.next_step(cue.at + 1, 4);
                    trail(&mut self.tagged(out, tag), (t, w, slots(0)), first);
                }
                Track::Shower(sh) => {
                    shower(
                        &mut self.tagged(out, tag),
                        (sh, w, &slots),
                        &cue,
                        (from, bar),
                    );
                }
                Track::Climb(c) => climb(&mut self.tagged(out, tag), (c, w, slots(0)), from, bar),
                Track::Call(c) => {
                    if let Some(word) = super::call::word(&c.says) {
                        self.seed = seed(w, 0);
                        self.call_out(out, (cue.at, hit), word, tag);
                    }
                }
                Track::Jingle(sub) => {
                    let at = match sub.from {
                        From::Now => cue.at,
                        From::End => end(self, last, subs),
                    };
                    let inside = Filter {
                        tracks: TrackMask::ALL,
                        from: cut.map_or(Since::All, Since::Frame),
                    };
                    let played = self.play(out, (sub.index, inside), Cue { at, ..cue });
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

    /// The frame track `t` starts on, its jingle landed on `hit` for the
    /// event at `cue`, bars of `bar` beats: from the hit, or (counted from
    /// the event) the event where the hit comes [`LEAD_MIN`] after it at
    /// least (else none: it does not play).
    fn track_from(
        &mut self,
        out: &mut dyn Commands,
        t: &Track,
        (hit, cue, bar): (u64, u64, u32),
    ) -> Option<u64> {
        let lead_min = (LEAD_MIN * f64::from(self.rate)).round() as u64;
        let (anchor, place) = offset(t);
        let origin = match anchor {
            Anchor::Hit => hit,
            Anchor::Event if hit >= cue + lead_min => cue,
            Anchor::Event => return None,
        };
        Some(start(&self.score(out), origin, place, bar))
    }

    /// The frame the instant `since` of `m` falls on, it landed on `hit`
    /// for the event at `cue`, bars of `bar` beats (none: from the start):
    /// a tick from the hit; milliseconds from where a track starts (one
    /// that does not play: from the hit).
    fn cut(
        &mut self,
        out: &mut dyn Commands,
        m: &Jingle,
        since: Since,
        (hit, cue, bar): (u64, u64, u32),
    ) -> Option<u64> {
        match since {
            Since::All => None,
            Since::Frame(f) => Some(f),
            Since::Tick(t) => Some(shift(&self.score(out), hit, beats(t))),
            Since::Track { track, ms } => {
                let from = (m.tracks().get(track))
                    .and_then(|t| self.track_from(out, t, (hit, cue, bar)))
                    .unwrap_or(hit);
                Some(from + self.score(out).secs(f64::from(ms) / MS))
            }
        }
    }

    /// A clink on the event at `cue`, the next coin in turn (on its
    /// instrument's slots: `slots`, the track's instruments' in their
    /// order): softer when it comes thick, none while a stinger rings.
    fn clink(
        &mut self,
        out: &mut dyn Commands,
        (c, w, slots): (&Clink, Whose, &SlotsOf<'_>),
        cue: &Cue,
    ) {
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
        if let Some(pitch) = pitch(s.key, (c.scale, c.register), degree - 1, (&c.keyless, k)) {
            let at = (cue.at, slots(k % c.instruments.len()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventId;
    use crate::sfx::conductor::{Clock, Command};

    /// The notes of the jingle at `place` played (as a preview) through
    /// `filter`, in A minor at 120, its hit a second in: each note's slot
    /// and frame.
    fn heard(place: usize, filter: Filter) -> Vec<(PatchId, u64)> {
        let mut c = Conductor::planner(48_000, &crate::theme::CLASSIC);
        c.set_key(Some(&jodel_rhythm::key::Key::on(9, true)), 0);
        c.time_by(Clock::steady(48_000, 120.0, 48_000));
        let mut out: Vec<Command> = Vec::new();
        c.play_jingle(&mut out, 48_000, place, filter);
        (out.into_iter())
            .filter_map(|c| match c {
                Command::At {
                    frame,
                    cue: jodel_synth::Cue::Note { patch, .. },
                    ..
                } => Some((patch, frame)),
                _ => None,
            })
            .collect()
    }

    /// A preview plays the tracks it asks for alone, and nothing that
    /// starts before its tick: the stinger's octave track alone plays its
    /// two instruments' notes not, the pluck's arpeggio from its third
    /// note on (the jingles inside one from the same instant).
    #[test]
    fn a_preview_plays_its_tracks_from_its_tick() {
        let (stage, slots) = super::super::stage::Stage::built_in(&crate::theme::CLASSIC);
        let place = stage
            .jingle(EventId::best(crate::tiers::Tier::TOP))
            .unwrap();
        let stinger = stage.jingles().at(place);
        let all = heard(place, Filter::ALL);
        let pluck = slots
            .slot(&crate::sfx::conductor::Sound::plain("Pluck"))
            .unwrap();
        let chime = slots
            .slot(&crate::sfx::conductor::Sound::plain("Chime"))
            .unwrap();
        // The arpeggio: the last track of plucks, its notes in sixteenths.
        let arpeggio = (stinger.tracks().iter())
            .rposition(|t| matches!(t, Track::Notes(n) if n.instrument == "Pluck" && n.lasts))
            .unwrap();
        let alone = heard(
            place,
            Filter {
                tracks: TrackMask::only(arpeggio),
                ..Filter::ALL
            },
        );
        assert!(!alone.is_empty() && alone.len() < all.len());
        assert!(alone.iter().all(|&(p, _)| p == pluck), "{alone:?}");
        let Track::Notes(notes) = &stinger.tracks()[arpeggio] else {
            unreachable!()
        };
        assert_eq!(alone.len(), notes.notes.len());
        let later = heard(
            place,
            Filter {
                tracks: TrackMask::only(arpeggio),
                from: Since::Tick(notes.notes[2].step),
            },
        );
        assert_eq!(later.len(), notes.notes.len() - 2);
        assert_eq!(later, alone[2..]);
        // Every track from a tick past the pickups: none of the event's
        // lead-ins, the register's bells and its chime still.
        let on = heard(
            place,
            Filter {
                tracks: TrackMask::ALL,
                from: Since::Tick(1),
            },
        );
        assert!(on.len() < all.len() && on.iter().any(|&(p, _)| p == chime));
        assert!(TrackMask::only(3).has(3) && !TrackMask::only(3).has(2));
        assert!(TrackMask::ALL.has(70) && !TrackMask::only(3).has(70));
    }

    /// The payout's whoosh heard alone (the Sequencer tab's "▶ Alone"):
    /// its note a beat before the hit, leading into it as in the game; and
    /// a stinger's pickup counted from the event, before the hit too.
    #[test]
    fn a_lead_in_heard_alone_leads_into_the_hit() {
        let (stage, slots) = super::super::stage::Stage::built_in(&crate::theme::CLASSIC);
        let set = stage.jingles();
        let alone = |name: &str, which: &dyn Fn(&Notes) -> bool| {
            let place = set.find(name).unwrap();
            let t = (set.at(place).tracks().iter())
                .position(|t| matches!(t, Track::Notes(n) if which(n)))
                .unwrap();
            let filter = Filter {
                tracks: TrackMask::only(t),
                ..Filter::ALL
            };
            heard(place, filter)
        };
        let whoosh = alone("payout", &|n| n.instrument == "Whoosh");
        let slot = slots
            .slot(&crate::sfx::conductor::Sound::plain("Whoosh"))
            .unwrap();
        assert!(!whoosh.is_empty(), "silent alone");
        assert!(
            whoosh.iter().all(|&n| n == (slot, 48_000 - 24_000)),
            "{whoosh:?}"
        );
        let pickup = alone("stinger-x2", &|n| n.anchor == Anchor::Event);
        assert!(!pickup.is_empty() && pickup.iter().all(|&(_, f)| f < 48_000));
    }

    /// A track timed by seconds previewed from so many milliseconds into
    /// it (the Sequencer tab's From cursor in its seconds' roll): its notes
    /// from there on, each on the frame it has played whole.
    #[test]
    fn a_preview_plays_a_track_timed_by_seconds_from_its_milliseconds() {
        let (stage, _) = super::super::stage::Stage::built_in(&crate::theme::CLASSIC);
        let set = stage.jingles();
        let place = set.find("lost-x32").unwrap();
        let reels = &set.at(place).tracks()[0];
        let Track::Notes(ticks) = reels else {
            unreachable!()
        };
        assert_eq!(ticks.time, Time::Secs);
        let alone = Filter {
            tracks: TrackMask::only(0),
            ..Filter::ALL
        };
        let whole = heard(place, alone);
        assert_eq!(whole.len(), ticks.notes.len());
        // From 0.13 s in: its notes from the fifth on.
        let at = |ms| Filter {
            from: Since::Track { track: 0, ms },
            ..alone
        };
        let later = heard(place, at(130));
        assert_eq!(later, whole[4..]);
        let none = heard(place, at(2_000));
        assert!(none.is_empty(), "{none:?}");
        // Every track from half a second into the ticks: what starts then
        // or after, on any track (the pips' last, the tick's last, the
        // "wah"; not the whirr, struck at once).
        let all = |ms| Filter {
            tracks: TrackMask::ALL,
            from: Since::Track { track: 0, ms },
        };
        let late = heard(place, all(500));
        let half = 48_000 + 24_000;
        let want: Vec<_> = (heard(place, Filter::ALL).into_iter())
            .filter(|&(_, f)| f + 48 >= half)
            .collect();
        assert!(!want.is_empty());
        assert_eq!(late, want);
    }
}
