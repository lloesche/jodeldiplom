//! A moment changed by an editor (the Synth tab's sequencer): what an
//! edit asks ([`Edit`]) and how it is made ([`Moment::apply`]). An edit is
//! made on a copy, its track's notes put back in time order, and the copy
//! checked ([`Moment::check`]): one the check refuses (two notes on one
//! pitch at once at a tier both play at, a degree off its scale's rows, a
//! note's tiers not its track's …) changes nothing and says why. So
//! whatever the editor does, the moment stays one its file may say.
//!
//! A note is named by its track and its place among the track's notes;
//! a step and a length are ticks ([`TICKS`] a sixteenth), a track's start
//! its bars ([`BAR`] ticks each, as the editor draws them) and ticks.
//!
//! The kinds of track that are not a grid of notes (and a track of notes
//! timed by seconds) are edited by their settings ([`Param`], as
//! [`knobs`] lists them for a track): numbers within a range, or a choice
//! of a few.

use super::{
    Degree, From, Instrument, Lands, Len, Moment, Note, Notes, Says, Scale, Tiers, Time, Track,
    TICKS,
};
use crate::tiers::Tier;

/// Ticks a bar, as the editor draws the grid (four beats).
pub const BAR: i32 = 16 * TICKS;

/// A row of a track of notes: a degree of its scale, or its drum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Row {
    /// A degree (1 its tonic).
    Degree(i32),
    /// The track's drum: its single row.
    Drum,
}

impl Row {
    /// The row `n` is on at its lowest (a degree drawn at random from a
    /// range: its low one).
    pub fn of(n: &Note) -> Row {
        n.degree.map_or(Row::Drum, |d| Row::Degree(d.span().0))
    }

    /// Whether `n` lies on it (a range: any of its degrees).
    pub fn holds(self, n: &Note) -> bool {
        match (self, n.degree) {
            (Row::Drum, None) => true,
            (Row::Degree(r), Some(d)) => {
                let (low, high) = d.span();
                (low..=high).contains(&r)
            }
            _ => false,
        }
    }
}

/// How far a toggle reaches on its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    /// The whole step (the overview's row): every note there, on any row.
    Step,
    /// One cell (the roll's): the note on its row there.
    Cell,
}

/// A setting of a track off the grid (or of a track of notes timed by
/// seconds), as [`knobs`] lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Param {
    /// Its level (a clink's, a track of notes').
    Level,
    /// A clink's level when they come thick.
    Thick,
    /// Seconds within which clinks come thick.
    Within,
    /// Coins a beat.
    PerBeat,
    /// Beats a shower pours.
    Beats,
    /// Bars a shower pours.
    Bars,
    /// A velocity (a shower's, a trail's, a climb's first).
    Vel,
    /// How much softer a shower's last coin is.
    Thin,
    /// The share of a coin's velocity drawn.
    Jitter,
    /// Pans' width.
    Spread,
    /// A trail's sixteenths.
    Count,
    /// A trail's chance of a grain.
    Chance,
    /// A trail's lowest degree.
    Low,
    /// A trail's highest degree.
    High,
    /// A climb's bell louder a bell.
    VelStep,
    /// A climb's first pan.
    Pan,
    /// A climb's pan further a bell.
    PanStep,
    /// A climb's quick bells.
    Sixteenths,
    /// A track's start, seconds.
    AtSecs,
    /// What the announcer says (0: the tier's name, 1: its multiplier).
    Says,
    /// From where a moment inside plays (0: the event, 1: the end).
    From,
}

/// A setting as an editor shows it: its name, its value, its range and
/// step (a whole number's 1), or its choices (the value their place).
#[derive(Clone, Debug, PartialEq)]
pub struct Knob {
    /// Which.
    pub param: Param,
    /// Its name.
    pub name: &'static str,
    /// Its value.
    pub value: f64,
    /// Its lowest and highest.
    pub range: (f64, f64),
    /// Its step.
    pub step: f64,
    /// Its choices' names (none: a number).
    pub choices: &'static [&'static str],
}

impl Knob {
    fn new(param: Param, name: &'static str, value: f64, range: (f64, f64), step: f64) -> Knob {
        Knob {
            param,
            name,
            value,
            range,
            step,
            choices: &[],
        }
    }

    fn choice(
        param: Param,
        name: &'static str,
        value: usize,
        choices: &'static [&'static str],
    ) -> Knob {
        Knob {
            param,
            name,
            value: value as f64,
            range: (0.0, (choices.len() - 1) as f64),
            step: 1.0,
            choices,
        }
    }

    /// Its share of its range (0 to 1).
    pub fn share(&self) -> f64 {
        let (low, high) = self.range;
        ((self.value - low) / (high - low)).clamp(0.0, 1.0)
    }

    /// The value at `share` of its range, on its step.
    pub fn at(&self, share: f64) -> f64 {
        let (low, high) = self.range;
        let v = low + share.clamp(0.0, 1.0) * (high - low);
        ((v - low) / self.step).round() * self.step + low
    }

    /// Its value as it is shown.
    pub fn text(&self) -> String {
        match self.choices.get(self.value as usize) {
            Some(c) if !self.choices.is_empty() => (*c).to_owned(),
            _ if self.step >= 1.0 => format!("{}", self.value.round() as i64),
            _ => format!("{:.2}", self.value),
        }
    }
}

/// The settings of `track` shown off the grid: a kind's own; a track of
/// notes timed by seconds, its level, start and spread (none for one on
/// the grid: the grid is its editor).
pub fn knobs(track: &Track) -> Vec<Knob> {
    use Param as P;
    let unit = (0.0, 1.0);
    match track {
        Track::Notes(n) if n.time == Time::Secs => vec![
            Knob::new(P::Level, "level", n.level, unit, 0.01),
            Knob::new(P::AtSecs, "start (s)", n.at_secs, (0.0, 2.0), 0.01),
            Knob::new(P::Spread, "spread", n.spread, unit, 0.01),
        ],
        Track::Notes(_) => Vec::new(),
        Track::Clink(c) => vec![
            Knob::new(P::Level, "level", c.level, unit, 0.01),
            Knob::new(P::Thick, "thick", c.thick, unit, 0.01),
            Knob::new(P::Within, "within (s)", c.within, (0.0, 1.0), 0.01),
        ],
        Track::Shower(s) => {
            let mut k = vec![Knob::new(
                P::PerBeat,
                "a beat",
                f64::from(s.per_beat),
                (1.0, 16.0),
                1.0,
            )];
            if s.bars > 0 {
                k.push(Knob::new(
                    P::Bars,
                    "bars",
                    f64::from(s.bars),
                    (1.0, 4.0),
                    1.0,
                ));
            } else {
                k.push(Knob::new(
                    P::Beats,
                    "beats",
                    f64::from(s.beats),
                    (1.0, 16.0),
                    1.0,
                ));
            }
            k.extend([
                Knob::new(P::Vel, "vel", s.vel, unit, 0.01),
                Knob::new(P::Thin, "thin", s.thin, unit, 0.01),
                Knob::new(P::Jitter, "jitter", s.jitter, unit, 0.01),
                Knob::new(P::Spread, "spread", s.spread, unit, 0.01),
            ]);
            k
        }
        Track::Trail(t) => {
            let top = f64::from(t.scale.top());
            vec![
                Knob::new(P::Count, "sixteenths", f64::from(t.count), (1.0, 16.0), 1.0),
                Knob::new(P::Chance, "chance", t.chance, unit, 0.01),
                Knob::new(P::Low, "lowest", f64::from(t.degree[0]), (1.0, top), 1.0),
                Knob::new(P::High, "highest", f64::from(t.degree[1]), (1.0, top), 1.0),
                Knob::new(P::Vel, "vel", t.vel, unit, 0.01),
                Knob::new(P::Spread, "spread", t.spread, unit, 0.01),
            ]
        }
        Track::Climb(c) => vec![
            Knob::new(P::Vel, "vel", c.vel, unit, 0.01),
            Knob::new(P::VelStep, "louder a bell", c.vel_step, (0.0, 0.1), 0.005),
            Knob::new(P::Pan, "pan", c.pan, (-1.0, 1.0), 0.01),
            Knob::new(P::PanStep, "pan a bell", c.pan_step, (-0.2, 0.2), 0.01),
            Knob::new(
                P::Sixteenths,
                "sixteenths",
                f64::from(c.sixteenths),
                (0.0, 8.0),
                1.0,
            ),
        ],
        Track::Call(c) => vec![Knob::choice(
            P::Says,
            "says",
            usize::from(c.says == Says::Times),
            &["the tier", "times"],
        )],
        Track::Moment(s) => vec![Knob::choice(
            P::From,
            "from",
            usize::from(s.from == From::End),
            &["the event", "the end"],
        )],
    }
}

/// `track`'s setting `param` set to `value` (as [`knobs`] lists it; one it
/// has not: nothing).
fn set(track: &mut Track, param: Param, v: f64) {
    use Param as P;
    let whole = |v: f64| v.round().max(0.0) as u32;
    match (track, param) {
        (Track::Notes(n), P::Level) => n.level = v,
        (Track::Notes(n), P::AtSecs) => n.at_secs = v,
        (Track::Notes(n), P::Spread) => n.spread = v,
        (Track::Clink(c), P::Level) => c.level = v,
        (Track::Clink(c), P::Thick) => c.thick = v,
        (Track::Clink(c), P::Within) => c.within = v,
        (Track::Shower(s), P::PerBeat) => s.per_beat = whole(v),
        (Track::Shower(s), P::Beats) => s.beats = whole(v),
        (Track::Shower(s), P::Bars) => s.bars = whole(v),
        (Track::Shower(s), P::Vel) => s.vel = v,
        (Track::Shower(s), P::Thin) => s.thin = v,
        (Track::Shower(s), P::Jitter) => s.jitter = v,
        (Track::Shower(s), P::Spread) => s.spread = v,
        (Track::Trail(t), P::Count) => t.count = whole(v),
        (Track::Trail(t), P::Chance) => t.chance = v,
        (Track::Trail(t), P::Low) => t.degree[0] = v.round() as i32,
        (Track::Trail(t), P::High) => t.degree[1] = v.round() as i32,
        (Track::Trail(t), P::Vel) => t.vel = v,
        (Track::Trail(t), P::Spread) => t.spread = v,
        (Track::Climb(c), P::Vel) => c.vel = v,
        (Track::Climb(c), P::VelStep) => c.vel_step = v,
        (Track::Climb(c), P::Pan) => c.pan = v,
        (Track::Climb(c), P::PanStep) => c.pan_step = v,
        (Track::Climb(c), P::Sixteenths) => c.sixteenths = whole(v),
        (Track::Call(c), P::Says) => {
            c.says = if v >= 0.5 { Says::Times } else { Says::Name };
        }
        (Track::Moment(s), P::From) => {
            s.from = if v >= 0.5 { From::End } else { From::Now };
        }
        _ => {}
    }
}

/// What an edit asks of a moment. A track is named by its place, a note
/// by its place among its track's notes.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// The notes of `track` there (starting within `width` ticks from
    /// `step`, or held over `step`; as far as `reach` goes: on `row`, or
    /// on any) taken away; where there are none, one added on `row` at
    /// `step`: held `width` ticks where the track's notes are held, else
    /// as its patch holds it.
    Toggle {
        /// The track.
        track: usize,
        /// Ticks from the track's start.
        step: i32,
        /// The cell's width, ticks.
        width: i32,
        /// The row.
        row: Row,
        /// How far it reaches.
        reach: Reach,
    },
    /// A note taken away.
    Delete {
        /// The track.
        track: usize,
        /// The note.
        note: usize,
    },
    /// A note held so many ticks (none: as its patch holds it), never into
    /// the next note on its pitch.
    Stretch {
        /// The track.
        track: usize,
        /// The note.
        note: usize,
        /// Its new length.
        len: Option<i32>,
    },
    /// A note moved `by` rows (a range as a whole), within its scale's
    /// rows, never onto another note.
    Shift {
        /// The track.
        track: usize,
        /// The note.
        note: usize,
        /// How many up (under 0: down).
        by: i32,
    },
    /// A note's degree set: one, or a range to draw one from.
    Degree {
        /// The track.
        track: usize,
        /// The note.
        note: usize,
        /// Its degree.
        degree: Degree,
    },
    /// A note's velocity set (0 to 1).
    Vel {
        /// The track.
        track: usize,
        /// The note.
        note: usize,
        /// Its velocity.
        vel: f64,
    },
    /// A note plays at `tier` if it did not, no longer if it did (its chip:
    /// some of its track's tiers; all of them again: no chip).
    NoteTier {
        /// The track.
        track: usize,
        /// The note.
        note: usize,
        /// The tier (none: under the first).
        tier: Option<Tier>,
    },
    /// The track plays at `tier` if it did not, no longer if it did.
    Tier {
        /// The track.
        track: usize,
        /// The tier (none: under the first).
        tier: Option<Tier>,
    },
    /// A track of notes' level set (0 to 1).
    Level {
        /// The track.
        track: usize,
        /// Its level.
        level: f64,
    },
    /// A track of notes' scale set (its notes' degrees kept where its rows
    /// hold them).
    Scale {
        /// The track.
        track: usize,
        /// The scale.
        scale: Scale,
    },
    /// A track's instrument (one of a track of notes, a trail's, a
    /// climb's).
    Instrument {
        /// The track.
        track: usize,
        /// The instrument.
        instrument: Instrument,
    },
    /// A track's name (none: it is no layer).
    Rename {
        /// The track.
        track: usize,
        /// Its name.
        name: Option<String>,
    },
    /// A track of notes added at the end, on `instrument`, with no notes.
    Add {
        /// Its instrument.
        instrument: Instrument,
    },
    /// A track taken away.
    Remove {
        /// The track.
        track: usize,
    },
    /// A setting of a track off the grid ([`knobs`]).
    Param {
        /// The track.
        track: usize,
        /// The setting.
        param: Param,
        /// Its value.
        value: f64,
    },
    /// Where the moment lands.
    Lands(Lands),
}

impl Edit {
    /// The track it is on, if it is on one.
    pub fn track(&self) -> Option<usize> {
        match *self {
            Edit::Toggle { track, .. }
            | Edit::Delete { track, .. }
            | Edit::Stretch { track, .. }
            | Edit::Shift { track, .. }
            | Edit::Degree { track, .. }
            | Edit::Vel { track, .. }
            | Edit::NoteTier { track, .. }
            | Edit::Tier { track, .. }
            | Edit::Level { track, .. }
            | Edit::Scale { track, .. }
            | Edit::Instrument { track, .. }
            | Edit::Rename { track, .. }
            | Edit::Remove { track }
            | Edit::Param { track, .. } => Some(track),
            Edit::Add { .. } | Edit::Lands(_) => None,
        }
    }
}

impl Track {
    /// Its tiers, to change.
    fn tiers_mut(&mut self) -> &mut Tiers {
        match self {
            Track::Notes(t) => &mut t.tiers,
            Track::Clink(t) => &mut t.tiers,
            Track::Trail(t) => &mut t.tiers,
            Track::Shower(t) => &mut t.tiers,
            Track::Climb(t) => &mut t.tiers,
            Track::Call(t) => &mut t.tiers,
            Track::Moment(t) => &mut t.tiers,
        }
    }

    /// Its name, to change.
    fn name_mut(&mut self) -> &mut Option<String> {
        match self {
            Track::Notes(t) => &mut t.name,
            Track::Clink(t) => &mut t.name,
            Track::Trail(t) => &mut t.name,
            Track::Shower(t) => &mut t.name,
            Track::Climb(t) => &mut t.name,
            Track::Call(t) => &mut t.name,
            Track::Moment(t) => &mut t.name,
        }
    }

    /// Its notes, if it is a track of notes on the grid (what the
    /// sequencer's grid shows).
    pub fn grid(&self) -> Option<&Notes> {
        match self {
            Track::Notes(n) if n.time == Time::Grid => Some(n),
            _ => None,
        }
    }

    /// Its instrument, if it has one (the first of a clink's or a
    /// shower's).
    pub fn instrument(&self) -> Option<&Instrument> {
        self.instruments().first()
    }
}
impl Notes {
    /// A track on `instrument` with no notes, every key else as a file
    /// leaving it out has it.
    pub fn on(instrument: Instrument) -> Notes {
        let text = format!("instrument = \"{}\"\n", instrument.name);
        let mut notes: Notes =
            toml::from_str(&text).expect("a track of notes needs its instrument alone");
        notes.instrument = instrument;
        notes
    }

    /// Where it starts from the hit, ticks (its bars and ticks; its
    /// seconds left out).
    pub fn start(&self) -> i32 {
        self.at_bars * BAR + self.at
    }

    /// The ticks `n` is held (none: as its patch holds it), a bar
    /// [`BAR`].
    pub fn held(n: &Note) -> Option<i32> {
        match n.len {
            Some(Len::Ticks(t)) => Some(t),
            Some(Len::Bars { bars }) => Some((bars * f64::from(BAR)).round() as i32),
            None => None,
        }
    }

    /// The notes there: starting within `width` from `step`, or held over
    /// `step`; on `row` (none: on any).
    pub fn at(&self, step: i32, width: i32, row: Option<Row>) -> impl Iterator<Item = usize> + '_ {
        (self.notes.iter().enumerate())
            .filter(move |(_, n)| {
                let starts = (step..step + width.max(1)).contains(&n.step);
                let over = Notes::held(n).is_some_and(|l| n.step < step && step < n.step + l);
                (starts || over) && row.is_none_or(|r| r.holds(n))
            })
            .map(|(k, _)| k)
    }

    /// The row a note added in the overview goes on: the drum, else the
    /// lowest degree of its first note, else the tonic.
    pub fn default_row(&self) -> Row {
        if self.drum.is_some() {
            return Row::Drum;
        }
        self.notes.first().map_or(Row::Degree(1), Row::of)
    }

    /// Its notes in time order (by step, then degree).
    fn sort(&mut self) {
        self.notes
            .sort_by_key(|n| (n.step, n.degree.map_or(i32::MIN, |d| d.span().0)));
    }
}

impl Moment {
    /// Makes `edit`: on a copy, checked ([`Moment::check`]); whether it
    /// changed anything, or (nothing changed) why the check refused it.
    pub fn apply(&mut self, edit: &Edit) -> Result<bool, String> {
        let mut next = self.clone();
        match edit {
            Edit::Lands(lands) => next.lands = *lands,
            // Through the tracks' own edit: their keys found again.
            e => next.edit_tracks(|tracks| make(tracks, e))?,
        }
        next.check()?;
        let changed = next != *self;
        *self = next;
        Ok(changed)
    }
}

/// The track of notes at `track` of `tracks`.
fn notes_mut(tracks: &mut [Track], track: usize) -> Result<&mut Notes, String> {
    match tracks.get_mut(track) {
        Some(Track::Notes(n)) => Ok(n),
        Some(_) => Err("not a track of notes".into()),
        None => Err("no such track".into()),
    }
}

/// The note at `note` of the track of notes at `track`.
fn note_mut(tracks: &mut [Track], track: usize, note: usize) -> Result<&mut Note, String> {
    notes_mut(tracks, track)?
        .notes
        .get_mut(note)
        .ok_or_else(|| "no such note".into())
}
/// `edit` made on `tracks` (where the moment lands is its own).
fn make(tracks: &mut Vec<Track>, edit: &Edit) -> Result<(), String> {
    match edit.clone() {
        Edit::Toggle {
            track,
            step,
            width,
            row,
            reach,
        } => {
            let t = notes_mut(tracks, track)?;
            if t.time != Time::Grid {
                return Err("timed by seconds: not on the grid".into());
            }
            let on = (reach == Reach::Cell).then_some(row);
            let there: Vec<usize> = t.at(step, width, on).collect();
            if there.is_empty() {
                let held = t.notes.iter().any(|n| n.len.is_some());
                t.notes.push(Note {
                    step,
                    secs: 0.0,
                    degree: match row {
                        Row::Degree(d) => Some(Degree::Of(d)),
                        Row::Drum => None,
                    },
                    vel: 1.0,
                    pan: 0.0,
                    detune: 0.0,
                    len: held.then_some(Len::Ticks(width.max(1))),
                    hold: None,
                    line: 0,
                    tiers: None,
                });
            } else {
                for k in there.into_iter().rev() {
                    t.notes.remove(k);
                }
            }
            t.sort();
        }
        Edit::Delete { track, note } => {
            let t = notes_mut(tracks, track)?;
            if note >= t.notes.len() {
                return Err("no such note".into());
            }
            t.notes.remove(note);
        }
        Edit::Stretch { track, note, len } => {
            let t = notes_mut(tracks, track)?;
            let n = *t.notes.get(note).ok_or("no such note")?;
            let len = len.map(|l| {
                // Never into the next note on its pitch.
                let next = (t.notes.iter().enumerate())
                    .filter(|&(k, m)| {
                        k != note && m.step > n.step && m.degree == n.degree && m.detune == n.detune
                    })
                    .map(|(_, m)| m.step - n.step)
                    .min()
                    .unwrap_or(i32::MAX);
                l.clamp(1, next.max(1))
            });
            t.notes[note].len = len.map(Len::Ticks);
        }
        Edit::Shift { track, note, by } => {
            let t = notes_mut(tracks, track)?;
            let top = t.scale.top();
            let n = t.notes.get_mut(note).ok_or("no such note")?;
            let d = n.degree.ok_or("a drum's note has one row")?;
            let (low, high) = d.span();
            let by = by.clamp(1 - low, top - high);
            n.degree = Some(match d {
                Degree::Of(d) => Degree::Of(d + by),
                Degree::Between([a, b]) => Degree::Between([a + by, b + by]),
            });
            t.sort();
        }
        Edit::Degree {
            track,
            note,
            degree,
        } => {
            let t = notes_mut(tracks, track)?;
            let n = t.notes.get_mut(note).ok_or("no such note")?;
            if n.degree.is_none() {
                return Err("a drum's note has one row".into());
            }
            n.degree = Some(match degree {
                Degree::Between([a, b]) if a == b => Degree::Of(a),
                d => d,
            });
            t.sort();
        }
        Edit::Vel { track, note, vel } => note_mut(tracks, track, note)?.vel = vel.clamp(0.0, 1.0),
        Edit::NoteTier { track, note, tier } => {
            let t = notes_mut(tracks, track)?;
            let own = t.tiers;
            let n = t.notes.get_mut(note).ok_or("no such note")?;
            let chip = n.tiers.unwrap_or(own);
            let chip = if chip.has(tier) {
                chip.without(tier)
            } else {
                chip.with(tier)
            };
            n.tiers = (chip != own).then_some(chip);
        }
        Edit::Tier { track, tier } => {
            let t = tracks.get_mut(track).ok_or("no such track")?;
            let tiers = t.tiers_mut();
            let on = !tiers.has(tier);
            *tiers = if on {
                tiers.with(tier)
            } else {
                tiers.without(tier)
            };
            if let Track::Notes(n) = t {
                // A level for a tier it plays at newly: its nearest's.
                if let Some(levels) = n.tier_level.as_mut().filter(|_| on) {
                    levels.0[super::TierLevels::place(tier)] = Some(levels.near(tier));
                }
                // Its notes' chips lose the tier with it.
                let all = n.tiers;
                for note in &mut n.notes {
                    if let Some(chip) = note.tiers {
                        let kept = chip.and(all);
                        note.tiers = (kept != all).then_some(kept);
                    }
                }
            }
        }
        Edit::Level { track, level } => notes_mut(tracks, track)?.level = level.clamp(0.0, 1.0),
        Edit::Scale { track, scale } => notes_mut(tracks, track)?.scale = scale,
        Edit::Instrument { track, instrument } => {
            match tracks.get_mut(track).ok_or("no such track")? {
                Track::Notes(t) => t.instrument = instrument,
                Track::Trail(t) => t.instrument = instrument,
                Track::Climb(t) => t.instrument = instrument,
                _ => return Err("its instruments are a list (in its file)".into()),
            }
        }
        Edit::Rename { track, name } => {
            let t = tracks.get_mut(track).ok_or("no such track")?;
            *t.name_mut() = name.map(|n| n.trim().to_owned()).filter(|n| !n.is_empty());
        }
        Edit::Add { instrument } => tracks.push(Track::Notes(Box::new(Notes::on(instrument)))),
        Edit::Remove { track } => {
            if track >= tracks.len() {
                return Err("no such track".into());
            }
            tracks.remove(track);
        }
        Edit::Param {
            track,
            param,
            value,
        } => set(tracks.get_mut(track).ok_or("no such track")?, param, value),
        Edit::Lands(_) => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moment(text: &str) -> Moment {
        Moment::read("test", &format!("lands = \"now\"\n{text}")).unwrap()
    }

    fn pluck(notes: &str) -> Moment {
        moment(&format!(
            "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\nnotes = [{notes}]\n"
        ))
    }

    fn notes(m: &Moment) -> &Notes {
        m.tracks[0].grid().unwrap()
    }

    /// A toggle adds a note where there is none (one-shot where the
    /// track's are, held a cell where they are held), takes away what is
    /// there (the step's, or the cell's), and keeps the notes in order.
    #[test]
    fn a_toggle_adds_and_takes_notes() {
        let mut m = pluck("{ degree = 1 }, { step = 480, degree = 5 }");
        let toggle = |step, row, reach| Edit::Toggle {
            track: 0,
            step,
            width: 240,
            row,
            reach,
        };
        assert_eq!(m.apply(&toggle(240, Row::Degree(3), Reach::Cell)), Ok(true));
        let n = notes(&m);
        assert_eq!(n.notes[1].step, 240);
        assert_eq!(n.notes[1].len, None);
        assert_eq!(m.apply(&toggle(480, Row::Degree(1), Reach::Step)), Ok(true));
        assert_eq!(notes(&m).notes.len(), 2);
        assert_eq!(m.apply(&toggle(0, Row::Degree(5), Reach::Cell)), Ok(true));
        let steps: Vec<i32> = notes(&m).notes.iter().map(|n| n.step).collect();
        assert_eq!(steps, [0, 0, 240]);
        // Held notes: a new one held a cell, and one held over a later
        // cell is that cell's.
        let mut held = pluck("{ degree = 1, len = 960 }");
        assert_eq!(
            held.apply(&toggle(1200, Row::Degree(1), Reach::Cell)),
            Ok(true)
        );
        assert_eq!(notes(&held).notes[1].len, Some(Len::Ticks(240)));
        assert_eq!(
            held.apply(&toggle(480, Row::Degree(1), Reach::Cell)),
            Ok(true)
        );
        assert_eq!(notes(&held).notes.len(), 1);
        // A thirty-second's cell.
        let mut fine = pluck("{ degree = 1 }");
        let half = Edit::Toggle {
            track: 0,
            step: 120,
            width: 120,
            row: Row::Degree(1),
            reach: Reach::Cell,
        };
        assert_eq!(fine.apply(&half), Ok(true));
        assert_eq!(notes(&fine).notes[1].step, 120);
    }

    /// No edit makes two notes on one pitch sound at once: a stretch stops
    /// at the next note on its pitch, a shift onto a note there is
    /// refused (nothing changes), a note's chip disjoint from another's
    /// on its pitch at once is fine.
    #[test]
    fn edits_keep_notes_apart() {
        let mut m = pluck("{ degree = 1, len = 240 }, { step = 480, degree = 1, len = 240 }, { step = 480, degree = 3 }");
        let stretch = |note, len| Edit::Stretch {
            track: 0,
            note,
            len,
        };
        assert_eq!(m.apply(&stretch(0, Some(2000))), Ok(true));
        assert_eq!(notes(&m).notes[0].len, Some(Len::Ticks(480)));
        assert_eq!(m.apply(&stretch(0, None)), Ok(true));
        assert_eq!(notes(&m).notes[0].len, None);
        let before = m.clone();
        let shift = Edit::Shift {
            track: 0,
            note: 2,
            by: -2,
        };
        assert!(m.apply(&shift).is_err());
        assert_eq!(m, before);
        // Disjoint chips on one pitch at once.
        let mut chips =
            pluck("{ degree = 1, tiers = [\"Good\"] }, { degree = 1, tiers = [\"Great\"] }");
        let more = Edit::NoteTier {
            track: 0,
            note: 0,
            tier: Some(Tier::ALL[1]),
        };
        assert!(chips.apply(&more).is_err());
        let none = Edit::NoteTier {
            track: 0,
            note: 0,
            tier: None,
        };
        assert_eq!(chips.apply(&none), Ok(true));
        let chip = notes(&chips).notes[0].tiers.unwrap();
        assert!(chip.has(None) && chip.has(Some(Tier::ALL[0])));
    }

    /// A shift moves a note (a range as a whole) within its scale's rows;
    /// a degree set makes it a range or one again; the scale changed keeps
    /// what fits and refuses what does not.
    #[test]
    fn degrees_move_within_the_scale() {
        let mut m = pluck("{ degree = 14 }, { step = 240, degree = [2, 4] }");
        let shift = |note, by| Edit::Shift { track: 0, note, by };
        assert_eq!(m.apply(&shift(0, 5)), Ok(true));
        assert_eq!(notes(&m).notes[0].degree, Some(Degree::Of(15)));
        assert_eq!(m.apply(&shift(1, -3)), Ok(true));
        assert_eq!(notes(&m).notes[1].degree, Some(Degree::Between([1, 3])));
        let fixed = Edit::Degree {
            track: 0,
            note: 1,
            degree: Degree::Between([2, 2]),
        };
        assert_eq!(m.apply(&fixed), Ok(true));
        assert_eq!(notes(&m).notes[1].degree, Some(Degree::Of(2)));
        let chord = Edit::Scale {
            track: 0,
            scale: Scale::Chord,
        };
        assert!(m.apply(&chord).is_err(), "15 is off the chord's rows");
    }

    /// A track's tiers: none and each tier toggled; a level found for a
    /// tier newly played where it has its tiers' levels; its notes' chips
    /// lose a tier it no longer plays (one left with none is refused).
    #[test]
    fn a_track_s_tiers_toggle_with_their_levels_and_chips() {
        let text = "[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\ntiers = [\"Good\", \"Great\"]\ntier_level = { Good = 0.5, Great = 0.7 }\nnotes = [{ degree = 1, tiers = [\"Great\"] }, { step = 240, degree = 1, tiers = [\"Good\"] }]\n";
        let mut m = moment(text);
        let tier = |tier| Edit::Tier { track: 0, tier };
        assert_eq!(m.apply(&tier(None)), Ok(true));
        let n = notes(&m);
        assert!(n.tiers.has(None));
        assert_eq!(n.tier_level.unwrap().at(None), 0.5);
        assert!(
            m.apply(&tier(Some(Tier::ALL[1]))).is_err(),
            "a chip left empty"
        );
        let toml = m.to_toml();
        assert_eq!(Moment::read("test", &toml), Ok(m));
    }

    /// Tracks added, renamed, re-instrumented and taken away; the
    /// settings of a track off the grid set and read back.
    #[test]
    fn tracks_come_and_go_and_their_settings_set() {
        let mut m = pluck("");
        let add = Edit::Add {
            instrument: Instrument::named("Chime"),
        };
        assert_eq!(m.apply(&add), Ok(true));
        assert_eq!(m.tracks[1].instrument(), Some(&Instrument::named("Chime")));
        let rename = Edit::Rename {
            track: 1,
            name: Some(" bells ".into()),
        };
        assert_eq!(m.apply(&rename), Ok(true));
        assert_eq!(m.tracks[1].name(), Some("bells"));
        assert_eq!(m.apply(&Edit::Remove { track: 0 }), Ok(true));
        assert_eq!(m.tracks.len(), 1);
        let mut call = moment("[[track]]\nkind = \"call\"\nsays = \"name\"\n");
        let says = Edit::Param {
            track: 0,
            param: Param::Says,
            value: 1.0,
        };
        assert_eq!(call.apply(&says), Ok(true));
        assert_eq!(knobs(&call.tracks[0])[0].text(), "times");
        let mut trail = moment("[[track]]\nkind = \"trail\"\ninstrument = \"Glitter\"\ncount = 4\nchance = 0.5\ndegree = [6, 15]\nvel = 0.5\n");
        let low = Edit::Param {
            track: 0,
            param: Param::Low,
            value: 16.0,
        };
        assert!(trail.apply(&low).is_err(), "low over high");
        let k = &knobs(&trail.tracks[0])[1];
        assert_eq!(k.at(0.504), 0.5);
    }
}
