//! What a moment may say ([`Moment::check`]), beyond what its file's
//! shape (serde) already holds it to: every level and velocity 0 to 1,
//! every degree within its scale's rows (1 to [`Scale::top`]), a note
//! timed as its track is (on the grid: steps and lengths in ticks; by
//! seconds: `secs` and `hold`), a note without a degree only on a track
//! with a drum (whose notes have none), a note's tiers some of its
//! track's, a level for each tier where a track has its tiers' levels, and
//! a track of notes ([`Notes::check`]) with no two notes on one pitch at
//! once (at a tier both play at) and its notes in time order.

use super::{
    Degree, Echo, Follows, Keyless, KeylessWord, Len, Moment, Note, Notes, Scale, Tiers, Time,
    Track,
};
use crate::tiers::Tier;

type Result<T> = std::result::Result<T, String>;

/// Whether `v` is 0 to 1; else what is wrong with `what`.
fn unit(v: f64, what: &str) -> Result<()> {
    if (0.0..=1.0).contains(&v) {
        Ok(())
    } else {
        Err(format!("{what}: 0 to 1"))
    }
}

/// Whether `d` is within `scale`'s rows.
fn degree(d: Degree, scale: Scale) -> Result<()> {
    let (low, high) = d.span();
    if 1 <= low && low <= high && high <= scale.top() {
        Ok(())
    } else {
        Err(format!(
            "degree: 1 to {} in its scale, low first",
            scale.top()
        ))
    }
}

/// Whether an echo can sound: after its note, its velocity a share.
fn echo(e: Option<Echo>) -> Result<()> {
    match e {
        Some(e) if e.secs < 0.0 => Err("echo: secs not below 0".into()),
        Some(e) => unit(e.vel, "echo: vel"),
        None => Ok(()),
    }
}

/// Whether a register is a MIDI note.
fn register(r: i32) -> Result<()> {
    if (0..=127).contains(&r) {
        Ok(())
    } else {
        Err("register: a MIDI note, 0 to 127".into())
    }
}

/// Whether `keyless` may be said in `scale`.
fn keyless(k: &Keyless, scale: Scale) -> Result<()> {
    match k {
        Keyless::Word(KeylessWord::Chord) if scale == Scale::Pentatonic => {
            Err("keyless = \"chord\": in the chord or the diatonic scale".into())
        }
        Keyless::Cycle(c) if c.is_empty() => Err("keyless: one note at least".into()),
        _ => Ok(()),
    }
}

impl Moment {
    /// What is wrong with the first of it that is wrong (its track, its
    /// note), if anything.
    pub fn check(&self) -> Result<()> {
        if self.length < 0 || self.tail < 0 {
            return Err("length and tail: not below 0".into());
        }
        for (k, t) in self.tracks.iter().enumerate() {
            t.check().map_err(|e| format!("track {}: {e}", k + 1))?;
        }
        Ok(())
    }
}

impl Track {
    fn check(&self) -> Result<()> {
        match self {
            Track::Notes(n) => n.check(),
            Track::Clink(c) => {
                register(c.register)?;
                keyless(&c.keyless, c.scale)?;
                unit(c.level, "level")?;
                unit(c.thick, "thick")?;
                if c.within < 0.0 {
                    return Err("within: not below 0".into());
                }
                echo(c.echo)?;
                coins(&c.instruments, &c.degrees, c.scale)
            }
            Track::Shower(s) => {
                register(s.register)?;
                keyless(&s.keyless, s.scale)?;
                unit(s.vel, "vel")?;
                if s.per_beat == 0 || (s.beats == 0) == (s.bars == 0) {
                    return Err("per_beat above 0, and beats or bars (one of them)".into());
                }
                coins(&s.instruments, &s.degrees, s.scale)
            }
            Track::Trail(t) => {
                register(t.register)?;
                keyless(&t.keyless, t.scale)?;
                unit(t.chance, "chance")?;
                unit(t.vel, "vel")?;
                if t.keyless == Keyless::Word(KeylessWord::Chord) && t.scale != Scale::Chord {
                    return Err(
                        "keyless = \"chord\": a trail's drawn degrees, in the chord scale".into(),
                    );
                }
                degree(Degree::Between(t.degree), t.scale)
            }
            Track::Climb(c) => {
                register(c.register)?;
                unit(c.vel, "vel")?;
                if c.scale != Scale::Chord || c.keyless != Keyless::Word(KeylessWord::Chord) {
                    return Err("a climb goes up the chord: scale and keyless \"chord\"".into());
                }
                Ok(())
            }
            Track::Call(_) | Track::Moment(_) => Ok(()),
        }
    }
}

/// Whether a clink's or a shower's coins can be taken.
fn coins(instruments: &[super::Instrument], degrees: &[i32], scale: Scale) -> Result<()> {
    if instruments.is_empty() || degrees.is_empty() {
        return Err("instruments and degrees: one at least".into());
    }
    degrees
        .iter()
        .try_for_each(|&d| degree(Degree::Of(d), scale))
}

impl Notes {
    /// What is wrong with it: its level and its tiers' levels, register,
    /// keyless notes, what its degrees follow, each note, the notes' order,
    /// two of its notes on one pitch at once.
    pub fn check(&self) -> Result<()> {
        unit(self.level, "level")?;
        if let Some(levels) = &self.tier_level {
            for t in self.tiers.iter() {
                if !levels.has(t) {
                    let name = t.map_or("none", Tier::name);
                    return Err(format!("tier_level: one for each of its tiers ({name})"));
                }
            }
            levels
                .0
                .iter()
                .flatten()
                .try_for_each(|&v| unit(v, "tier_level"))?;
        }
        register(self.register)?;
        keyless(&self.keyless, self.scale)?;
        unit(self.spread, "spread")?;
        echo(self.echo)?;
        if self.at_secs < 0.0 {
            return Err("at_secs: not below 0".into());
        }
        if let Some(l) = self.size_level {
            l.iter().try_for_each(|&v| unit(v, "size_level"))?;
        }
        if self.keyless == Keyless::Word(KeylessWord::Chord)
            && self.scale == Scale::Diatonic
            && self.follows != Follows::None
        {
            // Shifted by the ladder or the count, a chord tone is one no
            // more: silent with no key.
            return Err("keyless = \"chord\" on a diatonic track: not with follows".into());
        }
        // A chord tone's high note: each note on a chord tone (a diatonic
        // track's 1, 3, 5, 8 …).
        if self.keyless == Keyless::Word(KeylessWord::Chord) && self.scale == Scale::Diatonic {
            for (k, n) in self.notes.iter().enumerate() {
                if !matches!(n.degree, Some(Degree::Of(d)) if matches!((d - 1).rem_euclid(7), 0 | 2 | 4))
                {
                    return Err(format!(
                        "note {}: keyless = \"chord\" takes a chord tone (1, 3, 5, 8 …)",
                        k + 1
                    ));
                }
            }
        }
        if self.bright.is_some() && self.follows != Follows::Ladder {
            return Err("bright: a track following the ladder's".into());
        }
        if self.drum.is_some() && self.notes.iter().any(|n| n.degree.is_some()) {
            return Err("degree: a drum's notes have none (the drum is their row)".into());
        }
        for (k, n) in self.notes.iter().enumerate() {
            self.check_note(n)
                .map_err(|e| format!("note {}: {e}", k + 1))?;
        }
        self.sorted()?;
        self.overlap()
    }

    fn check_note(&self, n: &Note) -> Result<()> {
        unit(n.vel, "vel")?;
        if !(-1.0..=1.0).contains(&n.pan) {
            return Err("pan: -1 to 1".into());
        }
        match self.time {
            Time::Grid if n.secs != 0.0 || n.hold.is_some() => {
                return Err("secs, hold: on a track timed by seconds (time = \"secs\")".into())
            }
            Time::Secs if n.step != 0 || n.len.is_some() => {
                return Err("step, len: on a track on the grid (hold: by seconds)".into())
            }
            _ => {}
        }
        if n.secs < 0.0 || n.hold.is_some_and(|h| h < 0.0) {
            return Err("secs, hold: not below 0".into());
        }
        if n.tiers
            .is_some_and(|c| c.iter().any(|t| !self.tiers.has(t)) || c == Tiers::NONE)
        {
            return Err("tiers: some of its track's".into());
        }
        match (n.degree, self.drum) {
            (Some(d), _) => degree(d, self.scale),
            (None, Some(_)) => Ok(()),
            (None, None) => Err("degree: each note's, or the track's drum".into()),
        }
    }

    /// Where a note is, to order them by: its step (or seconds), then its
    /// degree (the drum's first).
    fn place(&self, n: &Note) -> (f64, i32) {
        let at = match self.time {
            Time::Grid => f64::from(n.step),
            Time::Secs => n.secs,
        };
        (at, n.degree.map_or(i32::MIN, |d| d.span().0))
    }

    /// Whether its notes are in time order: by step (or seconds), then
    /// degree.
    fn sorted(&self) -> Result<()> {
        for (k, w) in self.notes.windows(2).enumerate() {
            let (a, b) = (self.place(&w[0]), self.place(&w[1]));
            if a.partial_cmp(&b) == Some(std::cmp::Ordering::Greater) {
                return Err(format!(
                    "notes {} and {}: out of order (by step, then degree)",
                    k + 1,
                    k + 2
                ));
            }
        }
        Ok(())
    }

    /// What a note sounds on, to tell overlapping ones by: its instrument
    /// and its pitch (its degree, or the drum; its detune); none for a
    /// degree drawn at random.
    fn sounds_on(&self, n: &Note) -> Option<(i64, u64)> {
        let detune = n.detune.to_bits();
        match n.degree {
            Some(Degree::Of(d)) => Some((i64::from(d), detune)),
            Some(Degree::Between(_)) => None,
            None => Some((i64::MIN, detune)),
        }
    }

    /// Whether two of its notes on the same pitch overlap: both start at
    /// once, or (on the grid, held for ticks) one starts before the other
    /// ends. A note held as its patch holds it (or for bars, or seconds)
    /// takes only its start.
    fn overlap(&self) -> Result<()> {
        let span = |n: &Note| match (self.time, n.len) {
            (Time::Grid, Some(Len::Ticks(l))) => Some((n.step, n.step + l)),
            _ => None,
        };
        for (i, a) in self.notes.iter().enumerate() {
            for (j, b) in self.notes.iter().enumerate().skip(i + 1) {
                let (Some(pa), Some(pb)) = (self.sounds_on(a), self.sounds_on(b)) else {
                    continue;
                };
                // On other pitches, or never at one tier together.
                let (ta, tb) = (a.tiers.unwrap_or(self.tiers), b.tiers.unwrap_or(self.tiers));
                if pa != pb || !ta.iter().any(|t| tb.has(t)) {
                    continue;
                }
                let at_once = self.place(a).0 == self.place(b).0;
                let held = match (span(a), span(b)) {
                    (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
                    _ => false,
                };
                if at_once || held {
                    return Err(format!(
                        "notes {} and {}: on the same pitch at once (no two notes of a track overlap)",
                        i + 1,
                        j + 1
                    ));
                }
            }
        }
        Ok(())
    }
}
