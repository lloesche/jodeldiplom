//! A moment's file, read and written ([`read`], [`write`]): TOML through
//! serde, its keys at the top and a `[[track]]` table a track, each
//! track's notes an array of tables (`docs/moments.md`). What serde reads
//! is the file as written ([`MomentFile`]); it becomes the model
//! ([`Moment`]) checked: a key the file may not have, a value of the wrong
//! kind or out of its range, two notes of a track overlapping, each is an
//! error naming where it is.

use serde::{Deserialize, Serialize};

use super::{
    At, Climb, Clink, Degree, Echo, From, Keyless, Kind, Ladder, Lands, Len, Moment, Note, Part,
    Pour, Says, Scale, Shower, Sub, Tiers, Track, Trail,
};
use crate::sfx::conductor::{tags, Atom};
use crate::tiers::Tier;

type Result<T> = std::result::Result<T, String>;

/// A moment's file as written.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MomentFile {
    /// Where it lands: now, beat, downbeat, payout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lands: Option<String>,
    /// Sixteenths it lasts at least.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<f64>,
    /// Sixteenths after its last lasting note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail: Option<f64>,
    /// Its tracks.
    #[serde(default, rename = "track", skip_serializing_if = "Vec::is_empty")]
    pub tracks: Vec<TrackFile>,
}

/// A degree, or two to draw between.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum DegreeFile {
    /// This one.
    One(i32),
    /// Drawn from the first to the second.
    Between([i32; 2]),
}

/// A keyless note: a MIDI note, or "high".
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum KeylessFile {
    /// A MIDI note.
    Midi(f64),
    /// "high".
    Word(String),
}

/// A track as written: the keys of every kind, each kind taking its own.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct TrackFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_bars: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lasts: Option<bool>,
    // A ladder's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bright: Option<[f64; 3]>,
    // A clink's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thick: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within: Option<f64>,
    // A trail's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degree: Option<DegreeFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyless: Option<Vec<f64>>,
    // A trail's, a shower's, a climb's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread: Option<f64>,
    // A shower's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_beat: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beats: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bars: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jitter: Option<f64>,
    // A climb's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel_step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pan: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pan_step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sixteenths: Option<u32>,
    // A call's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub says: Option<String>,
    // A moment's inside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moment: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    // Last: written after the track's own keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<Vec<NoteFile>>,
}

/// A note as written.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct NoteFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degree: Option<DegreeFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semitones: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyless: Option<KeylessFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rises: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyless_vel: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pan: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub len: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub len_bars: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub echo: Option<EchoFile>,
}

/// An echo as written.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct EchoFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semitones: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel: Option<f64>,
}

/// The moment named `name` in `text`.
pub(super) fn read(name: &str, text: &str) -> Result<Moment> {
    let file: MomentFile = toml::from_str(text).map_err(|e| e.to_string())?;
    let lands = match file.lands.as_deref() {
        None | Some("now") => Lands::Now,
        Some("beat") => Lands::Beat,
        Some("downbeat") => Lands::Downbeat,
        Some("payout") => Lands::Payout,
        Some(_) => return Err("lands: now, beat, downbeat or payout".into()),
    };
    let (length, tail) = (file.length.unwrap_or(0.0), file.tail.unwrap_or(0.0));
    if !(length >= 0.0 && tail >= 0.0) {
        return Err("length and tail: not below 0".into());
    }
    let tracks = (file.tracks.iter().enumerate())
        .map(|(k, t)| track(t).map_err(|e| format!("track {}: {e}", k + 1)))
        .collect::<Result<Vec<_>>>()?;
    Ok(Moment {
        name: name.to_owned(),
        lands,
        length,
        tail,
        tracks,
    })
}

/// `m` as its file has it (read back, the same moment).
pub(super) fn write(m: &Moment) -> String {
    let lands = match m.lands {
        Lands::Now => None,
        Lands::Beat => Some("beat"),
        Lands::Downbeat => Some("downbeat"),
        Lands::Payout => Some("payout"),
    };
    let file = MomentFile {
        lands: lands.map(str::to_owned),
        length: (m.length != 0.0).then_some(m.length),
        tail: (m.tail != 0.0).then_some(m.tail),
        tracks: m.tracks.iter().map(track_file).collect(),
    };
    toml::to_string(&file).expect("a moment's file is always TOML")
}

/// The tier named `name` ("none": under the first).
fn tier(name: &str) -> Option<Option<Tier>> {
    if name == "none" {
        return Some(None);
    }
    Tier::ALL.into_iter().find(|t| t.name() == name).map(Some)
}

fn tier_name(t: Option<Tier>) -> String {
    t.map_or("none", Tier::name).to_owned()
}

/// What a kind of track may not have: (the key, whether it has it).
fn refuse(t: &TrackFile, kind: &str, allowed: &[&str]) -> Result<()> {
    let present = [
        ("bright", t.bright.is_some()),
        ("thick", t.thick.is_some()),
        ("within", t.within.is_some()),
        ("count", t.count.is_some()),
        ("chance", t.chance.is_some()),
        ("degree", t.degree.is_some()),
        ("keyless", t.keyless.is_some()),
        ("vel", t.vel.is_some()),
        ("spread", t.spread.is_some()),
        ("per_beat", t.per_beat.is_some()),
        ("beats", t.beats.is_some()),
        ("bars", t.bars.is_some()),
        ("thin", t.thin.is_some()),
        ("jitter", t.jitter.is_some()),
        ("vel_step", t.vel_step.is_some()),
        ("pan", t.pan.is_some()),
        ("pan_step", t.pan_step.is_some()),
        ("sixteenths", t.sixteenths.is_some()),
        ("says", t.says.is_some()),
        ("moment", t.moment.is_some()),
        ("from", t.from.is_some()),
        ("notes", t.notes.is_some()),
    ];
    match present.iter().find(|(k, has)| *has && !allowed.contains(k)) {
        Some((k, _)) => Err(format!("{k}: not a key of a {kind} track")),
        None => Ok(()),
    }
}

fn f32_or(v: Option<f64>, default: f32) -> f32 {
    v.map_or(default, |v| v as f32)
}

fn track(t: &TrackFile) -> Result<Track> {
    let tiers = match &t.tiers {
        None => Tiers::ALL,
        Some(names) => {
            let mut tiers = Tiers::NONE;
            for n in names {
                let all: Vec<&str> = Tier::ALL.iter().map(|t| t.name()).collect();
                let one = tier(n)
                    .ok_or_else(|| format!("tiers: {n:?} is none of none, {}", all.join(", ")))?;
                tiers = tiers.with(one);
            }
            tiers
        }
    };
    let kind = t.kind.as_deref().unwrap_or("notes");
    let kind = match kind {
        "notes" | "pickup" => {
            refuse(t, kind, &["notes"])?;
            let p = part(t, true)?;
            if kind == "notes" {
                Kind::Notes(p)
            } else {
                Kind::Pickup(p)
            }
        }
        "ladder" => {
            refuse(t, kind, &["notes", "bright"])?;
            let b = t.bright.ok_or("bright: three numbers")?;
            Kind::Ladder(Ladder {
                part: part(t, true)?,
                bright: b.map(|v| v as f32),
            })
        }
        "clink" => {
            refuse(t, kind, &["notes", "thick", "within"])?;
            let part = part(t, true)?;
            if part.notes.is_empty() {
                return Err("notes: one at least, taken in turn".into());
            }
            Kind::Clink(Clink {
                thick: f32_or(t.thick, part.level),
                within: t.within.unwrap_or(0.0),
                part,
            })
        }
        "trail" => {
            refuse(
                t,
                kind,
                &["count", "chance", "degree", "keyless", "vel", "spread"],
            )?;
            let degree = match t.degree {
                Some(DegreeFile::One(d)) => (d, d),
                Some(DegreeFile::Between([a, b])) if a <= b => (a, b),
                _ => return Err("degree: a degree, or two to draw between (low first)".into()),
            };
            Kind::Trail(Trail {
                part: part(t, false)?,
                count: t.count.unwrap_or(1),
                chance: f32_or(t.chance, 1.0),
                degree,
                keyless: (t.keyless.iter().flatten()).map(|&n| n as f32).collect(),
                vel: f32_or(t.vel, 1.0),
                spread: f32_or(t.spread, 0.0),
            })
        }
        "shower" => {
            refuse(
                t,
                kind,
                &[
                    "notes", "per_beat", "beats", "bars", "vel", "thin", "jitter", "spread",
                ],
            )?;
            let pour = match (t.beats, t.bars) {
                (Some(b), None) if b > 0 => Pour::Beats(b),
                (None, Some(b)) if b > 0 => Pour::Bars(b),
                _ => return Err("beats or bars: one of them, above 0".into()),
            };
            let part = part(t, true)?;
            if part.notes.is_empty() {
                return Err("notes: one at least, drawn at random".into());
            }
            Kind::Shower(Shower {
                part,
                per_beat: t.per_beat.unwrap_or(4).max(1),
                pour,
                vel: f32_or(t.vel, 1.0),
                thin: f32_or(t.thin, 0.0),
                jitter: f32_or(t.jitter, 0.0),
                spread: f32_or(t.spread, 0.0),
            })
        }
        "climb" => {
            refuse(
                t,
                kind,
                &["vel", "vel_step", "pan", "pan_step", "sixteenths"],
            )?;
            let mut part = part(t, false)?;
            part.scale = Scale::Chord;
            Kind::Climb(Climb {
                part,
                vel: f32_or(t.vel, 1.0),
                vel_step: f32_or(t.vel_step, 0.0),
                pan: f32_or(t.pan, 0.0),
                pan_step: f32_or(t.pan_step, 0.0),
                sixteenths: t.sixteenths.unwrap_or(0),
            })
        }
        "call" => {
            refuse(t, kind, &["says"])?;
            Kind::Call(match t.says.as_deref() {
                Some("name") => Says::Name,
                Some("times") => Says::Times,
                _ => return Err("says: name or times".into()),
            })
        }
        "moment" => {
            refuse(t, kind, &["moment", "from"])?;
            Kind::Moment(Sub {
                moment: t.moment.clone().ok_or("moment: a moment's name")?,
                index: 0,
                from: match t.from.as_deref() {
                    None | Some("now") => From::Now,
                    Some("end") => From::End,
                    Some(_) => return Err("from: now or end".into()),
                },
            })
        }
        _ => {
            return Err(
                "kind: notes, pickup, ladder, clink, trail, shower, climb, call or moment".into(),
            )
        }
    };
    Ok(Track {
        name: t.name.clone(),
        tiers,
        kind,
    })
}

/// The instrument named `name`.
fn atom(name: &str) -> Result<Atom> {
    Atom::named(name).ok_or_else(|| format!("instrument: no instrument {name:?}"))
}

/// The part of a track its kind has (`notes`: with notes).
fn part(t: &TrackFile, notes: bool) -> Result<Part> {
    let instrument = atom(t.instrument.as_deref().ok_or("instrument: the track's")?)?;
    let at = At {
        bars: t.at_bars.unwrap_or(0.0),
        steps: t.at.unwrap_or(0.0),
        secs: t.at_secs.unwrap_or(0.0),
    };
    if at.secs < 0.0 {
        return Err("at_secs: not below 0".into());
    }
    let scale = match t.scale.as_deref() {
        None | Some("diatonic") => Scale::Diatonic,
        Some("pentatonic") => Scale::Pentatonic,
        Some("chord") => Scale::Chord,
        Some(_) => return Err("scale: diatonic, pentatonic or chord".into()),
    };
    let register = match t.register {
        None => 60,
        Some(r) if (0..=127).contains(&r) => r as i32,
        Some(_) => return Err("register: a MIDI note, 0 to 127".into()),
    };
    let tag = match t.tag.as_deref() {
        None => jodel_synth::Tag::NONE,
        Some("payout") => tags::PAYOUT,
        Some("streak") => tags::STREAK,
        Some("riser") => tags::RISER,
        Some("shimmer") => tags::SHIMMER,
        Some(_) => return Err("tag: payout, streak, riser or shimmer".into()),
    };
    let list = match (&t.notes, notes) {
        (Some(list), true) => (list.iter().enumerate())
            .map(|(k, n)| note(n).map_err(|e| format!("note {}: {e}", k + 1)))
            .collect::<Result<Vec<_>>>()?,
        _ => Vec::new(),
    };
    if scale != Scale::Chord && list.iter().any(|n| n.keyless == Some(Keyless::High)) {
        return Err("keyless = \"high\": only in the chord scale".into());
    }
    if !matches!(t.kind.as_deref(), Some("clink" | "shower")) {
        overlap(&list, instrument)?;
    }
    // In time order, as they are played (a pickup's first is at once, a
    // clink's and a shower's notes are taken in turn or drawn).
    if !matches!(t.kind.as_deref(), Some("clink" | "shower" | "pickup")) {
        sorted(&list)?;
    }
    let level = f32_or(t.level, 1.0);
    if !(0.0..=1.0).contains(&level) {
        return Err("level: 0 to 1".into());
    }
    Ok(Part {
        instrument,
        level,
        at,
        scale,
        register,
        tag,
        lasts: t.lasts.unwrap_or(false),
        notes: list,
    })
}

fn note(n: &NoteFile) -> Result<Note> {
    let instrument = n.instrument.as_deref().map(atom).transpose()?;
    let secs = n.secs.unwrap_or(0.0);
    if secs < 0.0 {
        return Err("secs: not below 0".into());
    }
    let degree = match n.degree {
        None => None,
        Some(DegreeFile::One(d)) => Some(Degree::Of(d)),
        Some(DegreeFile::Between([a, b])) if a <= b => Some(Degree::Between(a, b)),
        Some(_) => return Err("degree: two to draw between, low first".into()),
    };
    if degree.is_some() && n.pitch.is_some() {
        return Err("pitch: a pitch or a degree, not both".into());
    }
    let keyless = match &n.keyless {
        None => None,
        Some(KeylessFile::Midi(m)) => Some(Keyless::Midi(*m as f32)),
        Some(KeylessFile::Word(w)) if w == "high" => Some(Keyless::High),
        Some(_) => return Err("keyless: a MIDI note, or \"high\"".into()),
    };
    let len = match (n.len, n.len_bars, n.hold) {
        (None, None, None) => None,
        (Some(s), None, None) if s >= 0.0 => Some(Len::Steps(s)),
        (None, Some(b), None) if b >= 0.0 => Some(Len::Bars(b)),
        (None, None, Some(s)) if s >= 0.0 => Some(Len::Secs(s)),
        _ => return Err("len: one of len, len_bars, hold, not below 0".into()),
    };
    let echo = match &n.echo {
        None => None,
        Some(e) if e.secs.unwrap_or(0.0) >= 0.0 => Some(Echo {
            secs: e.secs.unwrap_or(0.0),
            semitones: f32_or(e.semitones, 0.0),
            vel: f32_or(e.vel, 1.0),
        }),
        Some(_) => return Err("echo: secs not below 0".into()),
    };
    let vel = f32_or(n.vel, 1.0);
    let keyless_vel = f32_or(n.keyless_vel, vel);
    let echo_vel = echo.map_or(1.0, |e| e.vel);
    if ![vel, keyless_vel, echo_vel]
        .iter()
        .all(|v| (0.0..=1.0).contains(v))
    {
        return Err("vel: 0 to 1".into());
    }
    Ok(Note {
        instrument,
        step: n.step.unwrap_or(0.0),
        secs,
        degree,
        pitch: n.pitch.map(|p| p as f32),
        semitones: f32_or(n.semitones, 0.0),
        keyless,
        rises: n.rises.unwrap_or(false),
        vel,
        size: f32_or(n.size, 0.0),
        keyless_vel,
        pan: f32_or(n.pan, 0.0),
        spread: f32_or(n.spread, 0.0),
        len,
        line: n.line.unwrap_or(0),
        echo,
    })
}

/// What a note sounds on, to tell overlapping ones by: its instrument and
/// its pitch (its degree and whether it rises, or its MIDI note, or with
/// none its keyless note; its semitones added); none for a degree drawn
/// at random.
fn sounds_on(n: &Note, instrument: Atom) -> Option<(&'static str, i64, bool, u32)> {
    let atom = n.instrument.unwrap_or(instrument).name();
    let semis = n.semitones.to_bits();
    match (n.degree, n.pitch, n.keyless) {
        (Some(Degree::Of(d)), _, _) => Some((atom, i64::from(d), n.rises, semis)),
        (Some(Degree::Between(..)), _, _) => None,
        (None, Some(p), _) => Some((atom, 1_000 + i64::from(p.to_bits()), false, semis)),
        (None, None, Some(Keyless::Midi(m))) => {
            Some((atom, -1_000 - i64::from(m.to_bits()), false, semis))
        }
        (None, None, _) => None,
    }
}

/// Whether two of `notes` (a track's, its instrument `instrument`) on the
/// same pitch overlap: both start at once (the same step and seconds), or
/// both on the grid alone (no seconds) and held for sixteenths, one starts
/// before the other ends. A note held as its patch holds it (or for bars
/// or seconds) takes only its start.
fn overlap(notes: &[Note], instrument: Atom) -> Result<()> {
    let span = |n: &Note| match n.len {
        Some(Len::Steps(l)) if n.secs == 0.0 => Some((n.step, n.step + l)),
        _ => None,
    };
    for (i, a) in notes.iter().enumerate() {
        for (j, b) in notes.iter().enumerate().skip(i + 1) {
            let (Some(pa), Some(pb)) = (sounds_on(a, instrument), sounds_on(b, instrument)) else {
                continue;
            };
            if pa != pb {
                continue;
            }
            let at_once = a.step == b.step && a.secs == b.secs;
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

fn some(v: f64, default: f64) -> Option<f64> {
    (v != default).then_some(v)
}

fn some32(v: f32, default: f32) -> Option<f64> {
    (v != default).then_some(f64::from(v))
}

fn track_file(t: &Track) -> TrackFile {
    let mut f = TrackFile {
        name: t.name.clone(),
        tiers: (t.tiers != Tiers::ALL).then(|| t.tiers.iter().map(tier_name).collect()),
        ..TrackFile::default()
    };
    let kind = |k: &str| Some(k.to_owned());
    match &t.kind {
        Kind::Notes(p) => part_file(&mut f, p, true),
        Kind::Pickup(p) => {
            f.kind = kind("pickup");
            part_file(&mut f, p, true);
        }
        Kind::Ladder(l) => {
            f.kind = kind("ladder");
            f.bright = Some(l.bright.map(f64::from));
            part_file(&mut f, &l.part, true);
        }
        Kind::Clink(c) => {
            f.kind = kind("clink");
            f.thick = some32(c.thick, c.part.level);
            f.within = some(c.within, 0.0);
            part_file(&mut f, &c.part, true);
        }
        Kind::Trail(tr) => {
            f.kind = kind("trail");
            f.count = Some(tr.count);
            f.chance = some32(tr.chance, 1.0);
            f.degree = Some(DegreeFile::Between([tr.degree.0, tr.degree.1]));
            f.keyless = (!tr.keyless.is_empty())
                .then(|| tr.keyless.iter().map(|&k| f64::from(k)).collect());
            f.vel = some32(tr.vel, 1.0);
            f.spread = some32(tr.spread, 0.0);
            part_file(&mut f, &tr.part, false);
        }
        Kind::Shower(s) => {
            f.kind = kind("shower");
            f.per_beat = Some(s.per_beat);
            match s.pour {
                Pour::Beats(b) => f.beats = Some(b),
                Pour::Bars(b) => f.bars = Some(b),
            }
            f.vel = some32(s.vel, 1.0);
            f.thin = some32(s.thin, 0.0);
            f.jitter = some32(s.jitter, 0.0);
            f.spread = some32(s.spread, 0.0);
            part_file(&mut f, &s.part, true);
        }
        Kind::Climb(c) => {
            f.kind = kind("climb");
            f.vel = some32(c.vel, 1.0);
            f.vel_step = some32(c.vel_step, 0.0);
            f.pan = some32(c.pan, 0.0);
            f.pan_step = some32(c.pan_step, 0.0);
            f.sixteenths = Some(c.sixteenths);
            part_file(&mut f, &c.part, false);
            f.scale = None;
        }
        Kind::Call(says) => {
            f.kind = kind("call");
            f.says = Some(match says {
                Says::Name => "name".into(),
                Says::Times => "times".into(),
            });
        }
        Kind::Moment(sub) => {
            f.kind = kind("moment");
            f.moment = Some(sub.moment.clone());
            f.from = (sub.from == From::End).then(|| "end".into());
        }
    }
    f
}

fn part_file(f: &mut TrackFile, p: &Part, notes: bool) {
    f.instrument = Some(p.instrument.name().to_owned());
    f.level = some32(p.level, 1.0);
    f.at_bars = some(p.at.bars, 0.0);
    f.at = some(p.at.steps, 0.0);
    f.at_secs = some(p.at.secs, 0.0);
    f.scale = match p.scale {
        Scale::Diatonic => None,
        Scale::Pentatonic => Some("pentatonic".into()),
        Scale::Chord => Some("chord".into()),
    };
    f.register = (p.register != 60).then_some(i64::from(p.register));
    f.tag = [
        (tags::PAYOUT, "payout"),
        (tags::STREAK, "streak"),
        (tags::RISER, "riser"),
        (tags::SHIMMER, "shimmer"),
    ]
    .iter()
    .find(|(t, _)| *t == p.tag)
    .map(|(_, n)| (*n).to_owned());
    f.lasts = p.lasts.then_some(true);
    if notes {
        f.notes = Some(p.notes.iter().map(note_file).collect());
    }
}

fn note_file(n: &Note) -> NoteFile {
    let (len, len_bars, hold) = match n.len {
        None => (None, None, None),
        Some(Len::Steps(s)) => (Some(s), None, None),
        Some(Len::Bars(b)) => (None, Some(b), None),
        Some(Len::Secs(s)) => (None, None, Some(s)),
    };
    NoteFile {
        instrument: n.instrument.map(|a| a.name().to_owned()),
        step: some(n.step, 0.0),
        secs: some(n.secs, 0.0),
        degree: n.degree.map(|d| match d {
            Degree::Of(d) => DegreeFile::One(d),
            Degree::Between(a, b) => DegreeFile::Between([a, b]),
        }),
        pitch: n.pitch.map(f64::from),
        semitones: some32(n.semitones, 0.0),
        keyless: n.keyless.map(|k| match k {
            Keyless::Midi(m) => KeylessFile::Midi(f64::from(m)),
            Keyless::High => KeylessFile::Word("high".into()),
        }),
        rises: n.rises.then_some(true),
        vel: some32(n.vel, 1.0),
        size: some32(n.size, 0.0),
        keyless_vel: some32(n.keyless_vel, n.vel),
        pan: some32(n.pan, 0.0),
        spread: some32(n.spread, 0.0),
        len,
        len_bars,
        hold,
        line: (n.line != 0).then_some(n.line),
        echo: n.echo.map(|e| EchoFile {
            secs: some(e.secs, 0.0),
            semitones: some32(e.semitones, 0.0),
            vel: some32(e.vel, 1.0),
        }),
    }
}

/// Whether `notes` are in time order: by step, then seconds, then degree
/// (a note on a MIDI note or keyless only before those on degrees).
fn sorted(notes: &[Note]) -> Result<()> {
    let rank = |n: &Note| match n.degree {
        Some(Degree::Of(d)) | Some(Degree::Between(d, _)) => i64::from(d),
        None => i64::MIN,
    };
    for (k, w) in notes.windows(2).enumerate() {
        let (a, b) = (&w[0], &w[1]);
        let order = (a.step, a.secs).partial_cmp(&(b.step, b.secs));
        let later = match order {
            Some(std::cmp::Ordering::Less) => true,
            Some(std::cmp::Ordering::Equal) => rank(a) <= rank(b),
            _ => false,
        };
        if !later {
            return Err(format!(
                "notes {} and {}: out of order (by step, seconds, degree)",
                k + 1,
                k + 2
            ));
        }
    }
    Ok(())
}
