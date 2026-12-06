//! A track's settings as an editor shows them ([`knobs`]): one table a
//! kind of track ([`Def`]), each setting its name, its range and step (or
//! its choices), the keys of the file it writes, and how it is read and
//! written, so what a kind shows and what it sets are the same row. A
//! setting is named by its place in its track's table (a [`Param`]); every
//! table of a track of notes starts with its level ([`LEVEL`]), which the
//! overview's level LEDs set. A row may take its name or its range from
//! the track (a shower poured for bars or for beats; a trail's degrees
//! within its scale's rows), and a row may show only while the track has
//! what it sets (an echo's delay while it has an echo): what a file may
//! leave out is a choice of "off" and "on" first.
//!
//! What is not a number or a choice is an edit of its own
//! ([`super::edit::TrackOp`]): its name, its instruments, its scale, a
//! coin's degrees, its keyless notes, the jingle a jingle inside plays.

use super::{Anchor, Echo, From, TagName, Time, Track, When};
use crate::sfx::conductor::call::SAID;

/// A setting's place in its track's table ([`knobs`]).
pub type Param = usize;

/// A track of notes' level: the first of its table.
pub const LEVEL: Param = 0;

/// A setting's name found from its track.
type NameOf = fn(&Track) -> &'static str;
/// A setting's range found from its track.
type RangeOf = fn(&Track) -> (f64, f64);

/// A setting of a kind of track: its name, its lowest and highest (a
/// choice's: its places), its step (a whole number's 1), its choices'
/// names (none: a number), the file's keys it writes, and how it is read
/// from a track and written to one (a track of another kind, or one
/// without what it sets: none, nothing); its name and its range found from
/// the track where they depend on it.
pub struct Def {
    name: &'static str,
    range: (f64, f64),
    step: f64,
    choices: &'static [&'static str],
    keys: &'static [&'static str],
    get: fn(&Track) -> Option<f64>,
    set: fn(&mut Track, f64),
    name_of: Option<NameOf>,
    range_of: Option<RangeOf>,
}

impl Def {
    /// A row of these, its name and range fixed, writing `keys`.
    const fn new(
        (name, range, step): (&'static str, (f64, f64), f64),
        keys: &'static [&'static str],
        get: fn(&Track) -> Option<f64>,
        set: fn(&mut Track, f64),
    ) -> Def {
        Def {
            name,
            range,
            step,
            choices: &[],
            keys,
            get,
            set,
            name_of: None,
            range_of: None,
        }
    }

    /// The same, a choice of `choices`.
    const fn choice(self, choices: &'static [&'static str]) -> Def {
        Def {
            choices,
            range: (0.0, (choices.len() - 1) as f64),
            step: 1.0,
            ..self
        }
    }

    /// The same, its range found from the track.
    const fn ranged(self, range: fn(&Track) -> (f64, f64)) -> Def {
        Def {
            range_of: Some(range),
            ..self
        }
    }

    /// The same, its name found from the track.
    const fn named(self, name: fn(&Track) -> &'static str) -> Def {
        Def {
            name_of: Some(name),
            ..self
        }
    }
}

/// A row of `$kind`'s table: its number field `$field` (an `f64`).
macro_rules! field {
    ($kind:ident, $name:literal, $range:expr, $step:expr, $field:ident) => {
        Def::new(
            ($name, $range, $step),
            &[stringify!($field)],
            |t| match t {
                Track::$kind(t) => Some(t.$field),
                _ => None,
            },
            |t, v| {
                if let Track::$kind(t) = t {
                    t.$field = v;
                }
            },
        )
    };
}

/// A row of `$kind`'s table: its whole number field `$field` (`$ty`, an
/// `i32` or, never under 0, a `u32`).
macro_rules! whole {
    ($kind:ident, $name:literal, $range:expr, $step:expr, $field:ident: $ty:ty) => {
        Def::new(
            ($name, $range, $step),
            &[stringify!($field)],
            |t| match t {
                Track::$kind(t) => Some(f64::from(t.$field)),
                _ => None,
            },
            |t, v| {
                if let Track::$kind(t) = t {
                    t.$field = v.round().max(f64::from(<$ty>::MIN)) as $ty;
                }
            },
        )
    };
}

/// A row of `$kind`'s table: what its field `$field` (one a file may leave
/// out) holds at `$at` (`.secs`, `[0]`), shown while it holds anything.
macro_rules! inner {
    ($kind:ident, $name:literal, $range:expr, $step:expr, $field:ident, $($at:tt)+) => {
        Def::new(
            ($name, $range, $step),
            &[stringify!($field)],
            |t| match t {
                Track::$kind(t) => t.$field.map(|o| o $($at)+),
                _ => None,
            },
            |t, v| {
                if let Track::$kind(t) = t {
                    if let Some(o) = &mut t.$field {
                        o $($at)+ = v;
                    }
                }
            },
        )
    };
}

/// A row of `$kind`'s table: whether its field `$field` (one a file may
/// leave out) holds anything ("off", "on"); turned on it holds what it
/// held, else `$default`.
macro_rules! toggle {
    ($kind:ident, $name:literal, $field:ident, $default:expr) => {
        Def::new(
            ($name, (0.0, 1.0), 1.0),
            &[stringify!($field)],
            |t| match t {
                Track::$kind(t) => Some(f64::from(u8::from(t.$field.is_some()))),
                _ => None,
            },
            |t, v| {
                if let Track::$kind(t) = t {
                    let on = t.$field.unwrap_or($default);
                    t.$field = (v >= 0.5).then_some(on);
                }
            },
        )
        .choice(&["off", "on"])
    };
}

/// A row of `$kind`'s table: its field `$field` one of `$value`s, each
/// shown as its `$word`.
macro_rules! pick {
    ($kind:ident, $name:literal, $field:ident, [$($value:expr => $word:literal),+ $(,)?]) => {
        Def::new(
            ($name, (0.0, 1.0), 1.0),
            &[stringify!($field)],
            |t| match t {
                Track::$kind(t) => [$($value),+]
                    .iter()
                    .position(|v| *v == t.$field)
                    .map(|k| k as f64),
                _ => None,
            },
            |t, v| {
                if let Track::$kind(t) = t {
                    let all = [$($value),+];
                    t.$field = all[(v.round().max(0.0) as usize).min(all.len() - 1)];
                }
            },
        )
        .choice(&[$($word),+])
    };
}

/// A row of `$kind`'s table: what calls its notes off, or lets them go.
macro_rules! tag {
    ($kind:ident) => {
        pick!($kind, "called off by", tag, [
            None => "none",
            Some(TagName::Payout) => "payout",
            Some(TagName::Streak) => "streak",
            Some(TagName::Riser) => "riser",
            Some(TagName::Shimmer) => "shimmer",
        ])
    };
}

/// A row of `$kind`'s table: the lowest MIDI note its key's tonic is put
/// at.
macro_rules! register {
    ($kind:ident) => {
        whole!($kind, "register", (0.0, 127.0), 1.0, register: i32)
    };
}

/// Rows of `$kind`'s table: its echo, and the echo's delay, interval and
/// velocity while it has one.
macro_rules! echo {
    ($kind:ident) => {
        [
            toggle!($kind, "echo", echo, ECHO),
            inner!($kind, "echo (s)", (0.0, 0.5), 0.005, echo, .secs),
            inner!($kind, "echo semitones", (-24.0, 24.0), 0.5, echo, .semitones),
            inner!($kind, "echo vel", UNIT, 0.01, echo, .vel),
        ]
    };
}

const UNIT: (f64, f64) = (0.0, 1.0);

/// An echo turned on: a bounce a little after, a semitone over, softer.
const ECHO: Echo = Echo {
    secs: 0.03,
    semitones: 1.0,
    vel: 0.3,
};

/// What a track of notes is timed by: changed, its notes retimed
/// ([`super::Notes::retime`]).
const TIME: Def = Def::new(
    ("timed by", UNIT, 1.0),
    &["time"],
    |t| match t {
        Track::Notes(n) => Some(f64::from(u8::from(n.time == Time::Secs))),
        _ => None,
    },
    |t, v| {
        if let Track::Notes(n) = t {
            n.retime(if v >= 0.5 { Time::Secs } else { Time::Grid });
        }
    },
)
.choice(&["the grid", "seconds"]);

/// Whether a track of notes plays degrees or a drum (its notes on its one
/// row: [`super::Notes::set_drum`]).
const DRUM: Def = Def::new(
    ("plays", UNIT, 1.0),
    &["drum"],
    |t| match t {
        Track::Notes(n) => Some(f64::from(u8::from(n.drum.is_some()))),
        _ => None,
    },
    |t, v| {
        if let Track::Notes(n) = t {
            let drum = n.drum.unwrap_or(60.0);
            n.set_drum((v >= 0.5).then_some(drum));
        }
    },
)
.choice(&["degrees", "a drum"]);

/// A drum's MIDI note, while it has one.
const DRUM_NOTE: Def = Def::new(
    ("drum note", (0.0, 127.0), 1.0),
    &["drum"],
    |t| match t {
        Track::Notes(n) => n.drum,
        _ => None,
    },
    |t, v| {
        if let Track::Notes(n) = t {
            if n.drum.is_some() {
                n.drum = Some(v.round());
            }
        }
    },
);

/// A track of notes (on the grid, or timed by seconds; its notes are its
/// roll's).
static NOTES: [Def; 24] = {
    let [echo, echo_secs, echo_semitones, echo_vel] = echo!(Notes);
    [
        field!(Notes, "level", UNIT, 0.01, level),
        TIME,
        pick!(Notes, "plays when", when, [
            When::Always => "always",
            When::Keyless => "no key known",
        ]),
        pick!(Notes, "counted from", anchor, [
            Anchor::Hit => "the hit",
            Anchor::Event => "the event",
        ]),
        whole!(Notes, "start (bars)", (-4.0, 4.0), 1.0, at_bars: i32),
        whole!(Notes, "start (ticks)", (-3840.0, 3840.0), 60.0, at: i32),
        field!(Notes, "start (s)", (0.0, 2.0), 0.005, at_secs),
        register!(Notes),
        DRUM,
        DRUM_NOTE,
        field!(Notes, "spread", UNIT, 0.01, spread),
        echo,
        echo_secs,
        echo_semitones,
        echo_vel,
        toggle!(Notes, "level by size", size_level, [0.5, 1.0]),
        inner!(Notes, "at none", UNIT, 0.01, size_level, [0]),
        inner!(Notes, "at full", UNIT, 0.01, size_level, [1]),
        toggle!(Notes, "bright", bright, [0.5, 0.1, 0.3]),
        inner!(Notes, "bright from", UNIT, 0.01, bright, [0]),
        inner!(Notes, "bright a step", (0.0, 0.2), 0.005, bright, [1]),
        inner!(Notes, "bright by size", UNIT, 0.01, bright, [2]),
        tag!(Notes),
        pick!(Notes, "jingle lasts", lasts, [false => "its length", true => "to its last note"]),
    ]
};

static CLINK: [Def; 8] = {
    let [echo, echo_secs, echo_semitones, echo_vel] = echo!(Clink);
    [
        field!(Clink, "level", UNIT, 0.01, level),
        field!(Clink, "thick", UNIT, 0.01, thick),
        field!(Clink, "within (s)", UNIT, 0.01, within),
        register!(Clink),
        echo,
        echo_secs,
        echo_semitones,
        echo_vel,
    ]
};

/// How long a shower pours: its bars, or (none) its beats.
const POURS: Def = Def::new(
    ("bars", (1.0, 16.0), 1.0),
    &["bars", "beats"],
    |t| match t {
        Track::Shower(s) if s.bars > 0 => Some(f64::from(s.bars)),
        Track::Shower(s) => Some(f64::from(s.beats)),
        _ => None,
    },
    |t, v| {
        let v = v.round().max(1.0) as u32;
        match t {
            Track::Shower(s) if s.bars > 0 => s.bars = v,
            Track::Shower(s) => s.beats = v,
            _ => {}
        }
    },
)
.named(|t| match t {
    Track::Shower(s) if s.bars == 0 => "beats",
    _ => "bars",
})
.ranged(|t| match t {
    Track::Shower(s) if s.bars == 0 => (1.0, 16.0),
    _ => (1.0, 4.0),
});

/// Whether a shower pours for bars or beats (as long as it poured, four
/// beats a bar).
const POURS_FOR: Def = Def::new(
    ("pours for", UNIT, 1.0),
    &["bars", "beats"],
    |t| match t {
        Track::Shower(s) => Some(f64::from(u8::from(s.bars == 0))),
        _ => None,
    },
    |t, v| match t {
        Track::Shower(s) if v >= 0.5 && s.bars > 0 => (s.beats, s.bars) = (s.bars * 4, 0),
        Track::Shower(s) if v < 0.5 && s.bars == 0 => {
            (s.bars, s.beats) = (s.beats.div_ceil(4).max(1), 0);
        }
        _ => {}
    },
)
.choice(&["bars", "beats"]);

static SHOWER: [Def; 11] = [
    whole!(Shower, "a beat", (1.0, 16.0), 1.0, per_beat: u32),
    POURS,
    field!(Shower, "vel", UNIT, 0.01, vel),
    field!(Shower, "thin", UNIT, 0.01, thin),
    field!(Shower, "jitter", UNIT, 0.01, jitter),
    field!(Shower, "spread", UNIT, 0.01, spread),
    POURS_FOR,
    register!(Shower),
    whole!(Shower, "start (bars)", (-4.0, 4.0), 1.0, at_bars: i32),
    whole!(Shower, "start (ticks)", (-3840.0, 3840.0), 60.0, at: i32),
    tag!(Shower),
];

/// A trail's degrees' range: its scale's rows.
fn trail_rows(t: &Track) -> (f64, f64) {
    match t {
        Track::Trail(t) => (1.0, f64::from(t.scale.top())),
        _ => (1.0, 15.0),
    }
}

/// A trail's lowest (`0`) or highest (`1`) degree.
const fn degree(name: &'static str, end: usize) -> Def {
    let get: fn(&Track) -> Option<f64> = match end {
        0 => |t| match t {
            Track::Trail(t) => Some(f64::from(t.degree[0])),
            _ => None,
        },
        _ => |t| match t {
            Track::Trail(t) => Some(f64::from(t.degree[1])),
            _ => None,
        },
    };
    let set: fn(&mut Track, f64) = match end {
        0 => |t, v| {
            if let Track::Trail(t) = t {
                t.degree[0] = v.round() as i32;
            }
        },
        _ => |t, v| {
            if let Track::Trail(t) = t {
                t.degree[1] = v.round() as i32;
            }
        },
    };
    Def::new((name, (1.0, 15.0), 1.0), &["degree"], get, set).ranged(trail_rows)
}

static TRAIL: [Def; 8] = [
    whole!(Trail, "sixteenths", (1.0, 16.0), 1.0, count: u32),
    field!(Trail, "chance", UNIT, 0.01, chance),
    degree("lowest", 0),
    degree("highest", 1),
    field!(Trail, "vel", UNIT, 0.01, vel),
    field!(Trail, "spread", UNIT, 0.01, spread),
    register!(Trail),
    tag!(Trail),
];

static CLIMB: [Def; 7] = [
    field!(Climb, "vel", UNIT, 0.01, vel),
    field!(Climb, "louder a bell", (0.0, 0.1), 0.005, vel_step),
    field!(Climb, "pan", (-1.0, 1.0), 0.01, pan),
    field!(Climb, "pan a bell", (-0.2, 0.2), 0.01, pan_step),
    whole!(Climb, "sixteenths", (0.0, 8.0), 1.0, sixteenths: u32),
    register!(Climb),
    tag!(Climb),
];

/// A call's word: its place among the announcer's ([`SAID`]).
static CALL: [Def; 1] = [Def::new(
    ("says", UNIT, 1.0),
    &["says"],
    |t| match t {
        Track::Call(c) => Some(SAID.iter().position(|w| *w == c.says).unwrap_or(0) as f64),
        _ => None,
    },
    |t, v| {
        if let Track::Call(c) = t {
            let k = (v.round().max(0.0) as usize).min(SAID.len() - 1);
            c.says = SAID[k].to_owned();
        }
    },
)
.choice(&SAID)];

static SUB: [Def; 1] = [pick!(Jingle, "from", from, [
    From::Now => "the event",
    From::End => "the end",
])];

/// `track`'s table.
pub fn table(track: &Track) -> &'static [Def] {
    match track {
        Track::Notes(_) => &NOTES,
        Track::Clink(_) => &CLINK,
        Track::Shower(_) => &SHOWER,
        Track::Trail(_) => &TRAIL,
        Track::Climb(_) => &CLIMB,
        Track::Call(_) => &CALL,
        Track::Jingle(_) => &SUB,
    }
}

/// A setting of a track as shown: its place, name, range, step, choices,
/// the file's keys it writes, and value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    /// Its place.
    pub param: Param,
    name: &'static str,
    range: (f64, f64),
    step: f64,
    choices: &'static [&'static str],
    keys: &'static [&'static str],
    /// Its value.
    pub value: f64,
}

impl Knob {
    /// Its name.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Its choices' names (none: a number).
    pub fn choices(&self) -> &'static [&'static str] {
        self.choices
    }

    /// The keys of a track's file it writes.
    pub fn keys(&self) -> &'static [&'static str] {
        self.keys
    }

    /// Its share of its range (0 to 1).
    pub fn share(&self) -> f64 {
        let (low, high) = self.range;
        ((self.value - low) / (high - low)).clamp(0.0, 1.0)
    }

    /// The value at `share` of its range, on its step: the steps' whole
    /// number from its lowest, written to as many places as the step and
    /// the lowest have (a step of 0.05 makes 0.7, not 0.7000000000000001).
    pub fn at(&self, share: f64) -> f64 {
        let (low, high) = self.range;
        let k = (share.clamp(0.0, 1.0) * (high - low) / self.step).round();
        let scale = 10_f64.powi(places(self.step).max(places(low)));
        ((low + k * self.step) * scale).round() / scale
    }

    /// Its value as it is shown: a choice's name, else to as many places
    /// as its step has.
    pub fn text(&self) -> String {
        match self.choices.get(self.value as usize) {
            Some(c) => (*c).to_owned(),
            None => format!("{:.*}", places(self.step) as usize, self.value),
        }
    }
}

/// The decimal places `x` is written to (as the tables write a step: a
/// few at most).
fn places(x: f64) -> i32 {
    (0..9)
        .find(|&p| {
            let scaled = x * 10_f64.powi(p);
            (scaled - scaled.round()).abs() < 1e-6
        })
        .unwrap_or(9)
}

/// The settings of `track`, as its table has them (those it has what they
/// set for).
pub fn knobs(track: &Track) -> Vec<Knob> {
    (table(track).iter().enumerate())
        .filter_map(|(param, def)| {
            Some(Knob {
                param,
                name: def.name_of.map_or(def.name, |f| f(track)),
                range: def.range_of.map_or(def.range, |f| f(track)),
                step: def.step,
                choices: def.choices,
                keys: def.keys,
                value: (def.get)(track)?,
            })
        })
        .collect()
}

/// `track`'s setting `param` set to `value` (one its table has not:
/// nothing).
pub(super) fn set(track: &mut Track, param: Param, value: f64) {
    if let Some(def) = table(track).get(param) {
        (def.set)(track, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jingle::Jingle;

    fn track(text: &str) -> Track {
        let m = Jingle::read("test", &format!("lands = \"now\"\n[[track]]\n{text}")).unwrap();
        m.tracks()[0].clone()
    }

    /// Every table of a track of notes starts with its level; a shower's
    /// length is its bars or its beats, as it pours; a trail's degrees go
    /// as high as its scale's rows.
    #[test]
    fn a_kind_s_table_reads_its_track() {
        let grid = track("kind = \"notes\"\ninstrument = \"Pop\"\nnotes = [{ degree = 1 }]\n");
        let secs = track(
            "kind = \"notes\"\ninstrument = \"Pop\"\ntime = \"secs\"\ndrum = 60\nnotes = [{ secs = 0.1 }]\n",
        );
        assert_eq!(knobs(&grid)[LEVEL].name(), "level");
        assert_eq!(knobs(&secs)[LEVEL].name(), "level");
        let shower = |pours: &str| {
            track(&format!("kind = \"shower\"\ninstruments = [\"CoinA\"]\ndegrees = [1]\nper_beat = 4\n{pours}\nvel = 0.5\n"))
        };
        let (bars, beats) = (shower("bars = 2"), shower("beats = 6"));
        assert_eq!(
            (knobs(&bars)[1].name(), knobs(&bars)[1].value),
            ("bars", 2.0)
        );
        assert_eq!(
            (knobs(&beats)[1].name(), knobs(&beats)[1].value),
            ("beats", 6.0)
        );
        let mut b = beats.clone();
        set(&mut b, 1, 8.0);
        assert_eq!(knobs(&b)[1].value, 8.0);
        let trail = track("kind = \"trail\"\ninstrument = \"Glitter\"\nscale = \"chord\"\ncount = 4\nchance = 0.5\ndegree = [2, 6]\nvel = 0.5\n");
        assert_eq!(knobs(&trail)[3].at(1.0), 8.0, "the chord's top");
    }

    /// A share is set on the step, written as the step is: no float's
    /// tail (0.7, not 0.7000000000000001), whatever the share.
    #[test]
    fn a_share_lands_on_the_step() {
        let knob = |range, step| Knob {
            param: 0,
            name: "x",
            range,
            step,
            choices: &[],
            keys: &[],
            value: 0.0,
        };
        assert_eq!(knob((0.0, 1.0), 0.05).at(0.734_126_9), 0.75);
        assert_eq!(knob((0.0, 1.0), 0.05).at(0.7), 0.7);
        assert_eq!(knob((0.0, 0.1), 0.005).at(0.3), 0.03);
        assert_eq!(knob((-0.2, 0.2), 0.01).at(0.5), 0.0);
        assert_eq!(knob((0.5, 2.0), 0.25).at(0.4), 1.0);
        assert_eq!(knob((1.0, 16.0), 1.0).at(0.5), 9.0);
    }
}
