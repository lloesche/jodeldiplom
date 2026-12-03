//! A track's settings as an editor shows them ([`knobs`]): one table a
//! kind of track ([`Def`]), each setting its name, its range and step (or
//! its choices) and how it is read and written, so what a kind shows and
//! what it sets are the same row. A setting is named by its place in its
//! track's table (a [`Param`]); every table of a track of notes starts
//! with its level ([`LEVEL`]), which the overview's level LEDs set. A row
//! may take its name or its range from the track (a shower poured for
//! bars or for beats; a trail's degrees within its scale's rows).

use super::{From, Time, Track};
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
/// names (none: a number), and how it is read from a track and written to
/// one (a track of another kind: none, nothing); its name and its range
/// found from the track where they depend on it.
pub struct Def {
    name: &'static str,
    range: (f64, f64),
    step: f64,
    choices: &'static [&'static str],
    get: fn(&Track) -> Option<f64>,
    set: fn(&mut Track, f64),
    name_of: Option<NameOf>,
    range_of: Option<RangeOf>,
}

impl Def {
    /// A row of these, its name and range fixed.
    const fn new(
        (name, range, step): (&'static str, (f64, f64), f64),
        get: fn(&Track) -> Option<f64>,
        set: fn(&mut Track, f64),
    ) -> Def {
        Def {
            name,
            range,
            step,
            choices: &[],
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

/// A row of `$kind`'s table: its count field `$field` (a `u32`, a whole
/// number not under 0).
macro_rules! count {
    ($kind:ident, $name:literal, $range:expr, $field:ident) => {
        Def::new(
            ($name, $range, 1.0),
            |t| match t {
                Track::$kind(t) => Some(f64::from(t.$field)),
                _ => None,
            },
            |t, v| {
                if let Track::$kind(t) = t {
                    t.$field = v.round().max(0.0) as u32;
                }
            },
        )
    };
}

const UNIT: (f64, f64) = (0.0, 1.0);

/// A track of notes on the grid: its level (the grid is its editor).
static NOTES: [Def; 1] = [field!(Notes, "level", UNIT, 0.01, level)];

/// A track of notes timed by seconds.
static SECS: [Def; 3] = [
    field!(Notes, "level", UNIT, 0.01, level),
    field!(Notes, "start (s)", (0.0, 2.0), 0.01, at_secs),
    field!(Notes, "spread", UNIT, 0.01, spread),
];

static CLINK: [Def; 3] = [
    field!(Clink, "level", UNIT, 0.01, level),
    field!(Clink, "thick", UNIT, 0.01, thick),
    field!(Clink, "within (s)", UNIT, 0.01, within),
];

/// How long a shower pours: its bars, or (none) its beats.
const POURS: Def = Def::new(
    ("bars", (1.0, 16.0), 1.0),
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

static SHOWER: [Def; 6] = [
    count!(Shower, "a beat", (1.0, 16.0), per_beat),
    POURS,
    field!(Shower, "vel", UNIT, 0.01, vel),
    field!(Shower, "thin", UNIT, 0.01, thin),
    field!(Shower, "jitter", UNIT, 0.01, jitter),
    field!(Shower, "spread", UNIT, 0.01, spread),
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
    Def::new((name, (1.0, 15.0), 1.0), get, set).ranged(trail_rows)
}

static TRAIL: [Def; 6] = [
    count!(Trail, "sixteenths", (1.0, 16.0), count),
    field!(Trail, "chance", UNIT, 0.01, chance),
    degree("lowest", 0),
    degree("highest", 1),
    field!(Trail, "vel", UNIT, 0.01, vel),
    field!(Trail, "spread", UNIT, 0.01, spread),
];

static CLIMB: [Def; 5] = [
    field!(Climb, "vel", UNIT, 0.01, vel),
    field!(Climb, "louder a bell", (0.0, 0.1), 0.005, vel_step),
    field!(Climb, "pan", (-1.0, 1.0), 0.01, pan),
    field!(Climb, "pan a bell", (-0.2, 0.2), 0.01, pan_step),
    count!(Climb, "sixteenths", (0.0, 8.0), sixteenths),
];

/// A call's word: its place among the announcer's ([`SAID`]).
static CALL: [Def; 1] = [Def::new(
    ("says", UNIT, 1.0),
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

static SUB: [Def; 1] = [Def::new(
    ("from", UNIT, 1.0),
    |t| match t {
        Track::Jingle(s) => Some(f64::from(u8::from(s.from == From::End))),
        _ => None,
    },
    |t, v| {
        if let Track::Jingle(s) = t {
            s.from = if v >= 0.5 { From::End } else { From::Now };
        }
    },
)
.choice(&["the event", "the end"])];

/// `track`'s table.
pub fn table(track: &Track) -> &'static [Def] {
    match track {
        Track::Notes(n) if n.time == Time::Secs => &SECS,
        Track::Notes(_) => &NOTES,
        Track::Clink(_) => &CLINK,
        Track::Shower(_) => &SHOWER,
        Track::Trail(_) => &TRAIL,
        Track::Climb(_) => &CLIMB,
        Track::Call(_) => &CALL,
        Track::Jingle(_) => &SUB,
    }
}

/// A setting of a track as shown: its place, name, range, step, choices
/// and value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    /// Its place.
    pub param: Param,
    name: &'static str,
    range: (f64, f64),
    step: f64,
    choices: &'static [&'static str],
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

    /// Its value as it is shown.
    pub fn text(&self) -> String {
        match self.choices.get(self.value as usize) {
            Some(c) => (*c).to_owned(),
            None if self.step >= 1.0 => format!("{}", self.value.round() as i64),
            None => format!("{:.2}", self.value),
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

/// The settings of `track`, as its table has them.
pub fn knobs(track: &Track) -> Vec<Knob> {
    (table(track).iter().enumerate())
        .filter_map(|(param, def)| {
            Some(Knob {
                param,
                name: def.name_of.map_or(def.name, |f| f(track)),
                range: def.range_of.map_or(def.range, |f| f(track)),
                step: def.step,
                choices: def.choices,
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
