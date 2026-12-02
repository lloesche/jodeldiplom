//! A track's settings as an editor shows them ([`knobs`]): one table a
//! kind of track ([`Def`]), each setting its name, its range and step (or
//! its choices) and how it is read and written, so what a kind shows and
//! what it sets are the same row. A setting is named by its place in its
//! track's table (a [`Param`]); every table of a track of notes starts
//! with its level ([`LEVEL`]), which the overview's level LEDs set.

use super::{From, Says, Time, Track};

/// A setting's place in its track's table ([`knobs`]).
pub type Param = usize;

/// A track of notes' level: the first of its table.
pub const LEVEL: Param = 0;

/// A setting of a kind of track: its name, its lowest and highest (a
/// choice's: its places), its step (a whole number's 1), its choices'
/// names (none: a number), and how it is read from a track and written to
/// one (a track of another kind: none, nothing).
pub struct Def {
    /// Its name.
    pub name: &'static str,
    /// Its lowest and highest.
    pub range: (f64, f64),
    /// Its step.
    pub step: f64,
    /// Its choices' names.
    pub choices: &'static [&'static str],
    get: fn(&Track) -> Option<f64>,
    set: fn(&mut Track, f64),
}

/// A row of a kind's table: `$kind`'s setting `$name`, `$t` the kind's
/// own, read as `$get` (an `f64`) and written as `$set` with `$v`.
macro_rules! def {
    ($kind:ident, $name:literal, $range:expr, $step:expr, $choices:expr,
     |$t:ident| $get:expr, |$tt:ident, $v:ident| $set:expr) => {
        Def {
            name: $name,
            range: $range,
            step: $step,
            choices: $choices,
            get: |t| match t {
                Track::$kind($t) => Some($get),
                _ => None,
            },
            set: |t, $v| {
                if let Track::$kind($tt) = t {
                    $set;
                }
            },
        }
    };
}

const UNIT: (f64, f64) = (0.0, 1.0);
const NONE: &[&str] = &[];

/// A count's value written (a whole number, not under 0).
fn whole(v: f64) -> u32 {
    v.round().max(0.0) as u32
}

/// A track of notes on the grid: its level (the grid is its editor).
static NOTES: [Def; 1] = [def!(
    Notes,
    "level",
    UNIT,
    0.01,
    NONE,
    |t| t.level,
    |t, v| t.level = v
)];

/// A track of notes timed by seconds.
static SECS: [Def; 3] = [
    def!(Notes, "level", UNIT, 0.01, NONE, |t| t.level, |t, v| t
        .level =
        v),
    def!(
        Notes,
        "start (s)",
        (0.0, 2.0),
        0.01,
        NONE,
        |t| t.at_secs,
        |t, v| t.at_secs = v
    ),
    def!(Notes, "spread", UNIT, 0.01, NONE, |t| t.spread, |t, v| t
        .spread =
        v),
];

static CLINK: [Def; 3] = [
    def!(Clink, "level", UNIT, 0.01, NONE, |t| t.level, |t, v| t
        .level =
        v),
    def!(Clink, "thick", UNIT, 0.01, NONE, |t| t.thick, |t, v| t
        .thick =
        v),
    def!(
        Clink,
        "within (s)",
        UNIT,
        0.01,
        NONE,
        |t| t.within,
        |t, v| t.within = v
    ),
];

/// A shower pouring for bars.
static SHOWER_BARS: [Def; 6] = [
    def!(
        Shower,
        "a beat",
        (1.0, 16.0),
        1.0,
        NONE,
        |t| f64::from(t.per_beat),
        |t, v| t.per_beat = whole(v)
    ),
    def!(
        Shower,
        "bars",
        (1.0, 4.0),
        1.0,
        NONE,
        |t| f64::from(t.bars),
        |t, v| t.bars = whole(v)
    ),
    def!(Shower, "vel", UNIT, 0.01, NONE, |t| t.vel, |t, v| t.vel = v),
    def!(Shower, "thin", UNIT, 0.01, NONE, |t| t.thin, |t, v| t
        .thin =
        v),
    def!(Shower, "jitter", UNIT, 0.01, NONE, |t| t.jitter, |t, v| t
        .jitter =
        v),
    def!(Shower, "spread", UNIT, 0.01, NONE, |t| t.spread, |t, v| t
        .spread =
        v),
];

/// A shower pouring for beats.
static SHOWER_BEATS: [Def; 6] = [
    def!(
        Shower,
        "a beat",
        (1.0, 16.0),
        1.0,
        NONE,
        |t| f64::from(t.per_beat),
        |t, v| t.per_beat = whole(v)
    ),
    def!(
        Shower,
        "beats",
        (1.0, 16.0),
        1.0,
        NONE,
        |t| f64::from(t.beats),
        |t, v| t.beats = whole(v)
    ),
    def!(Shower, "vel", UNIT, 0.01, NONE, |t| t.vel, |t, v| t.vel = v),
    def!(Shower, "thin", UNIT, 0.01, NONE, |t| t.thin, |t, v| t
        .thin =
        v),
    def!(Shower, "jitter", UNIT, 0.01, NONE, |t| t.jitter, |t, v| t
        .jitter =
        v),
    def!(Shower, "spread", UNIT, 0.01, NONE, |t| t.spread, |t, v| t
        .spread =
        v),
];

static TRAIL: [Def; 6] = [
    def!(
        Trail,
        "sixteenths",
        (1.0, 16.0),
        1.0,
        NONE,
        |t| f64::from(t.count),
        |t, v| t.count = whole(v)
    ),
    def!(Trail, "chance", UNIT, 0.01, NONE, |t| t.chance, |t, v| t
        .chance =
        v),
    def!(
        Trail,
        "lowest",
        (1.0, 15.0),
        1.0,
        NONE,
        |t| f64::from(t.degree[0]),
        |t, v| t.degree[0] = v.round() as i32
    ),
    def!(
        Trail,
        "highest",
        (1.0, 15.0),
        1.0,
        NONE,
        |t| f64::from(t.degree[1]),
        |t, v| t.degree[1] = v.round() as i32
    ),
    def!(Trail, "vel", UNIT, 0.01, NONE, |t| t.vel, |t, v| t.vel = v),
    def!(Trail, "spread", UNIT, 0.01, NONE, |t| t.spread, |t, v| t
        .spread =
        v),
];

static CLIMB: [Def; 5] = [
    def!(Climb, "vel", UNIT, 0.01, NONE, |t| t.vel, |t, v| t.vel = v),
    def!(
        Climb,
        "louder a bell",
        (0.0, 0.1),
        0.005,
        NONE,
        |t| t.vel_step,
        |t, v| t.vel_step = v
    ),
    def!(Climb, "pan", (-1.0, 1.0), 0.01, NONE, |t| t.pan, |t, v| t
        .pan =
        v),
    def!(
        Climb,
        "pan a bell",
        (-0.2, 0.2),
        0.01,
        NONE,
        |t| t.pan_step,
        |t, v| t.pan_step = v
    ),
    def!(
        Climb,
        "sixteenths",
        (0.0, 8.0),
        1.0,
        NONE,
        |t| f64::from(t.sixteenths),
        |t, v| t.sixteenths = whole(v)
    ),
];

static CALL: [Def; 1] = [def!(
    Call,
    "says",
    (0.0, 1.0),
    1.0,
    &["the tier", "times"],
    |t| f64::from(u8::from(t.says == Says::Times)),
    |t, v| t.says = if v >= 0.5 { Says::Times } else { Says::Name }
)];

static SUB: [Def; 1] = [def!(
    Moment,
    "from",
    (0.0, 1.0),
    1.0,
    &["the event", "the end"],
    |t| f64::from(u8::from(t.from == From::End)),
    |t, v| t.from = if v >= 0.5 { From::End } else { From::Now }
)];

/// `track`'s table.
pub fn table(track: &Track) -> &'static [Def] {
    match track {
        Track::Notes(n) if n.time == Time::Secs => &SECS,
        Track::Notes(_) => &NOTES,
        Track::Clink(_) => &CLINK,
        Track::Shower(s) if s.bars > 0 => &SHOWER_BARS,
        Track::Shower(_) => &SHOWER_BEATS,
        Track::Trail(_) => &TRAIL,
        Track::Climb(_) => &CLIMB,
        Track::Call(_) => &CALL,
        Track::Moment(_) => &SUB,
    }
}

/// A setting of a track as shown: its row of its table and its value.
#[derive(Clone, Copy)]
pub struct Knob {
    /// Its place.
    pub param: Param,
    /// Its row.
    pub def: &'static Def,
    /// Its value.
    pub value: f64,
}

impl std::fmt::Debug for Knob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} = {}", self.def.name, self.text())
    }
}

impl PartialEq for Knob {
    fn eq(&self, other: &Knob) -> bool {
        self.param == other.param && self.value == other.value && std::ptr::eq(self.def, other.def)
    }
}

impl Knob {
    /// Its name.
    pub fn name(&self) -> &'static str {
        self.def.name
    }

    /// Its choices' names (none: a number).
    pub fn choices(&self) -> &'static [&'static str] {
        self.def.choices
    }

    /// Its share of its range (0 to 1).
    pub fn share(&self) -> f64 {
        let (low, high) = self.def.range;
        ((self.value - low) / (high - low)).clamp(0.0, 1.0)
    }

    /// The value at `share` of its range, on its step.
    pub fn at(&self, share: f64) -> f64 {
        let (low, high) = self.def.range;
        let step = self.def.step;
        let v = low + share.clamp(0.0, 1.0) * (high - low);
        ((v - low) / step).round() * step + low
    }

    /// Its value as it is shown.
    pub fn text(&self) -> String {
        match self.def.choices.get(self.value as usize) {
            Some(c) => (*c).to_owned(),
            None if self.def.step >= 1.0 => format!("{}", self.value.round() as i64),
            None => format!("{:.2}", self.value),
        }
    }
}

/// The settings of `track`, as its table has them.
pub fn knobs(track: &Track) -> Vec<Knob> {
    (table(track).iter().enumerate())
        .filter_map(|(param, def)| {
            Some(Knob {
                param,
                def,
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
