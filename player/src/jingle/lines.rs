//! A track's lines in an editor ([`Track::lines`]): what of it is not a
//! number or a plain choice of its table ([`super::knobs`]), each a line
//! of its own carrying what it shows, the keys of the file it writes, and
//! the edits its controls make ([`Line::choices`], [`Line::items`],
//! [`Line::grow`]): what changes more than its own field (a track retimed,
//! made a drum, a shower poured for beats), its scale and transpose, its
//! instruments, a coin's degrees, its keyless notes, the jingle a jingle
//! inside plays. The Sequencer tab draws them; the editor's key map (its
//! table's keys and its lines') is what a test holds against a file's keys
//! ([`Track::fixed`]: the keys no editor changes, and why).

use super::edit::{Pour, TrackOp, DRUM_NOTE};
use super::{Keyless, KeylessWord, Scale, Time, Track};

/// The most items a list grows to (a clink's degrees, keyless notes).
pub const MOST: usize = 8;
/// A keyless note turned on: the chord's lowest high note.
pub const KEYLESS_NOTE: f64 = 96.0;

/// A line of a track's own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Line<'a> {
    /// A track of one instrument's instrument (its head's).
    Instrument(&'a str),
    /// A track of notes' timing.
    Time(Time),
    /// A track of notes' pitch: degrees, or (its MIDI note) a drum.
    Drum(Option<f64>),
    /// Its scale.
    Scale(Scale),
    /// Whether a track of notes' degrees follow the transpose.
    Transposes(bool),
    /// What a shower pours for.
    Pours(Pour),
    /// A clink's or a shower's instruments.
    Instruments(&'a [String]),
    /// A clink's or a shower's degrees.
    Degrees(&'a [i32]),
    /// What its notes play with no key known.
    Keyless(&'a Keyless),
    /// The jingle a jingle inside plays.
    Jingle(&'a str),
}

/// A choice a line offers: its word, the edit choosing it, whether it is
/// the one chosen.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    /// Its word.
    pub word: &'static str,
    /// The edit choosing it.
    pub op: TrackOp,
    /// Whether it is the one chosen.
    pub on: bool,
}

/// An item of a line (an instrument, a degree, a keyless note, a jingle):
/// as it is shown, and the edits a step back and on make (none: no
/// further).
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    /// As it is shown.
    pub said: String,
    /// A step back.
    pub back: Option<TrackOp>,
    /// A step on.
    pub on: Option<TrackOp>,
}

/// What a list's items step through: the library's instruments, and the
/// jingles a jingle inside may play.
#[derive(Clone, Copy, Debug, Default)]
pub struct Choices<'a> {
    /// The instruments, by name.
    pub instruments: &'a [String],
    /// The jingles a jingle inside may play, by name.
    pub jingles: &'a [String],
}

impl Track {
    /// Its lines, in their order. A drum plays its one note: no scale,
    /// no keyless notes (its notes have no degrees). A climb goes up the
    /// chord: its scale and its keyless notes are the chord's, none to
    /// choose (the check holds it so).
    pub fn lines(&self) -> Vec<Line<'_>> {
        let mut lines = Vec::new();
        if let Some(i) = self.instrument().filter(|_| !self.plays_many()) {
            lines.push(Line::Instrument(i));
        }
        let pitched = match self {
            Track::Notes(n) => {
                lines.extend([Line::Time(n.time), Line::Drum(n.drum)]);
                n.drum.is_none()
            }
            Track::Climb(_) => false,
            _ => true,
        };
        let tone = self.tone().filter(|_| pitched);
        if let Some((scale, _)) = tone {
            lines.push(Line::Scale(scale));
        }
        match self {
            Track::Notes(n) => lines.push(Line::Transposes(n.transposes)),
            Track::Shower(s) => lines.push(Line::Pours(match s.bars {
                0 => Pour::Beats,
                _ => Pour::Bars,
            })),
            Track::Jingle(sub) => lines.push(Line::Jingle(&sub.jingle)),
            _ => {}
        }
        if self.plays_many() {
            lines.push(Line::Instruments(self.instruments()));
        }
        if let Some(d) = self.degrees() {
            lines.push(Line::Degrees(d));
        }
        if let Some((_, keyless)) = tone {
            lines.push(Line::Keyless(keyless));
        }
        lines
    }

    /// The keys of its file no editor changes, and why.
    pub fn fixed(&self) -> Vec<(&'static str, &'static str)> {
        let mut fixed = vec![(
            "kind",
            "a track's kind is what it is: another is another track",
        )];
        let drum = "a drum plays its one note: its notes have no degrees";
        let chord = "a climb goes up the chord: its scale and keyless notes the chord's";
        match self {
            Track::Notes(n) if n.drum.is_some() => {
                fixed.extend([("scale", drum), ("keyless", drum)])
            }
            Track::Climb(_) => fixed.extend([("scale", chord), ("keyless", chord)]),
            _ => {}
        }
        fixed
    }
}

impl Line<'_> {
    /// Its name, as shown before it.
    pub fn name(&self) -> &'static str {
        match self {
            Line::Instrument(_) => "instrument",
            Line::Time(_) => "timed by",
            Line::Drum(_) => "plays",
            Line::Scale(_) => "scale",
            Line::Transposes(_) => "transpose",
            Line::Pours(_) => "pours for",
            Line::Instruments(_) => "instruments",
            Line::Degrees(_) => "degrees",
            Line::Keyless(_) => "no key",
            Line::Jingle(_) => "jingle",
        }
    }

    /// The keys of a track's file it writes.
    pub fn keys(&self) -> &'static [&'static str] {
        match self {
            Line::Instrument(_) => &["instrument"],
            Line::Time(_) => &["time"],
            Line::Drum(_) => &["drum"],
            Line::Scale(_) => &["scale"],
            Line::Transposes(_) => &["transposes"],
            Line::Pours(_) => &["bars", "beats"],
            Line::Instruments(_) => &["instruments"],
            Line::Degrees(_) => &["degrees"],
            Line::Keyless(_) => &["keyless"],
            Line::Jingle(_) => &["jingle"],
        }
    }

    /// The choices it offers side by side (none: it is a list's items).
    pub fn choices(&self) -> Vec<Choice> {
        let choice = |word, op, on| Choice { word, op, on };
        match *self {
            Line::Time(now) => [(Time::Grid, "the grid"), (Time::Secs, "seconds")]
                .map(|(t, w)| choice(w, TrackOp::Time(t), t == now))
                .into(),
            Line::Drum(now) => vec![
                choice("degrees", TrackOp::Drum(None), now.is_none()),
                choice(
                    "a drum",
                    TrackOp::Drum(Some(now.unwrap_or(DRUM_NOTE))),
                    now.is_some(),
                ),
            ],
            Line::Scale(now) => [
                (Scale::Diatonic, "diatonic"),
                (Scale::Pentatonic, "pentatonic"),
                (Scale::Chord, "chord"),
            ]
            .map(|(s, w)| choice(w, TrackOp::Scale(s), s == now))
            .into(),
            Line::Transposes(now) => [(false, "its own degrees"), (true, "follows transpose")]
                .map(|(on, w)| choice(w, TrackOp::Transposes(on), on == now))
                .into(),
            Line::Pours(now) => [(Pour::Bars, "bars"), (Pour::Beats, "beats")]
                .map(|(p, w)| choice(w, TrackOp::Pours(p), p == now))
                .into(),
            Line::Keyless(now) => {
                let notes = keyless_notes(now);
                [
                    (Keyless::NONE, "nothing"),
                    (Keyless::Word(KeylessWord::Chord), "the chord"),
                    (Keyless::Midi(notes[0]), "a note"),
                    (Keyless::Cycle(notes), "notes in turn"),
                ]
                .map(|(k, w)| {
                    let on = kind(&k) == kind(now);
                    choice(w, TrackOp::Keyless(k), on)
                })
                .into()
            }
            Line::Instrument(_) | Line::Instruments(_) | Line::Degrees(_) | Line::Jingle(_) => {
                Vec::new()
            }
        }
    }

    /// Its items, each a step either way among `choices` (a degree or a
    /// keyless note one up or down).
    pub fn items(&self, choices: Choices<'_>) -> Vec<Item> {
        let names = |now: &[String], each: fn(Vec<String>) -> TrackOp| {
            (0..now.len())
                .map(|i| {
                    let to = |by| {
                        let mut list = now.to_vec();
                        list[i] = stepped(choices.instruments, &now[i], by)?.clone();
                        Some(each(list))
                    };
                    Item {
                        said: now[i].clone(),
                        back: to(-1),
                        on: to(1),
                    }
                })
                .collect()
        };
        let numbers =
            |now: Vec<f64>, each: &dyn Fn(Vec<f64>) -> TrackOp, said: fn(f64) -> String| {
                (0..now.len())
                    .map(|i| {
                        let to = |by: f64| {
                            let mut list = now.clone();
                            list[i] += by;
                            Some(each(list))
                        };
                        Item {
                            said: said(now[i]),
                            back: to(-1.0),
                            on: to(1.0),
                        }
                    })
                    .collect()
            };
        let whole = |v: f64| format!("{}", v.round() as i64);
        match *self {
            Line::Instrument(now) => names(&[now.to_owned()], TrackOp::Instruments),
            Line::Instruments(now) => names(now, TrackOp::Instruments),
            Line::Degrees(now) => {
                let to = |d: Vec<f64>| TrackOp::Degrees(d.iter().map(|&d| d as i32).collect());
                numbers(now.iter().map(|&d| f64::from(d)).collect(), &to, whole)
            }
            Line::Keyless(Keyless::Midi(m)) => {
                let to = |m: Vec<f64>| TrackOp::Keyless(Keyless::Midi(m[0].clamp(0.0, 127.0)));
                numbers(vec![*m], &to, whole)
            }
            Line::Keyless(Keyless::Cycle(c)) => {
                let to = |c: Vec<f64>| {
                    TrackOp::Keyless(Keyless::Cycle(
                        c.iter().map(|m| m.clamp(0.0, 127.0)).collect(),
                    ))
                };
                numbers(c.clone(), &to, whole)
            }
            Line::Jingle(now) => {
                let to = |by| stepped(choices.jingles, now, by).map(|j| TrackOp::Jingle(j.clone()));
                vec![Item {
                    said: now.to_owned(),
                    back: to(-1),
                    on: to(1),
                }]
            }
            _ => Vec::new(),
        }
    }

    /// Of a list: one added (its last again; [`MOST`] at most) and its last
    /// taken away (one left at least); none for a line that is no list.
    pub fn grow(&self) -> Option<(Option<TrackOp>, Option<TrackOp>)> {
        fn grown<T: Clone>(
            now: &[T],
            each: impl Fn(Vec<T>) -> TrackOp,
        ) -> (Option<TrackOp>, Option<TrackOp>) {
            let more = (now.last().filter(|_| now.len() < MOST))
                .map(|last| each([now, std::slice::from_ref(last)].concat()));
            let less = (now.len() > 1).then(|| each(now[..now.len() - 1].to_vec()));
            (more, less)
        }
        match *self {
            Line::Instruments(now) => Some(grown(now, TrackOp::Instruments)),
            Line::Degrees(now) => Some(grown(now, TrackOp::Degrees)),
            Line::Keyless(Keyless::Cycle(c)) => {
                Some(grown(c, |c| TrackOp::Keyless(Keyless::Cycle(c))))
            }
            _ => None,
        }
    }
}

/// The notes keyless notes `k` play (one where they are not notes: the
/// chord's lowest high note), what a choice of them starts from.
fn keyless_notes(k: &Keyless) -> Vec<f64> {
    match k {
        Keyless::Midi(m) => vec![*m],
        Keyless::Cycle(c) if !c.is_empty() => c.clone(),
        _ => vec![KEYLESS_NOTE],
    }
}

/// Which of the four kinds of keyless notes `k` is (nothing, the chord,
/// a note, notes in turn), by its place among them.
fn kind(k: &Keyless) -> usize {
    match k {
        Keyless::Word(KeylessWord::None) => 0,
        Keyless::Word(KeylessWord::Chord) => 1,
        Keyless::Midi(_) => 2,
        Keyless::Cycle(_) => 3,
    }
}

/// The choice `by` steps from `now` among `choices` (round past either
/// end; one not among them steps to the first or the last; none among no
/// choices).
pub fn stepped<'c>(choices: &'c [String], now: &str, by: i32) -> Option<&'c String> {
    let n = choices.len() as i32;
    let k = match choices.iter().position(|c| c == now) {
        Some(at) => (at as i32 + by).rem_euclid(n.max(1)),
        None if by > 0 => 0,
        None => n - 1,
    };
    choices.get(usize::try_from(k).ok()?)
}
