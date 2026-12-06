//! Every key a track's file may hold is one the Sequencer tab edits: for
//! each kind of track and each of its keys (and each key of a note), an
//! edit the tab offers ([`Edit`]: a setting of its table, [`knobs`], or an
//! edit of its own, [`edits_of`] and [`note_edits`]) that changes what the
//! file says there. Walked over every built-in jingle's tracks and over a
//! track of each kind with every key it can hold written ([`every_key`]:
//! a field added to a kind of track is written there, its literal will not
//! build without it), so a key no edit reaches fails.

use super::edit::{Edit, NoteOp, Row, TrackOp};
use super::knobs::knobs;
use super::*;

/// The keys no edit changes (of a kind, or of any: `*`), and why: a
/// track's kind is what it is (a track of another kind is another track:
/// taken away, and one added); a climb goes up the chord, its scale and
/// keyless notes the chord's (the check holds it so: the tab shows
/// neither).
const FIXED: &[(&str, &str)] = &[("*", "kind"), ("climb", "scale"), ("climb", "keyless")];

/// One way to a change: edits made in turn (a setting a key depends on let
/// go of first, then the key's own).
type Way = Vec<Edit>;

/// The shares a setting is tried at: its ends, its middle, between.
const SHARES: [f64; 5] = [0.0, 1.0, 0.5, 0.25, 0.75];

/// What the file of track `t` says at `key` (none: it leaves it out).
fn said(t: &Track, key: &str) -> Option<toml::Value> {
    toml::Table::try_from(t).unwrap().get(key).cloned()
}

/// What the notes of track `t` say at `key`, in a fixed order (a note
/// moved keeps its value, another place): what a note's edit changes.
fn notes_said(t: &Track, key: &str) -> Vec<String> {
    let notes = match said(t, "notes") {
        Some(toml::Value::Array(a)) => a,
        _ => Vec::new(),
    };
    let mut at: Vec<String> = (notes.iter())
        .map(|n| format!("{:?}", n.get(key)))
        .collect();
    at.sort();
    at
}

/// The edits of their own the tab offers for `key` of track `k` (`t`):
/// its name (written in its head), its instruments (a step either way, one
/// added to a list), its scale and transpose (its foot, or its settings'
/// line), a coin's degrees, its keyless notes, the jingle a jingle inside
/// plays (their lines), its notes (its roll).
fn edits_of(t: &Track, k: usize, key: &str) -> Vec<Way> {
    let op = |op| Edit::track(k, op);

    if key == "transposes" {
        // Brightness is a track following the transpose's: let go of
        // first, where the track has it.
        let on = t.notes().is_some_and(|n| n.transposes);
        let mut dark: Way = settings_of(t, k, "bright").into_iter().take(1).collect();
        dark.push(op(TrackOp::Transposes(!on)));
        return vec![vec![op(TrackOp::Transposes(!on))], dark];
    }
    if key == "scale" {
        // Keyless on the chord is the chord's or the diatonic scale's:
        // let go of first, for the pentatonic.
        let scales = [Scale::Diatonic, Scale::Pentatonic, Scale::Chord];
        let keyless = op(TrackOp::Keyless(Keyless::NONE));
        return (scales.iter())
            .flat_map(|&s| {
                [
                    vec![op(TrackOp::Scale(s))],
                    vec![keyless.clone(), op(TrackOp::Scale(s))],
                ]
            })
            .collect();
    }
    each(match key {
        "name" => vec![op(TrackOp::Rename(Some("renamed".into())))],
        "instrument" => ["Pop", "Pluck"]
            .map(|i| op(TrackOp::Instruments(vec![i.into()])))
            .into(),
        "instruments" => {
            let more = [t.instruments(), &["Pop".to_owned()]].concat();
            vec![op(TrackOp::Instruments(more))]
        }

        "degrees" => {
            let more = [t.degrees().unwrap_or_default(), &[1]].concat();
            vec![op(TrackOp::Degrees(more))]
        }
        "keyless" => [
            Keyless::NONE,
            Keyless::Word(KeylessWord::Chord),
            Keyless::Midi(100.0),
            Keyless::Cycle(vec![96.0, 103.0]),
        ]
        .map(|k| op(TrackOp::Keyless(k)))
        .into(),
        "jingle" => vec![op(TrackOp::Jingle("another".into()))],
        "notes" => vec![Edit::note(k, 0, NoteOp::Delete)],
        _ => Vec::new(),
    })
}

/// The edits the roll and the foot offer for `key` of note `i` of the
/// track of notes `k` (`t`): moved on its axis (its step, or its seconds),
/// its degree shifted or made a range, its velocity, pan, detune and voice
/// stepped, held longer, shorter, as its patch holds it, in bars.
fn note_edits(t: &Notes, k: usize, i: usize, key: &str) -> Vec<Edit> {
    let n = &t.notes[i];
    let at = t.time.when(n);
    let note = |op| Edit::note(k, i, op);
    match key {
        "step" | "secs" => [5, 60, 240, -5, -60, -240]
            .map(|by| {
                note(NoteOp::Move {
                    step: at + by,
                    row: Row::of(n),
                })
            })
            .into(),
        "degree" => {
            // A row up or down (shifted, or dragged to the next chord tone
            // or octave on a track keyless on the chord), a range or one.
            let (low, _) = n.degree.map_or((1, 1), Degree::span);
            let dragged = [2, -2, 7, -7].map(|by| {
                note(NoteOp::Move {
                    step: at,
                    row: Row::Degree(low + by),
                })
            });
            [
                note(NoteOp::Shift(1)),
                note(NoteOp::Shift(-1)),
                note(NoteOp::Degree(Degree::Between([low, low + 1]))),
                note(NoteOp::Degree(Degree::Of(low))),
            ]
            .into_iter()
            .chain(dragged)
            .collect()
        }
        "vel" => [0.5, 0.9].map(|v| note(NoteOp::Vel(v))).into(),
        "pan" => [0.5, -0.5].map(|v| note(NoteOp::Pan(v))).into(),
        "detune" => [0.0, 0.25].map(|v| note(NoteOp::Detune(v))).into(),
        "len" | "hold" => vec![
            note(NoteOp::Stretch(None)),
            note(NoteOp::Bars(true)),
            note(NoteOp::Bars(false)),
            note(NoteOp::Stretch(Some(t.time.held(n).unwrap_or(0) + 5))),
        ],
        "line" => [0, 1].map(|v| note(NoteOp::Line(v))).into(),
        _ => Vec::new(),
    }
}

/// Every setting of track `k` (`t`) writing `key`, set at each of
/// [`SHARES`] it is not at already.
fn settings_of(t: &Track, k: usize, key: &str) -> Vec<Edit> {
    (knobs(t).into_iter())
        .filter(|knob| knob.keys().contains(&key))
        .flat_map(|knob| {
            SHARES
                .map(|s| knob.at(s))
                .into_iter()
                .filter(move |&v| v != knob.value)
                .map(move |value| {
                    let param = knob.param;
                    Edit::track(k, TrackOp::Param { param, value })
                })
        })
        .collect()
}

/// Whether one of `ways` the check takes all the way changes what `read`
/// reads of track `k` of `j`, compared to what it read before.
fn one_changes<T: PartialEq>(
    j: &Jingle,
    k: usize,
    ways: &[Way],
    read: impl Fn(&Track) -> T,
) -> bool {
    let before = read(&j.tracks()[k]);
    let made = |way: &Way| (way.iter()).try_fold(j.clone(), |j, e| j.applied(e).ok());
    (ways.iter())
        .filter_map(made)
        .any(|after| after.tracks().get(k).is_some_and(|t| read(t) != before))
}

/// Each of `edits` a way of its own.
fn each(edits: Vec<Edit>) -> Vec<Way> {
    edits.into_iter().map(|e| vec![e]).collect()
}

/// Every key of every track of `j` (each of its notes' keys too) changed
/// by an edit the tab offers; the keys none does, each once.
fn unreached(j: &Jingle) -> Vec<String> {
    let mut missed = Vec::new();
    for (k, t) in j.tracks().iter().enumerate() {
        let table = toml::Table::try_from(t).unwrap();
        let fixed = |key: &str| FIXED.contains(&("*", key)) || FIXED.contains(&(t.kind(), key));
        for key in table.keys().filter(|key| !fixed(key)) {
            let edits = [each(settings_of(t, k, key)), edits_of(t, k, key)].concat();
            if !one_changes(j, k, &edits, |t| said(t, key)) {
                missed.push(format!("{}: track {k} ({}): {key}", j.name, t.kind()));
            }
        }
        let Some(n) = t.notes() else {
            continue;
        };
        for (i, note) in n.notes.iter().enumerate() {
            for key in toml::Table::try_from(note).unwrap().keys() {
                let edits = each(note_edits(n, k, i, key));
                if !one_changes(j, k, &edits, |t| notes_said(t, key)) {
                    missed.push(format!("{}: track {k}, note {i}: {key}", j.name));
                }
            }
        }
    }
    missed.sort();
    missed.dedup();
    missed
}

/// A track of each kind with every key it can hold written (every
/// field set off its default, every one a file may leave out there): a
/// track of notes on the grid and one timed by seconds (a note holds one
/// time's keys), each a note on its first step and one later, so a move
/// either way has room; a shower poured for beats and one for bars.
fn every_key() -> Jingle {
    let note = |step, secs, len, hold| Note {
        step,
        secs,
        degree: Some(Degree::Of(3)),
        vel: 0.8,
        pan: -0.25,
        detune: 0.07,
        len,
        hold,
        line: 1,
    };
    let echo = Some(Echo {
        secs: 0.03,
        semitones: 1.0,
        vel: 0.3,
    });
    let grid = Notes {
        name: Some("grid".into()),
        when: When::Keyless,
        instrument: "Pluck".into(),
        level: 0.8,
        anchor: Anchor::Event,
        at_bars: 1,
        at: -120,
        at_secs: 0.06,
        time: Time::Grid,
        scale: Scale::Pentatonic,
        register: 72,
        drum: None,
        keyless: Keyless::Cycle(vec![96.0, 103.0]),
        transposes: true,
        size_level: Some([0.5, 1.0]),
        bright: Some([0.45, 0.1, 0.3]),
        spread: 0.5,
        echo,
        tag: Some(TagName::Streak),
        lasts: true,
        notes: vec![
            note(0, 0.0, Some(Len::Ticks(240)), None),
            note(960, 0.0, Some(Len::Bars { bars: 1.0 }), None),
        ],
    };
    let secs = Notes {
        name: Some("secs".into()),
        time: Time::Secs,
        drum: Some(60.0),
        notes: vec![
            Note {
                degree: None,
                ..note(0, 0.0, None, Some(0.1))
            },
            Note {
                degree: None,
                ..note(0, 0.3, None, Some(0.1))
            },
        ],
        ..grid.clone()
    };
    let secs = Notes {
        size_level: None,
        bright: None,
        transposes: false,
        ..secs
    };
    let clink = Clink {
        name: Some("clink".into()),
        instruments: vec!["CoinA".into(), "CoinB".into()],
        scale: Scale::Pentatonic,
        register: 96,
        degrees: vec![1, 3],
        keyless: Keyless::Midi(96.0),
        level: 0.8,
        thick: 0.45,
        within: 0.2,
        echo,
    };
    let shower = Shower {
        name: Some("shower".into()),
        instruments: vec!["CoinA".into()],
        scale: Scale::Pentatonic,
        register: 96,
        degrees: vec![1, 3],
        keyless: Keyless::Midi(96.0),
        at_bars: 1,
        at: 240,
        tag: Some(TagName::Payout),
        per_beat: 4,
        beats: 0,
        bars: 1,
        vel: 0.7,
        thin: 0.5,
        jitter: 0.25,
        spread: 0.7,
    };
    let trail = Trail {
        name: Some("trail".into()),
        instrument: "Glitter".into(),
        scale: Scale::Pentatonic,
        register: 84,
        tag: Some(TagName::Streak),
        count: 4,
        chance: 0.5,
        degree: [2, 6],
        keyless: Keyless::Midi(96.0),
        vel: 0.5,
        spread: 0.5,
    };
    let climb = Climb {
        name: Some("climb".into()),
        instrument: "Chime".into(),
        scale: Scale::Chord,
        register: 72,
        keyless: Keyless::Word(KeylessWord::Chord),
        tag: Some(TagName::Payout),
        vel: 0.45,
        vel_step: 0.03,
        pan: -0.5,
        pan_step: 0.08,
        sixteenths: 4,
    };
    let call = Call {
        name: Some("call".into()),
        says: "good".into(),
    };
    let sub = Sub {
        name: Some("sub".into()),
        jingle: "zap".into(),
        from: From::End,
        index: 0,
    };
    let mut j = Jingle::blank("every-key", "Pluck");
    j.edit_tracks(|tracks| {
        *tracks = vec![
            Track::Notes(Box::new(grid)),
            Track::Notes(Box::new(secs)),
            Track::Clink(clink),
            Track::Shower(Shower {
                beats: 6,
                bars: 0,
                ..shower.clone()
            }),
            Track::Shower(shower),
            Track::Trail(trail),
            Track::Climb(climb),
            Track::Call(call),
            Track::Jingle(sub),
        ];
    });
    j.check().unwrap();
    j
}

/// Every key a track of each kind can hold, and every one each built-in
/// jingle's tracks and notes hold, is changed by an edit the Sequencer tab
/// offers (a setting, a line of its own, a press or drag in its roll).
#[test]
fn every_key_of_every_track_is_edited_by_the_sequencer() {
    let every = every_key();
    let missed = unreached(&every);
    assert!(missed.is_empty(), "no edit reaches:\n{}", missed.join("\n"));
    for j in &built_in().jingles {
        let missed = unreached(j);
        assert!(missed.is_empty(), "no edit reaches:\n{}", missed.join("\n"));
    }
}

/// The tracks of each kind written by [`every_key`] hold every key their
/// kind's file may (each field serde reads: [`fields`]), and their notes
/// every key a note may: what the test above walks is all of it.
#[test]
fn every_key_s_tracks_write_every_field() {
    let j = every_key();
    let written = |of: &dyn Fn(&Track) -> Vec<toml::Table>| {
        let mut keys: Vec<String> = (j.tracks().iter())
            .flat_map(of)
            .flat_map(|t| t.keys().cloned().collect::<Vec<_>>())
            .collect();
        keys.sort();
        keys.dedup();
        keys
    };
    let kinds = [
        ("notes", fields::<Notes>()),
        ("clink", fields::<Clink>()),
        ("shower", fields::<Shower>()),
        ("trail", fields::<Trail>()),
        ("climb", fields::<Climb>()),
        ("call", fields::<Call>()),
        ("jingle", fields::<Sub>()),
    ];
    for (kind, fields) in kinds {
        assert!(!fields.is_empty(), "{kind}: its fields read");
        let keys = written(&|t: &Track| match t.kind() == kind {
            true => vec![toml::Table::try_from(t).unwrap()],
            false => Vec::new(),
        });
        for f in fields {
            assert!(keys.contains(&(*f).to_owned()), "{kind}: {f} never written");
        }
    }
    let keys = written(&|t: &Track| {
        (t.notes().iter().flat_map(|n| &n.notes))
            .map(|n| toml::Table::try_from(n).unwrap())
            .collect()
    });
    for f in fields::<Note>() {
        assert!(keys.contains(&(*f).to_owned()), "note: {f} never written");
    }
}

/// The fields serde reads of the struct `T`: the keys its file may hold
/// (none of those it skips).
fn fields<T: serde::de::DeserializeOwned>() -> &'static [&'static str] {
    let mut fields: &'static [&'static str] = &[];
    let _ = T::deserialize(Fields(&mut fields));
    fields
}

/// A deserializer that reads nothing, only the fields a struct asks for.
struct Fields<'a>(&'a mut &'static [&'static str]);

impl<'de> serde::Deserializer<'de> for Fields<'_> {
    type Error = serde::de::value::Error;

    fn deserialize_any<V: serde::de::Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
        Err(serde::de::Error::custom("a struct's fields only"))
    }

    fn deserialize_struct<V: serde::de::Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        _: V,
    ) -> Result<V::Value, Self::Error> {
        *self.0 = fields;
        Err(serde::de::Error::custom("its fields read"))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map enum identifier ignored_any
    }
}
