//! A track's rows as the piano roll reads them ([`Rows`]): its scale's
//! degrees over its register in the song's key (diatonic: 15 rows, two
//! octaves; pentatonic: 15, five an octave; the chord: 8, three an octave),
//! each degree's note spelled in the key, a letter a degree from the
//! tonic's ([`Key::letter`], [`key::spell`]): "A3", "E♭4"; or its drum, a
//! single row. With no key known, a degree is its number alone.

use jodel_rhythm::key::{self, Key};

use crate::moment::edit::Row;
use crate::moment::{Notes, Scale};

/// A track's rows: its scale in the key, over its register, or its drum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rows {
    key: Option<Key>,
    scale: Scale,
    register: i32,
    drum: Option<f64>,
}

/// The diatonic degree (from 0) each of a scale's degrees an octave is.
fn steps(scale: Scale, minor: bool) -> &'static [i32] {
    match (scale, minor) {
        (Scale::Diatonic, _) => &[0, 1, 2, 3, 4, 5, 6],
        (Scale::Pentatonic, false) => &[0, 1, 2, 4, 5],
        (Scale::Pentatonic, true) => &[0, 2, 3, 4, 6],
        (Scale::Chord, _) => &[0, 2, 4],
    }
}

impl Rows {
    /// `track`'s rows in `key` (none: no key known).
    pub fn of(track: &Notes, key: Option<Key>) -> Rows {
        Rows {
            key,
            scale: track.scale,
            register: track.register,
            drum: track.drum,
        }
    }

    /// Its rows, the lowest first.
    pub fn all(&self) -> Vec<Row> {
        match self.drum {
            Some(_) => vec![Row::Drum],
            None => (1..=self.scale.top()).map(Row::Degree).collect(),
        }
    }

    /// How many rows it has.
    pub fn count(&self) -> i32 {
        if self.drum.is_some() {
            1
        } else {
            self.scale.top()
        }
    }

    /// Row `row`'s place from the bottom (0 the lowest).
    pub fn place(&self, row: Row) -> i32 {
        match row {
            Row::Degree(d) if self.drum.is_none() => (d - 1).clamp(0, self.count() - 1),
            _ => 0,
        }
    }

    /// The row at `place` from the bottom.
    pub fn at(&self, place: i32) -> Row {
        match self.drum {
            Some(_) => Row::Drum,
            None => Row::Degree(place.clamp(0, self.count() - 1) + 1),
        }
    }

    /// Whether `row` is a tonic (1, its octaves).
    pub fn tonic(&self, row: Row) -> bool {
        match row {
            Row::Degree(d) => (d - 1).rem_euclid(self.scale.octave()) == 0,
            Row::Drum => true,
        }
    }

    /// Degree `degree`'s diatonic degree from the tonic (from 0).
    fn diatonic(&self, degree: i32, minor: bool) -> i32 {
        let steps = steps(self.scale, minor);
        let n = steps.len() as i32;
        let i = degree - 1;
        7 * i.div_euclid(n) + steps[i.rem_euclid(n) as usize]
    }

    /// Degree `degree`'s MIDI note in the key, if one is known.
    pub fn midi(&self, degree: i32) -> Option<i32> {
        let key = self.key?;
        let d = self.diatonic(degree, key.minor());
        let class = key.scale()[d.rem_euclid(7) as usize];
        let over = (i32::from(class) - i32::from(key.tonic())).rem_euclid(12);
        Some(key::home(key.tonic(), self.register) + 12 * d.div_euclid(7) + over)
    }

    /// Row `row`'s note's name: spelled in the key ("A3", "E♭4"); a
    /// drum's MIDI note's; none with no key.
    pub fn name(&self, row: Row) -> Option<String> {
        match row {
            Row::Drum => {
                let m = self.drum? as i32;
                Some(key::spell(LETTERS[m.rem_euclid(12) as usize], m))
            }
            Row::Degree(d) => {
                let key = self.key?;
                let letter = (key.letter() as i32 + self.diatonic(d, key.minor())).rem_euclid(7);
                Some(key::spell(letter as u8, self.midi(d)?))
            }
        }
    }

    /// Row `row`'s label: "1 · A3" (with no key "1"; a drum's "drum · G2").
    pub fn label(&self, row: Row) -> String {
        let name = self.name(row);
        match (row, name) {
            (Row::Drum, Some(n)) => format!("drum · {n}"),
            (Row::Drum, None) => "drum".into(),
            (Row::Degree(d), Some(n)) => format!("{d} · {n}"),
            (Row::Degree(d), None) => d.to_string(),
        }
    }
}

/// The letter a pitch class is spelled on, sharps for the black keys (C
/// 0 … B 6).
const LETTERS: [u8; 12] = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6];
