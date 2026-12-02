//! The song's key as the piano roll's rows read it ([`Scale`]): degree 1
//! its tonic, up two octaves of its scale (major, or natural minor) to
//! degree 15; each degree's note spelled in the key, a letter a degree
//! from the tonic's ([`Key::letter`], [`key::spell`]): "A3", "E♭4", "E♯5"
//! in F♯ major.

use jodel_rhythm::key::{self, Key};

use super::model::DEGREES;

/// The lowest note degree 1 sits on: G3 (A minor's tonic on A3, C major's
/// on C4, F♯'s on F♯4: the middle of a voice).
const FLOOR: i32 = 55;

/// A key's scale over two octaves, from its tonic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    /// The key.
    key: Key,
    /// The tonic's MIDI note (degree 1's).
    home: i32,
}

impl Scale {
    /// `key`'s scale, its tonic from G3 up an octave.
    pub fn of(key: Key) -> Scale {
        Scale {
            key,
            home: key::home(key.tonic(), FLOOR),
        }
    }

    /// The key's name ("A minor").
    pub fn key_name(&self) -> String {
        self.key.name()
    }

    /// Degree `degree`'s MIDI note.
    pub fn midi(&self, degree: u8) -> i32 {
        let i = usize::from(degree.clamp(1, DEGREES) - 1);
        let class = self.key.scale()[i % 7];
        let over = (i32::from(class) - i32::from(self.key.tonic())).rem_euclid(12);
        self.home + 12 * (i / 7) as i32 + over
    }

    /// Degree `degree`'s note's name, spelled in the key: "A3", "E♭4".
    pub fn name(&self, degree: u8) -> String {
        let i = degree.clamp(1, DEGREES) - 1;
        key::spell((self.key.letter() + i % 7) % 7, self.midi(degree))
    }

    /// Degree `degree`'s row label: "1 · A3".
    pub fn label(&self, degree: u8) -> String {
        format!("{degree} · {}", self.name(degree))
    }
}
