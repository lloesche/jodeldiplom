//! The song's key as the piano roll's rows read it ([`Scale`]): degree 1
//! its tonic, up two octaves of its scale (major, or natural minor) to
//! degree 15; each degree's note spelled in the key (a letter a degree,
//! "A3", "E♭4", "E♯4" in F♯ major) with its octave.

use jodel_rhythm::key::Key;

use super::model::DEGREES;

/// The letters' pitch classes, C first.
const LETTERS: [(char, u8); 7] = [
    ('C', 0),
    ('D', 2),
    ('E', 4),
    ('F', 5),
    ('G', 7),
    ('A', 9),
    ('B', 11),
];

/// A key's scale over two octaves, from its tonic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    /// The key.
    key: Key,
    /// The tonic's letter (0 C … 6 B).
    letter: u8,
    /// The tonic's MIDI note (degree 1's).
    home: u8,
}

impl Scale {
    /// `key`'s scale, its tonic from G3 to F♯4 (A minor's on A3, C major's
    /// on C4): the middle of a voice.
    pub fn of(key: Key) -> Scale {
        let tonic = key.tonic();
        let home = 48 + tonic + if tonic < 7 { 12 } else { 0 };
        let name = key.name();
        let first = name.chars().next().unwrap_or('C');
        let letter = LETTERS.iter().position(|(l, _)| *l == first).unwrap_or(0) as u8;
        Scale { key, letter, home }
    }

    /// The key's name ("A minor").
    pub fn key_name(&self) -> String {
        self.key.name()
    }

    /// Degree `degree`'s MIDI note.
    pub fn midi(&self, degree: u8) -> u8 {
        let i = degree.clamp(1, DEGREES) - 1;
        let steps: [u8; 7] = if self.key.minor() {
            [0, 2, 3, 5, 7, 8, 10]
        } else {
            [0, 2, 4, 5, 7, 9, 11]
        };
        self.home + 12 * (i / 7) + steps[usize::from(i % 7)]
    }

    /// Degree `degree`'s note's name, spelled in the key: "A3", "E♭4".
    pub fn name(&self, degree: u8) -> String {
        let i = degree.clamp(1, DEGREES) - 1;
        let (letter, natural) = LETTERS[usize::from((self.letter + i % 7) % 7)];
        let midi = i16::from(self.midi(degree));
        // How far the note is off its letter's natural: -2 to 2.
        let off = (midi % 12 - i16::from(natural) + 18) % 12 - 6;
        let mark = match off {
            -2 => "♭♭",
            -1 => "♭",
            1 => "♯",
            2 => "♯♯",
            _ => "",
        };
        let octave = (midi - off) / 12 - 1;
        format!("{letter}{mark}{octave}")
    }

    /// Degree `degree`'s row label: "1 · A3".
    pub fn label(&self, degree: u8) -> String {
        format!("{degree} · {}", self.name(degree))
    }

    /// Whether degree `degree` is a tonic (1, 8, 15).
    pub fn tonic(degree: u8) -> bool {
        degree >= 1 && (degree - 1).is_multiple_of(7)
    }
}
