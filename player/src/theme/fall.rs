//! Fall. The tiers in rust, mustard, burgundy, olive and copper; the
//! count-in in amber. The fire burns deep amber and crimson (the screen's
//! edges, the lane's flames, the line sung), the marquee's bulbs are
//! amber paper lanterns, the coins the harvest (acorns, chestnuts and
//! golden leaves, [`crate::gui::fx::harvest`]), the flight crows flapping and
//! gliding across. Leaves drift and tumble down over the backdrop through
//! a low sun's warm haze ([`crate::gui::backdrop::leaves`]), the backdrop
//! graded warm and faded; the diploma's border is copper, a wreath of
//! leaves round its seal (its wax the medal's metal). The pops are a
//! wooden knock and a crunch of leaves, the coins acorns dropping on wood,
//! the chimes a kalimba, the register a handbell, the choir a warm hummed
//! chord, a streak lost a branch creaking, and the announcer a warm radio
//! DJ.

use jodel_synth::dsp::MIDDLE_C;
use jodel_synth::engines::{formant, modal, noise, AnyParams};
use jodel_synth::patch::{Adsr, Glide, Lfo, LfoRate, Spread};
use jodel_synth::Patch;

use super::{BulbShape, Coins, Diploma, Flight, Grade, Palette, Ramp, Theme, Trim};
use crate::gui::stage::palette::Rgb;
use crate::sfx::conductor::Atom;

/// The Fall theme.
pub static FALL: Theme = Theme {
    name: "fall",
    title: "Fall",
    about: "falling leaves, crows, acorns and amber lanterns",
    colors: Some([
        [0.86, 0.4, 0.17],
        [0.9, 0.73, 0.22],
        [0.8, 0.24, 0.38],
        [0.64, 0.7, 0.26],
        [0.96, 0.6, 0.38],
    ]),
    accent: Some([0.96, 0.58, 0.18]),
    // Crimson to deep amber, the hottest a pale amber.
    fire: Ramp([
        [0.3, 0.02, 0.02],
        [0.72, 0.05, 0.05],
        [0.92, 0.2, 0.05],
        [1.0, 0.47, 0.08],
        [1.0, 0.74, 0.32],
    ]),
    // Amber paper in bronze caps.
    bulbs: Palette {
        on: [1.0, 0.72, 0.3],
        glow: [1.0, 0.5, 0.12],
        off: [0.34, 0.16, 0.05],
        socket: [0.08, 0.04, 0.02],
        rim: [0.66, 0.38, 0.18],
    },
    bulb: BulbShape::Lantern,
    coins: Coins {
        colors: Some(&GOLDS),
        dress: &crate::gui::fx::harvest::DRESS,
    },
    flight: Flight::Crows,
    sounds: &[
        (Atom::Pop, CRUNCH),
        (Atom::PopBody, KNOCK),
        (Atom::Glint, acorn(0.1, 0.08, -21.0)),
        (Atom::CoinA, acorn(0.16, 0.14, -13.0)),
        (Atom::CoinB, acorn(0.24, 0.12, -13.0)),
        (Atom::CoinC, acorn(0.32, 0.15, -13.0)),
        (Atom::Wah, CREAK),
        (Atom::Chime, KALIMBA),
        (Atom::Ching, HANDBELL),
        (Atom::Choir, HUM),
        (Atom::Singer, DJ),
    ],
    shader: Some(&crate::gui::backdrop::leaves::SHADER),
    grade: Grade {
        tint: [1.0, 0.8, 0.55],
        amount: 0.4,
    },
    diploma: Diploma {
        wax: None,
        border: Some(([0.6, 0.3, 0.14], [0.78, 0.42, 0.2])),
        trim: Trim::Leaves,
    },
    ..Theme::PLAIN
};

/// The golds the golden leaves among the coins come in (sRGB): gold,
/// amber, copper-orange.
const GOLDS: [Rgb; 3] = [[1.0, 0.78, 0.22], [0.98, 0.6, 0.14], [0.9, 0.42, 0.1]];

/// A word's pop: a crunch of dry leaves, a burst of crackles high up,
/// gone in a few hundredths.
const CRUNCH: Patch = Patch {
    pitch: Glide {
        from: 5.0,
        time: 0.03,
        curve: 1.5,
    },
    adsr: Adsr::hit(0.08),
    level: 4.0,
    reverb: 0.05,
    ..Patch::new(AnyParams::Noise(noise::Params {
        density: 900.0,
        cutoff: 3_500.0,
        key_track: 0.5,
        ..noise::CRACKLE
    }))
};

/// Its body: a wooden knock on the note, a block of hard wood.
const KNOCK: Patch = Patch {
    adsr: Adsr::hit(0.22),
    level: 2.0,
    reverb: 0.1,
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.24,
        brightness: 0.3,
        position: 0.22,
        hardness: 0.75,
        noise: 0.15,
        ..modal::MARIMBA
    }))
};

/// An acorn dropping on a board, struck at `position`, ringing `decay`
/// (short), at `level` dB; each a little apart.
const fn acorn(position: f32, decay: f32, level: f32) -> Patch {
    Patch {
        adsr: Adsr::hit(0.12),
        level,
        reverb: 0.1,
        spread: Spread {
            detune: 25.0,
            level: 1.5,
            start: 0.012,
            lfo_phase: 0.0,
        },
        ..Patch::new(AnyParams::Modal(modal::Params {
            position,
            decay,
            brightness: 0.55,
            hardness: 0.95,
            noise: 0.25,
            ..modal::MARIMBA
        }))
    }
}

/// The streak lost: a branch creaking, its stick-slip clicks ringing in
/// the wood as it bends down to the note, wavering.
const CREAK: Patch = Patch {
    pitch: Glide {
        from: 7.0,
        time: 0.7,
        curve: 0.8,
    },
    adsr: Adsr {
        attack: 0.05,
        decay: 0.5,
        sustain: 0.5,
        release: 0.3,
    },
    level: -1.0,
    reverb: 0.25,
    ..Patch::new(AnyParams::Noise(noise::Params {
        density: 60.0,
        cutoff: MIDDLE_C,
        res: 0.85,
        key_track: 1.0,
        drift: 1.5,
        drift_rate: 6.0,
        ..noise::CRACKLE
    }))
};

/// The stingers' and chimes' bell: a kalimba's tine, ringing on.
const KALIMBA: Patch = Patch {
    adsr: Adsr::hit(1.2),
    level: -4.0,
    reverb: 0.3,
    spread: Spread {
        level: 1.0,
        ..Spread::NONE
    },
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.62,
        ..modal::KALIMBA
    }))
};

/// The register's bell: a handbell, rung bright, its pairs beating gently
/// as it rings.
const HANDBELL: Patch = Patch {
    adsr: Adsr::hit(1.5),
    level: -12.0,
    reverb: 0.35,
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.6,
        brightness: 0.62,
        position: 0.18,
        hardness: 0.85,
        noise: 0.02,
        split: 1.2,
        ..modal::BELL
    }))
};

/// The choir: a warm hummed chord, mouths closed ("mmm" as an "oo"),
/// swelling in, a slow vibrato coming in late.
const HUM: Patch = Patch {
    pitch: Glide {
        from: -1.0,
        time: 0.2,
        curve: 1.2,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(4.8),
        pitch: 0.12,
        delay: 0.3,
        fade: 0.4,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.2,
        decay: 0.4,
        sustain: 0.85,
        release: 0.9,
    },
    level: -11.0,
    reverb: 0.5,
    chorus: 0.45,
    spread: Spread {
        detune: 8.0,
        level: 1.0,
        start: 0.02,
        lfo_phase: 1.0,
    },
    ..Patch::new(AnyParams::Formant(formant::Params {
        vowel: formant::U,
        breath: 0.08,
        size: 0.7,
        soft: 0.85,
        ..formant::OOH
    }))
};

/// The announcer as a warm radio DJ: a low, round, relaxed voice close to
/// the microphone (soft and dark, a man's deep formants, a little breath),
/// easing into each syllable and gliding unhurried to the next, the least
/// vibrato, a small room and no echo. It calls on the same beats and notes
/// as ever (the conductor's): only its voice is the theme's.
const DJ: Patch = Patch {
    pitch: Glide {
        from: -1.0,
        time: 0.05,
        curve: 1.5,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(5.0),
        pitch: 0.1,
        delay: 0.25,
        fade: 0.15,
        ..Lfo::NONE
    },
    reverb: 0.12,
    delay: 0.0,
    chorus: 0.0,
    slide: 0.05,
    level: -4.0,
    engine: AnyParams::Formant(formant::Params {
        vowel: formant::O,
        breath: 0.1,
        size: 0.28,
        soft: 0.55,
        width: 2.0,
    }),
    ..crate::sfx::conductor::patch(Atom::Singer)
};
