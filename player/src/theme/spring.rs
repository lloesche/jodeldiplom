//! Spring. The tiers in mint, lilac, peach, sky and buttercup; the
//! count-in in blossom pink. The fire burns from fresh green to gold (the
//! screen's edges, the lane's flames, the line sung), the marquee's bulbs
//! are flower buds opening as they are lit, the coins pastel eggs and
//! blossoms, the flight butterflies. Petals and pollen drift over the
//! backdrop, its highlights blooming softly, the picture lifted towards a
//! light pastel ([`crate::gui::backdrop::petals`], and a light grade). The
//! diploma's seal sits in a wreath of flowers, sprays of them in its
//! corners, its border leaf green and blossom pink. A word's pop is a
//! little bird's chirp, the coins ring as wind chimes, the chimes as a
//! harp's notes rolled in like a glissando, the register is a bicycle bell, the choir children singing
//! "la", the streak lost a balloon flying off deflating, and the announcer
//! bright and chirpy.

use jodel_synth::engines::{analog, formant, modal, string, AnyParams};
use jodel_synth::patch::{Adsr, Glide, Lfo, LfoRate, Spread};
use jodel_synth::Patch;

use super::{BulbShape, Coins, Diploma, Flight, Grade, Palette, Ramp, Theme, Trim};
use crate::sfx::conductor::Atom;

/// The Spring theme.
pub static SPRING: Theme = Theme {
    name: "spring",
    title: "Spring",
    about: "petals, butterflies, buds, eggs and birdsong",
    colors: Some([
        [0.56, 1.0, 0.78],
        [0.8, 0.66, 1.0],
        [1.0, 0.72, 0.55],
        [0.55, 0.82, 1.0],
        [1.0, 0.9, 0.35],
    ]),
    accent: Some([1.0, 0.6, 0.78]),
    // Fresh green at its coolest to gold and a pale white-gold hot.
    fire: Ramp([
        [0.08, 0.32, 0.04],
        [0.3, 0.8, 0.14],
        [0.64, 0.95, 0.24],
        [1.0, 0.86, 0.28],
        [1.0, 0.98, 0.78],
    ]),
    // Blossom pink, glowing peach; the buds' leaves (the socket's) and
    // sepals (the rim's) fresh greens.
    bulbs: Palette {
        on: [1.0, 0.76, 0.87],
        glow: [1.0, 0.8, 0.58],
        off: [0.62, 0.42, 0.55],
        socket: [0.36, 0.66, 0.3],
        rim: [0.44, 0.74, 0.34],
    },
    bulb: BulbShape::Bud,
    coins: Coins {
        colors: Some(&crate::gui::fx::eggs::PASTELS),
        dress: &crate::gui::fx::eggs::DRESS,
    },
    flight: Flight::Butterflies,
    sounds: &[
        (Atom::Pop, CHIRP),
        (Atom::PopBody, TWEET),
        (Atom::Glint, chime(0.12, 0.6, -21.0)),
        (Atom::CoinA, chime(0.2, 0.62, -20.0)),
        (Atom::CoinB, chime(0.28, 0.66, -20.0)),
        (Atom::CoinC, chime(0.36, 0.6, -20.0)),
        (Atom::Wah, BALLOON),
        (Atom::Chime, HARP),
        (Atom::Ching, BICYCLE),
        (Atom::Choir, CHILDREN),
        (Atom::Singer, CHIRPY),
    ],
    shader: Some(&crate::gui::backdrop::petals::SHADER),
    grade: Grade {
        tint: [1.0, 0.93, 0.97],
        amount: 0.25,
    },
    // The border in leaf green and blossom pink, the wax the medal's.
    diploma: Diploma {
        wax: None,
        border: Some(([0.3, 0.55, 0.28], [0.86, 0.45, 0.62])),
        trim: Trim::Flowers,
    },
    ..Theme::PLAIN
};

/// A word's pop: a little bird's chirp, a sine whistling up into its note
/// with a quick trill in it.
const CHIRP: Patch = Patch {
    pitch: Glide {
        from: -10.0,
        time: 0.05,
        curve: 1.4,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(28.0),
        pitch: 0.8,
        ..Lfo::NONE
    },
    adsr: Adsr::hit(0.11),
    level: -8.0,
    reverb: 0.12,
    ..Patch::new(AnyParams::Analog(analog::SINE))
};

/// Its body: the chirp's answer, falling into the same note, trilling.
const TWEET: Patch = Patch {
    pitch: Glide {
        from: 4.0,
        time: 0.06,
        curve: 1.2,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(22.0),
        pitch: 0.4,
        ..Lfo::NONE
    },
    adsr: Adsr::hit(0.18),
    level: -7.0,
    reverb: 0.15,
    ..Patch::new(AnyParams::Analog(analog::SINE))
};

/// A wind chime's tube struck at `position`, ringing `decay`, at `level`
/// dB; each a little apart in time and pitch, as the breeze strikes them.
const fn chime(position: f32, decay: f32, level: f32) -> Patch {
    Patch {
        adsr: Adsr::hit(1.4),
        level,
        reverb: 0.4,
        spread: Spread {
            detune: 12.0,
            level: 2.0,
            start: 0.04,
            lfo_phase: 0.0,
        },
        ..Patch::new(AnyParams::Modal(modal::Params {
            body: modal::BAR,
            decay,
            brightness: 0.7,
            position,
            hardness: 0.8,
            noise: 0.0,
            split: 0.6,
        }))
    }
}

/// The streak lost: a balloon let go, squealing down as it flies off
/// deflating, fluttering.
const BALLOON: Patch = Patch {
    filter_env: 1.0,
    pitch: Glide {
        from: 7.0,
        time: 0.9,
        curve: 0.6,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(17.0),
        pitch: 0.6,
        amp: 0.5,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.02,
        decay: 0.6,
        sustain: 0.5,
        release: 0.25,
    },
    level: -15.0,
    reverb: 0.15,
    ..Patch::new(AnyParams::Analog(analog::Params {
        width: 0.2,
        noise: 0.15,
        ..analog::LEAD
    }))
};

/// The stingers' and chimes' bell: a harp, a chord's notes rolled in one
/// after another like a glissando, each snapping up into its note.
const HARP: Patch = Patch {
    pitch: Glide {
        from: -1.0,
        time: 0.03,
        curve: 1.5,
    },
    adsr: Adsr::hit(1.6),
    level: -6.0,
    reverb: 0.4,
    delay: 0.1,
    spread: Spread {
        detune: 3.0,
        level: 1.0,
        start: 0.12,
        lfo_phase: 0.0,
    },
    ..Patch::new(AnyParams::String(string::HARP))
};

/// The register's bell: a bicycle bell's "brring", its little dome
/// struck over and over by its clapper.
const BICYCLE: Patch = Patch {
    lfo: Lfo {
        rate: LfoRate::Hz(16.0),
        amp: 0.7,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.0,
        decay: 0.9,
        sustain: 0.0,
        release: 0.1,
    },
    level: -13.0,
    reverb: 0.2,
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.5,
        split: 4.0,
        ..modal::SLOT_BELL
    }))
};

/// The choir: children singing "la", not quite together, sliding from
/// the "l" into the vowel, a light vibrato coming in.
const CHILDREN: Patch = Patch {
    pitch: Glide {
        from: -1.0,
        time: 0.05,
        curve: 1.4,
    },
    shape: Glide {
        from: -0.6,
        time: 0.07,
        curve: 1.0,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(5.8),
        pitch: 0.15,
        delay: 0.3,
        fade: 0.3,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.03,
        decay: 0.25,
        sustain: 0.75,
        release: 0.4,
    },
    level: -12.0,
    reverb: 0.4,
    chorus: 0.5,
    spread: Spread {
        detune: 18.0,
        level: 2.0,
        start: 0.04,
        lfo_phase: 1.0,
    },
    ..Patch::new(AnyParams::Formant(formant::Params {
        vowel: formant::A,
        breath: 0.12,
        size: 1.0,
        soft: 0.35,
        width: 2.0,
    }))
};

/// The announcer, bright and chirpy: a light, high voice, scooping up
/// quickly into each syllable and hopping to the next, a quick vibrato on
/// the long ones, a little echo. It calls on the same beats and notes as
/// ever (the conductor's): only its voice is the theme's.
const CHIRPY: Patch = Patch {
    pitch: Glide {
        from: -2.5,
        time: 0.035,
        curve: 1.5,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(7.0),
        pitch: 0.25,
        delay: 0.15,
        fade: 0.1,
        ..Lfo::NONE
    },
    reverb: 0.25,
    delay: 0.12,
    chorus: 0.1,
    slide: 0.025,
    engine: AnyParams::Formant(formant::Params {
        vowel: formant::A,
        breath: 0.06,
        size: 1.0,
        soft: 0.15,
        width: 2.0,
    }),
    ..crate::sfx::conductor::patch(Atom::Singer)
};
