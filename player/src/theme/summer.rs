//! Summer, a beach party. The tiers in coral, turquoise, sun-yellow, lime
//! and hot pink; the count-in in turquoise. The fire burns from a sunset's
//! orange into hot pink (the screen's edges, the lane's flames, the line
//! sung), the marquee is rings of neon tube, pink and teal in turn, the
//! coins seashells and starfish, the flight beach balls bouncing in. The
//! backdrop is graded orange-teal, and its shader
//! ([`crate::gui::backdrop::summer`]) washes it teal above and warm low
//! down, flares the sun in its top right corner and lets the heat shimmer
//! along its bottom. The diploma has a sun stamped on it for its seal and
//! palm leaves on its corners.
//!
//! The pops are a ukulele plucked, the coins shells clicking and a
//! marimba, the chimes and stingers a steel pan, the register ice cubes
//! dropped into a glass and a steel pan rolled, the choir a doo-wop
//! "ooh", the streak lost a steel pan sliding down, and the announcer a
//! laid-back beach radio's voice.

use jodel_synth::engines::{formant, modal, noise, string, AnyParams};
use jodel_synth::patch::{Adsr, Glide, Lfo, LfoRate, Spread};
use jodel_synth::Patch;

use super::{BulbShape, Coins, Diploma, Flight, Grade, Palette, Ramp, Theme, Trim};
use crate::gui::stage::palette::Rgb;
use crate::sfx::conductor::Atom;

/// The Summer theme.
pub static SUMMER: Theme = Theme {
    name: "summer",
    title: "Summer",
    about: "a beach party: sun, neon, shells and beach balls",
    colors: Some([
        [1.0, 0.5, 0.42],
        [0.2, 0.9, 0.84],
        [1.0, 0.86, 0.22],
        [0.66, 0.96, 0.25],
        [1.0, 0.32, 0.68],
    ]),
    accent: Some([0.2, 0.86, 0.86]),
    // A sunset's fire: deep magenta, hot pink, coral, sunset orange, a warm
    // white.
    fire: Ramp([
        [0.42, 0.02, 0.2],
        [1.0, 0.12, 0.45],
        [1.0, 0.38, 0.32],
        [1.0, 0.62, 0.18],
        [1.0, 0.93, 0.8],
    ]),
    // Neon: hot pink lit, its glow, the tube's glass unlit, the dark board
    // it is fixed on, and the other tubes' teal (the neon's rim is its
    // second colour: [`crate::gui::fx::neon`]).
    bulbs: Palette {
        on: [1.0, 0.36, 0.72],
        glow: [1.0, 0.2, 0.6],
        off: [0.3, 0.16, 0.26],
        socket: [0.05, 0.04, 0.09],
        rim: [0.2, 0.95, 0.9],
    },
    bulb: BulbShape::Neon,
    coins: Coins {
        colors: Some(&SHELLS),
        dress: &crate::gui::fx::shells::DRESS,
    },
    flight: Flight::BeachBalls,
    sounds: &[
        (Atom::Pop, UKULELE),
        (Atom::PopBody, UKULELE_BODY),
        (Atom::Glint, marimba(0.55, -19.0)),
        (Atom::CoinA, shell(0.12, 0.2)),
        (Atom::CoinB, shell(0.2, 0.26)),
        (Atom::CoinC, marimba(0.4, -18.0)),
        (Atom::Chime, PAN),
        (Atom::Clack, ICE),
        (Atom::Thud, GLASS_TUNK),
        (Atom::Ching, PAN_ROLL),
        (Atom::Drawer, FIZZ),
        (Atom::Choir, DOO_WOP),
        (Atom::Wah, PAN_SLIDE),
        (Atom::Singer, BEACH_RADIO),
    ],
    shader: Some(&crate::gui::backdrop::summer::SHADER),
    // Warm: the desaturated colours tinted orange (the shader's wash puts
    // the teal in above).
    grade: Grade {
        tint: [1.08, 0.86, 0.7],
        amount: 0.35,
    },
    diploma: Diploma {
        trim: Trim::Sun,
        ..Diploma::PLAIN
    },
    ..Theme::PLAIN
};

/// The shells' colours the coins come in (sRGB): peach, pink, sand, coral,
/// lilac.
const SHELLS: [Rgb; 5] = [
    [1.0, 0.8, 0.64],
    [1.0, 0.64, 0.72],
    [0.98, 0.88, 0.62],
    [1.0, 0.55, 0.42],
    [0.86, 0.74, 0.96],
];

/// A nylon string plucked `position` along, its string ringing `decay`
/// (the engine's), at `level` dB, the note let ring `ring` seconds.
const fn nylon(position: f32, decay: f32, level: f32, ring: f32) -> Patch {
    Patch {
        adsr: Adsr::hit(ring),
        level,
        reverb: 0.14,
        ..Patch::new(AnyParams::String(string::Params {
            decay,
            brightness: 0.42,
            position,
            stiffness: 0.05,
        }))
    }
}

/// A word's pop: a ukulele's string plucked near the bridge, bright and
/// short.
const UKULELE: Patch = nylon(0.12, 0.3, -6.0, 0.25);

/// Its body: the same string's round middle, ringing on a little.
const UKULELE_BODY: Patch = Patch {
    spread: Spread {
        detune: 6.0,
        level: 1.0,
        start: 0.012,
        lfo_phase: 0.0,
    },
    ..nylon(0.4, 0.45, -6.0, 0.5)
};

/// A shell clicking on another, struck at `position`, ringing `decay`:
/// small, hard and dry, with a scrape of grit.
const fn shell(position: f32, decay: f32) -> Patch {
    Patch {
        adsr: Adsr::hit(0.12),
        level: -20.0,
        reverb: 0.12,
        spread: Spread {
            detune: 25.0,
            level: 1.5,
            start: 0.01,
            lfo_phase: 0.0,
        },
        ..Patch::new(AnyParams::Modal(modal::Params {
            body: 0.55,
            decay,
            brightness: 0.7,
            position,
            hardness: 0.9,
            noise: 0.35,
            split: 0.0,
        }))
    }
}

/// A marimba's bar, struck soft, ringing `decay`, at `level` dB.
const fn marimba(decay: f32, level: f32) -> Patch {
    Patch {
        adsr: Adsr::hit(0.4),
        level,
        reverb: 0.2,
        ..Patch::new(AnyParams::Modal(modal::Params {
            decay,
            brightness: 0.45,
            ..modal::MARIMBA
        }))
    }
}

/// A steel pan's note: a nearly harmonic body struck with a rubber stick,
/// its partials in pairs a hair apart, shimmering.
const PAN_BODY: modal::Params = modal::Params {
    body: 0.08,
    decay: 0.48,
    brightness: 0.6,
    position: 0.22,
    hardness: 0.55,
    noise: 0.04,
    split: 1.6,
};

/// The chimes' and stingers' bell: a steel pan.
const PAN: Patch = Patch {
    adsr: Adsr::hit(1.1),
    level: -8.0,
    reverb: 0.3,
    chorus: 0.25,
    ..Patch::new(AnyParams::Modal(PAN_BODY))
};

/// The register's lever: an ice cube dropped into a glass, a hard, high
/// clink of glass (its two clacks two cubes).
const ICE: Patch = Patch {
    adsr: Adsr::hit(0.25),
    level: -14.0,
    reverb: 0.2,
    spread: Spread {
        detune: 40.0,
        level: 2.0,
        start: 0.02,
        lfo_phase: 0.0,
    },
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.42,
        hardness: 1.0,
        position: 0.12,
        noise: 0.1,
        ..modal::GLASS
    }))
};

/// The lever's thud: the glass knocked on the bar, low and short.
const GLASS_TUNK: Patch = Patch {
    adsr: Adsr::hit(0.15),
    level: -16.0,
    reverb: 0.1,
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.2,
        brightness: 0.3,
        hardness: 0.5,
        ..modal::GLASS
    }))
};

/// The register's bell: a steel pan rolled, its stick drumming fast on the
/// note (a tremolo of the strikes), dying away.
const PAN_ROLL: Patch = Patch {
    lfo: Lfo {
        rate: LfoRate::Hz(15.0),
        amp: 0.7,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.01,
        decay: 1.0,
        sustain: 0.0,
        release: 0.2,
    },
    level: -12.0,
    reverb: 0.3,
    chorus: 0.2,
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.42,
        ..PAN_BODY
    }))
};

/// The drawer: the soda fizzing up over the ice.
const FIZZ: Patch = Patch {
    pitch: Glide {
        from: 12.0,
        time: 0.3,
        curve: 1.0,
    },
    adsr: Adsr {
        attack: 0.02,
        decay: 0.35,
        sustain: 0.2,
        release: 0.15,
    },
    level: -22.0,
    reverb: 0.15,
    ..Patch::new(AnyParams::Noise(noise::Params {
        drift: 3.0,
        drift_rate: 40.0,
        ..noise::CRACKLE
    }))
};

/// The choir: a doo-wop group's "ooh", close and smooth, sliding up into
/// the chord, a slow, sweet vibrato, a little slapback.
const DOO_WOP: Patch = Patch {
    pitch: Glide {
        from: -1.0,
        time: 0.12,
        curve: 1.4,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(5.0),
        pitch: 0.16,
        delay: 0.2,
        fade: 0.3,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.08,
        decay: 0.3,
        sustain: 0.9,
        release: 0.6,
    },
    level: -12.0,
    reverb: 0.35,
    delay: 0.15,
    chorus: 0.45,
    spread: Spread {
        detune: 8.0,
        level: 1.0,
        start: 0.02,
        lfo_phase: 1.0,
    },
    ..Patch::new(AnyParams::Formant(formant::Params {
        breath: 0.12,
        size: 0.6,
        soft: 0.55,
        ..formant::OOH
    }))
};

/// The streak lost: a steel pan's note sliding down a fifth as it rings.
const PAN_SLIDE: Patch = Patch {
    pitch: Glide {
        from: 7.0,
        time: 0.7,
        curve: 0.6,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(13.0),
        amp: 0.45,
        delay: 0.05,
        fade: 0.1,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.005,
        decay: 1.2,
        sustain: 0.0,
        release: 0.3,
    },
    level: -11.0,
    reverb: 0.3,
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.55,
        ..PAN_BODY
    }))
};

/// The announcer as a beach radio's host: relaxed and warm, a little
/// breathy, sliding lazily into each syllable and from one to the next, a
/// slow sway on the long ones, the station's slapback round it. It calls on
/// the same beats and notes as ever (the conductor's): only its voice is
/// the theme's.
const BEACH_RADIO: Patch = Patch {
    pitch: Glide {
        from: -2.0,
        time: 0.09,
        curve: 1.2,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(4.5),
        pitch: 0.18,
        delay: 0.25,
        fade: 0.2,
        ..Lfo::NONE
    },
    reverb: 0.18,
    delay: 0.25,
    chorus: 0.2,
    slide: 0.07,
    level: -4.0,
    engine: AnyParams::Formant(formant::Params {
        vowel: formant::A,
        breath: 0.22,
        size: 0.5,
        soft: 0.55,
        width: 2.8,
    }),
    ..crate::sfx::conductor::patch(Atom::Singer)
};
