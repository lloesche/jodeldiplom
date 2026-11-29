//! Winter, the game's Christmas. The tiers in ice, pine, holly red, gold
//! and snow white; the count-in in holly red. Snow falls over the backdrop
//! in layers, the near flakes big and soft, and frost creeps in at its
//! corners as the song goes ([`crate::gui::backdrop::snow`]), under a cool
//! grade a little desaturated. The fire burns cold, ice blue to aurora
//! green and violet (the screen's edges, the lane's flames), and the line
//! sung frosts where it would burn ([`crate::gui::fx::lyric_frost`] in
//! place of [`crate::gui::fx::lyric_fire`]). The marquee is a string of
//! coloured Christmas lights ([`crate::gui::fx::lights`]), the coins glass
//! ornaments in silver and red with snowflakes among them
//! ([`crate::gui::fx::ornaments`]), the flight angels. The diploma's seal
//! is red wax, its border holly green and red, snow lying along its top
//! and holly at its corners and on the seal. The pops tick like sleigh
//! bells, the coins ring as glass ornaments, the chimes are a celesta,
//! the register's jackpot a ring of sleigh bells shaken, the choir
//! carolers' "ahh", a streak lost the wind howling, and the announcer a
//! jolly deep voice.

use jodel_synth::dsp::MIDDLE_C;
use jodel_synth::engines::{fm, formant, modal, noise, AnyParams};
use jodel_synth::patch::{Adsr, Glide, Lfo, LfoRate, Spread};
use jodel_synth::Patch;

use super::{BulbShape, Coins, Diploma, Flight, Grade, Palette, Ramp, Theme, Trim};
use crate::gui::fx::Fx;
use crate::gui::stage::palette::Rgb;
use crate::sfx::conductor::Atom;

/// The Winter theme.
pub static WINTER: Theme = Theme {
    name: "winter",
    title: "Winter",
    about: "snow and frost, Christmas lights, ornaments and angels",
    colors: Some([
        [0.55, 0.86, 1.0],
        [0.2, 0.74, 0.42],
        [1.0, 0.26, 0.26],
        [1.0, 0.8, 0.3],
        [0.94, 0.97, 1.0],
    ]),
    accent: Some(HOLLY_RED),
    // Cold fire: deep violet, violet, aurora green, ice blue, white.
    fire: Ramp([
        [0.12, 0.02, 0.3],
        [0.45, 0.15, 0.95],
        [0.15, 0.85, 0.55],
        [0.45, 0.85, 1.0],
        [0.92, 0.97, 1.0],
    ]),
    // The lights' hearts warm white, their caps pine green on a dark green
    // wire (each light glows in its own colour: the glow and unlit ones
    // are not the lights').
    bulbs: Palette {
        on: [1.0, 0.93, 0.78],
        glow: [1.0, 0.78, 0.45],
        off: [0.3, 0.26, 0.2],
        socket: [0.05, 0.17, 0.07],
        rim: [0.1, 0.3, 0.13],
    },
    bulb: BulbShape::Lights,
    coins: Coins {
        colors: Some(&ORNAMENTS),
        dress: &crate::gui::fx::ornaments::DRESS,
    },
    flight: Flight::Angels,
    sounds: &[
        (Atom::Pop, TICK),
        (Atom::PopBody, JINGLE),
        (Atom::Glint, ornament(0.5, 0.35, -21.0)),
        (Atom::CoinA, ornament(0.18, 0.45, -20.0)),
        (Atom::CoinB, ornament(0.27, 0.5, -20.0)),
        (Atom::CoinC, ornament(0.36, 0.42, -20.0)),
        (Atom::Wah, WIND),
        (Atom::Chime, CELESTA),
        (Atom::Ching, SLEIGH),
        (Atom::Choir, CAROLERS),
        (Atom::Singer, JOLLY),
    ],
    shader: Some(&crate::gui::backdrop::snow::SHADER),
    grade: Grade {
        tint: [0.78, 0.88, 1.0],
        amount: 0.35,
    },
    instead: &[(Fx::LyricFire, Fx::LyricFrost)],
    diploma: Diploma {
        wax: Some(([0.86, 0.14, 0.14], [0.42, 0.03, 0.05])),
        border: Some(([0.1, 0.42, 0.18], [0.7, 0.1, 0.12])),
        trim: Trim::Holly,
    },
    ..Theme::PLAIN
};

/// Holly's red.
const HOLLY_RED: Rgb = [1.0, 0.3, 0.28];

/// The ornaments' glass (sRGB): silver and red.
const ORNAMENTS: [Rgb; 2] = [[0.82, 0.85, 0.9], [0.86, 0.08, 0.1]];

/// A word's pop: a sleigh bell's tick, a short shake of bright noise.
const TICK: Patch = Patch {
    adsr: Adsr::hit(0.05),
    level: -14.0,
    reverb: 0.1,
    ..Patch::new(AnyParams::Noise(noise::Params {
        cutoff: 7_000.0,
        res: 0.5,
        ..noise::TICK
    }))
};

/// Its body: a little jingle bell on the note, a few of them a moment
/// apart.
const JINGLE: Patch = Patch {
    adsr: Adsr::hit(0.22),
    level: -9.0,
    reverb: 0.18,
    spread: Spread {
        detune: 25.0,
        level: 1.5,
        start: 0.012,
        lfo_phase: 0.0,
    },
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.2,
        hardness: 1.0,
        position: 0.18,
        noise: 0.2,
        ..modal::SLOT_BELL
    }))
};

/// A glass ornament clinking, struck at `position`, ringing `decay`, at
/// `level` dB; each a little apart.
const fn ornament(position: f32, decay: f32, level: f32) -> Patch {
    Patch {
        adsr: Adsr::hit(0.3),
        level,
        reverb: 0.25,
        spread: Spread {
            detune: 12.0,
            level: 1.5,
            start: 0.008,
            lfo_phase: 0.0,
        },
        ..Patch::new(AnyParams::Modal(modal::Params {
            position,
            decay,
            hardness: 0.95,
            ..modal::GLASS
        }))
    }
}

/// The streak lost: the wind howling, a band of noise on the note sinking
/// a little and wandering, swelling in and dying away.
const WIND: Patch = Patch {
    pitch: Glide {
        from: 4.0,
        time: 0.9,
        curve: 0.8,
    },
    adsr: Adsr {
        attack: 0.2,
        decay: 0.5,
        sustain: 0.6,
        release: 0.9,
    },
    level: -10.0,
    reverb: 0.45,
    ..Patch::new(AnyParams::Noise(noise::Params {
        cutoff: MIDDLE_C,
        key_track: 1.0,
        ..noise::WIND
    }))
};

/// The stingers' and chimes' bell: a celesta's glassy bell.
const CELESTA: Patch = Patch {
    adsr: Adsr::hit(1.4),
    level: -8.0,
    reverb: 0.35,
    spread: Spread {
        level: 1.0,
        ..Spread::NONE
    },
    ..Patch::new(AnyParams::Fm(fm::GLASS_BELL))
};

/// The register and the jackpot: a ring of sleigh bells shaken, many
/// little bells a moment apart, beating, the shake a tremolo.
const SLEIGH: Patch = Patch {
    lfo: Lfo {
        rate: LfoRate::Hz(13.0),
        amp: 0.55,
        ..Lfo::NONE
    },
    adsr: Adsr::hit(1.0),
    level: -14.0,
    reverb: 0.3,
    spread: Spread {
        detune: 35.0,
        level: 2.0,
        start: 0.02,
        lfo_phase: 1.0,
    },
    ..Patch::new(AnyParams::Modal(modal::Params {
        decay: 0.35,
        position: 0.15,
        noise: 0.25,
        split: 3.0,
        ..modal::SLOT_BELL
    }))
};

/// The choir: carolers' "ahh", round and warm, a gentle vibrato coming
/// in, out in the cold under a starry sky.
const CAROLERS: Patch = Patch {
    pitch: Glide {
        from: -1.0,
        time: 0.15,
        curve: 1.2,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(5.0),
        pitch: 0.14,
        delay: 0.3,
        fade: 0.4,
        ..Lfo::NONE
    },
    adsr: Adsr {
        attack: 0.1,
        decay: 0.3,
        sustain: 0.85,
        release: 0.9,
    },
    level: -12.0,
    reverb: 0.6,
    chorus: 0.5,
    spread: Spread {
        detune: 10.0,
        level: 1.2,
        start: 0.04,
        lfo_phase: 1.0,
    },
    ..Patch::new(AnyParams::Formant(formant::Params {
        vowel: formant::A,
        breath: 0.25,
        size: 0.85,
        soft: 0.6,
        ..formant::AWW
    }))
};

/// The announcer, jolly and deep: a man's round voice, scooping up into
/// each syllable from below and bouncing on a merry vibrato, ringing out
/// in a warm room. It calls on the same beats and notes as ever (the
/// conductor's): only its voice is the theme's.
const JOLLY: Patch = Patch {
    pitch: Glide {
        from: -2.5,
        time: 0.06,
        curve: 1.5,
    },
    lfo: Lfo {
        rate: LfoRate::Hz(5.0),
        pitch: 0.3,
        delay: 0.12,
        fade: 0.12,
        ..Lfo::NONE
    },
    reverb: 0.35,
    delay: 0.12,
    level: -4.0,
    engine: AnyParams::Formant(formant::Params {
        vowel: formant::A,
        breath: 0.06,
        size: 0.0,
        soft: 0.5,
        width: 2.5,
    }),
    ..crate::sfx::conductor::patch(Atom::Singer)
};
