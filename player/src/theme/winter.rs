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
//! ([`crate::gui::fx::ornaments`]), the flight angels. The diploma's border
//! is holly green and red, snow lying along its top and holly at its corners and on the seal. The pops tick like sleigh
//! bells, the coins ring as glass ornaments, the chimes are a celesta,
//! the register's jackpot a ring of sleigh bells shaken, the choir
//! carolers' "ahh", a streak lost the wind howling, and the announcer a
//! jolly deep voice.

use super::{BulbShape, Coins, Diploma, Felt, Flight, Grade, Palette, Ramp, Theme, Trim, Ui};
use crate::gui::fx::Fx;
use crate::gui::stage::palette::Rgb;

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
    shader: Some(&crate::gui::backdrop::snow::SHADER),
    felt: Some(crate::gui::backdrop::snow::felt),
    // Icy: a little less colour, cooler, the contrast a little up.
    grade: Grade {
        saturation: 0.74,
        tint: [0.93, 0.99, 1.09],
        contrast: 1.08,
        light: 1.0,
    },
    instead: &[(Fx::LyricFire, Fx::LyricFrost)],
    diploma: Diploma {
        border: Some(([0.1, 0.42, 0.18], [0.7, 0.1, 0.12])),
        trim: Trim::Holly,
    },
    // A frosty blue-grey felt (docs/felt-plan.md), its inks a little whiter to read on it.
    ui: Ui::PLAIN
        .felt(Felt {
            ground: 0x1b2430,
            panel: 0x34404f,
            raised: 0x445264,
            thread: 0x121820,
        })
        .whiter_ink(),
    ..Theme::PLAIN
};

/// Holly's red.
const HOLLY_RED: Rgb = [1.0, 0.3, 0.28];

/// The ornaments' glass (sRGB): silver and red.
const ORNAMENTS: [Rgb; 2] = [[0.82, 0.85, 0.9], [0.86, 0.08, 0.1]];
