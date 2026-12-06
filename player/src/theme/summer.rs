//! Summer, a beach party. The tiers in coral, turquoise, sun-yellow, lime
//! and hot pink; the count-in in turquoise. The fire burns from a sunset's
//! orange into hot pink (the screen's edges, the lane's flames, the line
//! sung), the marquee is rings of neon tube, pink and teal in turn, the
//! coins seashells and starfish, the flight beach balls bouncing in. The
//! backdrop is graded more orange, and its shader
//! ([`crate::gui::backdrop::summer`]) shades its corners lightly teal,
//! flares the sun in its top right corner and lets the heat shimmer
//! along its bottom. The diploma has a sun stamped on it for its seal and
//! palm leaves on its corners.
//!
//! The pops are a ukulele plucked, the coins shells clicking and a
//! marimba, the chimes and stingers a steel pan, the register ice cubes
//! dropped into a glass and a steel pan rolled, the choir a doo-wop
//! "ooh", the streak lost a steel pan sliding down, and the announcer a
//! laid-back beach radio's voice.

use super::{BulbShape, Coins, Diploma, Felt, Flight, Grade, Palette, Ramp, Theme, Trim, Ui};
use crate::gui::stage::palette::Rgb;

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
    shader: Some(&crate::gui::backdrop::summer::SHADER),
    felt: Some(crate::gui::backdrop::summer::felt),
    // Warm: everything more orange, the colour and the contrast a little up
    // (the shader's corners put the teal in).
    grade: Grade {
        saturation: 1.06,
        tint: [1.14, 1.0, 0.8],
        contrast: 1.08,
        light: 1.0,
    },
    diploma: Diploma {
        trim: Trim::Sun,
        ..Diploma::PLAIN
    },
    // A deep teal felt, the sea at dusk (docs/felt-plan.md).
    ui: Ui::PLAIN.felt(Felt {
        ground: 0x0c2428,
        panel: 0x15393f,
        raised: 0x1f4950,
        thread: 0x071719,
    }),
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
