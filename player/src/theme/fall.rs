//! Fall. The tiers in rust, mustard, burgundy, olive and copper; the
//! count-in in amber. The fire burns deep amber and crimson (the screen's
//! edges, the lane's flames, the line sung), the marquee's bulbs are
//! amber paper lanterns, the coins the harvest (acorns, chestnuts and
//! golden leaves, [`crate::gui::fx::harvest`]), the flight crows flapping and
//! gliding across. Leaves drift and tumble down over the backdrop through
//! a low sun's warm haze ([`crate::gui::backdrop::leaves`]), the backdrop
//! graded warm and faded; the diploma's border is copper, a wreath of
//! leaves round its seal. The pops are a
//! wooden knock and a crunch of leaves, the coins acorns dropping on wood,
//! the chimes a kalimba, the register a handbell, the choir a warm hummed
//! chord, a streak lost a branch creaking, and the announcer a warm radio
//! DJ.

use super::{BulbShape, Coins, Diploma, Felt, Flight, Grade, Palette, Ramp, Theme, Trim, Ui};
use crate::gui::stage::palette::Rgb;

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
    shader: Some(&crate::gui::backdrop::leaves::SHADER),
    felt: Some(crate::gui::backdrop::leaves::felt),
    // Warm and a little muted, the contrast a little up.
    grade: Grade {
        saturation: 0.92,
        tint: [1.1, 0.99, 0.82],
        contrast: 1.06,
        light: 1.0,
    },
    diploma: Diploma {
        border: Some(([0.6, 0.3, 0.14], [0.78, 0.42, 0.2])),
        trim: Trim::Leaves,
    },
    // A warm dark brown felt (docs/felt-plan.md).
    ui: Ui::PLAIN.felt(Felt {
        ground: 0x241812,
        panel: 0x3e2a1f,
        raised: 0x51382a,
        thread: 0x170f0b,
    }),
    ..Theme::PLAIN
};

/// The golds the golden leaves among the coins come in (sRGB): gold,
/// amber, copper-orange.
const GOLDS: [Rgb; 3] = [[1.0, 0.78, 0.22], [0.98, 0.6, 0.14], [0.9, 0.42, 0.1]];
