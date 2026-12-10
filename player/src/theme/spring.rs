//! Spring. The tiers in mint, lilac, peach, sky and buttercup; the
//! count-in in blossom pink. The fire burns in blossom pinks, cherry to pale (the
//! screen's edges, the lane's flames, the line sung), the marquee's bulbs
//! are flower buds opening as they are lit, the coins pastel eggs and
//! blossoms, the flight butterflies. Petals and pollen drift over the
//! backdrop, its highlights blooming softly, the picture between them as
//! it is ([`crate::gui::backdrop::petals`]) under a light grade. The
//! diploma's seal sits in a wreath of flowers, sprays of them in its
//! corners, its border leaf green and blossom pink. A word's pop is a
//! little bird's chirp, the coins ring as wind chimes, the chimes as a
//! harp's notes rolled in like a glissando, the register is a bicycle bell, the choir children singing
//! "la", the streak lost a balloon flying off deflating, and the announcer
//! bright and chirpy.

use super::{BulbShape, Coins, Diploma, Felt, Flight, Grade, Palette, Ramp, Theme, Trim, Ui};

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
    // Blossom: deep cherry at its coolest, cherry pink, blossom pink, pale
    // blossom and a pink-white hot. The letters sung take the middle three,
    // all light enough to read on the lyrics' dark felt.
    fire: Ramp([
        [0.4, 0.04, 0.18],
        [0.96, 0.36, 0.62],
        [1.0, 0.56, 0.76],
        [1.0, 0.76, 0.87],
        [1.0, 0.95, 0.97],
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
    shader: Some(&crate::gui::backdrop::petals::SHADER),
    felt: Some(crate::gui::backdrop::petals::felt),
    // Fresh: a touch of blossom pink, a little brighter.
    grade: Grade {
        saturation: 1.02,
        tint: [1.05, 0.97, 1.03],
        contrast: 1.03,
        light: 1.02,
    },
    // The border in leaf green and blossom pink.
    diploma: Diploma {
        border: Some(([0.3, 0.55, 0.28], [0.86, 0.45, 0.62])),
        trim: Trim::Flowers,
    },
    // A soft dark sage felt (docs/felt-plan.md), its inks a little whiter to read on it.
    ui: Ui::PLAIN
        .felt(Felt {
            ground: 0x1e2a22,
            panel: 0x34463a,
            raised: 0x43594a,
            thread: 0x141c17,
        })
        .whiter_ink(),
    ..Theme::PLAIN
};
