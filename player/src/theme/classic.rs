//! Classic: the game as it is made, a karaoke night's stage. The tiers in
//! their rows' colours, the count-in in the accent, every sound the
//! palette's (a bright pop, coins, a bell, the cash register, a gospel
//! choir, a sad trombone and a game show's MC); the fire deep red to white
//! hot, the marquee warm white bulbs on gold, the coins gold, disco balls
//! coming down at the top, stage spotlights sweeping slowly over the
//! backdrop ([`crate::gui::backdrop::spotlights`]); nothing held
//! throughout and no grade.

use super::{BulbShape, Flight, Grade, Palette, Ramp, Theme};

/// The game as it is made.
pub static CLASSIC: Theme = Theme {
    name: "classic",
    title: "Classic",
    about: "a karaoke night: spotlights, gold and disco balls",
    formerly: &[],
    colors: None,
    accent: None,
    fire: Ramp([
        [0.45, 0.03, 0.01],
        [1.0, 0.2, 0.02],
        [1.0, 0.55, 0.08],
        [1.0, 0.88, 0.35],
        [1.0, 0.98, 0.85],
    ]),
    bulbs: Palette {
        on: [1.0, 0.86, 0.5],
        glow: [1.0, 0.68, 0.22],
        off: [0.34, 0.25, 0.16],
        socket: [0.1, 0.06, 0.03],
        rim: [0.86, 0.64, 0.28],
    },
    bulb: BulbShape::Bulb,
    coins: None,
    flight: Flight::DiscoBalls,
    sounds: &[],
    always: &[],
    shader: Some(&crate::gui::backdrop::spotlights::SHADER),
    grade: Grade::NONE,
    look: None,
};
