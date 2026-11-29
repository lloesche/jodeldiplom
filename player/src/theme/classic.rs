//! Classic: the game as it is made, a karaoke night's stage
//! ([`Theme::PLAIN`], named): the tiers in their rows' colours, the
//! count-in in the accent, every sound the palette's (a bright pop, coins,
//! a bell, the cash register, a gospel choir, a sad trombone and a game
//! show's MC); the fire deep red to white hot, the marquee warm white bulbs
//! on gold, the coins gold, disco balls coming down at the top, stage
//! spotlights sweeping slowly over the backdrop
//! ([`crate::gui::backdrop::spotlights`]); nothing held throughout and no
//! grade.

use super::Theme;

/// The game as it is made.
pub static CLASSIC: Theme = Theme {
    name: "classic",
    title: "Classic",
    about: "a karaoke night: spotlights, gold and disco balls",
    ..Theme::PLAIN
};
