//! Halloween. The tiers in slime green, pumpkin,
//! witch's purple, a ghostly mint and moonlight; the count-in in pumpkin.
//! The fire burns green (the screen's edges, the lane's flames, the line
//! sung), the marquee's bulbs are jack-o'-lanterns grinning, the coins
//! candy, the flight ghosts. A cold grade over the backdrop, fog creeping
//! in at the edges with eyes blinking in it ([`Fx::Fog`]). The pops
//! bubble like a cauldron over a skeleton's xylophone, the coins clink
//! as candy in a jar, the chimes toll as bells, the choir sings a ghost's
//! "ooh", the streak lost wails down like a theremin, and the
//! announcer is a ghost, moaning its calls out of the fog. The menus are
//! purple-black felt, pumpkin clay and bone-white ink, the focus ring
//! stitched in slime green.

use iced::Color;

use super::{BulbShape, Coins, Flight, Grade, Palette, Ramp, Theme, Ui};
use crate::gui::fx::{Fx, Use};
use crate::gui::stage::palette::Rgb;

/// The Halloween theme.
pub static HALLOWEEN: Theme = Theme {
    name: "halloween",
    title: "Halloween",
    about: "green fire, pumpkins, candy, ghosts and fog",
    formerly: &["spooky"],
    colors: Some([
        [0.55, 1.0, 0.3],
        [1.0, 0.55, 0.1],
        [0.74, 0.46, 1.0],
        [0.3, 1.0, 0.78],
        [0.9, 1.0, 0.94],
    ]),
    accent: Some([1.0, 140.0 / 255.0, 26.0 / 255.0]),
    // The classic fire's heats in greens.
    fire: Ramp([
        [0.0155, 0.45, 0.0185],
        [0.066, 1.0, 0.1],
        [0.2015, 1.0, 0.2875],
        [0.5, 1.0, 0.571],
        [0.925, 1.0, 0.866],
    ]),
    // Pumpkin orange in purple-black sockets.
    bulbs: Palette {
        on: [1.0, 0.58, 0.12],
        glow: [1.0, 0.36, 0.02],
        off: [0.32, 0.13, 0.03],
        socket: [0.07, 0.03, 0.09],
        rim: [0.5, 0.22, 0.6],
    },
    bulb: BulbShape::Jack,
    coins: Coins {
        colors: Some(&CANDY),
        dress: &crate::gui::fx::candy::DRESS,
    },
    flight: Flight::Ghosts,
    always: &[Use::of(Fx::Fog, 0.8)],
    shader: None,
    felt: Some(crate::gui::backdrop::moon::felt),
    // Moonlit: much of the colour gone, cold blue, darker, its blacks deep.
    grade: Grade {
        saturation: 0.5,
        tint: [0.84, 0.97, 1.22],
        contrast: 1.14,
        light: 0.92,
    },
    ui: Ui {
        ground: Color::from_rgb8(0x20, 0x16, 0x29),
        panel: Color::from_rgb8(0x33, 0x27, 0x44),
        raised: Color::from_rgb8(0x44, 0x34, 0x58),
        selection: Color::from_rgb8(0xc6, 0xec, 0x8a),
        selection_ink: Color::from_rgb8(0x1f, 0x1a, 0x12),
        thread: Color::from_rgb8(0x17, 0x10, 0x1e),
        accent_thread: Color::from_rgb8(0x8c, 0xe0, 0x5a),
        stitch: Color::from_rgb8(0x9c, 0xdc, 0x5c),
        accent: Color::from_rgb8(0xff, 0x8c, 0x1a),
        clay: Color::from_rgb8(0xc4, 0xb6, 0xd4),
        clay_ink: Color::from_rgb8(0x1f, 0x1a, 0x12),
        thumb: Color::from_rgb8(0xee, 0xe6, 0xd2),
        accent_ink: Color::from_rgb8(0x24, 0x10, 0x03),
        ink: Color::from_rgb8(0xf3, 0xe8, 0xd0),
        dim_ink: Color::from_rgb8(0xc3, 0xb5, 0xd2),
        faint_ink: Color::from_rgb8(0x9a, 0x8a, 0xab),
        glow: Color::from_rgb8(0xff, 0xa0, 0x40),
    },
    ..Theme::PLAIN
};

/// The sweets' colours the coins come in (sRGB): strawberry, mint, lime,
/// grape, orange, blue raspberry.
const CANDY: [Rgb; 6] = [
    [1.0, 0.42, 0.72],
    [0.4, 1.0, 0.7],
    [0.7, 1.0, 0.25],
    [0.72, 0.45, 1.0],
    [1.0, 0.55, 0.15],
    [0.35, 0.85, 1.0],
];
