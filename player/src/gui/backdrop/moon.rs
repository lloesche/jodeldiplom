//! Halloween's moon over the backdrop ([`crate::theme::Theme::felt`]): a
//! disc of pale clay high to the right, glowing from within and round
//! itself, behind everything of the stage.

use crate::gui::fx::crafts::{color, Kit};
use crate::gui::stage::shapes::bits::Outline;

/// Where the moon is (shares of the width and the height), its radius (a
/// share of the height) and its clay's colour (sRGB).
const AT: (f32, f32) = (0.74, 0.11);
const RADIUS: f32 = 0.05;
const PALE: [f32; 3] = [0.96, 0.94, 0.78];
/// What fixes its hand.
const SEED: u32 = 5100;

/// The moon over a frame `size` (pixels), into `kit`.
pub fn felt(kit: &mut Kit, (w, h): (f32, f32), _: f32) {
    kit.figure((AT.0 * w, AT.1 * h), RADIUS * h, 0.0).seed(SEED);
    let pale = color(PALE);
    let moon = kit
        .clay((0.0, 0.0), (1.0, 1.0), pale)
        .emit(0.5)
        .glow(iced::Color { a: 0.7, ..pale });
    kit.put_clay(moon, Outline::Box, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::gpu::Shape;

    /// The moon is one disc of glowing clay high to the right.
    #[test]
    fn the_moon_is_glowing_clay_high_to_the_right() {
        let mut out = Vec::new();
        felt(&mut Kit::new(2.0, &mut out), (3024.0, 1964.0), 3.0);
        let [moon] = out.as_slice() else {
            panic!("{out:?}");
        };
        assert!(moon.is(Shape::ClayBit) && moon.strain[1] > 0.4);
        assert!(moon.shape[0] > 3024.0 * 0.6 && moon.shape[1] < 1964.0 * 0.2);
    }
}
