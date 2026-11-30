//! The stage's own pieces in the menus' felt and matte clay
//! ([`crate::gui::widgets::plate`]): felt for what holds words (the
//! multiplier's name and streak, the score, the count-in), clay for what
//! is pressed or pops (the multiplier's disc, Next), never both in one
//! piece. Each is a [`Shape::Felt`] or [`Shape::Clay`] instance drawn by
//! its own pipeline ([`crate::gui::stage::gpu::Group::Made`], `made.wgsl`):
//! its shape from the plates' shapes (a hand-made wobble, felt's soft
//! bevel or clay's rolled edge and thumb's dent, a running stitch), its
//! fibres or prints from the same two swatches, lit as the plates are, a
//! soft shade under it.
//!
//! An instance's numbers: `shape` its middle and half size; `color` its
//! colour (sRGB, with how much of it shows), `color2` felt's stitches'
//! thread or clay's glow; `params[1..]` its corners, its height (pixels)
//! and its seed; `uv` its wobble, its rolled edge, its dent's depth and its
//! stitches' inset (pixels); `strain` the pixels a point, how fuzzy felt's
//! edge is, its shade's darkness and drop (pixels).
//!
//! [`body`] is the shader's `made_body`, held to it on the GPU
//! (`crate::gui::shader_check`).

use crate::gui::stage::gpu::{Instance, Shape};

/// The shader: the stage's pieces of felt and clay.
pub fn wgsl() -> &'static str {
    include_str!("made.wgsl")
}

/// A colour of the menus' dress as the stage takes it, at `alpha` of
/// itself.
pub fn rgba(c: iced::Color, alpha: f32) -> [f32; 4] {
    [c.r, c.g, c.b, c.a * alpha]
}

/// The pixels a point the stage's pieces are made at in a frame `h`
/// pixels high: the menus' scale, about (a window 800 points high).
pub fn unit(h: f32) -> f32 {
    (h / 800.0).clamp(1.0, 4.0)
}

/// What a piece is made of, and how it is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Made {
    /// Its middle, pixels.
    pub c: (f32, f32),
    /// Its half size, pixels.
    pub half: (f32, f32),
    /// Its corners' radius, pixels (a pill's: its half height).
    pub radius: f32,
    /// Its colour (sRGB) and how much of it shows.
    pub fill: [f32; 4],
    /// Felt's stitches' thread, clay's glow (none: transparent).
    pub edge: [f32; 4],
    /// How high it stands (0 to 1 of its material's full height).
    pub stand: f32,
    /// Pixels a point ([`unit`]).
    pub unit: f32,
}

/// How high felt and clay stand at their full height, in points (the
/// menus' [`crate::gui::look::depth`]).
const FELT: f32 = 4.0;
const CLAY: f32 = 7.0;

impl Made {
    /// The seed of its wobble and its swatch: from where it is and how
    /// large.
    fn seed(&self) -> f32 {
        let w = |v: f32| v.round() as i32 as u32;
        (w(self.half.0)
            .wrapping_mul(73_856_093)
            .wrapping_add(w(self.half.1).wrapping_mul(19_349_663))
            .wrapping_add(w(self.c.0).wrapping_mul(83_492_791))
            % 65_521) as f32
    }

    /// As felt: lying on what is under it, or standing a little; its edge
    /// fuzzy, stitched round where `edge` shows.
    pub fn felt(&self) -> Instance {
        let u = self.unit;
        let side = 2.0 * self.half.0.min(self.half.1);
        let inset = (side * 0.15).clamp(2.5 * u, 6.0 * u);
        let fuzz = (side / (20.0 * u)).clamp(0.2, 1.0);
        let standing = self.stand.clamp(0.0, 1.0);
        let hand = [0.4 * u * f32::from(standing > 0.0), 0.0, 0.0, inset];
        let fall = (0.5 * standing, 3.5 * u * standing);
        self.instance(Shape::Felt, FELT * u * self.stand, hand, fuzz, fall)
    }

    /// As matte clay: domed, a rolled edge, a thumb's dent where it is
    /// long, glowing in `edge`.
    pub fn clay(&self) -> Instance {
        let u = self.unit;
        let (w, h) = (2.0 * self.half.0, 2.0 * self.half.1);
        let side = w.min(h);
        let roll = if side >= 12.0 * u {
            (side * 0.16).min(6.5 * u)
        } else {
            0.0
        };
        let dent = if w >= 2.2 * h && h >= 20.0 * u {
            side * 0.044
        } else {
            0.0
        };
        let hand = [(side * 0.03).clamp(0.4 * u, 1.6 * u), roll, dent, 0.0];
        let standing = self.stand.clamp(0.0, 1.0);
        let fall = (0.5 * standing, 3.5 * u * standing);
        self.instance(Shape::Clay, CLAY * u * standing, hand, 0.0, fall)
    }

    fn instance(
        &self,
        kind: Shape,
        height: f32,
        hand: [f32; 4],
        fuzz: f32,
        (shade, drop): (f32, f32),
    ) -> Instance {
        let u = self.unit;
        let glow = if kind == Shape::Clay && self.edge[3] > 0.0 {
            10.0 * u
        } else {
            0.0
        };
        let m = 10.0 * u + drop + 2.0 * hand[0] + 2.2 * fuzz * u + glow;
        let (c, half) = (self.c, self.half);
        let quad = [
            c.0 - half.0 - m,
            c.1 - half.1 - m,
            c.0 + half.0 + m,
            c.1 + half.1 + m,
        ];
        let radius = self.radius.min(half.0).min(half.1);
        Instance::of(kind, quad, [c.0, c.1, half.0, half.1])
            .colors(self.fill, self.edge)
            .params([radius, height, self.seed()])
            .uv(hand)
            .strain([u, fuzz, shade, drop])
    }
}

/// The shader's `made_body`: how far `rel` (from a piece's middle, its
/// half size `half`, corners `r`) lies outside its outline and how high it
/// stands there, the swatch aside.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn body(
    rel: [f32; 2],
    half: [f32; 2],
    r: f32,
    seed: u32,
    hand: [f32; 4],
    height: f32,
    felt: bool,
    scale: f32,
) -> [f32; 2] {
    use crate::gui::widgets::plate::shape;
    let wob = if hand[0] > 0.0 {
        shape::wobble(
            [rel[0] / half[0].max(1.0), rel[1] / half[1].max(1.0)],
            seed,
            hand[0],
        )
    } else {
        0.0
    };
    let d = shape::round_box(rel, half, r) + wob;
    let (bevel, roll) = if felt {
        (5.0 * scale, 0.0)
    } else {
        ((half[0].min(half[1]) * 0.95).min(14.0 * scale), hand[1])
    };
    let mut h = height * shape::profile(-d, bevel, roll);
    if hand[2] > 0.0 {
        h -= hand[2] * shape::dent(rel, half, shape::h4([seed as i32, 11], 2), scale);
    }
    [d, h]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pill() -> Made {
        Made {
            c: (400.0, 120.0),
            half: (90.0, 26.0),
            radius: 26.0,
            fill: [0.9, 0.7, 0.2, 1.0],
            edge: [0.0; 4],
            stand: 1.0,
            unit: 2.0,
        }
    }

    /// A piece's quad holds it and its shade, its glow and its fray; felt
    /// stands lower than clay, clay long enough has its thumb's dent, and
    /// the seed is the same wherever it is drawn again.
    #[test]
    fn a_piece_is_made_as_its_material_says() {
        let made = pill();
        let (felt, clay) = (made.felt(), made.clay());
        for i in [felt, clay] {
            assert!(i.quad[0] < 400.0 - 90.0 && i.quad[2] > 400.0 + 90.0);
            assert!(i.quad[3] >= 120.0 + 26.0 + i.strain[3]);
        }
        assert!(felt.is(Shape::Felt) && clay.is(Shape::Clay));
        assert!(felt.params[2] < clay.params[2]);
        assert!(clay.uv[2] > 0.0 && clay.uv[1] > 0.0);
        assert_eq!(felt.params[3], made.felt().params[3]);
        let lying = Made { stand: 0.0, ..made }.felt();
        assert_eq!((lying.params[2], lying.strain[2]), (0.0, 0.0));
    }
}
