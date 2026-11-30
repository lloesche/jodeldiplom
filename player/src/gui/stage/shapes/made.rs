//! The stage's own pieces in the menus' felt and matte clay: felt for
//! what holds words (the multiplier's name and streak, the score, the
//! count-in), clay for what is pressed or pops (the multiplier's disc,
//! Next), never both in one piece. Each is made by the menus' own builders
//! ([`crate::gui::widgets::plate::Felt`], [`crate::gui::widgets::plate::Clay`],
//! in points: the stage's pixels over [`unit`]) and packed into a
//! [`Shape::Felt`] or [`Shape::Clay`] instance ([`instance`]), drawn by
//! the menus' material itself (`plate/surface.wgsl`) in a pipeline of its
//! own ([`crate::gui::stage::gpu::Group::Made`], `made.wgsl`).
//!
//! An instance's numbers: `shape` its middle and half size; `color` its
//! colour, `color2` felt's stitches' thread or clay's glow (linear light,
//! with how much shows); `params[1..]` its corners, its height and its
//! seed; `uv` its wobble, felt's stitches' inset or clay's rolled edge,
//! clay's thumb's dent, and how dark its shade is; `strain` the pixels a
//! point, felt's fuzz or clay's light given off, its shade's blur and
//! drop (all lengths in pixels). Its shade is black: over the picture,
//! there is no felt's colour to darken.

use iced::{Point, Rectangle, Size};

use crate::gui::stage::gpu::{Instance, Shape};
use crate::gui::widgets::plate::{Kind, Piece};

/// The shader: the stage's pieces of felt and clay, unpacked for the
/// menus' material.
pub fn wgsl() -> &'static str {
    include_str!("made.wgsl")
}

/// The pixels a point the stage's pieces are made at in a frame `h`
/// pixels high: the menus' scale, about (a window 800 points high).
pub fn unit(h: f32) -> f32 {
    (h / 800.0).clamp(1.0, 4.0)
}

/// The points over which a piece `half` (pixels) round `c` (pixels) lies,
/// at `unit` pixels a point: what the builders take.
pub fn rect(c: (f32, f32), half: (f32, f32), unit: f32) -> Rectangle {
    Rectangle::new(
        Point::new((c.0 - half.0) / unit, (c.1 - half.1) / unit),
        Size::new(2.0 * half.0 / unit, 2.0 * half.1 / unit),
    )
}

/// `piece` (in points, as the menus' builders make it) as the stage draws
/// it, at `unit` pixels a point.
pub fn instance(piece: &Piece, unit: f32) -> Instance {
    let px = |v: f32| v * unit;
    let b = piece.body;
    let (c, half) = (
        (px(b.center_x()), px(b.center_y())),
        (px(b.width / 2.0), px(b.height / 2.0)),
    );
    let m = px(piece.margin());
    let quad = [
        c.0 - half.0 - m,
        c.1 - half.1 - m,
        c.0 + half.0 + m,
        c.1 + half.1 + m,
    ];
    let felt = piece.kind != Kind::Clay;
    let (kind, edge, hand, light) = if felt {
        let hand = [px(piece.wobble), px(piece.inset), 0.0, piece.shade.a];
        (Shape::Felt, piece.thread, hand, piece.fuzz)
    } else {
        let hand = [
            px(piece.wobble),
            px(piece.roll),
            px(piece.dent),
            piece.shade.a,
        ];
        (Shape::Clay, piece.glow, hand, piece.emit)
    };
    Instance::of(kind, quad, [c.0, c.1, half.0, half.1])
        .colors(piece.fill.into_linear(), edge.into_linear())
        .params([px(piece.radius), px(piece.height), piece.seed as f32])
        .uv(hand)
        .strain([unit, light, px(piece.blur), px(piece.drop)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::widgets::plate::{Clay, Felt};

    /// A piece packed for the stage is the menus' piece at the stage's
    /// scale: its quad holds it and its margin, felt carries its stitches'
    /// inset and fuzz, clay its rolled edge, its dent and its glow.
    #[test]
    fn a_piece_is_packed_as_the_menus_make_it() {
        let unit = 2.0;
        let body = rect((400.0, 120.0), (90.0, 26.0), unit);
        let felt = Felt::new(body, 13.0, iced::Color::WHITE)
            .height(0.5)
            .stitch(iced::Color::BLACK)
            .piece();
        let clay = Clay::new(body, 13.0, iced::Color::WHITE)
            .glow(iced::Color::WHITE)
            .piece();
        for (p, i) in [(felt, instance(&felt, unit)), (clay, instance(&clay, unit))] {
            assert_eq!(i.shape, [400.0, 120.0, 90.0, 26.0]);
            let m = p.margin() * unit;
            assert!(
                (i.quad[0] - (310.0 - m)).abs() < 1e-3 && (i.quad[3] - (146.0 + m)).abs() < 1e-3
            );
            assert_eq!(
                i.params[1..],
                [p.radius * unit, p.height * unit, p.seed as f32]
            );
            assert_eq!(i.strain[0], unit);
        }
        let (f, c) = (instance(&felt, unit), instance(&clay, unit));
        assert!(f.is(Shape::Felt) && c.is(Shape::Clay));
        assert_eq!((f.uv[1], f.strain[1]), (felt.inset * unit, felt.fuzz));
        assert_eq!((c.uv[1], c.uv[2]), (clay.roll * unit, clay.dent * unit));
        assert!(c.color2[3] > 0.0 && f.color2[3] > 0.0);
    }
}
