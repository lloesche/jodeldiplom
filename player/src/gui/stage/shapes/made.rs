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

/// Each stage piece's hand, fixed by its role ([`crate::gui::widgets::plate::Felt::seed`]):
/// a piece that swells, pops, shrinks or moves keeps its outline's wobble,
/// its dent and where its fibres or prints are read from frame to frame.
pub mod role {
    /// The multiplier's disc of clay.
    pub const BADGE: u32 = 1101;
    /// The patch of felt under the rung's name and the streak.
    pub const NAME: u32 = 1102;
    /// The score's patch.
    pub const SCORE: u32 = 1103;
    /// The count-in's patch.
    pub const COUNT: u32 = 1104;
    /// Next's clay.
    pub const NEXT: u32 = 1105;
}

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
/// it, at `unit` pixels a point. What the stage's instance has no room for
/// a piece never brings: felt with a glow or light of its own, clay with
/// stitches, a shade of a colour (the stage's is black), the window's
/// ground.
pub fn instance(piece: &Piece, unit: f32) -> Instance {
    let n = piece.numbers();
    debug_assert!(n.kind != Kind::Ground, "the ground on the stage");
    let black = n.shade.r == 0.0 && n.shade.g == 0.0 && n.shade.b == 0.0;
    debug_assert!(
        black || n.shade.a == 0.0,
        "a shade not in black (`shade_in`)"
    );
    let px = |v: f32| v * unit;
    let b = n.body;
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
    let (kind, edge, hand, light) = if n.kind == Kind::Felt {
        debug_assert!(n.glow.a == 0.0 && n.emit == 0.0, "felt that glows");
        let hand = [px(n.wobble), px(n.inset), 0.0, n.shade.a];
        (Shape::Felt, n.thread, hand, n.fuzz)
    } else {
        debug_assert!(n.thread.a == 0.0, "clay with stitches");
        let hand = [px(n.wobble), px(n.roll), px(n.dent), n.shade.a];
        (Shape::Clay, n.glow, hand, n.emit)
    };
    Instance::of(kind, quad, [c.0, c.1, half.0, half.1])
        .colors(n.fill.into_linear(), edge.into_linear())
        .params([px(n.radius), px(n.height), n.seed as f32])
        .uv(hand)
        .strain([unit, light, px(n.blur), px(n.drop)])
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::widgets::plate::{Clay, Felt};
    use iced::Color;

    /// A piece packed for the stage is the menus' piece at the stage's
    /// scale: its quad holds it and its margin, felt carries its stitches'
    /// inset and fuzz, clay its rolled edge, its dent and its glow.
    #[test]
    fn a_piece_is_packed_as_the_menus_make_it() {
        let unit = 2.0;
        let body = rect((400.0, 120.0), (90.0, 26.0), unit);
        let felt = Felt::new(body, 13.0, Color::WHITE)
            .height(0.5)
            .stitch(Color::BLACK)
            .shade_in(Color::BLACK)
            .piece();
        let clay = Clay::new(body, 13.0, Color::WHITE)
            .glow(Color::WHITE)
            .shade_in(Color::BLACK)
            .piece();
        for p in [felt, clay] {
            let (i, n) = (instance(&p, unit), p.numbers());
            assert_eq!(i.shape, [400.0, 120.0, 90.0, 26.0]);
            let m = p.margin() * unit;
            assert!(
                (i.quad[0] - (310.0 - m)).abs() < 1e-3 && (i.quad[3] - (146.0 + m)).abs() < 1e-3
            );
            assert_eq!(
                i.params[1..],
                [n.radius * unit, n.height * unit, n.seed as f32]
            );
            assert_eq!((i.strain[0], i.uv[3]), (unit, n.shade.a));
        }
        let (f, c) = (instance(&felt, unit), instance(&clay, unit));
        let (fn_, cn) = (felt.numbers(), clay.numbers());
        assert!(f.is(Shape::Felt) && c.is(Shape::Clay));
        assert_eq!((f.uv[1], f.strain[1]), (fn_.inset * unit, fn_.fuzz));
        assert_eq!((c.uv[1], c.uv[2]), (cn.roll * unit, cn.dent * unit));
        assert!(c.color2[3] > 0.0 && f.color2[3] > 0.0);
    }

    /// A stage piece's hand is its role's: the same seed however it swells,
    /// pops or shrinks (Next's pulse, the badge's pop, the count-in's beat).
    #[test]
    fn a_stage_piece_keeps_its_hand_as_it_swells() {
        let seeds = |make: &dyn Fn(f32) -> Piece| -> Vec<u32> {
            (0..12)
                .map(|k| make(1.0 + k as f32 * 0.013).numbers().seed)
                .collect()
        };
        let next = |s: f32| {
            let body = rect((1200.0, 330.0), (60.0 * s, 20.0 * s), 1.0);
            Clay::new(body, 99.0, Color::WHITE).seed(role::NEXT).piece()
        };
        let count = |s: f32| {
            let body = rect((180.0, 300.0), (50.0 / s, 50.0 / s), 1.0);
            Felt::new(body, 99.0, Color::WHITE)
                .seed(role::COUNT)
                .piece()
        };
        for all in [seeds(&next), seeds(&count)] {
            assert!(all.iter().all(|&s| s == all[0]), "{all:?}");
        }
        // Without its role, the hand would come from its size.
        let loose = |s: f32| {
            Clay::new(
                rect((1200.0, 330.0), (60.0 * s, 20.0 * s), 1.0),
                99.0,
                Color::WHITE,
            )
            .piece()
        };
        let all = seeds(&loose);
        assert!(all.iter().any(|&s| s != all[0]));
    }
}
