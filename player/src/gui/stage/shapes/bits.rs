//! The stage's bits: pieces of the menus' felt and matte clay cut to a
//! shape of their own and turned, what the themes' sprites are made of (a
//! pumpkin's lobes, a ghost, a leaf, a star, a flame). A bit is made by
//! the menus' own builders as any stage piece is ([`super::made::felt_at`],
//! [`super::made::clay_at`], its hand fixed by its role), then cut to an
//! [`Outline`] and turned ([`bit`]); the material is the plates' own
//! (`plate/surface.wgsl`'s `surface_made`), only its outline, where its
//! stitches run (round its edge; a leaf's down its middle, its vein) and
//! the shade it casts come from the shape (`bits.wgsl`), drawn by a
//! pipeline of its own ([`crate::gui::stage::gpu::Group::Bits`]).
//!
//! The shapes are few and general, any theme's: a rounded box (a disc, a
//! pill, a cap), a star (a snowflake, a starfish, a flower's petals), a
//! leaf (a leaf, a wing, a petal) and a teardrop (a flame, a crow's body, a
//! drop of candle light).

use crate::gui::stage::gpu::{Instance, Shape};
use crate::gui::widgets::plate::{Kind, Piece};

/// A bit's outline (its half size the piece's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outline {
    /// The piece's own rounded box, its corners as made.
    Box,
    /// A star pointing up, `points` of them reaching the lesser half size
    /// from its middle, its inner corners `inner` (0.1 to 0.95) of the way
    /// out.
    Star {
        /// How many points.
        points: u8,
        /// How far out its inner corners are.
        inner: f32,
    },
    /// A leaf along its height: two arcs meeting in points at its ends.
    Leaf,
    /// A teardrop: round at its foot, coming to a rounded point at its top.
    Drop,
}

impl Outline {
    /// Its code, as the shader reads it over the piece's seed.
    fn code(self) -> u32 {
        match self {
            Outline::Box => 0,
            Outline::Star { .. } => 1,
            Outline::Leaf => 2,
            Outline::Drop => 3,
        }
    }

    /// Its own number as the shader reads it: a box's corners (`radius`,
    /// pixels), a star's points and inner corners (the whole number and
    /// the share).
    fn form(self, radius: f32) -> f32 {
        match self {
            Outline::Box => radius,
            Outline::Star { points, inner } => f32::from(points.max(3)) + inner.clamp(0.1, 0.95),
            Outline::Leaf | Outline::Drop => 0.0,
        }
    }
}

/// The seeds a bit may have: its outline's code is packed over them.
const SEEDS: u32 = 65_536;

/// The shader: the stage's bits.
pub fn wgsl() -> &'static str {
    include_str!("bits.wgsl")
}

/// `piece` (as the menus' builders make it, in points) cut to `outline`,
/// turned by `turn` (radians, clockwise on the screen) about its middle,
/// as the stage draws it at `unit` pixels a point: a felt or clay piece's
/// instance ([`super::made::instance`]) whose quad holds it however it is
/// turned. A clay bit has no thumb's dent.
pub fn bit(piece: &Piece, outline: Outline, turn: f32, unit: f32) -> Instance {
    let mut i = super::made::instance(piece, unit);
    let felt = piece.numbers().kind == Kind::Felt;
    i.params[0] = if felt {
        Shape::FeltBit.code()
    } else {
        Shape::ClayBit.code()
    };
    i.params[1] = outline.form(i.params[1]);
    let seed = (i.params[3] as u32) % SEEDS;
    i.params[3] = (seed + SEEDS * outline.code()) as f32;
    i.uv[2] = turn;
    if turn != 0.0 {
        let [cx, cy, hx, hy] = i.shape;
        let m = (i.quad[2] - i.quad[0]) / 2.0 - hx;
        let r = hx.hypot(hy) + m;
        i.quad = [cx - r, cy - r, cx + r, cy + r];
    }
    i
}

/// How far `p` (from a bit's middle, unturned) is outside a bit `half`
/// its size cut to `outline` (a box's corners `radius`): the shader's
/// `bit_outline` on the processor, held to it on the GPU
/// (`crate::gui::shader_check`).
#[cfg(test)]
pub fn distance(p: (f32, f32), half: (f32, f32), outline: Outline, radius: f32) -> f32 {
    let len = |x: f32, y: f32| x.hypot(y);
    match outline {
        Outline::Box => {
            let r = radius.min(half.0.min(half.1));
            let q = (p.0.abs() - half.0 + r, p.1.abs() - half.1 + r);
            len(q.0.max(0.0), q.1.max(0.0)) + q.0.max(q.1).min(0.0) - r
        }
        Outline::Star { points, inner } => {
            let n = f32::from(points.max(3));
            let inner = inner.clamp(0.1, 0.95);
            let r0 = half.0.min(half.1);
            let round = r0 * 0.1;
            let r = r0 - round;
            let an = std::f32::consts::PI / n;
            let th = if p.0.abs() + p.1.abs() < 1e-12 {
                0.0
            } else {
                p.0.atan2(-p.1)
            };
            let bn = th - 2.0 * an * ((th + an) / (2.0 * an)).floor();
            let l = len(p.0, p.1);
            let q = (l * bn.cos(), l * bn.sin().abs());
            let e = (an.cos() * r * inner - r, an.sin() * r * inner);
            let w = (q.0 - r, q.1);
            let t = ((w.0 * e.0 + w.1 * e.1) / (e.0 * e.0 + e.1 * e.1)).clamp(0.0, 1.0);
            let d = len(w.0 - e.0 * t, w.1 - e.1 * t);
            (if e.0 * w.1 - e.1 * w.0 > 0.0 { -d } else { d }) - round
        }
        Outline::Leaf => {
            let round = half.0.min(half.1) * 0.12;
            let w = (half.0 - round).max(0.5);
            let h = (half.1 - round).max(w);
            let r = (h * h + w * w) / (2.0 * w);
            let d = r - w;
            let q = (p.0.abs(), p.1.abs());
            let out = if (q.1 - h) * d > q.0 * h {
                len(q.0, q.1 - h)
            } else {
                len(q.0 + d, q.1) - r
            };
            out - round
        }
        Outline::Drop => {
            let r1 = half.0.min(half.1);
            let r2 = (r1 * 0.18).min(r1 * 0.9);
            let h = (2.0 * half.1 - r1 - r2).max(1e-3);
            let q = (p.0.abs(), (half.1 - r1) - p.1);
            let b = (r1 - r2) / h;
            let a = (1.0 - b * b).max(0.0).sqrt();
            let k = -b * q.0 + a * q.1;
            if k < 0.0 {
                len(q.0, q.1) - r1
            } else if k > a * h {
                len(q.0, q.1 - h) - r2
            } else {
                a * q.0 + b * q.1 - r1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::shapes::made;
    use iced::Color;

    /// A bit is its piece's instance in the bits' kinds: its outline's
    /// code over its seed, its own number where the corners were, its
    /// turn where clay's dent was; turned, its quad round all of it.
    #[test]
    fn a_bit_packs_its_outline_and_turn() {
        let unit = 2.0;
        let clay = made::clay_at((300.0, 200.0), (20.0, 30.0), Color::WHITE, unit)
            .seed(77)
            .piece();
        let plain = made::instance(&clay, unit);
        let b = bit(&clay, Outline::Leaf, 0.0, unit);
        assert!(b.is(Shape::ClayBit) && b.quad == plain.quad);
        assert_eq!(b.params[3] as u32, plain.params[3] as u32 + 2 * SEEDS);
        assert_eq!((b.params[1], b.uv[2]), (0.0, 0.0));
        let star = Outline::Star {
            points: 5,
            inner: 0.45,
        };
        let s = bit(&clay, star, 0.7, unit);
        assert!((s.params[1] - 5.45).abs() < 1e-6);
        assert_eq!(s.uv[2], 0.7);
        let reach = 20.0f32.hypot(30.0);
        assert!(s.quad[2] - s.shape[0] >= reach && s.shape[1] - s.quad[1] >= reach);
        let felt = made::felt_at((10.0, 10.0), (5.0, 5.0), 5.0, Color::WHITE, unit).piece();
        let f = bit(&felt, Outline::Box, 0.0, unit);
        assert!(f.is(Shape::FeltBit));
        assert_eq!(f.params[1], made::instance(&felt, unit).params[1]);
    }

    /// Each outline holds its middle and keeps within its half size: a
    /// star's points out to its radius and its inner corners in, a leaf
    /// pointed at its ends and widest across its middle, a teardrop round
    /// at its foot and coming to a point at its top.
    #[test]
    fn the_outlines_are_their_shapes() {
        let half = (20.0, 30.0);
        let star = Outline::Star {
            points: 5,
            inner: 0.45,
        };
        for o in [Outline::Box, star, Outline::Leaf, Outline::Drop] {
            assert!(distance((0.0, 0.0), half, o, 6.0) < -5.0, "{o:?}");
            for k in 0..360 {
                let a = (k as f32).to_radians();
                let p = (a.cos() * 40.0, a.sin() * 40.0);
                assert!(distance(p, half, o, 6.0) > 0.0, "{o:?} {p:?}");
            }
        }
        // The star: a point straight up, an inner corner between two.
        assert!(distance((0.0, -19.0), half, star, 0.0) < 0.0);
        assert!(distance((0.0, 19.0), half, star, 0.0) > 0.0);
        // The leaf: narrow near its ends, its widest at its middle.
        assert!(distance((15.0, 0.0), half, Outline::Leaf, 0.0) < 0.0);
        assert!(distance((10.0, 26.0), half, Outline::Leaf, 0.0) > 0.0);
        // The teardrop: wide at its foot, a point at its top.
        assert!(distance((17.0, 12.0), half, Outline::Drop, 0.0) < 0.0);
        assert!(distance((10.0, -26.0), half, Outline::Drop, 0.0) > 0.0);
        assert!(distance((0.0, -28.0), half, Outline::Drop, 0.0) < 0.0);
    }
}
