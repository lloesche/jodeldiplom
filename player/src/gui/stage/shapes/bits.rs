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
//! The shapes are general, any theme's: a rounded box (a disc, a pill, a
//! cap), a star (a snowflake, a starfish, a flower's petals), a leaf (a
//! leaf, a wing, a petal), a teardrop (a flame, a crow's body, a drop of
//! candle light) and a sewing button (a raised rim, a dished middle, its
//! holes pressed into its height). One is not general: [`Outline::Seal`]
//! is the certificate's stamped-wax mark, a blob of wax with the diploma's
//! edelweiss stamped into it. An outline is shape and relief only; what
//! a bit's relief adds (its height, how its bevel goes, how much darker
//! it is where it sinks) is the outline's own (`bits.wgsl`'s
//! `bit_relief`), the sheen is the piece's material (a satin clay,
//! [`crate::gui::widgets::plate::Clay::satin`]: sealing wax).
//!
//! One bit's outline is not a shape but a line: the singer's tail's
//! strand ([`strand`], `strand.wgsl`), a string of clay tapering along a
//! middle line in the frame's path buffer.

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
    /// The certificate's stamped-wax mark: a blob of wax pressed flat (a
    /// lumpy round, a few soft drips spread past its rim, `shape` fixing
    /// where), a stamp pressed into its middle: the rim it pushed out, its
    /// face sunk, and in that, sunk further, a ring and an edelweiss,
    /// florets standing in its middle.
    Seal {
        /// Which lumps and drips: any number, each its own (exact as the
        /// shader reads it).
        shape: u8,
    },
    /// A sewing button: round, a raised rim, a dished middle, its holes
    /// through it ([`holes`]).
    Button {
        /// How many holes.
        holes: Holes,
    },
}

/// How many holes a sewing button has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holes {
    /// Two, across.
    Two,
    /// Four, on its diagonals.
    Four,
}

impl Holes {
    /// How many.
    pub fn count(self) -> usize {
        match self {
            Holes::Two => 2,
            Holes::Four => 4,
        }
    }
}

impl Outline {
    /// Its code, as the shader reads it over the piece's seed.
    fn code(self) -> u32 {
        match self {
            Outline::Box => 0,
            Outline::Star { .. } => 1,
            Outline::Leaf => 2,
            Outline::Drop => 3,
            Outline::Seal { .. } => 4,
            Outline::Button { .. } => 5,
        }
    }

    /// Its own number as the shader reads it: a box's corners (`radius`,
    /// pixels), a star's points and inner corners (the whole number and
    /// the share), a seal's shape, a button's holes.
    fn form(self, radius: f32) -> f32 {
        match self {
            Outline::Box => radius,
            Outline::Star { points, inner } => f32::from(points.max(3)) + inner.clamp(0.1, 0.95),
            Outline::Leaf | Outline::Drop => 0.0,
            Outline::Seal { shape } => f32::from(shape),
            Outline::Button { holes } => holes.count() as f32,
        }
    }
}

/// A seal's round of wax, a share of its half size (its drips reach the
/// rest), and its stamp's radius, a share of the round's (`bits.wgsl`'s
/// `SEAL_CORE`, `SEAL_STAMP`).
#[cfg(test)]
const SEAL_CORE: f32 = 0.84;
#[cfg(test)]
const SEAL_STAMP: f32 = 0.74;

/// A sewing button's holes, shares of its radius: how far out two across
/// and four on the diagonals are, each hole's radius and how soft its
/// edge is (`bits.wgsl`'s `BUTTON_TWO`, `BUTTON_FOUR`, `BUTTON_HOLE`,
/// `BUTTON_HOLE_SOFT`).
const HOLES_TWO: f32 = 0.26;
const HOLES_FOUR: f32 = 0.32;
/// A hole's radius, a share of the button's.
pub const HOLE: f32 = 0.115;
#[cfg(test)]
const HOLE_SOFT: f32 = 0.015;

/// Where a sewing button `r` in radius has its `holes`, from its middle
/// unturned: two across, or four on its diagonals (the first
/// [`Holes::count`] of them; the rest at its middle).
pub fn holes(r: f32, holes: Holes) -> [(f32, f32); 4] {
    match holes {
        Holes::Two => [
            (-HOLES_TWO * r, 0.0),
            (HOLES_TWO * r, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
        ],
        Holes::Four => std::array::from_fn(|i| {
            let a = std::f32::consts::TAU * (i as f32 + 0.5) / 4.0;
            (a.cos() * HOLES_FOUR * r, a.sin() * HOLES_FOUR * r)
        }),
    }
}

/// The seeds a bit may have: its outline's code is packed over them, and
/// over that whether its clay is satin (`SATIN` codes up).
const SEEDS: u32 = 65_536;
const SATIN: u32 = 8;

/// The code of the singer's tail's strand among the outlines'
/// (`strand.wgsl`'s `BIT_STRAND`): a bit of its own, its outline not a
/// shape but a middle line in the frame's path buffer ([`strand`]).
const STRAND: u32 = 6;
const _: () = assert!(STRAND < SATIN);

/// The shader: the stage's bits, and the singer's tail's strand
/// (`strand.wgsl`).
pub fn wgsl() -> &'static str {
    concat!(include_str!("bits.wgsl"), include_str!("strand.wgsl"))
}

/// `piece` (clay, as the menus' builders make it, in points, over the
/// strand's bounds) as the singer's tail's strand at `unit` pixels a
/// point: a clay bit whose outline is the middle line of `count` points
/// from `first` in the frame's path buffer (each its place across and
/// down, its share of the way from the head to the tip, its half width
/// there; sorted across, the head the widest and last), never turned:
/// where it starts in the outline's own number, how many where a bit's
/// turn is (`strand.wgsl`'s `made_strand`).
pub fn strand(piece: &Piece, (first, count): (usize, usize), unit: f32) -> Instance {
    debug_assert!(piece.numbers().kind == Kind::Clay, "a strand of felt");
    debug_assert!(
        first + count < 1 << f32::MANTISSA_DIGITS,
        "a point past f32"
    );
    let mut i = super::made::instance(piece, unit);
    i.params[0] = Shape::ClayBit.code();
    i.params[1] = first as f32;
    let seed = (i.params[3] as u32) % SEEDS;
    i.params[3] = (seed + SEEDS * STRAND) as f32;
    i.uv[2] = count as f32;
    i
}

/// Whether `i` is a strand ([`strand`]).
pub fn is_strand(i: &Instance) -> bool {
    i.is(Shape::ClayBit) && outline_code(i) == STRAND
}

/// A bit's seed (its hand), without its outline's code and finish.
pub fn seed_of(i: &Instance) -> u32 {
    (i.params[3] as u32) % SEEDS
}

/// Where a strand's middle line lies in the frame's path buffer: where it
/// starts and how many points ([`strand`]).
pub fn strand_points(i: &Instance) -> std::ops::Range<usize> {
    let first = i.params[1] as usize;
    first..first + i.uv[2] as usize
}

/// `piece` (as the menus' builders make it, in points) cut to `outline`,
/// turned by `turn` (radians, clockwise on the screen) about its middle,
/// as the stage draws it at `unit` pixels a point: a felt or clay piece's
/// instance ([`super::made::instance`]) whose quad holds it however it is
/// turned, satin clay as satin. A clay bit has no thumb's dent.
pub fn bit(piece: &Piece, outline: Outline, turn: f32, unit: f32) -> Instance {
    let mut i = super::made::instance(piece, unit);
    let n = piece.numbers();
    let felt = n.kind == Kind::Felt;
    i.params[0] = if felt {
        Shape::FeltBit.code()
    } else {
        Shape::ClayBit.code()
    };
    i.params[1] = outline.form(i.params[1]);
    let seed = (i.params[3] as u32) % SEEDS;
    let finish = if n.satin && !felt { SATIN } else { 0 };
    i.params[3] = (seed + SEEDS * (outline.code() + finish)) as f32;
    i.uv[2] = turn;
    if turn != 0.0 {
        let [cx, cy, hx, hy] = i.shape;
        let m = (i.quad[2] - i.quad[0]) / 2.0 - hx;
        let r = hx.hypot(hy) + m;
        i.quad = [cx - r, cy - r, cx + r, cy + r];
    }
    i
}

/// The outline a bit's instance is cut to, by its code (as [`bit`] packs
/// it over its seed, its finish over that).
pub fn outline_code(i: &Instance) -> u32 {
    (i.params[3] as u32 / SEEDS) % SATIN
}

/// Whether a bit's instance is satin clay.
pub fn is_satin(i: &Instance) -> bool {
    i.params[3] as u32 / SEEDS >= SATIN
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
            let th = crate::gui::widgets::plate::shape::angle(p.0, -p.1);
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
            vesica(p, (w, h)) - round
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
        Outline::Seal { .. } => seal(p, half.0.min(half.1) * SEAL_CORE, outline.form(radius)),
        Outline::Button { .. } => len(p.0, p.1) - half.0.min(half.1),
    }
}

/// Number `i` (0 to 1) of a shape fixed by `k`: `bits.wgsl`'s `bit_pick`.
#[cfg(test)]
fn pick(k: f32, i: f32) -> f32 {
    (0.5 + (k + 1.0) * (0.618034 + 0.1213 * i) + 0.4142 * i * i).fract()
}

/// `a` and `b` joined smoothly over `k`: `bits.wgsl`'s `bit_smin`.
#[cfg(test)]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

/// How far `p` is outside a blob of wax `r0` in radius, shaped by `k`:
/// `bits.wgsl`'s `bit_seal`.
#[cfg(test)]
fn seal(p: (f32, f32), r0: f32, k: f32) -> f32 {
    use std::f32::consts::TAU;
    let th = crate::gui::widgets::plate::shape::angle(p.1, p.0);
    let lump = 1.0
        + 0.03 * (3.0 * th + TAU * pick(k, 0.0)).sin()
        + 0.02 * (5.0 * th + TAU * pick(k, 1.0)).sin()
        + 0.012 * (9.0 * th + TAU * pick(k, 2.0)).sin();
    let mut d = p.0.hypot(p.1) - r0 * lump;
    for i in 0..4 {
        let fi = i as f32;
        let a = TAU * (fi + 0.2 + 0.6 * pick(k, 3.0 + fi)) / 4.0;
        let out = r0 * (0.9 + 0.08 * pick(k, 7.0 + fi));
        let rr = r0 * (0.12 + 0.09 * pick(k, 11.0 + fi));
        let e = (p.0 - a.cos() * out).hypot(p.1 - a.sin() * out) - rr;
        d = smin(d, e, r0 * 0.1);
    }
    d
}

/// A bit's relief at `p` (from its middle, unturned; `half` its size) cut
/// to `outline`: how high it stands, a share of its height, and how deep
/// in its design or a hole it is (0 to 1); none but a seal's and a
/// button's. `bits.wgsl`'s `bit_relief` (its height and depth) on the
/// processor, held to it on the GPU (`crate::gui::shader_check`).
#[cfg(test)]
pub fn relief(p: (f32, f32), half: (f32, f32), outline: Outline) -> (f32, f32) {
    use jodel_looks::math::smoothstep;
    match outline {
        Outline::Seal { .. } => {
            let r0 = half.0.min(half.1) * SEAL_CORE;
            let rs = r0 * SEAL_STAMP;
            let r = p.0.hypot(p.1);
            let soft = r0 * 0.035;
            let ring = (r - rs * 1.06) / (r0 * 0.085);
            let mut h = 0.32 * (-(ring * ring).min(40.0)).exp();
            let face = 1.0 - smoothstep(rs - soft, rs + soft, r);
            h -= 0.42 * face;
            let edge = soft * 0.6 / rs;
            let border = (r / rs - 0.86).abs() - 0.03;
            let (flower, floret) = edelweiss((p.0 / rs, p.1 / rs));
            let sunk =
                (1.0 - smoothstep(-edge, edge, border.min(flower))) * (1.0 - 0.8 * floret) * face;
            (h - 0.24 * sunk, sunk)
        }
        Outline::Button { holes: n } => {
            let r0 = half.0.min(half.1);
            let r = p.0.hypot(p.1) / r0;
            let bowl = -0.3 + 0.12 * (r * r / 0.4356).min(1.0);
            let h = bowl + (0.0 - bowl) * smoothstep(0.6, 0.76, r);
            let hole = holes(1.0, n)[..n.count()]
                .iter()
                .map(|a| {
                    let e = (p.0 / r0 - a.0).hypot(p.1 / r0 - a.1);
                    1.0 - smoothstep(HOLE - HOLE_SOFT, HOLE + HOLE_SOFT, e)
                })
                .fold(0.0, f32::max);
            (h - 0.55 * hole, hole)
        }
        _ => (0.0, 0.0),
    }
}

/// How far `q` (over a stamp's radius) is outside an edelweiss's bracts
/// and middle, and the share of a floret there: `bits.wgsl`'s
/// `bit_edelweiss`.
#[cfg(test)]
fn edelweiss(q: (f32, f32)) -> (f32, f32) {
    use jodel_looks::math::smoothstep;
    use std::f32::consts::TAU;
    let n = 7.0f32;
    let sector = TAU / n;
    let th = crate::gui::widgets::plate::shape::angle(q.0, -q.1);
    let idx = (th / sector + 0.5).floor();
    let a = th - sector * idx;
    let l = q.0.hypot(q.1);
    let which = idx - n * (idx / n).floor();
    let long = 0.27 * (1.0 + 0.07 * (which * 2.3).sin());
    let bract = vesica((l * a.sin(), l * a.cos() - 0.15 - long), (0.115, long));
    let middle = l - 0.17;
    let mut floret = 1.0 - smoothstep(0.03, 0.05, l);
    for i in 0..6 {
        let b = TAU * i as f32 / 6.0 + 0.3;
        let e = (q.0 - b.cos() * 0.1).hypot(q.1 - b.sin() * 0.1);
        floret = floret.max(1.0 - smoothstep(0.022, 0.042, e));
    }
    (bract.min(middle), floret)
}

/// How far `p` is outside a pointed leaf along y, `half` its half width
/// and half length (the length the greater): `bits.wgsl`'s `bit_vesica`,
/// a leaf's outline and a stamp's bracts.
#[cfg(test)]
fn vesica(p: (f32, f32), (w, h): (f32, f32)) -> f32 {
    let r = (h * h + w * w) / (2.0 * w);
    let d = r - w;
    let q = (p.0.abs(), p.1.abs());
    if (q.1 - h) * d > q.0 * h {
        q.0.hypot(q.1 - h)
    } else {
        (q.0 + d).hypot(q.1) - r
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
