//! The themes' sprites made in felt and clay (`docs/felt-plan.md`, stage
//! 4): a figure (a coin, an angel, a pumpkin, a leaf) is a few bits of the
//! menus' felt and matte clay ([`crate::gui::stage::shapes::bits`]), laid
//! out in its own frame (its middle, its size, its turn, mirrored or not)
//! by a [`Kit`]. Light (fire, the sun, glints, bursts) stays light: only
//! what is a thing is made.
//!
//! The bursts' figures still move as they did, on the GPU and here alike
//! ([`crate::gui::particles::sprite`]); a quad whose look is made
//! ([`crate::gui::particles::made`]) is not drawn by the particles' pass
//! but made here, each frame, from where its motion says it is
//! ([`sprays`]), in the stage's pass among its own pieces.

use iced::Color;

use crate::gui::particles::{self, Spray, Sprite, QUADS};
use crate::gui::stage::gpu::Instance;
use crate::gui::stage::palette::{rgb_color, Rgb};
use crate::gui::stage::shapes::bits::{bit, Outline};
use crate::gui::stage::shapes::made;
use crate::gui::widgets::plate::{Clay, Felt};

/// A piece of clay less than this many points across either way is a
/// bead: a short shade, a light hand, no dent.
const BEAD_BELOW: f32 = 9.0;

/// A figure's frame: its middle (pixels), its size (pixels a unit of its
/// own), its turn (radians, clockwise on the screen), whether it is
/// mirrored, and how much of it shows.
#[derive(Clone, Copy, Debug)]
struct Frame {
    at: (f32, f32),
    size: f32,
    turn: f32,
    flip: bool,
    alpha: f32,
}

/// Lays figures' bits out, at the stage's `unit` pixels a point: each
/// figure in a frame of its own ([`Kit::figure`], [`Kit::sprite`]: its
/// middle, size and turn, mirrored or not, faded as it is), each bit in its
/// frame's numbers ([`Kit::felt`], [`Kit::clay`], then [`Kit::put_felt`],
/// [`Kit::put_clay`]; a strip or a leaf between two points is a figure of
/// its own: [`Kit::strip`], [`Kit::leaf_along`]). Every bit's hand is the
/// kit's seed salted by the bits put since it was seeded, figure after
/// figure, so no two bits of a seed are made by the same hand. A bit put
/// only now and then (as something grows in) shifts the hands of every bit
/// after it: whatever is put conditionally is seeded on its own
/// ([`Kit::seed`], by its place), so each keeps its hand.
pub struct Kit<'a> {
    unit: f32,
    out: &'a mut Vec<Instance>,
    frame: Frame,
    showing: f32,
    seed: u32,
    part: u32,
}

impl<'a> Kit<'a> {
    /// A kit putting its bits into `out` at `unit` pixels a point, every
    /// figure wholly shown.
    pub fn new(unit: f32, out: &'a mut Vec<Instance>) -> Kit<'a> {
        Kit {
            unit,
            out,
            frame: Frame {
                at: (0.0, 0.0),
                size: 1.0,
                turn: 0.0,
                flip: false,
                alpha: 1.0,
            },
            showing: 1.0,
            seed: 0,
            part: 0,
        }
    }

    /// The pixels a point it makes at.
    pub fn unit(&self) -> f32 {
        self.unit
    }

    /// Every figure from now on showing `alpha` of itself (a whole layer
    /// fading in: the bulbs, a trim).
    pub fn showing(&mut self, alpha: f32) -> &mut Self {
        self.showing = alpha.clamp(0.0, 1.0);
        self
    }

    /// Its bits' hands from now on fixed by `seed`, salted afresh.
    pub fn seed(&mut self, seed: u32) -> &mut Self {
        self.seed = seed;
        self.part = 0;
        self
    }

    /// Begins a figure at `at` (pixels), `size` pixels a unit of its own
    /// frame, turned by `turn` (radians, clockwise on the screen), shown as
    /// the kit shows every figure.
    pub fn figure(&mut self, at: (f32, f32), size: f32, turn: f32) -> &mut Self {
        self.faded_figure(at, size, turn, 1.0)
    }

    /// [`Kit::figure`], `fade` (0 to 1) of it showing besides.
    pub fn faded_figure(&mut self, at: (f32, f32), size: f32, turn: f32, fade: f32) -> &mut Self {
        self.frame = Frame {
            at,
            size: size.max(0.0),
            turn,
            flip: false,
            alpha: self.showing * fade.clamp(0.0, 1.0),
        };
        self
    }

    /// Begins a figure at sprite `p`, `size` its size, `turn` its turn,
    /// showing as much as `p` does: none where nothing of it shows.
    pub fn sprite(&mut self, p: &Sprite, size: f32, turn: f32) -> Option<&mut Self> {
        self.faded_figure(p.at, size, turn, p.alpha);
        self.shows().then_some(self)
    }

    /// The figure mirrored across (flying the other way).
    pub fn mirrored(&mut self, flip: bool) -> &mut Self {
        self.frame.flip = flip;
        self
    }

    /// Whether anything of the figure shows.
    pub fn shows(&self) -> bool {
        self.frame.alpha > 0.003 && self.frame.size > 0.25
    }

    /// Where `p` (in the figure's own frame) is on the screen.
    pub fn place(&self, (x, y): (f32, f32)) -> (f32, f32) {
        let f = &self.frame;
        let x = if f.flip { -x } else { x };
        let (s, c) = f.turn.sin_cos();
        (
            f.at.0 + f.size * (c * x - s * y),
            f.at.1 + f.size * (s * x + c * y),
        )
    }

    /// A turn in the figure's own frame on the screen.
    fn turned(&self, turn: f32) -> f32 {
        self.frame.turn + if self.frame.flip { -turn } else { turn }
    }

    /// Felt of `fill` at `at`, `half` its half size (the figure's own
    /// numbers), its corners round, standing off what it lies on, to be
    /// told more and put ([`Kit::put_felt`]).
    pub fn felt(&self, at: (f32, f32), half: (f32, f32), fill: Color) -> Felt {
        let (hx, hy) = (half.0 * self.frame.size, half.1 * self.frame.size);
        made::felt_at(self.place(at), (hx, hy), hx.min(hy), fill, self.unit).height(1.0)
    }

    /// Clay of `fill` at `at`, `half` its half size (the figure's own
    /// numbers), round as a pill, to be told more and put
    /// ([`Kit::put_clay`]).
    pub fn clay(&self, at: (f32, f32), half: (f32, f32), fill: Color) -> Clay {
        let (hx, hy) = (half.0 * self.frame.size, half.1 * self.frame.size);
        let clay = made::clay_at(self.place(at), (hx, hy), fill, self.unit);
        if hx.min(hy) < BEAD_BELOW * self.unit {
            clay.bead()
        } else {
            clay
        }
    }

    /// The next bit's hand.
    fn hand(&mut self) -> (u32, u32) {
        self.part += 1;
        (self.seed, self.part)
    }

    /// `felt` cut to `outline`, turned `turn` in the figure's frame, put.
    pub fn put_felt(&mut self, felt: Felt, outline: Outline, turn: f32) {
        let (seed, salt) = self.hand();
        let piece = felt.seed(seed).salt(salt).piece().faded(self.frame.alpha);
        let turn = self.turned(turn);
        self.out.push(bit(&piece, outline, turn, self.unit));
    }

    /// `clay` cut to `outline`, turned `turn` in the figure's frame, put.
    pub fn put_clay(&mut self, clay: Clay, outline: Outline, turn: f32) {
        let (seed, salt) = self.hand();
        let piece = clay.seed(seed).salt(salt).piece().faded(self.frame.alpha);
        let turn = self.turned(turn);
        self.out.push(bit(&piece, outline, turn, self.unit));
    }

    /// Felt along from `a` to `b` (pixels), `half` (pixels) across either
    /// way and along at least (`half.1`), made by `felt` (given the kit in
    /// its frame along, and the half size), cut to `outline`: a figure of its
    /// own, shown as the kit shows every figure.
    fn along(
        &mut self,
        (a, b): ((f32, f32), (f32, f32)),
        half: (f32, f32),
        felt: impl FnOnce(&Self, (f32, f32)) -> Felt,
        outline: Outline,
    ) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dy);
        if len < 1.0 {
            return;
        }
        self.figure(((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0), 1.0, (-dx).atan2(dy));
        let piece = felt(self, (half.0, (len / 2.0).max(half.1)));
        self.put_felt(piece, outline, 0.0);
    }

    /// Felt laid from `a` to `b` (pixels), `thick` pixels thick either way,
    /// in `fill`, standing low: a wire, a thread, a vine, a branch, a
    /// stroke.
    pub fn strip(&mut self, ends: ((f32, f32), (f32, f32)), thick: f32, fill: Color) {
        let felt = |kit: &Self, half| kit.felt((0.0, 0.0), half, fill).height(0.5);
        self.along(ends, (thick, 0.0), felt, Outline::Box);
    }

    /// A felt leaf from `a` to `b` (pixels: its stalk's end to its tip),
    /// `wide` pixels wide each way, of `fill`, its vein stitched down it in
    /// `vein`.
    pub fn leaf_along(
        &mut self,
        ends: ((f32, f32), (f32, f32)),
        wide: f32,
        (fill, vein): (Color, Color),
    ) {
        let felt = |kit: &Self, half| kit.felt((0.0, 0.0), half, fill).stitch(vein);
        self.along(ends, (wide, wide), felt, Outline::Leaf);
    }
}

/// `rgb` (sRGB) as a colour.
pub fn color(rgb: Rgb) -> Color {
    rgb_color(rgb, 1.0)
}

/// `rgb` taken `by` (0 to 1) towards `to`.
pub fn toward(rgb: Rgb, to: Rgb, by: f32) -> Color {
    color(jodel_looks::math::mix3(rgb, to, by.clamp(0.0, 1.0)))
}

/// What hand a figure of `s`'s burst, its quad `q`, is made by.
fn hand_of(s: &Spray, q: u32) -> u32 {
    (s.seed.wrapping_mul(31).wrapping_add(q.wrapping_mul(7919))) % 60_000
}

/// The quads of `sprays` whose looks are made ([`particles::made`]) as
/// they are at `clock` (the singing's), each made as its look says, into
/// `out` at `unit` pixels a point; a burst of a kind that never makes a
/// look ([`particles::Motion::makes`]) passed over whole.
pub fn sprays(sprays: &[Spray], clock: f32, unit: f32, out: &mut Vec<Instance>) {
    let mut kit = Kit::new(unit, out);
    for s in sprays.iter().filter(|s| s.makes()) {
        for q in 0..QUADS {
            let Some(p) = particles::sprite(s, q, clock) else {
                continue;
            };
            if let Some(make) = particles::made(p.look) {
                kit.seed(hand_of(s, q));
                make(&p, &mut kit);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip and a leaf laid by a kit shown at 0.3 come out at 0.3, as
    /// its figures do, whether or not a figure came before them.
    #[test]
    fn a_strip_from_a_faded_kit_is_faded() {
        let mut out = Vec::new();
        let mut kit = Kit::new(1.0, &mut out);
        kit.showing(0.3);
        let white = Color::WHITE;
        kit.strip(((0.0, 0.0), (40.0, 0.0)), 2.0, white);
        kit.leaf_along(((0.0, 10.0), (40.0, 10.0)), 6.0, (white, white));
        kit.figure((20.0, 30.0), 5.0, 0.0);
        let disc = kit.felt((0.0, 0.0), (1.0, 1.0), white);
        kit.put_felt(disc, Outline::Box, 0.0);
        assert_eq!(out.len(), 3);
        for i in &out {
            assert!((i.color[3] - 0.3).abs() < 1e-6, "{:?}", i.color);
        }
    }
}
