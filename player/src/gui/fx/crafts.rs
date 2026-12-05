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
use crate::gui::stage::palette::Rgb;
use crate::gui::stage::shapes::bits::{bit, Outline};
use crate::gui::stage::shapes::made;
use crate::gui::widgets::plate::{Clay, Felt};

/// Lays a figure's bits out: its middle, its size (pixels a unit of its
/// own frame), its turn and whether it is mirrored (flying the other way),
/// how much of it shows and what fixes its hand; each bit put in its own
/// frame's numbers ([`Kit::felt`], [`Kit::clay`], then [`Kit::put_felt`],
/// [`Kit::put_clay`]), at the stage's `unit` pixels a point.
pub struct Kit<'a> {
    unit: f32,
    out: &'a mut Vec<Instance>,
    at: (f32, f32),
    size: f32,
    turn: f32,
    flip: bool,
    alpha: f32,
    seed: u32,
    part: u32,
}

impl<'a> Kit<'a> {
    /// A kit putting its bits into `out` at `unit` pixels a point.
    pub fn new(unit: f32, out: &'a mut Vec<Instance>) -> Kit<'a> {
        Kit {
            unit,
            out,
            at: (0.0, 0.0),
            size: 1.0,
            turn: 0.0,
            flip: false,
            alpha: 1.0,
            seed: 0,
            part: 0,
        }
    }

    /// The pixels a point it makes at.
    pub fn unit(&self) -> f32 {
        self.unit
    }

    /// Begins a figure at `at` (pixels), `size` pixels a unit of its own
    /// frame, turned by `turn` (radians, clockwise on the screen), mirrored
    /// across where `flip`, `alpha` of it showing, its hand fixed by `seed`
    /// (each of its bits salted by its place among them).
    pub fn figure(&mut self, at: (f32, f32), size: f32, turn: f32, flip: bool) -> &mut Self {
        self.at = at;
        self.size = size.max(0.0);
        self.turn = turn;
        self.flip = flip;
        self.part = 0;
        self
    }

    /// Showing `alpha` of it.
    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Its hand fixed by `seed`.
    pub fn seed(&mut self, seed: u32) -> &mut Self {
        self.seed = seed;
        self
    }

    /// Whether anything of it shows.
    pub fn shows(&self) -> bool {
        self.alpha > 0.003 && self.size > 0.25
    }

    /// Where `p` (in the figure's own frame) is on the screen.
    pub fn place(&self, (x, y): (f32, f32)) -> (f32, f32) {
        let x = if self.flip { -x } else { x };
        let (s, c) = self.turn.sin_cos();
        (
            self.at.0 + self.size * (c * x - s * y),
            self.at.1 + self.size * (s * x + c * y),
        )
    }

    /// A turn in the figure's own frame on the screen.
    fn turned(&self, turn: f32) -> f32 {
        self.turn + if self.flip { -turn } else { turn }
    }

    /// Felt of `fill` at `at`, `half` its half size (the figure's own
    /// numbers), its corners round, standing off what it lies on, to be
    /// told more and put ([`Kit::put_felt`]).
    pub fn felt(&self, at: (f32, f32), half: (f32, f32), fill: Color) -> Felt {
        let (hx, hy) = (half.0 * self.size, half.1 * self.size);
        made::felt_at(self.place(at), (hx, hy), hx.min(hy), fill, self.unit).height(1.0)
    }

    /// Clay of `fill` at `at`, `half` its half size (the figure's own
    /// numbers), round as a pill, to be told more and put
    /// ([`Kit::put_clay`]).
    pub fn clay(&self, at: (f32, f32), half: (f32, f32), fill: Color) -> Clay {
        let (hx, hy) = (half.0 * self.size, half.1 * self.size);
        let clay = made::clay_at(self.place(at), (hx, hy), fill, self.unit);
        // A small one a bead: a short shade, a light hand.
        if hx.min(hy) < 9.0 * self.unit {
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
        let piece = felt.seed(seed).salt(salt).piece().faded(self.alpha);
        let turn = self.turned(turn);
        self.out.push(bit(&piece, outline, turn, self.unit));
    }

    /// `clay` cut to `outline`, turned `turn` in the figure's frame, put.
    pub fn put_clay(&mut self, clay: Clay, outline: Outline, turn: f32) {
        let (seed, salt) = self.hand();
        let piece = clay.seed(seed).salt(salt).piece().faded(self.alpha);
        let turn = self.turned(turn);
        self.out.push(bit(&piece, outline, turn, self.unit));
    }
}

/// Felt laid from `a` to `b` (pixels), `thick` pixels thick either way,
/// in `fill`, standing low: a wire, a thread, a vine, a branch, a stroke.
pub fn strip(kit: &mut Kit, (a, b): ((f32, f32), (f32, f32)), thick: f32, fill: Color) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = dx.hypot(dy);
    if len < 1.0 {
        return;
    }
    kit.figure(
        ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0),
        1.0,
        (-dx).atan2(dy),
        false,
    );
    let felt = kit.felt((0.0, 0.0), (thick, len / 2.0), fill).height(0.5);
    kit.put_felt(felt, Outline::Box, 0.0);
}

/// A felt leaf from `a` to `b` (pixels: its stalk's end to its tip),
/// `wide` pixels wide each way, of `fill`, its vein stitched down it in
/// `vein`.
pub fn leaf_along(
    kit: &mut Kit,
    (a, b): ((f32, f32), (f32, f32)),
    wide: f32,
    (fill, vein): (Color, Color),
) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = dx.hypot(dy);
    if len < 1.0 {
        return;
    }
    kit.figure(
        ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0),
        1.0,
        (-dx).atan2(dy),
        false,
    );
    let blade = kit
        .felt((0.0, 0.0), (wide, (len / 2.0).max(wide)), fill)
        .stitch(vein);
    kit.put_felt(blade, Outline::Leaf, 0.0);
}

/// `rgb` (sRGB) as a colour.
pub fn color(rgb: Rgb) -> Color {
    Color::from_rgb(rgb[0], rgb[1], rgb[2])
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
/// `out` at `unit` pixels a point.
pub fn sprays(sprays: &[Spray], clock: f32, unit: f32, out: &mut Vec<Instance>) {
    let mut kit = Kit::new(unit, out);
    for s in sprays {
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

/// A figure begun at sprite `p`, `size` its size, `turn` its turn: the kit
/// at its middle, showing as much as it does.
pub fn begin<'k, 'a>(kit: &'k mut Kit<'a>, p: &Sprite, size: f32, turn: f32) -> &'k mut Kit<'a> {
    kit.figure(p.at, size, turn, false).alpha(p.alpha)
}
