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

use iced::{Color, Point, Rectangle, Size};

use crate::gui::look::radius;
use crate::gui::stage::gpu::{Instance, Shape};
use crate::gui::widgets::plate::{
    Clay, Felt, Kind, Piece, STANDING_WOBBLE, THREAD_HALF, THREAD_SOFT, WOBBLE_PEAK,
};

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
    /// The lane's felt.
    pub const LANE: u32 = 1106;
    /// A pitch's groove pressed into the lane (salted by its row).
    pub const GROOVE: u32 = 1107;
    /// The playhead's peg of clay.
    pub const PEG: u32 = 1108;
    /// The singer's bead of clay.
    pub const SINGER: u32 = 1109;
    /// A rescuing shot's glowing bead.
    pub const SHOT: u32 = 1111;
    /// The beads of a shot's dotted arc (salted by their place).
    pub const ARC: u32 = 1112;
    /// The meter's strip of felt.
    pub const METER: u32 = 1113;
    /// The meter's groove.
    pub const METER_GROOVE: u32 = 1114;
    /// The clay pressed into the meter's groove.
    pub const METER_FILL: u32 = 1115;
    /// The meter's clay LEDs for the tiers' marks (salted by their tier).
    pub const MARK: u32 = 1116;
    /// The progress's felt ribbon.
    pub const RIBBON_STRIP: u32 = 1117;
    /// The progress's groove.
    pub const PROGRESS_GROOVE: u32 = 1118;
    /// A phrase's clay pressed into the progress (salted by its line).
    pub const PHRASE: u32 = 1119;
    /// A stretch of singing's felt in the progress (salted by its place).
    pub const STRETCH: u32 = 1120;
    /// The progress's thumb of pale clay.
    pub const THUMB: u32 = 1121;
    /// The time left's patch.
    pub const CLOCK: u32 = 1122;
    /// The LEDs ringing the time left (salted by their place).
    pub const CLOCK_LED: u32 = 1123;
    /// The lyrics' soft pill of felt.
    pub const LYRICS: u32 = 1124;
    /// The strand of clay pulled back from the singer's bead
    /// ([`crate::gui::stage::comet`]).
    pub const STRAND: u32 = 1125;
    /// The certificate's cream felt sheet.
    pub const SHEET: u32 = 1201;
    /// The roll of felt the sheet unrolls from.
    pub const ROLL: u32 = 1202;
    /// The clay buttons either side of the heading.
    pub const HEADING: u32 = 1203;
    /// A phrase's sewn-on clay button (salted by its place).
    pub const STICKER: u32 = 1204;
    /// The tally's clay beads (salted by their tier).
    pub const CHIP: u32 = 1205;
    /// The seal's clay medal, or the button standing for it.
    pub const MEDAL: u32 = 1206;
    /// The medal's felt ribbons (salted left and right).
    pub const RIBBON: u32 = 1207;
    /// The felt band across the medal.
    pub const BAND: u32 = 1208;
    /// The patch under the line naming the song Next plays.
    pub const LINE: u32 = 1209;
    /// A word's burst: its beads, its felt chips, then its splat, each
    /// its own number from here on ([`crate::gui::stage::crumbs`]).
    pub const CRUMB: u32 = 1300;
    /// The crumbs peeling off the singer's tail, each its own number from
    /// here on ([`crate::gui::stage::comet`]).
    pub const TAIL: u32 = 1400;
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

/// Clay of `fill` round `c`, `half` its size (pixels, at `unit` pixels a
/// point), round as a pill, casting its shade in black: the stage's clay
/// before it is told more.
pub fn clay_at(c: (f32, f32), half: (f32, f32), fill: Color, unit: f32) -> Clay {
    Clay::new(rect(c, half, unit), radius::PILL, fill).shade_in(Color::BLACK)
}

/// Felt of `fill` round `c`, `half` its size, its corners `corner` round
/// (pixels, at `unit` pixels a point), casting its shade in black.
pub fn felt_at(c: (f32, f32), half: (f32, f32), corner: f32, fill: Color, unit: f32) -> Felt {
    Felt::new(rect(c, half, unit), corner / unit, fill).shade_in(Color::BLACK)
}

/// `piece` (in points, as the menus' builders make it) as the stage draws
/// it, at `unit` pixels a point. What the stage's instance has no room for
/// a piece never brings: felt with a glow or light of its own, clay with
/// stitches, a shade of a colour (the stage's is black), the window's
/// ground. Satin clay is drawn matte here: only a bit carries its finish
/// ([super::bits::bit]).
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

/// How far a piece's thread reaches either side of its stitches' line, in
/// pixels at `unit` pixels a point, its outline wobbling `wobble` (points)
/// and its line with it: half the thread's width, the wobble at its
/// peak, and the thread's soft edge.
pub fn reach(unit: f32, wobble: f32) -> f32 {
    (THREAD_HALF + WOBBLE_PEAK * wobble) * unit + THREAD_SOFT
}

/// How a patch is sewn round its text: the air between its thread and the
/// text, a share of the half height the patch is sized for, and how far
/// in from its edge its stitches run (points).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stitching {
    /// The air, a share of the text's half height.
    pub air: f32,
    /// The stitches' inset, in points.
    pub inset: f32,
}

impl Stitching {
    /// How far its thread's line keeps from text `tall` either side of its
    /// middle (half high), at `unit` pixels a point: the thread's reach
    /// (a standing patch's) and the air.
    pub fn clear(&self, tall: f32, unit: f32) -> f32 {
        reach(unit, STANDING_WOBBLE) + self.air * tall
    }

    /// Half the height of a pill sewn round text `tall` either side of its
    /// middle, at `unit` pixels a point ([`Sewn::pill`]): the text, its
    /// clearance and the inset; as far as the pill reaches past the
    /// text's ends at most.
    pub fn height(&self, tall: f32, unit: f32) -> f32 {
        tall + self.clear(tall, unit) + self.inset * unit
    }
}

/// A patch of felt sewn round text, in pixels: half its size, and how far
/// in from its edge its stitches run. Made round the text so the
/// stitches' line keeps clear of it all round, its round ends too
/// ([`Sewn::pill`], [`Sewn::round`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sewn {
    /// Half its width and height.
    pub half: (f32, f32),
    /// How far in from its edge its stitches run.
    pub inset: f32,
}

impl Sewn {
    /// A pill sewn as `sewn` round text `text` (half across, half high) in
    /// its middle, sized for text `tall` either side of its middle (at
    /// least the text's), at `unit` pixels a point: its stitches' line
    /// [`Stitching::clear`] over and under that, and past the text's
    /// corners too. Its round ends are semicircles its full height, so the
    /// stitches' arc there is centred `clear` in from the line's ends,
    /// `tall` from the text's corner at its widest: the pill reaches as
    /// far past the text as that arc needs, never less than round.
    pub fn pill(text: (f32, f32), tall: f32, sewn: &Stitching, unit: f32) -> Sewn {
        let tall = tall.max(text.1);
        let line = tall + sewn.clear(tall, unit);
        let across = text.0 + line - (tall * tall - text.1 * text.1).sqrt();
        let inset = sewn.inset * unit;
        Sewn {
            half: (across.max(line) + inset, line + inset),
            inset,
        }
    }

    /// A round patch sewn as `sewn` round text `text` (half across, half
    /// high) in its middle, at `unit` pixels a point: its stitches'
    /// circle [`Stitching::clear`] from the text's corners.
    pub fn round(text: (f32, f32), sewn: &Stitching, unit: f32) -> Sewn {
        let r = text.0.hypot(text.1) + sewn.clear(text.1, unit) + sewn.inset * unit;
        Sewn {
            half: (r, r),
            inset: sewn.inset * unit,
        }
    }

    /// How far it reaches past text `wide` across, either side.
    pub fn beyond(&self, wide: f32) -> f32 {
        self.half.0 - wide / 2.0
    }

    /// Its felt of `fill` round `at`, at `unit` pixels a point, its
    /// stitches where it says (stitched in the thread the caller gives).
    pub fn felt(&self, at: (f32, f32), fill: Color, unit: f32) -> Felt {
        Felt::new(rect(at, self.half, unit), radius::PILL, fill).inset(self.inset / unit)
    }
}

/// How far the text inked over `text` (left, top, right, bottom, pixels)
/// keeps clear of the thread of `felt`'s stitches as the stage draws them
/// (its instance, [`instance`]): the least over the text's corners (the
/// stitches' line, the shader's own, is convex: its corners come
/// nearest), past the thread's reach. Under 0: the thread crosses the
/// text.
#[cfg(test)]
pub fn clear_of_stitches(felt: &Instance, text: [f32; 4]) -> f32 {
    use crate::gui::widgets::plate::shape::{round_box, stitch_line};
    let [cx, cy, hx, hy] = felt.shape;
    let (wobble, inset, unit) = (felt.uv[0], felt.uv[1], felt.strain[0]);
    let (line, round) = stitch_line([hx, hy], felt.params[1], inset);
    let reach = reach(unit, wobble / unit);
    let [l, t, r, b] = text;
    [(l, t), (r, t), (l, b), (r, b)]
        .map(|(x, y)| -round_box([x - cx, y - cy], line, round) - reach)
        .into_iter()
        .fold(f32::INFINITY, f32::min)
}

#[cfg(test)]
mod tests {
    use super::*;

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
