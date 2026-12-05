//! Marquee bulbs round the lane, a screen pass: a row of bulbs round the
//! lane ([`super::marquee`]: where they sit), as round a casino's sign, a
//! lit wave chasing round them (a bulb lit, its tail dimming behind it,
//! every few bulbs). At full strength (the top rung) every other bulb also
//! flashes, the two halves in turn. Each is made in felt and clay
//! ([`super::crafts`]) as the theme has it ([`crate::theme::BulbShape`]:
//! a clay LED in a gold felt socket as made, a jack-o'-lantern,
//! [`super::jack`], a Christmas light on its felt wire, [`super::lights`],
//! a felt bud opening, [`super::buds`], a neon line of clay tubes and LEDs,
//! [`super::neon`], or a clay lantern, [`super::lanterns`]), in the theme's
//! colours ([`crate::theme::Theme::bulbs`]), each shape a line of
//! [`SHAPES`]: a lit bulb's clay glows from within and round itself.
//!
//! On the beat ([`lit_at`]): the chase steps a bulb a beat, every bulb
//! blinks up hard on each beat and the chase dims between them, the
//! flashing halves turn a beat each, and every bulb flashes on a bar's
//! first beat, all together and brighter than lit (their glow
//! overdriven). As sure as the beat grid is: where it is really unsure, the
//! chase runs by the clock as it does with no music. Its look
//! ([`Spec::params`], `p`): `y` the chase's speed (1 as made), `z` how much
//! it keeps to the beat (1 as made, 0 not at all), `w` how hard it blinks
//! (1 as made, 0 not at all).

use iced::Color;

use super::crafts::{color, toward, Kit};
use super::helpers::{sat, smoothstep};
use super::marquee::{self, bulb_at, Row};
use super::{At, Live, Music, Out, Slot, Spec};
use crate::gui::stage::palette::Rgb;
use crate::gui::stage::shapes::bits::Outline;
use crate::gui::stage::shapes::made;
use crate::theme::{BulbShape, Palette};

/// Marquee bulbs round the lane.
pub const SPEC: Spec = Spec {
    name: "marquee bulbs",
    ident: "bulbs",
    at: &[super::Layer::Screen],
    draw,
    params: [0.0, 1.0, 1.0, 1.0],
    ..Spec::NONE
};

fn draw(at: &At, live: &Live, _: &mut Slot, out: &mut Out) {
    let &At::Screen { area, lane, .. } = at else {
        return;
    };
    let unit = made::unit(area.3);
    bulbs(
        lane.rect(),
        super::far_corner(area),
        live,
        (unit, out.shapes),
    );
}

/// The bulbs round `lane` (left, top, right, bottom) in a screen of
/// `size`, as `live` has them (their strength: none, nothing; to 1 fading
/// in; at 1 flashing too; the clock, the music, their look and the theme's
/// shape and colours), made at `unit` pixels a point into `out`: what the
/// shape lays along the row first, under them, then each bulb.
pub fn bulbs(
    lane: [f32; 4],
    size: (f32, f32),
    live: &Live,
    (unit, out): (f32, &mut Vec<crate::gui::stage::gpu::Instance>),
) {
    if live.strength <= 0.0 {
        return;
    }
    let Some(row) = marquee::row(lane, size) else {
        return;
    };
    let (nw, nh) = row.gaps;
    let n = 2 * (nw + nh);
    let flash = sat((live.strength - FLASH_FROM) / (1.0 - FLASH_FROM));
    let time = live.clock as f32;
    let lit = |k: i32| lit_at(k, time, flash, live.look, &live.music);
    let shaped = shaped(live.theme.bulb);
    let pal = &live.theme.bulbs;
    let bright = 0.55 + 0.45 * live.strength.min(1.0);
    let mut kit = Kit::new(unit, out);
    kit.showing(marquee::shown(live.strength));
    if let Some(lay) = shaped.row {
        lay(&row, &lit, pal, &mut kit);
    }
    for k in 0..n {
        let at = bulb_at(k, row.gaps, row.ring);
        kit.seed(SEEDS + k as u32);
        let b = Bulb {
            at,
            r: row.r,
            glowing: lit(k),
            bright,
            k,
        };
        (shaped.one)(&b, pal, &mut kit);
    }
}

/// What fixes the bulbs' hands: this, salted by each bulb's number.
const SEEDS: u32 = 4000;

/// The chase's steps a second.
const RATE: f32 = 12.0;
/// The chase: a bulb lit every this many.
const PERIOD: i32 = 6;
/// Its tail, in bulbs.
const TAIL: f32 = 1.5;
/// How much a bulb the chase has left is lit.
const BASE: f32 = 0.2;
/// The strength the flashing starts from (all of it at 1).
const FLASH_FROM: f32 = 0.8;
/// The flashing's turns a second.
const FLASH_RATE: f32 = 5.0;
/// How much every bulb blinks up on a beat (its pulse at its height), a
/// share of the way to fully lit, its look's `w` at 1.
const BLINK: f32 = 0.85;
/// How much the chase dims between the beats (the beat's pulse gone).
const DIP: f32 = 0.55;
/// How much brighter than lit every bulb's glow flashes on a bar's first
/// beat.
const OVERDRIVE: f32 = 0.7;

/// How lit bulb `k` is (0 to 1) at chase step `step`, the chase `dim`
/// as lit as it might be, its flashing `flash` strong, on flashing beat
/// `beat`.
fn lit(k: i32, step: i32, dim: f32, flash: f32, beat: i32) -> f32 {
    let u = ((step - k) % PERIOD + PERIOD) % PERIOD;
    let chase = (BASE + (1.0 - BASE) * (-(u as f32) / TAIL).exp()) * dim;
    let on = if ((k + beat) % 2 + 2) % 2 == 0 {
        1.0
    } else {
        0.0
    };
    chase.max(flash * on)
}

/// How lit bulb `k` is at `time` (its glow overdriven past 1), its
/// flashing `flash` strong, with the music `m` (the beats counted, the
/// bar's and the beat's pulses, how sure the grid is) and its look `p`
/// (`y` the chase's speed, `z` how much it keeps to the beat, `w` how hard
/// it blinks): by the clock (the chase [`RATE`] steps a second, the halves
/// flashing [`FLASH_RATE`] times a second), and on the beat (a step a
/// beat, the chase dimmed between the beats, every bulb blinking up on
/// each beat, the halves turning a beat each, every bulb lit and
/// overdriven on a bar's first), the one going to the other as sure as
/// the grid is.
pub fn lit_at(k: i32, time: f32, flash: f32, p: [f32; 4], m: &Music) -> f32 {
    let free = lit(
        k,
        (time * RATE * p[1]).floor() as i32,
        1.0,
        flash,
        (time * FLASH_RATE).floor() as i32,
    );
    let lock = sat(m.sure * p[2]);
    if lock <= 0.0 {
        return free;
    }
    let beat = m.beats.floor() as i32;
    let hard = p[3].max(0.0);
    let dim = 1.0 - sat(DIP * hard * (1.0 - m.beat));
    let on = lit(k, beat, dim, flash, beat).max(sat(m.downbeat * hard));
    let on = on + (1.0 - on) * sat(BLINK * hard * m.beat);
    let on = on + OVERDRIVE * hard * smoothstep(0.5, 1.0, m.downbeat);
    free + (on - free) * lock
}

/// A bulb as it is made: its middle (pixels), its radius, how lit it is
/// (its glow overdriven past 1), how bright the bulbs are at their strength
/// (a share of their full glow) and its number round the row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bulb {
    /// Its middle.
    pub at: (f32, f32),
    /// Its radius.
    pub r: f32,
    /// How lit it is.
    pub glowing: f32,
    /// How bright the bulbs are.
    pub bright: f32,
    /// Its number round the row.
    pub k: i32,
}

impl Bulb {
    /// How lit it is, 0 to 1.
    pub fn lit(&self) -> f32 {
        self.glowing.clamp(0.0, 1.0)
    }

    /// Its glow round itself in `rgb`: as strong as it is lit (more,
    /// overdriven) and the bulbs are bright.
    pub fn glow(&self, rgb: Rgb) -> Color {
        Color {
            a: (0.5 * self.glowing.clamp(0.0, 1.7) * self.bright).min(0.85),
            ..color(rgb)
        }
    }

    /// Clay of `rgb` lit as the bulb is: giving off its light from within
    /// and glowing round itself in `glow`, at `at`, `half` its size (its
    /// own radii), to be put.
    pub fn lamp(
        &self,
        kit: &Kit,
        (at, half): ((f32, f32), (f32, f32)),
        rgb: Color,
        glow: Rgb,
    ) -> crate::gui::widgets::plate::Clay {
        kit.clay(at, half, rgb)
            .emit(0.8 * self.lit())
            .glow(self.glow(glow))
    }
}

/// What a shape lays along the row under its bulbs (a wire, a tube), as
/// lit as the bulbs are (each bulb's light by its number), in the theme's
/// colours.
pub type LaidAlong = fn(&Row, &dyn Fn(i32) -> f32, &Palette, &mut Kit);

/// How a shape of bulb is made ([`BulbShape`], the line of [`SHAPES`] its
/// code says): a bulb of it, and what it lays along the row under the
/// bulbs, if anything.
#[derive(Clone, Copy, Debug)]
pub struct Shaped {
    /// The shape.
    pub shape: BulbShape,
    /// A bulb of it.
    pub one: fn(&Bulb, &Palette, &mut Kit),
    /// What it lays along the row, if anything.
    pub row: Option<LaidAlong>,
}

/// Every shape of bulb, by its code (`shape as usize`: held by
/// `every_shape_is_the_line_of_its_code`): a new shape is a line here and a
/// module of its own ([`super::jack`], [`super::lights`], [`super::buds`],
/// [`super::neon`], [`super::lanterns`]).
pub const SHAPES: &[Shaped] = &[
    Shaped {
        shape: BulbShape::Bulb,
        one: plain,
        row: None,
    },
    Shaped {
        shape: BulbShape::Jack,
        one: super::jack::one,
        row: None,
    },
    Shaped {
        shape: BulbShape::Lights,
        one: super::lights::one,
        row: Some(super::lights::wire),
    },
    Shaped {
        shape: BulbShape::Bud,
        one: super::buds::one,
        row: None,
    },
    Shaped {
        shape: BulbShape::Neon,
        one: super::neon::one,
        row: Some(super::neon::tubes),
    },
    Shaped {
        shape: BulbShape::Lantern,
        one: super::lanterns::one,
        row: None,
    },
];

/// How `shape` is made: its line of [`SHAPES`].
fn shaped(shape: BulbShape) -> &'static Shaped {
    &SHAPES[shape as usize]
}

/// A bulb as made ([`BulbShape::Bulb`]): a socket of the palette's gold
/// felt, a clay LED in it, its clay the palette's unlit colour going to its
/// lit one as it is lit, glowing in its glow.
fn plain(b: &Bulb, pal: &Palette, kit: &mut Kit) {
    kit.figure(b.at, b.r, 0.0);
    let socket = kit
        .felt((0.0, 0.0), (1.22, 1.22), color(pal.rim))
        .height(0.7);
    kit.put_felt(socket, Outline::Box, 0.0);
    let led = b.lamp(
        kit,
        ((0.0, 0.0), (0.82, 0.82)),
        toward(pal.off, pal.on, b.lit()),
        pal.glow,
    );
    kit.put_clay(led, Outline::Box, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::gpu::{Instance, Shape};

    const SIZE: (f32, f32) = (1600.0, 1000.0);
    const LANE: [f32; 4] = [80.0, 150.0, 1520.0, 600.0];
    /// Their look as made (the chase as fast, on the beat, blinking with
    /// it).
    const LOOK: [f32; 4] = SPEC.params;
    /// No music.
    const STILL: &Music = &Music::NEUTRAL;

    /// The bulbs of `theme` at `strength`, at `time`, to `m`.
    fn made(
        theme: &'static crate::theme::Theme,
        strength: f32,
        time: f64,
        m: &Music,
    ) -> Vec<Instance> {
        let frame = crate::gui::fx::Board::default().frame_of(
            std::iter::empty(),
            &crate::gui::streak::Step::default(),
            m,
            time,
        );
        let mut live = frame.live(crate::gui::fx::Fx::Bulbs);
        live.strength = strength;
        live.theme = theme;
        live.look = LOOK;
        live.clock = time;
        let mut out = Vec::new();
        bulbs(LANE, SIZE, &live, (1.25, &mut out));
        out
    }

    /// Strength none: nothing at all.
    #[test]
    fn no_strength_makes_nothing() {
        for t in crate::theme::THEMES {
            assert!(made(t, 0.0, 1.0, STILL).is_empty(), "{}", t.name);
            assert!(made(t, -0.5, 1.0, STILL).is_empty(), "{}", t.name);
        }
    }

    /// Every theme's bulbs are bits of felt and clay round the lane's
    /// border: each within a few of a bulb's radii of the row, none deep in
    /// the lane (its words) nor far off it (the lyrics under it), as many
    /// bulbs as the row has gaps.
    #[test]
    fn the_bulbs_ring_the_lane_and_nothing_else() {
        let Row { ring, r, gaps } = marquee::row(LANE, SIZE).expect("a row");
        for t in crate::theme::THEMES {
            let bits = made(t, 1.0, 3.3, STILL);
            assert!(bits.len() >= (2 * (gaps.0 + gaps.1)) as usize, "{}", t.name);
            for i in &bits {
                assert!(i.is(Shape::FeltBit) || i.is(Shape::ClayBit), "{}", t.name);
                let (cx, cy) = (i.shape[0], i.shape[1]);
                let c = (cx.clamp(ring[0], ring[2]), cy.clamp(ring[1], ring[3]));
                let outside = (cx - c.0).hypot(cy - c.1);
                let inside = (cx - ring[0])
                    .min(ring[2] - cx)
                    .min(cy - ring[1])
                    .min(ring[3] - cy);
                assert!(outside.max(inside) <= r * 1.8, "{}: {:?}", t.name, i.shape);
            }
        }
    }

    /// The chase runs round: lit bulbs give off their light and glow, and
    /// which are lit moves along the row as time goes on; the strength
    /// fades them in.
    #[test]
    fn the_chase_moves_and_the_strength_fades_in() {
        let lit = |time: f64, s: f32| -> Vec<f32> {
            made(&crate::theme::CLASSIC, s, time, STILL)
                .iter()
                .filter(|i| i.is(Shape::ClayBit))
                .map(|i| i.strain[1])
                .collect()
        };
        let (a, b) = (lit(1.03, 0.6), lit(1.03 + 1.0 / f64::from(RATE), 0.6));
        assert_ne!(a, b);
        for k in 1..12 {
            assert!((b[k] - a[k - 1]).abs() < 1e-4, "{k}: {a:?} {b:?}");
        }
        let alpha = |s: f32| made(&crate::theme::CLASSIC, s, 1.0, STILL)[0].color[3];
        assert!(alpha(0.1) < alpha(0.6));
    }

    /// Dressed as the theme has them: every theme's shape of bulb other
    /// than the others' (as many bits, or other colours).
    #[test]
    fn they_are_dressed_as_the_theme_has_them() {
        let all: Vec<Vec<Instance>> = (crate::theme::THEMES.iter())
            .map(|t| made(t, 1.0, 1.03, STILL))
            .collect();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    /// Winter's lights: each its own colour in turn round the row (the
    /// next light another), its clay giving off its light; their felt wire
    /// laid from each light to the next, under them, which Classic's bulbs
    /// have none of.
    #[test]
    fn winter_s_lights_are_each_their_own_colour_on_a_wire() {
        let Row { gaps, .. } = marquee::row(LANE, SIZE).expect("a row");
        let n = (2 * (gaps.0 + gaps.1)) as usize;
        let winter = made(&crate::theme::WINTER, 1.0, 1.0, &on_beat(8.0, 1.0));
        let (wire, lights) = winter.split_at(n);
        assert!(wire
            .iter()
            .all(|w| w.is(Shape::FeltBit) && w.shape[2] < 3.0));
        let drops: Vec<&Instance> = lights.iter().filter(|i| i.is(Shape::ClayBit)).collect();
        assert_eq!(drops.len(), n);
        let hue = |c: [f32; 4]| {
            let m = c[0].max(c[1]).max(c[2]);
            [c[0] / m, c[1] / m, c[2] / m]
        };
        for pair in drops.windows(2) {
            let (a, b) = (hue(pair[0].color), hue(pair[1].color));
            assert!((0..3).any(|i| (a[i] - b[i]).abs() > 0.3), "{a:?} {b:?}");
        }
        assert!(drops.iter().all(|d| d.strain[1] > 0.7));
        let classic = made(&crate::theme::CLASSIC, 1.0, 1.0, STILL);
        assert_eq!(classic.len(), 2 * n, "a socket and an LED a bulb, no wire");
    }

    /// Each shape of bulb is the line of [`SHAPES`] its code says.
    #[test]
    fn every_shape_is_the_line_of_its_code() {
        for (i, s) in SHAPES.iter().enumerate() {
            assert_eq!(s.shape as usize, i, "{:?}", s.shape);
        }
    }
    /// The music as the bulbs take it, a steady grid's.
    fn on_beat(beats: f64, sure: f32) -> Music {
        Music::steady(beats, 120.0, 4, f64::from(sure), 0.0)
    }

    /// The row's light, bulb by bulb (a dozen), at `time` with `m`,
    /// flashing `flash`.
    fn row(time: f32, flash: f32, m: &Music) -> Vec<f32> {
        (0..12).map(|k| lit_at(k, time, flash, LOOK, m)).collect()
    }

    /// The grid sure: the chase steps a bulb a beat (whatever the clock
    /// says within it), each bulb then as lit as the one before it was the
    /// beat before.
    #[test]
    fn on_the_beat_the_chase_steps_a_bulb_a_beat() {
        let (a, b) = (
            row(3.0, 0.0, &on_beat(9.6, 1.0)),
            row(3.0, 0.0, &on_beat(10.6, 1.0)),
        );
        for k in 1..12 {
            assert!((b[k] - a[k - 1]).abs() < 1e-6, "{k}: {a:?} {b:?}");
        }
        // The clock within the beat moves nothing; another beat does.
        assert_eq!(
            row(3.0, 0.0, &on_beat(9.6, 1.0)),
            row(3.04, 0.0, &on_beat(9.6, 1.0))
        );
        assert_ne!(a, b);
    }

    /// On a bar's first beat every bulb is lit, the flash falling away
    /// after it; each beat lights them all up a little.
    #[test]
    fn every_bulb_flashes_on_the_one_and_glows_up_on_each_beat() {
        let one = row(0.0, 0.0, &on_beat(8.0, 1.0));
        assert!(one.iter().all(|&v| v > 0.99), "{one:?}");
        let after = row(0.0, 0.0, &on_beat(8.5, 1.0));
        assert!(after.iter().any(|&v| v < 0.6), "{after:?}");
        let beat = row(0.0, 0.0, &on_beat(9.0, 1.0));
        let between = row(0.0, 0.0, &on_beat(9.6, 1.0));
        let dimmest = |r: &[f32]| r.iter().copied().fold(9.0, f32::min);
        assert!(
            dimmest(&beat) > dimmest(&between) + 0.1,
            "{beat:?} {between:?}"
        );
        // At full strength, the halves flash in turn a beat each.
        let on = |beats: f64| -> Vec<bool> {
            row(0.0, 1.0, &on_beat(beats, 1.0))
                .iter()
                .map(|&v| v > 0.99)
                .collect()
        };
        let (x, y) = (on(9.6), on(10.6));
        for k in 0..12 {
            assert!(x[k] || y[k], "{k}: {x:?} {y:?}");
        }
        assert_ne!(x, y);
    }

    /// Where the grid is really unsure the bulbs run by the clock as they
    /// do with no music; half sure (the grid's regions agreeing a quarter),
    /// half way between; moderately sure (agreeing half), wholly on the
    /// beat; the look's lock off, by the clock however sure.
    #[test]
    fn unsure_the_bulbs_run_freely() {
        let free = row(1.03, 0.0, STILL);
        assert_eq!(row(1.03, 0.0, &on_beat(9.3, 0.0)), free);
        assert_eq!(row(1.03, 0.0, &on_beat(9.3, 0.1)), free);
        let sure = row(1.03, 0.0, &on_beat(9.3, 1.0));
        assert_eq!(row(1.03, 0.0, &on_beat(9.3, 0.5)), sure);
        let half = row(1.03, 0.0, &on_beat(9.3, 0.25));
        assert_ne!(sure, free);
        for k in 0..12 {
            assert!((half[k] - (free[k] + sure[k]) / 2.0).abs() < 1e-5, "{k}");
        }
        let off = [0.0, 1.0, 0.0, 0.0];
        let m = on_beat(9.3, 1.0);
        assert_eq!(
            lit_at(3, 1.03, 0.0, off, &m),
            lit_at(3, 1.03, 0.0, off, STILL)
        );
        // As they are made: round the lane, the music moves them.
        let theme = &crate::theme::CLASSIC;
        assert_ne!(
            made(theme, 0.6, 1.03, STILL),
            made(theme, 0.6, 1.03, &on_beat(8.0, 1.0))
        );
    }
}

#[cfg(test)]
pub(super) mod made_for_tests {
    use super::super::bulbs::Bulb;
    use super::super::crafts::Kit;
    use crate::gui::stage::gpu::Instance;
    use crate::theme::Palette;

    /// The bits of a bulb made by `one` at `glowing`, its number `k`, in
    /// `pal`: a bulb of radius 20 at (100, 100).
    pub fn bulb(
        one: fn(&Bulb, &Palette, &mut Kit),
        glowing: f32,
        k: i32,
        pal: &Palette,
    ) -> Vec<Instance> {
        let mut out = Vec::new();
        let b = Bulb {
            at: (100.0, 100.0),
            r: 20.0,
            glowing,
            bright: 1.0,
            k,
        };
        one(&b, pal, &mut Kit::new(1.0, &mut out));
        out
    }
}
