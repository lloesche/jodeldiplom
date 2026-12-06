//! A word's burst on the stage ([`super::words::Burst`]): its bubble
//! overfills ([`crate::view::bubbles::Liquid::bursting`]; the word swells
//! and squashes onto the lane, [`SQUASH`], as `shown_words` draws it),
//! then tears: its end splats flat on the lane, a flash of light runs
//! along it, and it flies apart into beads of its pushed clay (most small,
//! a few big chunks) and chips of felt (the theme's accent, its tier's
//! colour, its pair's chips), all along it, each its own way ([`Throw`]):
//! thrown out hard, stretched along its flight as it leaves, slowing,
//! falling, some bouncing once on the lane (squashed as they land) and
//! settling, shrinking and fading over the rest of the burst, going by
//! with the lane (the word's line is where it is now). A word sung at a
//! higher tier pops harder, glows as it bursts and throws more beads and
//! confetti; one held full long bursts the bigger. All of it is worked out
//! afresh each frame from when the burst began, by the singing's clock,
//! each crumb by the word's own number: the same at any frame rate, none
//! left over after a seek back.

use iced::Color;

use super::gpu::{Instance, Shape};
use super::shapes::bits::{bit, Outline};
use super::shapes::made::{self, role};
use super::shapes::snake::Snake;
use super::words::{tier_glow, Burst};
use super::{disc, rgba};
use crate::dough::{Pair, CHIPS};
use crate::gui::particles::flight::{dragged, fall};
use crate::gui::sparks::rand;
use crate::gui::widgets::plate::{Clay, Felt};
use crate::theme::Theme;
use crate::view::bubbles::{BURST, SWELL};

/// The most beads and felt chips a burst throws.
pub const MOST: (usize, usize) = (28, 16);
/// How a word overfilling squashes onto the lane by the end of its swell
/// (as `shown_words` draws it): its half width grown by `.0`, its clay
/// pressed down `.1` of the way. The splat after the tear starts there.
pub(super) const SQUASH: (f32, f32) = (0.14, 0.3);
/// How much wider the splat spreads as it flattens out.
const SPREAD: f32 = 0.35;
/// How long the splat shows once the word has torn, in seconds.
const SPLAT: f32 = 0.1;
/// The number of the splat's piece, after the beads' and chips'.
const END: u32 = (MOST.0 + MOST.1) as u32;
/// How long the crumbs fly: from the tear to the burst's end, in seconds.
const THROWN: f32 = (BURST - SWELL) as f32;
/// How long the flash at the tear lasts, in seconds.
const FLASH: f32 = 0.16;
/// Gravity, word half widths a second each second: on the crumbs flying,
/// and on the beads that land (harder: down and settled in the burst).
const FALL: (f32, f32) = (45.0, 140.0);
/// How fast the crumbs' throw across slows (a share a second).
const DRAG: f32 = 6.0;
/// How fast they are thrown, word half widths a second, at the least and
/// the most (before how hard the word pops, [`energy`]).
const SPEED: (f32, f32) = (10.0, 18.0);
/// How far either way of straight up a crumb is thrown, radians.
const SPRAY: f32 = std::f32::consts::PI * 0.7;
/// How much more a throw goes across than up or down.
const WIDE: f32 = 1.4;
/// The share of the beads that land and bounce, and how low they are lobbed
/// (of a throw's speed up or down): low enough to settle in the burst
/// (`a_lobbed_bead_settles_before_the_burst_ends`).
const LANDING: (f32, f32) = (0.35, 0.25);
/// How far under the word a landing bead's floor is, word half widths, at
/// the least and the most.
const FLOOR: (f32, f32) = (1.4, 2.4);
/// How much of its speed a bead bouncing keeps.
const BOUNCE: f32 = 0.3;
/// A bead landing: how long its squash lasts (seconds), how squashed it is
/// at most, and the speed (a share of its gravity a second) at which it
/// lands that hard.
const LAND_SQUASH: (f32, f32, f32) = (0.07, 0.55, 0.35);
/// How stretched along its way a crumb leaves (its length over its size,
/// less one), and how fast that goes (a share a second).
const STRETCH: (f32, f32) = (0.7, 14.0);
/// How much thinner a crumb is for its stretch.
const THIN: f32 = 0.35;
/// How long a crumb grows to its size as it leaves, in seconds.
const GROW_IN: f32 = 0.03;
/// The share of the beads that are big chunks.
const CHUNKS: f32 = 1.0 / 7.0;
/// How fast a chip turns as it flies, at most (radians a second).
const SPIN: f32 = 9.0;
/// Where the chips' numbers start (their draws apart from the beads').
const CHIP_KEYS: u32 = 100;
const _: () = assert!((MOST.0 as u32) < CHIP_KEYS && (MOST.1 as u32) < CHIP_KEYS);

/// A crumb's draws, by the number `j` given to [`rand`].
mod key {
    pub const ALONG: u32 = 0;
    pub const WAY: u32 = 1;
    pub const SPEED: u32 = 2;
    pub const SIZE: u32 = 3;
    pub const CHUNK: u32 = 4;
    pub const LANDS: u32 = 5;
    pub const FLOOR: u32 = 6;
    pub const LONG: u32 = 7;
    pub const SPIN: u32 = 8;
}

/// Whether `i` is a crumb of a burst (for the tests): a bead or a chip
/// (turned bits) or the splat, by its hand's role. A theme's sprayed
/// figure is made of bits too, its hands from its spray
/// (`fx::crafts`' `hand_of`, up to 60 000): one may fall among the crumbs'
/// numbers and be counted with them.
pub fn is_crumb(i: &Instance) -> bool {
    let seed = i.params[3] as u32;
    let shaped = i.is(Shape::ClayBit) || i.is(Shape::FeltBit) || i.is(Shape::Clay);
    shaped && (role::CRUMB..=role::CRUMB + END).contains(&seed)
}

/// How hard `b` pops by its tier (0 at none, 1 at the lowest, up by one a
/// tier).
fn lift(b: &Burst) -> f32 {
    b.mix.tier.map_or(0.0, |t| 1.0 + t.index() as f32)
}

/// How hard `b` pops: harder held full long and at a higher tier.
fn energy(b: &Burst) -> f32 {
    1.0 + 0.6 * b.size + 0.12 * lift(b)
}

/// How many beads and chips a burst of `b` throws, its word's line from
/// `x0` to `x1` across, `r` its half width: more the longer the word, the
/// bigger it bursts and the higher its tier; chips by the tier it was sung
/// at (none at no tier) and the confetti it carried.
fn counts(b: &Burst, (x0, x1): (f32, f32), r: f32) -> (usize, usize) {
    let long = ((x1 - x0) / (2.0 * r)).max(1.0);
    let beads = (8.0 + 2.0 * long) * (1.0 + 0.6 * b.size) * (1.0 + 0.1 * lift(b));
    let chips = lift(b) * 2.0 + 8.0 * b.mix.confetti;
    ((beads as usize).min(MOST.0), (chips as usize).min(MOST.1))
}

/// The felt confetti's colours for `b` in `pair` and `theme`: the accent,
/// the tier's colour lightened (the accent again at no tier), then the
/// pair's chips; how many there are.
fn confetti(b: &Burst, pair: &Pair, theme: &Theme) -> ([Color; 2 + CHIPS], usize) {
    let accent = theme.ui.accent;
    let lit = b.mix.tier.map_or(accent, |t| {
        let [r, g, bl] = theme.color(t);
        crate::gui::style::mix(Color::from_rgb(r, g, bl), Color::WHITE, 0.4)
    });
    let mut all = [accent; 2 + CHIPS];
    all[1] = lit;
    for (slot, c) in all[2..].iter_mut().zip(&pair.chips) {
        *slot = Color::from_rgb(c[0], c[1], c[2]);
    }
    (all, 2 + pair.chips.len().min(CHIPS))
}

/// A crumb's throw from the word: where from, how fast (pixels a second,
/// down positive), the gravity on it and the floor it lands on, if it is
/// one that lands.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Throw {
    from: (f32, f32),
    v: (f32, f32),
    g: f32,
    floor: Option<f32>,
}

/// A crumb in flight: where it is, how it is turned (along its way;
/// unturned once landed), how stretched along that (0: round) and how
/// squashed flat by landing (0: not).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Flight {
    at: (f32, f32),
    turn: f32,
    stretch: f32,
    squash: f32,
}

impl Throw {
    /// Crumb `q` (its number for its draws) of `n` thrown off `b`'s word
    /// `snake` (from `x0` to `x1` across, `r` its half width): from its
    /// place along the word, its own way (up more than down), lobbed low
    /// onto the lane under the word if it `lands`.
    fn new(
        b: &Burst,
        (q, n): (u32, usize),
        (snake, x0, x1, r): (&Snake, f32, f32, f32),
        lands: bool,
    ) -> Throw {
        let rnd = |j: u32| rand(b.seed, q, j);
        let k = (q % CHIP_KEYS) as f32;
        let along = (k + 0.25 + 0.5 * rnd(key::ALONG)) / n as f32;
        let x = x0 + (x1 - x0) * along;
        let y = snake.y_at(x);
        let way = -std::f32::consts::FRAC_PI_2 + (rnd(key::WAY) - 0.5) * 2.0 * SPRAY;
        let speed = r * (SPEED.0 + (SPEED.1 - SPEED.0) * rnd(key::SPEED)) * energy(b);
        let lob = if lands { LANDING.1 } else { 1.0 };
        Throw {
            from: (x, y),
            v: (way.cos() * speed * WIDE, way.sin() * speed * lob),
            g: r * if lands { FALL.1 } else { FALL.0 },
            floor: lands.then(|| y + r * (FLOOR.0 + (FLOOR.1 - FLOOR.0) * rnd(key::FLOOR))),
        }
    }

    /// Where it is `t` seconds after the tear: slowing across, falling,
    /// bouncing once off its floor and settling there.
    fn flight(&self, t: f32) -> Flight {
        let across = self.v.0 * dragged(DRAG, t);
        let down = fall(self.from.1, self.v.1, self.g, self.floor, BOUNCE, t);
        let (turn, stretch, squash) = match down.landed {
            None => (
                self.v.1.atan2(self.v.0),
                STRETCH.0 * (-STRETCH.1 * t).exp(),
                0.0,
            ),
            Some(l) => {
                let hard = (l.speed / (self.g * LAND_SQUASH.2)).min(1.0);
                let fresh = (1.0 - l.since / LAND_SQUASH.0).max(0.0);
                (0.0, 0.0, LAND_SQUASH.1 * hard * fresh)
            }
        };
        Flight {
            at: (self.from.0 + across, down.y),
            turn,
            stretch,
            squash,
        }
    }
}

impl Flight {
    /// Half the size of a crumb `half` (unturned, its length along its
    /// way first) flying so: stretched along its way as it leaves, squashed
    /// flat as it lands.
    fn half(&self, half: (f32, f32)) -> (f32, f32) {
        let (st, sq) = (self.stretch, self.squash);
        (
            half.0 * (1.0 + st) * (1.0 + sq),
            half.1 * (1.0 - THIN * st) * (1.0 - 0.6 * sq),
        )
    }
}

/// The crumbs of `b` at `clock` into `out` (its light into `light`), its
/// word's middle line `snake` where it is now, in `pair` and `theme`, the
/// stage `unit` pixels a point; none before the word tears or once its
/// burst is over.
pub(super) fn burst(
    (out, light): (&mut Vec<Instance>, &mut Vec<Instance>),
    b: &Burst,
    (snake, pair, theme): (&Snake, &Pair, &Theme),
    (clock, unit): (f64, f32),
) {
    let t = (clock - b.start - SWELL) as f32;
    if !(0.0..THROWN).contains(&t) {
        return;
    }
    let f = t / THROWN;
    let fade = (1.0 - f).powf(1.3);
    let r = snake.radius.max(1.0);
    let [x0, _, x1, _] = snake.bounds();
    let word = (snake, x0, x1, r);
    let (beads, chips) = counts(b, (x0, x1), r);
    let [pr, pg, pb] = pair.pushed;
    let pushed = Color::from_rgb(pr, pg, pb);
    let glow = tier_glow(b.mix.tier);
    let (colours, n) = confetti(b, pair, theme);
    // How far through its flash the pop is (1 once over).
    let flashed = (t / FLASH).min(1.0);
    let grown = 0.75 + 0.25 * (t / GROW_IN).min(1.0);
    for k in 0..beads as u32 {
        let rnd = |j: u32| rand(b.seed, k, j);
        let lands = rnd(key::LANDS) < LANDING.0;
        let fl = Throw::new(b, (k, beads), word, lands).flight(t);
        let size = if rnd(key::CHUNK) < CHUNKS {
            r * (0.5 + 0.2 * rnd(key::SIZE))
        } else {
            r * (0.2 + 0.2 * rnd(key::SIZE))
        };
        let size = size * (1.0 - 0.4 * f) * grown;
        let half = fl.half((size, size));
        let bead = Clay::new(made::rect(fl.at, half, unit), size / unit, pushed)
            .bead()
            .emit(0.25 + 0.5 * glow + 0.5 * (1.0 - flashed))
            .glow(Color {
                a: (0.4 + glow) * fade,
                ..pushed
            })
            .seed(role::CRUMB + k)
            .shade_in(Color::BLACK);
        out.push(bit(&bead.piece().faded(fade), Outline::Box, fl.turn, unit));
    }
    for k in 0..chips as u32 {
        let q = CHIP_KEYS + k;
        let rnd = |j: u32| rand(b.seed, q, j);
        let fl = Throw::new(b, (q, chips), word, false).flight(t);
        let side = r * (0.22 + 0.12 * rnd(key::SIZE)) * grown;
        let long = if rnd(key::LONG) > 0.5 { 1.5 } else { 1.0 };
        let half = fl.half((side * long, side * (2.5 - long)));
        let turn = fl.turn + SPIN * (rnd(key::SPIN) - 0.5) * 2.0 * t;
        let felt = Felt::new(made::rect(fl.at, half, unit), 1.0, colours[k as usize % n])
            .height(0.6)
            .seed(role::CRUMB + MOST.0 as u32 + k)
            .shade_in(Color::BLACK);
        out.push(bit(&felt.piece().faded(fade), Outline::Box, turn, unit));
    }
    splat(out, (snake, pushed, glow), (t, r, unit));
    // The flash at the tear, along the word, then the tier's glow.
    let tone = |c: f32| {
        [
            pr + (1.0 - pr) * c,
            pg + (1.0 - pg) * c,
            pb + (1.0 - pb) * c,
        ]
    };
    if flashed < 1.0 {
        let u = flashed;
        let strong = (1.0 - u) * (1.0 - u) * (0.55 + 0.45 * glow.min(1.0));
        let spots = (((x1 - x0) / (3.0 * r)).ceil() as usize).clamp(1, 3);
        for s in 0..spots {
            let x = x0 + (x1 - x0) * (s as f32 + 0.5) / spots as f32;
            let core = rgba(tone(0.75), strong);
            let halo = rgba(tone(0.3), 0.8 * strong);
            let at = (x, snake.y_at(x));
            light.push(disc(
                at,
                r * (0.7 + 0.8 * u),
                core,
                halo,
                r * (1.6 + 2.0 * u),
            ));
        }
    }
    if glow > 0.0 {
        let (cx, cy) = ((x0 + x1) / 2.0, snake.y_at((x0 + x1) / 2.0));
        let core = rgba(pair.pushed, 0.0);
        let halo = rgba(pair.pushed, 0.8 * glow * fade);
        light.push(disc((cx, cy), r * (1.0 + f), core, halo, r * 2.2));
    }
}

/// The word's end at the playhead splatting flat on the lane as it tears
/// (`t` seconds since, its line `snake`, `r` its half width, in its pushed
/// clay glowing `glow`, `unit` pixels a point): from the squash its swell
/// ended in ([`SQUASH`]), spreading and flattening out to nothing.
fn splat(
    out: &mut Vec<Instance>,
    (snake, pushed, glow): (&Snake, Color, f32),
    (t, r, unit): (f32, f32, f32),
) {
    if t >= SPLAT {
        return;
    }
    let u = t / SPLAT;
    let swollen = r * (1.0 + SQUASH.0);
    let half = (swollen * (1.0 + SPREAD * u), (swollen * (1.0 - u)).max(0.5));
    // At its end (its left on a lane running right to left).
    let end = snake.points[snake.points.len() - 1].0;
    let x = end - snake.dir() * half.0;
    // Flattened onto its foot: its middle comes down by what it lost.
    let y = snake.y_at(x) + swollen - half.1;
    let end = Clay::new(made::rect((x, y), half, unit), half.1 / unit, pushed)
        .height((1.0 - SQUASH.1) * (1.0 - u))
        .emit(0.3 + 0.4 * glow)
        .seed(role::CRUMB + END)
        .shade_in(Color::BLACK);
    out.push(made::instance(&end.piece().faded(1.0 - u * u), unit));
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::words::Mix;
    use crate::tiers::Tier;

    fn burst_of(tier: Option<Tier>, confetti: f32) -> Burst {
        Burst {
            start: 1.0,
            word: 0,
            size: 0.0,
            mix: Mix {
                sparkle: 0.0,
                confetti,
                tier,
            },
            seed: 77,
        }
    }

    /// The word's half width in [`snake`].
    const R: f32 = 15.0;
    /// Where the word in [`snake`] lies down.
    const Y: f32 = 200.0;

    /// A word from 100 to 300 across at [`Y`] down, [`R`] its half width.
    fn snake() -> Snake {
        Snake::through(&[(100.0, 300.0, Y)], (100.0, 300.0), R)
    }

    /// The moment `t` seconds after `b`'s word tears.
    fn torn(t: f64) -> f64 {
        1.0 + SWELL + t
    }

    /// The crumbs of `b` at `clock`, and its light.
    fn crumbs(b: &Burst, clock: f64) -> (Vec<Instance>, Vec<Instance>) {
        let snake = snake();
        let pair = crate::themes::dough::built_in("classic").default_pair();
        let (mut out, mut light) = (Vec::new(), Vec::new());
        let made = (&snake, pair, &crate::theme::CLASSIC);
        burst((&mut out, &mut light), b, made, (clock, 1.0));
        (out, light)
    }

    fn chips(v: &[Instance]) -> usize {
        v.iter().filter(|i| i.is(Shape::FeltBit)).count()
    }

    /// The beads (clay bits).
    fn beads(v: &[Instance]) -> Vec<&Instance> {
        v.iter().filter(|i| i.is(Shape::ClayBit)).collect()
    }

    /// A burst throws its beads and chips along the word, the same each
    /// time at the same moment, more beads and chips the higher the tier
    /// and the more confetti, more beads the longer the word was held
    /// full; nothing while the word swells, before it begins or once it is
    /// over (worked out from its start alone: a seek back finds none).
    #[test]
    fn a_word_bursts_into_beads_and_felt_confetti() {
        let low = burst_of(Some(Tier::ALL[0]), 0.0);
        let high = burst_of(Some(Tier::TOP), 1.0);
        let (a, _) = crumbs(&low, torn(0.1));
        let (b, light) = crumbs(&high, torn(0.1));
        assert!(a.iter().all(is_crumb) && b.iter().all(is_crumb));
        assert!(chips(&b) > chips(&a) + 4, "{} {}", chips(&a), chips(&b));
        assert!(beads(&b).len() > beads(&a).len());
        let held = Burst {
            size: 1.0,
            ..burst_of(Some(Tier::ALL[0]), 0.0)
        };
        let (big, _) = crumbs(&held, torn(0.1));
        assert!(beads(&big).len() > beads(&a).len());
        assert!(!light.is_empty(), "a Diva's burst glows");
        assert_eq!(crumbs(&high, torn(0.1)).0, b, "the same at the same moment");
        assert!(crumbs(&high, 0.9).0.is_empty() && crumbs(&high, 1.0 + BURST).0.is_empty());
        let (swelling, flash) = crumbs(&high, 1.0 + SWELL * 0.9);
        assert!(
            swelling.is_empty() && flash.is_empty(),
            "not while it swells"
        );
        // Along the word, flying out from it.
        let xs: Vec<f32> = b.iter().map(|i| i.shape[0]).collect();
        assert!(xs.iter().any(|&x| x < 160.0) && xs.iter().any(|&x| x > 240.0));
    }

    /// The pop: thrown out hard at once, stretched along the way each
    /// flies as it leaves (round again soon), a few big chunks among small
    /// crumbs, faster the higher the tier; a flash of light at the tear
    /// even at no tier, gone soon after.
    #[test]
    fn a_word_pops_hard_with_a_flash() {
        let snake = snake();
        let word = (&snake, 100.0, 300.0, R);
        let good = burst_of(Some(Tier::ALL[0]), 0.0);
        let diva = burst_of(Some(Tier::TOP), 1.0);
        // Each bead thrown faster at Diva than at Good, the same way.
        for k in 0..10 {
            let (g, d) = (
                Throw::new(&good, (k, 10), word, false),
                Throw::new(&diva, (k, 10), word, false),
            );
            let speed = |t: &Throw| t.v.0.hypot(t.v.1);
            let ratio = energy(&diva) / energy(&good);
            assert!((speed(&d) / speed(&g) - ratio).abs() < 1e-4, "{k}");
            assert!(ratio > 1.4, "{ratio}");
            assert!((g.flight(0.0).turn - d.flight(0.0).turn).abs() < 1e-5);
        }
        // Out of the word within a tenth of a second.
        let (v, _) = crumbs(&good, torn(0.1));
        let out = beads(&v)
            .iter()
            .filter(|i| (i.shape[1] - Y).abs() > R || !(100.0 - R..300.0 + R).contains(&i.shape[0]))
            .count();
        assert!(out >= 3, "{out}");
        // Stretched along their way as they leave (turned along it), round
        // again later.
        let stretch = |t: f64| {
            let (v, _) = crumbs(&good, torn(t));
            let b = beads(&v);
            b.iter().map(|i| i.shape[2] / i.shape[3] - 1.0).sum::<f32>() / b.len() as f32
        };
        assert!(
            stretch(0.005) > 0.5 && stretch(0.3) < 0.05,
            "{} {}",
            stretch(0.005),
            stretch(0.3)
        );
        let (v, _) = crumbs(&good, torn(0.01));
        assert!(beads(&v)
            .iter()
            .any(|i| i.uv[2].abs() > 0.3
                && (i.uv[2].abs() - std::f32::consts::FRAC_PI_2).abs() > 0.3));
        // Big chunks and small crumbs.
        let (v, _) = crumbs(&good, torn(0.05));
        let sizes: Vec<f32> = beads(&v).iter().map(|i| i.shape[3]).collect();
        let (lo, hi) = sizes
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), &s| (a.min(s), b.max(s)));
        assert!(hi > 2.0 * lo, "{lo} {hi}");
        // The flash, at no tier too.
        let plain = burst_of(None, 0.0);
        assert!(
            !crumbs(&plain, torn(0.02)).1.is_empty(),
            "a flash at the tear"
        );
        assert!(crumbs(&plain, torn(0.25)).1.is_empty(), "over soon");
    }

    /// The word's end splats flat as it tears, from the squash it swelled
    /// to (as wide, wider than high), and is gone soon after; beads that
    /// land bounce once and lie still on their floor under the word.
    #[test]
    fn the_end_splats_and_landed_beads_lie_still() {
        let b = burst_of(Some(Tier::ALL[0]), 0.0);
        let end = |t: f64| {
            let (v, _) = crumbs(&b, torn(t));
            v.into_iter()
                .find(|i| i.is(Shape::Clay) && i.params[3] == (role::CRUMB + END) as f32)
        };
        let first = end(0.0).expect("the splat");
        assert!(
            (first.shape[3] - R * (1.0 + SQUASH.0)).abs() < 1e-3,
            "{:?}",
            first.shape
        );
        let flat = end(0.05).expect("the splat");
        assert!(flat.shape[2] > 1.8 * flat.shape[3], "{:?}", flat.shape);
        assert!(flat.shape[0] > 250.0, "at the word's end: {:?}", flat.shape);
        assert!(end(f64::from(SPLAT) + 0.01).is_none());
        // Landed beads, by their numbers: still, on their floor.
        let at = |t: f64| {
            let (v, _) = crumbs(&b, torn(t));
            beads(&v)
                .iter()
                .map(|i| (i.params[3] as u32, i.shape[1]))
                .collect::<Vec<_>>()
        };
        let (a, c) = (at(0.395), at(0.41));
        let band = Y + R * FLOOR.0..=Y + R * FLOOR.1;
        let still = (a.iter())
            .filter(|(k, y)| {
                c.iter().any(|(l, z)| l == k && (y - z).abs() < 1e-3) && band.contains(y)
            })
            .count();
        let lands = (0..MOST.0 as u32).filter(|&k| rand(b.seed, k, key::LANDS) < LANDING.0);
        assert!(still >= 2 && still <= lands.count(), "{still}");
    }

    /// The lob holds: a landing bead thrown as hard as any, straight up,
    /// onto its lowest floor settles there before the burst is over.
    #[test]
    fn a_lobbed_bead_settles_before_the_burst_ends() {
        let most = 1.0 + 0.6 + 0.12 * Tier::ALL.len() as f32;
        for floor in [FLOOR.0, FLOOR.1] {
            for up in [true, false] {
                let vy = R * SPEED.1 * most * LANDING.1 * if up { -1.0 } else { 0.6 };
                let at = |t: f32| fall(0.0, vy, R * FALL.1, Some(R * floor), BOUNCE, t);
                let end = THROWN * 0.97;
                assert_eq!(
                    (at(end).y, at(end - 0.01).y),
                    (R * floor, R * floor),
                    "{floor} {up}"
                );
            }
        }
    }
}
