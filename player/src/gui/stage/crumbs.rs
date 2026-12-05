//! A word's burst on the stage ([`super::words::Burst`]): as its bubble
//! overfills and tears ([`crate::view::bubbles::Liquid::bursting`]), its
//! end squashes onto the lane and the word pops, a flash of light along
//! it, flying apart into beads of its pushed clay (most small, a few big
//! chunks) and chips of felt (the theme's accent, its tier's colour, its
//! pair's chips), all along it, each its own way: thrown out hard,
//! stretched along its flight as it leaves, slowing, falling, some
//! bouncing once on the lane (squashed as they land) and settling,
//! shrinking and fading over the burst, going by with the lane (the word's
//! line is where it is now). A word sung at a higher tier pops harder,
//! glows as it bursts and throws more beads and confetti; one held full
//! long bursts the bigger. All of it is worked out afresh each frame from
//! when the burst began, by the singing's clock, each crumb by the word's
//! own number: the same at any frame rate, none left over after a seek
//! back.

use iced::Color;

use super::gpu::Instance;
use super::shapes::made::{self, role};
use super::shapes::snake::Snake;
use super::words::{tier_glow, Burst};
use super::{disc, rgba};
use crate::dough::{Pair, CHIPS};
use crate::gui::sparks::rand;
use crate::gui::widgets::plate::{Clay, Felt};
use crate::theme::Theme;
use crate::view::bubbles::{BURST, SWELL};

/// The most beads and felt chips a burst throws.
pub const MOST: (usize, usize) = (28, 16);
/// The number of the squashed end's piece, after the beads' and chips'.
const END: u32 = (MOST.0 + MOST.1) as u32;
/// How long the flash at the pop lasts, in seconds.
const FLASH: f32 = 0.16;
/// How long the squashed end shows once the word has torn, in seconds.
const SPLAT: f32 = 0.1;
/// Gravity on the beads, word half widths a second each second: on those
/// flying, and on those that land (harder: down and settled in the burst).
const FALL: (f32, f32) = (45.0, 110.0);
/// How fast the beads' throw across slows (a share a second).
const DRAG: f32 = 6.0;
/// How much of its speed a bead bouncing keeps.
const BOUNCE: f32 = 0.38;

/// Whether `i` is a crumb of a burst (for the tests): a bead, a chip or
/// the squashed end, by its hand's role.
pub fn is_crumb(i: &Instance) -> bool {
    let seed = i.params[3] as u32;
    (role::CRUMB..=role::CRUMB + END).contains(&seed)
}

/// How hard `b` pops by its tier (0 at none, 1 at the lowest, up by one a
/// tier).
fn lift(b: &Burst) -> f32 {
    b.mix.tier.map_or(0.0, |t| 1.0 + t.index() as f32)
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

/// A crumb in flight: where it is, the way it was thrown (a unit vector)
/// and how stretched along it (0: round), how squashed flat by landing
/// (0: not).
struct Flight {
    at: (f32, f32),
    way: (f32, f32),
    stretch: f32,
    squash: f32,
}

impl Flight {
    /// Half the size of a crumb `size` across flying so: stretched along
    /// its way as it leaves, squashed flat as it lands.
    fn half(&self, size: f32) -> (f32, f32) {
        let (c, s) = (self.way.0.abs(), self.way.1.abs());
        let st = self.stretch;
        let along = (1.0 + st * c - 0.35 * st * s, 1.0 + st * s - 0.35 * st * c);
        let sq = self.squash;
        (
            size * along.0 * (1.0 + sq),
            size * along.1 * (1.0 - 0.6 * sq),
        )
    }
}

/// How far down something thrown from `y0` at `vy` (down, pixels a
/// second) has fallen `t` seconds on under gravity `g`, bouncing once off
/// `floor` (if any) and settling on it; how squashed it is by landing.
fn fall(y0: f32, vy: f32, g: f32, floor: Option<f32>, t: f32) -> (f32, f32) {
    let y = y0 + vy * t + 0.5 * g * t * t;
    let Some(floor) = floor.filter(|&f| y >= f && f > y0) else {
        return (y, 0.0);
    };
    // When it hits: the later root of y0 + vy t + g t²/2 = floor.
    let hit = (-vy + (vy * vy + 2.0 * g * (floor - y0)).max(0.0).sqrt()) / g;
    let down = vy + g * hit;
    let u = t - hit;
    let up = floor - BOUNCE * down * u + 0.5 * g * u * u;
    let squash = (1.0 - u / 0.07).max(0.0) * (down / (g * 0.35)).min(1.0) * 0.55;
    (up.min(floor), squash)
}

/// The crumbs of `b` at `clock` into `out` (its light into `light`), its
/// word's middle line `snake` where it is now, in `pair` and `theme`, the
/// stage `unit` pixels a point; none once its burst is over.
pub(super) fn burst(
    (out, light): (&mut Vec<Instance>, &mut Vec<Instance>),
    b: &Burst,
    (snake, pair, theme): (&Snake, &Pair, &Theme),
    (clock, unit): (f64, f32),
) {
    let age = (clock - b.start) as f32;
    let life = BURST as f32;
    if !(0.0..life).contains(&age) {
        return;
    }
    let f = age / life;
    let fade = (1.0 - f).powf(1.3);
    let r = snake.radius.max(1.0);
    let [x0, _, x1, _] = snake.bounds();
    let (beads, chips) = counts(b, (x0, x1), r);
    let energy = 1.0 + 0.6 * b.size + 0.12 * lift(b);
    let [pr, pg, pb] = pair.pushed;
    let pushed = Color::from_rgb(pr, pg, pb);
    let glow = tier_glow(b.mix.tier);
    let (colours, n) = confetti(b, pair, theme);
    // How far through its flash the pop is (1 once over).
    let flashed = (age / FLASH).min(1.0);
    let leaving = (-age * 14.0).exp();
    // Where crumb `k` of `n` is: from its place along the word, thrown out
    // its own way (up more than down), slowing across, falling, bouncing
    // once off the lane under the word if it is one that lands.
    let at = |k: u32, n: usize, lands: bool| {
        let along = (k as f32 + 0.25 + 0.5 * rand(b.seed, k, 0)) / n as f32;
        let x = x0 + (x1 - x0) * along;
        let y = snake.y_at(x);
        let ang =
            -std::f32::consts::FRAC_PI_2 + (rand(b.seed, k, 1) - 0.5) * std::f32::consts::PI * 1.4;
        let speed = r * (10.0 + 8.0 * rand(b.seed, k, 2)) * energy;
        // One that lands is lobbed low, to land and settle in the burst.
        let lob = if lands { 0.4 } else { 1.0 };
        let (vx, vy) = (ang.cos() * speed * 1.4, ang.sin() * speed * lob);
        let across = vx * (1.0 - (-DRAG * age).exp()) / DRAG;
        let floor = lands.then(|| y + r * (1.4 + rand(b.seed, k, 6)));
        let g = r * if lands { FALL.1 } else { FALL.0 };
        let (down, squash) = fall(y, vy, g, floor, age);
        Flight {
            at: (x + across, down),
            way: (ang.cos(), ang.sin()),
            stretch: 0.7 * leaving,
            squash,
        }
    };
    for k in 0..beads as u32 {
        // A few big chunks among the crumbs; a third land and bounce.
        let chunk = k % 7 == 3;
        let lands = rand(b.seed, k, 5) < 0.35;
        let fl = at(k, beads, lands);
        let size = if chunk {
            r * (0.5 + 0.2 * rand(b.seed, k, 3))
        } else {
            r * (0.2 + 0.2 * rand(b.seed, k, 3))
        };
        let size = size * (1.0 - 0.4 * f) * (0.75 + 0.25 * (age / 0.03).min(1.0));
        let bead = Clay::new(made::rect(fl.at, fl.half(size), unit), size / unit, pushed)
            .bead()
            .emit(0.25 + 0.5 * glow + 0.5 * (1.0 - flashed))
            .glow(Color {
                a: (0.4 + glow) * fade,
                ..pushed
            })
            .seed(role::CRUMB + k)
            .shade_in(Color::BLACK);
        out.push(made::instance(&bead.piece().faded(fade), unit));
    }
    for k in 0..chips as u32 {
        let fl = at(100 + k, chips, false);
        let chip = colours[k as usize % n];
        let side = r * (0.22 + 0.12 * rand(b.seed, k, 4));
        let long = if rand(b.seed, k, 5) > 0.5 { 1.5 } else { 1.0 };
        let half = fl.half(side);
        let half = (half.0 * long, half.1 * (2.5 - long));
        let felt = Felt::new(made::rect(fl.at, half, unit), 1.0, chip)
            .height(0.6)
            .seed(role::CRUMB + MOST.0 as u32 + k)
            .shade_in(Color::BLACK);
        out.push(made::instance(&felt.piece().faded(fade), unit));
    }
    squashed_end(out, (snake, pushed), (age, r, unit), b);
    // The flash at the pop, along the word, then the tier's glow.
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

/// The word's end at the playhead squashing onto the lane as it pops
/// (`age` into the burst `b`, its line `snake`, `r` its half width, in its
/// pushed clay, `unit` pixels a point): wider and lower as it overfills,
/// then flattening out to nothing once it has torn.
fn squashed_end(
    out: &mut Vec<Instance>,
    (snake, pushed): (&Snake, Color),
    (age, r, unit): (f32, f32, f32),
    b: &Burst,
) {
    let swell = SWELL as f32;
    let (wide, low, shown) = if age < swell {
        let s = age / swell;
        (1.0 + 0.35 * s, 1.0 - 0.3 * s, 1.0)
    } else if age < swell + SPLAT {
        let u = (age - swell) / SPLAT;
        (1.35 + 0.35 * u, 0.7 * (1.0 - u), 1.0 - u * u)
    } else {
        return;
    };
    let [_, _, x1, _] = snake.bounds();
    let x = x1 - r * wide;
    // Squashed onto its foot: its middle comes down by what it lost.
    let y = snake.y_at(x) + r * (1.0 - low);
    let half = (r * wide, (r * low).max(0.5));
    let end = Clay::new(made::rect((x, y), half, unit), half.1 / unit, pushed)
        .height(0.5)
        .emit(0.3 + 0.4 * tier_glow(b.mix.tier))
        .seed(role::CRUMB + END)
        .shade_in(Color::BLACK);
    out.push(made::instance(&end.piece().faded(shown), unit));
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::gpu::Shape;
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

    /// A word 200 pixels long at 300 down, 15 its half width.
    fn snake() -> Snake {
        Snake::through(&[(100.0, 300.0, 200.0)], (100.0, 300.0), 15.0)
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
        v.iter().filter(|i| i.is(Shape::Felt)).count()
    }

    /// The beads: the clay crumbs but the squashed end.
    fn beads(v: &[Instance]) -> Vec<&Instance> {
        let end = (role::CRUMB + END) as f32;
        (v.iter())
            .filter(|i| i.is(Shape::Clay) && i.params[3] != end)
            .collect()
    }

    /// A burst throws its beads and chips along the word, the same each
    /// time at the same moment, more beads and chips the higher the tier
    /// and the more confetti, more beads the longer the word was held
    /// full; nothing before it begins or once it is over (worked out from
    /// its start alone: a seek back finds none).
    #[test]
    fn a_word_bursts_into_beads_and_felt_confetti() {
        let low = burst_of(Some(Tier::ALL[0]), 0.0);
        let high = burst_of(Some(Tier::TOP), 1.0);
        let (a, _) = crumbs(&low, 1.1);
        let (b, light) = crumbs(&high, 1.1);
        assert!(a.iter().all(is_crumb) && b.iter().all(is_crumb));
        assert!(chips(&b) > chips(&a) + 4, "{} {}", chips(&a), chips(&b));
        assert!(beads(&b).len() > beads(&a).len());
        let held = Burst {
            size: 1.0,
            ..burst_of(Some(Tier::ALL[0]), 0.0)
        };
        let (big, _) = crumbs(&held, 1.1);
        assert!(beads(&big).len() > beads(&a).len());
        assert!(!light.is_empty(), "a Diva's burst glows");
        assert_eq!(crumbs(&high, 1.1).0, b, "the same at the same moment");
        assert!(crumbs(&high, 0.9).0.is_empty() && crumbs(&high, 1.0 + BURST).0.is_empty());
        // Along the word, flying out from it.
        let xs: Vec<f32> = b.iter().map(|i| i.shape[0]).collect();
        assert!(xs.iter().any(|&x| x < 160.0) && xs.iter().any(|&x| x > 240.0));
    }

    /// The pop: thrown out hard at once, stretched as they leave (round
    /// again soon), a few big chunks among small crumbs, further the
    /// higher the tier; a flash of light at the pop even at no tier, gone
    /// soon after.
    #[test]
    fn a_word_pops_hard_with_a_flash() {
        let reach = |b: &Burst, t: f64| {
            let (v, _) = crumbs(b, 1.0 + t);
            let far = |i: &&Instance| {
                let y = snake().y_at(i.shape[0].clamp(100.0, 300.0));
                (i.shape[1] - y).abs() + (i.shape[0] - i.shape[0].clamp(100.0, 300.0)).abs()
            };
            beads(&v).iter().map(far).fold(0.0, f32::max)
        };
        let good = burst_of(Some(Tier::ALL[0]), 0.0);
        let diva = burst_of(Some(Tier::TOP), 1.0);
        // A third of the way out within a tenth of a second.
        assert!(reach(&good, 0.1) > 15.0 * 1.5, "{}", reach(&good, 0.1));
        assert!(reach(&diva, 0.2) > reach(&good, 0.2) * 1.05);
        // Stretched as they leave, round again later.
        let stretch = |t: f64| {
            let (v, _) = crumbs(&good, 1.0 + t);
            let b = beads(&v);
            b.iter()
                .map(|i| (i.shape[2] - i.shape[3]).abs() / i.shape[2].max(i.shape[3]))
                .sum::<f32>()
                / b.len() as f32
        };
        assert!(
            stretch(0.01) > 2.0 * stretch(0.3),
            "{} {}",
            stretch(0.01),
            stretch(0.3)
        );
        // Big chunks and small crumbs.
        let (v, _) = crumbs(&good, 1.05);
        let sizes: Vec<f32> = beads(&v)
            .iter()
            .map(|i| i.shape[2].min(i.shape[3]))
            .collect();
        let (lo, hi) = sizes
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), &s| (a.min(s), b.max(s)));
        assert!(hi > 2.0 * lo, "{lo} {hi}");
        // The flash, at no tier too.
        let plain = burst_of(None, 0.0);
        assert!(!crumbs(&plain, 1.02).1.is_empty(), "a flash at the pop");
        assert!(crumbs(&plain, 1.3).1.is_empty(), "over soon");
    }

    /// The word's end squashes onto the lane as it pops (wider than high)
    /// and is gone soon after it tears; beads that land bounce once and
    /// settle, still till they fade.
    #[test]
    fn the_end_squashes_and_some_beads_settle() {
        let b = burst_of(Some(Tier::ALL[0]), 0.0);
        let end = |t: f64| {
            let (v, _) = crumbs(&b, 1.0 + t);
            v.into_iter()
                .find(|i| i.params[3] == (role::CRUMB + END) as f32)
        };
        let squashed = end(SWELL * 0.9).expect("the end squashing");
        assert!(
            squashed.shape[2] > 1.2 * squashed.shape[3],
            "{:?}",
            squashed.shape
        );
        assert!(
            squashed.shape[0] > 250.0,
            "at the word's end: {:?}",
            squashed.shape
        );
        assert!(end(0.25).is_none());
        // Some beads lie still on the lane near the end of the burst.
        let (a, _) = crumbs(&b, 1.45);
        let (c, _) = crumbs(&b, 1.48);
        let still = beads(&a)
            .iter()
            .zip(beads(&c))
            .filter(|(x, y)| (x.shape[1] - y.shape[1]).abs() < 0.01 && x.shape[1] > 215.0)
            .count();
        assert!(still >= 2, "{still}");
    }

    /// A bounce off the lane: down to the floor, back up a little, onto it
    /// again and still; squashed as it lands.
    #[test]
    fn a_bead_bounces_once_and_settles() {
        let (g, floor) = (4000.0, 100.0);
        let ys: Vec<(f32, f32)> = (0..60)
            .map(|k| fall(0.0, -100.0, g, Some(floor), k as f32 * 0.01))
            .collect();
        assert!(ys.iter().all(|&(y, _)| y <= floor + 1e-3));
        let first = ys.iter().position(|&(y, _)| y > floor - 0.5).unwrap();
        assert!(ys[first].1 > 0.1, "squashed landing: {:?}", ys[first]);
        assert!(ys[first..].iter().any(|&(y, _)| y < floor - 2.0), "bounced");
        assert_eq!(ys[59], (floor, 0.0), "settled");
    }
}
