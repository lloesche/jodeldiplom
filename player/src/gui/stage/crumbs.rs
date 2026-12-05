//! A word's burst on the stage ([`super::words::Burst`]): as its bubble
//! overfills and tears ([`crate::view::bubbles::Liquid::bursting`]), the
//! word flies apart into beads of its pushed clay and chips of felt (the
//! theme's accent, its tier's colour, its pair's chips), all along it, each its own way, falling and
//! fading over the burst, going by with the lane (the word's line is where
//! it is now). A word sung at a higher tier glows as it bursts and throws
//! more confetti; one held full long bursts the bigger. All of it is
//! worked out afresh each frame from when the burst began, by the
//! singing's clock, each crumb by the word's own number: the same at any
//! frame rate, none left over after a seek back.

use iced::Color;

use super::gpu::Instance;
use super::shapes::made::{self, role};
use super::words::{tier_glow, Burst};
use super::{disc, rgba};
use crate::gui::widgets::plate::{Clay, Felt};
use crate::view::bubbles::BURST;

/// The most beads and felt chips a burst throws.
pub const MOST: (usize, usize) = (16, 14);

/// Whether `i` is a crumb of a burst (for the tests): a bead or a chip,
/// by its hand's role.
pub fn is_crumb(i: &Instance) -> bool {
    let seed = i.params[3] as u32;
    (role::CRUMB..role::CRUMB + (MOST.0 + MOST.1) as u32).contains(&seed)
}

/// A number from 0 to 1 for crumb `k` of a burst seeded `seed`, its `n`th.
fn rand(seed: u32, k: u32, n: u32) -> f32 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(k.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(n.wrapping_mul(0xC2B2_AE35));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65_535.0
}

/// How many beads and chips a burst of `b` throws: more the longer the
/// word and the bigger it bursts; chips by the tier it was sung at (none
/// at no tier) and the confetti it carried.
fn counts(b: &Burst, r: f32) -> (usize, usize) {
    let [x0, _, x1, _] = b.snake.bounds();
    let long = ((x1 - x0) / (2.0 * r)).max(1.0);
    let beads = ((5.0 + 1.5 * long) * (1.0 + 0.6 * b.size)) as usize;
    let tier = b.mix.tier.map_or(0.0, |t| 1.0 + t.index() as f32);
    let chips = (tier * 1.6 + 8.0 * b.mix.confetti) as usize;
    (beads.min(MOST.0), chips.min(MOST.1))
}

/// The crumbs of `b` at `clock` into `out` (its glow into `light`), the
/// stage `unit` pixels a point; none once its burst is over.
pub(super) fn burst(
    out: &mut Vec<Instance>,
    light: &mut Vec<Instance>,
    b: &Burst,
    clock: f64,
    unit: f32,
) {
    let age = (clock - b.start) as f32;
    let life = BURST as f32;
    if !(0.0..life).contains(&age) {
        return;
    }
    let f = age / life;
    let fade = (1.0 - f).powf(1.5);
    let r = b.snake.radius.max(1.0);
    let [x0, _, x1, _] = b.snake.bounds();
    let (beads, chips) = counts(b, r);
    let reach = r * (2.6 + 1.6 * b.size);
    let fall = r * 9.0;
    let tone = |c: [f32; 3]| Color::from_rgb(c[0], c[1], c[2]);
    let pushed = tone(b.pair.pushed);
    let glow = tier_glow(b.mix.tier);
    // Where crumb `k` of `n` is: from its place along the word, flying out
    // its own way, slowing, falling.
    let at = |k: u32, n: usize| {
        let along = (k as f32 + 0.25 + 0.5 * rand(b.seed, k, 0)) / n as f32;
        let x = x0 + (x1 - x0) * along;
        let y = b.snake.y_at(x);
        let ang = std::f32::consts::TAU * rand(b.seed, k, 1);
        let speed = reach * (0.55 + 0.45 * rand(b.seed, k, 2));
        let out = 1.0 - (1.0 - f) * (1.0 - f);
        (
            x + ang.cos() * speed * out * 1.4,
            y + ang.sin() * speed * out + fall * f * f,
        )
    };
    for k in 0..beads as u32 {
        let c = at(k, beads);
        let size = r * (0.22 + 0.16 * rand(b.seed, k, 3)) * (1.0 - 0.35 * f);
        let bead = Clay::new(made::rect(c, (size, size), unit), size / unit, pushed)
            .bead()
            .emit(0.25 + 0.5 * glow)
            .glow(Color {
                a: (0.4 + glow) * fade,
                ..pushed
            })
            .seed(role::CRUMB + k)
            .shade_in(Color::BLACK);
        out.push(made::instance(&bead.piece().faded(fade), unit));
    }
    for k in 0..chips as u32 {
        let c = at(100 + k, chips);
        let chip = (b
            .confetti
            .get(k as usize % b.confetti.len().max(1))
            .copied())
        .unwrap_or(pushed);
        let side = r * (0.2 + 0.1 * rand(b.seed, k, 4));
        let long = if rand(b.seed, k, 5) > 0.5 { 1.5 } else { 1.0 };
        let half = (side * long, side * (2.5 - long));
        let felt = Felt::new(made::rect(c, half, unit), 1.0, chip)
            .height(0.6)
            .seed(role::CRUMB + MOST.0 as u32 + k)
            .shade_in(Color::BLACK);
        out.push(made::instance(&felt.piece().faded(fade), unit));
    }
    if glow > 0.0 {
        let (cx, cy) = ((x0 + x1) / 2.0, b.snake.y_at((x0 + x1) / 2.0));
        let core = rgba(b.pair.pushed, 0.0);
        let halo = rgba(b.pair.pushed, 0.8 * glow * fade);
        light.push(disc((cx, cy), r * (1.0 + f), core, halo, r * 2.2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::shapes::snake::Snake;
    use crate::gui::stage::words::Mix;
    use crate::tiers::Tier;

    fn burst_of(tier: Option<Tier>, confetti: f32) -> Burst {
        let look = crate::themes::dough::built_in("classic");
        Burst {
            start: 1.0,
            snake: Snake::through(&[(100.0, 300.0, 200.0)], (100.0, 300.0), 15.0),
            size: 0.0,
            mix: Mix {
                sparkle: 0.0,
                confetti,
                tier,
            },
            pair: look.default_pair().clone(),
            confetti: vec![Color::WHITE, Color::from_rgb(1.0, 0.5, 0.2)],
            seed: 77,
        }
    }

    /// A burst throws its beads and chips along the word, the same each
    /// time at the same moment, more chips the higher the tier and the
    /// more confetti; nothing before it begins or once it is over.
    #[test]
    fn a_word_bursts_into_beads_and_felt_confetti() {
        let crumbs = |b: &Burst, clock: f64| {
            let (mut out, mut light) = (Vec::new(), Vec::new());
            burst(&mut out, &mut light, b, clock, 1.0);
            (out, light)
        };
        let low = burst_of(Some(Tier::ALL[0]), 0.0);
        let high = burst_of(Some(Tier::TOP), 1.0);
        let (a, _) = crumbs(&low, 1.1);
        let (b, light) = crumbs(&high, 1.1);
        assert!(a.iter().all(is_crumb) && b.iter().all(is_crumb));
        let chips = |v: &[Instance]| {
            v.iter()
                .filter(|i| i.is(super::super::gpu::Shape::Felt))
                .count()
        };
        assert!(chips(&b) > chips(&a) + 4, "{} {}", chips(&a), chips(&b));
        assert!(!light.is_empty(), "a Diva's burst glows");
        assert_eq!(crumbs(&high, 1.1).0, b, "the same at the same moment");
        assert!(crumbs(&high, 0.9).0.is_empty() && crumbs(&high, 1.0 + BURST).0.is_empty());
        // Along the word, flying out from it.
        let xs: Vec<f32> = b.iter().map(|i| i.shape[0]).collect();
        assert!(xs.iter().any(|&x| x < 160.0) && xs.iter().any(|&x| x > 240.0));
    }
}
