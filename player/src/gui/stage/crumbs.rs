//! A word's burst on the stage ([`super::words::Burst`]): as its bubble
//! overfills and tears ([`crate::view::bubbles::Liquid::bursting`]), the
//! word flies apart into beads of its pushed clay and chips of felt (the
//! theme's accent, its tier's colour, its pair's chips), all along it,
//! each its own way, falling and fading over the burst, going by with the
//! lane (the word's line is where it is now). A word sung at a higher
//! tier glows as it bursts and throws more confetti; one held full long
//! bursts the bigger. All of it is
//! worked out afresh each frame from when the burst began, by the
//! singing's clock, each crumb by the word's own number: the same at any
//! frame rate, none left over after a seek back.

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
use crate::view::bubbles::BURST;

/// The most beads and felt chips a burst throws.
pub const MOST: (usize, usize) = (16, 14);

/// Whether `i` is a crumb of a burst (for the tests): a bead or a chip,
/// by its hand's role.
pub fn is_crumb(i: &Instance) -> bool {
    let seed = i.params[3] as u32;
    (role::CRUMB..role::CRUMB + (MOST.0 + MOST.1) as u32).contains(&seed)
}

/// How many beads and chips a burst of `b` throws, its word's line from
/// `x0` to `x1` across, `r` its half width: more the longer the word and
/// the bigger it bursts; chips by the tier it was sung at (none at no
/// tier) and the confetti it carried.
fn counts(b: &Burst, (x0, x1): (f32, f32), r: f32) -> (usize, usize) {
    let long = ((x1 - x0) / (2.0 * r)).max(1.0);
    let beads = ((5.0 + 1.5 * long) * (1.0 + 0.6 * b.size)) as usize;
    let tier = b.mix.tier.map_or(0.0, |t| 1.0 + t.index() as f32);
    let chips = (tier * 1.6 + 8.0 * b.mix.confetti) as usize;
    (beads.min(MOST.0), chips.min(MOST.1))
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

/// The crumbs of `b` at `clock` into `out` (its glow into `light`), its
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
    let fade = (1.0 - f).powf(1.5);
    let r = snake.radius.max(1.0);
    let [x0, _, x1, _] = snake.bounds();
    let (beads, chips) = counts(b, (x0, x1), r);
    let reach = r * (2.6 + 1.6 * b.size);
    let fall = r * 9.0;
    let [pr, pg, pb] = pair.pushed;
    let pushed = Color::from_rgb(pr, pg, pb);
    let glow = tier_glow(b.mix.tier);
    let (colours, n) = confetti(b, pair, theme);
    // Where crumb `k` of `n` is: from its place along the word, flying out
    // its own way, slowing, falling.
    let at = |k: u32, n: usize| {
        let along = (k as f32 + 0.25 + 0.5 * rand(b.seed, k, 0)) / n as f32;
        let x = x0 + (x1 - x0) * along;
        let y = snake.y_at(x);
        let ang = std::f32::consts::TAU * rand(b.seed, k, 1);
        let speed = reach * (0.55 + 0.45 * rand(b.seed, k, 2));
        let flown = 1.0 - (1.0 - f) * (1.0 - f);
        (
            x + ang.cos() * speed * flown * 1.4,
            y + ang.sin() * speed * flown + fall * f * f,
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
        let chip = colours[k as usize % n];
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
        let (cx, cy) = ((x0 + x1) / 2.0, snake.y_at((x0 + x1) / 2.0));
        let core = rgba(pair.pushed, 0.0);
        let halo = rgba(pair.pushed, 0.8 * glow * fade);
        light.push(disc((cx, cy), r * (1.0 + f), core, halo, r * 2.2));
    }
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

    /// A burst throws its beads and chips along the word, the same each
    /// time at the same moment, more chips the higher the tier and the
    /// more confetti, more beads the longer the word was held full;
    /// nothing before it begins or once it is over.
    #[test]
    fn a_word_bursts_into_beads_and_felt_confetti() {
        let snake = Snake::through(&[(100.0, 300.0, 200.0)], (100.0, 300.0), 15.0);
        let pair = crate::themes::dough::built_in("classic").default_pair();
        let crumbs = |b: &Burst, clock: f64| {
            let (mut out, mut light) = (Vec::new(), Vec::new());
            let made = (&snake, pair, &crate::theme::CLASSIC);
            burst((&mut out, &mut light), b, made, (clock, 1.0));
            (out, light)
        };
        let low = burst_of(Some(Tier::ALL[0]), 0.0);
        let high = burst_of(Some(Tier::TOP), 1.0);
        let (a, _) = crumbs(&low, 1.1);
        let (b, light) = crumbs(&high, 1.1);
        assert!(a.iter().all(is_crumb) && b.iter().all(is_crumb));
        let chips = |v: &[Instance]| {
            (v.iter())
                .filter(|i| i.is(super::super::gpu::Shape::Felt))
                .count()
        };
        assert!(chips(&b) > chips(&a) + 4, "{} {}", chips(&a), chips(&b));
        // Held full long, it bursts the bigger: more beads, flying further.
        let held = Burst {
            size: 1.0,
            ..burst_of(Some(Tier::ALL[0]), 0.0)
        };
        let (big, _) = crumbs(&held, 1.1);
        let beads = |v: &[Instance]| v.len() - chips(v);
        assert!(beads(&big) > beads(&a), "{} {}", beads(&a), beads(&big));
        assert!(!light.is_empty(), "a Diva's burst glows");
        assert_eq!(crumbs(&high, 1.1).0, b, "the same at the same moment");
        assert!(crumbs(&high, 0.9).0.is_empty() && crumbs(&high, 1.0 + BURST).0.is_empty());
        // Along the word, flying out from it.
        let xs: Vec<f32> = b.iter().map(|i| i.shape[0]).collect();
        assert!(xs.iter().any(|&x| x < 160.0) && xs.iter().any(|&x| x > 240.0));
    }
}
