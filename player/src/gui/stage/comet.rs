//! The singer's bead's trail: beads of clay shrinking back along the path
//! the singer took (its places as the lane carries them away), so it
//! curves as the voice went, with stardust sprinkled along it (sparks
//! thrown off the singer slowly, [`DUST`] a second, carried away with the
//! lane).

use std::collections::VecDeque;

use iced::Color;

use super::shapes::made::{self, role};
use super::{Instance, Lane};

/// How long a trail it has: the singer's places this far back.
const LONG: f64 = 0.4;
/// How many beads trail the singer.
const BEADS: usize = 9;
/// Stardust off the arrow a second.
pub const DUST: f32 = 90.0;

/// The arrow's places lately: when (the song's time on the lane) and how
/// far down.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Comet {
    path: VecDeque<(f64, f32)>,
}

impl Comet {
    /// The arrow at `at` (when, how far down; none: not shown, the tail
    /// gone).
    pub fn step(&mut self, at: Option<(f64, f32)>) {
        let Some((now, y)) = at else {
            self.path.clear();
            return;
        };
        // A jump back (a seek): a tail afresh.
        if self.path.back().is_some_and(|&(t, _)| t > now) {
            self.path.clear();
        }
        self.path.push_back((now, y));
        while self.path.front().is_some_and(|&(t, _)| now - t > LONG) {
            self.path.pop_front();
        }
    }

    /// Where it was down at `t` (the song's time), between its places;
    /// none before its first.
    fn y_at(&self, t: f64) -> Option<f32> {
        let i = self.path.partition_point(|&(at, _)| at < t);
        let b = *self.path.get(i)?;
        let Some(&a) = i.checked_sub(1).and_then(|k| self.path.get(k)) else {
            return (b.0 - t < 1e-9).then_some(b.1);
        };
        let f = ((t - a.0) / (b.0 - a.0).max(1e-9)) as f32;
        Some(a.1 + (b.1 - a.1) * f)
    }

    /// The trail into `out` on `lane`: [`BEADS`] beads of `color`'s clay
    /// (a little lighter) back along its path, evenly in time, smaller and
    /// fainter the further back, for pills `p` high, as much as the singer
    /// shows (`shown`), at `unit` pixels a point.
    pub fn draw(
        &self,
        out: &mut Vec<Instance>,
        lane: &Lane,
        (color, p): (Color, f32),
        (shown, unit): (f32, f32),
    ) {
        let Some(&(now, _)) = self.path.back() else {
            return;
        };
        let tone = crate::gui::style::mix(color, Color::WHITE, 0.25);
        for i in 1..=BEADS {
            let back = LONG * i as f64 / (BEADS + 1) as f64;
            let Some(y) = self.y_at(now - back) else {
                break;
            };
            let left = 1.0 - (back / LONG) as f32;
            let r = p * 0.15 * left.powf(0.6);
            let bead = made::clay_at((lane.x(now - back), y), (r, r), tone, unit)
                .bead()
                .height(0.4)
                .emit(0.6)
                .seed(role::TRAIL)
                .salt(i as u32);
            out.push(made::instance(
                &bead.piece().faded(shown * left.sqrt()),
                unit,
            ));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The tail keeps the arrow's last places, no older than its length,
    /// and starts afresh after a jump back or when the arrow goes.
    #[test]
    fn the_tail_follows_the_arrow_back_its_length() {
        let mut c = Comet::default();
        for k in 0..60 {
            c.step(Some((f64::from(k) / 60.0, k as f32)));
        }
        let first = c.path.front().unwrap().0;
        assert!((59.0 / 60.0 - first) <= LONG + 1e-9, "{first}");
        assert_eq!(c.path.back(), Some(&(59.0 / 60.0, 59.0)));
        c.step(Some((0.2, 1.0)));
        assert_eq!(c.path.len(), 1);
        c.step(None);
        assert!(c.path.is_empty());
    }
}
