//! What comes down while the singing is at the top, as the theme has it
//! ([`crate::theme::Theme::flight`]): angels, ghosts ([`super::angels`]) or
//! disco balls ([`super::disco`]), one burst a flight ([`flight`], its kind
//! and glow the theme's [`Flight`]'s). A flight comes as soon as the
//! singing is to be at the top (its glow's aim, not yet its eased
//! strength), then one every [`EVERY`]; sought back before the last, the
//! next comes at once.

use super::{At, Layer, Live, Out, Slot, Spec};
use crate::gui::particles::Spray;
use crate::theme::Flight;

/// How often a new flight comes while the singing is at the top, seconds.
const EVERY: f32 = 2.2;

/// A flight every while at the top.
pub const SPEC: Spec = Spec {
    name: "flight",
    ident: "flight",
    at: &[Layer::Sky],
    draw,
    ..Spec::NONE
};

fn draw(at: &At, live: &Live, slot: &mut Slot, out: &mut Out) {
    let &At::Sky { area: (_, _, w, h) } = at else {
        return;
    };
    let clock = live.clock as f32;
    if live.aim > 0.0 && clock - slot.last >= EVERY {
        slot.last = clock;
        let seed = (live.clock * 1000.0) as u32 ^ 0x5EED;
        let size = h * 0.12 * live.listed;
        let s = flight(live.theme.flight, (w, h * 0.75), size, live.clock, seed);
        out.sprays.push(s);
    }
}

/// A flight of `what` over a screen `width` × `height` from `clock` (the
/// singing's time), scattered by `seed`, each of it `size` tall: in from
/// above the screen's top, across the middle nine tenths of it.
pub fn flight(
    what: Flight,
    (width, height): (f32, f32),
    size: f32,
    clock: f64,
    seed: u32,
) -> Spray {
    Spray {
        at: (width / 2.0, -size),
        half: (width * 0.45, height),
        start: clock as f32,
        drift: 0.0,
        size,
        seed,
        rgb: what.glow(),
        kind: what.kind(),
        dress: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{Board, Fx, Music};
    use crate::gui::particles::Kind;
    use crate::gui::shine::Glow;
    use crate::gui::streak::Step;
    use crate::tiers::Tier;

    /// At the top a flight comes at once, then one every while (none in
    /// between); below it none; sought back, the next at once. In Classic
    /// it is disco balls, in Halloween ghosts.
    #[test]
    fn a_flight_comes_every_while_at_the_top_and_at_once_after_a_seek() {
        let mut board = Board::default();
        let top = Step {
            tier: Some(Tier::TOP),
            glow: Glow {
                level: 1.0,
                from: 1.0,
                since: 0.0,
            },
            ..Step::default()
        };
        let below = Step {
            tier: Some(Tier::ALL[0]),
            glow: Glow {
                level: Tier::ALL[0].spec().glow,
                from: 0.0,
                since: 0.0,
            },
            ..Step::default()
        };
        let mut flights = |theme, step: &Step, clock: f64| {
            let frame = board.frame(theme, step, &Music::NEUTRAL, clock);
            let mut sprays = Vec::new();
            let sky = At::Sky {
                area: (0.0, 0.0, 1600.0, 900.0),
            };
            let mut out = crate::gui::fx::Out {
                shapes: &mut Vec::new(),
                sprays: &mut sprays,
                letters: &mut Vec::new(),
                shake: &mut [0.0; 2],
            };
            board.draw(&sky, &frame, &mut out);
            sprays.iter().map(|s| s.kind).collect::<Vec<Kind>>()
        };
        let classic = &crate::theme::CLASSIC;
        assert!(flights(classic, &below, 3.0).is_empty(), "below the top");
        assert_eq!(flights(classic, &top, 3.0), [Kind::DiscoBalls], "at once");
        assert!(flights(classic, &top, 4.0).is_empty());
        let next = 3.0 + f64::from(EVERY) + 0.05;
        let halloween = &crate::theme::HALLOWEEN;
        assert_eq!(flights(halloween, &top, next), [Kind::Ghosts]);
        assert!(flights(classic, &top, 6.0).is_empty());
        assert_eq!(flights(classic, &top, 2.0).len(), 1, "sought back: at once");
        assert!(Fx::Flight.spec().at.contains(&Layer::Sky));
    }

    /// Each flight is its burst in its glow.
    #[test]
    fn each_flight_comes_down_as_its_own_burst() {
        for (what, kind) in [
            (Flight::Angels, Kind::Angels),
            (Flight::Ghosts, Kind::Ghosts),
            (Flight::DiscoBalls, Kind::DiscoBalls),
        ] {
            let s = flight(what, (1600.0, 675.0), 90.0, 10.0, 7);
            assert_eq!((s.kind, s.rgb), (kind, what.glow()));
            assert_eq!(s.at, (800.0, -90.0));
        }
    }
}
