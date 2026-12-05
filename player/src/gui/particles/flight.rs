//! The closed-form motions things thrown share, the processor's and the
//! stage's alike ([`super::super::fx::jackpot`]'s coins, the stage's
//! crumbs bursting off a word): a throw slowed by drag ([`dragged`]), and
//! a fall under gravity that bounces once off a floor and settles on it
//! ([`fall`]). Each is worked out from the time since the throw alone: the
//! same at any frame rate, nothing kept.

/// How far something thrown at 1 (a unit a second) has gone `t` seconds
/// on, slowed by drag `k` (a share of its speed a second): `(1 - e^-kt) / k`,
/// reaching `1 / k` at most.
pub fn dragged(k: f32, t: f32) -> f32 {
    (1.0 - (-k * t).exp()) / k
}

/// Where something is down a fall ([`fall`]): how far down, and whether
/// (and how) it has landed on its floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    /// How far down it is.
    pub y: f32,
    /// Its landing, once it has first hit its floor.
    pub landed: Option<Landing>,
}

/// A landing on a fall's floor: how long ago it first hit it, and how
/// fast it was falling then.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    /// Seconds since it first hit.
    pub since: f32,
    /// How fast it was falling as it hit (down, a unit a second).
    pub speed: f32,
}

/// Something thrown from `y0` at `vy` (down, a unit a second) `t` seconds
/// on under gravity `g`, falling onto `floor` (below `y0`, if any): it
/// bounces once, keeping `bounce` of its speed, and settles on it.
pub fn fall(y0: f32, vy: f32, g: f32, floor: Option<f32>, bounce: f32, t: f32) -> Fall {
    let y = y0 + vy * t + 0.5 * g * t * t;
    let Some(floor) = floor.filter(|&f| y >= f) else {
        return Fall { y, landed: None };
    };
    debug_assert!(floor > y0, "a floor below the throw");
    // When it hits: the later root of y0 + vy t + g t²/2 = floor.
    let hit = (-vy + (vy * vy + 2.0 * g * (floor - y0)).max(0.0).sqrt()) / g;
    let speed = vy + g * hit;
    let since = t - hit;
    let up = floor - bounce * speed * since + 0.5 * g * since * since;
    Fall {
        y: up.min(floor),
        landed: Some(Landing { since, speed }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drag: as far as thrown without it at first, never past `1 / k`.
    #[test]
    fn a_throw_slows_to_its_reach() {
        assert!((dragged(6.0, 0.001) - 0.001).abs() < 1e-5);
        assert!(dragged(6.0, 10.0) <= 1.0 / 6.0 && dragged(6.0, 10.0) > 0.166);
        assert!(dragged(6.0, 0.2) < dragged(6.0, 0.3));
    }

    /// A bounce off the floor: down to it, back up a little, onto it again
    /// and still; how fast it landed, and when.
    #[test]
    fn a_fall_bounces_once_and_settles() {
        let (g, floor) = (4000.0, 100.0);
        let falls: Vec<Fall> = (0..60)
            .map(|k| fall(0.0, -100.0, g, Some(floor), 0.38, k as f32 * 0.01))
            .collect();
        assert!(falls.iter().all(|f| f.y <= floor + 1e-3));
        let first = falls.iter().position(|f| f.landed.is_some()).unwrap();
        let landing = falls[first].landed.unwrap();
        assert!(landing.since < 0.01 && (landing.speed - 900.0).abs() < 1.0);
        assert!(falls[first..].iter().any(|f| f.y < floor - 2.0), "bounced");
        assert_eq!(falls[59].y, floor, "settled");
        // No floor: a plain arc.
        assert_eq!(fall(0.0, -100.0, g, None, 0.38, 0.5).landed, None);
    }
}
