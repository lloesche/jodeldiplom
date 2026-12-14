//! Where on the lane each moment of a song lies ([`LaneMap`]): the lane
//! runs at its usual speed wherever the words' pills fit so, and as fast
//! as a dense stretch needs through it, ramping up before it and down
//! after it over [`RAMP`]. A point of the lane at `t` seconds into the song
//! lies at the integral of the speed up to `t`; built once with the song's
//! words' layout, it never changes as the song plays or seeks, so nothing
//! laid on the lane ever moves on it: only the lane goes by the playhead
//! faster or slower.

use std::sync::Arc;

/// How long the lane takes to speed up into a dense stretch, and to slow
/// down after it (seconds): over before the stretch starts and begun only
/// once it ends, so the speed it needs holds all through it.
pub const RAMP: f64 = 0.3;
/// The shortest a word's sung time counts as (seconds), where a share of
/// it is taken.
const SHORTEST: f64 = 1e-3;

/// A corner of the speed: at `t` the lane runs `v` pixels a second, and
/// the point of it there lies `x` across (pixels from the song's start at
/// the usual speed's reckoning). Between two the speed runs straight from
/// one to the other.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Knot {
    t: f64,
    v: f64,
    x: f64,
}

/// A song's time-to-lane map: its usual speed (pixels a second) and the
/// corners of its speed where it runs faster (none: the usual speed all
/// through, reckoned exactly as a lane at one speed is).
#[derive(Clone, Debug, PartialEq)]
pub struct LaneMap {
    base: f32,
    knots: Option<Arc<[Knot]>>,
}

impl LaneMap {
    /// At `base` pixels a second all through.
    pub fn steady(base: f32) -> LaneMap {
        LaneMap { base, knots: None }
    }

    /// At `base` pixels a second but through each of `stretches` (from,
    /// to, the least speed it needs), at least that, the speed ramping up
    /// to it over the [`RAMP`] before and down over the one after: the
    /// highest of each stretch's ramps and the usual speed, everywhere.
    pub fn new(base: f32, stretches: &[(f64, f64, f64)]) -> LaneMap {
        let b = f64::from(base);
        let mut fast: Vec<(f64, f64, f64)> = (stretches.iter())
            .filter(|s| s.2 > b && s.1 > s.0)
            .copied()
            .collect();
        if fast.is_empty() {
            return LaneMap::steady(base);
        }
        fast.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut corners: Vec<f64> = (fast.iter())
            .flat_map(|&(from, to, _)| [from - RAMP, from, to, to + RAMP])
            .collect();
        corners.sort_by(f64::total_cmp);
        corners.dedup();
        let mut knots: Vec<Knot> = Vec::with_capacity(corners.len() * 2);
        let mut lo = 0;
        for w in corners.windows(2) {
            let (p, q) = (w[0], w[1]);
            if q <= p {
                continue;
            }
            while lo < fast.len() && fast[lo].1 + RAMP <= p {
                lo += 1;
            }
            // Each stretch's speed over (p, q) is a straight line there
            // (the corners are all among the breaks): at p and its slope.
            let mut lines = vec![(b, 0.0)];
            for &s in fast[lo..].iter().take_while(|s| s.0 - RAMP < q) {
                if s.1 + RAMP > p {
                    let (at_p, at_q) = (ramped(s, b, p), ramped(s, b, q));
                    lines.push((at_p, (at_q - at_p) / (q - p)));
                }
            }
            envelope(&lines, (p, q), &mut knots);
        }
        // The point of the lane at each corner.
        let mut x = b * knots[0].t;
        for k in 0..knots.len() {
            if k > 0 {
                let (a, n) = (knots[k - 1], knots[k]);
                x += (a.v + n.v) / 2.0 * (n.t - a.t);
            }
            knots[k].x = x;
        }
        LaneMap {
            base,
            knots: Some(knots.into()),
        }
    }

    /// The usual speed (pixels a second).
    pub fn base(&self) -> f32 {
        self.base
    }

    /// The same map `k` times as wide: every speed and every point of the
    /// lane `k` times as far (a zoom; 1: itself, exactly).
    pub fn scaled(&self, k: f32) -> LaneMap {
        if k == 1.0 {
            return self.clone();
        }
        let kf = f64::from(k);
        LaneMap {
            base: self.base * k,
            knots: (self.knots.as_deref()).map(|knots| {
                (knots.iter())
                    .map(|n| Knot {
                        t: n.t,
                        v: n.v * kf,
                        x: n.x * kf,
                    })
                    .collect()
            }),
        }
    }

    /// Whether it runs at its usual speed all through.
    pub fn is_steady(&self) -> bool {
        self.knots.is_none()
    }

    /// Its speed's corners, if it ever runs faster: time, speed.
    fn corners(&self) -> Option<&[Knot]> {
        self.knots.as_deref()
    }

    /// Where the lane's point at `t` lies (pixels from where the usual
    /// speed has the song's start).
    pub fn at(&self, t: f64) -> f64 {
        let b = f64::from(self.base);
        let Some(k) = self.corners() else {
            return b * t;
        };
        let i = k.partition_point(|n| n.t <= t);
        if i == 0 {
            return k[0].x + b * (t - k[0].t);
        }
        let a = k[i - 1];
        let Some(n) = k.get(i) else {
            return a.x + b * (t - a.t);
        };
        let dt = t - a.t;
        let slope = (n.v - a.v) / (n.t - a.t);
        a.x + a.v * dt + 0.5 * slope * dt * dt
    }

    /// When the lane's point lying at `x` is (seconds into the song): the
    /// inverse of [`LaneMap::at`].
    pub fn time(&self, x: f64) -> f64 {
        let b = f64::from(self.base);
        let Some(k) = self.corners() else {
            return x / b;
        };
        let i = k.partition_point(|n| n.x <= x);
        if i == 0 {
            return k[0].t + (x - k[0].x) / b;
        }
        let a = k[i - 1];
        let Some(n) = k.get(i) else {
            return a.t + (x - a.x) / b;
        };
        let d = x - a.x;
        let slope = (n.v - a.v) / (n.t - a.t);
        // The root of a.v * dt + slope * dt² / 2 = d that lies on the
        // segment, in the form that never divides by the slope.
        let root = (a.v * a.v + 2.0 * slope * d).max(0.0).sqrt();
        a.t + 2.0 * d / (a.v + root).max(f64::MIN_POSITIVE)
    }

    /// Its speed at `t` (pixels a second).
    pub fn speed(&self, t: f64) -> f32 {
        let Some(k) = self.corners() else {
            return self.base;
        };
        let i = k.partition_point(|n| n.t <= t);
        let (Some(a), Some(n)) = (i.checked_sub(1).map(|j| k[j]), k.get(i)) else {
            return self.base;
        };
        (a.v + (n.v - a.v) * (t - a.t) / (n.t - a.t)) as f32
    }

    /// The pixels from the lane's point at `t0` to its point at `t1`.
    pub fn span(&self, t0: f64, t1: f64) -> f32 {
        if self.knots.is_none() {
            return ((t1 - t0) as f32) * self.base;
        }
        (self.at(t1) - self.at(t0)) as f32
    }

    /// The pixels the lane runs over the `secs` after `t` (before it, if
    /// less than none).
    pub fn ahead(&self, t: f64, secs: f64) -> f32 {
        if self.knots.is_none() {
            return self.base * secs as f32;
        }
        (self.at(t + secs) - self.at(t)) as f32
    }

    /// How long before `t` the lane's point `px` back from `t`'s was there
    /// (seconds; after it, less than none, for `px` less than none).
    pub fn took(&self, t: f64, px: f32) -> f64 {
        if self.knots.is_none() {
            return f64::from(px / self.base);
        }
        t - self.time(self.at(t) - f64::from(px))
    }

    /// How much of `(t0, t1)` is gone at `t` on the lane (0 to 1 inside
    /// it): its share of the pixels between them.
    pub fn share(&self, (t0, t1): (f64, f64), t: f64) -> f32 {
        if self.knots.is_none() {
            return ((t - t0) / (t1 - t0).max(SHORTEST)) as f32;
        }
        let whole = self.at(t1.max(t0 + SHORTEST)) - self.at(t0);
        ((self.at(t) - self.at(t0)) / whole) as f32
    }

    /// Its mean speed over the `secs` up to `t` (at `t`, over none).
    pub fn mean(&self, t: f64, secs: f64) -> f32 {
        if self.knots.is_none() {
            return self.base;
        }
        if secs <= SHORTEST {
            return self.speed(t);
        }
        ((self.at(t) - self.at(t - secs)) / secs) as f32
    }
}

/// A song's lane map read as time on a grid (the window's lanes': the
/// waveform's, Inspect's rows'): its lane seconds, how far along the lane a
/// moment lies in seconds at its usual speed, the way the lane runs
/// ([`Warp::on`]: on a lane running right to left, less than none and
/// falling as the song goes on), so a grid even in them, left to right,
/// stretches where the lane runs faster and runs the way it does. None for
/// a map at one speed all through, left to right: a grid's seconds are the
/// song's own.
#[derive(Clone, Debug, PartialEq)]
pub struct Warp {
    map: LaneMap,
    dir: f32,
}

impl Warp {
    /// `map` read as a grid's time on a lane running `dir` (1: left to
    /// right; -1: right to left); none at one speed, left to right.
    pub fn of(map: &LaneMap, dir: f32) -> Option<Warp> {
        (!map.is_steady() || dir < 0.0).then(|| Warp {
            map: map.clone(),
            dir,
        })
    }

    /// The lane seconds of `t` (seconds into the song).
    pub fn on(&self, t: f64) -> f64 {
        let along = match self.map.is_steady() {
            true => t,
            false => self.map.at(t) / f64::from(self.map.base),
        };
        f64::from(self.dir) * along
    }

    /// The time (seconds into the song) at lane seconds `u`: the inverse of
    /// [`Warp::on`].
    pub fn back(&self, u: f64) -> f64 {
        let along = f64::from(self.dir) * u;
        match self.map.is_steady() {
            true => along,
            false => self.map.time(along * f64::from(self.map.base)),
        }
    }

    /// Whether later is further right on it.
    pub fn forward(&self) -> bool {
        self.dir > 0.0
    }
}
/// Stretch `(from, to, speed)`'s ramps at `t` over the usual speed `b`:
/// `speed` through it, straight down to `b` over the [`RAMP`] either
/// side, `b` further off.
fn ramped((from, to, v): (f64, f64, f64), b: f64, t: f64) -> f64 {
    let up = (t - (from - RAMP)) / RAMP;
    let down = ((to + RAMP) - t) / RAMP;
    b + (v - b) * up.min(down).clamp(0.0, 1.0)
}

/// The highest of `lines` (each its value at `p` and its slope) over
/// `(p, q)`, its corners onto `knots` (none twice).
fn envelope(lines: &[(f64, f64)], (p, q): (f64, f64), knots: &mut Vec<Knot>) {
    let value = |l: (f64, f64), t: f64| l.0 + l.1 * (t - p);
    let mut push = |t: f64, v: f64| {
        if knots.last().is_some_and(|k| k.t >= t) {
            return;
        }
        knots.push(Knot { t, v, x: 0.0 });
    };
    // The highest at p, the steepest of those.
    let mut cur = lines[0];
    for &l in &lines[1..] {
        if l.0 > cur.0 || (l.0 == cur.0 && l.1 > cur.1) {
            cur = l;
        }
    }
    let mut t = p;
    push(t, value(cur, t));
    loop {
        // The first steeper line to cross it.
        let mut next: Option<(f64, (f64, f64))> = None;
        for &l in lines.iter().filter(|l| l.1 > cur.1) {
            let at = t + (value(cur, t) - value(l, t)) / (l.1 - cur.1);
            if at > t && at < q && next.is_none_or(|(n, _)| at < n) {
                next = Some((at, l));
            }
        }
        let Some((at, l)) = next else {
            break;
        };
        t = at;
        cur = l;
        push(t, value(cur, t));
    }
    push(q, value(cur, q));
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: f32 = 300.0;

    /// The speed at `t`, worked out from the map's own integral.
    fn slope(m: &LaneMap, t: f64) -> f64 {
        let h = 1e-5;
        (m.at(t + h) - m.at(t - h)) / (2.0 * h)
    }

    /// With nothing to speed up for, the lane is a lane at one speed,
    /// reckoned exactly so.
    #[test]
    fn a_map_with_nothing_dense_is_the_usual_speed_exactly() {
        let m = LaneMap::new(BASE, &[(1.0, 2.0, 200.0)]);
        assert_eq!(m, LaneMap::steady(BASE));
        for t in [0.0, 0.37, 12.5, 199.0] {
            assert_eq!(m.span(10.0, t), ((t - 10.0) as f32) * BASE);
            assert_eq!(m.speed(t), BASE);
        }
        assert_eq!(m.took(3.0, 150.0), f64::from(150.0 / BASE));
    }

    /// Through a dense stretch the lane runs at the speed it needs, the
    /// ramps over [`RAMP`] before and after it, the speed continuous; the
    /// usual speed further off; the map its own inverse.
    #[test]
    fn the_speed_ramps_up_before_a_stretch_and_down_after() {
        let (from, to, v) = (10.0, 10.5, 900.0);
        let m = LaneMap::new(BASE, &[(from, to, v)]);
        let b = f64::from(BASE);
        for k in 0..=100 {
            let t = from + (to - from) * f64::from(k) / 100.0;
            assert!((slope(&m, t) - v).abs() < 1e-3 * v, "{t}");
        }
        for t in [0.0, from - RAMP - 0.01, to + RAMP + 0.01, 30.0] {
            assert!((slope(&m, t) - b).abs() < 1e-3 * b, "{t}");
        }
        assert!((slope(&m, from - RAMP / 2.0) - (b + v) / 2.0).abs() < 1.0);
        assert!((slope(&m, to + RAMP / 2.0) - (b + v) / 2.0).abs() < 1.0);
        let mut last = f64::from(m.speed(0.0));
        for k in 0..20_000 {
            let s = f64::from(m.speed(f64::from(k) * 1e-3));
            assert!((s - last).abs() < v * 1e-3 / RAMP * 1.01 + 1e-6, "{k}");
            last = s;
        }
        // Before any stretch it is where the usual speed has it.
        assert!((m.at(3.0) - 3.0 * b).abs() < 1e-9);
        for t in [-1.0, 9.8, 10.2, 10.7, 20.0] {
            assert!((m.time(m.at(t)) - t).abs() < 1e-9, "{t}");
            let px = 40.0;
            assert!((m.span(t - m.took(t, px), t) - px).abs() < 1e-3);
        }
    }

    /// Zoomed, every point of the lane lies `k` times as far and the map
    /// is still its own inverse; at 1, the map itself. A warp's lane
    /// seconds are the same at any zoom and come back to the song's time.
    #[test]
    fn a_zoomed_map_is_the_map_k_times_as_wide() {
        let m = LaneMap::new(BASE, &[(10.0, 10.5, 900.0)]);
        assert_eq!(m.scaled(1.0), m);
        let z = m.scaled(2.0);
        for t in [-1.0, 3.0, 9.8, 10.2, 10.7, 20.0] {
            assert!((z.at(t) - 2.0 * m.at(t)).abs() < 1e-9, "{t}");
            assert!((z.time(z.at(t)) - t).abs() < 1e-9, "{t}");
            let (w, wz) = (Warp::of(&m, 1.0).unwrap(), Warp::of(&z, 1.0).unwrap());
            assert!((w.on(t) - wz.on(t)).abs() < 1e-9, "{t}");
            assert!((w.back(w.on(t)) - t).abs() < 1e-9, "{t}");
        }
        assert_eq!(Warp::of(&LaneMap::steady(BASE), 1.0), None);
        let back = Warp::of(&m, -1.0).unwrap();
        assert!((back.on(12.0) + Warp::of(&m, 1.0).unwrap().on(12.0)).abs() < 1e-12);
        assert!((back.back(back.on(10.3)) - 10.3).abs() < 1e-9 && !back.forward());
    }

    /// However dense, the lane runs as fast as it needs: no cap.
    #[test]
    fn a_very_dense_stretch_gets_all_the_speed_it_needs() {
        let v = 1e6;
        let m = LaneMap::new(BASE, &[(5.0, 5.001, v), (5.001, 5.3, 2000.0)]);
        assert!(f64::from(m.span(5.0, 5.001)) >= v * 0.001 * 0.999);
        assert!(f64::from(m.span(5.001, 5.3)) >= 2000.0 * 0.299 * 0.999);
        assert!(m.speed(5.0005) >= v as f32 * 0.999);
    }
}
