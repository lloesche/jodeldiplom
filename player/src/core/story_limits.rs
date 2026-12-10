//! How far the Story tab's camera may move from the picture's own before
//! the scene's Gaussians look bad ([`Limits`]): each way of each of its
//! moves on its own (its turn and tip, its move across and up or down, its
//! move in and out), found by stepping the camera further that way until
//! the frame's bad share rises past [`THRESHOLD`] over the picture's own
//! camera's ([`sweep`]). What makes a frame bad is measured by the
//! Gaussians' stage on the GPU (`crate::gui::backdrop::splats::quality`);
//! here is only the stepping, so it is the same for any measure. The
//! limits hold at one zoom: every move but the move in is stepped from the
//! camera moved in as far as asked ([`Limits::dolly`]), the move in from
//! the picture's own. [`LEAST`] and [`MOST`] only bound the search.

use super::story_tab::Orbit;

/// How much more of the frame may be bad than at the picture's own
/// camera, a weighted share of it, before the camera has gone too far.
pub const THRESHOLD: f32 = 0.1;
/// The steps each way is first looked at in, out to its most.
pub const STEPS: u32 = 8;
/// How many times the step that went too far is halved after.
pub const HALVINGS: u32 = 4;

/// The camera's moves, in [`Orbit`]'s units: its turn and tip (degrees),
/// across and up or down (shares of the picture the scene moves on
/// screen), in (a share of the way to the middle depth).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// The turn about the middle depth (`yaw`, to the right while
    /// positive).
    Turn,
    /// The tip about the middle depth (`pitch`, from above while
    /// positive).
    Tip,
    /// Across (`pan[0]`).
    Across,
    /// Up or down (`pan[1]`, up while positive as the owner reads it).
    Upright,
    /// In (`dolly`, out while negative).
    In,
}

impl Axis {
    /// Every move, in [`Limits`]' order.
    pub const ALL: [Axis; 5] = [Axis::Turn, Axis::Tip, Axis::Across, Axis::Upright, Axis::In];

    /// Its value in `o`.
    pub fn of(self, o: &Orbit) -> f32 {
        match self {
            Axis::Turn => o.yaw,
            Axis::Tip => o.pitch,
            Axis::Across => o.pan[0],
            Axis::Upright => o.pan[1],
            Axis::In => o.dolly,
        }
    }

    /// `o` with its value `v`.
    pub fn set(self, mut o: Orbit, v: f32) -> Orbit {
        match self {
            Axis::Turn => o.yaw = v,
            Axis::Tip => o.pitch = v,
            Axis::Across => o.pan[0] = v,
            Axis::Upright => o.pan[1] = v,
            Axis::In => o.dolly = v,
        }
        o
    }

    /// Its place in [`Limits`].
    fn at(self) -> usize {
        self as usize
    }
}

/// The least of each move looked at ([`Axis::ALL`]'s order): the turn
/// −20° (−4 of the game's widest), the tip as much, across and down a
/// quarter of the picture, out half the way. Only the search's bounds: the
/// measure decides.
pub const LEAST: [f32; 5] = [-20.0, -20.0, -0.25, -0.25, -0.5];
/// The most of each move looked at (see [`LEAST`]).
pub const MOST: [f32; 5] = [20.0, 20.0, 0.25, 0.25, 0.5];

/// How far each move may go each way ([`Axis::ALL`]'s order, [`Orbit`]'s
/// units), the move in they hold at, and the frame's bad share at the
/// picture's own camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// The least of each (0 or below).
    pub least: [f32; 5],
    /// The most of each (0 or above).
    pub most: [f32; 5],
    /// The move in every move but the move in was stepped from.
    pub dolly: f32,
    /// The bad share at rest.
    pub rest: f32,
    /// The bad share moved in by [`Limits::dolly`] alone (at rest's
    /// where not moved in): what the other moves rise over.
    pub from: f32,
}

impl Limits {
    /// The least and most of `axis`.
    pub fn of(&self, axis: Axis) -> (f32, f32) {
        (self.least[axis.at()], self.most[axis.at()])
    }

    /// `o` with each of its moves held within its least and most.
    pub fn clamp(&self, o: Orbit) -> Orbit {
        Axis::ALL.into_iter().fold(o, |o, a| {
            let (lo, hi) = self.of(a);
            a.set(o, a.of(&o).clamp(lo, hi))
        })
    }

    /// Whether `o`'s `axis` is at its least or most (a hundredth of a
    /// step in), off the picture's own.
    pub fn held(&self, o: &Orbit, axis: Axis) -> bool {
        let (lo, hi) = self.of(axis);
        let v = axis.of(o);
        let near = |b: f32| b != 0.0 && (v - b).abs() <= 1e-4 * b.abs().max(1.0);
        near(lo) || near(hi)
    }
}

/// The limits at the move in `dolly` of a camera whose frame's bad share
/// `score` tells for each camera: from the picture's own (moved in by
/// `dolly`, but for the move in), each move each way on its own stepped
/// out in [`STEPS`] to its bound ([`LEAST`], [`MOST`]) until the share
/// rises more than [`THRESHOLD`] over the camera it was stepped from (the
/// move in's over the picture's own camera; the others' over it moved in
/// by `dolly`: zoomed out to where the frame's edges break, they still
/// move as far as they make it no worse); the step that did, halved
/// [`HALVINGS`] times between it and the last that did not. A way never
/// too far is its bound.
pub fn sweep(score: &mut dyn FnMut(Orbit) -> f32, dolly: f32) -> Limits {
    let rest = score(Orbit::default());
    let moved = Orbit {
        dolly,
        ..Orbit::default()
    };
    let from = if dolly == 0.0 { rest } else { score(moved) };
    let mut limits = Limits {
        least: [0.0; 5],
        most: [0.0; 5],
        dolly,
        rest,
        from,
    };
    for axis in Axis::ALL {
        for (end, out) in [
            (LEAST[axis.at()], &mut limits.least),
            (MOST[axis.at()], &mut limits.most),
        ] {
            let (base, over) = match axis {
                Axis::In => (Orbit::default(), rest),
                _ => (moved, from),
            };
            let mut bad = |v: f32| score(axis.set(base, v)) - over > THRESHOLD;
            let (mut good, mut over) = (0.0f32, None);
            for k in 1..=STEPS {
                let v = end * k as f32 / STEPS as f32;
                if bad(v) {
                    over = Some(v);
                    break;
                }
                good = v;
            }
            if let Some(mut over) = over {
                for _ in 0..HALVINGS {
                    let mid = 0.5 * (good + over);
                    if bad(mid) {
                        over = mid;
                    } else {
                        good = mid;
                    }
                }
            }
            out[axis.at()] = good;
        }
    }
    limits
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scene whose frame grows bad as fast as `worse` with any move
    /// (each move against its most), and a little bad at rest.
    fn scene(worse: f32) -> impl FnMut(Orbit) -> f32 {
        move |o: Orbit| {
            let far = (Axis::ALL.into_iter())
                .map(|a| (a.of(&o) / MOST[a.at()]).abs())
                .fold(0.0, f32::max);
            0.01 + worse * far
        }
    }

    /// A better scene (its frame growing bad more slowly) may turn, tip
    /// and move further, every way; each limit is where its share crosses
    /// the threshold, to a step's sixteenth.
    #[test]
    fn a_better_scene_may_move_further() {
        let (worse, better) = (4.0 * THRESHOLD, 2.0 * THRESHOLD);
        let bad = sweep(&mut scene(worse), 0.0);
        let good = sweep(&mut scene(better), 0.0);
        for a in Axis::ALL {
            let (bl, bh) = bad.of(a);
            let (gl, gh) = good.of(a);
            assert!(gl < bl && gh > bh, "{a:?}: {bad:?} {good:?}");
            // Crossing at a quarter of its most, to within a halved step.
            let step = MOST[a.at()] / STEPS as f32 / 2f32.powi(HALVINGS as i32);
            assert!(
                (bh - THRESHOLD / worse * MOST[a.at()]).abs() <= step,
                "{a:?}: {bh}"
            );
        }
        assert!((bad.rest - 0.01).abs() < 1e-6);
    }

    /// A scene never bad goes to the search's bounds each way; one bad at
    /// the least move stays at the picture's own.
    #[test]
    fn the_limits_stay_within_the_search_s_bounds() {
        let free = sweep(&mut |_| 0.0, 0.0);
        assert_eq!((free.least, free.most), (LEAST, MOST));
        let stuck = sweep(
            &mut |o: Orbit| if o == Orbit::default() { 0.0 } else { 1.0 },
            0.0,
        );
        assert_eq!((stuck.least, stuck.most), ([0.0; 5], [0.0; 5]));
    }

    /// Moved in, the other moves are stepped from there: a scene whose
    /// turn grows bad faster moved in turns less, and the move in's own
    /// limits stay the picture's own camera's.
    #[test]
    fn the_limits_hold_at_the_zoom_they_were_measured_at() {
        let mut scene = |o: Orbit| 0.01 * o.yaw.abs() * (1.0 + 4.0 * o.dolly.max(0.0));
        let out = sweep(&mut scene, 0.0);
        let moved = sweep(&mut scene, 0.3);
        assert_eq!(moved.dolly, 0.3);
        assert!(moved.most[0] < out.most[0], "{moved:?} {out:?}");
        assert_eq!((moved.least[4], moved.most[4]), (out.least[4], out.most[4]));
    }

    /// Clamping holds each move on its own and tells which is held.
    #[test]
    fn clamping_holds_each_move_on_its_own() {
        let limits = Limits {
            least: [-5.0, -2.0, -0.1, -0.05, -0.2],
            most: [8.0, 3.0, 0.1, 0.1, 0.3],
            dolly: 0.0,
            rest: 0.0,
            from: 0.0,
        };
        let o = Orbit {
            yaw: 9.0,
            pitch: -1.0,
            pan: [0.0, -0.2],
            dolly: 0.1,
        };
        let held = limits.clamp(o);
        assert_eq!(held.yaw, 8.0);
        assert_eq!(held.pitch, -1.0);
        assert_eq!(held.pan, [0.0, -0.05]);
        assert_eq!(held.dolly, 0.1);
        assert!(limits.held(&held, Axis::Turn) && limits.held(&held, Axis::Upright));
        assert!(!limits.held(&held, Axis::Tip) && !limits.held(&held, Axis::In));
    }
}
