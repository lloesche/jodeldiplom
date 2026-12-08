//! A story scene's camera swung to the music, as a hand swings it: a
//! shallow U, mostly across and a little up at either end, one way in
//! [`SWEEP`] beats and back in as many (twice as long over the tempo
//! [`DOUBLED`], as the Ken Burns counts it), through the middle on the
//! strong beats. Like a hand, it eases into each turn and out of it
//! ([`across`]: still a moment at the end, quickest through the middle),
//! and the camera follows that on a spring ([`HAND`]), so it never jerks:
//! not where the grid wavers, a seek jumps or the tempo crosses over. It
//! swings as surely as the grid is sure ([`Music::sure`]), eased in and
//! out over about a second ([`SURE_EASE`]); it stands while the song does.
//!
//! What it gives is where the camera is in its U: across (-1 to 1) and up
//! (0 to 1, at either end); the Gaussians' camera turns it into a yaw and
//! a tip ([`super::splats::SWING`], [`super::splats::DIP`]).

use super::music::Follower;
use super::scenes::DOUBLED;
use crate::gui::fx::Music;

/// How many beats the swing takes one way.
pub const SWEEP: f32 = 2.0;
/// How far past [`DOUBLED`] the tempo goes before the swing takes twice
/// as long, and back under it before it no longer does (beats a minute):
/// a tempo wavering about it never flips it.
pub const DOUBLED_ROOM: f32 = 6.0;
/// How quickly the camera follows the hand (radians a second), on a
/// spring damped just enough never to swing past it.
pub const HAND: f32 = 14.0;
/// How long the swing takes to come in as the grid turns sure, and to go
/// as it turns unsure (seconds, about two thirds of the way).
pub const SURE_EASE: f32 = 0.8;
/// The longest step a frame takes the spring at once, seconds: longer
/// ones in parts.
const STEP_MOST: f32 = 1.0 / 240.0;

/// Where a hand swinging the camera has it `beats` in (as the grid counts
/// them), `sweep` beats one way: across, -1 to 1, through the middle on
/// every other `sweep`th beat; eased into and out of each turn (still for
/// a moment there, as a hand turning).
pub fn across(beats: f32, sweep: f32) -> f32 {
    let u = beats / sweep.max(1e-3) + 0.5;
    let (k, f) = (u.floor(), u - u.floor());
    let eased = f * f * f * (f * (6.0 * f - 15.0) + 10.0);
    let x = 2.0 * eased - 1.0;
    if k.rem_euclid(2.0) < 1.0 {
        x
    } else {
        -x
    }
}

/// The camera's swing as it goes.
#[derive(Clone, Debug, PartialEq)]
pub struct Swing {
    /// Where it is across, and how fast it moves (a second).
    x: f32,
    v: f32,
    /// How much it swings: as sure as the grid, eased.
    amount: Follower,
    /// How many beats it takes one way now.
    sweep: f32,
    /// Where the hand was last frame (none yet).
    was: Option<f32>,
}

impl Default for Swing {
    fn default() -> Swing {
        Swing {
            x: 0.0,
            v: 0.0,
            amount: Follower::new(SURE_EASE, SURE_EASE),
            sweep: SWEEP,
            was: None,
        }
    }
}

impl Swing {
    /// `dt` seconds on with `music`: where the camera is in its U, across
    /// (-1 to 1) and up (0 to 1).
    pub fn step(&mut self, music: &Music, dt: f32) -> [f32; 2] {
        if music.tempo > DOUBLED + DOUBLED_ROOM {
            self.sweep = 2.0 * SWEEP;
        } else if music.tempo < DOUBLED - DOUBLED_ROOM {
            self.sweep = SWEEP;
        }
        let hand = across(music.beats, self.sweep);
        self.was = Some(hand);
        let amount = self.amount.step(music.sure.clamp(0.0, 1.0), dt);
        let parts = (dt.max(0.0) / STEP_MOST).ceil().min(10_000.0) as u32;
        let h = dt.max(0.0) / parts.max(1) as f32;
        for _ in 0..parts {
            // Critically damped: after the hand, never past it.
            self.v += (HAND * HAND * (hand - self.x) - 2.0 * HAND * self.v) * h;
            self.x += self.v * h;
        }
        let x = self.x.clamp(-1.0, 1.0);
        [amount * x, amount * x * x]
    }

    /// Whether a frame moves it: the camera on its way, or the amount.
    pub fn moving(&self) -> bool {
        let hand = self.was.unwrap_or(self.x);
        self.v.abs() > 1e-3
            || (hand - self.x).abs() > 1e-3
            || (self.amount.value > 1e-3 && self.amount.value < 0.999)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand through the middle on the strong beats (every other one),
    /// at the ends between, still for a moment at each end and quickest
    /// through the middle; a whole swing there and back in four beats.
    #[test]
    fn the_hand_swings_through_the_middle_on_the_strong_beats() {
        for b in [0.0, 2.0, 4.0, 10.0] {
            assert!(across(b, SWEEP).abs() < 1e-5, "{b}");
        }
        assert!((across(1.0, SWEEP).abs() - 1.0).abs() < 1e-5);
        assert!((across(1.0, SWEEP) + across(3.0, SWEEP)).abs() < 1e-5);
        assert!((across(0.7, SWEEP) - across(4.7, SWEEP)).abs() < 1e-5);
        let speed = |b: f32| (across(b + 0.01, SWEEP) - across(b - 0.01, SWEEP)).abs() / 0.02;
        assert!(
            speed(1.0) < 0.01 && speed(0.0) > 1.5,
            "{} {}",
            speed(1.0),
            speed(0.0)
        );
        // Continuous through its turns.
        for k in 0..800 {
            let b = k as f32 * 0.01;
            assert!(
                (across(b + 0.01, SWEEP) - across(b, SWEEP)).abs() < 0.02,
                "{b}"
            );
        }
    }

    /// Music on a steady grid at `bpm`, `beats` in, as sure as `sure`.
    fn music(beats: f64, bpm: f64, sure: f64) -> Music {
        Music::steady(beats, bpm, 4, sure, 0.0)
    }

    /// Played at 60 frames a second: the camera swings a shallow U, up at
    /// either end, after the hand (a little behind it, never past it), as
    /// far as the grid is sure; it stands while the song does.
    #[test]
    fn the_camera_swings_a_shallow_u_after_the_hand() {
        let mut s = Swing::default();
        let dt = 1.0 / 60.0;
        let mut seen = Vec::new();
        for k in 0..600 {
            let beats = f64::from(k) * dt as f64 * 2.0;
            seen.push((beats, s.step(&music(beats, 120.0, 0.9), dt)));
        }
        let sure = music(0.0, 120.0, 0.9).sure;
        assert!(sure > 0.5);
        let late = &seen[300..];
        let widest = late.iter().fold(0.0f32, |m, (_, p)| m.max(p[0].abs()));
        assert!(
            widest > 0.85 * sure && widest <= sure + 1e-3,
            "{widest} {sure}"
        );
        for (_, [x, up]) in late {
            assert!((up - x * x / sure).abs() < 1e-3 && *up >= 0.0);
        }
        // Never a jump from frame to frame.
        assert!(seen
            .windows(2)
            .all(|w| (w[1].1[0] - w[0].1[0]).abs() < 0.12));
        // Paused: it settles and stands.
        let held = music(20.3, 120.0, 0.9);
        for _ in 0..240 {
            s.step(&held, dt);
        }
        let a = s.step(&held, dt);
        assert!(!s.moving() && a == s.step(&held, dt), "{a:?}");
        // No grid: it goes.
        for _ in 0..600 {
            s.step(&Music::NEUTRAL, dt);
        }
        assert!(s.step(&Music::NEUTRAL, dt)[0].abs() < 0.01);
    }

    /// A seek or the tempo crossing over moves the hand at once, the camera
    /// after it on its spring; a tempo wavering about where it doubles
    /// never flips it.
    #[test]
    fn a_seek_never_jerks_the_camera() {
        let mut s = Swing::default();
        let dt = 1.0 / 60.0;
        for _ in 0..120 {
            s.step(&music(0.0, 120.0, 0.9), dt);
        }
        let before = s.step(&music(0.0, 120.0, 0.9), dt)[0];
        let after = s.step(&music(1.0, 120.0, 0.9), dt)[0];
        assert!((after - before).abs() < 0.1, "{before} {after}");
        for bpm in [DOUBLED + 3.0, DOUBLED - 3.0, DOUBLED + 3.0] {
            s.step(&music(5.0, f64::from(bpm), 0.9), dt);
            assert_eq!(s.sweep, SWEEP);
        }
        s.step(&music(5.0, f64::from(DOUBLED + 10.0), 0.9), dt);
        assert_eq!(s.sweep, 2.0 * SWEEP);
    }
}
