//! A story scene's camera swung to the music, as a hand swings it: a
//! shallow U, mostly across and a little down at either end, one way in
//! [`SWEEP`] beats and back in as many (twice as long over the tempo
//! [`DOUBLED`], as the Ken Burns counts it), through the middle on the
//! bars' first beats. Like a hand, it eases into each turn and out of it
//! ([`across`]: still a moment at the end, quickest through the middle),
//! and the camera follows that on a spring ([`HAND`]).
//!
//! Like a hand keeping time, it keeps its own count of the beats: on at
//! the song's tempo as the song's time goes, pulled gently towards the
//! grid's count ([`PULL`]), never jumping with it. The grid's count jumps
//! at each beat the beats found are uneven, and by whole beats where one
//! was missed or found twice; followed as it is, the camera jerked. A
//! seek starts the count afresh from the grid's (the spring easing the
//! camera over). It swings as surely as the grid is sure
//! ([`Music::sure`]), eased in and out over about a second
//! ([`SURE_EASE`]); it stands while the song does.
//!
//! What it gives is where the camera is in its U: across (-1 to 1) and
//! down (0 to 1, at either end); the Gaussians' camera turns it into a yaw
//! and a tip ([`super::splats::SWING`], [`super::splats::DIP`]).

use super::music::Follower;
use super::scenes::DOUBLED;
use crate::gui::fx::Music;

/// How many beats the swing takes one way: a bar of four.
pub const SWEEP: f64 = 4.0;
/// How far past [`DOUBLED`] the tempo goes before the swing takes twice
/// as long, and back under it before it no longer does (beats a minute):
/// a tempo wavering about it never flips it.
pub const DOUBLED_ROOM: f32 = 6.0;
/// How quickly the camera follows the hand (radians a second), on a
/// spring damped just enough never to swing past it.
pub const HAND: f32 = 10.0;
/// How quickly the swing's own count of the beats is pulled towards the
/// grid's: about two thirds of the way in `1 / PULL` seconds of the song.
pub const PULL: f64 = 0.5;
/// The farthest the song's time may move in a frame and still be played
/// on (seconds, either way): past it, a seek, the count afresh.
pub const SEEK: f64 = 0.5;
/// How long the swing takes to come in as the grid turns sure, and to go
/// as it turns unsure (seconds, about two thirds of the way).
pub const SURE_EASE: f32 = 0.8;
/// The longest step a frame takes the spring at once, seconds: longer
/// ones in parts.
const STEP_MOST: f32 = 1.0 / 240.0;

/// Where a hand swinging the camera has it `beats` in (as it counts
/// them), `sweep` beats one way: across, -1 to 1, through the middle on
/// every `sweep`th beat; eased into and out of each turn (still for a
/// moment there, as a hand turning).
pub fn across(beats: f64, sweep: f64) -> f32 {
    let u = beats / sweep.max(1e-3) + 0.5;
    let (k, f) = (u.floor(), (u - u.floor()) as f32);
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
    sweep: f64,
    /// Its own count of the beats, and the song's time it was counted at
    /// (none yet).
    count: Option<(f64, f64)>,
    /// Where the hand was last frame, and how much it swings as the grid
    /// is sure.
    hand: f32,
    aim: f32,
}

impl Default for Swing {
    fn default() -> Swing {
        Swing {
            x: 0.0,
            v: 0.0,
            amount: Follower::new(SURE_EASE, SURE_EASE),
            sweep: SWEEP,
            count: None,
            hand: 0.0,
            aim: 0.0,
        }
    }
}

impl Swing {
    /// `dt` seconds on, the song `at` seconds in with `music`: where the
    /// camera is in its U, across (-1 to 1) and down (0 to 1).
    pub fn step(&mut self, music: &Music, at: f64, dt: f32) -> [f32; 2] {
        if music.tempo > DOUBLED + DOUBLED_ROOM {
            self.sweep = 2.0 * SWEEP;
        } else if music.tempo < DOUBLED - DOUBLED_ROOM {
            self.sweep = SWEEP;
        }
        let count = self.count(music, at);
        self.hand = across(count, self.sweep);
        self.aim = music.sure.clamp(0.0, 1.0);
        let amount = self.amount.step(self.aim, dt);
        let parts = (dt.max(0.0) / STEP_MOST).ceil().min(10_000.0) as u32;
        let h = dt.max(0.0) / parts.max(1) as f32;
        for _ in 0..parts {
            // Critically damped: after the hand, never past it.
            self.v += (HAND * HAND * (self.hand - self.x) - 2.0 * HAND * self.v) * h;
            self.x += self.v * h;
        }
        let x = self.x.clamp(-1.0, 1.0);
        [amount * x, amount * x * x]
    }

    /// Its own count of the beats at `at`: on from the last at `music`'s
    /// tempo, pulled towards the grid's count (by the nearest whole swing
    /// there and back, so it never turns about to catch up); the grid's
    /// own at the first and after a seek.
    fn count(&mut self, music: &Music, at: f64) -> f64 {
        let grid = f64::from(music.beats);
        let count = match self.count {
            Some((count, then)) if (at - then).abs() <= SEEK => {
                let gone = (at - then).max(0.0);
                let on = count + gone * f64::from(music.tempo.clamp(30.0, 300.0)) / 60.0;
                let cycle = 2.0 * self.sweep;
                let off = (grid - on + cycle / 2.0).rem_euclid(cycle) - cycle / 2.0;
                on + off * (1.0 - (-gone * PULL).exp())
            }
            _ => grid,
        };
        self.count = Some((count, at));
        count
    }

    /// Whether a frame moves it: the camera on its way, or the amount.
    pub fn moving(&self) -> bool {
        self.v.abs() > 1e-3
            || (self.hand - self.x).abs() > 1e-3
            || (self.amount.value - self.aim).abs() > 1e-3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand through the middle on the bars' first beats, at the ends
    /// between, still for a moment at each end and quickest through the
    /// middle; a whole swing there and back in two bars.
    #[test]
    fn the_hand_swings_through_the_middle_on_the_bars_first_beats() {
        for b in [0.0, 4.0, 8.0, 20.0] {
            assert!(across(b, SWEEP).abs() < 1e-5, "{b}");
        }
        assert!((across(2.0, SWEEP).abs() - 1.0).abs() < 1e-5);
        assert!((across(2.0, SWEEP) + across(6.0, SWEEP)).abs() < 1e-5);
        assert!((across(1.3, SWEEP) - across(9.3, SWEEP)).abs() < 1e-5);
        let speed = |b: f64| (across(b + 0.01, SWEEP) - across(b - 0.01, SWEEP)).abs() / 0.02;
        assert!(
            speed(2.0) < 0.01 && speed(0.0) > 0.8,
            "{} {}",
            speed(2.0),
            speed(0.0)
        );
        for k in 0..1600 {
            let b = f64::from(k) * 0.01;
            assert!(
                (across(b + 0.01, SWEEP) - across(b, SWEEP)).abs() < 0.01,
                "{b}"
            );
        }
    }

    /// Music at `bpm` whose grid counts `beats`, as sure as `sure`.
    fn music(beats: f64, bpm: f32, sure: f32) -> Music {
        Music {
            beats: beats as f32,
            tempo: bpm,
            sure,
            ..Music::NEUTRAL
        }
    }

    /// Played at 60 frames a second at 120 a minute: the camera swings a
    /// shallow U, down at either end, as far as the grid is sure, a whole
    /// swing in eight beats; it stands while the song does.
    #[test]
    fn the_camera_swings_a_shallow_u_after_the_hand() {
        let mut s = Swing::default();
        let dt = 1.0 / 60.0;
        let mut seen = Vec::new();
        for k in 0..900 {
            let at = f64::from(k) / 60.0;
            seen.push(s.step(&music(at * 2.0, 120.0, 0.8), at, dt));
        }
        let late = &seen[400..];
        let widest = late.iter().fold(0.0f32, |m, p| m.max(p[0].abs()));
        assert!(widest > 0.7 && widest <= 0.8 + 1e-3, "{widest}");
        for [x, down] in late {
            assert!((down - x * x / 0.8).abs() < 1e-3 && *down >= 0.0);
        }
        // Through the middle twice in eight beats (four seconds).
        let crossings = late[..240]
            .windows(2)
            .filter(|w| w[0][0] * w[1][0] < 0.0)
            .count();
        assert_eq!(crossings, 2);
        // Paused: it settles and stands.
        let held = music(30.3, 120.0, 0.8);
        for _ in 0..300 {
            s.step(&held, 15.0, dt);
        }
        let a = s.step(&held, 15.0, dt);
        assert!(!s.moving() && a == s.step(&held, 15.0, dt), "{a:?}");
    }

    /// A grid whose count jumps (its beats uneven, a beat missed, one
    /// found twice) moves the camera as smoothly as a steady one; the swing
    /// keeps to the grid all the same.
    #[test]
    fn a_jumpy_grid_never_jerks_the_camera() {
        let dt = 1.0 / 60.0;
        let run = |jumpy: bool| {
            let mut s = Swing::default();
            let mut most = 0.0f32;
            let mut was = s.step(&music(0.0, 120.0, 0.9), 0.0, dt);
            let mut last = 0.0;
            for k in 1..1800 {
                let at = f64::from(k) / 60.0;
                let mut beats = at * 2.0;
                if jumpy {
                    // Each beat 8 % late or early in turn; a beat missed
                    // from 6 s, found twice again from 11 s.
                    beats += if beats.floor() as i64 % 2 == 0 {
                        0.08
                    } else {
                        -0.08
                    };
                    beats += if (6.0..11.0).contains(&at) { -1.0 } else { 0.0 };
                }
                let now = s.step(&music(beats, 120.0, 0.9), at, dt);
                most = most.max((now[0] - was[0]).abs());
                was = now;
                last = s.count.unwrap().0 - at * 2.0;
            }
            (most, last)
        };
        let (steady, _) = run(false);
        let (jumpy, off) = run(true);
        assert!(jumpy < 1.3 * steady, "{jumpy} {steady}");
        assert!(off.abs() < 0.1, "back with the grid: {off}");
    }

    /// A seek moves the count at once, the camera after it on its spring;
    /// a tempo wavering about where it doubles never flips the swing.
    #[test]
    fn a_seek_never_jerks_the_camera() {
        let mut s = Swing::default();
        let dt = 1.0 / 60.0;
        for k in 0..120 {
            let at = f64::from(k) / 60.0;
            s.step(&music(at * 2.0, 120.0, 0.9), at, dt);
        }
        let before = s.step(&music(4.0, 120.0, 0.9), 2.0, dt)[0];
        let after = s.step(&music(62.0, 120.0, 0.9), 31.0, dt)[0];
        assert!((after - before).abs() < 0.1, "{before} {after}");
        assert_eq!(s.count.unwrap().0, 62.0);
        for bpm in [DOUBLED + 3.0, DOUBLED - 3.0, DOUBLED + 3.0] {
            s.step(&music(62.0, bpm, 0.9), 31.0, dt);
            assert_eq!(s.sweep, SWEEP);
        }
        s.step(&music(62.0, DOUBLED + 10.0, 0.9), 31.0, dt);
        assert_eq!(s.sweep, 2.0 * SWEEP);
    }
}
