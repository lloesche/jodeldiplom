//! The pace of a story scene's camera move ([`super::scenes::camera`],
//! [`super::splats`]): one way through each scene at the song's own time,
//! breathing with the music in glides of [`GLIDE`] beats (two bars; twice
//! as long over the tempo [`DOUBLED`], as the Ken Burns counts it). Like a
//! hand, each glide eases in and out (slower on the bar, quickest between),
//! yet never stops: its ease is part steady, part smootherstep
//! ([`BREATH`]). What it gives is how far ahead of the song's time the move
//! is ([`Pace::lead`]), never more than [`LEAD_MOST`], followed on a spring
//! ([`HAND`]).
//!
//! Like a hand keeping time, it keeps its own count of the beats: on at
//! the song's tempo as the song's time goes, pulled gently towards the
//! grid's count ([`PULL`]), never jumping with it. The grid's count jumps
//! at each beat the beats found are uneven, and by whole beats where one
//! was missed or found twice; followed as it is, the camera jerked. A
//! seek starts the count afresh from the grid's, and the move eases over
//! from where it was to where the song now is on the same spring. It
//! breathes as surely as the grid is sure ([`Music::sure`], eased in and
//! out over about a second, [`SURE_EASE`]): unsure, the move goes steadily
//! with the song's time. It stands while the song does.

use super::music::Follower;
use super::scenes::DOUBLED;
use crate::gui::fx::Music;

/// How many beats a glide takes: two bars of four.
pub const GLIDE: f64 = 8.0;
/// How far past [`DOUBLED`] the tempo goes before a glide takes twice as
/// long, and back under it before it no longer does (beats a minute): a
/// tempo wavering about it never flips it.
pub const DOUBLED_ROOM: f32 = 6.0;
/// The share of a glide's ease that is smootherstep, the rest steady: at
/// the glide's ends the move goes at `1 − BREATH` of its pace, through its
/// middle at `1 + 0.875 BREATH` ([`QUICKEST`]).
pub const BREATH: f32 = 0.5;
/// The quickest a glide moves against the move's steady pace: the
/// smootherstep's steepest is 1.875.
pub const QUICKEST: f32 = 1.0 + 0.875 * BREATH;
/// The longest a glide's breath is reckoned over, seconds (eight beats at
/// 60 a minute): a slower song's breathes no deeper.
pub const GLIDE_LONGEST: f32 = 8.0;
/// The most the breath puts the move ahead of the song's time or behind
/// it, seconds: the smootherstep strays from steady by 0.147 of a glide at
/// the most.
pub const LEAD_MOST: f32 = 0.147 * BREATH * GLIDE_LONGEST;
/// How quickly the move follows the hand (radians a second), on a spring
/// damped just enough never to go past it.
pub const HAND: f32 = 10.0;
/// How quickly the glide's own count of the beats is pulled towards the
/// grid's: about two thirds of the way in `1 / PULL` seconds of the song.
pub const PULL: f64 = 0.5;
/// The farthest the song's time may move in a frame and still be played
/// on (seconds, either way): past it, a seek, the count afresh.
pub const SEEK: f64 = 0.5;
/// How long the breath takes to come in as the grid turns sure, and to go
/// as it turns unsure (seconds, about two thirds of the way).
pub const SURE_EASE: f32 = 0.8;
/// The longest step a frame takes the spring at once, seconds: longer
/// ones in parts.
const STEP_MOST: f32 = 1.0 / 240.0;

/// How far ahead of steady a glide's ease has the move `f` of the way
/// through the glide (0 to 1), a share of the glide: none at either end,
/// behind in its first half, ahead in its second.
pub fn breath(f: f32) -> f32 {
    let f = f.clamp(0.0, 1.0);
    let smooth = f * f * f * (f * (6.0 * f - 15.0) + 10.0);
    BREATH * (smooth - f)
}

/// Where a scene's camera move is as the hand has it: how far ahead of
/// the song's time (seconds; behind for negative ones), and how far the
/// breath alone puts it; after a seek, while it eases over, the song's
/// time it left.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pace {
    /// How far ahead of the song's time the move is, seconds.
    pub lead: f32,
    /// The breath alone, seconds: the lead but for a seek's way back.
    pub breath: f32,
    /// The song's time a seek left, while the move eases over from it.
    pub left: Option<f64>,
}

impl Pace {
    /// The song's time the move of a scene shown over `span` (its cut and
    /// end, seconds) is at, the song `at` seconds in: led as the hand has
    /// it. Sought into from another scene, the breath alone: the cut lands
    /// at once, the scene from where it is.
    pub fn time(&self, at: f64, span: (f64, f64)) -> f64 {
        match self.left {
            Some(left) if !(span.0..span.1).contains(&left) => at + f64::from(self.breath),
            _ => at + f64::from(self.lead),
        }
    }
}

/// The camera move's pace as it goes.
#[derive(Clone, Debug, PartialEq)]
pub struct Glide {
    /// How far ahead of the song's time the breath puts the move, and how
    /// fast that changes (a second).
    lead: f32,
    v: f32,
    /// How far ahead of the song's time a seek left the move, eased back to
    /// none, and how fast that changes.
    back: f32,
    back_v: f32,
    /// How deeply it breathes: as sure as the grid, eased.
    amount: Follower,
    /// How many beats a glide takes now.
    glide: f64,
    /// Its own count of the beats, and the song's time it was counted at
    /// (none yet).
    count: Option<(f64, f64)>,
    /// The breath it heads for, and how deeply it breathes as the grid is
    /// sure.
    breath: f32,
    aim: f32,
    /// The song's time a seek left, while the move eases over from it.
    left: Option<f64>,
}

impl Default for Glide {
    fn default() -> Glide {
        Glide {
            lead: 0.0,
            v: 0.0,
            back: 0.0,
            back_v: 0.0,
            amount: Follower::new(SURE_EASE, SURE_EASE),
            glide: GLIDE,
            count: None,
            breath: 0.0,
            aim: 0.0,
            left: None,
        }
    }
}

impl Glide {
    /// `dt` seconds on, the song `at` seconds in with `music`: where the
    /// move is.
    pub fn step(&mut self, music: &Music, at: f64, dt: f32) -> Pace {
        if music.tempo > DOUBLED + DOUBLED_ROOM {
            self.glide = 2.0 * GLIDE;
        } else if music.tempo < DOUBLED - DOUBLED_ROOM {
            self.glide = GLIDE;
        }
        // A seek: the move held where it was, to ease over from there.
        if let Some((_, then)) = self.count.filter(|c| (at - c.1).abs() > SEEK) {
            self.back += (then - at) as f32;
            self.left = Some(then);
        }
        let count = self.count(music, at);
        self.aim = music.sure.clamp(0.0, 1.0);
        let amount = self.amount.step(self.aim, dt);
        let tempo = f64::from(music.tempo.clamp(30.0, 300.0));
        let long = (self.glide * 60.0 / tempo) as f32;
        let f = (count / self.glide).rem_euclid(1.0) as f32;
        self.breath = amount * breath(f) * long.min(GLIDE_LONGEST);
        let parts = (dt.max(0.0) / STEP_MOST).ceil().min(10_000.0) as u32;
        let h = dt.max(0.0) / parts.max(1) as f32;
        for _ in 0..parts {
            follow((&mut self.lead, &mut self.v), self.breath, h);
            follow((&mut self.back, &mut self.back_v), 0.0, h);
        }
        if self.back.abs() < 1e-3 && self.back_v.abs() < 1e-2 {
            self.left = None;
        }
        Pace {
            lead: self.lead + self.back,
            breath: self.lead,
            left: self.left,
        }
    }

    /// Its own count of the beats at `at`: on from the last at `music`'s
    /// tempo, pulled towards the grid's count (by the nearest whole glide,
    /// so it never turns about to catch up); the grid's own at the first
    /// and after a seek.
    fn count(&mut self, music: &Music, at: f64) -> f64 {
        let grid = f64::from(music.beats);
        let count = match self.count {
            Some((count, then)) if (at - then).abs() <= SEEK => {
                let gone = (at - then).max(0.0);
                let on = count + gone * f64::from(music.tempo.clamp(30.0, 300.0)) / 60.0;
                let cycle = self.glide;
                let off = (grid - on + cycle / 2.0).rem_euclid(cycle) - cycle / 2.0;
                on + off * (1.0 - (-gone * PULL).exp())
            }
            _ => grid,
        };
        self.count = Some((count, at));
        count
    }

    /// Whether a frame moves it: the lead on its way, a seek's way back,
    /// or the breath's depth.
    pub fn moving(&self) -> bool {
        self.v.abs() > 1e-3
            || (self.breath - self.lead).abs() > 1e-3
            || self.back.abs() > 1e-3
            || self.back_v.abs() > 1e-3
            || (self.amount.value - self.aim).abs() > 1e-3
    }
}

/// `h` seconds of a hand at `x` moving `v` a second following `to` on a
/// spring ([`HAND`]), critically damped: after it, never past it.
fn follow((x, v): (&mut f32, &mut f32), to: f32, h: f32) {
    *v += (HAND * HAND * (to - *x) - 2.0 * HAND * *v) * h;
    *x += *v * h;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A glide's breath: none at its ends, never stopping the move (its
    /// pace never below `1 − BREATH` of steady nor past [`QUICKEST`]),
    /// never straying past [`LEAD_MOST`] over the longest glide.
    #[test]
    fn a_glide_breathes_slower_at_its_ends_and_never_stops() {
        assert_eq!(breath(0.0), 0.0);
        assert!(breath(1.0).abs() < 1e-6);
        assert!(breath(0.25) < 0.0 && breath(0.75) > 0.0);
        let mut most = 0.0f32;
        for k in 0..1000 {
            let f = k as f32 / 1000.0;
            let pace = 1.0 + (breath(f + 1e-3) - breath(f)) / 1e-3;
            assert!(
                (1.0 - BREATH - 1e-2..=QUICKEST + 1e-2).contains(&pace),
                "{f}: {pace}"
            );
            most = most.max(breath(f).abs() * GLIDE_LONGEST);
        }
        assert!(most <= LEAD_MOST && most > 0.95 * LEAD_MOST, "{most}");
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

    /// Played at 60 frames a second at 120 a minute: the move goes on
    /// with the song's time, breathing a glide in eight beats (slower at
    /// each glide's start, never stopping), as deep as the grid is sure;
    /// unsure, steady; it stands while the song does.
    #[test]
    fn the_move_breathes_in_glides_and_goes_steadily_where_the_grid_is_unsure() {
        let dt = 1.0 / 60.0;
        let run = |sure: f32| {
            let mut g = Glide::default();
            (0..900)
                .map(|k| {
                    let at = f64::from(k) / 60.0;
                    at + f64::from(g.step(&music(at * 2.0, 120.0, sure), at, dt).lead)
                })
                .collect::<Vec<f64>>()
        };
        let sure = run(0.9);
        let paces: Vec<f64> = sure.windows(2).map(|w| (w[1] - w[0]) * 60.0).collect();
        let late = &paces[400..];
        let (slow, quick) = late
            .iter()
            .fold((f64::MAX, 0.0f64), |(s, q), &p| (s.min(p), q.max(p)));
        assert!(slow > 0.4 && slow < 0.7, "never stops: {slow}");
        assert!(
            quick > 1.25 && quick <= f64::from(QUICKEST) + 0.02,
            "{quick}"
        );
        // Slowest on the glides' starts (every four seconds).
        let at_slowest = 400 + late.iter().position(|&p| p == slow).expect("there");
        let phase = (at_slowest as f64 / 60.0).rem_euclid(4.0);
        assert!(phase < 0.4 || phase > 3.6, "{phase}");
        // Unsure: as steady as the song's time.
        let unsure = run(0.0);
        for w in unsure[60..].windows(2) {
            assert!(((w[1] - w[0]) * 60.0 - 1.0).abs() < 1e-3);
        }
        // Paused: it settles and stands.
        let mut g = Glide::default();
        let held = music(30.3, 120.0, 0.8);
        for _ in 0..600 {
            g.step(&held, 15.0, dt);
        }
        let a = g.step(&held, 15.0, dt);
        assert!(!g.moving() && a == g.step(&held, 15.0, dt), "{a:?}");
    }

    /// The song's time the move is at, played at 60 frames a second at 120
    /// a minute, its grid jumpy or not: its largest change from one frame's
    /// pace to the next.
    fn steadiness(jumpy: bool) -> (f64, f64) {
        let dt = 1.0 / 60.0;
        let mut g = Glide::default();
        let mut times = Vec::new();
        let mut off = 0.0;
        for k in 0..1800 {
            let at = f64::from(k) / 60.0;
            let mut beats = at * 2.0;
            if jumpy {
                // Each beat 8 % late or early in turn; a beat missed from
                // 6 s, found twice again from 11 s.
                beats += if beats.floor() as i64 % 2 == 0 {
                    0.08
                } else {
                    -0.08
                };
                beats += if (6.0..11.0).contains(&at) { -1.0 } else { 0.0 };
            }
            times.push(at + f64::from(g.step(&music(beats, 120.0, 0.9), at, dt).lead));
            off = g.count.unwrap().0 - at * 2.0;
        }
        let paces: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        let most = (paces[60..].windows(2))
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f64::max);
        (most, off)
    }

    /// A grid whose count jumps (its beats uneven, a beat missed, one
    /// found twice) moves the camera as smoothly as a steady one; the
    /// glides keep to the grid all the same.
    #[test]
    fn a_jumpy_grid_never_jerks_the_move() {
        let (steady, _) = steadiness(false);
        let (jumpy, off) = steadiness(true);
        assert!(jumpy < 1.5 * steady, "{jumpy} {steady}");
        assert!(off.abs() < 0.1, "back with the grid: {off}");
    }

    /// A seek eases the move over from where it was to where the song is
    /// now, on its spring: no frame moves it more than a fifth of the way,
    /// and it lands within a second; while it eases, the time it left is
    /// kept. A tempo wavering about where it doubles never flips the
    /// glide.
    #[test]
    fn a_seek_eases_the_move_over() {
        let mut g = Glide::default();
        let dt = 1.0 / 60.0;
        for k in 0..120 {
            let at = f64::from(k) / 60.0;
            g.step(&music(at * 2.0, 120.0, 0.9), at, dt);
        }
        let before = 2.0 + f64::from(g.step(&music(4.0, 120.0, 0.9), 2.0, dt).lead);
        let mut was = before;
        let mut sought = Vec::new();
        for k in 0..90 {
            let at = 31.0 + f64::from(k) / 60.0;
            let pace = g.step(&music(at * 2.0, 120.0, 0.9), at, dt);
            let now = at + f64::from(pace.lead);
            assert!((now - was).abs() < 0.2 * 29.0, "{k}: {was} {now}");
            sought.push(pace.left);
            was = now;
        }
        assert_eq!(sought[0], Some(2.0));
        assert_eq!(sought[89], None, "landed");
        assert!((was - 32.5).abs() < 0.5, "{was}");
        // Its first frame moves it little: the spring starts slowly.
        let first = {
            let mut g = Glide::default();
            g.step(&music(4.0, 120.0, 0.9), 2.0, dt);
            30.0 + f64::from(g.step(&music(60.0, 120.0, 0.9), 30.0, dt).lead)
        };
        assert!((first - 2.0).abs() < 0.05 * 28.0, "{first}");
        for bpm in [DOUBLED + 3.0, DOUBLED - 3.0, DOUBLED + 3.0] {
            g.step(&music(62.0, bpm, 0.9), 31.0, dt);
            assert_eq!(g.glide, GLIDE);
        }
        g.step(&music(62.0, DOUBLED + 10.0, 0.9), 31.0, dt);
        assert_eq!(g.glide, 2.0 * GLIDE);
    }

    /// The move's time for a scene: led as the hand has it; sought into
    /// from another scene, the breath alone.
    #[test]
    fn a_seek_from_another_scene_lands_at_once() {
        let pace = Pace {
            lead: 20.0,
            breath: 0.1,
            left: Some(30.0),
        };
        assert_eq!(pace.time(10.0, (5.0, 40.0)), 30.0);
        assert!((pace.time(10.0, (5.0, 20.0)) - 10.1).abs() < 1e-6);
        let settled = Pace { left: None, ..pace };
        assert_eq!(settled.time(10.0, (5.0, 20.0)), 30.0);
    }
}
