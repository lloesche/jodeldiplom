//! Figures kept apart: where a flight's figures each hang in a column of
//! the screen all their time on it ([`super::Figure::hangs`]: the disco
//! balls on their wires), their rounds never meet, whatever flight each is
//! of. In one layer (behind the stage, or in front of it) no two showing at
//! once share any of a column, and at most [`most`] show at once (one for
//! each [`WIDE_EACH`] of the screen's width, never fewer than [`LEAST`]);
//! one in front and one behind may share a column, but the one in front
//! then hangs clearly above the other all their time at once
//! ([`Claim::above`]: a lift only takes it higher), so the one behind only
//! ever has its wire behind it.
//!
//! A flight is placed as it is decided ([`place`]: its seed tried again)
//! till each of its figures keeps clear of those showing then, each in the
//! layer it may be in; where none is found, the try that leaves out the
//! fewest is taken and those left out do not come. Placing depends on what
//! shows when a flight comes, so after a seek back the same flight may
//! hang elsewhere (never where it meets another).
//!
//! One in front found over a word (lifted, or too long) goes behind the
//! stage; where, unlifted, it keeps clear as one behind it stays, else it
//! fades out from where it is over [`crate::gui::particles::FADE_OUT`]
//! rather than popping out (one not yet let down just does not come). As
//! it fades it moves on as it was placed, its place kept till it is gone,
//! so it meets no other; the trade-off: for that moment the layer behind
//! holds one more than its share, fading.

use crate::gui::particles::Spray;

/// How much of the screen's width each figure that hangs takes in its
/// layer: at most one a layer for each this many pixels across.
pub const WIDE_EACH: f32 = 400.0;

/// The fewest a layer holds at once, however narrow the screen.
pub const LEAST: usize = 2;

/// How many figures that hang one layer holds at once on a screen `width`
/// pixels wide.
pub fn most(width: f32) -> usize {
    ((width / WIDE_EACH) as usize).max(LEAST)
}

/// How many scatterings of a flight are tried.
const TRIES: u32 = 256;

/// How much sooner and later than its time a figure is held to be on the
/// screen, seconds: the processor's and the GPU's clocks a float apart.
const MARGIN: f32 = 0.05;

/// How far apart the rounds of one in front and one behind sharing a
/// column are kept at least, a share of the two radii.
const APART: f32 = 0.25;

/// How often the height of two such figures is looked at, seconds (the
/// most either moves in between kept besides).
const STEP: f32 = 1.0 / 120.0;

/// The most heights looked at placing one flight (every try) or keeping
/// one behind: past them one in front over one behind in a column is held
/// not to keep clear, so placing stays quick whatever shows. Once they are
/// spent, the tries left are judged by columns alone (one in front and one
/// behind sharing a column never both come): the safe way, fewer balls,
/// never two meeting.
pub const LOOKS: u32 = 20_000;

/// Where a figure hangs: the column it keeps to all its time on the screen
/// (from and to, pixels across), its round's radius, the fastest it moves
/// up or down (pixels a second) and the height of its middle `age` seconds
/// into its flight (`y`, unlifted).
#[derive(Clone, Copy, Debug)]
pub struct Hang {
    /// Its column.
    pub across: (f32, f32),
    /// Its round's radius.
    pub half: f32,
    /// Its fastest up or down.
    pub speed: f32,
    /// Its height.
    pub y: fn(&Spray, u32, f32) -> f32,
}

/// What a figure that hangs claims: its flight, its number, when it is on
/// the screen (the singing's time, from and to), where it hangs and whether
/// it is (or may be) in front.
#[derive(Clone, Copy, Debug)]
pub struct Claim {
    /// Its flight.
    pub spray: Spray,
    /// Its number.
    pub figure: u32,
    /// When it is on the screen.
    pub on: (f32, f32),
    /// Where it hangs.
    pub hang: Hang,
    /// Whether in front.
    pub front: bool,
}

impl Claim {
    /// When it and `other` are on the screen at once (and a margin), if
    /// they are.
    fn at_once(&self, other: &Claim) -> Option<(f32, f32)> {
        let from = self.on.0.max(other.on.0) - MARGIN;
        let to = self.on.1.min(other.on.1) + MARGIN;
        (from < to).then_some((from, to))
    }

    /// Whether its column and `other`'s share any of the screen.
    fn shares_column(&self, other: &Claim) -> bool {
        let (a, b) = (self.hang.across, other.hang.across);
        a.0 < b.1 && b.0 < a.1
    }

    /// Its middle's height at `t` (the singing's time; before and after its
    /// time where it was then, above the screen), unlifted.
    fn y(&self, t: f32) -> f32 {
        let t = t.clamp(self.on.0, (self.on.1 - 1e-3).max(self.on.0));
        (self.hang.y)(&self.spray, self.figure, t - self.spray.start)
    }

    /// Whether it hangs clearly above `other` all of `(from, to)`: its round
    /// and the other's apart by [`APART`] of their radii at every
    /// [`STEP`], and by as far as both can move in one besides (so never
    /// nearer in between); each look taken from `looks` (none left: not
    /// above).
    pub fn above(&self, other: &Claim, (from, to): (f32, f32), looks: &mut u32) -> bool {
        let radii = self.hang.half + other.hang.half;
        let need = radii * (1.0 + APART) + (self.hang.speed + other.hang.speed) * STEP;
        let steps = ((to - from) / STEP).ceil() as u32;
        let Some(left) = looks.checked_sub(steps + 1) else {
            *looks = 0;
            return false;
        };
        *looks = left;
        (0..=steps).all(|n| {
            let t = (from + n as f32 * STEP).min(to);
            other.y(t) - self.y(t) >= need
        })
    }

    /// Whether it keeps clear of `other`: on the screen at different times,
    /// in columns apart, or (one in front, one behind) the one in front
    /// clearly above the other all their time at once (as [`Claim::above`]
    /// takes `looks`).
    pub fn clear_of(&self, other: &Claim, looks: &mut u32) -> bool {
        let Some(at_once) = self.at_once(other) else {
            return true;
        };
        if !self.shares_column(other) {
            return true;
        }
        match (self.front, other.front) {
            (true, false) => self.above(other, at_once, looks),
            (false, true) => other.above(self, at_once, looks),
            _ => false,
        }
    }

    /// Whether, with `others` showing, its layer would hold more than `most`
    /// at once while it is on the screen.
    fn crowds(&self, others: &[Claim], most: usize) -> bool {
        let mine: Vec<&Claim> = (others.iter())
            .filter(|o| o.front == self.front && self.at_once(o).is_some())
            .collect();
        let starts = mine.iter().map(|o| o.on.0 - MARGIN);
        let within = |t: &f32| (self.on.0..self.on.1).contains(t);
        let moments = std::iter::once(self.on.0).chain(starts.filter(within));
        moments.into_iter().any(|t| {
            let on = mine
                .iter()
                .filter(|o| o.on.0 - MARGIN <= t && t < o.on.1 + MARGIN);
            1 + on.count() > most
        })
    }

    /// Whether it may come with `others` showing, its layer holding at most
    /// `most` (as [`Claim::above`] takes `looks`).
    pub fn fits(&self, others: &[Claim], most: usize, looks: &mut u32) -> bool {
        !self.crowds(others, most) && others.iter().all(|o| self.clear_of(o, looks))
    }
}

/// The claims of flight `s`'s figures that hang, each with its number,
/// as `on` has them on the screen (the singing's time), each in front where
/// `front` has its bit.
pub fn claims<'a>(
    s: &'a Spray,
    on: &'a [(f32, f32)],
    front: u32,
) -> impl Iterator<Item = Claim> + 'a {
    (super::figures(s).into_iter().zip(on).enumerate()).filter_map(move |(i, (f, &on))| {
        Some(Claim {
            spray: *s,
            figure: i as u32,
            on,
            hang: f.hangs?,
            front: front >> i & 1 == 1,
        })
    })
}

/// The `n`th seed tried for a flight first seeded `seed` (the first its
/// own), within the 24 bits a seed has.
fn seed_tried(seed: u32, n: u32) -> u32 {
    seed.wrapping_add(n.wrapping_mul(0x9E37_79B1)) & 0xFF_FFFF
}

/// Flight `s` placed clear of the figures `taken` (those showing besides),
/// its layers holding at most `most` each: each figure that may be in
/// front placed as one in front, the others behind. Its seed, and which of
/// its figures come (a bit a figure; every one that does not hang comes).
/// At most [`TRIES`] tries, all of them looking at most [`LOOKS`] heights.
pub fn place(s: &Spray, taken: &[Claim], most: usize) -> (u32, u32) {
    let mut best: Option<(u32, u32)> = None;
    let mut kept: Vec<Claim> = Vec::new();
    let mut looks = LOOKS;
    for n in 0..TRIES {
        let tried = Spray {
            seed: seed_tried(s.seed, n),
            ..*s
        };
        let mine = super::figures(&tried);
        let on: Vec<(f32, f32)> = (mine.iter())
            .map(|f| (s.start + f.on.0, s.start + f.on.1))
            .collect();
        let may = (mine.iter().enumerate()).fold(0, |m, (i, f)| m | u32::from(f.front) << i);
        let all = (1u32 << mine.len()) - 1;
        let mut comes = all;
        kept.clear();
        kept.extend_from_slice(taken);
        for c in claims(&tried, &on, may) {
            if c.fits(&kept, most, &mut looks) {
                kept.push(c);
            } else {
                comes &= !(1 << c.figure);
            }
        }
        if best.is_none_or(|(_, b)| comes.count_ones() > b.count_ones()) {
            best = Some((tried.seed, comes));
        }
        if comes == all {
            break;
        }
    }
    best.expect("tried at least once")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::disco::BALLS;
    use crate::gui::fx::flight::Place;
    use crate::gui::fx::flight::{flight, Flights, Pills, LONGEST};
    use crate::gui::particles::{moved, Kind, FADE_OUT};
    use crate::gui::sparks::rand;
    use crate::gui::stage::Lane;
    use crate::theme::Flight;

    /// The height the test flights fall through.
    const FALL: f32 = 675.0;

    /// A ball drawn: who it is (its flight's start and seed, its number),
    /// its round's box (left, top, right, bottom), whether it is in front
    /// and how much of it shows.
    #[derive(Clone, Copy, Debug)]
    struct Ball {
        who: (u32, u32, u32),
        at: [f32; 4],
        ahead: bool,
        alpha: f32,
    }

    /// A song of `length` seconds at the top, disco balls let down over a
    /// screen `width` wide every while and, `dense`, besides at odd moments
    /// in between, sought back now and then; a wall of words over the whole
    /// screen now and then for a second and a half (the balls in front
    /// found over them, sent behind and faded out); laid at 60 a second.
    /// The clock is nudged back 20 to 50 ms now and then besides (as the
    /// singing's lateness is nudged: no seek). Every ball drawn at every
    /// frame, behind the stage or in front, and whether the song was sought
    /// back since the frame before, or nudged back.
    fn song(
        seed: u32,
        width: f32,
        length: f32,
        dense: bool,
        mut frame: impl FnMut(f64, &[Ball], (bool, bool)),
    ) {
        let mut flights = Flights::default();
        let (mut clock, mut next, mut n, mut frames) = (0.0f64, 0.0f64, 0u32, 0u32);
        let mut balls = Vec::new();
        let (mut sought, mut nudged) = (false, false);
        let screen = (0.0, 0.0, width, 900.0);
        while clock < f64::from(length) {
            if clock >= next {
                let s = flight(Flight::DiscoBalls, (width, FALL), 108.0, clock, seed ^ n);
                flights.add(s, width);
                let gap = 0.15 + 1.2 * f64::from(rand(seed, n, 0));
                next = clock + if dense { gap } else { 2.2 };
                n += 1;
            }
            let words = if (8.0..9.5).contains(&(clock % 17.0)) {
                let lane = Lane::new(screen, clock);
                let wall = [(0, [0.0, 0.0, width, 900.0])];
                Pills::new((&lane, (0.0, width), 1), LONGEST, wall)
            } else {
                Pills::default()
            };
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(clock, &words, (&mut under, &mut front, &mut over));
            balls.clear();
            for (sprays, ahead) in [(&under, false), (&front, true)] {
                for s in sprays.iter().filter(|s| s.kind == Kind::DiscoBodies) {
                    for k in 0..BALLS {
                        if let Some(p) = moved(s, k, clock as f32) {
                            let ((x, y), h) = (p.at, p.half.0);
                            balls.push(Ball {
                                who: (s.start.to_bits(), s.seed, k),
                                at: [x - h, y - h, x + h, y + h],
                                ahead,
                                alpha: p.alpha,
                            });
                        }
                    }
                }
            }
            frame(clock, &balls, (sought, nudged));
            clock += 1.0 / 60.0;
            frames += 1;
            (sought, nudged) = (false, false);
            // Now and then nudged back a little.
            if frames % 421 == 420 {
                clock -= 0.02 + 0.03 * f64::from(rand(seed, frames, 1));
                nudged = true;
            }
            // Now and then sought back a few seconds.
            if dense && frames % 2201 == 2200 {
                clock -= 4.0;
                next = clock;
                sought = true;
            }
        }
    }

    /// Over whole songs (several, scattered differently, flights coming
    /// every while and coming thick, sought back, nudged back, walls of words
    /// now and then, on a wide screen, a narrower one and a small one), at every
    /// frame: no two balls' rounds meet (in one layer or one in front of one
    /// behind: that one clearly above, where they share a column, fading or
    /// not), no layer holds more than [`most`] for the screen's width (but
    /// those fading out), and no ball is gone from one frame to the next but
    /// faded out or pulled up past the screen's top (nudged back 20 to 50 ms,
    /// none lost but one just come down); many come, some hang
    /// low in the lane, some fade.
    #[test]
    fn no_two_disco_balls_ever_meet_over_a_whole_song() {
        for (width, dense) in [
            (1600.0, false),
            (1600.0, true),
            (1200.0, true),
            (640.0, true),
        ] {
            let (mut fullest, mut seen, mut low) = (0, 0usize, 0usize);
            let (mut fronts_over, mut fading) = (0usize, 0usize);
            let most = most(width);
            for seed in [7, 4244, 0xBEEF, 991_771, 0x5EED] {
                let mut before: Vec<Ball> = Vec::new();
                song(
                    seed,
                    width,
                    240.0,
                    dense,
                    |clock, balls, (sought, nudged)| {
                        seen += balls.len();
                        for layer in [false, true] {
                            let whole = balls.iter().filter(|b| b.ahead == layer && b.alpha >= 1.0);
                            let n = whole.count();
                            assert!(n <= most, "{width}: {n} in a layer at {clock}");
                            fullest = fullest.max(n);
                        }
                        for (i, b) in balls.iter().enumerate() {
                            low += usize::from(0.5 * (b.at[1] + b.at[3]) > 0.5 * FALL);
                            fading += usize::from(b.alpha < 1.0);
                            for o in &balls[..i] {
                                let (p, q) = (b.at, o.at);
                                let meet = p[0] < q[2] && q[0] < p[2] && p[1] < q[3] && q[1] < p[3];
                                assert!(!meet, "{seed} {width}: {b:?} meets {o:?} at {clock}");
                                if b.ahead == o.ahead || !(p[0] < q[2] && q[0] < p[2]) {
                                    continue;
                                }
                                // One in front over one behind: clearly above it.
                                let (high, deep) = if b.ahead { (p, q) } else { (q, p) };
                                let radii = 0.5 * (high[2] - high[0] + deep[2] - deep[0]);
                                let gap = deep[1] - high[3];
                                assert!(gap >= APART * radii, "{seed} {width}: {gap} at {clock}");
                                fronts_over += 1;
                            }
                        }
                        // Never popping out: gone only faded or up past the top.
                        if !sought {
                            for b in &before {
                                if balls.iter().any(|n| n.who == b.who) {
                                    continue;
                                }
                                let faded = b.alpha < 1.5 / (FADE_OUT * 60.0);
                                // Nudged back, one just come down goes up again.
                                let faded = faded || (nudged && b.at[1] < 0.0);
                                assert!(
                                    faded || b.at[3] <= 1.0,
                                    "{seed} {width}: {b:?} popped at {clock}"
                                );
                            }
                        }
                        before = balls.to_vec();
                    },
                );
            }
            assert!(
                fullest == most,
                "{width} {dense}: at most {fullest} of {most}"
            );
            assert!(seen > 50_000, "{width} {dense}: {seen}");
            assert!(low > seen / 10, "{width} {dense}: {low} low of {seen}");
            assert!(
                fronts_over > 0,
                "{width} {dense}: none in front over one behind"
            );
            assert!(fading > 0, "{width} {dense}: none faded out");
        }
    }

    /// The clock nudged back 20 to 50 ms mid-song (the singing's lateness
    /// nudged): every flight kept, each as it was decided (a ball neither
    /// lost nor placed anew); sought back far, those decided later are gone.
    #[test]
    fn a_nudge_back_loses_no_ball_and_a_seek_forgets() {
        let mut flights = Flights::default();
        let lay = |flights: &mut Flights, t: f64| {
            let laid = (&mut Vec::new(), &mut Vec::new(), &mut Vec::new());
            flights.lay(t, &Pills::default(), laid);
        };
        for (n, start) in [10.0, 12.2, 14.4].into_iter().enumerate() {
            let s = flight(
                Flight::DiscoBalls,
                (1600.0, FALL),
                108.0,
                start,
                7 + n as u32,
            );
            flights.add(s, 1600.0);
            lay(&mut flights, start);
        }
        let kept = |flights: &Flights| -> Vec<(u32, Vec<Place>)> {
            (flights.flying.iter())
                .map(|f| {
                    let d = f.decision.as_ref().expect("decided");
                    (d.seed, d.places.clone())
                })
                .collect()
        };
        let before = kept(&flights);
        for back in [0.02, 0.035, 0.05] {
            lay(&mut flights, 14.4 - back);
            lay(&mut flights, 14.4);
            assert_eq!(kept(&flights), before, "{back}");
        }
        lay(&mut flights, 13.0);
        assert_eq!(
            flights.flying.len(),
            2,
            "sought back: the one come later gone"
        );
    }

    /// Placing a flight over the fullest screen there can be (every try
    /// failing, one in front over many behind in its column all its time,
    /// each looked at all the way) stays quick: the looks it takes are
    /// bounded ([`LOOKS`]); quick enough for a frame (timed in a release
    /// build).
    #[test]
    fn placing_over_a_full_screen_stays_within_a_frame() {
        let s = flight(Flight::DiscoBalls, (1600.0, FALL), 108.0, 10.0, 7);
        // Behind, hanging far below, a layer full across the screen: the
        // front ball clears each only after looking all the way; the others
        // never come.
        let deep = |_: &Spray, _: u32, _: f32| 1e6;
        let full: Vec<Claim> = (0..4)
            .map(|n| Claim {
                spray: s,
                figure: n,
                on: (0.0, 100.0),
                hang: Hang {
                    across: (-1e4, 1e4),
                    half: 55.0,
                    speed: 0.0,
                    y: deep,
                },
                front: false,
            })
            .collect();
        let took = std::time::Instant::now();
        let (_, comes) = place(&s, &full, 4);
        let took = took.elapsed();
        assert_eq!(comes & 0b110, 0, "no room behind");
        eprintln!("placing took {took:?}");
        #[cfg(not(debug_assertions))]
        assert!(took < std::time::Duration::from_millis(2), "{took:?}");
    }

    /// One ball for each [`WIDE_EACH`] of the screen a layer, never fewer
    /// than [`LEAST`].
    #[test]
    fn a_layer_holds_a_ball_for_each_stretch_of_the_screen() {
        assert_eq!(most(1600.0), 4);
        assert_eq!(most(1200.0), 3);
        assert_eq!(most(640.0), LEAST);
        assert_eq!(most(100.0), LEAST);
    }

    /// A flight come alone keeps all its balls, clear of each other; one
    /// come where its layers are full leaves them out.
    #[test]
    fn a_flight_keeps_all_its_balls_where_there_is_room_and_leaves_out_the_rest() {
        let s = |seed: u32| flight(Flight::DiscoBalls, (1600.0, FALL), 108.0, 10.0, seed);
        for seed in [7, 4244, 0xBEEF, 991_771] {
            let (seed, comes) = place(&s(seed), &[], most(1600.0));
            assert_eq!(comes, (1 << BALLS) - 1, "{seed}");
            let mine = s(seed);
            let on: Vec<(f32, f32)> = (crate::gui::fx::flight::figures(&mine).iter())
                .map(|f| (10.0 + f.on.0, 10.0 + f.on.1))
                .collect();
            let claims: Vec<Claim> = claims(&mine, &on, 1).collect();
            for (i, c) in claims.iter().enumerate() {
                let mut looks = LOOKS;
                assert!(
                    claims[..i].iter().all(|o| c.clear_of(o, &mut looks)),
                    "{seed}"
                );
            }
        }
        // Each layer as full as it may be all the flight's time.
        let full: Vec<Claim> = (0..2)
            .flat_map(|n| {
                let f = s(100 + n);
                let on = vec![(0.0, 100.0); BALLS as usize];
                claims(&f, &on, 1).collect::<Vec<_>>()
            })
            .map(|c| Claim {
                hang: Hang {
                    across: (-1e4 - c.figure as f32, -1e4),
                    ..c.hang
                },
                ..c
            })
            .collect();
        let (_, comes) = place(&s(7), &full, 2);
        assert_eq!(comes, 0);
    }
}
