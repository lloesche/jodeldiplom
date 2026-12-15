//! A flight's figures in front of the stage kept off the words' pills, one
//! rule for every flight ([`super::Flights`]): a figure in front may cross
//! a pill, but never stay over one longer than [`COVER_MOST`] at a
//! stretch ([`Watch`]); one that would gets out of the way ahead of time.
//! A figure whose motion can be lifted
//! ([`crate::gui::particles::Motion::lifts`]: the disco balls on their
//! wires) is drawn up out of a pill's way, eased, starting [`LEAD`] before
//! the pill would reach it, and let down again once the way is clear: one
//! in front then covers no pill at all. Any other figure that would linger
//! over a pill (hovering, slow) is drawn behind the stage all its life
//! instead; one crossing quickly stays in front.
//!
//! What a figure covers is its body: each of its quads in both its
//! flight's bursts but the light it throws
//! ([`crate::gui::particles::Look::thrown`]: its rays, sparkles and glow
//! may cross), each as the box of its quad (turned; one as wide as high
//! taken as round). Where it will be is its motion ([`moved`]), worked out
//! ahead over its life as the flight comes; where the pills will be is the
//! lane's ([`Pills`]): laid out once for the song, they only go by with the
//! lane, so their boxes ahead are known. Laid out anew (the window
//! resized, the notes changed: [`Pills::layout`]), a lifted figure's way is
//! worked out again; each frame the figures in front are held to the rule
//! as drawn, and one found over a pill too long anyway is sent behind the
//! stage at once.

use crate::gui::particles::{moved, Kind, Lift, Spray, QUADS};
use crate::gui::stage::Lane;

/// The longest a figure in front of the stage may cover a pill at a
/// stretch, seconds: a figure crossing one (a crow flying by, a ball let
/// down past it) is over it a tenth or two of a second; one that hovers
/// or hangs there seconds.
pub const COVER_MOST: f32 = 0.4;
/// How long ahead of a pill a figure that can be lifted starts up out of
/// its way, and how long it takes to come down again after, seconds (an
/// ease each way, as its own pull up is).
pub const LEAD: f32 = 0.6;
/// The steps a figure's way ahead is looked at in, seconds: a frame at 60
/// a second.
pub const STEP: f32 = 1.0 / 60.0;
/// What the look ahead keeps under [`COVER_MOST`], seconds: the frames'
/// times may fall a step either way of its steps.
const GRID: f32 = STEP;
/// The longest a figure may be seen off a pill between two frames and
/// still be over it at a stretch, seconds (a frame or two dropped).
const GAP: f32 = 3.0 * STEP;
/// The air kept between a lifted figure and a pill, pixels.
const AIR: f32 = 2.0;
/// How near the lifts needed at steps one after another are kept as one
/// stretch of a track at the most of them ([`Track`]).
const SAME_LIFT: f32 = 1.0 / 128.0;
/// How finely the least lift that clears the pills is found.
const FINE: f32 = 1.0 / 1024.0;
/// How far from the step before's the least lift is looked for first.
const NEAR: f32 = 1.0 / 32.0;

/// A box on the screen: left, top, right, bottom (pixels).
pub type Rect = [f32; 4];

/// Whether boxes `a` and `b` overlap (more than touch).
pub fn overlap(a: &Rect, b: &Rect) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// The words' pills on the lane as a frame lays them, and where they will
/// be: each its own number and its box, moving with the lane alone, and
/// what they were laid out from. None where no lane is drawn.
#[derive(Clone, Debug, Default)]
pub struct Pills {
    /// The lane they go by on, how far across it shows (its felt), and
    /// where they were laid out ([`Pills::layout`]).
    lane: Option<(Lane, (f32, f32), u64)>,
    /// Each pill's number and its box now.
    each: Vec<(u64, Rect)>,
}

impl Pills {
    /// The pills `each` (its number, its box now) on `lane`, which shows
    /// from `inside.0` to `inside.1` across, the words laid out from
    /// `layout` (the song's notes and words and the lane's size, as a
    /// number): those that may show over the next `ahead` seconds kept.
    pub fn new(
        (lane, inside, layout): (&Lane, (f32, f32), u64),
        ahead: f32,
        each: impl IntoIterator<Item = (u64, Rect)>,
    ) -> Pills {
        let gone = -lane.dir * lane.map.ahead(lane.now, f64::from(ahead));
        let each = (each.into_iter())
            .filter(|(_, b)| {
                let (from, to) = (b[0] + gone.min(0.0), b[2] + gone.max(0.0));
                from < inside.1 && to > inside.0
            })
            .collect();
        let layout = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            layout.hash(&mut h);
            for v in [
                lane.head,
                lane.dir,
                lane.band.0,
                lane.band.1,
                inside.0,
                inside.1,
            ] {
                v.to_bits().hash(&mut h);
            }
            h.finish()
        };
        Pills {
            lane: Some((lane.clone(), inside, layout)),
            each,
        }
    }

    /// Where they were laid out, as a number: what the words were laid out
    /// from, and where the lane is on the screen and how far it shows (none:
    /// no lane). Another, and the pills' boxes ahead are not the same.
    pub fn layout(&self) -> Option<u64> {
        self.lane.as_ref().map(|l| l.2)
    }

    /// How far the pills have gone across `after` seconds on.
    fn gone(&self, after: f32) -> f32 {
        self.lane.as_ref().map_or(0.0, |(lane, ..)| {
            -lane.dir * lane.map.ahead(lane.now, f64::from(after))
        })
    }

    /// The boxes the pills sweep from `after` seconds on to `step` more
    /// (each where it shows on the lane), into `out`.
    pub fn swept(&self, after: f32, step: f32, out: &mut Vec<(u64, Rect)>) {
        out.clear();
        let Some((_, (left, right), _)) = self.lane else {
            return;
        };
        let (a, b) = (self.gone(after), self.gone(after + step));
        for &(id, r) in &self.each {
            let x0 = (r[0] + a.min(b)).max(left);
            let x1 = (r[2] + a.max(b)).min(right);
            if x0 < x1 {
                out.push((id, [x0, r[1], x1, r[3]]));
            }
        }
    }

    /// The boxes of the pills `after` seconds on, into `out`.
    pub fn at(&self, after: f32, out: &mut Vec<(u64, Rect)>) {
        self.swept(after, 0.0, out);
    }
}

/// The box quad `p` covers: its middle and half its size, turned (one as
/// wide as high taken as round: a ball, spinning).
pub fn quad_box(at: (f32, f32), half: (f32, f32), turn: f32) -> Rect {
    let (hx, hy) = if (half.0 - half.1).abs() < 1e-3 {
        half
    } else {
        let (c, s) = (turn.cos().abs(), turn.sin().abs());
        (c * half.0 + s * half.1, s * half.0 + c * half.1)
    };
    [at.0 - hx, at.1 - hy, at.0 + hx, at.1 + hy]
}

/// Figure `i` of flight `s` (with its body's burst `body`, if it has one)
/// at `time`: the boxes of its body, into `out` (none where it does not
/// show).
pub fn body(s: &Spray, body: Option<Kind>, i: u32, time: f32, out: &mut Vec<Rect>) {
    body_of(s, body, i, time, out, &mut [0; 2]);
}

/// [`body`], the quads already found thrown light in `thrown` (a bit a
/// quad, each of the two bursts) left out and those found so added: a
/// quad's look is its own all its life
/// (`a_quad_of_a_flight_is_thrown_light_all_its_life_or_never`).
fn body_of(
    s: &Spray,
    body: Option<Kind>,
    i: u32,
    time: f32,
    out: &mut Vec<Rect>,
    thrown: &mut [u32; 2],
) {
    for (kind, thrown) in body.into_iter().chain([s.kind]).zip(thrown) {
        let part = Spray {
            kind,
            shows: 1 << i,
            ..*s
        };
        for q in 0..QUADS {
            if *thrown >> q & 1 == 1 {
                continue;
            }
            let Some(p) = moved(&part, q, time) else {
                continue;
            };
            if p.look.thrown() {
                *thrown |= 1 << q;
            } else if p.alpha > 0.0 {
                out.push(quad_box(p.at, p.half, p.turn));
            }
        }
    }
}

/// How a figure lifted out of the pills' way is lifted over time: the
/// stretches it must be (from, to, how far), easing up to each over the
/// [`LEAD`] before, held to a [`STEP`] past its end, easing down over the
/// [`LEAD`] after; the most of them all.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    needs: Vec<(f32, f32, f32)>,
}

impl Track {
    /// It lifted `by` at least from `time` for a step: kept with the
    /// stretch before where it goes on from it at much the same lift.
    fn need(&mut self, time: f32, by: f32) {
        match self.needs.last_mut() {
            Some(last)
                if (time - last.1 - STEP).abs() < 0.5 * STEP
                    && (by - last.2).abs() <= SAME_LIFT =>
            {
                (last.1, last.2) = (time, last.2.max(by));
            }
            _ => self.needs.push((time, time, by)),
        }
    }

    /// How far it is lifted at `time` (the singing's).
    pub fn at(&self, time: f32) -> f32 {
        let ease = |x: f32| jodel_looks::math::smoothstep(0.0, 1.0, x);
        (self.needs.iter())
            .map(|&(from, to, n)| {
                let w = if time < from {
                    ease(1.0 - (from - time) / LEAD)
                } else if time <= to + STEP {
                    1.0
                } else {
                    ease(1.0 - (time - to - STEP) / LEAD)
                };
                n * w
            })
            .fold(0.0, f32::max)
    }
}

/// How a figure keeps off the pills in front of the stage: as it moves,
/// lifted ([`Track`]), or not at all (it goes behind the stage).
#[derive(Clone, Debug, PartialEq)]
pub enum Way {
    /// In front, as it moves: crossing pills only briefly, if at all.
    Moves,
    /// In front, lifted out of the pills' way as its track says.
    Lifted(Track),
    /// Behind the stage: it would stay over a pill.
    Behind,
}

/// Figure `i` of flight `s` (its body's burst `body`), on the screen over
/// `on` (the singing's time), looked at from `now` (the singing's time of
/// the frame `pills` are laid for), `lifts` whether its motion can be
/// lifted: how it keeps off the pills ahead (see the module's docs).
pub fn way(
    (s, body_kind, i): (&Spray, Option<Kind>, u32),
    on: (f32, f32),
    now: f32,
    pills: &Pills,
    lifts: bool,
) -> Way {
    let (mut boxes, mut at) = (Vec::new(), Vec::new());
    let first = on.0.max(now);
    let steps = ((on.1 - first) / STEP).ceil().max(0.0) as u32;
    if lifts {
        return Way::Lifted(lift_track((s, body_kind, i), (first, steps), now, pills));
    }
    let mut watch = Watch::default();
    for k in 0..steps {
        let t = first + k as f32 * STEP;
        pills.at(t - now, &mut at);
        boxes.clear();
        body(s, body_kind, i, t, &mut boxes);
        if watch.breaks(i, (&boxes, &at), t, COVER_MOST - GRID) {
            return Way::Behind;
        }
    }
    Way::Moves
}

/// The track that lifts figure `i` of flight `s` (its body's burst `body`)
/// clear of `pills` over `steps` steps from `first` (looked at from `now`):
/// at each, the least lift its body at both ends of the step clears them
/// by [`AIR`] with (lifting only ever shortens what of it hangs down),
/// looked for first near the step before's.
fn lift_track(
    (s, body_kind, i): (&Spray, Option<Kind>, u32),
    (first, steps): (f32, u32),
    now: f32,
    pills: &Pills,
) -> Track {
    let (mut boxes, mut at) = (Vec::new(), Vec::new());
    let mut track = Track::default();
    let (mut before, mut thrown) = (0.0f32, [0; 2]);
    for k in 0..steps {
        let t = first + k as f32 * STEP;
        pills.swept(t - now, STEP, &mut at);
        if at.is_empty() {
            continue;
        }
        let mut hits = |n: f32| {
            let lifted = Spray {
                lift: Lift::of([(i, n)]),
                ..*s
            };
            boxes.clear();
            body_of(&lifted, body_kind, i, t, &mut boxes, &mut thrown);
            body_of(&lifted, body_kind, i, t + STEP, &mut boxes, &mut thrown);
            let air = |r: &Rect| [r[0] - AIR, r[1] - AIR, r[2] + AIR, r[3] + AIR];
            (boxes.iter()).any(|b| at.iter().any(|(_, p)| overlap(b, &air(p))))
        };
        if !hits(0.0) {
            before = 0.0;
            continue;
        }
        // Between a lift that hits (`lo`) and one that clears (`hi`).
        let (mut lo, mut hi) = (0.0, 1.0);
        if before > 0.0 {
            if hits(before) {
                lo = before;
                let up = (before + NEAR).min(1.0);
                if !hits(up) {
                    hi = up;
                }
            } else {
                hi = before;
                let down = (before - NEAR).max(0.0);
                if hits(down) {
                    lo = down;
                }
            }
        }
        while hi - lo > FINE {
            let mid = 0.5 * (lo + hi);
            if hits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        track.need(t, hi);
        before = hi;
    }
    track
}

/// A figure's way worked out again from `now` with `pills` laid anew
/// ([`lift_track`]), lifted as `was` has it now at least, easing down
/// from there: it never drops.
pub fn lift_again(
    figure: (&Spray, Option<Kind>, u32),
    on: (f32, f32),
    now: f32,
    pills: &Pills,
    was: &Track,
) -> Track {
    let first = on.0.max(now);
    let steps = ((on.1 - first) / STEP).ceil().max(0.0) as u32;
    let mut track = Track::default();
    track.need(now, was.at(now));
    let ahead = lift_track(figure, (first, steps), now, pills);
    track.needs.extend(ahead.needs);
    track
}

/// Each pill each figure is seen over and since when: the one rule of how
/// long a figure may cover a pill, as the frames find it and as the look
/// ahead does ([`Watch::breaks`]).
#[derive(Clone, Debug, Default)]
pub struct Watch {
    /// The figure, the pill, since when, when last seen over it.
    covers: Vec<(u32, u64, f32, f32)>,
}

impl Watch {
    /// Whether figure `i`, its body `boxes` at `time`, has covered one of
    /// the pills `at` then longer than `most` seconds at a stretch (counted
    /// from a step before it was first seen over it, so `most` none: over
    /// any at all), seen off it no longer than [`GAP`] between.
    pub fn breaks(
        &mut self,
        i: u32,
        (boxes, at): (&[Rect], &[(u64, Rect)]),
        time: f32,
        most: f32,
    ) -> bool {
        let mut broken = false;
        for (id, p) in at {
            if !boxes.iter().any(|b| overlap(b, p)) {
                continue;
            }
            let since = match self.covers.iter_mut().find(|c| c.0 == i && c.1 == *id) {
                Some(c) if (0.0..=GAP).contains(&(time - c.3)) => {
                    c.3 = time;
                    c.2
                }
                Some(c) => {
                    (c.2, c.3) = (time, time);
                    time
                }
                None => {
                    self.covers.push((i, *id, time, time));
                    time
                }
            };
            broken |= time - since + STEP > most + 1e-4;
        }
        self.covers.retain(|c| (0.0..=GAP).contains(&(time - c.3)));
        broken
    }
}

#[cfg(test)]
mod tests {
    use super::super::{flight, Flights, FRONT_MOST, LONGEST};
    use super::*;
    use crate::gui::stage::LaneMap;
    use crate::theme::Flight;

    /// The screen the flights come down over.
    const SCREEN: (f32, f32, f32, f32) = (0.0, 0.0, 1600.0, 900.0);

    /// Words on a lane going by at `speed` (pixels a second) at `now`:
    /// one every `every` seconds from the song's start, `long` seconds of
    /// the lane long, from `top` to `bottom` down (the disco balls' front
    /// one hangs about 180 to 300 down).
    fn pills(now: f64, speed: f32, (every, long): (f64, f64), (top, bottom): (f32, f32)) -> Pills {
        let lane = Lane {
            map: LaneMap::steady(speed),
            ..Lane::new(SCREEN, now)
        };
        let each = (0..400).map(|k| {
            let left = k as f64 * every;
            let (x0, x1) = (lane.x(left), lane.x(left + long));
            (k as u64, [x0, top, x1, bottom])
        });
        Pills::new((&lane, (SCREEN.0, SCREEN.2), 1), LONGEST, each)
    }

    /// A flight of disco balls at `clock`, over [`SCREEN`].
    fn disco(clock: f64, seed: u32) -> Spray {
        flight(Flight::DiscoBalls, (1600.0, 675.0), 108.0, clock, seed)
    }

    /// Flights of disco balls coming every while over words going by under
    /// where their front balls hang, laid every frame at 60 a second: never
    /// a ball in front over a word (its wire and glints too), never more
    /// than [`FRONT_MOST`] in front; the balls lifted out of the way and
    /// let down again, eased (a frame's lift never more than a smooth
    /// step's steepest from the one before), starting up before a word
    /// comes.
    #[test]
    fn a_ball_in_front_lifts_out_of_a_word_s_way_and_never_covers_it() {
        let mut flights = Flights::default();
        let (mut at, mut boxes) = (Vec::new(), Vec::new());
        let mut lifts: std::collections::HashMap<(u32, u32), f32> = Default::default();
        let (mut lifted, mut down, mut fronts) = (0, 0, 0);
        for frame in 0..60 * 40 {
            let clock = frame as f64 / 60.0;
            if frame % 132 == 0 {
                flights.add(disco(clock, 77 + frame as u32), SCREEN.2);
            }
            let words = pills(clock, 230.0, (1.1, 0.55), (220.0, 262.0));
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(clock, &words, (&mut under, &mut front, &mut over));
            words.at(0.0, &mut at);
            let now = clock as f32;
            let mut ahead = 0;
            for f in &flights.flying {
                let front = f.front(now);
                for (i, on, _) in f.showing() {
                    ahead += usize::from(front >> i & 1 == 1 && (on.0..on.1).contains(&now));
                }
            }
            assert!(ahead <= FRONT_MOST, "{ahead} in front at {clock}");
            for s in front.iter().filter(|s| s.kind == Kind::DiscoBalls) {
                for i in (0..3).filter(|i| s.shows >> i & 1 == 1) {
                    boxes.clear();
                    body(s, Some(Kind::DiscoBodies), i, now, &mut boxes);
                    fronts += usize::from(!boxes.is_empty());
                    for b in &boxes {
                        for (id, p) in &at {
                            assert!(!overlap(b, p), "ball {i} over word {id} at {clock}");
                        }
                    }
                    let lift = s.lift.of_figure(i);
                    let was = lifts.insert((s.seed, i), lift);
                    if let Some(was) = was {
                        let most = 1.5 / (LEAD * 60.0) + 1e-3;
                        assert!((lift - was).abs() <= most, "{was} to {lift} at {clock}");
                        down += usize::from(lift < was);
                    }
                    lifted += usize::from(lift > 0.0);
                }
            }
        }
        assert!(
            fronts > 600 && lifted > 100 && down > 20,
            "{fronts} {lifted} {down}"
        );
    }

    /// The lift starts up ahead of the word: [`LEAD`] before the first
    /// moment it must be up, it has not yet begun; by then, it is there.
    #[test]
    fn the_lift_starts_a_lead_ahead() {
        let mut track = Track::default();
        track.need(10.0, 0.6);
        track.need(10.0 + STEP, 0.7);
        assert_eq!(track.at(10.0 - LEAD - 0.01), 0.0);
        assert!(track.at(10.0 - LEAD * 0.5) > 0.2);
        assert!(track.at(10.0) >= 0.6 && track.at(10.0 + STEP) >= 0.7);
        assert!(track.at(10.0 + 2.0 * STEP + LEAD * 0.5) > 0.2);
        assert_eq!(track.at(10.0 + 2.0 * STEP + LEAD + 0.01), 0.0);
    }

    /// A figure that cannot be lifted, hanging over the words: a word going
    /// by slowly under it would be covered long (behind the stage), one
    /// going by fast only briefly (in front as it moves).
    #[test]
    fn a_figure_that_would_stay_over_a_word_goes_behind_one_crossing_stays() {
        for seed in [7, 4244, 0xBEEF] {
            let s = disco(10.0, seed);
            let on = (10.0 + 1.0, 10.0 + 5.0);
            let figure = (&s, Some(Kind::DiscoBodies), 0);
            // The words where it hangs.
            let y = crate::gui::particles::sprite(&s, 0, 13.0)
                .expect("down")
                .at
                .1;
            let band = (y - 21.0, y + 21.0);
            let slow = pills(10.0, 60.0, (2.0, 1.5), band);
            assert_eq!(way(figure, on, 10.0, &slow, false), Way::Behind, "{seed}");
            let fast = pills(10.0, 3000.0, (0.4, 0.02), band);
            assert_eq!(way(figure, on, 10.0, &fast, false), Way::Moves, "{seed}");
            let none = Pills::default();
            assert_eq!(way(figure, on, 10.0, &none, false), Way::Moves);
        }
    }

    /// Words come under crows in front that their flight was not decided
    /// with (the notes changed under the same layout): each found over
    /// one is behind the stage before it has covered it longer than
    /// [`COVER_MOST`].
    #[test]
    fn a_figure_found_over_a_word_it_did_not_see_coming_goes_behind() {
        let mut flights = Flights::default();
        // Flights enough for some of them in front (a third at most).
        for seed in [4244, 7, 0xBEEF] {
            flights.add(
                flight(Flight::Crows, (1600.0, 675.0), 108.0, 10.0, seed),
                SCREEN.2,
            );
        }
        let mut lay = |t: f64, words: &Pills| {
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(t, words, (&mut under, &mut front, &mut over));
            let ahead = flights
                .flying
                .iter()
                .map(|f| f.front(t as f32).count_ones());
            (front, ahead.sum::<u32>())
        };
        let none = Pills::default();
        let (front, ahead) = lay(10.0, &none);
        assert!(ahead != 0 && !front.is_empty(), "some in front");
        let (mut at, mut boxes) = (Vec::new(), Vec::new());
        let mut over: std::collections::HashMap<(u32, u32), usize> = Default::default();
        for frame in 1..60 * 4 {
            let t = 10.0 + f64::from(frame) / 60.0;
            // A wall of words over all the screen, said to be laid as before.
            let lane = Lane::new(SCREEN, t);
            let wall = [(0, [SCREEN.0, SCREEN.1, SCREEN.2, SCREEN.3])];
            let wall = Pills::new((&lane, (SCREEN.0, SCREEN.2), 0), LONGEST, wall);
            let (front, _) = lay(t, &wall);
            wall.at(0.0, &mut at);
            for s in &front {
                for i in (0..32).filter(|i| s.shows >> i & 1 == 1) {
                    boxes.clear();
                    body(s, None, i, t as f32, &mut boxes);
                    let covers = boxes.iter().any(|b| at.iter().any(|(_, p)| overlap(b, p)));
                    *over.entry((s.seed, i)).or_default() += usize::from(covers);
                }
            }
        }
        for (i, n) in &over {
            assert!(
                *n as f32 <= COVER_MOST * 60.0,
                "crow {i:?} over the wall {n} frames"
            );
        }
    }

    /// Each quad of every flight is thrown light (`Look::thrown`) all its
    /// life or never, as the look ahead takes it ([`body_of`]).
    #[test]
    fn a_quad_of_a_flight_is_thrown_light_all_its_life_or_never() {
        for row in super::super::ROWS {
            let s = flight(row.flight, (1600.0, 675.0), 108.0, 10.0, 4244);
            for kind in row.body.into_iter().chain([row.kind]) {
                let part = Spray { kind, ..s };
                for q in 0..QUADS {
                    let seen: std::collections::HashSet<bool> = (0..600)
                        .filter_map(|k| moved(&part, q, 10.0 + k as f32 * 0.02))
                        .map(|p| p.look.thrown())
                        .collect();
                    assert!(seen.len() <= 1, "{kind:?} quad {q}");
                }
            }
        }
    }
    /// A whole flight of disco balls decided against a dense song (a word
    /// every 0.3 seconds under where they hang): quick enough for a frame
    /// (timed in a release build).
    #[test]
    #[ignore = "timing budget; run via make bench-checks"]
    fn deciding_a_flight_over_a_dense_song_takes_under_two_milliseconds() {
        let words = pills(10.0, 230.0, (0.3, 0.25), (180.0, 320.0));
        let mut most = std::time::Duration::ZERO;
        let mut lifted = 0;
        for seed in [7, 4244, 0xBEEF, 91] {
            let mut flights = Flights::default();
            flights.add(disco(10.0, seed), SCREEN.2);
            let took = std::time::Instant::now();
            let (decision, _) = flights.decide(0, 10.0, &words);
            most = most.max(took.elapsed());
            lifted += decision
                .places
                .iter()
                .filter(|p| p.track().is_some())
                .count();
        }
        assert!(lifted > 0, "some lifted");
        eprintln!("deciding took {most:?} at most");
        #[cfg(not(debug_assertions))]
        assert!(most < std::time::Duration::from_millis(2), "{most:?}");
    }

    /// The words laid out anew under a ball lifted out of their way (the
    /// window resized): its way is worked out again, lifted from where it
    /// was, still clear of them, never in front where it was not.
    #[test]
    fn laid_out_anew_a_lifted_ball_finds_its_way_again() {
        let mut flights = Flights::default();
        flights.add(disco(10.0, 4244), SCREEN.2);
        let lay = |flights: &mut Flights, t: f64, words: &Pills| {
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(t, words, (&mut under, &mut front, &mut over));
            front
        };
        let laid_out = |t: f64, top: f32| {
            let lane = Lane {
                map: LaneMap::steady(230.0),
                ..Lane::new(SCREEN, t)
            };
            let each = (0..400).map(|k| {
                let left = k as f64 * 1.1;
                let (x0, x1) = (lane.x(left), lane.x(left + 0.55));
                (k as u64, [x0, top, x1, top + 42.0])
            });
            Pills::new((&lane, (SCREEN.0, SCREEN.2), top as u64), LONGEST, each)
        };
        lay(&mut flights, 10.0, &laid_out(10.0, 220.0));
        let front = flights.flying[0].front(10.0);
        assert!(front != 0, "some in front");
        let (mut at, mut boxes) = (Vec::new(), Vec::new());
        for frame in 1..60 * 6 {
            let t = 10.0 + frame as f64 / 60.0;
            // Laid out anew a second in, a pill lower.
            let words = laid_out(t, if frame < 60 { 220.0 } else { 250.0 });
            let drawn = lay(&mut flights, t, &words);
            words.at(0.0, &mut at);
            assert_eq!(
                flights.flying[0].front(t as f32) & !front,
                0,
                "never promoted"
            );
            for s in drawn.iter().filter(|s| s.kind == Kind::DiscoBalls) {
                for i in (0..3).filter(|i| s.shows >> i & 1 == 1) {
                    boxes.clear();
                    body(s, Some(Kind::DiscoBodies), i, t as f32, &mut boxes);
                    for b in &boxes {
                        assert!(at.iter().all(|(_, p)| !overlap(b, p)), "{i} at {t}");
                    }
                }
            }
        }
        assert_eq!(flights.flying[0].front(10.0), front, "none sent behind");
    }
}
