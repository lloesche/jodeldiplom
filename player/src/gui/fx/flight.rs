//! What comes down while the singing is at the top, as the theme has it
//! ([`crate::theme::Theme::flight`]): angels, ghosts ([`super::angels`]),
//! disco balls ([`super::disco`]), butterflies ([`super::butterflies`]),
//! beach balls ([`super::beach`]) or crows ([`super::crows`]), a flight
//! each while ([`flight`]), drawn
//! as its row of [`ROWS`] says. A flight comes as soon as the singing is to
//! be at the top (its glow's aim, not yet its eased strength), then one
//! every [`EVERY`]; sought back before the last, the next comes at once.
//!
//! Where a flight is drawn is decided here, one rule for every theme
//! ([`Flights`]): a theme picks only what its flight looks like. A flight
//! is figures (its angels, its balls, each with what it throws); each is
//! drawn behind the stage (under the lane, the bubbles and the lyrics,
//! over the backdrop) or in front of it, decided as its flight comes and
//! kept for its life, at most a third of the figures on the screen (every
//! flight's, round down) and never more than [`FRONT_MOST`] in front at
//! any time; one in front keeps off the words' pills ([`clear`]: lifted
//! out of their way where its motion can be, else crossing each
//! only briefly, or it is behind). Figures that hang (the disco balls)
//! never meet: each layer's in columns of their own, few for the screen's
//! width, one in front over one behind only clearly above it ([`apart`]).
//! Over the stage besides
//! goes only each flight's glitter ([`glitter`]): a few small, faint,
//! short-lived sparkles falling, for depth, held to one cap whatever the
//! flight ([`GLITTER_SPARKLES`] and the rest).
//!
//! A new flight is a row of [`ROWS`] and its motions (with which figure
//! each of their quads is of: [`crate::gui::particles::Motion::figure_of`]).

pub mod apart;
pub mod clear;

use super::{angels, beach, butterflies, crows, disco, At, Layer, Live, Out, Slot, Spec};
use crate::gui::particles::{Fade, Kind, Lift, Look, Spray, Sprite, ALL, FADE_OUT, MOTIONS, REST};
use crate::gui::sparks::{rand, TAU};
use crate::theme::Flight;
pub use clear::Pills;
use clear::{Track, Watch, Way};
use jodel_looks::math::mix3;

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

/// How a flight is drawn: the burst it comes down as (its light, or its
/// figures as they are), a burst of its own drawn before it in step with
/// it where it has more quads than a burst (its body: none, or its kind),
/// its glow (sRGB: the colour its bursts are drawn in) and its figures, as
/// a flight of it has them (whether they can be lifted out of a word's way
/// is its motion's: [`crate::gui::particles::Motion::lifts`]).
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// The flight.
    pub flight: Flight,
    /// The burst it comes down as.
    pub kind: Kind,
    /// Its body's burst.
    pub body: Option<Kind>,
    /// Its glow.
    pub glow: [f32; 3],
    /// Its figures.
    pub figures: fn(&Spray) -> Vec<Figure>,
}

/// Every flight's row, in [`Flight::ALL`]'s order.
pub const ROWS: [Row; 6] = [
    Row {
        flight: Flight::Angels,
        kind: Kind::Angels,
        body: None,
        glow: angels::GLOW,
        figures: angels::figures,
    },
    Row {
        flight: Flight::Ghosts,
        kind: Kind::Ghosts,
        body: None,
        glow: angels::GHOST,
        figures: angels::figures,
    },
    Row {
        flight: Flight::DiscoBalls,
        kind: Kind::DiscoBalls,
        body: Some(Kind::DiscoBodies),
        glow: disco::SILVER,
        figures: disco::figures,
    },
    Row {
        flight: Flight::Butterflies,
        kind: Kind::Butterflies,
        body: None,
        glow: butterflies::POLLEN,
        figures: butterflies::figures,
    },
    Row {
        flight: Flight::BeachBalls,
        kind: Kind::BeachBalls,
        body: Some(Kind::BeachBodies),
        glow: beach::SUN,
        figures: beach::figures,
    },
    Row {
        flight: Flight::Crows,
        kind: Kind::Crows,
        body: None,
        glow: crows::GLOW,
        figures: crows::figures,
    },
];

/// The longest any flight lasts, seconds: as far ahead as the pills' way
/// is looked at ([`Pills`]).
pub const LONGEST: f32 = {
    let (mut i, mut most) = (0, 0.0);
    while i < ROWS.len() {
        let life = MOTIONS[ROWS[i].kind as usize].life;
        if life > most {
            most = life;
        }
        i += 1;
    }
    most
};

impl Row {
    /// The row of `what`.
    pub fn of(what: Flight) -> &'static Row {
        &ROWS[what as usize]
    }

    /// The row of the flight that comes down as a burst of `kind`, if one
    /// does.
    fn coming_as(kind: Kind) -> Option<&'static Row> {
        ROWS.iter().find(|r| r.kind == kind)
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
    let row = Row::of(what);
    Spray {
        at: (width / 2.0, -size),
        half: (width * 0.45, height),
        start: clock as f32,
        drift: 0.0,
        size,
        seed,
        rgb: row.glow,
        kind: row.kind,
        ..Spray::PLAIN
    }
}

/// A figure of a flight (an angel, a ball, with what it throws): when it
/// is on the screen (seconds from its flight's start, from and to),
/// whether it may be drawn in front of the stage, and where it hangs if it
/// keeps to a column of the screen ([`apart`]: never meeting another that
/// does; none where it flies about).
#[derive(Clone, Copy, Debug)]
pub struct Figure {
    /// When it is on the screen.
    pub on: (f32, f32),
    /// Whether it may be in front.
    pub front: bool,
    /// Where it hangs.
    pub hangs: Option<apart::Hang>,
}

/// The figures of flight `s`, as its row has them (none where it is no
/// flight), each on the screen within the flight's life.
pub fn figures(s: &Spray) -> Vec<Figure> {
    let life = s.life();
    Row::coming_as(s.kind).map_or_else(Vec::new, |row| {
        ((row.figures)(s).into_iter())
            .map(|f| Figure {
                on: (f.on.0.clamp(0.0, life), f.on.1.clamp(0.0, life)),
                ..f
            })
            .collect()
    })
}

/// Where a figure of a flight is, as decided ([`Flights::decide`]).
#[derive(Clone, Debug, PartialEq)]
enum Place {
    /// Left without a place ([`apart`]): it never comes.
    Out,
    /// Behind the stage.
    Behind,
    /// In front of the stage, lifted out of the pills' way as its track
    /// has it, if it is.
    Front(Option<Track>),
    /// Hanging, it was in front (lifted as before) till `since` (the
    /// singing's time), then sent behind and, without a place there, fading
    /// out from where it is ([`FADE_OUT`]): it keeps its place in front
    /// till it is gone.
    Fading { since: f32, lift: Option<Track> },
}

impl Place {
    /// Whether it is drawn in front at `now`.
    fn in_front(&self, now: f32) -> bool {
        match self {
            Place::Front(_) => true,
            Place::Fading { since, .. } => now < *since,
            Place::Out | Place::Behind => false,
        }
    }

    /// Its lift's track, if it is lifted.
    fn track(&self) -> Option<&Track> {
        match self {
            Place::Front(lift) | Place::Fading { lift, .. } => lift.as_ref(),
            Place::Out | Place::Behind => None,
        }
    }

    /// Its time on the screen `on`, as it is: none left out, one fading
    /// only till it is gone.
    fn on(&self, on: (f32, f32)) -> Option<(f32, f32)> {
        match self {
            Place::Out => None,
            Place::Fading { since, .. } => Some((on.0, on.1.min(since + FADE_OUT))),
            Place::Behind | Place::Front(_) => Some(on),
        }
    }
}

/// How a flight's figures were decided: its seed as placed ([`apart`]),
/// when each figure is on the screen then (the singing's time, from and
/// to) and where each is ([`Place`]), what the pills were laid out from
/// then ([`Pills::layout`]) and when it was last changed (the singing's
/// time).
#[derive(Clone, Debug)]
struct Decision {
    seed: u32,
    on: Vec<(f32, f32)>,
    places: Vec<Place>,
    layout: Option<u64>,
    changed: f32,
}

/// A flight showing: its burst as it came, the width of the screen it
/// comes over, its body's kind, whether its motion can be lifted
/// ([`crate::gui::particles::Motion::lifts`]), how its figures were
/// decided (none yet: on the next frame laid), and what is seen of those
/// in front over the pills.
#[derive(Clone, Debug)]
struct Flying {
    spray: Spray,
    width: f32,
    body: Option<Kind>,
    lifts: bool,
    decision: Option<Decision>,
    watch: Watch,
}

impl Flying {
    /// Each of its figures with when it is on the screen, as it is (none
    /// left out, nor undecided).
    fn showing(&self) -> impl Iterator<Item = (u32, (f32, f32), &Place)> + '_ {
        (self.decision.iter()).flat_map(|d| {
            (d.on.iter().zip(&d.places).enumerate())
                .filter_map(|(i, (&on, p))| Some((i as u32, p.on(on)?, p)))
        })
    }

    /// Which of its figures are in front at `now` (none undecided).
    fn front(&self, now: f32) -> u32 {
        (self.showing())
            .filter(|(_, _, p)| p.in_front(now))
            .fold(0, |m, (i, _, _)| m | 1 << i)
    }

    /// What of it shows (nothing undecided): every figure that comes (one
    /// fading but for which no fade is free, [`Fade::SLOTS`], none), and
    /// what is no figure's.
    fn shows(&self) -> u32 {
        let Some(d) = &self.decision else {
            return 0;
        };
        let fade = self.fade();
        (d.places.iter().enumerate()).fold(ALL, |m, (i, p)| match p {
            Place::Fading { .. } if fade.from(i as u32).is_none() => m & !(1 << i),
            Place::Out => m & !(1 << i),
            _ => m,
        })
    }

    /// Which of its figures fade, and from when (seconds into it).
    fn fade(&self) -> Fade {
        (self
            .decision
            .iter()
            .flat_map(|d| d.places.iter().enumerate()))
        .fold(Fade::NONE, |fade, (i, p)| match p {
            Place::Fading { since, .. } => fade.with(i as u32, since - self.spray.start),
            _ => fade,
        })
    }

    /// Its burst as placed (its seed as decided), at `now` (the singing's
    /// time): its figures lifted as their tracks have it, those fading
    /// fading, showing what comes.
    fn at(&self, now: f32) -> Spray {
        let Some(d) = &self.decision else {
            return self.spray;
        };
        let tracks = d.places.iter().enumerate();
        let lift = tracks.filter_map(|(i, p)| Some((i as u32, p.track()?.at(now))));
        Spray {
            seed: d.seed,
            lift: Lift::of(lift),
            fade: self.fade(),
            shows: self.shows(),
            ..self.spray
        }
    }

    /// What its figures that hang and show claim ([`apart`]): each in the
    /// layer it holds its place in (one fading in front, till it is gone);
    /// but figure `but`.
    fn claims(&self, but: Option<u32>) -> Vec<apart::Claim> {
        let Some(d) = &self.decision else {
            return Vec::new();
        };
        let placed = Spray {
            seed: d.seed,
            ..self.spray
        };
        let showing: Vec<(u32, (f32, f32), &Place)> = self.showing().collect();
        let front = (showing.iter())
            .filter(|(_, _, p)| matches!(p, Place::Front(_) | Place::Fading { .. }))
            .fold(0, |m, (i, _, _)| m | 1 << i);
        (apart::claims(&placed, &d.on, front))
            .filter_map(|c| {
                let (_, on, _) = showing.iter().find(|s| s.0 == c.figure)?;
                (Some(c.figure) != but).then_some(apart::Claim { on: *on, ..c })
            })
            .collect()
    }
}

/// The most figures in front of the stage at once, every flight's.
pub const FRONT_MOST: usize = 2;

// Each figure in front may be lifted at once.
const _: () = assert!(FRONT_MOST <= Lift::SLOTS);

// A fade can start any time in any flight's life.
const _: () = assert!(LONGEST <= Fade::LATEST);

/// How far back the clock may step without it being a seek, seconds: the
/// singing's clock is what is heard less how late it is, and a nudge to
/// that lateness steps it back a little.
pub const SEEK: f32 = 0.25;

/// The flights showing, each figure's layer decided: one rule for every
/// flight. The clock as last laid.
#[derive(Clone, Debug, Default)]
pub struct Flights {
    flying: Vec<Flying>,
    clock: Option<f32>,
}

impl Flights {
    /// Flight `s` come over a screen `width` wide (those over by then
    /// forgotten, also those of a time sought away from: come more than
    /// [`SEEK`] after it): placed and its figures' layers decided on the
    /// first frame it is laid ([`Flights::lay`], [`Flights::decide`]).
    pub fn add(&mut self, s: Spray, width: f32) {
        self.flying.retain(|f| {
            let age = s.start - f.spray.start;
            (-SEEK..f.spray.life()).contains(&age)
        });
        let figures = figures(&s).len();
        debug_assert!(figures < REST as usize, "{:?}: {figures} figures", s.kind);
        let body = Row::coming_as(s.kind).and_then(|r| r.body);
        let lifts = (body.into_iter().chain([s.kind])).any(|k| MOTIONS[k as usize].lifts);
        self.flying.push(Flying {
            spray: s,
            width,
            body,
            lifts,
            decision: None,
            watch: Watch::default(),
        });
    }

    /// What the figures that hang of the flights decided claim, each in
    /// its layer ([`apart`]), but figure `but` (a flight's number, its
    /// figure's).
    fn claims(&self, but: Option<(usize, u32)>) -> Vec<apart::Claim> {
        (self.flying.iter().enumerate())
            .flat_map(|(k, f)| f.claims(but.filter(|b| b.0 == k).map(|b| b.1)))
            .collect()
    }

    /// Flight `k` decided at `now` (the singing's time) with the pills as
    /// laid then. First placed where any of its figures hang
    /// ([`apart::place`]): its seed tried again till each keeps clear of
    /// those showing, each that may be in front as one in front; any left
    /// without a place does not come. Then its layers: each that may be in
    /// front is, in their order, where for all its time on the screen at
    /// most a third of the figures on it (every flight's, round down) and at
    /// most [`FRONT_MOST`] would then be in front, and it keeps off the
    /// pills ([`clear::way`]: lifted where its motion can be, else crossing
    /// them only briefly); the others are behind. Kept for the flight's
    /// life (but one found over a pill too long): a flight come later only
    /// adds figures behind or is held to the same. With it, which of its
    /// figures that hang were placed in front but are behind after all (for
    /// [`Flights::keep_behind`]).
    fn decide(&self, k: usize, now: f32, pills: &Pills) -> (Decision, Vec<u32>) {
        let f = &self.flying[k];
        let mine = figures(&f.spray);
        let (seed, comes) = if mine.iter().any(|m| m.hangs.is_some()) {
            apart::place(&f.spray, &self.claims(None), apart::most(f.width))
        } else {
            (f.spray.seed, u32::MAX)
        };
        let spray = Spray { seed, ..f.spray };
        let mine = figures(&spray);
        let on: Vec<(f32, f32)> = (mine.iter())
            .map(|m| (spray.start + m.on.0, spray.start + m.on.1))
            .collect();
        let mut known: Vec<((f32, f32), bool)> = (self.flying.iter())
            .flat_map(|f| {
                let front = f.front(now);
                f.showing().map(move |(i, on, _)| (on, front >> i & 1 == 1))
            })
            .collect();
        let mut places: Vec<Place> = (0..mine.len())
            .map(|i| match comes >> i & 1 {
                0 => Place::Out,
                _ => Place::Behind,
            })
            .collect();
        // Where each of its figures that comes is among them.
        let mut slot = vec![0; mine.len()];
        for i in (0..mine.len()).filter(|&i| places[i] != Place::Out) {
            slot[i] = known.len();
            known.push((on[i], false));
        }
        let may = |i: usize| mine[i].front && comes >> i & 1 == 1;
        for (i, &(from, to)) in on.iter().enumerate().filter(|(i, _)| may(*i)) {
            let held = |t: f32| {
                let on = known.iter().filter(|((a, b), _)| (*a..*b).contains(&t));
                let (all, ahead) = on.fold((0, 1), |(n, m), (_, f)| (n + 1, m + usize::from(*f)));
                3 * ahead <= all && ahead <= FRONT_MOST
            };
            let moments = (known.iter()).flat_map(|((a, b), _)| [*a, *b]);
            if !(held(from) && moments.filter(|t| (from..to).contains(t)).all(held)) {
                continue;
            }
            let figure = (&spray, f.body, i as u32);
            places[i] = match clear::way(figure, (from, to), now, pills, f.lifts) {
                Way::Behind => continue,
                Way::Moves => Place::Front(None),
                Way::Lifted(track) => Place::Front(Some(track)),
            };
            known[slot[i]].1 = true;
        }
        let sent = (0..mine.len())
            .filter(|&i| may(i) && mine[i].hangs.is_some() && places[i] == Place::Behind)
            .map(|i| i as u32)
            .collect();
        let decision = Decision {
            seed,
            on,
            places,
            layout: pills.layout(),
            changed: now,
        };
        (decision, sent)
    }

    /// Figure `i` of flight `k`, one that hangs ([`apart`]) placed in front,
    /// behind the stage from `now` on (decided so, or found over a pill too
    /// long), lifted as `lift` has it: it stays behind where, unlifted (as
    /// it was placed to hang), it keeps clear as one behind; else, not yet
    /// down, it does not come, and down it fades out from where it is
    /// ([`FADE_OUT`]): never popping out, never meeting another as it goes
    /// (it keeps its place in front till it is gone).
    fn keep_behind(&mut self, (k, i): (usize, u32), lift: Option<Track>, now: f32) {
        let f = &self.flying[k];
        let Some(d) = &f.decision else { return };
        let placed = Spray {
            seed: d.seed,
            ..f.spray
        };
        let behind = apart::claims(&placed, &d.on, 0).find(|c| c.figure == i);
        let Some(c) = behind else { return };
        let mut looks = apart::LOOKS;
        let others = self.claims(Some((k, i)));
        let fits = lift.is_none() && c.fits(&others, apart::most(f.width), &mut looks);
        let Some(d) = self.flying[k].decision.as_mut() else {
            return;
        };
        d.changed = now;
        d.places[i as usize] = if fits {
            Place::Behind
        } else if now < c.on.0 {
            Place::Out
        } else {
            Place::Fading { since: now, lift }
        };
    }

    /// The flights at `clock` (the singing's time), with `pills` the words'
    /// pills as this frame lays them: those over forgotten (sought back,
    /// more than [`SEEK`], to before one was last changed, it is forgotten
    /// too: what was decided later holds no more; a nudge back keeps them
    /// all), those come since decided ([`Flights::decide`]); where the
    /// pills were laid out anew since a flight was decided, its lifted
    /// figures' ways worked out again from where they are (a figure behind
    /// stays behind); then each figure in front held to the rule as drawn
    /// ([`Watch`]): one found over a pill too long (lifted: over one at
    /// all) is behind from then on. Each that hangs placed in front but
    /// behind is held to its layer ([`Flights::keep_behind`]).
    fn settle(&mut self, clock: f64, pills: &Pills) {
        let now = clock as f32;
        let sought = self.clock.is_some_and(|c| now < c - SEEK);
        self.clock = Some(now);
        self.flying.retain(|f| {
            let age = now - f.spray.start;
            let later = f.decision.as_ref().is_some_and(|d| d.changed > now);
            (-SEEK..f.spray.life()).contains(&age) && !(sought && (age < 0.0 || later))
        });
        for k in 0..self.flying.len() {
            if self.flying[k].decision.is_none() {
                let (d, sent) = self.decide(k, now, pills);
                self.flying[k].decision = Some(d);
                // Each held to its layer before the next is placed.
                for i in sent {
                    self.keep_behind((k, i), None, now);
                }
            }
        }
        let (mut at, mut boxes) = (Vec::new(), Vec::new());
        pills.at(0.0, &mut at);
        let mut behind = Vec::new();
        for (k, f) in self.flying.iter_mut().enumerate() {
            let placed = Spray {
                lift: Lift::NONE,
                ..f.at(now)
            };
            let Some(d) = f.decision.as_mut() else {
                continue;
            };
            if pills.layout().is_some() && d.layout != pills.layout() {
                for (i, p) in d.places.iter_mut().enumerate() {
                    if let Place::Front(Some(track))
                    | Place::Fading {
                        lift: Some(track), ..
                    } = p
                    {
                        let figure = (&placed, f.body, i as u32);
                        *track = clear::lift_again(figure, d.on[i], now, pills, track);
                    }
                }
                d.layout = pills.layout();
            }
            let tracks = d.places.iter().enumerate();
            let lift = tracks.filter_map(|(i, p)| Some((i as u32, p.track()?.at(now))));
            let spray = Spray {
                lift: Lift::of(lift),
                ..placed
            };
            let hangs: Vec<bool> = figures(&placed).iter().map(|m| m.hangs.is_some()).collect();
            for i in 0..d.places.len() {
                let Place::Front(lift) = &d.places[i] else {
                    continue;
                };
                let lift = lift.clone();
                boxes.clear();
                clear::body(&spray, f.body, i as u32, now, &mut boxes);
                let most = if lift.is_some() {
                    0.0
                } else {
                    clear::COVER_MOST
                };
                if f.watch.breaks(i as u32, (&boxes, &at), now, most) {
                    d.changed = now;
                    match hangs[i] {
                        true => behind.push((k, i as u32, lift)),
                        false => d.places[i] = Place::Behind,
                    }
                }
            }
        }
        for (k, i, lift) in behind {
            self.keep_behind((k, i), lift, now);
        }
    }

    /// The flights at `clock` settled with `pills`, the words' pills as
    /// this frame lays them ([`Flights::settle`]), then laid where they
    /// are drawn: each flight's bursts (its body first, [`Row::body`]) with
    /// its figures behind into `under` (drawn under the stage, over the
    /// backdrop), with those in front into `front` (over the stage), each
    /// lifted as its track has it, and its glitter into `over` (the light
    /// over the stage).
    pub fn lay(
        &mut self,
        clock: f64,
        pills: &Pills,
        (under, front, over): (&mut Vec<Spray>, &mut Vec<Spray>, &mut Vec<Spray>),
    ) {
        self.settle(clock, pills);
        let now = clock as f32;
        for f in &self.flying {
            let spray = f.at(now);
            let ahead = f.front(now);
            for kind in f.body.into_iter().chain([f.spray.kind]) {
                let part = Spray { kind, ..spray };
                under.push(Spray {
                    shows: spray.shows & !ahead,
                    ..part
                });
                if ahead != 0 {
                    front.push(Spray {
                        shows: ahead,
                        ..part
                    });
                }
            }
            over.push(Spray {
                kind: Kind::Glitter,
                ..spray
            });
        }
    }
}

/// What of a flight may be drawn over the stage besides its figures in
/// front, whatever the flight: its glitter, sparkles alone (light, added:
/// never hiding what is under them), at most [`GLITTER_SPARKLES`] of them,
/// each at most [`GLITTER_HALF`] of the flight's size each way, at most
/// [`GLITTER_ALPHA`] strong and for at most [`GLITTER_EACH`] seconds.
pub const GLITTER_SPARKLES: u32 = 8;
/// How large each sparkle of the glitter is at most, a share of the
/// flight's size.
pub const GLITTER_HALF: f32 = 0.07;
/// How strong each is at most.
pub const GLITTER_ALPHA: f32 = 0.5;
/// How long each lasts at most, seconds.
pub const GLITTER_EACH: f32 = 1.2;
/// How long a flight's glitter lasts, in seconds: no flight's is shorter.
pub const GLITTER_LIFE: f32 = 6.0;

const _: () = {
    let mut i = 0;
    while i < ROWS.len() {
        let life = MOTIONS[ROWS[i].kind as usize].life;
        assert!(GLITTER_LIFE <= life);
        if let Some(body) = ROWS[i].body {
            assert!(
                MOTIONS[body as usize].life == life,
                "a body lasts as its light"
            );
        }
        i += 1;
    }
};

/// Quad `q` of flight `s`'s glitter, `age` seconds on: one of the
/// [`GLITTER_SPARKLES`] small sparkles falling over the stage, each a while
/// somewhere across the screen, twinkling, in the flight's glow; each held
/// to the cap.
pub fn glitter(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    if q >= GLITTER_SPARKLES {
        return None;
    }
    let life = GLITTER_EACH * (0.6 + 0.4 * r(0));
    let born = 0.6 + r(1) * (GLITTER_LIFE - GLITTER_EACH - 0.6);
    let d = age - born;
    if d <= 0.0 || d >= life {
        return None;
    }
    let u = d / life;
    let fall = s.size * (0.4 + 0.4 * r(2));
    let ray = s.size * GLITTER_HALF * (0.55 + 0.45 * r(3)) * (1.0 - 0.4 * u);
    Some(Sprite {
        at: (
            s.at.0 + (r(4) * 2.0 - 1.0) * s.band(),
            r(5) * s.screen_height() * 1.2 + fall * d,
        ),
        half: (ray, ray),
        alpha: GLITTER_ALPHA * (u * TAU / 2.0).sin() * (0.7 + 0.3 * (d * 16.0 + r(6) * TAU).sin()),
        rgb: mix3([1.0; 3], s.rgb, 0.5),
        look: Look::Sparkle,
        turn: r(7) * TAU + d,
    })
}

/// [`glitter`] in WGSL: for the particles' shader (which gives it `r`,
/// `Sp` and the looks' numbers).
pub fn wgsl() -> String {
    format!(
        "
const GLITTER_SPARKLES: u32 = {GLITTER_SPARKLES}u;
const GLITTER_HALF: f32 = {GLITTER_HALF:?};
const GLITTER_ALPHA: f32 = {GLITTER_ALPHA:?};
const GLITTER_EACH: f32 = {GLITTER_EACH:?};
const GLITTER_LIFE: f32 = {GLITTER_LIFE:?};
{GLITTER}"
    )
}

const GLITTER: &str = r"
fn glitter(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32) -> Sp {
    var o: Sp;
    if q >= GLITTER_SPARKLES {
        return o;
    }
    let life = GLITTER_EACH * (0.6 + 0.4 * r(seed, q, 0u));
    let born = 0.6 + r(seed, q, 1u) * (GLITTER_LIFE - GLITTER_EACH - 0.6);
    let d = age - born;
    if d <= 0.0 || d >= life {
        return o;
    }
    let u = d / life;
    let fall = size * (0.4 + 0.4 * r(seed, q, 2u));
    let ray = size * GLITTER_HALF * (0.55 + 0.45 * r(seed, q, 3u)) * (1.0 - 0.4 * u);
    o.at = vec2<f32>(
        at.x + (r(seed, q, 4u) * 2.0 - 1.0) * at.z,
        r(seed, q, 5u) * at.w * 1.2 + fall * d,
    );
    o.half = vec2<f32>(ray);
    o.alpha = GLITTER_ALPHA * sin(u * TAU / 2.0) * (0.7 + 0.3 * sin(d * 16.0 + r(seed, q, 6u) * TAU));
    o.rgb = mix(vec3<f32>(1.0), rgb, 0.5);
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 7u) * TAU + d;
    o.shows = 1u;
    return o;
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{Board, Fx, Music};
    use crate::gui::particles::{sprite, QUADS};
    use crate::gui::shine::Glow;
    use crate::gui::streak::Step;
    use crate::tiers::Tier;

    impl Flights {
        /// The figures on the screen at `t` and how many of them are in
        /// front.
        fn share(&self, t: f32) -> (usize, usize) {
            (self.flying.iter())
                .flat_map(|f| {
                    let front = f.front(t);
                    f.showing().map(move |(i, on, _)| (on, front >> i & 1))
                })
                .filter(|((a, b), _)| (*a..*b).contains(&t))
                .fold((0, 0), |(n, m), (_, f)| (n + 1, m + f as usize))
        }
    }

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

    /// Each flight is its row's burst in its row's glow; every flight has
    /// its row, in its order.
    #[test]
    fn each_flight_comes_down_as_its_own_burst() {
        for (i, what) in Flight::ALL.into_iter().enumerate() {
            let row = Row::of(what);
            assert_eq!(ROWS[i].flight, what);
            let s = flight(what, (1600.0, 675.0), 90.0, 10.0, 7);
            assert_eq!((s.kind, s.rgb, s.shows), (row.kind, row.glow, ALL));
            assert_eq!(s.at, (800.0, -90.0));
        }
    }

    /// Every flight's figures fit the bits a burst has for them, every
    /// quad of its bursts is one of them or none's, and each is on the
    /// screen within the flight's life; a body's figures are numbered as
    /// its light's (the first quad of each where the light's first is).
    #[test]
    fn every_flight_s_figures_fit_and_its_bursts_agree() {
        for row in ROWS {
            for seed in [7, 4244, 0xBEEF, 991_771] {
                let s = flight(row.flight, (3024.0, 1473.0), 235.0, 10.0, seed);
                let lives = (row.figures)(&s);
                assert!(!lives.is_empty() && lives.len() < REST as usize);
                for f in &lives {
                    assert!(
                        0.0 <= f.on.0 && f.on.0 < f.on.1 && f.on.1 <= s.life(),
                        "{f:?}"
                    );
                }
                for kind in row.body.into_iter().chain([row.kind]) {
                    let (of, _) = MOTIONS[kind as usize].figure_of.expect("its figures");
                    assert!((0..QUADS).all(|q| of(q).is_none_or(|i| (i as usize) < lives.len())));
                }
                let Some(body) = row.body else { continue };
                let t = 10.0 + s.life() * 0.5;
                for i in 0..lives.len() as u32 {
                    let first = |kind: Kind| {
                        let (of, _) = MOTIONS[kind as usize].figure_of.unwrap();
                        let q = (0..QUADS).find(|&q| of(q) == Some(i)).expect("a quad");
                        sprite(&Spray { kind, ..s }, q, t).map(|p| p.at)
                    };
                    assert_eq!(first(body), first(row.kind), "{:?} figure {i}", row.flight);
                }
            }
        }
    }

    /// Every flight's motions whose figures can be lifted
    /// ([`crate::gui::particles::Motion::lifts`]) do move them, each lifted
    /// all the way: a quad of it somewhere else in the middle of its time;
    /// those that cannot are where they were.
    #[test]
    fn a_lifting_motion_moves_its_figures_when_lifted() {
        let mut lifting = 0;
        for row in ROWS {
            let s = flight(row.flight, (1600.0, 675.0), 108.0, 10.0, 4244);
            let lives = (row.figures)(&s);
            for kind in row.body.into_iter().chain([row.kind]) {
                let lifts = MOTIONS[kind as usize].lifts;
                lifting += usize::from(lifts);
                for (i, f) in lives.iter().enumerate() {
                    let t = 10.0 + 0.5 * (f.on.0 + f.on.1);
                    let lifted = Spray {
                        kind,
                        lift: Lift::of([(i as u32, 1.0)]),
                        ..s
                    };
                    let moved = (0..QUADS).any(|q| {
                        let at = |s: &Spray| sprite(s, q, t).map(|p| p.at);
                        at(&lifted) != at(&Spray { kind, ..s })
                    });
                    assert_eq!(moved, lifts, "{kind:?} figure {i}");
                }
            }
        }
        assert!(lifting > 0, "some motion lifts");
    }

    /// A flight laid: its bursts (a body before what it is the body of)
    /// behind the stage with the figures not in front, in front with those
    /// that are, together every quad of it once; over it its glitter, one
    /// burst a flight.
    #[test]
    fn a_flight_is_laid_behind_the_stage_and_in_front_figure_by_figure() {
        for what in Flight::ALL {
            let row = Row::of(what);
            let s = flight(what, (1600.0, 675.0), 90.0, 10.0, 7);
            let mut flights = Flights::default();
            flights.add(s, 1600.0);
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(13.0, &Pills::default(), (&mut under, &mut front, &mut over));
            let kinds: Vec<Kind> = row.body.into_iter().chain([row.kind]).collect();
            assert_eq!(under.iter().map(|u| u.kind).collect::<Vec<_>>(), kinds);
            assert!(front.len() == kinds.len() || front.is_empty(), "{what:?}");
            for (k, u) in under.iter().enumerate() {
                let f = front.get(k).map_or(0, |f| f.shows);
                assert_eq!((u.shows & f, u.shows | f), (0, ALL), "{what:?}");
            }
            let glitter: Vec<Kind> = over.iter().map(|s| s.kind).collect();
            assert_eq!(glitter, [Kind::Glitter], "{what:?}");
            flights.lay(
                10.0 + f64::from(s.life()) + 0.1,
                &Pills::default(),
                (&mut under, &mut front, &mut over),
            );
            assert!(flights.flying.is_empty(), "over: forgotten");
        }
    }

    /// Flights coming every while and on top of each other, of every kind:
    /// at no moment are more than a third of the figures on the screen
    /// (round down), nor more than [`FRONT_MOST`], in front of the stage; each figure keeps its layer all
    /// its life; some are in front, a disco flight's only its high ball, a
    /// flight of butterflies' only its high one.
    #[test]
    fn at_most_a_third_of_the_figures_are_in_front_and_each_keeps_its_layer() {
        let mut flights = Flights::default();
        let mut layer = std::collections::HashMap::new();
        let mut most = 0;
        for frame in 0..60 * 40 {
            let clock = frame as f64 / 60.0;
            if frame % 132 == 0 || frame % 290 == 7 {
                let what = Flight::ALL[(frame / 7) % Flight::ALL.len()];
                let seed = 1000 + frame as u32 * 7;
                flights.add(flight(what, (3024.0, 1473.0), 235.0, clock, seed), 3024.0);
            }
            let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
            flights.lay(
                clock,
                &Pills::default(),
                (&mut under, &mut front, &mut over),
            );
            let (all, ahead) = flights.share(clock as f32);
            assert!(3 * ahead <= all, "{ahead} of {all} in front at {clock}");
            assert!(ahead <= FRONT_MOST, "{ahead} in front at {clock}");
            most = most.max(ahead);
            for f in &flights.flying {
                for i in 0..f.decision.as_ref().map_or(0, |d| d.on.len()) {
                    let fore = f.front(clock as f32) >> i & 1 == 1;
                    let was = *layer.entry((f.spray.start.to_bits(), i)).or_insert(fore);
                    assert_eq!(was, fore, "figure {i} changed its layer");
                    if fore && f.spray.kind == Kind::DiscoBalls {
                        assert_eq!(i, 0, "the high ball");
                    }
                    if fore && f.spray.kind == Kind::Butterflies {
                        assert_eq!(i, 0, "the high butterfly");
                    }
                }
            }
        }
        assert!(most >= 2, "{most}");
        assert!(layer.values().any(|f| !f) && layer.values().any(|f| *f));
    }

    /// Sought back, or on to another song: the flights of the time left
    /// count no more, so those coming then are held to the cap by what
    /// shows from then on.
    #[test]
    fn flights_of_a_time_sought_away_from_count_no_more() {
        for what in Flight::ALL {
            let mut flights = Flights::default();
            let at = |t: f64| flight(what, (3024.0, 1473.0), 235.0, t, (t * 1000.0) as u32);
            for t in [20.0, 5.0, 7.2, 9.4] {
                flights.add(at(t), 3024.0);
                let laid = (&mut Vec::new(), &mut Vec::new(), &mut Vec::new());
                flights.lay(t, &Pills::default(), laid);
                assert!(flights.flying.iter().all(|f| f.spray.start <= t as f32));
            }
            for frame in 0..60 * 12 {
                let t = 5.0 + frame as f32 / 60.0;
                let (all, ahead) = flights.share(t);
                assert!(
                    3 * ahead <= all,
                    "{what:?}: {ahead} of {all} in front at {t}"
                );
            }
        }
    }

    /// What goes over the stage stays under the cap, for any flight: small
    /// sparkles of light alone, few, faint, short-lived and falling.
    #[test]
    fn what_a_flight_draws_over_the_stage_stays_under_the_cap() {
        let mut shown = 0;
        for seed in [7, 4244, 0xBEEF, 991_771] {
            for what in Flight::ALL {
                let s = flight(what, (3024.0, 1473.0), 235.0, 10.0, seed);
                let mut flights = Flights::default();
                flights.add(s, 3024.0);
                let (mut under, mut front, mut over) = (Vec::new(), Vec::new(), Vec::new());
                flights.lay(10.0, &Pills::default(), (&mut under, &mut front, &mut over));
                let g = over[0];
                assert!(g.life() <= s.life());
                for q in 0..QUADS {
                    let mut seen = Vec::new();
                    for k in 0..600 {
                        let t = 10.0 + k as f32 * 0.01;
                        let Some(p) = sprite(&g, q, t) else { continue };
                        assert!(q < GLITTER_SPARKLES, "{q}");
                        assert_eq!(p.look, Look::Sparkle);
                        let most = GLITTER_HALF * g.size;
                        assert!(p.half.0 <= most && p.half.1 <= most);
                        assert!((0.0..=GLITTER_ALPHA).contains(&p.alpha), "{p:?}");
                        seen.push((t, p.at.1));
                        shown += 1;
                    }
                    if let [first, .., last] = seen[..] {
                        assert!(last.0 - first.0 <= GLITTER_EACH);
                        assert!(last.1 > first.1, "falling: {seen:?}");
                    }
                }
            }
        }
        assert!(shown > 100, "{shown}");
    }
}
