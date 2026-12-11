//! How each kind of burst moves ([`MOTIONS`]), its line by its code:
//! how long it lasts, its quads on the processor, its call and maths in
//! the shader, and bursts of it to hold the shader to; and how each look
//! of a quad is drawn ([`LOOKS`]).

use super::confetti;
use super::shards;
use super::{burst, scored, Kind, Look, Spray, Sprite, DRAW_SPARKLE, SCORED_LIFE};
use crate::gui::fx::crafts::Kit;
use crate::gui::fx::{
    angels, beach, butterflies, coins, crows, disco, flight, jackpot, slam, step_up,
};
use crate::view::bubbles::BURST;

/// How a kind of burst moves: how long it lasts, quad `q` of a burst
/// `age` seconds on (none where it does not show), the same in the shader
/// (called with `at`, `rgb`, `size`, `seed`, `q`, `age` and `drift`: how
/// far it has gone across) and its maths there, and bursts of it to hold
/// the shader to.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    /// The kind.
    pub kind: Kind,
    /// How long it lasts, in seconds.
    pub life: f32,
    /// Its quads.
    pub quad: fn(&Spray, u32, f32) -> Option<Sprite>,
    /// Its call in the shader.
    pub call: &'static str,
    /// Its WGSL (none: the particles' own, [`super::shader`]).
    pub wgsl: Option<fn() -> String>,
    /// Bursts of it for the shader's check.
    pub probes: &'static [Spray],
    /// Which figure quad `q` is of, where it is a flight's (its angels, its
    /// balls, each with what it throws: none, no figure's, [`super::REST`]),
    /// and the same in WGSL (an expression of `q`); none: it has none.
    pub figure_of: Option<FigureOf>,
    /// Whether its figures can be drawn back up out of a word's way: its
    /// maths reads their [`super::Spray::lift`] (and its call in the shader
    /// passes `lifts` on); a flight of it lifts each in front out of a
    /// pill's way ([`crate::gui::fx::flight::clear`]), any other one that
    /// would stay over a pill is behind the stage.
    pub lifts: bool,
    /// Whether any of its quads is of a look made in felt and clay
    /// ([`super::made`]): a burst of a kind that never makes one is passed
    /// over whole by [`crate::gui::fx::crafts::sprays`].
    pub makes: bool,
}

/// Which figure a quad is of, on the processor and in WGSL.
pub type FigureOf = (fn(u32) -> Option<u32>, &'static str);
/// How a quad of a look is drawn ([`How`]).
#[derive(Clone, Copy, Debug)]
pub struct Drawing {
    /// The look.
    pub look: Look,
    /// How it is drawn.
    pub how: How,
}

/// How a look is drawn: by the particles' pass (how far its quad reaches
/// each way from its middle, in WGSL from `half`, half its size, and
/// `turn`: room for its glow, and for a long one turned; the function that
/// draws it, called with the pixel, its middle, `half`, its turn and its
/// colour and how much it shows; and that function's WGSL), or made in
/// felt and clay on the stage ([`crate::gui::fx::crafts`]), its quad not
/// drawn by the pass at all.
#[derive(Clone, Copy, Debug)]
pub enum How {
    /// Drawn by the particles' pass.
    Drawn {
        /// How far its quad reaches.
        reach: &'static str,
        /// Its function's name.
        draw: &'static str,
        /// Its function.
        wgsl: &'static str,
    },
    /// Made in felt and clay.
    Made(Make),
}

/// How a made look's figure is made from its quad, into a kit.
pub type Make = fn(&Sprite, &mut Kit<'_>);

/// A look drawn by the particles' pass.
const fn drawn(look: Look, reach: &'static str, draw: &'static str, wgsl: &'static str) -> Drawing {
    Drawing {
        look,
        how: How::Drawn { reach, draw, wgsl },
    }
}

/// A look made in felt and clay.
const fn made(look: Look, make: Make) -> Drawing {
    Drawing {
        look,
        how: How::Made(make),
    }
}

/// Every look's drawing, by its code: a new look is a line here and its
/// function, both selected in the particles' shader by its code
/// ([`super::shader`]: `reach_of`, `draw_of`), or made in felt and clay.
pub const LOOKS: &[Drawing] = &[
    drawn(Look::Sparkle, "half + vec2<f32>(1.0)", "draw_sparkle", DRAW_SPARKLE),
    drawn(
        Look::Sheen,
        "half + vec2<f32>(half.y + 2.0)",
        "draw_sheen",
        shards::DRAW_SHEEN,
    ),
    drawn(
        Look::Shard,
        "vec2<f32>(half.x + half.y * 3.0 + 2.0)",
        "draw_shard",
        shards::DRAW_SHARD,
    ),
    drawn(
        Look::Drop,
        "vec2<f32>(half.x + 2.0)",
        "draw_drop",
        shards::DRAW_DROP,
    ),
    drawn(
        Look::Note,
        "vec2<f32>(length(half) * 1.5 + 2.0)",
        "draw_note",
        step_up::DRAW_NOTE,
    ),
    drawn(
        Look::Bit,
        "vec2<f32>(length(half) * 1.5 + 2.0)",
        "draw_bit",
        step_up::DRAW_BIT,
    ),
    made(Look::Angel, angels::made_angel),
    made(Look::Coin, jackpot::made_coin),
    made(Look::Gold, coins::made_gold),
    drawn(
        Look::Puff,
        "half * 1.5 + vec2<f32>(1.0)",
        "draw_puff",
        slam::DRAW_PUFF,
    ),
    made(Look::Ghost, angels::made_ghost),
    made(Look::DiscoBall, disco::made_ball),
    drawn(
        Look::Beam,
        // Its length and its width, turned.
        "abs(vec2<f32>(cos(turn), sin(turn))) * half.x + abs(vec2<f32>(sin(turn), cos(turn))) * half.y + vec2<f32>(2.0)",
        "draw_beam",
        disco::DRAW_BEAM,
    ),
    drawn(
        Look::DiscoGlint,
        "half + vec2<f32>(2.0)",
        "draw_discoglint",
        disco::DRAW_GLINT,
    ),
    made(Look::Wire, disco::made_wire),
    made(Look::Butterfly, butterflies::made),
    made(Look::BeachBall, beach::made_ball),
    drawn(
        Look::BeachGlow,
        "vec2<f32>(max(half.x, half.y) * 2.4) + vec2<f32>(3.0)",
        "draw_beachglow",
        beach::DRAW_GLOW,
    ),
    made(Look::Crow, crows::made),
    drawn(
        Look::CrowGlow,
        // Its glow reaches past its wings.
        "abs(half) * 1.45 + vec2<f32>(3.0)",
        "draw_crowglow",
        crows::DRAW_CROW_GLOW,
    ),
];
/// A probe: a burst of `kind` from `at` (`half` its size), `size` large,
/// scattered by `seed`, going across at `drift`, from 10 s.
const fn probe(kind: Kind, at: (f32, f32), half: (f32, f32), size: f32, seed: u32) -> Spray {
    Spray {
        at,
        half,
        start: 10.0,
        drift: 0.0,
        size,
        seed,
        rgb: [1.0, 0.75, 0.24],
        kind,
        ..Spray::PLAIN
    }
}

/// `s` with two of its figures lifted (the first most of the way, the
/// third a little: [`super::Lift`]).
const fn lifted(s: Spray) -> Spray {
    Spray {
        lift: super::Lift::steps([(0, 47_000), (2, 9_000)]),
        ..s
    }
}

/// `s` lifted ([`lifted`]) with two of its figures fading out (the
/// second from 3 s in, the third from 4.4 s: [`super::Fade`]).
const fn faded(s: Spray) -> Spray {
    Spray {
        fade: super::Fade::ticks([(1, 750), (2, 1100)]),
        ..lifted(s)
    }
}

/// `s` going across at `drift`.
const fn drifting(s: Spray, drift: f32) -> Spray {
    Spray { drift, ..s }
}

/// Every kind's motion, by its code.
pub const MOTIONS: &[Motion] = &[
    Motion {
        kind: Kind::Burst,
        makes: false,
        lifts: false,
        figure_of: None,
        life: BURST as f32,
        quad: burst,
        call: "burst(at, rgb, size, seed, q, age, drift)",
        wgsl: Some(shards::wgsl),
        probes: &[
            probe(Kind::Burst, (400.0, 300.0), (30.0, 4.0), 41.0, 7),
            drifting(
                probe(Kind::Burst, (180.0, 160.0), (84.0, 23.0), 94.0, 104_729),
                -150.0,
            ),
        ],
    },
    Motion {
        kind: Kind::Scored,
        makes: false,
        lifts: false,
        figure_of: None,
        life: SCORED_LIFE,
        quad: scored,
        call: "scored(at, rgb, size, seed, q, age, drift)",
        wgsl: None,
        probes: &[drifting(
            probe(Kind::Scored, (200.0, 330.0), (0.0, 0.0), 20.0, 4242),
            -150.0,
        )],
    },
    Motion {
        kind: Kind::StepUp,
        makes: false,
        lifts: false,
        figure_of: None,
        life: step_up::STEP_LIFE,
        quad: step_up::step_up,
        call: "step_up(at, size, seed, q, age, drift)",
        wgsl: Some(step_up::wgsl),
        probes: &[
            drifting(
                probe(Kind::StepUp, (600.0, 330.0), (0.0, 0.0), 20.0, 99),
                -150.0,
            ),
            probe(Kind::StepUp, (220.0, 200.0), (0.0, 0.0), 47.0, 31_337),
        ],
    },
    Motion {
        kind: Kind::Angels,
        makes: true,
        lifts: false,
        figure_of: Some(angels::FIGURE_OF),
        life: angels::ANGELS_LIFE,
        quad: angels::angel,
        call: "angel(at, rgb, size, seed, q, age)",
        wgsl: Some(angels::wgsl),
        probes: &[probe(
            Kind::Angels,
            (800.0, -90.0),
            (720.0, 675.0),
            90.0,
            4242,
        )],
    },
    Motion {
        kind: Kind::Jackpot,
        makes: true,
        lifts: false,
        figure_of: None,
        life: jackpot::JACKPOT_LIFE,
        quad: jackpot::coin,
        call: "coin(at, rgb, size, seed, q, age)",
        wgsl: Some(jackpot::wgsl),
        probes: &[probe(Kind::Jackpot, (900.0, 70.0), (0.0, 0.0), 30.0, 777)],
    },
    Motion {
        kind: Kind::Confetti,
        makes: false,
        lifts: false,
        figure_of: None,
        life: confetti::CONFETTI_LIFE,
        quad: confetti::piece,
        call: "confetti(at, rgb, size, seed, q, age)",
        wgsl: Some(confetti::wgsl),
        probes: &[probe(
            Kind::Confetti,
            (800.0, 0.0),
            (800.0, 900.0),
            20.0,
            5150,
        )],
    },
    Motion {
        kind: Kind::CoinFountain,
        makes: true,
        lifts: false,
        figure_of: None,
        life: coins::FOUNTAIN_LIFE,
        quad: coins::fountain,
        call: "coin_fountain(at, rgb, size, seed, q, age)",
        wgsl: Some(coins::fountain_wgsl),
        probes: &[probe(
            Kind::CoinFountain,
            (900.0, 600.0),
            (0.0, 0.0),
            34.0,
            4242,
        )],
    },
    Motion {
        kind: Kind::CoinRain,
        makes: true,
        lifts: false,
        figure_of: None,
        life: coins::RAIN_LIFE,
        quad: coins::rain,
        call: "coin_rain(at, rgb, size, seed, q, age)",
        wgsl: Some(coins::rain_wgsl),
        probes: &[
            probe(Kind::CoinRain, (1512.0, -60.0), (1512.0, 1964.0), 30.0, 99),
            probe(
                Kind::CoinRain,
                (1512.0, -60.0),
                (1512.0, 1964.0),
                30.0,
                99 + 0x9E37,
            ),
        ],
    },
    Motion {
        kind: Kind::CoinFlick,
        makes: true,
        lifts: false,
        figure_of: None,
        life: coins::FLICK_LIFE,
        quad: coins::flick,
        call: "coin_flick(at, rgb, size, seed, q, age)",
        wgsl: Some(coins::flick_wgsl),
        probes: &[
            probe(Kind::CoinFlick, (500.0, 500.0), (0.0, 0.0), 14.0, 7),
            probe(Kind::CoinFlick, (500.0, 500.0), (0.0, 0.0), 14.0, 8),
        ],
    },
    Motion {
        kind: Kind::CoinBurst,
        makes: true,
        lifts: false,
        figure_of: None,
        life: coins::BURST_LIFE,
        quad: coins::burst,
        call: "coin_burst(at, rgb, size, seed, q, age)",
        // In the rain's: they fall alike.
        wgsl: None,
        probes: &[probe(
            Kind::CoinBurst,
            (1512.0, -60.0),
            (1512.0, 1964.0),
            30.0,
            41,
        )],
    },
    Motion {
        kind: Kind::SlamDust,
        makes: false,
        lifts: false,
        figure_of: None,
        life: slam::DUST_LIFE,
        quad: slam::dust,
        call: "slam_dust(at, rgb, size, seed, q, age)",
        wgsl: Some(slam::dust_wgsl),
        probes: &[
            probe(Kind::SlamDust, (1512.0, 800.0), (420.0, 0.0), 32.0, 5),
            probe(Kind::SlamDust, (700.0, 400.0), (150.0, 0.0), 12.0, 77),
        ],
    },
    Motion {
        kind: Kind::Ghosts,
        makes: true,
        lifts: false,
        figure_of: Some(angels::FIGURE_OF),
        life: angels::ANGELS_LIFE,
        quad: angels::ghost,
        call: "ghost(at, rgb, size, seed, q, age)",
        wgsl: Some(angels::ghost_wgsl),
        probes: &[probe(
            Kind::Ghosts,
            (800.0, -90.0),
            (720.0, 675.0),
            90.0,
            4243,
        )],
    },
    Motion {
        kind: Kind::DiscoBalls,
        makes: false,
        lifts: true,
        figure_of: Some(disco::LIGHT_FIGURE_OF),
        life: disco::DISCO_LIFE,
        quad: disco::disco,
        call: "disco(at, rgb, size, seed, q, age, lifts)",
        wgsl: Some(disco::wgsl),
        probes: &[
            probe(Kind::DiscoBalls, (800.0, -90.0), (720.0, 675.0), 90.0, 4244),
            // Two of its balls lifted out of a word's way.
            lifted(probe(
                Kind::DiscoBalls,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4244,
            )),
            // And two fading out.
            faded(probe(
                Kind::DiscoBalls,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4244,
            )),
            probe(
                Kind::DiscoBalls,
                (1512.0, -120.0),
                (1360.0, 1473.0),
                120.0,
                77,
            ),
        ],
    },
    Motion {
        kind: Kind::DiscoBodies,
        makes: true,
        lifts: true,
        figure_of: Some(disco::BODY_FIGURE_OF),
        life: disco::DISCO_LIFE,
        quad: disco::bodies,
        call: "disco_bodies(at, rgb, size, seed, q, age, lifts)",
        // In the light's: the balls are the same.
        wgsl: None,
        probes: &[
            probe(
                Kind::DiscoBodies,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4244,
            ),
            lifted(probe(
                Kind::DiscoBodies,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4244,
            )),
            faded(probe(
                Kind::DiscoBodies,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4244,
            )),
            probe(
                Kind::DiscoBodies,
                (1512.0, -120.0),
                (1360.0, 1473.0),
                120.0,
                77,
            ),
        ],
    },
    Motion {
        kind: Kind::Glitter,
        makes: false,
        lifts: false,
        figure_of: None,
        life: flight::GLITTER_LIFE,
        quad: flight::glitter,
        call: "glitter(at, rgb, size, seed, q, age)",
        wgsl: Some(flight::wgsl),
        probes: &[
            probe(Kind::Glitter, (800.0, -90.0), (720.0, 675.0), 90.0, 4244),
            probe(Kind::Glitter, (1512.0, -235.0), (1360.0, 1473.0), 235.0, 77),
        ],
    },
    Motion {
        kind: Kind::Butterflies,
        makes: true,
        lifts: false,
        figure_of: Some(butterflies::FIGURE_OF),
        life: butterflies::BUTTERFLIES_LIFE,
        quad: butterflies::butterfly,
        call: "butterfly(at, rgb, size, seed, q, age)",
        wgsl: Some(butterflies::wgsl),
        probes: &[
            probe(
                Kind::Butterflies,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4245,
            ),
            probe(
                Kind::Butterflies,
                (1512.0, -120.0),
                (1360.0, 1473.0),
                120.0,
                78,
            ),
        ],
    },
    Motion {
        kind: Kind::BeachBalls,
        makes: false,
        lifts: false,
        figure_of: Some(beach::LIGHT_FIGURE_OF),
        life: beach::BEACH_LIFE,
        quad: beach::beach,
        call: "beach(at, rgb, size, seed, q, age)",
        wgsl: Some(beach::wgsl),
        probes: &[
            probe(Kind::BeachBalls, (800.0, -90.0), (720.0, 675.0), 90.0, 4244),
            probe(
                Kind::BeachBalls,
                (1512.0, -120.0),
                (1360.0, 1473.0),
                120.0,
                77,
            ),
        ],
    },
    Motion {
        kind: Kind::BeachBodies,
        makes: true,
        lifts: false,
        figure_of: Some(beach::BODY_FIGURE_OF),
        life: beach::BEACH_LIFE,
        quad: beach::bodies,
        call: "beach_bodies(at, rgb, size, seed, q, age)",
        // In the light's: the balls are the same.
        wgsl: None,
        probes: &[
            probe(
                Kind::BeachBodies,
                (800.0, -90.0),
                (720.0, 675.0),
                90.0,
                4244,
            ),
            probe(
                Kind::BeachBodies,
                (1512.0, -120.0),
                (1360.0, 1473.0),
                120.0,
                77,
            ),
        ],
    },
    Motion {
        kind: Kind::Crows,
        makes: true,
        lifts: false,
        figure_of: Some(crows::FIGURE_OF),
        life: crows::CROW_LIFE,
        quad: crows::crows,
        call: "crows(at, rgb, size, seed, q, age)",
        wgsl: Some(crows::wgsl),
        probes: &[
            probe(Kind::Crows, (800.0, -90.0), (720.0, 675.0), 90.0, 4245),
            probe(Kind::Crows, (1512.0, -120.0), (1360.0, 1473.0), 120.0, 78),
        ],
    },
];
