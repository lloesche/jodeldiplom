//! Bursts on the GPU: a bubble bursting (once it has overfilled it tears,
//! its liquid splashing out, [`shards`]) and its
//! sparkles flying off, a word scored throwing sparks, and the effects' bursts
//! (a step up, the jackpot, the angels, the coins: [`super::fx`]). The bubbles
//! themselves, their liquid and their overfilling are the stage's
//! ([`crate::gui::stage::gpu`]). The processor hands the GPU one small record a
//! burst ([`Spray`], [`Packed`]: where, when on the singing's clock, a
//! seed, a [`Kind`]), and the time each frame; the vertex shader works out
//! every particle from (seed, its index, its age) in closed form (out,
//! falling, slowing, shrinking, fading), drawn as instanced quads,
//! [`QUADS`] a burst. Nothing of it is stepped or rasterised on the
//! processor.
//!
//! Each kind moves as its line of [`MOTIONS`] says: how long it lasts, its
//! maths on the processor ([`sprite`], the shader's reference, held to it
//! on the GPU from the line's probes: `super::shader_check`) and its call
//! in the shader ([`shader`], which is given their numbers); each quad is
//! drawn as its look's line of [`LOOKS`] says. Where there is no GPU (the
//! software window, the tests' pixmaps) the bursts are not drawn: a
//! bubble burst is simply gone.

pub mod confetti;
pub mod dresses;
mod fade;
pub mod flight;
mod lift;
mod motions;
pub mod shards;

pub use dresses::{Dress, Worn, DRESSES};
pub use fade::{Fade, FADE_OUT};
pub use lift::Lift;
pub use motions::{Drawing, FigureOf, How, Make, Motion, LOOKS, MOTIONS};

use super::fx::Music;
use super::sparks::{rand, TAU, WHITE};
use crate::gui::stage::gpu::{Screen, SCREEN_BYTES};
use crate::view::bubbles::BURST;
use jodel_looks::math::mix3;
use shards::{DROPS, FIRST_DROP, FIRST_SHARD};

/// The sparkles a bubble throws.
pub const BUBBLE_SPARKS: u32 = 5;
/// The quads of a burst: a bubble's sheen, its sparkles, the bits of its
/// skin, then the drops of its liquid; a word scored's sparks; a step up's
/// pieces (all of them).
pub const QUADS: u32 = 32;
/// How long a word scored throws sparks for, at most, in seconds.
pub const SCORED_LIFE: f32 = 1.1;
/// How far a word scored's sparks fly.
const SPREAD: f32 = 1.4;

/// What a burst is: its line in [`MOTIONS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A bubble bursting: tearing, its liquid splashing out, a sheen
    /// fading where it was, sparkles.
    Burst,
    /// A word scored: sparks out every way.
    Scored,
    /// The streak a level up: stars, notes and rainbow bits shot out from
    /// the playhead ([`super::fx::step_up`]).
    StepUp,
    /// A flight of angels descending, the singing Diva
    /// ([`super::fx::angels`]).
    Angels,
    /// A jackpot of coins and stars, a phrase Diva
    /// ([`super::fx::jackpot`]).
    Jackpot,
    /// A shower of confetti, a new best
    /// ([`confetti::piece`]).
    Confetti,
    /// A fountain of gold coins out of the playhead
    /// ([`super::fx::coins::fountain`]).
    CoinFountain,
    /// Gold coins raining down the screen ([`super::fx::coins::rain`]).
    CoinRain,
    /// A coin or two flicked up out of a word hit
    /// ([`super::fx::coins::flick`]).
    CoinFlick,
    /// A burst of gold coins down the screen on a beat
    /// ([`super::fx::coins::burst`]).
    CoinBurst,
    /// The dust and sparkles a word slammed down throws up
    /// ([`super::fx::slam::dust`]).
    SlamDust,
    /// A flight of ghosts descending, the angels in Halloween
    /// ([`super::fx::angels::ghost`]).
    Ghosts,
    /// A flight of disco balls' light: their glints and the rays they
    /// throw, the angels in Classic ([`super::fx::disco::disco`]).
    DiscoBalls,
    /// The same flight's bodies, drawn before its light: the balls'
    /// mirrors, their wires and the spots they cast
    /// ([`super::fx::disco::bodies`]).
    DiscoBodies,
    /// A flight's glitter: the few small sparkles falling over the stage,
    /// held to one cap for every flight ([`super::fx::flight::glitter`]).
    Glitter,
    /// A flight of butterflies fluttering across, Spring's
    /// ([`super::fx::butterflies::butterfly`]).
    Butterflies,
    /// A flight of beach balls' light, Summer's flight: the sun off them
    /// and the sparkles they kick up landing ([`super::fx::beach::beach`]).
    BeachBalls,
    /// The same flight's bodies, drawn before its light: the balls
    /// themselves, bouncing and spinning ([`super::fx::beach::bodies`]).
    BeachBodies,
    /// A flight of crows, each with the low sun's glow round it, Fall's
    /// ([`super::fx::crows::crows`]).
    Crows,
}

impl Kind {
    /// How many there are: a line of [`MOTIONS`] each.
    pub const COUNT: usize = MOTIONS.len();

    /// As the shader takes it: its line in [`MOTIONS`].
    pub fn code(self) -> u32 {
        self as u32
    }
}

/// A burst: what it bursts from at its start (its middle in window
/// pixels, half its width and height), when it starts (seconds, the
/// singing's clock), how fast what it bursts from goes across (pixels a
/// second: a lane's), its size (the text's or the pill's height), its
/// seed, its colour (sRGB), its kind, its dress and which of its figures
/// it shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spray {
    /// Its middle.
    pub at: (f32, f32),
    /// Half its width and height.
    pub half: (f32, f32),
    /// When it starts.
    pub start: f32,
    /// How fast it goes across.
    pub drift: f32,
    /// Its size.
    pub size: f32,
    /// Its seed (24 bits are taken).
    pub seed: u32,
    /// Its colour.
    pub rgb: [f32; 3],
    /// What it is: how it moves.
    pub kind: Kind,
    /// What its coins are drawn as: its line in [`DRESSES`] (0: as they
    /// move, [`dresses::PLAIN`]).
    pub dress: u8,
    /// Which of its quads it shows, a bit a figure (a flight's angels, its
    /// balls, each with what it throws: [`Motion::figure_of`]; [`REST`]
    /// what is no figure's): [`ALL`] but where a flight is drawn in two
    /// layers ([`super::fx::flight::Flights`]).
    pub shows: u32,
    /// How far each of at most two of its figures is drawn back up out of
    /// a word's way ([`Lift`]; none but a flight's whose figures can be).
    pub lift: Lift,
    /// Which of its figures fade out, and from when ([`Fade`]; none but a
    /// flight's taken away while they show).
    pub fade: Fade,
}

/// Every figure of a burst and the rest: the whole of it.
pub const ALL: u32 = u32::MAX;
/// The bit of what of a burst is no figure's (a flight's spots of light,
/// any other burst's quads), in [`Spray::shows`]; a flight's figures are
/// fewer.
pub const REST: u32 = 31;

/// A [`Spray`] as the GPU takes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Packed {
    at: [f32; 4],
    motion: [f32; 4],
    color: [f32; 4],
    /// Whole numbers: `x` what of it shows, `y` and `z` its figures lifted
    /// ([`Lift`]); `w` its figures fading ([`Fade`]). Its dress stays here: the pass never
    /// dresses a quad (a dressed one is made, [`made`]).
    whole: [u32; 4],
}

impl Spray {
    /// What a burst is made from where it says no more (`..Spray::PLAIN`):
    /// undressed, every figure of it shown, none lifted nor fading (the rest nothing:
    /// at the corner, now, of no size, white, a bubble's).
    pub const PLAIN: Spray = Spray {
        at: (0.0, 0.0),
        half: (0.0, 0.0),
        start: 0.0,
        drift: 0.0,
        size: 0.0,
        seed: 0,
        rgb: [1.0; 3],
        kind: Kind::Burst,
        dress: 0,
        shows: ALL,
        lift: Lift::NONE,
        fade: Fade::NONE,
    };

    /// As the GPU takes it.
    pub fn packed(&self) -> Packed {
        Packed {
            at: [self.at.0, self.at.1, self.half.0, self.half.1],
            motion: [self.start, self.drift, self.size, self.seed24() as f32],
            color: [
                self.rgb[0],
                self.rgb[1],
                self.rgb[2],
                self.kind.code() as f32,
            ],
            whole: [self.shows, self.lift.0[0], self.lift.0[1], self.fade.0],
        }
    }

    /// Whether it shows quad `q`: the figure the quad is of
    /// ([`Motion::figure_of`]; what is no figure's is [`REST`]'s) among its
    /// [`Spray::shows`].
    pub fn draws(&self, q: u32) -> bool {
        self.shows >> self.figure(q) & 1 == 1
    }

    /// The figure quad `q` is of ([`Motion::figure_of`]; [`REST`] what is
    /// no figure's).
    fn figure(&self, q: u32) -> u32 {
        (MOTIONS[self.kind.code() as usize].figure_of)
            .and_then(|(of, _)| of(q))
            .unwrap_or(REST)
    }

    /// Its seed as the GPU has it (a float holds 24 bits exactly).
    fn seed24(&self) -> u32 {
        self.seed & 0xFF_FFFF
    }

    /// What falls over the whole screen (a shower of confetti, a flight
    /// of angels) starts in a band this many pixels each way across its
    /// middle (kept in `half.0`).
    pub fn band(&self) -> f32 {
        self.half.0
    }

    /// The screen's height it falls through (kept in `half.1`; the shaders
    /// read it as `at.w`).
    pub fn screen_height(&self) -> f32 {
        self.half.1
    }

    /// Whether its kind makes any of its quads in felt and clay
    /// ([`Motion::makes`]).
    pub fn makes(&self) -> bool {
        MOTIONS[self.kind.code() as usize].makes
    }

    /// How long it lasts, in seconds.
    pub fn life(&self) -> f32 {
        MOTIONS[self.kind.code() as usize].life
    }

    /// Whether it shows at `time` (none before its start: sought back), as
    /// the GPU has the time (a float: a burst made at a moment shows then).
    pub fn alive(&self, time: f64) -> bool {
        let age = time as f32 - self.start;
        (0.0..self.life()).contains(&age)
    }
}

/// How a quad of a burst is drawn: its line in [`LOOKS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// A four-pointed sparkle, light.
    Sparkle,
    /// The wet sheen a bubble leaves: light.
    Sheen,
    /// A bit of its skin: an arc, over.
    Shard,
    /// A drop of its liquid: an ellipse along its way, over.
    Drop,
    /// A note (a step up's): a head, its stem and a flag, over.
    Note,
    /// A rainbow bit (a step up's): a small bar, over.
    Bit,
    /// An angel, its wings beating: light.
    Angel,
    /// A gold coin, spinning: light.
    Coin,
    /// A solid gold coin spinning on its edge, glinting: over.
    Gold,
    /// A soft puff of dust: over.
    Puff,
    /// A little sheet ghost, its hem waving: light.
    Ghost,
    /// A mirror ball spinning, its mirrors and seams: over.
    DiscoBall,
    /// A beam of light along its turn, widening from its start: light.
    Beam,
    /// A mirror ball's glints as it spins: light.
    DiscoGlint,
    /// A straight wire along its turn: over.
    Wire,
    /// A butterfly, its wings as open as its quad is wide: over, a soft
    /// halo light.
    Butterfly,
    /// A beach ball of six gores rolling, squashed as it lands: over.
    BeachBall,
    /// The sun's light off a beach ball, from its surface out: light.
    BeachGlow,
    /// A crow, its wings where its turn says: over.
    Crow,
    /// The low sun's glow round a crow: light.
    CrowGlow,
    /// A look of a dress ([`DRESSES`]): the dress's line, the look's place
    /// among its looks; made as the dress says ([`Worn`]).
    Dressed(u8, u8),
}

impl Look {
    /// Whether it is light thrown off a figure (a sparkle, a sheen, a ray,
    /// the glow round a ball or a crow), not the figure itself: what may
    /// cross a word ([`crate::gui::fx::flight::clear`]).
    pub fn thrown(self) -> bool {
        matches!(
            self,
            Look::Sparkle | Look::Sheen | Look::Beam | Look::BeachGlow | Look::CrowGlow
        )
    }

    /// Its line in [`LOOKS`] (a dress's look has none: it is a dress's,
    /// made, [`made`]); held to the table by
    /// `every_kind_moves_and_every_look_is_drawn_by_its_own_line`.
    fn line(self) -> Option<usize> {
        Some(match self {
            Look::Sparkle => 0,
            Look::Sheen => 1,
            Look::Shard => 2,
            Look::Drop => 3,
            Look::Note => 4,
            Look::Bit => 5,
            Look::Angel => 6,
            Look::Coin => 7,
            Look::Gold => 8,
            Look::Puff => 9,
            Look::Ghost => 10,
            Look::DiscoBall => 11,
            Look::Beam => 12,
            Look::DiscoGlint => 13,
            Look::Wire => 14,
            Look::Butterfly => 15,
            Look::BeachBall => 16,
            Look::BeachGlow => 17,
            Look::Crow => 18,
            Look::CrowGlow => 19,
            Look::Dressed(..) => return None,
        })
    }

    /// As the shader takes it: its line in [`LOOKS`] (a dress's look has
    /// none: the shader never dresses a quad, every dressed look being
    /// made, [`made`]).
    pub fn code(self) -> Option<u32> {
        self.line().map(|i| i as u32)
    }
}

/// How a quad of look `look` is made in felt and clay
/// ([`crate::gui::fx::crafts`]), where it is made (a dress's every look; a
/// line of [`LOOKS`] that says so); none where the particles' pass draws
/// it.
pub fn made(look: Look) -> Option<Make> {
    if let Look::Dressed(d, i) = look {
        return Some(DRESSES[usize::from(d)].looks[usize::from(i)].made);
    }
    match LOOKS[look.line()?].how {
        How::Made(make) => Some(make),
        How::Drawn { .. } => None,
    }
}
/// What a quad of a burst is at a moment: its middle, half its size (a
/// sparkle: its rays' length both; a bit of skin: half its length and half
/// its thickness; a drop: half its length and its radius), how much it
/// shows (0 to 1), its colour, how it is drawn, and how it is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sprite {
    /// Its middle, window pixels.
    pub at: (f32, f32),
    /// Half its width and height.
    pub half: (f32, f32),
    /// How much it shows.
    pub alpha: f32,
    /// Its colour, sRGB.
    pub rgb: [f32; 3],
    /// How it is drawn.
    pub look: Look,
    /// Its turn, radians.
    pub turn: f32,
}

/// Quad `q` of `s` at `time` (the singing's clock), in its dress, none
/// where it does not show.
pub fn sprite(s: &Spray, q: u32, time: f32) -> Option<Sprite> {
    let sprite = moved(s, q, time)?;
    Some(dresses::dress(s.dress, sprite, s.seed, q))
}

/// Quad `q` of `s` at `time` as it moves, before its dress: the
/// shader's maths ([`shader`]) on the processor (the shader never dresses
/// a quad: a dressed one is made, [`made`]).
pub fn moved(s: &Spray, q: u32, time: f32) -> Option<Sprite> {
    let age = time - s.start;
    if age < 0.0 || age >= s.life() || q >= QUADS || !s.draws(q) {
        return None;
    }
    let shows = s.fade.of_figure(s.figure(q), age);
    if shows <= 0.0 {
        return None;
    }
    let sprite = (MOTIONS[s.kind.code() as usize].quad)(s, q, age)?;
    Some(Sprite {
        alpha: sprite.alpha * shows,
        ..sprite
    })
}

/// The sparks of a word scored (and a quad none).
const SCORED_SPARKS: u32 = 24;

const _: () = assert!(FIRST_DROP + DROPS <= QUADS && SCORED_SPARKS <= QUADS);

/// Quad `q` of bubble `s` `age` seconds into its burst: its sheen, a
/// sparkle, a bit of its skin or a drop of its liquid.
fn burst(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    match q {
        0 => shards::sheen(s, age),
        q if q < FIRST_SHARD => sparkle(s, q, age),
        q if q < FIRST_DROP => shards::shard(s, q, age),
        q if q < FIRST_DROP + DROPS => shards::drop(s, q, age),
        _ => None,
    }
}

/// Quad `q` of word scored `s` `age` seconds on: a spark (the first and
/// those past [`SCORED_SPARKS`] none).
fn scored(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    (q > 0 && q < SCORED_SPARKS)
        .then(|| spark(s, q, age))
        .flatten()
}

/// Sparkle `q` of bubble `s` `age` seconds into its burst: up and out
/// off it, slowing, shrinking, twinkling and fading.
fn sparkle(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    let (x, y, hw, size) = (s.at.0, s.at.1, s.half.0, s.size);
    let t = age / BURST as f32;
    let fly = 1.0 - (1.0 - t).powi(3);
    let sx = x - hw + r(0) * 2.0 * hw;
    let (vx, vy) = ((r(1) - 0.5) * 1.6, -(0.35 + 0.65 * r(2)));
    let reach = size * (0.35 + 0.45 * r(3));
    let ray = size * (0.12 + 0.1 * r(4)) * (1.0 - 0.6 * t);
    Some(Sprite {
        at: (sx + vx * reach * fly + s.drift * age, y + vy * reach * fly),
        half: (ray, ray),
        alpha: (1.0 - t).powf(1.3) * (0.7 + 0.3 * (t * 22.0 + r(5) * TAU).sin()),
        rgb: mix3(WHITE, s.rgb, 0.4),
        look: Look::Sparkle,
        turn: r(6) * TAU,
    })
}

/// Spark `q` of word scored `s` `age` seconds on: out every way, slowing,
/// shrinking, twinkling and fading, each in its own time.
fn spark(s: &Spray, q: u32, age: f32) -> Option<Sprite> {
    let r = |j: u32| rand(s.seed, q, j);
    let (x, y, size, spread) = (s.at.0, s.at.1, s.size, SPREAD);
    let t = age / (0.4 + 0.7 * r(4));
    if t >= 1.0 {
        return None;
    }
    let (vx, vy) = (
        (r(2) - 0.65) * size * 4.0 * spread,
        (r(3) - 0.5) * size * 4.0 * spread,
    );
    let slow = (1.0 - (-2.4 * age).exp()) / 2.4;
    let ray = size * (0.35 + 0.65 * r(5)) * (0.45 + 0.55 * (1.0 - t));
    Some(Sprite {
        at: (
            x + (r(0) - 0.5) * size * 0.6 + vx * slow + s.drift * age,
            y + (r(1) - 0.5) * size * 0.6 + vy * slow,
        ),
        half: (ray, ray),
        alpha: (1.0 - t).powf(1.2) * (0.6 + 0.4 * (age * 26.0 + r(6) * TAU).sin()),
        rgb: if r(7) < 0.3 { [1.0, 0.97, 0.88] } else { s.rgb },
        look: Look::Sparkle,
        turn: r(8) * TAU + (r(9) - 0.5) * 6.0 * age,
    })
}

/// The particles' shader: [`SHADER`] given [`sprite`]'s numbers, each
/// kind's life, call and maths from its line of [`MOTIONS`] (`life_of`,
/// `motion_of`), and each look's reach, drawing and code from its line of
/// [`LOOKS`] (`LOOK_` and its name, `reach_of`, `draw_of`). One pipeline
/// draws every look: a quad's look is the same over its pixels, so the
/// fragment shader's choice of drawing is one branch (PERFORMANCE.md).
pub fn shader() -> String {
    let each = |what: &dyn Fn(&Motion) -> String| -> String {
        (MOTIONS.iter().enumerate())
            .map(|(k, m)| format!("    if k == {k}u {{\n        return {};\n    }}\n", what(m)))
            .collect()
    };
    let lives = each(&|m| format!("{:?}", m.life));
    let calls = each(&|m| m.call.to_owned());
    let figures = each(&|m| m.figure_of.map_or("REST", |f| f.1).to_owned());
    let motions: String = MOTIONS.iter().filter_map(|m| m.wgsl).map(|w| w()).collect();
    // Every look's code (the motions name them), and the drawn ones' reach,
    // drawing and its WGSL; the made ones' codes, which the pass skips.
    let name = |l: &Drawing| format!("LOOK_{}", format!("{:?}", l.look).to_uppercase());
    let code = |l: &Drawing| l.look.code().expect("a line of LOOKS");
    let codes: String = (LOOKS.iter())
        .map(|l| format!("const {}: u32 = {}u;\n", name(l), code(l)))
        .collect();
    let drawn: Vec<(String, &str, &str, &str)> = (LOOKS.iter())
        .filter_map(|l| match l.how {
            How::Drawn { reach, draw, wgsl } => Some((name(l), reach, draw, wgsl)),
            How::Made(_) => None,
        })
        .collect();
    let made: Vec<String> = (LOOKS.iter())
        .filter(|l| matches!(l.how, How::Made(_)))
        .map(|l| format!("look == {}", name(l)))
        .collect();
    // None made (every look drawn): none skipped.
    let made = if made.is_empty() {
        "false".to_owned()
    } else {
        made.join(" || ")
    };
    let looks = |what: &dyn Fn(&str, &str) -> String| -> String {
        (drawn.iter())
            .map(|(name, reach, draw, _)| {
                format!(
                    "    if look == {name} {{\n        return {};\n    }}\n",
                    what(reach, draw)
                )
            })
            .collect()
    };
    let reaches = looks(&|reach, _| reach.to_owned());
    let draws = looks(&|_, draw| format!("{draw}(p, c, half, turn, color)"));
    let drawings: String = drawn.iter().map(|l| l.3).collect();
    format!(
        "const QUADS: u32 = {QUADS}u;
const BUBBLE_SPARKS: u32 = {BUBBLE_SPARKS}u;
const DROPS: u32 = {DROPS}u;
const SCORED_SPARKS: u32 = {SCORED_SPARKS}u;
const SPREAD: f32 = {SPREAD:?};
const REST: u32 = {REST}u;
{codes}{}{}{}{}{SHADER}
// Whether a quad of `look` is made in felt and clay on the stage (not
// drawn here).
fn made_look(look: u32) -> bool {{
    return {made};
}}

// How long a burst of kind `k` lasts.
fn life_of(k: u32) -> f32 {{
{lives}    return 0.0;
}}

// The figure quad `q` of a burst of kind `k` is of (REST: none's).
fn figure_of(k: u32, q: u32) -> u32 {{
{figures}    return REST;
}}

// Quad `q` of a burst of kind `k`, `age` seconds on, its figures lifted
// `lifts` (`Lift`: read where its motion can be lifted).
fn motion_of(k: u32, at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32, drift: f32, lifts: vec2<u32>) -> Sp {{
{calls}    var o: Sp;
    return o;
}}

// How far a quad of `look` reaches each way from its middle, `half` half
// its size, turned by `turn`.
fn reach_of(look: u32, half: vec2<f32>, turn: f32) -> vec2<f32> {{
{reaches}    return half;
}}

// A quad of `look` at pixel `p`: its middle `c`, `half` half its size,
// turned by `turn`, `color` its colour and how much it shows.
fn draw_of(look: u32, p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, color: vec4<f32>) -> vec4<f32> {{
{draws}    return vec4<f32>(0.0);
}}
{motions}{drawings}",
        crate::gui::stage::gpu::SCREEN_WGSL,
        super::fx::music::wgsl(),
        super::shine::HUE,
        fade::wgsl(),
    )
}

/// The particles' shader: [`sprite`] in WGSL (`sprite_of`), a bubble's
/// and a word scored's quads, and each sprite drawn (its numbers, its
/// kinds' lives and calls given it by [`shader`]).
const SHADER: &str = r"
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var<uniform> music: Music;

struct In {
    @location(0) at: vec4<f32>,
    @location(1) motion: vec4<f32>,
    @location(2) color: vec4<f32>,
    // Whole numbers: `x` what of it shows, `yz` its figures lifted.
    @location(3) whole: vec4<u32>,
};

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) shape: vec4<f32>,
    @location(2) @interpolate(flat) look: vec4<f32>,
    @location(3) @interpolate(flat) what: vec4<f32>,
};

// What a quad shows: as `Sprite`; nothing unless `shows`.
struct Sp {
    at: vec2<f32>,
    half: vec2<f32>,
    rgb: vec3<f32>,
    alpha: f32,
    look: u32,
    turn: f32,
    shows: u32,
};

const TAU: f32 = 6.2831853;

fn noise(i: u32) -> f32 {
    var x = (i * 0x9E3779B9u) ^ 0x85EBCA6Bu;
    x = x ^ (x >> 15u);
    x = x * 0x2C1B3C6Du;
    x = x ^ (x >> 12u);
    x = x * 0x297A2D39u;
    x = x ^ (x >> 15u);
    return f32(x >> 8u) / 16777216.0;
}

fn r(seed: u32, q: u32, j: u32) -> f32 {
    return noise(seed * 31u + q * 7u + j);
}

fn sparkle(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32, drift: f32) -> Sp {
    var o: Sp;
    let t = age / BURST;
    let fly = 1.0 - pow(1.0 - t, 3.0);
    let sx = at.x - at.z + r(seed, q, 0u) * 2.0 * at.z;
    let vx = (r(seed, q, 1u) - 0.5) * 1.6;
    let vy = -(0.35 + 0.65 * r(seed, q, 2u));
    let reach = size * (0.35 + 0.45 * r(seed, q, 3u));
    let ray = size * (0.12 + 0.1 * r(seed, q, 4u)) * (1.0 - 0.6 * t);
    o.at = vec2<f32>(sx + vx * reach * fly + drift, at.y + vy * reach * fly);
    o.half = vec2<f32>(ray);
    o.alpha = pow(1.0 - t, 1.3) * (0.7 + 0.3 * sin(t * 22.0 + r(seed, q, 5u) * TAU));
    o.rgb = mix(vec3<f32>(1.0), rgb, 0.4);
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 6u) * TAU;
    o.shows = 1u;
    return o;
}

fn spark(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32, drift: f32, spread: f32) -> Sp {
    var o: Sp;
    let t = age / (0.4 + 0.7 * r(seed, q, 4u));
    if t >= 1.0 {
        return o;
    }
    let vx = (r(seed, q, 2u) - 0.65) * size * 4.0 * spread;
    let vy = (r(seed, q, 3u) - 0.5) * size * 4.0 * spread;
    let slow = (1.0 - exp(-2.4 * age)) / 2.4;
    let ray = size * (0.35 + 0.65 * r(seed, q, 5u)) * (0.45 + 0.55 * (1.0 - t));
    o.at = vec2<f32>(
        at.x + (r(seed, q, 0u) - 0.5) * size * 0.6 + vx * slow + drift,
        at.y + (r(seed, q, 1u) - 0.5) * size * 0.6 + vy * slow,
    );
    o.half = vec2<f32>(ray);
    o.alpha = pow(1.0 - t, 1.2) * (0.6 + 0.4 * sin(age * 26.0 + r(seed, q, 6u) * TAU));
    o.rgb = rgb;
    if r(seed, q, 7u) < 0.3 {
        o.rgb = vec3<f32>(1.0, 0.97, 0.88);
    }
    o.look = LOOK_SPARKLE;
    o.turn = r(seed, q, 8u) * TAU + (r(seed, q, 9u) - 0.5) * 6.0 * age;
    o.shows = 1u;
    return o;
}

// Quad `q` of a bubble bursting: its sheen, a sparkle, a bit of its skin
// or a drop of its liquid.
fn burst(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32, drift: f32) -> Sp {
    if q == 0u {
        return sheen(at, rgb, age, drift);
    }
    if q < FIRST_SHARD {
        return sparkle(at, rgb, size, seed, q, age, drift);
    }
    if q < FIRST_DROP {
        return shard(at, rgb, size, seed, q, age, drift);
    }
    if q < FIRST_DROP + DROPS {
        return drop(at, rgb, size, seed, q, age, drift);
    }
    var o: Sp;
    return o;
}

// Quad `q` of a word scored: a spark.
fn scored(at: vec4<f32>, rgb: vec3<f32>, size: f32, seed: u32, q: u32, age: f32, drift: f32) -> Sp {
    if q > 0u && q < SCORED_SPARKS {
        return spark(at, rgb, size, seed, q, age, drift, SPREAD);
    }
    var o: Sp;
    return o;
}

// How far figure `figure` is lifted, of a burst's figures lifted `lifts`
// (`Lift::of_figure`).
fn lift_of(lifts: vec2<u32>, figure: u32) -> f32 {
    for (var i = 0u; i < 2u; i++) {
        if (lifts[i] >> 16u) == figure + 1u {
            return f32(lifts[i] & 0xFFFFu) / 65535.0;
        }
    }
    return 0.0;
}

// Quad `q` of a burst (as `In`: `whole.x` what of it shows, `whole.yz`
// its figures lifted, `whole.w` its figures fading) at `time`, as it
// moves (never dressed: a dressed quad is made): `moved`.
fn sprite_of(at: vec4<f32>, motion: vec4<f32>, color: vec4<f32>, whole: vec4<u32>, q: u32, time: f32) -> Sp {
    var o: Sp;
    let k = u32(color.w);
    let age = time - motion.x;
    let figure = figure_of(k, q);
    if age < 0.0 || age >= life_of(k) || q >= QUADS || ((whole.x >> figure) & 1u) == 0u {
        return o;
    }
    let shows = fade_of(whole.w, figure, age);
    if shows <= 0.0 {
        return o;
    }
    var sp = motion_of(k, at, color.rgb, motion.z, u32(motion.w), q, age, motion.y * age, whole.yz);
    sp.alpha = sp.alpha * shows;
    return sp;
}

@vertex
fn vs(@builtin(vertex_index) v: u32, i: In) -> Out {
    var o: Out;
    // Nothing (a quad of no size) unless it shows.
    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let q = v / 6u;
    var corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let c = corners[v % 6u];
    let corner = vec2<f32>(f32(c & 1u), f32(c >> 1u)) * 2.0 - vec2<f32>(1.0);
    let sp = sprite_of(i.at, i.motion, i.color, i.whole, q, screen.time);
    // Nothing of a quad made in felt and clay on the stage.
    if sp.shows == 0u || made_look(sp.look) {
        return o;
    }
    // The quad: the sprite and its glow.
    let half = sp.half;
    let p = sp.at + corner * reach_of(sp.look, half, sp.turn);
    let at = p + screen.shake;
    o.pos = vec4<f32>(at.x / screen.size.x * 2.0 - 1.0, 1.0 - at.y / screen.size.y * 2.0, 0.0, 1.0);
    o.p = p;
    o.shape = vec4<f32>(sp.at, half);
    o.look = vec4<f32>(sp.rgb, sp.alpha);
    o.what = vec4<f32>(f32(sp.look), sp.turn, 0.0, 0.0);
    return o;
}

fn out_rgb(c: vec3<f32>) -> vec3<f32> {
    if screen.srgb > 0.5 {
        return pow(c, vec3<f32>(2.2));
    }
    return c;
}

// Light `l` (linear, any brightness) added straight onto the frame as the
// light that blooms is added (`bloom::tone`): rolling off to white, never
// clipping, in the frame's encoding. For what glows but is drawn in the
// frame (a flight's figures, behind the stage or in front of it), with a
// glow of its own in place of the bloom.
fn onto_frame(l: vec3<f32>) -> vec3<f32> {
    let c = vec3<f32>(1.0) - exp(-max(l, vec3<f32>(0.0)));
    if screen.srgb > 0.5 {
        return c;
    }
    return pow(c, vec3<f32>(1.0 / 2.2));
}
fn round_box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    return draw_of(u32(o.what.x), o.p, o.shape.xy, o.shape.zw, o.what.y, o.look);
}";

/// How a sparkle is drawn, in WGSL: a core and two crossed rays, turned,
/// light (its look's line, [`LOOKS`]).
pub const DRAW_SPARKLE: &str = r"
fn draw_sparkle(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = sin(turn);
    let co = cos(turn);
    let q0 = p - c;
    let q = abs(vec2<f32>(co * q0.x - s * q0.y, s * q0.x + co * q0.y));
    let size = max(half.x, 0.5);
    let core = exp(-dot(q, q) / (size * size * 0.05));
    let thin = max(size * 0.07, 0.8);
    let ray_x = exp(-q.y * q.y / (thin * thin)) * pow(clamp(1.0 - q.x / size, 0.0, 1.0), 1.6);
    let ray_y = exp(-q.x * q.x / (thin * thin)) * pow(clamp(1.0 - q.y / size, 0.0, 1.0), 1.6);
    let halo = exp(-dot(q, q) / (size * size * 0.18)) * 0.35;
    let light = (core + max(ray_x, ray_y) * 0.9 + halo) * look.a;
    return vec4<f32>(out_rgb(look.rgb) * light, 0.0);
}
";

/// The particles' pipeline, and the bursts it draws (the stage's and the
/// picture's: [`crate::gui::stage::gpu::StageFrame::sprays`], and those
/// under the stage: [`crate::gui::stage::gpu::StageFrame::under_sprays`]),
/// uploaded only when they change, in one buffer.
pub struct ParticlePass {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    /// The music this frame ([`super::fx::music::Music::uniform`]).
    music: wgpu::Buffer,
    sprays: Option<wgpu::Buffer>,
    /// The bursts in the buffer: those under the stage first.
    kept: Vec<Spray>,
    /// How many of them are under the stage ([`ParticlePass::draw_under`]).
    under: usize,
    linear: bool,
}

impl ParticlePass {
    /// For frames of `format`, the bursts going on as `blend` says.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        blend: crate::gui::stage::gpu::Blend,
    ) -> ParticlePass {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom particles"),
            entries: &[
                uniform_entry(0, SCREEN_BYTES),
                uniform_entry(1, MUSIC_BYTES),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom particles"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let source = shader();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom particles"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Uint32x4
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("jodeldiplom particles"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Packed>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &attributes,
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(blend.state()),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let buffer = |size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("jodeldiplom particles"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (uniforms, music) = (buffer(SCREEN_BYTES), buffer(MUSIC_BYTES));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jodeldiplom particles"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: music.as_entire_binding(),
                },
            ],
        });
        ParticlePass {
            pipeline,
            bind,
            uniforms,
            music,
            sprays: None,
            kept: Vec::new(),
            under: 0,
            linear: crate::gui::stage::gpu::takes_linear(format),
        }
    }

    /// The next frame's bursts (`under` the stage, then those over it) at
    /// `time` (the singing's) with `music`, the screen shaken by `shake`
    /// (pixels), in a window of `size`: the time, the shake and the music,
    /// and the bursts where they changed.
    pub fn set(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        ((under, over), music, shake): ((&[Spray], &[Spray]), &Music, [f32; 2]),
        time: f32,
        size: (u32, u32),
    ) {
        let (kept_under, kept_over) = self.kept.split_at(self.under);
        if (kept_under, kept_over) != (under, over) {
            self.kept.clear();
            self.kept.extend_from_slice(under);
            self.kept.extend_from_slice(over);
            self.under = under.len();
            let packed: Vec<Packed> = self.kept.iter().map(Spray::packed).collect();
            let bytes: &[u8] = bytemuck::cast_slice(&packed);
            let fits = self
                .sprays
                .as_ref()
                .is_some_and(|b| b.size() >= bytes.len() as u64);
            if !fits && !bytes.is_empty() {
                self.sprays = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("jodeldiplom particles"),
                    size: (bytes.len() as u64).next_power_of_two().max(1024),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            if let (Some(buffer), false) = (&self.sprays, bytes.is_empty()) {
                queue.write_buffer(buffer, 0, bytes);
            }
        }
        let screen = Screen {
            size: [size.0 as f32, size.1 as f32],
            srgb: if self.linear { 1.0 } else { 0.0 },
            time,
            shake,
            ..Screen::default()
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&screen));
        queue.write_buffer(&self.music, 0, bytemuck::cast_slice(&music.uniform()));
    }

    /// Draws the bursts under the stage into `pass` (nothing without any).
    pub fn draw_under(&self, pass: &mut wgpu::RenderPass) {
        self.draw_of(pass, 0..self.under);
    }

    /// Draws the other bursts into `pass` (nothing without any).
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        self.draw_of(pass, self.under..self.kept.len());
    }

    /// Draws bursts `of` (of the kept) into `pass`: from where they start
    /// in the buffer, so no draw has a first instance.
    fn draw_of(&self, pass: &mut wgpu::RenderPass, of: std::ops::Range<usize>) {
        let (Some(buffer), false) = (&self.sprays, of.is_empty()) else {
            return;
        };
        let bytes = |n: usize| (n * std::mem::size_of::<Packed>()) as u64;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(bytes(of.start)..bytes(of.end)));
        pass.draw(0..6 * QUADS, 0..of.len() as u32);
    }
}

/// How many bytes the music's uniform is ([`super::fx::music::Music::uniform`]).
pub const MUSIC_BYTES: u64 = std::mem::size_of::<super::fx::music::Uniform>() as u64;

/// A uniform at `binding`, `size` bytes, both stages reading it.
pub fn uniform_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::step_up;

    /// Each kind's motion is its line, by its code; each look's drawing
    /// its line, its function in its code.
    #[test]
    fn every_kind_moves_and_every_look_is_drawn_by_its_own_line() {
        for (i, m) in MOTIONS.iter().enumerate() {
            assert_eq!(m.kind.code() as usize, i, "{:?}", m.kind);
            assert!(m.life > 0.0 && !m.probes.is_empty(), "{:?}", m.kind);
            assert!(m.probes.iter().all(|p| p.kind == m.kind), "{:?}", m.kind);
        }
        for (i, d) in LOOKS.iter().enumerate() {
            let twice = LOOKS[..i].iter().any(|e| e.look == d.look);
            assert!(!twice, "{:?} has two lines", d.look);
            assert_eq!(d.look.line(), Some(i), "{:?}", d.look);
            if let How::Drawn { draw, wgsl, .. } = d.how {
                assert!(wgsl.contains(&format!("fn {draw}(")), "{:?}", d.look);
            }
        }
    }

    /// The particles' fragment shader picks a quad's drawing by its look
    /// alone (flat over the quad), one branch a line of [`LOOKS`]: every
    /// look in the one pipeline, as a burst's quads are small and few
    /// (their step about 0.1 ms a frame at the Diva peak, PERFORMANCE.md),
    /// and nothing else chosen there. A look that costs more is a pipeline
    /// of its own.
    #[test]
    fn the_particles_pick_a_drawing_by_its_look_alone() {
        let why = "the particles' shader picks a drawing by its look alone \
                   (PERFORMANCE.md, the particles' pipeline)";
        let src = shader();
        let body = |name: &str| -> &str {
            let from = src.find(&format!("fn {name}(")).expect(name);
            let end = src[from..].find("\n}\n").expect("its end");
            &src[from..from + end]
        };
        let fs = body("fs");
        assert_eq!(fs.matches("return").count(), 1, "{why}: {fs}");
        assert!(
            fs.contains("return draw_of(u32(o.what.x),") && !fs.contains("if "),
            "{why}"
        );
        assert!(src.contains("@interpolate(flat) what"), "{why}");
        let draw_of = body("draw_of");
        let picks: Vec<&str> = (draw_of.lines().map(str::trim))
            .filter(|l| l.starts_with("if "))
            .collect();
        let drawn = LOOKS.iter().filter(|l| made(l.look).is_none()).count();
        assert_eq!(picks.len(), drawn, "{why}");
        assert!(
            picks.iter().all(|l| l.starts_with("if look == LOOK_")),
            "{why}: {picks:?}"
        );
    }

    /// A kind makes a look in felt and clay ([`Motion::makes`]) where, and
    /// only where, its probes' quads come out in a made look over their
    /// lives.
    #[test]
    fn a_kind_makes_a_look_where_it_says() {
        for m in MOTIONS {
            let mut made_any = false;
            for p in m.probes {
                for k in 0..200 {
                    let t = p.start + k as f32 * 0.03;
                    for q in 0..QUADS {
                        if let Some(s) = sprite(p, q, t) {
                            made_any |= made(s.look).is_some();
                        }
                    }
                }
            }
            assert_eq!(made_any, m.makes, "{:?}", m.kind);
        }
    }

    /// What of a spray shows goes to the GPU whole, in a lane of its own,
    /// its figures lifted in the next two, the last free (0; its dress stays
    /// on the processor, where a dressed quad is made); its kind where it
    /// was. A lift is read back as given, never less.
    #[test]
    fn what_of_a_spray_shows_is_packed_whole() {
        let s = Spray {
            dress: 1,
            shows: 0b101,
            ..bubble(Kind::CoinRain)
        };
        assert_eq!(s.packed().whole, [0b101, 0, 0, 0]);
        let lift = Lift::of([(2, 0.3), (0, 1.0)]);
        let lifted = Spray { lift, ..s }.packed().whole;
        assert_eq!(lifted, [0b101, 3 << 16 | 19_661, 1 << 16 | 65_535, 0]);
        assert!(lift.of_figure(2) >= 0.3 && lift.of_figure(2) < 0.3 + 1e-4);
        assert_eq!((lift.of_figure(0), lift.of_figure(1)), (1.0, 0.0));
        assert_eq!(s.packed().color[3], Kind::CoinRain.code() as f32);
    }
    fn bubble(kind: Kind) -> Spray {
        Spray {
            at: (400.0, 300.0),
            half: (30.0, 4.0),
            start: 10.0,
            drift: 0.0,
            size: 60.0,
            seed: 7,
            rgb: [1.0, 0.75, 0.24],
            kind,
            ..Spray::PLAIN
        }
    }

    /// A bubble's sparkles fly up off it, slowing, and fade; nothing shows
    /// before its start or after its life.
    #[test]
    fn the_sparkles_fly_up_and_fade() {
        let s = bubble(Kind::Burst);
        let at = |q: u32, t: f32| sprite(&s, q, 10.0 + t);
        assert!(at(1, -0.01).is_none() && at(1, 0.5).is_none());
        for q in 1..=BUBBLE_SPARKS {
            let (a, b, c) = (
                at(q, 0.05).unwrap(),
                at(q, 0.25).unwrap(),
                at(q, 0.45).unwrap(),
            );
            assert_eq!(a.look, Look::Sparkle);
            assert!(c.at.1 < b.at.1 && b.at.1 < a.at.1, "up: {q}");
            // Slowing: the second half goes less far than the first.
            assert!((c.at.1 - b.at.1).abs() < (b.at.1 - a.at.1).abs(), "{q}");
            assert!(c.half.0 < a.half.0, "shrinking");
            assert!((a.at.0 - 400.0).abs() < 30.0 + 60.0, "off the bubble");
        }
        let fade = |t: f32| {
            (1..=BUBBLE_SPARKS)
                .map(|q| at(q, t).unwrap().alpha)
                .sum::<f32>()
        };
        assert!(fade(0.45) < 0.25 * fade(0.05));
        assert!(sprite(&s, QUADS, 10.2).is_none());
    }

    /// Drifting with a lane: each spark where it would be on a still one,
    /// moved by the drift; a burst shows from its start for its life.
    #[test]
    fn a_burst_on_a_lane_goes_by_with_it() {
        for still in [bubble(Kind::Scored), bubble(Kind::Burst)] {
            let moving = Spray {
                drift: -200.0,
                ..still
            };
            let mut seen = 0;
            for q in 0..QUADS {
                let (a, b) = (sprite(&still, q, 10.2), sprite(&moving, q, 10.2));
                if let (Some(a), Some(b)) = (a, b) {
                    assert!((b.at.0 - (a.at.0 - 40.0)).abs() < 1e-3 && b.at.1 == a.at.1);
                    seen += 1;
                }
            }
            assert!(seen > 5, "{seen}");
        }
        let still = bubble(Kind::Scored);
        assert!(still.alive(10.5) && !still.alive(10.0 + 1.2) && !still.alive(9.9));
        let burst = bubble(Kind::Burst);
        assert!(burst.alive(10.45) && !burst.alive(10.5));
        // A step up goes further, with all its quads.
        let up = Spray {
            kind: Kind::StepUp,
            ..still
        };
        let reach = |s: &Spray| {
            (1..QUADS)
                .filter_map(|q| sprite(s, q, 10.3))
                .map(|p| (p.at.0 - 400.0).hypot(p.at.1 - 300.0))
                .fold(0.0, f32::max)
        };
        assert!(reach(&up) > reach(&still));
        assert_eq!(
            (0..QUADS)
                .filter(|&q| sprite(&up, q, 10.05).is_some())
                .count(),
            32
        );
        assert!(up.alive(11.0) && !up.alive(10.01 + step_up::STEP_LIFE as f64));
    }
}
