//! Karaoke mode's stage on the GPU: the note lane, its words, the singer,
//! the lyrics, the count-in, the score and the song's progress, drawn over
//! the backdrop each frame as instances of a few shapes, each a signed
//! distance in the fragment shader (a pill, a capsule, a disc, a spark,
//! the liquid of the lyrics' bubbles, the menus' felt and clay, the words'
//! dough) or a run of text from a glyph atlas, and the effects' shapes
//! ([`crate::gui::fx`]). Premultiplied: a shape's light that is to add up
//! (a glow, a spark) comes with no coverage, so it adds; the rest goes
//! over. Each group of kinds is drawn by a pipeline of its own
//! ([`Group`]); the diploma's felt sheet, once it holds still, is drawn
//! once and read back after (`bake`). The liquid of the bubbles of the
//! lyrics set in the middle, its strain and overfilling, are drawn here
//! ([`Instance::liquid`], [`super::shapes::liquid`]).
//!
//! [`StageFrame`] is what the window gets each frame: the instances, the
//! screen passes, the music, and the text the atlas did not hold yet
//! ([`AtlasUpload`]).

mod bake;
mod groups;
pub mod knead;
mod pass;

#[cfg(test)]
pub use groups::every_effect_shader;
pub use groups::{shader, wgsl_name, Group};
pub use pass::{takes_linear, Blend, StagePass};

use super::shapes::liquid::{amplitude, GROW};

/// The atlas's width and height, in pixels: a lyric row as wide as a 4K
/// window lets it be (at the lines' largest size) goes in whole.
pub const ATLAS: u32 = 4096;

/// The window's numbers as the stage's and the bursts' shaders read them
/// (`screen`, [`SCREEN_WGSL`]): the frame's size, whether it takes linear
/// light (1) or the colours as encoded (0), the atlas's side (the stage's
/// text), the singing's time, where the frame's corner is in the window's
/// pixels (none but on the diploma's sheet's bake, `bake`) and how far
/// the screen is shaken (pixels across and down). Everything the two
/// passes draw shakes with it but the screen passes that keep still
/// ([`crate::gui::fx::Spec::still`]) and the sheet's bake (its own numbers, no
/// shake: the sheet read from it shakes as it is drawn); the backdrop and
/// the pixmap under the stage, drawn apart, never do.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Screen {
    /// The frame's width and height, pixels.
    pub size: [f32; 2],
    /// Whether it takes linear light.
    pub srgb: f32,
    /// The atlas's side.
    pub atlas: f32,
    /// The singing's time, seconds.
    pub time: f32,
    /// Unused (the origin's alignment).
    pub pad: f32,
    /// Where the frame's corner is.
    pub origin: [f32; 2],
    /// How far the screen is shaken.
    pub shake: [f32; 2],
    /// Unused (the size a multiple of 16 bytes).
    pub tail: [f32; 2],
}

/// [`Screen`] as the shaders declare it.
pub const SCREEN_WGSL: &str = r"
// The window's numbers (`stage_gpu::Screen`): the frame's size, linear
// light (1) or not, the atlas's side, the singing's time, where the
// frame's corner is (pixels; none but on the sheet's bake) and how far the
// screen is shaken (pixels; `STILL` pipelines keep still).
struct Screen {
    size: vec2<f32>,
    srgb: f32,
    atlas: f32,
    time: f32,
    pad: f32,
    origin: vec2<f32>,
    shake: vec2<f32>,
    tail: vec2<f32>,
};
";

/// How many bytes [`Screen`] is.
pub const SCREEN_BYTES: u64 = std::mem::size_of::<Screen>() as u64;

/// Makes [`Shape`] from one table: each kind's name (the shaders' `K_`
/// constant, in capitals: [`wgsl_name`]) and the [`Group`] whose pipeline
/// draws it, numbered from 0 in its order.
macro_rules! kinds {
    ($($(#[$doc:meta])* $kind:ident: $name:literal, $group:ident;)*) => {
        /// What a shape is ([`Instance::params`]`[0]`, its [`Shape::code`]):
        /// the stage's own kinds; an effect's are its own
        /// ([`crate::gui::fx::Fx::kind`]), numbered above them.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum Shape {
            $($(#[$doc])* $kind,)*
        }

        impl Shape {
            /// Every kind, by its number.
            pub const ALL: [Shape; Shape::COUNT] = [$(Shape::$kind,)*];
            /// How many there are.
            pub const COUNT: usize = [$($name,)*].len();

            /// Its name.
            pub const fn name(self) -> &'static str {
                match self {
                    $(Shape::$kind => $name,)*
                }
            }

            /// The group whose pipeline draws it (text in a lyric
            /// treatment aside: [`Group::of`]).
            pub const fn group(self) -> Group {
                match self {
                    $(Shape::$kind => Group::$group,)*
                }
            }
        }
    };
}

kinds! {
    /// A rounded box: `shape` its centre and half size, `params[3]` its
    /// corner radius (0: round ends), `params[1]` its glow, `params[2]` its
    /// outline. Over in `color`, outlined and glowing in `color2`.
    Pill: "pill", Plain;
    /// A capsule from (`shape[0]`, `shape[1]`) to (`shape[2]`,
    /// `shape[3]`), `params[1]` thick each way, glowing `params[2]` in
    /// `color2`; its core in `color`.
    Segment: "segment", Plain;
    /// A four-pointed spark at (`shape[0]`, `shape[1]`), its rays
    /// `shape[2]` long, turned by `shape[3]`: light, added.
    Spark: "spark", Plain;
    /// A disc at (`shape[0]`, `shape[1]`), `shape[2]` across each way, in
    /// `color`, glowing `shape[3]` in `color2`.
    Disc: "disc", Plain;
    /// Text from the atlas: `uv` its texels there, drawn over the quad;
    /// left of `params[1]` (pixels across the window) in `color2` (its
    /// filled side; text all of one colour is all filled, its split at
    /// +infinity), right of it in `color`; turned by `params[2]`; its filled
    /// side in a lyric treatment where `params[3]` says (its code, its
    /// strength's easing in `strain[0..3]`: [`crate::gui::fx::Treat`]), the
    /// rest always plain; filled from its right where `strain[3]` has
    /// [`flags::FROM_RIGHT`]. Where `shape[3]` is set, it pops round
    /// (`shape[0]`, `shape[1]`) from `shape[2]` and shows `shape[3]`
    /// seconds ([`super::shapes::glory::label_pop`]).
    Text: "text", Plain;
    /// A picture's bubble's liquid: the part of a rounded box between `uv[0]` and `uv[1]` across (its ends `params[2]`
    /// round, 0: round) straining with its bubble, its front living where
    /// [`flags::FRONT`] (its fill jumped at `uv[2]`)
    /// ([`Instance::liquid`]).
    Liquid: "liquid", Bubble;
    /// A burst of rays round (`shape[0]`, `shape[1]`), `shape[2]` their
    /// reach, `shape[3]` of them, turned `params[1]`, in `color`: light
    /// ([`super::shapes::rays::rays_at`]).
    Rays: "rays", Rays;
    /// The diploma's sheet read from its bake: the bake's pixels over the
    /// quad, `shape[0..2]` where its corner is (whole pixels). Only the
    /// stage's pass puts it in, for the diploma's felt sheet held still
    /// (`bake`).
    Baked: "baked", Baked;
    /// A pill of felt ([`super::shapes::made`]): what holds words on the
    /// stage (the multiplier's name, the score, the count-in, the
    /// diploma's sheet).
    Felt: "felt", Made;
    /// A pill of matte clay ([`super::shapes::made`]): what is pressed or
    /// pops (the multiplier's disc, Next).
    Clay: "clay", Made;
    /// A bit of felt cut to a shape and turned ([`super::shapes::bits`]):
    /// the themes' sprites (a ghost, a leaf, a bulb's socket).
    FeltBit: "felt bit", Bits;
    /// A bit of matte clay cut to a shape and turned
    /// ([`super::shapes::bits`]): the themes' sprites (a coin, a lantern,
    /// a pumpkin).
    ClayBit: "clay bit", Bits;
    /// A word's string of dough ([`super::shapes::dough`]): `shape[0]` its
    /// record among the frame's [`StageFrame::doughs`].
    Dough: "dough", Dough;
    /// A glyph of a word's label inked by its dough
    /// ([`super::shapes::dough::Glyph`]): its halo or its letter.
    DoughInk: "dough ink", DoughInk;
    /// The singer's comet tail's light, one quad over its whole fan
    /// ([`super::comet`]): `shape` its path's first point among the
    /// frame's [`StageFrame::paths`], how many, a pill's height and the
    /// fan's length (pixels); `uv[0..2]` the head; its warm light in
    /// `color` (alpha: how much shows), the cool tail's in `color2`. Light
    /// only, added.
    Comet: "comet", Comet;
}

impl Shape {
    /// Its number, as the shader takes it ([`Instance::params`]`[0]`).
    pub const fn code(self) -> f32 {
        self as u8 as f32
    }

    /// The stage's own kind numbered `code`, if it is one.
    pub fn of(code: f32) -> Option<Shape> {
        let i = code.round();
        (0.0..Shape::COUNT as f32)
            .contains(&i)
            .then(|| Shape::ALL[i as usize])
    }

    /// The name of the kind numbered `code`: the stage's own, or an
    /// effect's ([`crate::gui::fx::Spec::kinds`]); `?` for none.
    pub fn name_of(code: f32) -> &'static str {
        match Shape::of(code) {
            Some(k) => k.name(),
            None => crate::gui::fx::Fx::of_kind(code).map_or("?", |(fx, n)| fx.spec().kinds[n]),
        }
    }
}

/// The flags of a bubble or its liquid, or text ([`Instance::strain`]`[3]`).
pub mod flags {
    /// It is bursting: overfilling from `strain[1]`, gone once it tears.
    pub const POPPING: u32 = 1;
    /// Its liquid's front is a living surface (it is not full).
    pub const FRONT: u32 = 2;
    /// Text filled from its right (a line running right to left): its
    /// filled side right of its split ([`Shape::Text`]).
    pub const FROM_RIGHT: u32 = 4;
}

/// One shape, as the shader takes it: the quad it covers (`x0, y0, x1,
/// y1` in window pixels, its glow included) and what [`kind`] says of the
/// rest. Colours are sRGB, 0 to 1, with their alpha.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance {
    /// The quad: left, top, right, bottom.
    pub quad: [f32; 4],
    /// The shape's own numbers.
    pub shape: [f32; 4],
    /// Its colour.
    pub color: [f32; 4],
    /// Its second colour.
    pub color2: [f32; 4],
    /// Its kind, then three numbers.
    pub params: [f32; 4],
    /// Atlas texels, or a fill's span.
    pub uv: [f32; 4],
    /// A bubble's strain (and its liquid's): its pressure, when it bursts,
    /// its wobble's phase, its [`flags`]; text's lyric treatment's easing
    /// ([`Shape::Text`]); a piece of felt or clay's own numbers
    /// ([`super::shapes::made`]).
    pub strain: [f32; 4],
}

/// How a bubble strains and bursts: how much it strains (0 to 1), its
/// wobble's phase (radians), and when it bursts (the singing's time), once
/// it has begun to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strain {
    /// How much it strains.
    pub pressure: f32,
    /// Its wobble's phase.
    pub phase: f32,
    /// When it burst, while it overfills.
    pub popping: Option<f32>,
}

/// A liquid's colours: at its top, at its bottom, and how far it glows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tint {
    /// At its top.
    pub top: [f32; 4],
    /// At its bottom.
    pub bottom: [f32; 4],
    /// Its glow's reach, pixels.
    pub glow: f32,
}

/// A bubble's liquid: from and to across (pixels), whether its front is
/// living (it is not full), when its fill jumped (the singing's time), and
/// its tint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pour {
    /// From and to across.
    pub span: (f32, f32),
    /// Whether its front is living.
    pub front: bool,
    /// When its fill jumped.
    pub jumped: f32,
    /// Its tint.
    pub tint: Tint,
}

impl Instance {
    /// A shape of the stage's own `kind` over `quad`, its own numbers
    /// `shape`; the rest none until set ([`Instance::colors`],
    /// [`Instance::params`], [`Instance::uv`]).
    pub fn of(kind: Shape, quad: [f32; 4], shape: [f32; 4]) -> Instance {
        Instance {
            quad,
            shape,
            params: [kind.code(), 0.0, 0.0, 0.0],
            ..Instance::default()
        }
    }

    /// It in `color` and `color2`.
    pub fn colors(self, color: [f32; 4], color2: [f32; 4]) -> Instance {
        Instance {
            color,
            color2,
            ..self
        }
    }

    /// It with its kind's three numbers ([`Shape`]: `params[1..]`).
    pub fn params(self, [a, b, c]: [f32; 3]) -> Instance {
        Instance {
            params: [self.params[0], a, b, c],
            ..self
        }
    }

    /// It with its atlas texels, or its fill's span ([`Shape`]).
    pub fn uv(self, uv: [f32; 4]) -> Instance {
        Instance { uv, ..self }
    }

    /// It with its last four numbers (a bubble's strain, a piece of felt's
    /// or clay's make: [`super::shapes::made`]).
    pub fn strain(self, strain: [f32; 4]) -> Instance {
        Instance { strain, ..self }
    }

    /// Whether it is a shape of the stage's own `kind`.
    pub fn is(&self, kind: Shape) -> bool {
        self.params[0] == kind.code()
    }

    /// The liquid of a bubble at `centre`, `half` its size, its ends
    /// `radius` round (0: round ends), poured as `pour` says, straining with
    /// it; none where too little shows.
    pub fn liquid(
        centre: (f32, f32),
        half: (f32, f32),
        radius: f32,
        pour: &Pour,
        strain: &Strain,
    ) -> Option<Instance> {
        if pour.span.1 - pour.span.0 < 0.5 {
            return None;
        }
        let ripple = if pour.front {
            amplitude(half.1) * 3.5 + 1.0
        } else {
            0.0
        };
        let (mx, my) = Self::room(half, pour.tint.glow, ripple);
        Some(Instance {
            quad: [centre.0 - mx, centre.1 - my, centre.0 + mx, centre.1 + my],
            shape: [centre.0, centre.1, half.0, half.1],
            color: pour.tint.top,
            color2: pour.tint.bottom,
            params: [Shape::Liquid.code(), pour.tint.glow, radius, 0.0],
            uv: [pour.span.0, pour.span.1, pour.jumped, 0.0],
            strain: Self::strain_of(strain, pour.front),
        })
    }

    /// How far a bubble `half` its size reaches from its centre, glowing
    /// `glow` and its front's waves `ripple` further across: bulged to
    /// 1 + [`GROW`].
    fn room(half: (f32, f32), glow: f32, ripple: f32) -> (f32, f32) {
        let big = 1.0 + GROW;
        (
            half.0 * big + glow + ripple + 1.0,
            half.1 * big + glow + 1.0,
        )
    }

    /// A bubble's `s` strain as the shader takes it, its liquid's front
    /// living where `front`.
    pub(super) fn strain_of(s: &Strain, front: bool) -> [f32; 4] {
        let mut bits = 0;
        if s.popping.is_some() {
            bits |= flags::POPPING;
        }
        if front {
            bits |= flags::FRONT;
        }
        [s.pressure, s.popping.unwrap_or(0.0), s.phase, bits as f32]
    }

    /// The strain a bubble or its liquid was made with.
    pub fn strained(&self) -> Strain {
        let bits = self.strain[3] as u32;
        Strain {
            pressure: self.strain[0],
            phase: self.strain[2],
            popping: (bits & flags::POPPING != 0).then_some(self.strain[1]),
        }
    }

    /// Whether this is a liquid whose front is living.
    pub fn living(&self) -> bool {
        let liquid = self.is(Shape::Liquid);
        liquid && self.strain[3] as u32 & flags::FRONT != 0
    }
}

/// Text new to the atlas: its place there and its coverage, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasUpload {
    /// Left, top, width, height, in the atlas.
    pub rect: (u32, u32, u32, u32),
    /// The coverage, `width × height`.
    pub coverage: Vec<u8>,
}

/// A frame of the stage.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StageFrame {
    /// The shapes behind everything of the stage, over the backdrop, back
    /// to front: what the theme leaves to felt and clay over its backdrop
    /// ([`crate::theme::Theme::felt`]), then the bits of the bursts drawn
    /// under the stage ([`StageFrame::craft`]).
    pub behind: Vec<Instance>,
    /// The shapes, back to front.
    pub instances: Vec<Instance>,
    /// The shapes over everything, the light's bloom too (a tier's name
    /// on its badge), back to front.
    pub top: Vec<Instance>,
    /// Text to put into the atlas first.
    pub uploads: Vec<AtlasUpload>,
    /// The dough strings' middle lines, point by point
    /// (`x, y`, how far along a string's line, one unused).
    pub paths: Vec<[f32; 4]>,
    /// The words' dough strings, each its record and how its dough is
    /// stirred ([`super::shapes::dough::Piece`]); their instances name
    /// them by their place here.
    pub doughs: Vec<super::shapes::dough::Piece>,
    /// The bursts showing ([`crate::gui::particles`]).
    pub sprays: Vec<crate::gui::particles::Spray>,
    /// The bursts drawn under the stage, over the backdrop: the flights
    /// ([`crate::gui::fx::flight::Flights`]), back to front.
    pub under_sprays: Vec<crate::gui::particles::Spray>,
    /// The shapes that are light to bloom, drawn apart ([`crate::gui::bloom`]).
    pub lights: Vec<Instance>,
    /// The bursts that are light to bloom.
    pub light_sprays: Vec<crate::gui::particles::Spray>,
    /// The screen passes, over the light and under the shapes over
    /// everything ([`crate::gui::fx::Layer::Screen`]).
    pub screen: Vec<Instance>,
    /// The music this frame.
    pub music: crate::gui::fx::Music,
    /// The effects' looks this frame.
    pub looks: crate::gui::fx::Looks,
    /// The theme the effects are dressed in ([`crate::theme::Theme::uniform`]).
    pub theme: &'static crate::theme::Theme,
    /// How far the screen is shaken (pixels across and down): all of it
    /// but the screen passes, which are the screen's own.
    pub shake: [f32; 2],
    /// The singing's time, in seconds: what the bubbles' strain and the
    /// bursts go by.
    pub clock: f32,
}

impl StageFrame {
    /// A frame with nothing in it yet, at `clock` (the singing's time),
    /// dressed in `theme`.
    pub fn bare(clock: f32, theme: &'static crate::theme::Theme) -> StageFrame {
        StageFrame {
            clock,
            theme,
            ..StageFrame::default()
        }
    }
}

/// What a stage pass draws next: its shapes (back to front), the screen
/// passes and those over everything (each drawn apart:
/// [`StagePass::draw_screen`], [`StagePass::draw_top`]), the text to put
/// into the atlas first, the music, the effects' looks, the theme they are
/// dressed in, the screen's shake and the singing's time.
#[derive(Clone, Copy, Debug, Default)]
pub struct Feed<'a> {
    /// The shapes behind everything of the stage.
    pub behind: &'a [Instance],
    /// The shapes.
    pub instances: &'a [Instance],
    /// The screen passes.
    pub screen: &'a [Instance],
    /// The shapes over everything.
    pub top: &'a [Instance],
    /// The text.
    pub uploads: &'a [AtlasUpload],
    /// The dough strings' middle lines.
    pub paths: &'a [[f32; 4]],
    /// The words' dough strings.
    pub doughs: &'a [super::shapes::dough::Piece],
    /// The music.
    pub music: crate::gui::fx::Music,
    /// The effects' looks.
    pub looks: crate::gui::fx::Looks,
    /// The theme.
    pub theme: &'static crate::theme::Theme,
    /// The screen's shake.
    pub shake: [f32; 2],
    /// The time.
    pub clock: f32,
}

impl StageFrame {
    /// Its stage, as the stage pass draws it.
    pub fn feed(&self) -> Feed<'_> {
        Feed {
            behind: &self.behind,
            instances: &self.instances,
            screen: &self.screen,
            top: &self.top,
            uploads: &self.uploads,
            paths: &self.paths,
            doughs: &self.doughs,
            music: self.music,
            looks: self.looks,
            theme: self.theme,
            shake: self.shake,
            clock: self.clock,
        }
    }

    /// Its bursts' quads made in felt and clay
    /// ([`crate::gui::particles::made`]: their figures, the coins), as bits
    /// where their motions have them at its clock, at `unit` pixels a point
    /// ([`crate::gui::fx::crafts::sprays`]): those of the bursts under the
    /// stage behind it ([`StageFrame::behind`], under the lane, over the
    /// backdrop, as the pass draws those bursts), the others after its
    /// shapes (over the stage, as the bursts over it are drawn). Each frame
    /// once, as it is finished.
    pub fn craft(&mut self, unit: f32) {
        use crate::gui::fx::crafts;
        crafts::sprays(&self.under_sprays, self.clock, unit, &mut self.behind);
        crafts::sprays(&self.sprays, self.clock, unit, &mut self.instances);
        crafts::sprays(&self.light_sprays, self.clock, unit, &mut self.instances);
    }

    /// Its light, as the light's pass draws it (no screen passes: the
    /// light has none), the text put into the atlas too: the light keeps
    /// an atlas of its own, as the stage's, for the effects' big words'
    /// light ([`crate::gui::fx::Letters::glow`]).
    pub fn light_feed(&self) -> Feed<'_> {
        // No dough: its points and records are not sent with the light.
        let dough = |i: &Instance| i.is(Shape::Dough) || i.is(Shape::DoughInk);
        debug_assert!(!self.lights.iter().any(dough), "dough among the lights");
        Feed {
            instances: &self.lights,
            uploads: &self.uploads,
            music: self.music,
            looks: self.looks,
            theme: self.theme,
            shake: self.shake,
            clock: self.clock,
            ..Feed::default()
        }
    }
}
