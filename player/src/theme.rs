//! The karaoke game's themes: a [`Theme`] is one data file
//! ([`classic`], [`halloween`], [`winter`], [`spring`], [`summer`], [`fall`])
//! saying how the tiers ([`crate::tiers`]), their effects
//! ([`crate::gui::fx`]) and their sounds ([`crate::sfx::conductor`]) look
//! and sound, and how the picture is
//! graded. What it may override it names by its own key: a tier's colour
//! ([`Theme::color`], by the tier), the count-in's accent
//! ([`Theme::accent`]), an instrument it plays in another's place (its
//! swaps: [`crate::themes::swaps`]); whatever it
//! leaves out is as the tier's row or the palette has it. How it dresses
//! the effects it always says: the fire's colours ([`Ramp`], which the
//! shaders read from one uniform: [`Theme::uniform`], [`wgsl`]), the
//! marquee's bulbs ([`Palette`], [`BulbShape`]), the coins
//! ([`Theme::coins`]), what comes down at the top ([`Flight`]), its
//! sprites made in felt and clay in those colours
//! ([`crate::gui::fx::crafts`]). It holds effects throughout (the
//! fog at the edges: [`Theme::always`]), may draw a shader of its own over
//! the backdrop ([`Theme::shader`]: Classic's spotlights) and a look over
//! that ([`Theme::look`]: none has one), and grades the backdrop
//! ([`Grade`]). It dresses the menus too ([`Ui`]: the screens in iced's
//! widgets, read through [`crate::gui::look`]): felt and clay in its own
//! colours, or the plain dress.
//!
//! [`CLASSIC`] is the game as it is made, a karaoke night: disco balls
//! coming down at the top and spotlights sweeping over the backdrop.
//! [`HALLOWEEN`] is its Halloween: green fire, pumpkins for bulbs, candy
//! for coins, ghosts coming down, a cold backdrop and fog at the edges
//! with eyes in it, and a ghostly choir, tolling bells and a skeleton's
//! xylophone. [`WINTER`] is its Christmas: snow falling over the backdrop
//! and frost creeping in at its corners, ice fire and the line sung
//! frosted, a string of Christmas lights, glass ornaments and snowflakes
//! for coins, angels coming down, a diploma in holly and snow, and
//! sleigh bells, a celesta, carolers and a jolly deep voice.
//! [`SPRING`] is its spring: petals and pollen drifting over a pastel
//! backdrop, butterflies, buds opening for bulbs, eggs and blossoms for
//! coins, fire in blossom pinks, flowers round the diploma's seal,
//! and birdsong, wind chimes and a harp.
//! [`SUMMER`] is a beach party: an orange-teal grade, the sun flaring in a
//! corner and heat shimmering low over the backdrop, beach balls bouncing
//! in, seashells and starfish for coins, neon tubes for bulbs, a sunset's
//! fire, a sun stamped on the diploma and palm leaves on its corners, and a
//! ukulele, steel pans and a doo-wop "ooh".
//! [`FALL`] is autumn: leaves drifting down through a low sun's warm haze,
//! crows crossing at the top, acorns, chestnuts and golden leaves for
//! coins, amber lanterns for bulbs, a leaf wreath and a copper border on
//! the diploma, and wood, a kalimba, a handbell, a hummed chord and a warm
//! radio voice. The theme is a setting
//! ([`crate::config::Config::karaoke_theme`]: a name it was saved under
//! before, [`Theme::formerly`], reads as it); everything reads it as the
//! theme in force now ([`crate::core::State::theme`]), so a change is the
//! next frame's, its sounds' patches told the conductor's synth as it
//! plays.
mod classic;
mod fall;
mod halloween;
mod spring;
mod summer;
mod winter;

use iced::Color;

use crate::gui::backdrop::theme_shader::Shader;
use crate::gui::fx::{Fx, Use};
use crate::gui::particles::Dress;
use crate::gui::stage::palette::Rgb;
use crate::tiers::Tier;

pub use classic::CLASSIC;
pub use fall::FALL;
pub use halloween::HALLOWEEN;
pub use spring::SPRING;
pub use summer::SUMMER;
pub use winter::WINTER;

/// How many colours fire runs through ([`Ramp`]).
pub const FIRE_STOPS: usize = 5;

/// Fire's colours, the one fire every burning effect draws
/// ([`crate::gui::fx`]: the screen's edges, the lane's flames, the line
/// sung), coldest first: its colour at heat 0, and those it is wholly by
/// heat 0.3, 0.55, 0.8 and 1, eased between (as made: deep red, red,
/// orange, yellow, white hot).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp(pub [Rgb; FIRE_STOPS]);

impl Ramp {
    /// As the shaders read it ([`Uniform::fire`]): a vec4 a colour.
    pub fn uniform(&self) -> [[f32; 4]; FIRE_STOPS] {
        self.0.map(vec4)
    }

    /// The ramp in the vec4s `v` as the shaders read it (the first
    /// [`FIRE_STOPS`]).
    pub fn of_uniform(v: &[[f32; 4]]) -> Ramp {
        Ramp(std::array::from_fn(|i| [v[i][0], v[i][1], v[i][2]]))
    }
}

/// `c` as a vec4 of the uniform (its last unused).
fn vec4(c: Rgb) -> [f32; 4] {
    [c[0], c[1], c[2], 0.0]
}

/// The marquee's bulbs' colours: a bulb lit, its glow, a bulb unlit, its
/// socket, the socket's rim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    /// A bulb lit.
    pub on: Rgb,
    /// Its glow.
    pub glow: Rgb,
    /// A bulb unlit.
    pub off: Rgb,
    /// Its socket.
    pub socket: Rgb,
    /// The socket's rim, or the shape's second colour (Summer's neon:
    /// [`crate::gui::fx::neon`]).
    pub rim: Rgb,
}

/// What a marquee's bulb is, made in felt and clay (its line of
/// [`crate::gui::fx::bulbs::SHAPES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BulbShape {
    /// A round light bulb.
    Bulb,
    /// A jack-o'-lantern grinning, its stalk on top
    /// ([`crate::gui::fx::jack`]).
    Jack,
    /// A string of coloured Christmas lights on a wire, each light its own
    /// colour in turn ([`crate::gui::fx::lights`]).
    Lights,
    /// A flower bud, opening into a flower as it is lit
    /// ([`crate::gui::fx::buds`]).
    Bud,
    /// Rings of neon tube, pink and teal in turn, a tube along the row
    /// between them lit as the chase runs ([`crate::gui::fx::neon`]).
    Neon,
    /// An amber paper lantern under a bronze cap
    /// ([`crate::gui::fx::lanterns`]).
    Lantern,
}

/// A theme's coins ([`crate::gui::fx::coins::dressed`]): the colours they
/// come in, each spray of them one by its seed (none: gold), and what they
/// are drawn as, moving as coins do (their dress: gold coins, or Winter's
/// ornaments and snowflakes).
#[derive(Clone, Copy, Debug)]
pub struct Coins {
    /// Their colours.
    pub colors: Option<&'static [Rgb]>,
    /// Their dress.
    pub dress: &'static Dress,
}

impl Coins {
    /// Gold coins.
    pub const GOLD: Coins = Coins {
        colors: None,
        dress: &crate::gui::particles::dresses::PLAIN,
    };
}
/// How a theme dresses the diploma: its border's two inks (none: the
/// tint's) and what trims the sheet. The seal's wax is the verdict's in
/// every theme: its colour carries the meaning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diploma {
    /// The border's inks.
    pub border: Option<(Rgb, Rgb)>,
    /// What trims the sheet.
    pub trim: Trim,
}

impl Diploma {
    /// As made: the tint's border, nothing trimming it.
    pub const PLAIN: Diploma = Diploma {
        border: None,
        trim: Trim::Plain,
    };
}

/// What trims the diploma's sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// Nothing.
    Plain,
    /// Snow lying along its top, sprigs of holly at its top corners and
    /// on the seal (the diploma's trims' `holly`: `gui::stage::result::trim`).
    Holly,
    /// A wreath of flowers round the seal and sprays of them in the
    /// sheet's corners (the diploma's trims' `flowers`).
    Flowers,
    /// Palm leaves on its corners and a sun stamped on the seal, wearing
    /// sunglasses (the diploma's trims' `sun`).
    Sun,
    /// A wreath of autumn leaves round the seal (the diploma's trims'
    /// `leaves`: `gui::stage::result::trim`).
    Leaves,
}

/// How a theme dresses the menus (every screen in iced's widgets, through
/// [`crate::gui::look`]), each field named by its role as the function
/// of the look that reads it: the felts that hold things (the window's
/// ground, its panels, what is raised on them, the selected row), the
/// accent (the clay of what is pressed, the felt of what is active), the
/// thumb's clay, the threads, the inks and the glow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ui {
    /// The window's ground: the felt everything lies on.
    pub ground: Color,
    /// Panels: the list pane, the bottom bar.
    pub panel: Color,
    /// Raised on a panel: cards, menus, the palette overlay, a hovered
    /// row, the shown tab's patch.
    pub raised: Color,
    /// The selected row: light felt.
    pub selection: Color,
    /// Text on the selected row.
    pub selection_ink: Color,
    /// The thread: the edges that remain, a track's groove.
    pub thread: Color,
    /// The accent's thread: the ring round the focused control.
    pub accent_thread: Color,
    /// The thread the felt is sewn with: the running stitches round the
    /// panels and the felt buttons.
    pub stitch: Color,
    /// The accent: what is active, the clay of the button to take.
    pub accent: Color,
    /// The muted clay of the other buttons (secondary ones, chips).
    pub clay: Color,
    /// Text on the muted clay.
    pub clay_ink: Color,
    /// The track's thumb: pale clay.
    pub thumb: Color,
    /// Text on the accent.
    pub accent_ink: Color,
    /// Primary text.
    pub ink: Color,
    /// Secondary text and labels.
    pub dim_ink: Color,
    /// Hints, and what cannot be used now.
    pub faint_ink: Color,
    /// The glow round a button the pointer is over.
    pub glow: Color,
}

impl Ui {
    /// As made (Classic's): deep warm burgundy felt, a stage curtain
    /// (`docs/felt-plan.md`), cream ink, the accent's yellow as clay. It is
    /// the app's felt, not the menus' alone: the worn look's
    /// (`gui::look`), the lanes' default pen (`gui::lanes`) and the
    /// karaoke stage's own felt pieces all take it, so all of Classic's
    /// chrome is burgundy.
    pub const PLAIN: Ui = Ui {
        ground: Color::from_rgb8(0x2a, 0x12, 0x19),
        panel: Color::from_rgb8(0x4a, 0x20, 0x30),
        raised: Color::from_rgb8(0x5c, 0x2a, 0x3c),
        selection: Color::from_rgb8(0xf1, 0xe2, 0xc2),
        selection_ink: Color::from_rgb8(0x2a, 0x25, 0x3a),
        thread: Color::from_rgb8(0x1a, 0x0a, 0x10),
        accent_thread: Color::from_rgb8(0xff, 0xe7, 0x8a),
        stitch: Color::from_rgb8(0xd9, 0xcf, 0xb6),
        accent: Color::from_rgb8(0xf2, 0xc4, 0x3c),
        clay: Color::from_rgb8(0xcf, 0xc6, 0xb4),
        clay_ink: Color::from_rgb8(0x2a, 0x25, 0x3a),
        thumb: Color::from_rgb8(0xf6, 0xf0, 0xe4),
        accent_ink: Color::from_rgb8(0x3d, 0x2a, 0x0c),
        ink: Color::from_rgb8(0xf4, 0xec, 0xdc),
        dim_ink: Color::from_rgb8(0xbd, 0xbc, 0xd3),
        faint_ink: Color::from_rgb8(0x9a, 0x9b, 0xb5),
        glow: Color::from_rgb8(0xff, 0xd8, 0x70),
    };

    /// It on `felt`, a felt of its own.
    pub const fn felt(self, felt: Felt) -> Ui {
        const fn rgb(c: u32) -> Color {
            Color::from_rgb8((c >> 16) as u8, (c >> 8) as u8, c as u8)
        }
        Ui {
            ground: rgb(felt.ground),
            panel: rgb(felt.panel),
            raised: rgb(felt.raised),
            thread: rgb(felt.thread),
            ..self
        }
    }

    /// It with its inks a little whiter: to keep the menus' contrast on a
    /// lighter felt (Winter's blue-grey, Spring's sage).
    pub const fn whiter_ink(self) -> Ui {
        Ui {
            ink: Color::from_rgb8(0xfb, 0xf8, 0xf0),
            dim_ink: Color::from_rgb8(0xcf, 0xce, 0xdf),
            faint_ink: Color::from_rgb8(0xa9, 0xaa, 0xbf),
            ..self
        }
    }
}

/// A theme's felt, each colour `0xRRGGBB`: the ground, the panels, what is
/// raised on them, and the thread (darker than the ground).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Felt {
    /// The window's ground.
    pub ground: u32,
    /// Panels.
    pub panel: u32,
    /// Raised on a panel.
    pub raised: u32,
    /// The thread.
    pub thread: u32,
}

/// What comes down while the singing is at the top: how it is drawn is
/// its row of [`crate::gui::fx::flight::ROWS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flight {
    /// A flight of angels.
    Angels,
    /// A flight of little sheet ghosts.
    Ghosts,
    /// Disco balls let down on their strings, spinning, throwing rays
    /// and spots of light across the screen
    /// ([`crate::gui::fx::disco`]).
    DiscoBalls,
    /// Butterflies fluttering across, wandering, their wings beating
    /// ([`crate::gui::fx::butterflies`]).
    Butterflies,
    /// Beach balls bouncing in across the screen, spinning as they roll,
    /// squashing as they land ([`crate::gui::fx::beach`]).
    BeachBalls,
    /// Crows crossing the screen, flapping their wings and gliding
    /// ([`crate::gui::fx::crows`]).
    Crows,
}

impl Flight {
    /// Every flight, in its order (its row's).
    pub const ALL: [Flight; 6] = [
        Flight::Angels,
        Flight::Ghosts,
        Flight::DiscoBalls,
        Flight::Butterflies,
        Flight::BeachBalls,
        Flight::Crows,
    ];
}

/// The backdrop's colour grade over the story's scenes, in sRGB's encoding
/// (`crate::gui::backdrop::scenes::look::grade`): each pixel's colour taken
/// towards its grey or away from it ([`Grade::saturation`]), tinted with
/// its brightness kept ([`Grade::tint`]), its contrast spread about the
/// middle grey ([`Grade::contrast`]) and made brighter or darker
/// ([`Grade::light`]). The picture is otherwise shown as it is: a grade
/// changes its colour, never washes it out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grade {
    /// How much of its colour a pixel keeps: 1 as it is, less greyer,
    /// more more vivid.
    pub saturation: f32,
    /// Each channel's gain, the pixel's brightness kept after: 1, 1, 1
    /// none; more red than blue warmer, more blue colder.
    pub tint: Rgb,
    /// The contrast about the middle grey: 1 as it is, more deeper blacks
    /// and brighter whites.
    pub contrast: f32,
    /// How bright after: 1 as it is.
    pub light: f32,
}

impl Default for Grade {
    fn default() -> Grade {
        Grade::NONE
    }
}

impl Grade {
    /// No grade at all: every colour as it is.
    pub const NONE: Grade = Grade {
        saturation: 1.0,
        tint: [1.0; 3],
        contrast: 1.0,
        light: 1.0,
    };

    /// As the backdrop's shader reads it: the tint and the saturation,
    /// then the contrast and the light (the rest the shader's own).
    pub fn uniform(self) -> [[f32; 4]; 2] {
        let [r, g, b] = self.tint;
        [
            [r, g, b, self.saturation],
            [self.contrast, self.light, 0.0, 0.0],
        ]
    }

    /// The contrast it leaves a picture with, against the picture's own:
    /// its contrast and its light together (its tint and saturation keep
    /// each pixel's brightness).
    pub fn spread(self) -> f32 {
        self.contrast * self.light
    }
}

/// A theme: its name (as the settings file has it) and the names it was
/// saved under before, its title and what it is in a few words (as the
/// settings screen and the Synth tab show it), what it overrides (the
/// tiers' colours, the count-in's accent), how it dresses
/// the effects, the effects it holds throughout, its shader over the
/// backdrop, the backdrop's grade and its look.
#[derive(Debug)]
pub struct Theme {
    /// Its name.
    pub name: &'static str,
    /// The names it had before, which a settings file or a kept patch may
    /// still say: each read as this theme ([`Theme::named`]).
    pub formerly: &'static [&'static str],
    /// Its title.
    pub title: &'static str,
    /// What it is, in a few words.
    pub about: &'static str,
    /// The tiers' colours (sRGB), Good first, if it has its own.
    pub colors: Option<[Rgb; Tier::COUNT]>,
    /// The count-in's accent (sRGB), if it has its own.
    pub accent: Option<Rgb>,
    /// The fire's colours.
    pub fire: Ramp,
    /// The marquee's bulbs' colours.
    pub bulbs: Palette,
    /// What a bulb is.
    pub bulb: BulbShape,
    /// Its coins.
    pub coins: Coins,
    /// What comes down at the top.
    pub flight: Flight,
    /// The effects held throughout, at their strengths, whatever the
    /// singing (moved by their mods).
    pub always: &'static [Use],
    /// Its own shader over the backdrop, drawn into it before its look
    /// (in Karaoke mode, not on the Shader tab), if it has one.
    pub shader: Option<&'static Shader>,
    /// What over its backdrop is a thing, not light, made in felt and clay
    /// on the stage behind everything of it (the near snow, petals and
    /// leaves, the sun's disc, the moon), if anything.
    pub felt: Option<BackdropFelt>,
    /// The backdrop's grade.
    pub grade: Grade,
    /// The look over the backdrop, a preset by its id
    /// ([`jodel_looks::presets`]; none: none, the backdrop as it is): the
    /// one look Karaoke mode draws (no song has one of its own;
    /// [`crate::core::State::look`]).
    pub look: Option<&'static str>,
    /// The effects it draws in place of others, each the one it takes the
    /// place of, then its own: as strong as that one would be, that one
    /// not drawn ([`crate::gui::fx::Board`]).
    pub instead: &'static [(Fx, Fx)],
    /// How it dresses the diploma.
    pub diploma: Diploma,
    /// How it dresses the menus.
    pub ui: Ui,
}

/// What a theme makes over its backdrop in felt and clay
/// ([`Theme::felt`]): its things into a kit, over a frame of a size
/// (pixels) at a time (seconds, the song's).
pub type BackdropFelt = fn(&mut crate::gui::fx::crafts::Kit<'_>, (f32, f32), f32);

/// The themes, the first the default.
pub static THEMES: [&Theme; 6] = [&CLASSIC, &HALLOWEEN, &WINTER, &SPRING, &SUMMER, &FALL];

impl Theme {
    /// The game as made, every theme's base (`..Theme::PLAIN`): the tiers
    /// in their rows' colours, the count-in in the accent, every sound the
    /// palette's; the fire deep red to white hot, the marquee warm white
    /// bulbs on gold, the coins gold, disco balls coming down at the top,
    /// stage spotlights sweeping slowly over the backdrop; nothing held
    /// throughout, nothing drawn in another's place, no grade, the diploma
    /// and the menus as made. A theme names itself and says what it changes; a field
    /// added to [`Theme`] is said here once, and by the themes that change
    /// it. Classic is it, named.
    pub const PLAIN: Theme = Theme {
        name: "plain",
        title: "Plain",
        about: "the game as made",
        formerly: &[],
        colors: None,
        accent: None,
        fire: Ramp([
            [0.45, 0.03, 0.01],
            [1.0, 0.2, 0.02],
            [1.0, 0.55, 0.08],
            [1.0, 0.88, 0.35],
            [1.0, 0.98, 0.85],
        ]),
        bulbs: Palette {
            on: [1.0, 0.86, 0.5],
            glow: [1.0, 0.68, 0.22],
            off: [0.34, 0.25, 0.16],
            socket: [0.1, 0.06, 0.03],
            rim: [0.86, 0.64, 0.28],
        },
        bulb: BulbShape::Bulb,
        coins: Coins::GOLD,
        flight: Flight::DiscoBalls,
        always: &[],
        shader: Some(&crate::gui::backdrop::spotlights::SHADER),
        felt: None,
        grade: Grade::NONE,
        look: None,
        instead: &[],
        diploma: Diploma::PLAIN,
        ui: Ui::PLAIN,
    };

    /// The theme named `name` (now, or [`Theme::formerly`]), if there is
    /// one.
    pub fn named(name: &str) -> Option<&'static Theme> {
        THEMES
            .into_iter()
            .find(|t| t.name == name || t.formerly.contains(&name))
    }

    /// Its place among the themes ([`THEMES`]; one not there: the first's).
    pub fn place(&self) -> usize {
        THEMES.iter().position(|t| *t == self).unwrap_or(0)
    }

    /// `tier`'s colour (sRGB).
    pub fn color(&self, tier: Tier) -> Rgb {
        self.colors.map_or(tier.spec().color, |c| c[tier.index()])
    }

    /// The count-in's accent (sRGB).
    pub fn accent(&self) -> Rgb {
        self.accent
            .unwrap_or(crate::view::palette::ACCENT.map(|b| f32::from(b) / 255.0))
    }

    /// Whether it holds `fx` throughout.
    pub fn holds(&self, fx: Fx) -> bool {
        self.always.iter().any(|u| u.fx == fx)
    }

    /// Whether it draws `fx` in place of another ([`Theme::instead`]).
    pub fn puts_in(&self, fx: Fx) -> bool {
        self.instead.iter().any(|&(_, to)| to == fx)
    }

    /// How it dresses the effects, as the shaders read it ([`wgsl`]).
    pub fn uniform(&self) -> Uniform {
        Uniform {
            fire: self.fire.uniform(),
        }
    }
}

/// How a theme dresses the effects, as the shaders read it (`theme`): the
/// fire's colours, each a vec4 (its last unused). The bulbs and the rest
/// of its sprites are made in felt and clay on the processor
/// ([`crate::gui::fx::crafts`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniform {
    /// The fire's colours.
    pub fire: [[f32; 4]; FIRE_STOPS],
}

/// How many bytes [`Uniform`] is.
pub const UNIFORM_BYTES: u64 = std::mem::size_of::<Uniform>() as u64;

/// [`Uniform`] as the shaders declare it (`struct Theme`; the stage's
/// shader binds one as `theme`), with how many colours its array has
/// (`FIRE_STOPS`).
pub fn wgsl() -> String {
    format!(
        "const FIRE_STOPS: u32 = {FIRE_STOPS}u;
struct Theme {{
    fire: array<vec4<f32>, FIRE_STOPS>,
}};
"
    )
}

impl PartialEq for Theme {
    /// Themes are one by name.
    fn eq(&self, other: &Theme) -> bool {
        self.name == other.name
    }
}

impl Eq for Theme {}

impl Default for &'static Theme {
    fn default() -> &'static Theme {
        &CLASSIC
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfx::conductor::Atom;
    use crate::themes::swaps::{built_in_own, built_in_theme_patch};
    use jodel_synth::Patch;

    /// `theme`'s built-in patch for the instrument `name`.
    fn sound(theme: &Theme, name: &str) -> Patch {
        built_in_theme_patch(theme, name).unwrap_or_else(|| panic!("{}: {name}", theme.name))
    }

    /// Every theme named apart (its names before too, and each read as
    /// it), every patch it overrides an atom's once, every effect it holds
    /// throughout once and a screen pass; its grade a grade, never washing
    /// the picture out (its contrast never less than the picture's, its
    /// colour kept at least half, its tint and light gentle), its coins'
    /// colours some, its look a preset.
    #[test]
    fn every_theme_overrides_what_there_is_once() {
        let all = THEMES
            .iter()
            .flat_map(|t| t.formerly.iter().copied().chain([t.name]));
        let mut names: Vec<&str> = all.collect();
        let every = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), every);
        for t in THEMES {
            assert_eq!(Theme::named(t.name), Some(t));
            for old in t.formerly {
                assert_eq!(Theme::named(old), Some(t), "{old}");
            }
            for (i, u) in t.always.iter().enumerate() {
                assert!(t.always[i + 1..].iter().all(|v| v.fx != u.fx), "{:?}", u.fx);
                assert!(
                    u.fx.spec().is_screen(),
                    "{:?}: held throughout, it is a screen pass",
                    u.fx
                );
            }
            for (i, &(from, to)) in t.instead.iter().enumerate() {
                assert_ne!(from, to, "{}", t.name);
                assert!(t.instead[i + 1..].iter().all(|v| v.0 != from), "{from:?}");
                assert!(!t.holds(from), "{}: {from:?} held and put aside", t.name);
            }
            let g = t.grade;
            assert!(g.contrast >= 1.0 && g.spread() >= 1.0, "{}: {g:?}", t.name);
            assert!((0.5..=1.3).contains(&g.saturation), "{}: {g:?}", t.name);
            assert!(g.tint.iter().all(|c| (0.7..=1.4).contains(c)), "{}", t.name);
            assert!((0.85..=1.15).contains(&g.light), "{}: {g:?}", t.name);
            assert!(t.coins.colors.is_none_or(|c| !c.is_empty()), "{}", t.name);
            if let Some(id) = t.look {
                assert!(
                    jodel_looks::presets::named(id).is_some(),
                    "{}: {id}",
                    t.name
                );
            }
        }
        assert_eq!(Theme::named("fabulous"), None);
    }

    /// Classic is the game as made: every tier's colour its row's, every
    /// patch the palette's, the bulbs bulbs, the coins gold, disco balls
    /// coming down, its spotlights over the backdrop; nothing held and no
    /// grade.
    #[test]
    fn classic_overrides_nothing() {
        let c: &Theme = Default::default();
        assert_eq!(c, &CLASSIC);
        for t in Tier::ALL {
            assert_eq!(c.color(t), t.spec().color);
        }
        for a in Atom::ALL {
            assert!(!built_in_own(c, a.name()), "{a:?}");
        }
        let accent = crate::view::palette::ACCENT.map(|b| f32::from(b) / 255.0);
        assert_eq!(c.accent(), accent);
        assert_eq!(
            (c.bulb, c.coins.colors, c.coins.dress.code(), c.flight),
            (BulbShape::Bulb, None, 0, Flight::DiscoBalls)
        );
        assert!(c
            .shader
            .is_some_and(|s| *s == crate::gui::backdrop::spotlights::SHADER));
        assert!(c.always.is_empty() && c.grade == Grade::NONE && c.look.is_none());
        assert!(c.instead.is_empty());
        assert_eq!(c.diploma, Diploma::PLAIN);
        assert_eq!(c.ui, Ui::PLAIN);
    }

    /// Every theme's menus keep their words legible (WCAG's contrast): the
    /// ink at least 7 from every felt it lies on, the dim ink 4.5, the
    /// faint ink 3 on a panel and on raised felt (a disabled button's
    /// words), the accent's ink 7 on the accent and the
    /// accent 4.5 on a panel; on the selected row's light felt, as a row
    /// draws on it, the tones it reads its ink 7, its dim ink 4.5, its
    /// faint ink and every status colour 3; the felts step up from the
    /// ground to the selected row. (Under the pointer a row lies on the
    /// raised felt, or on a card a step into its shade: the inks are
    /// checked on both with the others.)
    #[test]
    fn every_themes_menus_are_legible() {
        fn luminance(c: Color) -> f32 {
            let lin = |v: f32| {
                if v <= 0.040_45 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b)
        }
        let contrast = |a: Color, b: Color| {
            let (a, b) = (luminance(a), luminance(b));
            (a.max(b) + 0.05) / (a.min(b) + 0.05)
        };
        for t in THEMES {
            let u = t.ui;
            // The felts, and a row under the pointer on a card.
            let hovered = crate::gui::look::lit(u.raised, -crate::gui::look::HOVER_SHADE);
            for felt in [u.ground, u.panel, u.raised, hovered] {
                assert!(contrast(u.ink, felt) >= 7.0, "{}: ink", t.name);
                assert!(contrast(u.dim_ink, felt) >= 4.5, "{}: dim ink", t.name);
            }
            // On a panel, and on the raised felt of a disabled button.
            for felt in [u.panel, u.raised] {
                assert!(contrast(u.faint_ink, felt) >= 3.0, "{}: faint", t.name);
            }
            // The selected row's light felt takes its own ink, its dim ink a
            // third of the way to the felt.
            assert!(contrast(u.selection_ink, u.selection) >= 7.0, "{}", t.name);
            let dim = crate::gui::style::mix(u.selection_ink, u.selection, 0.3);
            assert!(contrast(dim, u.selection) >= 4.5, "{}: selection", t.name);
            assert!(contrast(u.accent_ink, u.accent) >= 7.0, "{}", t.name);
            assert!(contrast(u.clay_ink, u.clay) >= 7.0, "{}: clay", t.name);
            assert!(contrast(u.accent, u.panel) >= 4.5, "{}: accent", t.name);
            let steps = [u.ground, u.panel, u.raised, u.selection].map(luminance);
            assert!(steps.is_sorted(), "{}: {steps:?}", t.name);
            crate::gui::look::wear(t);
            crate::gui::look::on_selection(1.0, || {
                use crate::gui::look::Tone;
                let tones = [
                    (Tone::Ink, 7.0),
                    (Tone::Dim, 4.5),
                    (Tone::Faint, 3.0),
                    (Tone::Accent, 3.0),
                    (Tone::Good, 3.0),
                    (Tone::Warn, 3.0),
                    (Tone::Fail, 3.0),
                    (Tone::Folder, 3.0),
                    (Tone::Source, 3.0),
                ];
                for (tone, least) in tones {
                    let c = contrast(tone.color(), u.selection);
                    assert!(c >= least, "{}: {tone:?} {c:.2} on the selection", t.name);
                }
            });
        }
        crate::gui::look::wear(&CLASSIC);
    }

    /// Every built-in instrument's patch (every theme's) is within its
    /// parameters' ranges (the Synth tab's sliders reach every value built
    /// in, and a patch kept as built reads back as built).
    #[test]
    fn every_patch_is_within_its_parameters_ranges() {
        let instruments = crate::instruments::Instruments::built_in();
        for e in instruments.list() {
            let instrument = instruments.get(&e.name).unwrap();
            let knobs = instrument
                .patches()
                .flat_map(|p| p.knobs().collect::<Vec<_>>());
            for n in knobs.filter(|n| n.applies) {
                let (spec, v) = (n.spec, n.value);
                let to = spec.kind.clamp(v);
                assert!(
                    (to - v).abs() <= 1e-6 * v.abs().max(1.0),
                    "{}: {} is {v}, out of {:?}",
                    e.name,
                    spec.key(),
                    spec.kind
                );
            }
        }
    }

    /// Halloween looks and sounds other than classic: every tier its own
    /// colour, its own accent, the fire green, jack-o'-lanterns, candy,
    /// ghosts, a cold grade, the fog held (its shader over the backdrop:
    /// none), its menus in felt of its own, and a saved "spooky" (its name
    /// before) read as it.
    #[test]
    fn halloween_is_its_own() {
        for t in Tier::ALL {
            assert_ne!(HALLOWEEN.color(t), t.spec().color, "{}", t.name());
        }
        assert_ne!(HALLOWEEN.accent(), CLASSIC.accent());
        let green = |r: &Ramp| r.0.iter().all(|c| c[1] >= c[0] && c[1] >= c[2]);
        assert!(green(&HALLOWEEN.fire) && !green(&CLASSIC.fire));
        assert_ne!(HALLOWEEN.bulbs, CLASSIC.bulbs);
        let dressed = (
            HALLOWEEN.bulb,
            HALLOWEEN.coins.colors.is_some(),
            HALLOWEEN.flight,
        );
        assert_eq!(dressed, (BulbShape::Jack, true, Flight::Ghosts));
        let g = HALLOWEEN.grade;
        assert!(g.tint[2] > g.tint[0] && g.saturation < 0.8 && g.contrast > 1.05);
        assert!(HALLOWEEN.holds(Fx::Fog) && HALLOWEEN.shader.is_none());
        assert_ne!(HALLOWEEN.ui, CLASSIC.ui);
        assert_eq!(Theme::named("spooky"), Some(&HALLOWEEN));
        assert!(built_in_own(&HALLOWEEN, "Chime"));
    }

    /// Winter looks and sounds other than classic: every tier its own
    /// colour, the fire cold (blue or violet over red throughout), the line
    /// sung frosted in the fire's place, Christmas lights, glass ornaments
    /// in silver and red, angels coming down, a cool grade a little
    /// desaturated, its snow shader over the backdrop, a diploma trimmed with
    /// holly, and its own sounds.
    #[test]
    fn winter_is_its_own() {
        for t in Tier::ALL {
            assert_ne!(WINTER.color(t), t.spec().color, "{}", t.name());
        }
        let cold = |r: &Ramp| r.0.iter().all(|c| c[2] >= c[0]);
        assert!(cold(&WINTER.fire) && !cold(&CLASSIC.fire));
        assert_eq!(WINTER.instead, [(Fx::LyricFire, Fx::LyricFrost)]);
        assert!(WINTER.puts_in(Fx::LyricFrost) && !CLASSIC.puts_in(Fx::LyricFrost));
        let dressed = (WINTER.bulb, WINTER.coins.dress.name, WINTER.flight);
        assert_eq!(dressed, (BulbShape::Lights, "ornaments", Flight::Angels));
        let coins = WINTER.coins.colors.expect("its ornaments' colours");
        assert!(coins.iter().any(|c| c[0] > 2.0 * c[2]), "a red");
        assert!(
            coins.iter().any(|c| c[0].min(c[1]).min(c[2]) > 0.6),
            "silver"
        );
        let g = WINTER.grade;
        assert!(g.saturation < 1.0 && g.saturation > HALLOWEEN.grade.saturation);
        assert!(g.tint[2] > g.tint[0]);
        assert!(WINTER
            .shader
            .is_some_and(|s| *s == crate::gui::backdrop::snow::SHADER));
        assert_eq!(WINTER.diploma.trim, Trim::Holly);
        for a in ["Pop", "CoinA", "Chime", "Ching", "Choir"] {
            assert_ne!(sound(&WINTER, a), sound(&CLASSIC, a), "{a}");
        }
        for a in ["Wah", "Singer"] {
            assert_ne!(sound(&WINTER, a), sound(&CLASSIC, a), "{a}");
            assert_ne!(sound(&WINTER, a), sound(&HALLOWEEN, a), "{a}");
        }
    }

    /// Spring looks and sounds its own: every tier its own colour, the
    /// fire in blossom pinks (the letters sung light enough to read), buds for bulbs, eggs and blossoms for
    /// coins, butterflies, its petals over the backdrop with a light grade,
    /// a flower wreath on the diploma, and its own sounds for every moment
    /// the table names, none another theme's.
    #[test]
    fn spring_is_its_own() {
        for t in Tier::ALL {
            assert_ne!(SPRING.color(t), t.spec().color, "{}", t.name());
        }
        let r = SPRING.fire.0;
        // Pink throughout: red most, green least.
        assert!(
            r.iter().all(|c| c[0] >= c[2] && c[2] > c[1]),
            "blossom pinks: {r:?}"
        );
        // The stops the sung letters take, light enough to read.
        let luma = |c: &[f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!(r[1..4].iter().all(|c| luma(c) > 0.5), "readable: {r:?}");
        let dressed = (SPRING.bulb, SPRING.coins.dress.name, SPRING.flight);
        assert_eq!(dressed, (BulbShape::Bud, "eggs", Flight::Butterflies));
        assert_eq!(SPRING.diploma.trim, Trim::Flowers);
        assert!(SPRING
            .shader
            .is_some_and(|s| *s == crate::gui::backdrop::petals::SHADER));
        assert!(SPRING.grade != Grade::NONE && SPRING.always.is_empty());
        for a in ["Pop", "CoinA", "Chime", "Ching", "Choir", "Wah", "Singer"] {
            for other in THEMES.iter().filter(|t| t.name != SPRING.name) {
                assert_ne!(sound(&SPRING, a), sound(other, a), "{} {a}", other.name);
            }
        }
    }

    /// Summer looks and sounds other than classic: every tier its own
    /// colour, its own accent, the fire from sunset orange to hot pink
    /// (pinker than red at its middle heats, never green), neon tubes,
    /// seashells and starfish, beach balls, a warm grade, its own shader
    /// over the backdrop, a sun and palms on the diploma, and every moment
    /// of the table its own patch.
    #[test]
    fn summer_is_its_own() {
        for t in Tier::ALL {
            assert_ne!(SUMMER.color(t), t.spec().color, "{}", t.name());
        }
        assert_ne!(SUMMER.accent(), CLASSIC.accent());
        let f = SUMMER.fire.0;
        assert!(f.iter().all(|c| c[1] <= c[0]), "{f:?}");
        assert!(f[1][2] > f[1][1] && f[3][1] > f[3][2], "pink, then orange");
        let dressed = (
            SUMMER.bulb,
            SUMMER.coins.dress.name,
            SUMMER.flight,
            SUMMER.diploma.trim,
        );
        let summer = (BulbShape::Neon, "shells", Flight::BeachBalls, Trim::Sun);
        assert_eq!(dressed, summer);
        assert!(SUMMER.coins.colors.is_some() && SUMMER.always.is_empty());
        let g = SUMMER.grade;
        assert!(g.tint[0] > g.tint[2] && g.saturation >= 1.0);
        assert!(SUMMER
            .shader
            .is_some_and(|s| *s == crate::gui::backdrop::summer::SHADER));
        for a in [
            "Pop", "PopBody", "Glint", "CoinA", "Chime", "Ching", "Choir", "Wah", "Singer",
        ] {
            for other in THEMES.iter().filter(|t| t.name != SUMMER.name) {
                assert_ne!(sound(&SUMMER, a), sound(other, a), "{} {a}", other.name);
            }
        }
    }

    /// Fall looks and sounds its own: every tier its own colour, its own
    /// accent, the fire crimson to amber (never green or blue), amber
    /// lanterns, the harvest for coins (its leaves in golds), crows, a warm
    /// grade a little muted, its leaves over the backdrop, nothing held, a copper
    /// border and a leaf wreath on the diploma (the seal the medal's own),
    /// and its own sounds for every moment the table names, none another
    /// theme's.
    #[test]
    fn fall_is_its_own() {
        for t in Tier::ALL {
            assert_ne!(FALL.color(t), t.spec().color, "{}", t.name());
        }
        assert_ne!(FALL.accent(), CLASSIC.accent());
        assert_ne!(FALL.fire, CLASSIC.fire);
        assert!(FALL.fire.0.iter().all(|c| c[0] >= c[1] && c[1] >= c[2]));
        let dressed = (FALL.bulb, FALL.coins.dress.name, FALL.flight);
        assert_eq!(dressed, (BulbShape::Lantern, "harvest", Flight::Crows));
        let golds = FALL.coins.colors.expect("its leaves' golds");
        assert!(golds.iter().all(|c| c[0] > c[2] && c[1] > c[2]));
        let g = FALL.grade;
        assert!(g.tint[0] > g.tint[2] && g.saturation < 1.0);
        assert!(FALL
            .shader
            .is_some_and(|s| *s == crate::gui::backdrop::leaves::SHADER));
        assert!(FALL.always.is_empty() && FALL.look.is_none() && FALL.instead.is_empty());
        let copper = |c: (Rgb, Rgb)| c.0[0] > c.0[1] && c.0[1] > c.0[2];
        assert!(FALL.diploma.border.is_some_and(copper));
        assert_eq!(FALL.diploma.trim, Trim::Leaves);
        for a in [
            "Pop", "PopBody", "CoinA", "Glint", "Chime", "Ching", "Choir", "Wah", "Singer",
        ] {
            assert!(built_in_own(&FALL, a), "{a}");
            for other in THEMES.iter().filter(|t| t.name != FALL.name) {
                assert_ne!(sound(&FALL, a), sound(other, a), "{} {a}", other.name);
            }
        }
    }

    /// The uniform lies where the shaders read it: every field a whole
    /// number of vec4s, in the order `struct Theme` declares them.
    #[test]
    fn the_uniform_lies_where_the_shaders_read_it() {
        use std::mem::offset_of;
        let fields = [("fire", offset_of!(Uniform, fire), "FIRE_STOPS", FIRE_STOPS)];
        let declared = wgsl();
        let mut at = 0;
        for (name, offset, count, vec4s) in fields {
            assert_eq!(offset, at, "{name}");
            let ty = match count {
                "" => "vec4<f32>".to_owned(),
                n => {
                    assert!(declared.contains(&format!("const {n}: u32 = {vec4s}u;")));
                    format!("array<vec4<f32>, {n}>")
                }
            };
            assert!(declared.contains(&format!("    {name}: {ty},")), "{name}");
            at += 16 * vec4s;
        }
        assert_eq!(UNIFORM_BYTES, at as u64);
        let u = HALLOWEEN.uniform();
        assert_eq!(u.fire[0][..3], HALLOWEEN.fire.0[0]);
    }
}
