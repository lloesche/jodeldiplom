//! Which pipeline draws a shape ([`Group`]): each is the stage's shader
//! with only its group's code (the rest left out where it is compiled), as
//! Apple's GPUs run a shader at the pace its dearest code sets, for every
//! pixel; a frame's shapes are drawn in runs of a group, in their order
//! ([`runs`]). The shader itself is composed here ([`shader`]).

use super::{Instance, Shape};
use crate::gui::fx::{self, Fx};

/// A group of shapes drawn by one pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Pills, capsules, sparks, discs and text.
    Plain,
    /// The liquid in the bubbles of the lyrics set in the middle.
    Bubble,
    /// The rays behind the diploma.
    Rays,
    /// The diploma's sheet read from its bake ([`Shape::Baked`]).
    Baked,
    /// The stage's pieces of felt and clay ([`Shape::Felt`],
    /// [`Shape::Clay`]): their swatches read three times a pixel, kept out
    /// of the plain shapes' pipeline.
    Made,
    /// The stage's bits of felt and clay, shaped and turned
    /// ([`Shape::FeltBit`], [`Shape::ClayBit`]): the themes' sprites, their
    /// outlines kept out of the lane's felt's pipeline.
    Bits,
    /// The words' strings of dough ([`Shape::Dough`]): their dough read
    /// from its strip, the light from the slope of their height.
    Dough,
    /// The words' labels inked by their dough ([`Shape::DoughInk`]).
    DoughInk,
    /// The singer's comet tail's light ([`Shape::Comet`]): its path's
    /// nearest point found pixel by pixel, kept out of the other pipelines.
    Comet,
    /// An effect's shapes ([`fx::Spec::kinds`]).
    Shapes(Fx),
    /// Text in an effect's lyric treatment ([`fx::Spec::lyric`]).
    Lyric(Fx),
}

/// The first code of the effects' shapes' groups, and of their lyric
/// treatments' ([`Group::code`]).
const SHAPES: u32 = 16;
const LYRIC: u32 = 48;
const _: () = assert!(Fx::COUNT as u32 <= LYRIC - SHAPES);

impl Group {
    /// How many codes there are ([`Group::code`] is below it).
    pub const CODES: usize = LYRIC as usize + Fx::COUNT;

    /// Every group, the stage's own then the effects' shapes' and their
    /// treatments'.
    pub fn all() -> Vec<Group> {
        let shapes = Fx::ALL.into_iter().filter(|f| !f.spec().kinds.is_empty());
        let lyrics = Fx::ALL.into_iter().filter(|f| f.spec().lyric.is_some());
        [
            Group::Plain,
            Group::Bubble,
            Group::Rays,
            Group::Baked,
            Group::Made,
            Group::Dough,
            Group::DoughInk,
            Group::Bits,
            Group::Comet,
        ]
        .into_iter()
        .chain(shapes.map(Group::Shapes))
        .chain(lyrics.map(Group::Lyric))
        .collect()
    }

    /// The groups the tiers' rows and the themes use: the stage's own,
    /// and those of every effect a row lists
    /// ([`crate::tiers::TierSpec::fx`]) or a theme holds throughout
    /// ([`crate::theme::Theme::always`]) or draws in another's place
    /// ([`crate::theme::Theme::instead`]). Their pipelines are made as the
    /// window opens; another effect's the first time it draws.
    pub fn used() -> Vec<Group> {
        let listed = |g: &Group| match g.effect() {
            Some(fx) => {
                crate::tiers::TIERS.iter().any(|t| t.fx.lists_fx(fx))
                    || crate::theme::THEMES
                        .iter()
                        .any(|t| t.holds(fx) || t.puts_in(fx))
            }
            None => true,
        };
        Group::all().into_iter().filter(listed).collect()
    }

    /// The groups used whose shapes can be light
    /// ([`super::StageFrame::lights`]): the plain shapes (sparks and
    /// discs), the effects drawing round the lane, where the light is
    /// ([`fx::Layer::Lane`]), and those drawing over everything (their big
    /// words' light, [`fx::Letters::glow`]).
    pub fn light() -> Vec<Group> {
        let lit = |g: &Group| match g.effect() {
            Some(fx) => [fx::Layer::Lane, fx::Layer::Over]
                .iter()
                .any(|l| fx.spec().at.contains(l)),
            None => *g == Group::Plain,
        };
        Group::used().into_iter().filter(lit).collect()
    }

    /// Whether what it draws keeps still as the screen shakes: an
    /// effect's that says so ([`fx::Spec::still`]); the shader's `STILL`,
    /// a constant of its pipeline.
    pub fn still(self) -> bool {
        self.effect().is_some_and(|fx| fx.spec().still)
    }

    /// The effect whose code its pipeline carries, if any.
    fn effect(self) -> Option<Fx> {
        match self {
            Group::Shapes(fx) | Group::Lyric(fx) => Some(fx),
            _ => None,
        }
    }

    /// The group that draws `i`: text in a treatment its treatment's, an
    /// effect's shape its effect's, the stage's own by their kind.
    pub fn of(i: &Instance) -> Group {
        if i.is(Shape::Text) {
            return Fx::of_treatment(i.params[3]).map_or(Group::Plain, Group::Lyric);
        }
        let k = i.params[0];
        if let Some((fx, _)) = Fx::of_kind(k) {
            return Group::Shapes(fx);
        }
        Shape::of(k).map_or(Group::Plain, Shape::group)
    }

    /// As the shader takes it (`GROUP`, and its `G_` constants): the
    /// stage's own 0 to 8, an effect's shapes [`SHAPES`] on, its
    /// treatment's [`LYRIC`] on.
    pub fn code(self) -> u32 {
        match self {
            Group::Plain => 0,
            Group::Bubble => 1,
            Group::Rays => 2,
            Group::Baked => 3,
            Group::Made => 4,
            Group::Dough => 5,
            Group::DoughInk => 6,
            Group::Bits => 7,
            Group::Comet => 8,
            Group::Shapes(fx) => SHAPES + fx.index() as u32,
            Group::Lyric(fx) => LYRIC + fx.index() as u32,
        }
    }
}

/// `instances` in runs of a [`Group`] each, in their order, `from` the
/// first's index in the buffer.
pub(super) fn runs(instances: &[Instance], from: u32) -> Runs {
    let mut runs = Runs::new();
    for (i, s) in (from..).zip(instances) {
        let g = Group::of(s);
        match runs.last_mut() {
            Some((last, range)) if *last == g => range.end = i + 1,
            _ => runs.push((g, i..i + 1)),
        }
    }
    runs
}

/// Runs of a frame's instances, a [`Group`] each ([`runs`]).
pub(super) type Runs = Vec<(Group, std::ops::Range<u32>)>;

/// A name as the shader's constants have it: in capitals, words joined.
pub fn wgsl_name(name: &str) -> String {
    name.to_uppercase().replace(' ', "_")
}

/// The kinds as the shader takes them: the stage's own and every
/// effect's (`K_` and its name).
fn kinds_wgsl() -> String {
    let own = (Shape::ALL.into_iter()).map(|k| (wgsl_name(k.name()), k.code() as u32));
    let effects = Fx::ALL.into_iter().flat_map(|fx| {
        (fx.spec().kinds.iter().enumerate())
            .map(move |(n, name)| (wgsl_name(name), fx.kind(n as u32) as u32))
    });
    own.chain(effects)
        .map(|(name, k)| format!("const K_{name}: u32 = {k}u;\n"))
        .collect()
}

/// The groups as the shader takes them ([`Group`]): `G_` and its name, and
/// where the effects' shapes' and treatments' begin.
fn groups_wgsl() -> String {
    let own = [
        "PLAIN",
        "BUBBLE",
        "RAYS",
        "BAKED",
        "MADE",
        "DOUGH",
        "DOUGH_INK",
        "BITS",
        "COMET",
    ]
    .iter()
    .enumerate()
    .map(|(g, name)| format!("const G_{name}: u32 = {g}u;\n"));
    let parts = [("SHAPES", SHAPES), ("LYRIC", LYRIC)]
        .map(|(name, g)| format!("const G_{name}: u32 = {g}u;\n"));
    own.chain(parts).collect()
}

/// The stage's shader drawing `group`: the menus' plates' shapes
/// ([`crate::gui::widgets::plate::gpu::shape`]), `stage.wgsl`, its kinds
/// ([`kind`]), the liquid's maths
/// ([`crate::gui::stage::shapes::liquid::wgsl`]), a string's nearest point
/// ([`crate::gui::stage::shapes::snake::wgsl`]), the shine's clock
/// ([`crate::gui::shine::stage_wgsl`]), the text's pop and the shared
/// noise ([`crate::gui::stage::shapes::glory::wgsl`]), the diploma's rays
/// ([`crate::gui::stage::shapes::rays::wgsl`]), the words' dough
/// ([`crate::gui::stage::shapes::dough::wgsl`]), the effects (only the group's
/// own effect's code: [`fx::wgsl::wgsl`]), the music ([`fx::music::wgsl`])
/// and how the theme dresses the effects ([`crate::theme::wgsl`]).
pub fn shader(group: Group) -> String {
    let own: Vec<Fx> = group.effect().into_iter().collect();
    compose(group, &own)
}

/// The stage's shader as the plain shapes' pipeline has it, with every
/// effect's code too: what the shaders' checks run the effects' maths in.
#[cfg(test)]
pub fn every_effect_shader() -> String {
    compose(Group::Plain, &Fx::ALL)
}

/// The stage's shader drawing `group`, with `effects`' code.
fn compose(group: Group, effects: &[Fx]) -> String {
    format!(
        "const GROUP: u32 = {}u;\n// An effect's that keeps still as the screen shakes.\nconst STILL: bool = {};\n{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
        group.code(),
        group.still(),
        groups_wgsl(),
        kinds_wgsl(),
        super::SCREEN_WGSL,
        crate::gui::widgets::plate::gpu::shape(),
        include_str!("../../stage.wgsl"),
        crate::gui::stage::shapes::liquid::wgsl(),
        crate::gui::stage::shapes::snake::wgsl(),
        crate::gui::shine::stage_wgsl(),
        crate::gui::stage::shapes::glory::wgsl(),
        crate::gui::stage::shapes::rays::wgsl(),
        crate::gui::widgets::plate::gpu::surface(),
        crate::gui::stage::shapes::made::wgsl(),
        crate::gui::stage::shapes::bits::wgsl(),
        crate::gui::stage::shapes::dough::wgsl(),
        crate::gui::stage::comet::wgsl(),
        fx::wgsl::wgsl(effects),
        fx::music::wgsl(),
        crate::theme::wgsl(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::rainbow::{BANDS, SWIRL};

    /// The window's numbers lie where the shaders read them: the fields in
    /// the same order, each vec2 on 8 bytes, the whole a multiple of 16.
    #[test]
    fn the_screen_s_fields_lie_where_the_shaders_read_them() {
        use super::super::{Screen, SCREEN_BYTES, SCREEN_WGSL};
        use std::mem::offset_of;
        let fields = [
            ("size", offset_of!(Screen, size), "vec2<f32>"),
            ("srgb", offset_of!(Screen, srgb), "f32"),
            ("atlas", offset_of!(Screen, atlas), "f32"),
            ("time", offset_of!(Screen, time), "f32"),
            ("pad", offset_of!(Screen, pad), "f32"),
            ("origin", offset_of!(Screen, origin), "vec2<f32>"),
            ("shake", offset_of!(Screen, shake), "vec2<f32>"),
            ("tail", offset_of!(Screen, tail), "vec2<f32>"),
        ];
        let declared: Vec<String> = (SCREEN_WGSL.lines())
            .skip_while(|l| !l.starts_with("struct Screen"))
            .skip(1)
            .take_while(|l| !l.starts_with('}'))
            .map(|l| l.trim().trim_end_matches(',').to_string())
            .collect();
        let mut at = 0usize;
        for ((name, offset, ty), line) in fields.iter().zip(&declared) {
            assert_eq!(line, &format!("{name}: {ty}"));
            let (align, size) = if *ty == "f32" { (4, 4) } else { (8, 8) };
            at = at.next_multiple_of(align);
            assert_eq!(*offset, at, "{name}");
            at += size;
        }
        assert_eq!(declared.len(), fields.len());
        assert_eq!(SCREEN_BYTES, at as u64);
        assert_eq!(SCREEN_BYTES % 16, 0);
    }

    /// A pipeline keeps still as the screen shakes (its `STILL`, a
    /// constant of its own) only where its effect says so: the edges on
    /// fire do, the bits (the marquee bulbs among them), the slam and the
    /// stage's own shapes shake with the screen.
    #[test]
    fn only_an_effect_that_says_so_keeps_still() {
        for g in Group::all() {
            let src = shader(g);
            let still = g.effect().is_some_and(|fx| fx.spec().still);
            assert_eq!(g.still(), still, "{g:?}");
            assert!(
                src.contains(&format!("const STILL: bool = {still};")),
                "{g:?}"
            );
        }
        assert!(Group::Shapes(Fx::EdgeFire).still());
        for g in [Group::Bits, Group::Shapes(Fx::Slam), Group::Plain] {
            assert!(!g.still(), "{g:?}");
        }
        assert!(include_str!("../../stage.wgsl")
            .contains("select(screen.shake, vec2<f32>(0.0), STILL)"));
    }

    /// Every group a code of its own below [`Group::CODES`]; the stage's
    /// own kinds' names in their order.
    #[test]
    fn every_group_has_a_code_of_its_own() {
        let all = Group::all();
        let mut codes: Vec<u32> = all.iter().map(|g| g.code()).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), all.len());
        assert!(codes.iter().all(|&c| (c as usize) < Group::CODES));
        let named = [
            (Shape::Pill.code(), "pill"),
            (Shape::Text.code(), "text"),
            (Shape::Liquid.code(), "liquid"),
            (Shape::Dough.code(), "dough"),
            (Shape::DoughInk.code(), "dough ink"),
        ];
        for (k, n) in named {
            assert_eq!(Shape::name_of(k), n);
        }
        assert_eq!(Shape::name_of(99.0), "?");
        let light = Group::light();
        for g in [
            Group::Plain,
            Group::Shapes(Fx::Glow),
            Group::Shapes(Fx::Flames),
            Group::Shapes(Fx::Slam),
        ] {
            assert!(light.contains(&g), "{g:?}");
        }
        assert!(!light.contains(&Group::Shapes(Fx::Rainbow)));
        let used = Group::used();
        for g in [
            Group::Rays,
            Group::Lyric(Fx::Rainbow),
            Group::Shapes(Fx::EdgeFire),
            Group::Shapes(Fx::Fog),
            Group::Bits,
            Group::Shapes(Fx::Slam),
            Group::Lyric(Fx::LyricFire),
            // Winter's line frosted in the fire's place.
            Group::Lyric(Fx::LyricFrost),
        ] {
            assert!(used.contains(&g), "{g:?}");
        }
    }

    /// Each pipeline's shader carries only its own effect's code (the
    /// effects' shared helpers only with an effect's), and picks what it
    /// draws by its group's constant alone (`GROUP ==`): no effect's code
    /// in another's pipeline, nor a choice among effects or groups made
    /// pixel by pixel. That is what keeps the stage fast on Apple's GPUs,
    /// which run a shader at the pace of its dearest code for every pixel
    /// (PERFORMANCE.md: the stage pass went from 4.0 / 5.7 / 10.9 ms a
    /// frame to 0.28 / 0.34 / 1.85 ms on an M-series Mac by this).
    #[test]
    fn each_pipeline_carries_only_its_own_effect_and_picks_by_its_group() {
        let why = "each pipeline must carry only its own effect's code and pick by \
                   `GROUP ==` alone (PERFORMANCE.md, the stage's pipelines)";
        for g in Group::all() {
            let src = shader(g);
            for fx in Fx::ALL {
                let s = fx.spec();
                let own = g.effect() == Some(fx);
                if let Some(code) = s.wgsl {
                    let carries = src.contains(&code());
                    assert_eq!(carries, own, "{g:?} and {fx:?}'s code: {why}");
                }
                let number = format!("FX_{}", wgsl_name(s.ident));
                let used = src.match_indices(&number).filter(|&(at, _)| {
                    let line_start = src[..at].rfind('\n').map_or(0, |n| n + 1);
                    !src[line_start..].starts_with("const ")
                });
                for (at, _) in used {
                    let read = src[..at].ends_with("looks[");
                    assert!(read, "{g:?}: {number} only reads its look: {why}");
                }
            }
            let helpers = src.contains("fn fx_heat(");
            assert_eq!(helpers, g.effect().is_some(), "{g:?}'s helpers: {why}");
            for line in src.lines().map(str::trim) {
                if line.contains(" G_") && !line.starts_with("const ") {
                    let by_group =
                        line.starts_with("if GROUP == G_") || line.starts_with("if GROUP >= G_");
                    assert!(by_group, "{g:?}: `{line}`: {why}");
                }
            }
        }
    }

    /// The screen passes draw only strips (round the screen's edges, round
    /// the lane: each no more than half the screen one way, none of an
    /// effect's own kinds over another) or small bits of felt and clay (the
    /// bulbs: each a few hundredths of the screen), never the whole screen:
    /// a pass over every pixel is what a frame cannot afford on a 3024 ×
    /// 1964 screen (PERFORMANCE.md).
    #[test]
    fn the_screen_passes_draw_only_strips() {
        let area = (0.0, 0.0, 3024.0, 1964.0);
        let lane = crate::gui::stage::Lane::new(area, 10.0);
        let at = crate::gui::stage::Stage::default().screen_at(area, &lane);
        for fx in Fx::ALL.into_iter().filter(|f| f.spec().is_screen()) {
            let uses: &'static [fx::Use] = Box::leak(Box::new([fx::Use::of(fx, 1.0)]));
            let row = fx::Effects {
                held: uses,
                ..fx::Effects::NONE
            };
            let mut board = fx::Board::default();
            let step = crate::gui::streak::Step {
                glow: crate::gui::shine::Glow {
                    level: 1.0,
                    from: 1.0,
                    since: -10.0,
                },
                ..crate::gui::streak::Step::default()
            };
            let frame = board.frame_of([(1.0, &row)].into_iter(), &step, &fx::Music::NEUTRAL, 10.0);
            let (mut shapes, mut sprays, mut letters, mut shake) =
                (Vec::new(), Vec::new(), Vec::new(), [0.0; 2]);
            let mut out = fx::Out {
                shapes: &mut shapes,
                sprays: &mut sprays,
                letters: &mut letters,
                shake: &mut shake,
            };
            board.draw(&at, &frame, &mut out);
            let why = "a screen pass draws only strips (PERFORMANCE.md, the stage's pipelines)";
            assert!(!shapes.is_empty(), "{fx:?} draws");
            let bit = |i: &Instance| i.is(Shape::FeltBit) || i.is(Shape::ClayBit);
            for (n, a) in shapes.iter().enumerate() {
                let (w, h) = (a.quad[2] - a.quad[0], a.quad[3] - a.quad[1]);
                if bit(a) {
                    assert!(
                        w * h <= area.2 * area.3 * 0.01,
                        "{fx:?}: {:?} {why}",
                        a.quad
                    );
                    continue;
                }
                let strip = w <= area.2 / 2.0 || h <= area.3 / 2.0;
                assert!(strip, "{fx:?}: {:?} {why}", a.quad);
                for b in shapes[n + 1..].iter().filter(|b| !bit(b)) {
                    let apart = a.quad[2] <= b.quad[0]
                        || b.quad[2] <= a.quad[0]
                        || a.quad[3] <= b.quad[1]
                        || b.quad[3] <= a.quad[1];
                    assert!(apart, "{fx:?}: {:?} over {:?}: {why}", a.quad, b.quad);
                }
            }
        }
    }

    /// A frame's shapes in runs by group, text apart by its treatment: the
    /// plain text, the rainbow's, plain again, the rainbow's bands.
    #[test]
    fn runs_split_by_group_and_treatment() {
        let shape = |k: f32, treat: f32| Instance {
            params: [k, 0.0, 0.0, treat],
            ..Instance::default()
        };
        let rainbow = Fx::Rainbow.treatment_code();
        let frame = [
            shape(Shape::Pill.code(), 0.0),
            shape(Shape::Text.code(), 0.0),
            shape(Shape::Text.code(), rainbow),
            shape(Shape::Text.code(), rainbow),
            shape(Shape::Disc.code(), 0.0),
            shape(BANDS, 0.0),
            shape(SWIRL, 0.0),
        ];
        let got: Vec<(Group, std::ops::Range<u32>)> = runs(&frame, 10);
        assert_eq!(
            got,
            vec![
                (Group::Plain, 10..12),
                (Group::Lyric(Fx::Rainbow), 12..14),
                (Group::Plain, 14..15),
                (Group::Shapes(Fx::Rainbow), 15..17),
            ]
        );
    }
}
