//! Each theme's sprites made in felt and clay, drawn by the stage's own GPU
//! passes as Karaoke mode draws them (`docs/felt-plan.md`, stage 4): on the
//! theme's ground felt, its coins in its dress (each look at a few spins),
//! its flight's figures (each at a few moments of its motion), its bulbs
//! round a lane (unlit, lit, flashing) and what falls over its backdrop.
//! Saved as `OUT/sprites-<theme>.png`. With `--spins`, its flight's first
//! figure large instead of what falls, at eight turns and squashed as it
//! lands, light where it is lit: `OUT/spins-<theme>.png`.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example theme_sprites -- OUT [--theme NAME] [--scale S] [--spins]
//! ```

use std::path::{Path, PathBuf};

use iced::{Point, Rectangle, Size};
use jodeldiplom::gui::fx::bulbs::Bulb;
use jodeldiplom::gui::fx::crafts::Kit;
use jodeldiplom::gui::fx::flight::{self, Row};
use jodeldiplom::gui::fx::{fog, Fx};
use jodeldiplom::gui::particles::{self, Look, Sprite, DRESSES};
use jodeldiplom::gui::present::Offscreen;
use jodeldiplom::gui::stage::gpu::{Instance, StageFrame};
use jodeldiplom::gui::stage::shapes::made;
use jodeldiplom::gui::widgets::plate::Felt;
use jodeldiplom::theme::{Theme, THEMES};

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// The frame's size at scale 1.
const SIZE: (f32, f32) = (1280.0, 800.0);

fn main() {
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(args.first().expect("OUT"));
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let scale: f32 = value("--scale").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let only = value("--theme");
    let spun = args.iter().any(|a| a == "--spins");
    std::fs::create_dir_all(&out).expect("the output folder");
    let mut gpu = Offscreen::new(false).expect("a GPU");
    println!("on {}", gpu.name);
    let (w, h) = ((SIZE.0 * scale) as u32, (SIZE.1 * scale) as u32);
    for theme in THEMES.iter().copied() {
        if only.as_deref().is_some_and(|o| o != theme.name) {
            continue;
        }
        let frame = sheet(theme, scale, spun);
        let name = if spun { "spins" } else { "sprites" };
        let path = out.join(format!("{name}-{}.png", theme.name));
        save(&mut gpu, &frame, (w, h), &path);
        println!("{}", path.display());
    }
}

/// `theme`'s sprites at `scale`, its flight's first figure large at a few
/// turns over the lower part (`spun`) or what falls there.
fn sheet(theme: &'static Theme, scale: f32, spun: bool) -> StageFrame {
    jodeldiplom::gui::look::wear(theme);
    let mut frame = StageFrame::bare(1.0, theme);
    let unit = scale;
    let size = (SIZE.0 * scale, SIZE.1 * scale);
    let whole = Rectangle::new(Point::ORIGIN, Size::new(SIZE.0, SIZE.1));
    let ground = Felt::new(whole, 0.0, theme.ui.ground).seed(7).piece();
    frame.instances.push(made::instance(&ground, unit));
    // What the theme's shader over the backdrop leaves to felt and clay,
    // over the lower part, behind the rest.
    if spun {
        spins(&mut Kit::new(unit, &mut frame.instances), theme, scale);
    } else if let Some(felt) = theme.felt {
        let mut falling = Vec::new();
        felt(&mut Kit::new(unit, &mut falling), size, 3.0);
        let low = |i: &Instance| i.shape[1] > 420.0 * scale;
        frame.instances.extend(falling.into_iter().filter(low));
    }
    let mut kit = Kit::new(unit, &mut frame.instances);
    coins(&mut kit, theme, scale);
    figures(&mut kit, theme, scale);
    // The bulbs: a row of them at every light from unlit to overdriven, in
    // the theme's shape and colours.
    let shaped = jodeldiplom::gui::fx::bulbs::SHAPES[theme.bulb as usize];
    for k in 0..12 {
        let b = Bulb {
            at: ((70.0 + k as f32 * 70.0) * scale, 330.0 * scale),
            r: 22.0 * scale,
            glowing: k as f32 / 7.0,
            bright: 1.0,
            k,
        };
        kit.seed(900 + k as u32);
        (shaped.one)(&b, &theme.bulbs, &mut kit);
    }
    // Its fog where it holds one.
    if theme.holds(Fx::Fog) {
        let felt = theme.ui.raised;
        fog::puffs(&mut kit, (size, felt), 3.0, (1.0, fog::SPEC.params, 1.0));
    }
    frame
}

/// The theme's coins: every look of its dress (gold where it has none), in
/// a few of its colours, at a few spins.
fn coins(kit: &mut Kit, theme: &'static Theme, scale: f32) {
    let dress = theme.coins.dress;
    let colors: Vec<[f32; 3]> = theme
        .coins
        .colors
        .map_or(vec![[1.0, 0.78, 0.25]], |c| c.to_vec());
    let looks: Vec<Look> = if dress.looks.is_empty() {
        vec![Look::Gold, Look::Coin]
    } else {
        let d = dress.code();
        (0..dress.looks.len() as u8)
            .map(|i| Look::Dressed(d, i))
            .collect()
    };
    for (row, look) in looks.iter().enumerate() {
        for k in 0..8 {
            let rgb = match look {
                Look::Dressed(d, i) => DRESSES[usize::from(*d)].looks[usize::from(*i)]
                    .rgb
                    .unwrap_or(colors[k % colors.len()]),
                _ => colors[k % colors.len()],
            };
            let p = Sprite {
                at: (
                    (70.0 + k as f32 * 70.0) * scale,
                    (60.0 + row as f32 * 70.0) * scale,
                ),
                half: (22.0 * scale, 22.0 * scale),
                alpha: 1.0,
                rgb,
                look: *look,
                turn: k as f32 * 0.45,
            };
            let make = particles::made(*look).expect("a made look");
            kit.seed(k as u32 * 13 + row as u32);
            make(&p, kit);
        }
    }
}

/// The theme's flight's figures at moments of their motion, side by side.
fn figures(kit: &mut Kit, theme: &'static Theme, scale: f32) {
    let row = Row::of(theme.flight);
    let kinds = [Some(row.kind), row.body].into_iter().flatten();
    let s = flight::flight(
        theme.flight,
        (SIZE.0 * scale, SIZE.1 * scale * 0.6),
        70.0 * scale,
        0.0,
        4245,
    );
    let mut shown = 0;
    for t in [1.5f32, 2.3, 3.1, 3.9] {
        for kind in kinds.clone() {
            let spray = particles::Spray { kind, ..s };
            for q in 0..particles::QUADS {
                let Some(mut p) = particles::sprite(&spray, q, t) else {
                    continue;
                };
                let Some(make) = particles::made(p.look) else {
                    continue;
                };
                if p.look == Look::Wire || shown >= 6 {
                    continue;
                }
                p.at = ((680.0 + shown as f32 * 110.0) * scale, 150.0 * scale);
                p.alpha = 1.0;
                kit.seed(shown);
                make(&p, kit);
                shown += 1;
            }
        }
    }
}
/// The theme's flight's first made figure large over the lower part: a row
/// at eight turns (an eighth of a turn apart), then one squashed as it
/// lands, as wide again and lower, at a few turns.
fn spins(kit: &mut Kit, theme: &'static Theme, scale: f32) {
    let row = Row::of(theme.flight);
    let s = flight::flight(
        theme.flight,
        (SIZE.0 * scale, SIZE.1 * scale * 0.6),
        70.0 * scale,
        0.0,
        4245,
    );
    let first = [Some(row.kind), row.body]
        .into_iter()
        .flatten()
        .flat_map(|kind| {
            let spray = particles::Spray { kind, ..s };
            (0..particles::QUADS).filter_map(move |q| particles::sprite(&spray, q, 3.1))
        })
        .find(|p| p.look != Look::Wire && particles::made(p.look).is_some());
    let Some(p) = first else {
        return;
    };
    let make = particles::made(p.look).expect("a made look");
    let r = 58.0 * scale;
    for k in 0..8 {
        let turned = Sprite {
            at: ((90.0 + k as f32 * 150.0) * scale, 500.0 * scale),
            half: (r, r),
            alpha: 1.0,
            turn: k as f32 * std::f32::consts::TAU / 8.0,
            ..p
        };
        kit.seed(700 + k);
        make(&turned, kit);
    }
    for k in 0..4 {
        let squashed = Sprite {
            at: ((150.0 + k as f32 * 300.0) * scale, 700.0 * scale),
            half: (r * 1.17, r * 0.76),
            alpha: 1.0,
            turn: k as f32 * 1.1,
            ..p
        };
        kit.seed(800 + k);
        make(&squashed, kit);
    }
}

/// `frame` drawn `size` and saved as a PNG at `path`.
fn save(gpu: &mut Offscreen, frame: &StageFrame, (w, h): (u32, u32), path: &Path) {
    gpu.set_backdrop(None, w, h);
    gpu.set_stage(Some(frame), w, h);
    let shown = gpu.show_frame(w, h).expect("a frame");
    let mut img = image::RgbImage::new(w, h);
    for (i, p) in shown.iter().enumerate() {
        img.put_pixel(
            i as u32 % w,
            i as u32 / w,
            image::Rgb([(p >> 16) as u8, (p >> 8) as u8, *p as u8]),
        );
    }
    let mut png = durable::AtomicFile::create(path).expect("write the PNG");
    img.write_to(&mut png, image::ImageFormat::Png)
        .expect("a PNG");
    png.commit().expect("write the PNG");
}
