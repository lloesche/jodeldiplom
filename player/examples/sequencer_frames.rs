//! The moment sequencer's widgets drawn as the window draws them (iced's
//! headless renderer on the GPU, the player's own fonts), over a sample
//! moment ("Rung: Amazing ×16" in A minor: brass climbing, a bell, a riser,
//! coins as a drum track, glitter): the overview alone, the overview with
//! a note under the keys' cursor, and the overview with the brass's piano
//! roll open under it, at a few sizes. Saved as PNGs into `OUT_DIR`
//! (`sequencer-<scene>-<W>x<H>.png`, written whole), at scale 2.
//!
//! ```text
//! cargo run -p jodeldiplom --example sequencer_frames -- OUT_DIR [--theme NAME]
//! ```

mod headless;

use std::path::PathBuf;
use std::time::Instant;

use iced::widget::{column, container, text};
use iced::{Element, Fill, Size, Widget as _};
use jodel_rhythm::key::Key;
use jodeldiplom::gui::look::{self, size, space, Tone};
use jodeldiplom::gui::widgets::{self, sequencer};
use jodeldiplom::gui::window::Message;
use jodeldiplom::tiers::Tier;
use sequencer::{Focus, Moment, Note, Scale, Tiers, Track, View};

use headless::Headless;

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// A track named `name` at `level`, playing from `from` up, its `notes`.
fn track(name: &str, level: f32, from: &str, notes: Vec<Note>) -> Track {
    Track {
        tiers: Tiers::from(Tier::named(from)),
        level,
        notes,
        ..Track::new(name)
    }
}

/// The sample moment: two bars.
fn moment() -> Moment {
    // Brass climbing the scale in pairs, a chord to land on.
    let mut brass: Vec<Note> = [1u8, 3, 5, 6, 8, 9, 10]
        .iter()
        .enumerate()
        .map(|(k, &d)| Note::new(k as u16 * 3, 2, d).velocity(0.7 + 0.04 * k as f32))
        .collect();
    brass.extend([
        Note::new(24, 8, 12),
        Note::new(24, 8, 10),
        Note::new(24, 8, 8),
    ]);
    let bell = vec![
        Note::new(0, 4, 8),
        Note::new(8, 4, 12),
        Note::new(16, 4, 10),
        Note::new(24, 6, 15),
    ];
    let riser = vec![
        Note::new(0, 8, 1),
        Note::new(8, 8, 3),
        Note::new(16, 8, 5).velocity(0.85),
    ];
    let coins = (0..32)
        .filter(|s| s % 4 == 0 || s % 8 == 6 || *s >= 28)
        .map(|s| Note::new(s, 1, 1).velocity(if s % 8 == 0 { 1.0 } else { 0.55 }))
        .collect();
    let glitter = (0..32)
        .filter(|s| s % 2 == 1)
        .map(|s| Note::new(s, 1, [9u8, 11, 13, 12, 15, 14][usize::from(s) % 6]).velocity(0.45))
        .collect();
    let mut coins = track("Coins", 0.55, "Good", coins);
    coins.drum = true;
    Moment {
        name: "Rung: Amazing ×16".into(),
        steps: 32,
        tracks: vec![
            track("Brass", 0.8, "Awesome", brass),
            track("Bell", 0.6, "Great", bell),
            track("Riser", 0.45, "Amazing", riser),
            coins,
            track("Glitter", 0.35, "Diva", glitter),
        ],
    }
}

/// A title over `content`, both on the felt ground.
fn framed<'a>(title: String, content: Element<'a, Message>) -> Element<'a, Message> {
    widgets::ground(
        container(
            column![
                text(title)
                    .size(size::TITLE)
                    .font(look::font::title())
                    .style(Tone::Ink.text()),
                content,
            ]
            .spacing(space::M),
        )
        .padding(space::XL),
    )
    .into()
}

/// The overview of `moment` as `view` has it, the brass's roll under it
/// where `roll`.
fn scene(moment: &Moment, view: View, roll: bool) -> Element<'_, Message> {
    let scale = Scale::of(Key::on(9, true));
    let steps = sequencer::steps(moment, view, |_| Message::Wake);
    let title = format!("{} · {}", moment.name, scale.key_name());
    if !roll {
        return framed(title, steps);
    }
    let track = view.selected.unwrap_or(0);
    let name = &moment.tracks[track].name;
    let roll = sequencer::piano_roll(moment, track, scale, view, |_| Message::Wake);
    let caption = text(format!("{name}: its notes"))
        .size(size::LABEL)
        .font(look::font::label())
        .style(Tone::Dim.text());
    let both = column![steps, caption, container(roll).width(Fill).height(Fill)]
        .spacing(space::S)
        .boxed();
    framed(title, both)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(args.first().expect("give an output folder"));
    let theme =
        args.iter()
            .position(|a| a == "--theme")
            .map_or(&jodeldiplom::theme::CLASSIC, |i| {
                let name = args.get(i + 1).expect("--theme NAME");
                jodeldiplom::theme::Theme::named(name).expect("a theme's name")
            });
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    look::wear(theme);
    let mut headless = Headless::new().expect("a GPU");
    let moment = moment();
    let focus = Focus {
        track: 0,
        step: 12,
        degree: 8,
    };
    let scenes: [(&str, View, bool, Size); 5] = [
        ("overview", View::default(), false, Size::new(1100.0, 440.0)),
        ("overview", View::default(), false, Size::new(720.0, 440.0)),
        (
            "selected",
            View {
                selected: Some(0),
                focus: Some(focus),
            },
            false,
            Size::new(1100.0, 440.0),
        ),
        (
            "roll",
            View {
                selected: Some(0),
                focus: Some(focus),
            },
            true,
            Size::new(1100.0, 900.0),
        ),
        (
            "roll",
            View {
                selected: Some(4),
                focus: Some(Focus {
                    track: 4,
                    step: 9,
                    degree: 12,
                }),
            },
            true,
            Size::new(760.0, 860.0),
        ),
    ];
    for (name, view, roll, at) in scenes {
        headless.draw(scene(&moment, view, roll), at, Instant::now());
        headless.draw(scene(&moment, view, roll), at, Instant::now());
        let path = out.join(format!(
            "sequencer-{name}-{}x{}.png",
            at.width as u32, at.height as u32
        ));
        let mut png = durable::AtomicFile::create(&path).expect("write the PNG");
        headless
            .screenshot(2.0)
            .write_to(&mut png, image::ImageFormat::Png)
            .expect("a PNG");
        png.commit().expect("write the PNG");
        println!("{} (drawn by {})", path.display(), headless.name());
    }
}
