//! The sequencer's widgets drawn as the window draws them (iced's
//! headless renderer on the GPU, the player's own fonts), over the
//! built-in jingles in A minor: the top rung's stinger's overview alone
//! and with a note under the keys' cursor, its arpeggio's piano roll open
//! under it, the register's bell tremolo's roll in thirty-seconds, the
//! payout's (a lead-in, a climb and a shower off the grid) and the
//! overview once more in the Halloween theme's look. Saved as PNGs into
//! `OUT_DIR` (`sequencer-<scene>-<W>x<H>.png`, written whole), at scale 2.
//!
//! ```text
//! cargo run -p jodeldiplom --example sequencer_frames -- OUT_DIR [--theme NAME]
//! ```

mod headless;

use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use iced::widget::{column, container, text, Column};
use iced::{Element, Fill, Size, Widget as _};
use jodel_rhythm::key::Key;
use jodeldiplom::gui::look::{self, size, space, Tone};
use jodeldiplom::gui::widgets::{self, sequencer};
use jodeldiplom::gui::window::Message;
use jodeldiplom::jingle::Jingle;
use jodeldiplom::theme::{Theme, CLASSIC};
use sequencer::steps;
use sequencer::{Focus, On, Row, View};

use headless::Headless;

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// A scene: its name, the jingle drawn, how, its roll under it or not, its
/// size and the theme it is drawn in.
type Scene<'a> = (&'a str, &'a Rc<Jingle>, View, bool, Size, &'static Theme);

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

/// `moment`'s rows (folded) under the bar numbers, as `view` has them.
fn rows<'a>(moment: &Rc<Jingle>, view: View) -> Element<'a, Message> {
    (0..moment.tracks().len())
        .fold(
            Column::new()
                .spacing(steps::GAP)
                .push(sequencer::header(view)),
            |rows, t| {
                let lane = sequencer::lane(moment.clone(), t, view, false, |_| Message::Wake);
                rows.push(container(lane).height(steps::ROW).boxed())
            },
        )
        .boxed()
}

/// The rows of `moment` as `view` has them, the chosen track's roll under
/// them where `roll`.
fn scene<'a>(moment: &Rc<Jingle>, view: View, roll: bool) -> Element<'a, Message> {
    let title = format!("{} · A minor", moment.name);
    let track = view.selected.unwrap_or(0);
    let Some(notes) = moment.tracks()[track].grid().filter(|_| roll) else {
        return framed(title, rows(moment, view));
    };
    let (name, _) = moment.tracks()[track].label();
    let tall = sequencer::roll::height(notes);
    let roll = sequencer::piano_roll(moment.clone(), track, view, |_| Message::Wake);
    let caption = text(format!("{name}: its notes"))
        .size(size::LABEL)
        .font(look::font::label())
        .style(Tone::Dim.text());
    let both = column![
        rows(moment, view),
        caption,
        container(roll).width(Fill).height(tall)
    ]
    .spacing(space::S)
    .boxed();
    framed(title, both)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(args.first().expect("give an output folder"));
    let named = |name: &str| Theme::named(name).expect("a theme's name");
    let theme = args
        .iter()
        .position(|a| a == "--theme")
        .map_or(&CLASSIC, |i| named(args.get(i + 1).expect("--theme NAME")));
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let mut headless = Headless::new().expect("a GPU");
    let book = jodeldiplom::jingle::built_in();
    let shared = |name: &str| Rc::new(book.named(name).expect(name).clone());
    let (stinger, payout) = (shared("stinger-x32"), shared("payout"));
    let plain = View {
        key: Some(Key::on(9, true)),
        ..View::new(&stinger)
    };
    let arpeggio = View {
        selected: Some(5),
        focus: Some(Focus {
            track: 5,
            tick: 720,
            row: Row::Degree(8),
        }),
        on: On::Roll,
        keys: true,
        ..plain
    };
    let tremolo = View {
        selected: Some(6),
        focus: Some(Focus {
            track: 6,
            tick: 360,
            row: Row::Degree(12),
        }),
        on: On::Roll,
        ..plain
    };
    let lead = View {
        selected: Some(0),
        key: Some(Key::on(9, true)),
        ..View::new(&payout)
    };
    let halloween = named("halloween");
    let scenes: [Scene<'_>; 6] = [
        (
            "overview",
            &stinger,
            plain,
            false,
            Size::new(1100.0, 1200.0),
            theme,
        ),
        (
            "roll",
            &stinger,
            arpeggio,
            true,
            Size::new(1100.0, 1700.0),
            theme,
        ),
        (
            "tremolo",
            &stinger,
            tremolo,
            true,
            Size::new(900.0, 1600.0),
            theme,
        ),
        (
            "payout",
            &payout,
            lead,
            false,
            Size::new(1100.0, 560.0),
            theme,
        ),
        (
            "narrow",
            &payout,
            lead,
            false,
            Size::new(720.0, 560.0),
            theme,
        ),
        (
            "halloween",
            &stinger,
            plain,
            false,
            Size::new(1100.0, 1200.0),
            halloween,
        ),
    ];
    for (name, moment, view, roll, at, theme) in scenes {
        look::wear(theme);
        headless.draw(scene(moment, view, roll), at, Instant::now());
        headless.draw(scene(moment, view, roll), at, Instant::now());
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
