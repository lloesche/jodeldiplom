//! The felt-and-clay mock-up drawn in the player's own widgets, to hold
//! the menus' look to the research's pictures: on the felt ground, the
//! tabs (the third shown), three clay buttons (at rest, under the pointer,
//! pressed), a stitched felt panel "Up next" with four rows (the second
//! selected), the volume's track with its thumb, and three buttons of the
//! muted clay (at rest, under the pointer, pressed). Drawn as the window draws (iced's
//! headless renderer on the GPU, the player's own fonts) into
//! `look-mock-<theme>.png`, 520 × 700 points at scale 2.
//!
//! ```text
//! cargo run -p jodeldiplom --example look_mock -- OUT_DIR [--theme NAME]
//! ```

mod headless;

use std::path::PathBuf;
use std::time::Instant;

use iced::widget::{column, container, row, text, Space};
use iced::{Alignment, Element, Fill, Size, Widget as _};
use jodeldiplom::gui::look::{self, size, space, Tone};
use jodeldiplom::gui::widgets::button::Look;
use jodeldiplom::gui::widgets::{self, list_row, Tab};
use jodeldiplom::gui::window::Message;

use headless::Headless;

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// The mock-up's size in points.
const MOCK: Size = Size::new(520.0, 700.0);

/// A button's look: `hover` eased in, `pressed`.
fn shown(hover: f32, pressed: bool) -> Look {
    Look {
        hover,
        pressed,
        ..Look::default()
    }
}

/// A row: `title` and `artist`, its `length` at the right; `selected`.
fn song(title: &str, artist: &str, length: &str, selected: bool) -> Element<'static, Message> {
    let content = row![
        text(title.to_owned())
            .size(size::BODY + 2.0)
            .font(look::font::row())
            .style(Tone::Ink.text()),
        text(format!("· {artist}"))
            .size(size::BODY)
            .font(look::font::body())
            .style(Tone::Dim.text()),
        Space::new().width(Fill),
        text(length.to_owned())
            .size(size::BODY)
            .font(look::font::numbers())
            .style(Tone::Dim.text()),
    ]
    .spacing(space::S)
    .padding(iced::Padding::ZERO.left(space::L))
    .align_y(Alignment::Center);
    list_row(content.boxed())
        .selected(selected)
        .on_press(Message::Wake)
        .into()
}

fn mock() -> Element<'static, Message> {
    let tab = |label: &str| Tab {
        label: label.to_owned(),
        count: None,
        on_press: Message::Wake,
    };
    let tabs = widgets::tabs(
        vec![tab("Queue"), tab("Browse"), tab("Karaoke"), tab("Mixer")],
        2,
        look::height::TABS,
    );
    let sing = |look: Look| -> Element<'static, Message> {
        widgets::primary("Sing!")
            .shown(look)
            .width(140)
            .on_press(Message::Wake)
            .into()
    };
    let muted = |look: Look| -> Element<'static, Message> {
        widgets::secondary("Measure")
            .shown(look)
            .width(140)
            .on_press(Message::Wake)
            .into()
    };
    let rows = column![
        widgets::title("Up next", size::TITLE, look::ink()),
        song("Africa", "Toto", "4:55", false),
        song("Running Up That Hill", "Kate Bush", "5:00", true),
        song("Fast Car", "Tracy Chapman", "4:57", false),
        song("Du trägst keine Liebe in dir", "Echt", "3:56", false),
    ]
    .spacing(space::S);
    let volume = row![
        text("Volume")
            .size(size::BODY + 2.0)
            .font(look::font::control())
            .style(Tone::Dim.text()),
        widgets::track(0.62)
            .held(true)
            .on_press(|_, _| Message::Wake),
    ]
    .spacing(space::L)
    .align_y(Alignment::Center);
    widgets::ground(
        container(
            column![
                tabs,
                row![
                    sing(shown(0.0, false)),
                    sing(shown(1.0, false)),
                    sing(shown(0.0, true))
                ]
                .spacing(space::XL),
                widgets::panel(rows).width(Fill),
                volume,
                row![
                    muted(shown(0.0, false)),
                    muted(shown(1.0, false)),
                    muted(shown(0.0, true))
                ]
                .spacing(space::XL),
            ]
            .spacing(space::XL),
        )
        .padding(space::XL),
    )
    .into()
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
    // Drawn again once what eases (the thumb coming in) is at rest.
    headless.draw(mock(), MOCK, Instant::now());
    std::thread::sleep(std::time::Duration::from_millis(300));
    headless.draw(mock(), MOCK, Instant::now());
    let path = out.join(format!("look-mock-{}.png", theme.name));
    let mut png = durable::AtomicFile::create(&path).expect("write the PNG");
    headless
        .screenshot(2.0)
        .write_to(&mut png, image::ImageFormat::Png)
        .expect("a PNG");
    png.commit().expect("write the PNG");
    println!("{} (drawn by {})", path.display(), headless.name());
}
