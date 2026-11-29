//! The native look's tokens, in one place: the colours, the spacing, the
//! corners, the type scale, the rows' heights, the depth and the motion.
//! Every screen drawn in iced's widgets takes its look from here and from
//! [`super::widgets`], never its own numbers.
//!
//! Felt and clay, as the story's pictures are: felt for what holds things
//! (layered: [`ground`], [`panel`], [`raised`], [`selection`]) with the
//! music and the covers as the colour, clay for what is pressed (in the
//! accent, [`accent`], which also marks what is active; the [`thumb`]),
//! what is raised lit from above and casting a soft shade ([`shade`]).
//!
//! The colours are the dress of the theme in force ([`crate::theme::Ui`]),
//! worn per thread. The rule: the window wears it as it builds its view
//! ([`wear`], in [`super::screens`]), and colours are read only on the
//! window's thread after that, as its view is built and drawn; a canvas
//! that keeps what it drew (its cache) keys it on the dress worn
//! ([`worn`], compared by value), so a theme changed is the next frame's.
//! The lanes' tiles, painted apart from the view, take the dress of the
//! state's theme as it is handed to them ([`super::lanes::Lanes::show`]).
//! Any other thread reads the plain dress.

use std::cell::Cell;
use std::time::Duration;

use iced::Color;

use crate::theme::{Theme, Ui};
use crate::view::palette;

thread_local! {
    /// The dress worn on this thread: the window's view is built and drawn
    /// on one thread, which wears the theme in force; any other (a test's)
    /// wears the plain dress until it wears another.
    static WORN: Cell<&'static Ui> = const { Cell::new(&Ui::PLAIN) };
}

/// Wears `theme`'s dress ([`Theme::ui`]): the colours read on this thread
/// are its from now on.
pub(in crate::gui) fn wear(theme: &'static Theme) {
    WORN.set(&theme.ui);
}

/// The dress worn now on this thread: what a cache of something drawn in
/// its colours is kept for.
pub fn worn() -> &'static Ui {
    WORN.get()
}

/// The window's ground.
pub fn ground() -> Color {
    worn().ground
}

/// Panels, the list pane, the bottom bar.
pub fn panel() -> Color {
    worn().panel
}

/// Cards, menus, the palette overlay, hovered rows.
pub fn raised() -> Color {
    worn().raised
}

/// The selected row (with the accent's bead at its left).
pub fn selection() -> Color {
    worn().selection
}

/// The thread: the edges that remain, and the empty part of a track.
pub fn thread() -> Color {
    worn().thread
}

/// The accent's thread: the ring round the focused control.
pub fn accent_thread() -> Color {
    worn().accent_thread
}

/// Primary text.
pub fn ink() -> Color {
    worn().ink
}

/// Secondary text and labels.
pub fn dim_ink() -> Color {
    worn().dim_ink
}

/// Hints, and what cannot be used now.
pub fn faint_ink() -> Color {
    worn().faint_ink
}

/// The play head, the active tab, the button to take, the selected row's
/// bead.
pub fn accent() -> Color {
    worn().accent
}

/// Text on the accent.
pub fn accent_ink() -> Color {
    worn().accent_ink
}

/// The track's thumb: pale clay.
pub fn thumb() -> Color {
    worn().thumb
}

/// The glow round what the pointer is over, at opacity `alpha`.
pub fn glow(alpha: f32) -> Color {
    self::alpha(worn().glow, alpha)
}

/// The shade what is raised casts on the felt: the ground darkened, at
/// opacity `alpha`.
pub fn shade(alpha: f32) -> Color {
    self::alpha(crate::gui::style::mix(ground(), Color::BLACK, 0.7), alpha)
}

/// `color` lit from above (`by` over 0: that share of the way to white)
/// or in its own shadow (`by` under 0: that share of the way to black):
/// the top and the foot of something rounded.
pub fn lit(color: Color, by: f32) -> Color {
    let towards = if by >= 0.0 {
        Color::WHITE
    } else {
        Color::BLACK
    };
    Color {
        a: color.a,
        ..crate::gui::style::mix(color, towards, by.abs())
    }
}

/// A colour of the palette as iced's.
const fn rgb([r, g, b]: [u8; 3]) -> Color {
    Color::from_rgb8(r, g, b)
}

/// Done, chosen, good news.
pub const GOOD: Color = rgb(palette::GREEN);
/// Warnings.
pub const WARN: Color = rgb(palette::WARN);
/// Errors.
pub const FAIL: Color = rgb(palette::FAIL);
/// Folders in the browser.
pub const FOLDER: Color = rgb(palette::FOLDER);
/// The file's rate, the spectrum's curve.
pub const SOURCE: Color = rgb(palette::SOURCE);

/// `color` at opacity `alpha`.
pub const fn alpha(color: Color, alpha: f32) -> Color {
    Color { a: alpha, ..color }
}

/// `share` of `tone` over `ground`, as one solid colour: mixed as the
/// eye sees it, so a faint tint stays faint (blended by its alpha on the
/// GPU, in linear light, a bright tone over the dark comes out strong).
pub fn tint(tone: Color, ground: Color, share: f32) -> Color {
    crate::gui::style::mix(ground, tone, share)
}

/// `color` as the bytes the pixel painters take (the lanes' tiles).
pub const fn bytes(color: Color) -> [u8; 3] {
    const fn byte(v: f32) -> u8 {
        (v * 255.0 + 0.5) as u8
    }
    [byte(color.r), byte(color.g), byte(color.b)]
}

/// The spacing scale, in points: between and around everything.
pub mod space {
    /// Within a group: an icon and its label, a title and its line.
    pub const XS: f32 = 4.0;
    /// Between controls side by side.
    pub const S: f32 = 8.0;
    /// Inside a row or a card.
    pub const M: f32 = 12.0;
    /// A panel's padding.
    pub const L: f32 = 16.0;
    /// Between the groups of a panel.
    pub const XL: f32 = 24.0;
    /// Round a panel that is a whole screen.
    pub const XXL: f32 = 32.0;
}

/// The corners' radii, in points: soft, as pressed felt and rolled clay.
pub mod radius {
    /// Controls: square buttons, fields, keys, rows.
    pub const CONTROL: f32 = 10.0;
    /// Panels and cards.
    pub const PANEL: f32 = 16.0;
    /// Pills: buttons with words, chips, toggles, tracks.
    pub const PILL: f32 = 999.0;
}

/// The type scale, in points.
pub mod size {
    /// Captions, details, key hints.
    pub const CAPTION: f32 = 12.0;
    /// Labels (semi-bold, dim).
    pub const LABEL: f32 = 13.0;
    /// Body text, rows, buttons.
    pub const BODY: f32 = 14.0;
    /// A screen's or a panel's title (Fredoka, semi-bold).
    pub const TITLE: f32 = 18.0;
    /// The one big line of a screen (Fredoka, semi-bold): Now Playing's
    /// title.
    pub const DISPLAY: f32 = 28.0;
}

/// Heights of the repeated pieces, in points.
pub mod height {
    /// A list row.
    pub const ROW: f32 = 34.0;
    /// A dense table's row.
    pub const DENSE_ROW: f32 = 28.0;
    /// A button.
    pub const CONTROL: f32 = 34.0;
    /// A chip.
    pub const CHIP: f32 = 26.0;
    /// A small button, in a dense panel (a mixer strip's).
    pub const SMALL_CONTROL: f32 = 24.0;
    /// A progress bar.
    pub const BAR: f32 = 6.0;
    /// A slider's or the seek bar's track.
    pub const TRACK: f32 = 6.0;
    /// An icon beside body text, and in a button.
    pub const ICON: f32 = 16.0;
}

/// Lines' widths, in points.
pub mod line {
    /// An edge, where a surface needs one.
    pub const EDGE: f32 = 1.0;
    /// The ring round the focused control.
    pub const FOCUS: f32 = 2.0;
}

/// How what is raised stands off the felt ([`super::super::widgets::plate`]):
/// how it lifts under the pointer and gives when pressed, and the shades
/// it casts, in points.
pub mod depth {
    /// How far a raised piece rises under the pointer.
    pub const LIFT: f32 = 3.0;
    /// How much it grows under the pointer (a share of its size).
    pub const GROW: f32 = 0.04;
    /// How pressed clay squashes: how much wider and how much lower (shares
    /// of its size), sitting down on its foot.
    pub const SQUASH: (f32, f32) = (0.05, 0.10);
    /// The tight shade at a raised thing's foot: its drop.
    pub const CONTACT: f32 = 2.0;
    /// The wide soft shade round a raised thing: its drop, and its blur.
    pub const AMBIENT: (f32, f32) = (4.0, 12.0);
    /// The glow round what the pointer is over: its blur.
    pub const GLOW: f32 = 16.0;
}

/// The motion: what eases, and how long it takes.
pub mod motion {
    use super::Duration;

    /// Hover and selection ease in.
    pub const HOVER: Duration = Duration::from_millis(120);
    /// A press squashes and springs back.
    pub const PRESS: Duration = Duration::from_millis(70);
    /// Panels and overlays fade and slide in.
    pub const PANEL: Duration = Duration::from_millis(160);
}

/// The faces of the type scale: Fredoka (built in, round and chunky) for
/// titles, tabs and buttons, Nunito (built in) for the rows, the labels,
/// the body and the figures; iced's own sans-serif without them (the tests).
/// Nunito's figures are all one width (tabular), so numbers that change do
/// not jitter in it (Fredoka's are not, and iced's text cannot ask for its
/// tabular ones).
pub mod font {
    use iced::font::{Family, Weight};
    use iced::Font;

    use crate::gui::fonts;

    /// `family` at `weight` where the binary has it (`built`), else iced's
    /// sans-serif.
    fn face(family: &'static str, built: Option<&[u8]>, weight: Weight) -> Font {
        Font {
            family: match built {
                Some(_) => Family::Name(family),
                None => Family::SansSerif,
            },
            weight,
            ..Font::DEFAULT
        }
    }

    /// Nunito at `weight`.
    fn nunito(weight: Weight) -> Font {
        face("Nunito", fonts::words_font(), weight)
    }

    /// Fredoka at `weight`.
    fn fredoka(weight: Weight) -> Font {
        face("Fredoka", fonts::display_font(), weight)
    }

    /// Body text and captions.
    pub fn body() -> Font {
        nunito(Weight::Medium)
    }

    /// A list's rows' titles.
    pub fn row() -> Font {
        nunito(Weight::Bold)
    }

    /// A row's title that stands out (the one playing).
    pub fn row_strong() -> Font {
        nunito(Weight::ExtraBold)
    }

    /// Labels.
    pub fn label() -> Font {
        nunito(Weight::Semibold)
    }

    /// The words on buttons and tabs.
    pub fn control() -> Font {
        fredoka(Weight::Medium)
    }

    /// Titles and the display line.
    pub fn title() -> Font {
        fredoka(Weight::Semibold)
    }

    /// Figures that change (times, rates, counts, shares).
    pub fn numbers() -> Font {
        nunito(Weight::Bold)
    }
}
