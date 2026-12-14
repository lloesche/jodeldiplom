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
    /// How far what is being drawn lies on the selected row's light felt
    /// (0: not at all, 1: wholly; between while the selection eases): the
    /// inks read as it is drawn are the light felt's that far
    /// ([`on_selection`]).
    static ON_LIGHT: Cell<f32> = const { Cell::new(0.0) };
}

/// Wears `theme`'s dress ([`Theme::ui`]): the colours read on this thread
/// are its from now on.
pub fn wear(theme: &'static Theme) {
    WORN.set(&theme.ui);
}

/// The dress worn now on this thread: what a cache of something drawn in
/// its colours is kept for.
pub fn worn() -> &'static Ui {
    WORN.get()
}

/// Draws (`draw`) on the selected row's light felt, `share` of the way
/// there (its selection eased): the inks read meanwhile ([`ink`],
/// [`dim_ink`], [`faint_ink`], a [`Tone`]) are its, that far. A row
/// draws what it shows so, the ease and all.
pub fn on_selection<R>(share: f32, draw: impl FnOnce() -> R) -> R {
    /// Puts back the share it was before as it goes, a panic too.
    struct Restore(f32);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON_LIGHT.set(self.0);
        }
    }
    let _restore = Restore(ON_LIGHT.replace(share.clamp(0.0, 1.0)));
    draw()
}

/// How far what is being drawn now lies on the selected row's light felt
/// ([`on_selection`]): a widget with a surface of its own draws its
/// content at this share times how much of the row shows through it.
pub fn on_light() -> f32 {
    ON_LIGHT.get()
}

/// A colour named by its role, read as it is drawn: on the selected row's
/// light felt ([`on_selection`]) the one legible there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone {
    /// Primary text.
    Ink,
    /// Secondary text and labels.
    Dim,
    /// Hints.
    Faint,
    /// The accent's words: what plays, what was found.
    Accent,
    /// Done, chosen.
    Good,
    /// Warnings.
    Warn,
    /// Errors.
    Fail,
    /// Folders.
    Folder,
    /// The file's rate.
    Source,
    /// A colour of its own, the same on any felt.
    Fixed(Color),
}

impl From<Color> for Tone {
    fn from(color: Color) -> Tone {
        Tone::Fixed(color)
    }
}

impl Tone {
    /// Its colour now, on the felt being drawn on.
    pub fn color(self) -> Color {
        let ui = worn();
        let darkened = |c: Color| crate::gui::style::mix(c, ui.selection_ink, 0.55);
        let (off, on) = match self {
            Tone::Ink => (ui.ink, ui.selection_ink),
            Tone::Dim => (ui.dim_ink, selection_dim(ui)),
            Tone::Faint => (ui.faint_ink, selection_faint(ui)),
            Tone::Accent => (ui.accent, darkened(ui.accent)),
            Tone::Good => (GOOD, darkened(GOOD)),
            Tone::Warn => (WARN, darkened(WARN)),
            Tone::Fail => (FAIL, darkened(FAIL)),
            Tone::Folder => (FOLDER, darkened(FOLDER)),
            Tone::Source => (SOURCE, darkened(SOURCE)),
            Tone::Fixed(c) => return c,
        };
        crate::gui::style::mix(off, on, ON_LIGHT.get())
    }

    /// As a text's style: its colour read as the text is drawn.
    pub fn text(self) -> impl Fn(&iced::Theme) -> iced::widget::text::Style {
        move |_| iced::widget::text::Style {
            color: Some(self.color()),
            selection: None,
        }
    }
}

/// The selected row's dim ink: a third of the way to its felt.
pub fn selection_dim(ui: &Ui) -> Color {
    crate::gui::style::mix(ui.selection_ink, ui.selection, 0.3)
}

/// The selected row's faint ink: four tenths of the way to its felt.
pub fn selection_faint(ui: &Ui) -> Color {
    crate::gui::style::mix(ui.selection_ink, ui.selection, 0.4)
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

/// What a row lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// A panel's felt (a list's).
    Panel,
    /// The raised felt (a card's, the palette's).
    Raised,
}

/// The felt a row under the pointer eases to, lying on `surface`: the
/// raised felt on a panel; on the raised felt already (a card, the
/// palette) a step into its shade, so the pointer still shows and the
/// inks keep their contrast.
pub fn hovered(surface: Surface) -> Color {
    match surface {
        Surface::Panel => raised(),
        Surface::Raised => lit(raised(), -HOVER_SHADE),
    }
}

/// How far into its shade a row under the pointer is off a panel
/// ([`hovered`]).
pub const HOVER_SHADE: f32 = 0.12;

/// The selected row: light felt (with the accent's bead at its left).
pub fn selection() -> Color {
    worn().selection
}

/// Text on the selected row's light felt ([`on_selection`] reads it, with
/// its dim and faint inks).
pub fn selection_ink() -> Color {
    worn().selection_ink
}

/// The thread: the edges that remain, and the empty part of a track.
pub fn thread() -> Color {
    worn().thread
}

/// The accent's thread: the ring round the focused control.
pub fn accent_thread() -> Color {
    worn().accent_thread
}

/// The thread the felt is sewn with: the running stitches round the
/// panels and cards.
pub fn stitch() -> Color {
    worn().stitch
}

/// Primary text (on the selected row, its ink: [`on_selection`]).
pub fn ink() -> Color {
    Tone::Ink.color()
}

/// Secondary text and labels (likewise).
pub fn dim_ink() -> Color {
    Tone::Dim.color()
}

/// Hints, and what cannot be used now (likewise).
pub fn faint_ink() -> Color {
    Tone::Faint.color()
}

/// The play head, the active tab's stitches, the button to take, the
/// selected row's bead.
pub fn accent() -> Color {
    worn().accent
}

/// The muted clay of the buttons other than the one to take.
pub fn clay() -> Color {
    worn().clay
}

/// Text on the muted clay.
pub fn clay_ink() -> Color {
    worn().clay_ink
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

/// The colour of a kind of Edit Mode's labels: their pills in the pill box
/// and their chips on the palette alike.
pub const fn label(kind: crate::core::karaoke::edit::labels::LabelKind) -> Color {
    rgb(palette::label(kind))
}

/// The ink written on a label of `kind` ([`label`]): of the words' two
/// inks, the one that reads better on its colour.
pub fn label_ink(kind: crate::core::karaoke::edit::labels::LabelKind) -> Color {
    use crate::dough::colour::{contrast, INK_DARK, INK_LIGHT};
    let c = label(kind);
    let on = [c.r, c.g, c.b];
    let [r, g, b] = if contrast(INK_DARK, on) >= contrast(INK_LIGHT, on) {
        INK_DARK
    } else {
        INK_LIGHT
    };
    Color::from_rgb(r, g, b)
}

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

/// A line of text's height, a share of its size: iced's own default
/// (`LineHeight::Relative(1.375)`), named where a layout is worked out
/// from it (a field's padding, a panel's rows).
pub const LINE_HEIGHT: f32 = 1.375;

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
    /// The words on a button (Fredoka): as large as the clay's letters in
    /// the felt-and-clay pictures.
    pub const BUTTON: f32 = 21.0;
    /// The words on a chip, a small button and a tab (Fredoka).
    pub const SMALL_BUTTON: f32 = 17.0;
}

/// Heights of the repeated pieces, in points.
pub mod height {
    /// A list row.
    pub const ROW: f32 = 34.0;
    /// A dense table's row.
    pub const DENSE_ROW: f32 = 28.0;
    /// A button: as large as the felt-and-clay pictures' (its clay's
    /// prints and rolled edge at their scale).
    pub const CONTROL: f32 = 52.0;
    /// A chip.
    pub const CHIP: f32 = 40.0;
    /// A small button, in a dense panel (a mixer strip's).
    pub const SMALL_CONTROL: f32 = 40.0;
    /// A label's chip on Edit Mode's labels' palette, a caption on it, and
    /// each label in the pill box as high.
    pub const LABEL_CHIP: f32 = 20.0;
    /// The tabs' track.
    pub const TABS: f32 = 56.0;
    /// A progress bar.
    pub const BAR: f32 = 6.0;
    /// A slider's or the seek bar's track.
    pub const TRACK: f32 = 6.0;
    /// An icon beside body text.
    pub const ICON: f32 = 16.0;
    /// An icon in a button.
    pub const BUTTON_ICON: f32 = 22.0;
}

/// Lines' widths, in points.
pub mod line {
    /// An edge, where a surface needs one.
    pub const EDGE: f32 = 1.0;
    /// The ring round the focused control.
    pub const FOCUS: f32 = 2.0;
}

/// How what is raised stands off the felt ([`super::super::widgets::plate`]):
/// how high, how it lifts under the pointer and gives when pressed, and
/// the shade it casts, in points.
pub mod depth {
    /// How far a raised piece rises under the pointer.
    pub const LIFT: f32 = 3.0;
    /// How much it grows under the pointer (a share of its size).
    pub const GROW: f32 = 0.04;
    /// How pressed clay squashes: how much wider and how much lower (shares
    /// of its size), sitting down on its foot.
    pub const SQUASH: (f32, f32) = (0.05, 0.10);
    /// The soft shade round a raised thing at rest: its drop, and its blur
    /// (under the pointer both twice as long).
    pub const AMBIENT: (f32, f32) = (3.5, 5.0);
    /// How high raised felt stands off what it lies on at its full height
    /// (the selected row's and the shown tab's patch three quarters of it,
    /// a panel nine tenths, a card six).
    pub const FELT: f32 = 4.0;
    /// How high clay stands: domed, higher than felt.
    pub const CLAY: f32 = 7.0;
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
    /// A row unfolds (the Sequencer's track into its roll), or folds back:
    /// its felt stretched like clay.
    pub const UNFOLD: Duration = Duration::from_millis(200);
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
