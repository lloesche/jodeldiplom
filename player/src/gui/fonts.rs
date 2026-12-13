//! The window's fonts.
//!
//! The main font is Sarasa Fixed J (Iosevka's Latin with Source Han Sans
//! for Japanese, Chinese and Korean, each of those exactly two cells wide)
//! when the binary was built with it; else the embedded Cascadia
//! Mono ([`FONT`]). Characters the main font has no glyph for come from
//! Noto Emoji (monochrome, drawn in the text colour) when built in, then
//! from the system's fonts, as a terminal falls back to other fonts.
//!
//! Karaoke mode has faces of its own (Nunito for the words, Fredoka for
//! the shouts and numbers, M PLUS Rounded 1c for the Japanese they lack:
//! [`super::big_text::Face`]); the other tabs keep theirs.
//!
//! The binary embeds Sarasa Fixed, Noto Emoji and the others when they
//! are found at build time (see `build.rs`; they are in `fonts`) and hands
//! them over with [`use_fonts`] before it starts; the tests do not, so
//! they keep Cascadia Mono.
//!
//! Each system has a list of fonts known to cover what the others lack; a
//! font is read only when a character first needs it, and kept for the
//! rest of the run. On Linux a missing glyph then tries the installed
//! fonts ([`system`]), read once on a thread of their own as the window
//! starts (`system::start`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ab_glyph::{Font, FontRef};

#[cfg(not(any(windows, target_os = "macos")))]
pub(crate) mod system;

/// The installed fonts beyond the known ones: none on Windows and macOS,
/// whose lists ([`super::known_fonts`]) cover what the window's fonts lack.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod system {
    use std::path::PathBuf;

    /// Nothing to read.
    pub(crate) fn start() {}

    /// None.
    pub(super) fn font_for(_c: char) -> Option<(PathBuf, u32)> {
        None
    }
}

/// The embedded font: Cascadia Mono, SIL Open Font License 1.1
/// (`assets/CascadiaMono-OFL.txt`); the main font when the player ships
/// without Sarasa Fixed.
pub static FONT: &[u8] = include_bytes!("../../assets/CascadiaMono-Regular.ttf");

/// The fonts the binary was built with (each where it has it).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltIn {
    /// Sarasa Fixed J, the main font.
    pub main: Option<&'static [u8]>,
    /// Noto Emoji.
    pub emoji: Option<&'static [u8]>,
    /// Atkinson Hyperlegible Next, for lyrics.
    pub lyrics: Option<&'static [u8]>,
    /// Nunito (of variable weight), Karaoke mode's words.
    pub words: Option<&'static [u8]>,
    /// Fredoka (of variable weight), the display face: Karaoke mode's
    /// shouts and numbers, the native look's titles, buttons and tabs.
    pub display: Option<&'static [u8]>,
    /// M PLUS Rounded 1c ExtraBold, Karaoke mode's Japanese.
    pub rounded: Option<&'static [u8]>,
}

static BUILT_IN: OnceLock<BuiltIn> = OnceLock::new();

/// Hands the fonts the binary embeds to the window; call it before the
/// window starts. Fonts that do not parse are left out.
pub fn use_fonts(fonts: BuiltIn) {
    let parses = |data: &&'static [u8]| FontRef::try_from_slice(data).is_ok();
    let _ = BUILT_IN.set(BuiltIn {
        main: fonts.main.filter(parses),
        emoji: fonts.emoji.filter(parses),
        lyrics: fonts.lyrics.filter(parses),
        words: fonts.words.filter(parses),
        display: fonts.display.filter(parses),
        rounded: fonts.rounded.filter(parses),
    });
}

/// The font lyrics are drawn in where the window draws them large (the
/// Karaoke tab's voice lane, Karaoke mode): the built-in Atkinson
/// Hyperlegible Next, a font made to be read at a glance (proportional,
/// each letter unlike the others); `None` without it (the main font then).
pub fn lyrics_font() -> Option<&'static [u8]> {
    built_in().lyrics
}

/// Karaoke mode's words' font, the built-in Nunito; `None` without it.
pub fn words_font() -> Option<&'static [u8]> {
    built_in().words
}

/// The display face, the built-in Fredoka: Karaoke mode's shouts and
/// numbers, the native look's titles, buttons and tabs; `None` without it.
pub fn display_font() -> Option<&'static [u8]> {
    built_in().display
}

/// The font Karaoke mode's faces fall back on for Japanese, the built-in
/// M PLUS Rounded 1c; `None` without it.
pub fn rounded_font() -> Option<&'static [u8]> {
    built_in().rounded
}

fn built_in() -> BuiltIn {
    BUILT_IN.get().copied().unwrap_or_default()
}

/// The main font: the built-in Sarasa Fixed, else Cascadia Mono.
pub fn main_font() -> &'static [u8] {
    built_in().main.unwrap_or(FONT)
}

/// The built-in Noto Emoji, if the binary has it.
pub fn emoji_font() -> Option<&'static [u8]> {
    built_in().emoji
}

/// Whether the window draws with the built-in Sarasa Fixed (else Cascadia
/// Mono), and whether it has the built-in Noto Emoji.
pub fn built_in_fonts() -> (bool, bool) {
    let fonts = built_in();
    (fonts.main.is_some(), fonts.emoji.is_some())
}

/// The font files read so far, by path (`None`: missing or unreadable).
type Files = HashMap<PathBuf, Option<&'static [u8]>>;

/// [`Files`], kept for the rest of the run.
fn loaded() -> &'static Mutex<Files> {
    static LOADED: OnceLock<Mutex<Files>> = OnceLock::new();
    LOADED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A font other than the main one that has a glyph for `c`: the built-in
/// emoji font, then the system's.
pub fn font_for(c: char) -> Option<FontRef<'static>> {
    if let Some(emoji) = built_in()
        .emoji
        .and_then(|data| FontRef::try_from_slice(data).ok())
        .filter(|f| f.glyph_id(c).0 != 0)
    {
        return Some(emoji);
    }
    for path in candidates() {
        if let Some(font) = load(path, 0).filter(|f| f.glyph_id(c).0 != 0) {
            return Some(font);
        }
    }
    let (path, index) = system::font_for(c)?;
    load(&path, index).filter(|f| f.glyph_id(c).0 != 0)
}

/// Face `index` of the font in `path` (0 for a font that is not a
/// collection), read once: the file read once for all its faces.
fn load(path: &Path, index: u32) -> Option<FontRef<'static>> {
    let mut loaded = loaded().lock().unwrap_or_else(|e| e.into_inner());
    let data = match loaded.get(path) {
        Some(data) => *data,
        None => {
            // Kept for the rest of the run: glyphs refer to it.
            let data = std::fs::read(path)
                .ok()
                .map(|data| &*Box::leak(data.into_boxed_slice()));
            loaded.insert(path.to_path_buf(), data);
            data
        }
    };
    FontRef::try_from_slice_and_index(data?, index).ok()
}

/// The fonts to try, in order, that exist on this system.
fn candidates() -> &'static [PathBuf] {
    static CANDIDATES: OnceLock<Vec<PathBuf>> = OnceLock::new();
    CANDIDATES.get_or_init(|| {
        known_fonts()
            .into_iter()
            .filter(|path| path.is_file())
            .collect()
    })
}

/// Fonts covering CJK text and symbols, the fixed-width ones first (they
/// fit the cell grid best).
#[cfg(windows)]
fn known_fonts() -> Vec<PathBuf> {
    let windows = std::env::var_os("WINDIR").unwrap_or_else(|| "C:\\Windows".into());
    let fonts = PathBuf::from(windows).join("Fonts");
    [
        "msgothic.ttc", // Japanese, fixed width
        "YuGothM.ttc",  // Japanese
        "msyh.ttc",     // Chinese (simplified)
        "msjh.ttc",     // Chinese (traditional)
        "malgun.ttf",   // Korean
        "simsun.ttc",   // Chinese
        "seguisym.ttf", // symbols
        "Nirmala.ttc",  // Indic scripts
        "segoeui.ttf",  // most other scripts
    ]
    .iter()
    .map(|name| fonts.join(name))
    .collect()
}

#[cfg(target_os = "macos")]
fn known_fonts() -> Vec<PathBuf> {
    [
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", // Japanese (Hiragino Sans)
        "/System/Library/Fonts/Hiragino Sans GB.ttc",      // Chinese
        "/System/Library/Fonts/PingFang.ttc",              // Chinese
        "/System/Library/Fonts/STHeiti Light.ttc",         // Chinese
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",      // Korean
        "/System/Library/Fonts/Apple Symbols.ttf",         // symbols
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    .iter()
    .map(PathBuf::from)
    .collect()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn known_fonts() -> Vec<PathBuf> {
    [
        // Noto Sans CJK, where Debian/Ubuntu, Fedora and Arch put it.
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    ]
    .iter()
    .map(PathBuf::from)
    .collect()
}
