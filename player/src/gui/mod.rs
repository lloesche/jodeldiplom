//! The window: an iced application ([`window`]) around the player. Every
//! screen draws in iced's own widgets, in the native look ([`look`],
//! [`widgets`]): the main screen laid out from the window's measures
//! ([`metrics`]), the Mixer tab ([`mixer`]), the lanes ([`lanes`]) and the
//! covers in their places; Karaoke mode's stage a widget of its own
//! ([`stage_view`]), its controls iced's widgets over it.

pub mod backdrop;
pub mod bidi;
pub mod big_text;
pub mod bloom;
#[cfg(target_os = "macos")]
mod cover;
pub mod fonts;
pub mod fx;
pub mod keys;
pub mod lanes;
pub mod look;
pub mod metrics;
pub mod mixer;
mod pacer;
mod paint;
pub mod particles;
pub mod pixels;
pub mod pointer;
pub mod present;
mod screens;
#[cfg(test)]
mod shader_check;
pub mod shine;
pub mod sparks;
pub mod stage;
pub mod stage_view;
pub mod streak;
pub(crate) mod style;
pub mod touch;
mod wake;
pub mod widgets;
pub mod window;

use std::sync::{Arc, Mutex};

use crate::cli::Args;

pub use keys::key;
pub use screens::karaoke::edit as karaoke_edit;
pub use screens::karaoke::edit::inspect::Panels;
pub use screens::{lane_spots, sequencer, shader, story, synth, themes, transition};

/// The Dock icon: macOS has no window icons, and a bare executable (not
/// in the app bundle, whose `Info.plist` names the icon) would show a
/// generic one. Set on the main thread, once the application exists.
#[cfg(target_os = "macos")]
fn set_dock_icon() {
    use objc2::{AllocAnyThread, MainThreadMarker};
    use objc2_app_kit::{NSApplication, NSImage};
    use objc2_foundation::NSData;

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let png = crate::icon::png(crate::icon::Style::MacOs, 512);
    let data = NSData::with_bytes(&png);
    let Some(image) = NSImage::initWithData(NSImage::alloc(), &data) else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    // SAFETY: called on the main thread (the marker proves it) with an
    // image AppKit made from our PNG; AppKit keeps its own reference.
    unsafe { app.setApplicationIconImage(Some(&image)) };
}

/// The player's icon at `size` pixels, for the window (the taskbar's comes
/// from the executable's resources on Windows).
fn window_icon(size: u32) -> Option<iced::window::Icon> {
    iced::window::icon::from_rgba(
        crate::icon::rgba(crate::icon::Style::Windows, size),
        size,
        size,
    )
    .ok()
}

/// What iced runs with: the fonts its widgets draw with (the player's
/// own: Nunito and Fredoka for the native look's text, [`look::font`]),
/// and the one they draw in unless they say.
pub fn iced_settings() -> iced::Settings {
    let fonts = [
        Some(fonts::main_font()),
        fonts::emoji_font(),
        fonts::lyrics_font(),
        fonts::words_font(),
        fonts::display_font(),
    ];
    iced::Settings {
        fonts: fonts.into_iter().flatten().map(Into::into).collect(),
        font: style::ui(),
        ..iced::Settings::default()
    }
}

/// The minimum video memory the player requires on its GPU (8 GB).
pub const MIN_GPU_MEMORY: u64 = 8_000_000_000;

/// The player's answer on a machine without a usable GPU: it does not
/// start.
pub const NO_GPU: &str = "Jodeldiplom needs a graphics card with at least 8 GB of video memory \
    (Vulkan, or Metal on a Mac) and found none it can use";

/// Checks the chosen GPU against the player's startup requirement (a usable
/// graphics card with at least [`MIN_GPU_MEMORY`] of video memory).
pub fn check_gpu(adapter: Result<&str, &str>, memory: Option<u64>) -> Result<String, String> {
    let name = adapter.map_err(|e| format!("{NO_GPU}: {e}"))?;
    if let Some(bytes) = memory {
        if bytes < MIN_GPU_MEMORY {
            // Floor to hundredths of a GB so values just below 8 GB never
            // round up to "8.00 GB" in the error message.
            let gb = (bytes / 10_000_000) as f64 / 100.0;
            return Err(format!(
                "Jodeldiplom needs a graphics card with at least 8 GB of video memory; \
                 {name} has {gb:.2} GB"
            ));
        }
    }
    Ok(name.to_owned())
}

/// Checks this machine's chosen GPU against the startup requirement.
pub fn check_system_gpu() -> Result<String, String> {
    let adapter = jodel_gpu::chosen().adapter.as_ref();
    let name = adapter.map(|a| a.get_info().name);
    let memory = adapter.ok().and_then(jodel_gpu::memory::total_of);
    check_gpu(name.as_deref().map_err(|e| e.as_str()), memory)
}

/// Runs the player in a window until it is closed; without a usable GPU of
/// at least 8 GB it does not start ([`check_gpu`]).
pub fn run(args: &Args) -> Result<(), String> {
    let gpu_name = check_system_gpu()?;
    // The installed fonts a missing glyph may come from, read before one
    // is drawn.
    fonts::system::start();
    let mut options = crate::cli::app_options(args)?;
    options.gpu_known = Some(gpu_name);
    options.gpu = None;
    let (wake, wakes) = wake::Wake::new();
    let notify = wake.clone();
    options.notify = Arc::new(move || notify.notify());
    let error = Arc::new(Mutex::new(None));
    let start = Mutex::new(Some(window::Start {
        options,
        wake,
        wakes,
        exit_after: args.exit_after,
        save_frame: args.save_frame.clone(),
        error: error.clone(),
    }));
    let boot = move || {
        let start = start.lock().ok().and_then(|mut s| s.take());
        window::Gui::new(start.expect("the window boots once"))
    };
    let settings = iced::window::Settings {
        size: iced::Size::new(1280.0, 800.0),
        min_size: Some(iced::Size::new(480.0, 300.0)),
        icon: window_icon(32),
        exit_on_close_request: false,
        ..Default::default()
    };
    let application = iced::application(boot, window::Gui::update, window::Gui::view)
        .title(window::Gui::title)
        .subscription(window::Gui::subscription)
        .theme(|_: &window::Gui| iced::Theme::Dark)
        .settings(iced_settings())
        .window(settings);
    crate::trace::note("window: starting");
    application
        .run()
        .map_err(|e| format!("the window failed to start: {e}"))?;
    let error = error.lock().ok().and_then(|mut e| e.take());
    error.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_requirement_rejects_missing_and_under_8gb_cards() {
        let missing = check_gpu(Err("only Basic Render, a software renderer"), None).unwrap_err();
        assert!(missing.contains("at least 8 GB"), "{missing}");
        assert!(missing.contains("Basic Render"), "{missing}");

        let small = check_gpu(Ok("GeForce GTX 1660"), Some(6_442_450_944)).unwrap_err();
        assert!(small.contains("at least 8 GB"), "{small}");
        assert!(small.contains("GeForce GTX 1660"), "{small}");
        assert!(small.contains("6.44 GB"), "{small}");

        let mac_8gb = check_gpu(Ok("Apple M2"), Some(5_726_623_061)).unwrap_err();
        assert!(mac_8gb.contains("at least 8 GB"), "{mac_8gb}");

        // Just under 8 GB must floor to 7.99 GB and never round up to 8.00 GB.
        let just_under = check_gpu(Ok("Borderline GPU"), Some(7_999_999_999)).unwrap_err();
        assert!(just_under.contains("7.99 GB"), "{just_under}");
        assert!(!just_under.contains("8.00 GB"), "{just_under}");

        assert_eq!(
            check_gpu(Ok("GeForce RTX 4060"), Some(8_589_934_592)),
            Ok("GeForce RTX 4060".to_owned())
        );
        assert_eq!(
            check_gpu(Ok("GeForce RTX 5080"), Some(17_179_869_184)),
            Ok("GeForce RTX 5080".to_owned())
        );
        assert_eq!(
            check_gpu(Ok("Driver Without Memory Query"), None),
            Ok("Driver Without Memory Query".to_owned())
        );
    }
}
