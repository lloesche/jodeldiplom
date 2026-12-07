//! Research mode: what the owner tries out beside what the player is, never
//! part of it. On only where the environment says so at the start
//! ([`VAR`] set to `1` or `true`), read once, here alone ([`on`]). Off (as
//! it always is otherwise), no key does anything for it, nothing says it,
//! and the backdrop reads none of its files.
//!
//! What it holds now: a key in Karaoke mode cycling the backdrop between
//! Flash3D's Gaussians, SHARP's and the picture
//! ([`crate::core::karaoke::Backdrop`]), and the caption saying which.
//! SHARP (its checkpoint under the Apple ML Research Model licence,
//! research use only: [`crate::work::scenes::sharp`]) is got by setup and
//! makes each story scene's Gaussians beside Flash3D's always, so they are
//! there when research mode is turned on.

use std::ffi::OsStr;
use std::sync::OnceLock;

/// The environment variable that turns research mode on.
pub const VAR: &str = "JODELDIPLOM_RESEARCH_MODE";

/// Whether research mode is on: [`VAR`] read the first time this is asked
/// (the start asks first), kept for the rest of the run.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled(std::env::var_os(VAR).as_deref()))
}

/// Whether [`VAR`]'s `value` turns research mode on: `1` or `true` (case
/// ignored, spaces around it too); anything else, or none, leaves it off.
pub fn enabled(value: Option<&OsStr>) -> bool {
    value
        .and_then(OsStr::to_str)
        .map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_or_true_turns_it_on() {
        let on = |v: &str| enabled(Some(OsStr::new(v)));
        assert!(on("1") && on("true") && on("TRUE") && on(" True\n"));
        for off in ["", "0", "false", "yes", "on", "2", "11", "true1"] {
            assert!(!on(off), "{off:?}");
        }
        assert!(!enabled(None));
    }
}
