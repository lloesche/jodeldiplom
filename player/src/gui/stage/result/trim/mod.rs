//! How a theme trims the diploma ([`crate::theme::Trim`]), one module a
//! trim (Winter's [`holly`]), each with two hooks: [`sheet`], over the
//! sheet and everything written and stuck on it (drawn after them all),
//! and [`on_seal`], over the seal's wax as it comes down. A trim only
//! draws over what it trims: there is no hook under the sheet, none being
//! needed yet. A new trim is a variant of `Trim`, a module here and its
//! arms in the two hooks.

mod holly;

use super::{ResultShown, Room};
use crate::gui::stage::gpu::StageFrame;
use crate::theme::Trim;

/// The sheet in `room` trimmed as its theme says, as `shown` is.
pub(super) fn sheet(d: &mut StageFrame, room: &Room, shown: &ResultShown) {
    match room.trim {
        Trim::Plain => {}
        Trim::Holly => holly::sheet(d, room, shown),
    }
}

/// The seal at `c` (`r` its radius as it is now), `shows` of it, trimmed
/// as the theme of `room` says.
pub(super) fn on_seal(d: &mut StageFrame, room: &Room, seal: ((f32, f32), f32), shows: f32) {
    match room.trim {
        Trim::Plain => {}
        Trim::Holly => holly::seal(d, seal, shows),
    }
}
