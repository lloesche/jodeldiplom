//! How a theme trims the diploma ([`crate::theme::Trim`]), one module a
//! trim (Winter's [`holly`], Spring's [`flowers`], Summer's [`sun`], Fall's
//! [`leaves`]), each with two hooks: [`sheet`], over the sheet and
//! everything written and stuck on it (drawn after them all), and
//! [`on_seal`], over the seal's wax as it comes down. A trim only draws over what it trims: there is no
//! hook under the sheet, none being needed yet. A new trim is a variant of
//! `Trim`, a module here and its arms in the two hooks; what trims share
//! is here ([`leaf`], [`kit`]). Trims are made in felt and clay as the
//! sheet is (`docs/felt-plan.md`, stage 4: [`crate::gui::fx::crafts`]).

mod flowers;
mod holly;
mod leaves;
mod sun;

use super::super::Rgb;
use super::{ResultShown, Room};
use crate::gui::fx::crafts::{color, leaf_along, Kit};
use crate::gui::stage::gpu::StageFrame;
use crate::theme::Trim;

/// The sheet in `room` trimmed as its theme says, as `shown` is.
pub(super) fn sheet(d: &mut StageFrame, room: &Room, shown: &ResultShown) {
    match room.theme.diploma.trim {
        Trim::Plain | Trim::Leaves => {}
        Trim::Holly => holly::sheet(d, room, shown),
        Trim::Flowers => flowers::sheet(d, room, shown),
        Trim::Sun => sun::sheet(d, room, shown),
    }
}

/// The seal at `c` (`r` its radius as it is now), `shows` of it, trimmed
/// as the theme of `room` says.
pub(super) fn on_seal(d: &mut StageFrame, room: &Room, seal: ((f32, f32), f32), shows: f32) {
    match room.theme.diploma.trim {
        Trim::Plain => {}
        Trim::Holly => holly::seal(d, seal, (shows, room.unit)),
        Trim::Flowers => flowers::seal(d, seal, (shows, room.unit)),
        Trim::Sun => sun::seal(d, room, seal, shows),
        Trim::Leaves => leaves::seal(d, seal, (shows, room.unit)),
    }
}

/// A kit making a trim's felt and clay into `d`, at `unit` pixels a point,
/// `shows` of it, its hands fixed by `seed`.
fn kit(d: &mut StageFrame, unit: f32, shows: f32, seed: u32) -> Kit<'_> {
    let mut kit = Kit::new(unit, &mut d.instances);
    kit.alpha(shows).seed(seed);
    kit
}

/// A felt leaf from `from` to `to`, `wide` each way, in `color` with its
/// `vein` stitched down it, into `kit`.
fn leaf(kit: &mut Kit, (from, to): ((f32, f32), (f32, f32)), wide: f32, (fill, vein): (Rgb, Rgb)) {
    leaf_along(kit, (from, to), wide, (color(fill), color(vein)));
}
#[cfg(test)]
mod tests {
    use super::super::tests::{picture, result, stage};
    use super::super::{Place, Tint};
    use crate::core::karaoke::result::Medal;
    use crate::gui::stage::gpu::StageFrame;
    use crate::theme::Theme;

    /// The diploma of `medal`, in `theme`, `t` seconds into its reveal (a
    /// gold medal's settled by 30).
    pub(super) fn diploma(theme: &'static Theme, medal: Option<Medal>, t: f64) -> StageFrame {
        let mut stage = stage();
        let area = (0.0, 0.0, 1600.0, 900.0);
        let button = Place::of(&mut stage, area, 0.15, "Next");
        let pic = picture(&result(medal, true, None), 1, t);
        let (frame, _) = stage
            .result(&pic, (&Tint::STAGE, theme), area, &button)
            .expect("a diploma");
        frame
    }
}
