//! "SAVED!": a word missed and saved by the rescue shot, slammed down as
//! the word bursts, shot ([`crate::core::singing::Rescue::bursts`]), never
//! as the shot is decided or still flies, where the word
//! slam lands, the same way (falling in, squashed as it lands, springing
//! back, the shine, its dust, rising and fading), in the same letters
//! ([`super::SLAM`]), a little smaller and softer than a tier's shout (it
//! shakes the screen less), so the tier's stays the big moment. Not in the
//! rainbow nor a tier's colour: butter yellow, rimmed tomato red. A tier's
//! slam showing wins: none of it then.
//!
//! Read from the singing's rescues every frame ([`showing`]): nothing kept
//! between frames, so a seek takes it away or brings it back as it is.

use super::{place, slam_dust, widest};
use super::{pose, shake, At, Letters, DROP, DUST_SIZE, GLOW, MARGIN, SHOWS, SLAM};
use crate::gui::big_text::Face;
use crate::gui::stage::gpu::Instance;

/// What it says.
pub const SAVED: &str = "SAVED!";
/// Its size, a share of a tier's shout's.
const SIZE: f32 = 0.8;
/// How hard it shakes the screen, a share of a tier's shout's blow.
const SHAKE: f32 = 0.4;
/// Its face (sRGB): butter yellow, paler than any tier's gold.
const FACE: [f32; 3] = [1.0, 0.95, 0.58];
/// Its rim (sRGB): tomato red, dark enough to read over the light.
const RIM: [f32; 3] = [0.6, 0.12, 0.06];
/// Its glow and its dust's colour (sRGB): warm orange.
const WARM: [f32; 3] = [1.0, 0.58, 0.22];

/// Of the shots landing at `lands` (the singing's time), the one whose
/// word shows at `clock`: the last to land of those falling in, landed or
/// fading then.
pub fn showing(lands: impl Iterator<Item = f32>, clock: f32) -> Option<f32> {
    (lands.filter(|&at| pose(clock - at, DROP).is_some())).max_by(f32::total_cmp)
}

/// The word of a shot landing at `lands`, at `clock` (the frame before at
/// `before`, if there was one), over everything at `at` ([`At::Over`]):
/// its letters (its dust thrown on the frame it lands), the screen's shake
/// added to `shook`; none where it does not show.
pub fn saved(
    at: &At,
    lands: f32,
    (before, clock): (Option<f32>, f32),
    shook: &mut [f32; 2],
) -> Option<Letters> {
    let &At::Over { area, room, .. } = at else {
        return None;
    };
    let u = clock - lands;
    let pose = pose(u, DROP)?;
    let s = shake(u, area.3);
    shook[0] += s[0] * SHAKE;
    shook[1] += s[1] * SHAKE;
    if pose.alpha < SHOWS {
        return None;
    }
    let ((x, y), full) = place(area, room);
    let px = (full * SIZE).floor().max(1.0);
    let widest = widest(room, px);
    if widest <= 0.0 {
        return None;
    }
    let landed = u >= 0.0 && before.is_some_and(|b| b < lands);
    let seed = (lands * 1000.0) as u32 ^ 0x5A_7ED0;
    Some(Letters {
        text: SAVED.to_owned(),
        face: Face::SHOUT,
        px,
        widest,
        foot: (x, y - pose.lift * px),
        scale: pose.scale,
        margin: px * MARGIN,
        shape: Instance {
            color: [FACE[0], FACE[1], FACE[2], 1.0],
            color2: [WARM[0], WARM[1], WARM[2], 1.0],
            params: [SLAM, pose.alpha, pose.shine, 0.0],
            strain: [RIM[0], RIM[1], RIM[2], 0.0],
            ..Instance::default()
        },
        glow: GLOW,
        burst: landed.then(|| slam_dust((x, y), 0.0, px * DUST_SIZE, lands, seed, WARM)),
    })
}

#[cfg(test)]
mod tests {
    use super::super::{colours, By, HOLD};
    use super::*;
    use crate::gui::stage::{Lane, Stage};
    use crate::tiers::Tier;

    const AREA: (f32, f32, f32, f32) = (0.0, 0.0, 1600.0, 900.0);

    fn over() -> At {
        Stage::default().over_at(AREA, &Lane::new(AREA, 0.0))
    }

    /// It falls in just before its word bursts, lands squashed then (its
    /// dust thrown on that frame only, the screen shaken less than by a
    /// tier's shout), springs back, rests and is gone as a tier's shout
    /// is; never before.
    #[test]
    fn saved_slams_down_as_its_shot_lands() {
        let at = over();
        let lands = 10.0;
        let frame = 1.0 / 60.0;
        let mut frames = Vec::new();
        let mut before = None;
        for f in -60..180 {
            let clock = lands + f as f32 * frame;
            let mut shook = [0.0; 2];
            let l = saved(&at, lands, (before, clock), &mut shook);
            frames.push((clock, l, shook));
            before = Some(clock);
        }
        let shown: Vec<f32> = (frames.iter())
            .filter(|f| f.1.is_some())
            .map(|f| f.0)
            .collect();
        assert!(shown[0] >= lands - DROP, "{}", shown[0]);
        assert!(*shown.last().unwrap() < lands + HOLD + 0.35);
        let thrown: Vec<f32> = (frames.iter())
            .filter(|f| f.1.as_ref().is_some_and(|l| l.burst.is_some()))
            .map(|f| f.0)
            .collect();
        assert_eq!(thrown, [lands], "its dust once, as it lands");
        let landing = frames.iter().find(|f| f.0 == lands).unwrap();
        let l = landing.1.as_ref().unwrap();
        assert!(l.scale.1 < l.scale.0, "squashed: {:?}", l.scale);
        assert_eq!((l.text.as_str(), l.shape.params[0]), (SAVED, SLAM));
        let blow = landing.2[0].hypot(landing.2[1]);
        let full = shake(0.0, AREA.3);
        assert!(blow > 0.0 && blow < 0.5 * full[0].hypot(full[1]));
        // Sought to past its landing: no dust (none was the frame before).
        let mut shook = [0.0; 2];
        let sought = saved(&at, lands, (None, lands + 0.2), &mut shook).unwrap();
        assert!(sought.burst.is_none());
    }

    /// Smaller than a tier's shout in the same place, in its own colours:
    /// not the rainbow, not a tier's.
    #[test]
    fn saved_is_smaller_and_its_own_colour() {
        let at = over();
        let At::Over { room, .. } = at else {
            panic!("over");
        };
        let l = saved(&at, 10.0, (None, 10.5), &mut [0.0; 2]).unwrap();
        let ((x, y), px) = place(AREA, room);
        assert!(l.px < px && l.px >= 0.75 * px);
        assert_eq!(l.foot.0, x);
        assert!((l.foot.1 - y).abs() < 1e-3);
        assert_eq!(l.shape.strain[3], 0.0, "no rainbow");
        for theme in crate::theme::THEMES {
            for t in Tier::ALL {
                let (face, ..) = colours(By::Phrase(t.index()), theme);
                eprintln!("FACE {} {} {face:?}", theme.name, t.name());
                let apart: f32 = (face.iter().zip(&FACE)).map(|(a, b)| (a - b).abs()).sum();
                assert!(apart > 0.2, "{}: {face:?}", theme.name);
            }
        }
    }

    /// The last shot to land shows while it does; none outside their times.
    #[test]
    fn the_last_shot_landing_shows() {
        let lands = [3.0, 4.0];
        assert_eq!(showing(lands.into_iter(), 2.0), None);
        assert_eq!(showing(lands.into_iter(), 3.0 - DROP / 2.0), Some(3.0));
        assert_eq!(showing(lands.into_iter(), 4.0), Some(4.0));
        assert_eq!(showing(lands.into_iter(), 3.5), Some(3.0));
        assert_eq!(showing(lands.into_iter(), 10.0), None);
    }
}
