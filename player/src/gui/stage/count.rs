//! The count-in on the stage ([`Stage::count`]): its number in the lane
//! behind the playhead, where the singing starts and no bubble is yet
//! (clear of the meter and badges above the lane and of the lines below
//! it; it never moves with them), shrinking and fading over its beat; the
//! cue before the singing comes back after a break half as large, in the
//! same place ([`placed`]). It stands on a round patch of the theme's
//! dark felt, stitched round in its accent ([`super::shapes::made`]),
//! shrinking and fading with it.

use super::super::big_text::{BigText, Face};
use super::gpu::Instance;
use super::palette::{rgb_color, rgba};
use super::shapes::made;
use super::{Lane, Stage};
use crate::gui::look::{self, radius};
use crate::gui::widgets::plate::Felt;
use crate::theme::Theme;
use crate::view::karaoke::KaraokePicture;
use iced::Color;

/// How large the count-in's number is at most, a share of the screen's
/// height; the cue's.
const COUNT: f32 = 0.26;
const CUE: f32 = 0.13;

/// The count-in's number as it is drawn.
#[derive(Clone, Debug, PartialEq)]
struct Count {
    /// The number.
    text: String,
    /// The size its glyphs are made at.
    base: f32,
    /// The size it is drawn at.
    px: f32,
    /// Its line's top-left.
    at: (f32, f32),
    /// How much of it shows.
    alpha: f32,
}

/// `picture`'s count-in (or its cue), none without one, in the window's
/// `area` (left, top, width, height), its glyphs in `text` (the shouts'
/// face) made once at the largest it is drawn at (the atlas holds a number
/// a size).
fn placed(
    text: &mut BigText,
    picture: &KaraokePicture,
    (x, y, w, h): (f32, f32, f32, f32),
) -> Option<Count> {
    let count = picture.count.map(|c| (c, COUNT));
    let ((n, through), size) = count.or(picture.cue.map(|c| ((c.number, c.through), CUE)))?;
    let lane = Lane::new((x, y, w, h), 0.0);
    let behind = lane.head - x;
    // Smaller at once (ease-out), fading late, so it reads through most of
    // its beat.
    let t = through.clamp(0.0, 1.0) as f32;
    let shrink = 1.0 - (1.0 - t).powi(3);
    let most = (h * size).min(behind * 0.9);
    let px = most * (1.0 - 0.4 * shrink);
    let base = most.round();
    let digit = n.to_string();
    let wide = text.measure_from(&digit, base, px);
    Some(Count {
        text: digit,
        base,
        px,
        at: (
            x + (behind - wide) / 2.0,
            (lane.band.0 + lane.band.1 - px) / 2.0,
        ),
        alpha: 1.0 - t * t * t,
    })
}

impl Stage {
    /// `picture`'s count-in into `out`, in the window's `area`, in
    /// `theme`'s accent.
    pub(super) fn count(
        &mut self,
        out: &mut Vec<Instance>,
        picture: &KaraokePicture,
        area: (f32, f32, f32, f32),
        theme: &Theme,
    ) {
        let shout = self.faces.get(Face::SHOUT);
        let Some(c) = placed(shout, picture, area) else {
            return;
        };
        let accent = rgba(theme.accent(), c.alpha);
        // Its patch: round, about the digit's height across, under its
        // middle.
        let (ink_top, ink_bottom) = shout.ink_band(&c.text, c.px);
        let wide = shout.measure_from(&c.text, c.base, c.px);
        let middle = (c.at.0 + wide / 2.0, c.at.1 + (ink_top + ink_bottom) / 2.0);
        let r = (ink_bottom - ink_top).max(wide) * 0.72;
        let scale = made::unit(area.3);
        let patch = Felt::new(
            made::rect(middle, (r, r), scale),
            radius::PILL,
            look::alpha(theme.ui.panel, 0.92),
        )
        .height(0.6)
        .stitch(rgb_color(theme.accent(), 0.7))
        .seed(made::role::COUNT)
        .shade_in(Color::BLACK);
        out.push(made::instance(&patch.piece().faded(c.alpha), scale));
        let number = (Face::SHOUT, c.text.as_str());
        let split = f32::INFINITY;
        self.set_text(out, number, (c.base, c.px), c.at, split, (accent, accent));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::stage::gpu::Shape;
    use crate::view::karaoke::{Cue, LineKind, LyricLine};

    fn lyric(text: &str, fill: f64, kind: LineKind, id: Option<usize>) -> LyricLine {
        LyricLine {
            text: text.into(),
            fill,
            kind,
            id,
            alpha: 1.0,
            notes: Vec::new(),
            hits: Vec::new(),
            liquid: Vec::new(),
            trail: Vec::new(),
            voice: None,
        }
    }

    fn picture(lines: Vec<LyricLine>, before: Vec<LyricLine>, moved: f64) -> KaraokePicture {
        KaraokePicture {
            bar: 5.0 / 24.0,
            reach: 0.0,
            lines,
            count: None,
            cue: None,
            controls: None,
            next: None,
            before,
            moved,
            score: None,
            result: None,
        }
    }

    /// The count before the singing comes back sits in the lane behind
    /// the playhead, the same whatever lines show or how they move: never
    /// part of them.
    #[test]
    fn the_break_count_stays_put_while_the_lines_move() {
        let area = (0.0, 0.0, 640.0, 360.0);
        let cue = Some(Cue {
            number: 3,
            through: 0.2,
            line: 1,
        });
        let mut stage = Stage::default();
        let mut digit_at = |p: KaraokePicture| {
            let mut out = Vec::new();
            stage.count(&mut out, &p, area, &crate::theme::CLASSIC);
            let felt = out.iter().filter(|i| i.is(Shape::Felt)).count();
            assert_eq!(felt, 1, "on its patch of felt: {out:?}");
            let out: Vec<Instance> = (crate::gui::stage::runs(&out).into_iter())
                .filter(|i| i.is(Shape::Text))
                .collect();
            assert_eq!(out.len(), 1, "{out:?}");
            let at = (out[0].quad[0], out[0].quad[1]);
            let lane = Lane::new(area, 0.0);
            assert!(out[0].quad[2] < lane.head, "behind the playhead: {at:?}");
            let middle = (out[0].quad[1] + out[0].quad[3]) / 2.0;
            assert!(
                middle > lane.band.0 && middle < lane.band.1,
                "in the lane: {at:?}"
            );
            at
        };
        let pausing = vec![
            lyric("sung before", 1.0, LineKind::Previous, Some(0)),
            lyric("♪", 0.0, LineKind::Info, None),
            lyric("coming back", 0.0, LineKind::Next, Some(1)),
        ];
        let coming = vec![
            lyric("sung before", 1.0, LineKind::Previous, Some(0)),
            lyric("coming back", 0.0, LineKind::Current, Some(1)),
            lyric("after it", 0.0, LineKind::Next, Some(2)),
        ];
        let a = digit_at(KaraokePicture {
            cue,
            ..picture(pausing.clone(), Vec::new(), 1.0)
        });
        let b = digit_at(KaraokePicture {
            cue,
            ..picture(coming.clone(), pausing, 0.5)
        });
        let c = digit_at(KaraokePicture {
            cue,
            ..picture(coming, Vec::new(), 1.0)
        });
        assert_eq!((a, b), (c, c));
    }
}
