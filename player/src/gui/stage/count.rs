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
use super::shapes::made::{self, Sewn, Stitching};
use super::{Lane, Stage};
use crate::gui::look;
use crate::gui::widgets::plate::inset;
use crate::theme::Theme;
use crate::view::karaoke::KaraokePicture;
use iced::Color;

/// How large the count-in's number is at most, a share of the screen's
/// height; the cue's.
const COUNT: f32 = 0.26;
const CUE: f32 = 0.13;
/// How far a "1" stands from its box's middle toward its stem's on the
/// patch (0: by its box, as every other number; 1: its stem on the
/// patch's middle, [`BigText::stem_middle`]): the eye centres a "1" on its
/// upright, its flag only reaching out from it.
const ONE_TO_STEM: f32 = 0.5;
/// How the round patch is sewn round the number: the air a share of half
/// its ink's height, its stitches as far in as a piece's go.
const SEWN: Stitching = Stitching {
    air: 0.11,
    inset: inset::WIDE,
};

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
    /// Its middle across as the eye sees it, from its line's left: where
    /// its patch's middle is (its box's; a "1"'s moved toward its stem,
    /// [`ONE_TO_STEM`]).
    middle: f32,
    /// How much of it shows.
    alpha: f32,
}

/// `picture`'s count-in (or its cue), none without one, in the window's
/// `area` (left, top, width, height), its glyphs in `text` (the shouts'
/// face) made once at the largest it is drawn at (the atlas holds a number
/// a size); behind the playhead of a lane running right to left if `rtl`.
fn placed(
    text: &mut BigText,
    picture: &KaraokePicture,
    (x, y, w, h): (f32, f32, f32, f32),
    rtl: bool,
) -> Option<Count> {
    let count = picture.count.map(|c| (c, COUNT));
    let ((n, through), size) = count.or(picture.cue.map(|c| ((c.number, c.through), CUE)))?;
    // Behind the playhead: right of it on a lane running right to left.
    let lane = Lane::new((x, y, w, h), 0.0).facing(rtl, (x, y, w, h));
    let behind = lane.behind_by(if rtl { x + w } else { x });
    let back = if rtl { lane.head } else { x };
    // Smaller at once (ease-out), fading late, so it reads through most of
    // its beat.
    let t = through.clamp(0.0, 1.0) as f32;
    let shrink = 1.0 - (1.0 - t).powi(3);
    let most = (h * size).min(behind * 0.9);
    let px = most * (1.0 - 0.4 * shrink);
    let base = most.round();
    let digit = n.to_string();
    // On its box's middle; a "1" moved toward its stem, which the eye
    // centres it on (its flag only reaching out from it).
    let wide = text.measure_from(&digit, base, px);
    let boxed = wide / 2.0;
    let stem = (n == 1).then(|| text.stem_middle('1', base, px)).flatten();
    let middle = stem.map_or(boxed, |stem| boxed + ONE_TO_STEM * (stem - boxed));
    Some(Count {
        text: digit,
        base,
        px,
        at: (
            back + behind / 2.0 - middle,
            (lane.band.0 + lane.band.1 - px) / 2.0,
        ),
        middle,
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
        let Some(c) = placed(shout, picture, area, self.layout.rtl()) else {
            return;
        };
        let accent = rgba(theme.accent(), c.alpha);
        // Its patch: round, under its middle, its stitches clear of the
        // digit's corners ([`Sewn::round`]).
        let (ink_top, ink_bottom) = shout.ink_band(&c.text, c.px);
        let wide = shout.measure_from(&c.text, c.base, c.px);
        let middle = (c.at.0 + c.middle, c.at.1 + (ink_top + ink_bottom) / 2.0);
        let scale = made::unit(area.3);
        let text = (wide / 2.0, (ink_bottom - ink_top) / 2.0);
        let sewn = Sewn::round(text, &SEWN, scale);
        let patch = (sewn.felt(middle, look::alpha(theme.ui.panel, 0.92), scale))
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
    use crate::gui::stage::picture;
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

    /// Where `text`'s ink is across at `px`, from its line's left: its
    /// first and one past its last inked column.
    fn ink_across(shout: &mut BigText, text: &str, px: f32) -> (f32, f32) {
        let (w, h, cover) = shout.coverage(text, px);
        let inked = |x: usize| (0..h).any(|y| cover[y * w + x] > 0);
        let first = (0..w).find(|&x| inked(x)).expect("ink");
        let last = (0..w).rev().find(|&x| inked(x)).expect("ink");
        let pad = crate::gui::big_text::COVER_PAD as f32;
        (first as f32 - pad, last as f32 + 1.0 - pad)
    }

    /// The round patch's stitches keep clear of the number, with air:
    /// each number of the count-in as it starts and as it has shrunk, and
    /// the cue's (half as large), at every size the stage draws at.
    #[test]
    fn the_stitches_keep_clear_of_the_number() {
        let mut stage = Stage::default();
        for area in crate::gui::stage::SIZES.map(|(w, h)| (0.0, 0.0, w, h)) {
            for n in 1..=4 {
                for through in [0.0, 0.5, 0.9] {
                    let mut count = picture(Vec::new(), Vec::new(), 1.0);
                    let mut cue = picture(Vec::new(), Vec::new(), 1.0);
                    count.count = Some((n, through));
                    cue.cue = Some(Cue {
                        number: n,
                        through,
                        line: 1,
                    });
                    for p in [count, cue] {
                        let mut out = Vec::new();
                        stage.count(&mut out, &p, area, &crate::theme::CLASSIC);
                        let felt = out.iter().find(|i| i.is(Shape::Felt)).unwrap();
                        let shout = stage.faces.get(Face::SHOUT);
                        let c = placed(shout, &p, area, false).unwrap();
                        let (ink_top, ink_bottom) = shout.ink_band(&c.text, c.px);
                        // Its ink as drawn, across: a number moved by its
                        // stem off its box's middle has its box nearer the
                        // stitches on a side its ink does not reach.
                        let (left, right) = ink_across(shout, &c.text, c.px);
                        let text = [
                            c.at.0 + left,
                            c.at.1 + ink_top,
                            c.at.0 + right,
                            c.at.1 + ink_bottom,
                        ];
                        let clear = made::clear_of_stitches(felt, text);
                        assert!(
                            clear >= 0.03 * c.px,
                            "{area:?} {n} {through}: {clear} clear at {}",
                            c.px
                        );
                    }
                }
            }
        }
    }

    /// Each number stands on its patch's middle as the eye sees it: the
    /// patch's middle across is the number's; every number's is its box's
    /// but a "1"'s, which is [`ONE_TO_STEM`] of the way from its box's to
    /// its stem's (whatever font draws it: the tests may have another than
    /// the player's).
    #[test]
    fn the_number_is_centred_as_the_eye_sees_it() {
        let mut stage = Stage::default();
        let area = (0.0, 0.0, 1280.0, 720.0);
        for n in 1..=4 {
            let mut p = picture(Vec::new(), Vec::new(), 1.0);
            p.count = Some((n, 0.0));
            let mut out = Vec::new();
            stage.count(&mut out, &p, area, &crate::theme::CLASSIC);
            let felt = out.iter().find(|i| i.is(Shape::Felt)).unwrap();
            let patch = (felt.quad[0] + felt.quad[2]) / 2.0;
            let shout = stage.faces.get(Face::SHOUT);
            let c = placed(shout, &p, area, false).unwrap();
            assert!(
                (c.at.0 + c.middle - patch).abs() < 0.5,
                "{n}: its ink's middle {} on the patch's {patch}",
                c.at.0 + c.middle
            );
            let boxed = shout.measure_from(&c.text, c.base, c.px) / 2.0;
            let want = match n {
                1 => {
                    let stem = shout.stem_middle('1', c.base, c.px).expect("a 1's stem");
                    boxed + ONE_TO_STEM * (stem - boxed)
                }
                _ => boxed,
            };
            assert!(
                (c.middle - want).abs() < 1e-3,
                "{n}: its middle {} where {want}",
                c.middle
            );
        }
    }

    /// A "1"'s stem is its upright, not its flag nor its foot: the middle
    /// of the widest run of its columns inked nearly full height.
    #[test]
    fn a_one_s_stem_is_its_upright() {
        let mut shout = BigText::of(Face::SHOUT);
        let px = 200.0;
        let stem = shout.stem_middle('1', px, px).expect("a 1's stem");
        let (w, h, cover) = shout.coverage("1", px);
        let column = |x: usize| (0..h).filter(|&y| cover[y * w + x] > 127).count();
        let x = (stem + crate::gui::big_text::COVER_PAD as f32) as usize;
        let tallest = (0..w).map(column).max().unwrap();
        assert!(
            column(x) * 10 >= tallest * 9,
            "the column at its stem {stem} nearly as tall as the tallest"
        );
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
            lyric("♪", 0.0, LineKind::Pause, None),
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
