//! The line sung and the next at the bottom of the stage, in Karaoke
//! mode's words' face ([`Face::LINE`]): the line sung filling as it is
//! sung, the next smaller and dimmer under it, both moving up as the
//! lines change (the one sung leaving upwards as it fades); the line
//! sung's part sung in its lyric treatment, if the effects have one on it
//! ([`crate::gui::fx::Text::Sung`]), the part still to sing plain and
//! stepping back while it is on ([`still_to_sing`]). They are plain, the
//! part sung in the theme's accent, on a soft pill of the theme's ground
//! felt as wide as the widest line shown. Where they are is the lyric band ([`band`]),
//! which the screen passes keep mostly clear. Each one's box is kept for
//! Edit Mode, which takes a double click on it ([`super::edit`]).

use iced::Color;

use super::gpu::Instance;
use super::{Face, Stage};
use crate::gui::fx::{self, Frame, Text, Treat};
use crate::gui::style::mix;
use crate::theme::Ui;
use crate::view::karaoke::{KaraokePicture, LineKind, LyricLine};

/// The line sung and the next: their tops, shares of the height.
const LINES: (f32, f32) = (0.68, 0.78);
/// The felt round the lines reaches over and under them, a share of the
/// line sung's size.
const FELT_PAD: f32 = 0.5;

/// The lines' size in the window's `h` (pixels high): the line sung's.
fn big(h: f32) -> f32 {
    (h / 15.0).clamp(18.0, 120.0).round()
}

/// How far the part still to sing steps back at most (towards the pill's
/// ground, from the dim ink), and the treatment's strength it has stepped
/// all the way back by: the least any tier holds a treatment of the line
/// sung at (Amazing's fire; a test holds it to the tier table).
const STEP_BACK: f32 = 0.45;
const STEPPED_BY: f32 = 0.3;

/// The colour of the line sung's part still to sing in `ui`, under a
/// lyric treatment showing as strong as `strength` (0: none): the ink,
/// stepping back as the treatment grows (to the dim ink, then towards the
/// ground), so the part sung, in its treatment's strong colours, stands
/// out the more the hotter it burns.
pub(crate) fn still_to_sing(ui: &Ui, strength: f32) -> Color {
    let s = (strength / STEPPED_BY).clamp(0.0, 1.0);
    mix(mix(ui.ink, ui.dim_ink, s), ui.ground, STEP_BACK * s)
}

/// The line sung's `run` of text (drawn with its part sung, left of its
/// split, in the accent) dressed in `ui` at `clock` (the singing's time)
/// for the lyric treatment on it, if any: its part sung in the treatment,
/// its part still to sing ([`still_to_sing`], as strong as the treatment
/// shows now) keeping how much it shows. The stage's one way to dress the
/// line sung, which the effects' digests and frames go through too.
pub fn dress_line_sung(run: &mut Instance, treat: Option<Treat>, ui: &Ui, clock: f32) {
    let rest = still_to_sing(ui, treat.map_or(0.0, |t| t.strength_at(clock)));
    run.color = [rest.r, rest.g, rest.b, run.color[3]];
    if let Some(t) = treat {
        t.apply(run);
    }
}

/// The lyric band in the window's `area`: from the line sung's top to the
/// next's bottom (the next a little smaller: [`LINES`]).
pub(crate) fn band((_, y, _, h): (f32, f32, f32, f32)) -> (f32, f32) {
    (y + h * LINES.0, y + h * LINES.1 + big(h) * 0.66 * 1.3)
}

/// The top of the felt the lines lie on in the window's `area`: over the
/// lyric band ([`band`]) by half the line sung's size.
pub(crate) fn felt_top(area: (f32, f32, f32, f32)) -> f32 {
    band(area).0 - big(area.3) * FELT_PAD
}

impl Stage {
    /// Draws `picture`'s line sung and the next into `out`, in the window's
    /// `area`, the line sung in the lyric treatment `effects` have on it.
    pub(super) fn lines(
        &mut self,
        out: &mut Vec<Instance>,
        picture: &KaraokePicture,
        (x, y, w, h): (f32, f32, f32, f32),
        effects: &Frame,
    ) {
        // The line sung and the next, moving up as the lines change.
        let big = big(h);
        let treat = fx::treatment(Text::Sung, effects);
        let slot = |kind: LineKind| -> Option<(f32, f32, f32)> {
            let (cur, next) = (y + h * LINES.0, y + h * LINES.1);
            match kind {
                LineKind::Current => Some((cur, 1.0, 1.0)),
                LineKind::Next => Some((next, 0.66, 0.75)),
                LineKind::Previous => Some((cur - (next - cur), 0.66, 0.0)),
                _ => None,
            }
        };
        let moved = picture.moved.clamp(0.0, 1.0) as f32;
        let mut drawn: Vec<(&LyricLine, f32, f32, f32)> = Vec::new();
        // Only the first line coming (the view gives two).
        let first_next = picture
            .lines
            .iter()
            .position(|l| l.kind == LineKind::Next && l.id.is_some());
        let now: Vec<&LyricLine> = picture.lines.iter().collect();
        let before: Vec<&LyricLine> = picture.before.iter().filter(|b| b.id.is_some()).collect();
        let (was, gone) = super::lyrics::moved(&now, &before);
        for (i, &line) in now.iter().enumerate().filter(|(_, l)| l.id.is_some()) {
            if line.kind == LineKind::Next && Some(i) != first_next {
                continue;
            }
            let Some((ty, scale, alpha)) = slot(line.kind) else {
                continue;
            };
            let from = was[i].and_then(|j| slot(before[j].kind)).unwrap_or((
                ty + (y + h * LINES.1 - y - h * LINES.0),
                scale,
                0.0,
            ));
            let lerp = |a: f32, b: f32| a + (b - a) * moved;
            drawn.push((
                line,
                lerp(from.0, ty),
                lerp(from.1, scale),
                lerp(from.2, alpha),
            ));
        }
        if moved < 1.0 {
            for b in gone.into_iter().map(|j| before[j]) {
                let (Some(from), Some(to)) = (slot(b.kind), slot(LineKind::Previous)) else {
                    continue;
                };
                let lerp = |a: f32, b: f32| a + (b - a) * moved;
                drawn.push((
                    b,
                    lerp(from.0, to.0),
                    lerp(from.1, to.1),
                    lerp(from.2, to.2),
                ));
            }
        }
        // Each line's size and place, then the soft pill of felt they lie
        // on, as wide as the widest shown (as far as it shows).
        let mut runs = Vec::new();
        let mut widest = 0.0f32;
        for (line, ty, scale, alpha) in drawn {
            let alpha = alpha * line.alpha as f32;
            if alpha <= 0.01 {
                continue;
            }
            // Smaller where it would not fit.
            let width = self.measure(Face::LINE, &line.text, big);
            let scale = scale * (w * 0.84 / width.max(1.0)).min(1.0);
            widest = widest.max(width * scale * alpha.min(1.0).sqrt());
            runs.push((line, ty, scale, alpha, width));
        }
        if runs.is_empty() {
            return;
        }
        let ui = &effects.theme.ui;
        let unit = super::shapes::made::unit(h);
        let (top, bottom) = band((x, y, w, h));
        let pad = big * FELT_PAD;
        let half = (
            (widest / 2.0 + big * 1.3).min(w * 0.48),
            (bottom - top) / 2.0 + pad,
        );
        let pill = super::shapes::made::felt_at(
            (x + w / 2.0, (top + bottom) / 2.0),
            half,
            half.1,
            Color {
                a: 0.84,
                ..ui.ground
            },
            unit,
        )
        .height(0.35)
        .seed(super::shapes::made::role::LYRICS);
        out.push(super::shapes::made::instance(&pill.piece(), unit));
        let ink = |c: Color, a: f32| [c.r, c.g, c.b, a];
        for (line, ty, scale, alpha, width) in runs {
            let lw = width * scale;
            let lx = x + (w - lw) / 2.0;
            // Where Edit Mode takes a press on it (the line sung and the
            // next, as they stand).
            if let (Some(id), LineKind::Current | LineKind::Next) = (line.id, line.kind) {
                if alpha > 0.5 {
                    let high = big * scale * 1.3;
                    self.edit_line(id, [lx - pad, ty - pad * 0.25, lx + lw + pad, ty + high]);
                }
            }
            // A line running right to left is sung from its right.
            let rtl = crate::gui::bidi::rtl_line(&line.text);
            let split = if line.kind == LineKind::Current {
                let n = line.text.chars().count();
                let at = line.fill.clamp(0.0, 1.0) * n as f64;
                let whole = at.floor() as usize;
                let before: String = line.text.chars().take(whole).collect();
                let mut sx = self.measure(Face::LINE, &before, big);
                if let Some(c) = line.text.chars().nth(whole) {
                    let wide = self.measure(Face::LINE, &c.to_string(), big);
                    sx += (at - whole as f64) as f32 * wide;
                }
                lx + if rtl { lw - sx * scale } else { sx * scale }
            } else {
                f32::NEG_INFINITY
            };
            // Plain on its pill: the line coming dimmer, the part sung in
            // the accent; the line sung then dressed for its treatment.
            let rest = if line.kind == LineKind::Current {
                ink(ui.ink, 0.97 * alpha)
            } else {
                ink(ui.dim_ink, alpha)
            };
            let run = self.text(
                out,
                Face::LINE,
                &line.text,
                (big, scale),
                (lx, ty),
                split,
                (rest, ink(ui.accent, alpha)),
            );
            if let Some(run) = run {
                if line.kind == LineKind::Current {
                    dress_line_sung(run, treat, ui, effects.clock as f32);
                }
                if rtl {
                    run.strain[3] = super::gpu::flags::FROM_RIGHT as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dough::colour::{contrast, linear, oklab, srgb};
    use crate::gui::fx::lyric::{letters_in_quad, treated, QUAD};
    use crate::gui::fx::{Board, Effects, Fx, Music, Use};
    use crate::gui::stage::gpu::Shape;
    use crate::theme::{Theme, THEMES};

    /// The least OKLab distance (ΔE, 0 to about 1) between the part sung
    /// and the part still to sing, on the pill. A just noticeable
    /// difference is about 0.02; the plain accent on Classic's cream ink
    /// (yellow on cream, the closest pair of any theme, which reads at a
    /// glance) is 0.16 on the pill. So every treatment at every strength
    /// must keep the split at least about as clear as that: seven and more
    /// steps apart.
    const CLEAR: f32 = 0.15;

    /// The treatments of the line sung.
    fn sung_treatments() -> impl Iterator<Item = Fx> {
        (Fx::ALL.into_iter()).filter(|f| f.spec().lyric.is_some_and(|l| l.on == Text::Sung))
    }

    /// `c` (sRGB) covering `a` of the pill's `ground`, blended in linear
    /// light as the frame blends: the colour seen (sRGB).
    fn over(c: [f32; 3], a: f32, ground: Color) -> [f32; 3] {
        let (c, g) = (linear(c), linear([ground.r, ground.g, ground.b]));
        srgb([0, 1, 2].map(|i| c[i] * a + g[i] * (1.0 - a)))
    }

    fn rgb(c: Color) -> [f32; 3] {
        [c.r, c.g, c.b]
    }

    /// The part sung of a letter fully covering pixel `px` of the
    /// references' quad at `time`, in `theme`'s accent and `treatment` as
    /// strong as `strength`: its colour (straight sRGB) and coverage.
    fn sung(
        theme: &Theme,
        treatment: Option<Fx>,
        px: (f32, f32),
        (time, strength): (f32, f32),
    ) -> [f32; 4] {
        let a = theme.ui.accent;
        match treatment {
            None => [a.r, a.g, a.b, 1.0],
            Some(fx) => treated(fx, rgb(a), px, (time, strength), theme),
        }
    }

    /// The mean OKLab distance from `rest` of the part sung along the row
    /// of the references' quad at `y` (across most of it, at a few
    /// times), seen on the pill.
    fn row_distance(
        theme: &Theme,
        treatment: Option<Fx>,
        y: f32,
        strength: f32,
        rest: [f32; 3],
    ) -> f32 {
        let (mut sum, mut n) = (0.0f32, 0.0f32);
        for i in 0..64 {
            let x = QUAD[0] + 60.0 + i as f32 * (QUAD[2] - QUAD[0] - 120.0) / 63.0;
            for time in [0.0, 0.7, 1.9] {
                let c = sung(theme, treatment, (x, y), (time, strength));
                let lab = oklab(over([c[0], c[1], c[2]], c[3], theme.ui.ground));
                sum += (0..3)
                    .map(|j| (lab[j] - rest[j]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                n += 1.0;
            }
        }
        sum / n
    }

    /// For every theme and every treatment of the line sung (and none), at
    /// every strength: the part sung (the accent, through the treatment's
    /// processor reference, the shader's own maths) differs from the part
    /// still to sing by [`CLEAR`] at least on average over each row of its
    /// pixels, row by row from the capitals' tops to the letters' feet
    /// (where the fire's heat was white hot and matched the cream ink).
    /// And the part still to sing, stepped back, still reads on the pill.
    #[test]
    fn the_part_sung_stands_out_from_the_part_still_to_sing() {
        let treatments: Vec<Option<Fx>> = std::iter::once(None)
            .chain(sung_treatments().map(Some))
            .collect();
        assert!(treatments.len() >= 3, "{treatments:?}");
        let (top, feet) = letters_in_quad();
        let mut least = (f32::MAX, String::new());
        for theme in THEMES {
            let ui = &theme.ui;
            for &treatment in &treatments {
                let strengths: &[f32] = if treatment.is_some() {
                    &[0.3, 0.6, 1.0]
                } else {
                    &[0.0]
                };
                for &strength in strengths {
                    let seen = over(rgb(still_to_sing(ui, strength)), 0.97, ui.ground);
                    let on_pill = contrast(seen, rgb(ui.ground));
                    assert!(on_pill >= 3.0, "{}: {strength}: {on_pill}", theme.name);
                    let rest = oklab(seen);
                    let worst = (0..12)
                        .map(|row| top + (feet - top) * (row as f32 + 0.5) / 12.0)
                        .map(|y| row_distance(theme, treatment, y, strength, rest))
                        .fold(f32::MAX, f32::min);
                    if worst < least.0 {
                        least = (worst, format!("{} {treatment:?} {strength}", theme.name));
                    }
                }
            }
        }
        assert!(least.0 >= CLEAR, "{least:?}");
    }

    /// The part still to sing has stepped all the way back by the least
    /// strength any tier holds, fires or reaches a treatment of the line
    /// sung at: no tier shows one with the split less than fully clear.
    #[test]
    fn it_steps_back_fully_by_the_least_a_tier_treats_the_line_at() {
        let least = (crate::tiers::TIERS.iter())
            .flat_map(|t| [t.fx.held, t.fx.on_phrase, t.fx.on_rung, t.fx.at_rung])
            .flatten()
            .filter(|u| sung_treatments().any(|f| f == u.fx))
            .map(|u| u.strength)
            .fold(f32::MAX, f32::min);
        assert_eq!(STEPPED_BY, least);
    }

    static FIRE: [Use; 1] = [Use::of(Fx::LyricFire, 0.6)];

    /// A line of `text` of `kind`, `fill` of it sung.
    fn line(text: &str, kind: LineKind, fill: f64, id: usize) -> LyricLine {
        LyricLine {
            text: text.into(),
            fill,
            kind,
            id: Some(id),
            alpha: 1.0,
            notes: Vec::new(),
            hits: Vec::new(),
            liquid: Vec::new(),
            trail: Vec::new(),
            voice: None,
        }
    }

    /// Through the stage's own drawing of the lines, half of the line sung
    /// sung, with the fire held on it and with nothing: the line sung's
    /// run has the accent on its filled side (where the treatment goes)
    /// and the part still to sing stepped back as far as the fire shows
    /// ([`still_to_sing`]), in the fire's treatment (none without it),
    /// split inside the line; the line coming is all on its plain side,
    /// in the dim ink, never treated.
    #[test]
    fn the_stage_dresses_the_part_sung_alone() {
        use crate::gui::shine::Glow;
        use crate::gui::streak::Step;
        let row = Effects {
            held: &FIRE,
            ..Effects::NONE
        };
        let glow = Glow {
            level: 1.0,
            from: 1.0,
            since: 0.0,
        };
        let step = Step {
            tier: Some(crate::tiers::Tier::ALL[0]),
            glow,
            ..Step::default()
        };
        let on = Board::default().frame_of([(1.0, &row)].into_iter(), &step, &Music::NEUTRAL, 2.0);
        let off = Board::default().frame_of(
            [(1.0, &row)].into_iter(),
            &Step::default(),
            &Music::NEUTRAL,
            2.0,
        );
        let picture = KaraokePicture {
            bar: 0.2,
            reach: 0.0,
            lines: vec![
                line("Shine on tonight", LineKind::Current, 0.5, 0),
                line("we sing along", LineKind::Next, 0.0, 1),
            ],
            count: None,
            cue: None,
            controls: None,
            next: None,
            before: Vec::new(),
            moved: 1.0,
            score: None,
            result: None,
        };
        let area = (0.0, 0.0, 1600.0, 900.0);
        for (frame, strength) in [(&on, 0.6), (&off, 0.0)] {
            let mut stage = Stage::default();
            let mut out = Vec::new();
            stage.lines(&mut out, &picture, area, frame);
            let runs: Vec<&Instance> = out.iter().filter(|i| i.is(Shape::Text)).collect();
            let [sung, coming] = runs[..] else {
                panic!("{runs:?}")
            };
            let ui = &frame.theme.ui;
            let ink = |c: Color, a: f32| [c.r, c.g, c.b, a];
            let (left, right) = (sung.quad[0], sung.quad[2]);
            assert!(sung.params[1] > left && sung.params[1] < right, "{sung:?}");
            assert_eq!(sung.color2, ink(ui.accent, 1.0));
            assert_eq!(sung.color, ink(still_to_sing(ui, strength), 0.97));
            let treated = fx::Treat::of(sung).map(|(fx, _)| fx);
            assert_eq!(treated, (strength > 0.0).then_some(Fx::LyricFire));
            assert_eq!(coming.params[1], f32::NEG_INFINITY);
            assert_eq!(coming.color, ink(ui.dim_ink, 0.75));
            assert_eq!(fx::Treat::of(coming), None);
        }
    }
    /// A line running right to left is sung from its right: a quarter of
    /// it sung, its split lies in its right half and its run is filled
    /// from its right; a line running left to right, the other way.
    #[test]
    fn a_right_to_left_line_fills_from_its_right() {
        let frame = Board::default().frame_of(
            std::iter::empty(),
            &crate::gui::streak::Step::default(),
            &Music::NEUTRAL,
            2.0,
        );
        let area = (0.0, 0.0, 1600.0, 900.0);
        for (text, rtl) in [("שלום עולם ומלואו", true), ("Shine on tonight", false)] {
            let picture = KaraokePicture {
                bar: 0.2,
                reach: 0.0,
                lines: vec![line(text, LineKind::Current, 0.25, 0)],
                count: None,
                cue: None,
                controls: None,
                next: None,
                before: Vec::new(),
                moved: 1.0,
                score: None,
                result: None,
            };
            let mut stage = Stage::default();
            let mut out = Vec::new();
            stage.lines(&mut out, &picture, area, &frame);
            let run = out.iter().find(|i| i.is(Shape::Text)).expect("the line");
            let (left, right) = (run.quad[0], run.quad[2]);
            let middle = (left + right) / 2.0;
            let split = run.params[1];
            let from_right = run.strain[3] as u32 & super::super::gpu::flags::FROM_RIGHT != 0;
            assert_eq!(from_right, rtl, "{text}");
            match rtl {
                true => assert!(split > middle && split < right, "{text}: {split}"),
                false => assert!(split < middle && split > left, "{text}: {split}"),
            }
        }
    }
}
