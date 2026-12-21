//! The line sung and the next at the bottom of the stage, in Karaoke
//! mode's words' face ([`Face::LINE`]): the line sung filling as it is
//! sung, the next smaller and dimmer under it, both moving up as the
//! lines change (the one sung leaving upwards as it fades); the line
//! sung's part sung in its lyric treatment, if the effects have one on it
//! ([`crate::gui::fx::Text::Sung`]), the part still to sing plain and
//! stepping back while it is on ([`still_to_sing`]). They are plain, the
//! part sung in the theme's accent, on a soft pill of the theme's ground
//! felt as wide as the widest line shown (one piece, whatever moves, as
//! solid as the line most in its place); a line too long for the window
//! wraps onto rows between its words. As the song starts or waits, its
//! heading in their places: its title, its artist, and a third, smaller
//! row under them for a note (the song being prepared) or the warning on
//! lyrics heard by machine, in the warning's colour, the felt reaching
//! down round it; never a long pause's note (♪). Where they are is the lyric band ([`band`]),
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
/// How wide a line may be, a share of the window's width: a longer one
/// wraps onto rows.
const ROOM: f32 = 0.6;
/// How far a wrapped line's rows are apart, a share of its size.
const ROW: f32 = 1.15;
/// Where a row's letters are in its drawn box: how far in from its top and
/// its bottom, shares of its height.
const INK: (f32, f32) = (0.1, 0.05);
/// The least share of their size wrapped lyrics are made to fit the room
/// over them.
const LEAST_FIT: f32 = 0.6;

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

/// The lines of `lines` the panel draws: the lyrics (the line before, the
/// line sung, the first line coming: the view gives two), and as the song
/// starts or waits its heading (its title, its artist, a note or a
/// warning under them). Never a long pause's note (♪), nor a line coming
/// that is no timed lyric (untimed lyrics' first lines): those have no
/// notes, so no lane and no panel shows with them, and the heading's
/// artist would take their row.
fn drawn(lines: &[LyricLine]) -> Vec<&LyricLine> {
    let first_next = lines.iter().position(|l| l.kind == LineKind::Next);
    (lines.iter().enumerate())
        .filter(|&(i, l)| match l.kind {
            LineKind::Next => Some(i) == first_next && l.id.is_some(),
            LineKind::Pause => false,
            LineKind::Previous | LineKind::Current => true,
            kind => kind.heading(),
        })
        .map(|(_, l)| l)
        .collect()
}

/// A line of the panel as it is drawn now.
struct Placed<'a> {
    line: &'a LyricLine,
    /// Its top.
    top: f32,
    /// Its size, a share of the line sung's.
    scale: f32,
    /// How much of it shows.
    alpha: f32,
    /// How far it is in its place (0 gone or still to come, 1 there): what
    /// the felt shows by.
    shows: f32,
}

/// A row of a line as it is drawn: its text, where it starts in the line
/// (characters in), and how wide it is at the lines' size.
struct Row {
    text: String,
    from: usize,
    width: f32,
}

/// A row of a line placed: the line, the row, the line's own top and the
/// row's, its size (a share of the line sung's) and how much of it shows.
struct Run<'a> {
    line: &'a LyricLine,
    row: Row,
    from: f32,
    top: f32,
    scale: f32,
    alpha: f32,
}

/// The lines laid in rows ([`Stage::wrap`]).
struct Laid<'a> {
    runs: Vec<Run<'a>>,
    /// How much taller the lyrics are for their wrapped rows (as far as
    /// each shows).
    more: f32,
    /// The widest row (as far as it shows), and how far the lyrics and the
    /// heading show.
    widest: f32,
    lyric: f32,
    heading: f32,
}

impl Stage {
    /// `placed` laid in rows no wider than `room` at `big` ([`Stage::rows`]),
    /// the lyrics at `fit` of their size: each row of a line under the one
    /// before, the lines under a wrapped one moved down by as much as it
    /// grew (as far as it shows).
    fn wrap<'a>(&mut self, placed: &[Placed<'a>], big: f32, room: f32, fit: f32) -> Laid<'a> {
        let mut runs: Vec<Run> = Vec::new();
        let mut wraps: Vec<(f32, f32)> = Vec::new();
        let (mut widest, mut lyric, mut heading) = (0.0f32, 0.0f32, 0.0f32);
        for p in placed {
            let alpha = p.alpha * p.line.alpha as f32;
            if alpha <= 0.01 {
                continue;
            }
            // The heading keeps its rows (made smaller where too long).
            let head = p.line.kind.heading();
            let size = if head { p.scale } else { p.scale * fit };
            let rows = match head {
                true => self.rows(&p.line.text, big, f32::INFINITY),
                false => self.rows(&p.line.text, big, room / size),
            };
            let longest = rows.iter().map(|r| r.width).fold(0.0, f32::max);
            let scale = size * (room / (longest * size).max(1.0)).min(1.0);
            widest = widest.max(longest * scale * alpha.min(1.0).sqrt());
            let shows = p.shows * p.line.alpha.clamp(0.0, 1.0) as f32;
            match head {
                true => heading = heading.max(shows),
                false => lyric = lyric.max(shows),
            }
            let step = big * scale * ROW;
            if !head {
                // How much taller (or, made smaller, shorter) than its own
                // row at its size.
                let grew = rows.len() as f32 * step - big * p.scale * ROW;
                wraps.push((p.top, grew * shows));
            }
            for (k, row) in rows.into_iter().enumerate() {
                runs.push(Run {
                    line: p.line,
                    row,
                    from: p.top,
                    top: p.top + k as f32 * step,
                    scale,
                    alpha,
                });
            }
        }
        for run in &mut runs {
            run.top += (wraps.iter())
                .filter(|(top, _)| *top < run.from)
                .map(|(_, more)| more)
                .sum::<f32>();
        }
        Laid {
            runs,
            more: wraps.iter().map(|w| w.1).sum(),
            widest,
            lyric,
            heading,
        }
    }

    /// `text` at `px` as rows no wider than `room` where it can be broken
    /// between its words: as few as fit, each about as long as the others
    /// (the breaks at the gaps nearest even shares of its width). Text that
    /// fits, or has no gap, is one row.
    fn rows(&mut self, text: &str, px: f32, room: f32) -> Vec<Row> {
        let whole = self.measure(Face::LINE, text, px);
        let n = (whole / room.max(1.0)).ceil().max(1.0) as usize;
        // Where it may break: at the start of each run of spaces between
        // words, with its width up to there.
        let gaps: Vec<(usize, f32)> = (text.char_indices())
            .filter(|&(i, c)| {
                c == ' ' && i > 0 && !text[..i].ends_with(' ') && !text[i..].trim().is_empty()
            })
            .map(|(i, _)| (i, self.measure(Face::LINE, &text[..i], px)))
            .collect();
        let mut cuts: Vec<usize> = Vec::new();
        for k in 1..n.min(gaps.len() + 1) {
            let goal = whole * k as f32 / n as f32;
            let after = |&&(i, _): &&(usize, f32)| cuts.last().is_none_or(|&c| i > c);
            let nearest = (gaps.iter().filter(after))
                .min_by(|a, b| (a.1 - goal).abs().total_cmp(&(b.1 - goal).abs()));
            if let Some(&(i, _)) = nearest {
                cuts.push(i);
            }
        }
        let mut rows = Vec::new();
        let mut start = 0;
        for end in cuts.into_iter().chain([text.len()]) {
            let part = &text[start..end];
            let from = text[..start].chars().count();
            let width = self.measure(Face::LINE, part, px);
            rows.push(Row {
                text: part.to_owned(),
                from,
                width,
            });
            start = end + text[end..].len() - text[end..].trim_start().len();
        }
        rows
    }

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
        let (cur, next) = (y + h * LINES.0, y + h * LINES.1);
        // The heading: its title where the line sung goes, its artist and
        // the row under it (a note or the warning) close under that. As the
        // controls' bar comes up it keeps clear of it, felt and all: lifted
        // (no higher than its felt keeping off the lane's glass) and, where
        // that is not room enough (a small window), made smaller.
        let pad = big * FELT_PAD;
        let under =
            (picture.lines.iter()).any(|l| matches!(l.kind, LineKind::Note | LineKind::Warning));
        let (artist, third) = (big * 1.2, big * (1.2 + 0.66 * 1.25));
        let tall = match under {
            true => third + big * 0.45 * 1.3,
            false => artist + big * 0.66 * 1.3,
        };
        let coming = (picture.controls).map_or(0.0, |fade| {
            crate::core::karaoke::controls::handover(fade).0 as f32
        });
        let room = y + h * (1.0 - picture.bar) - pad;
        let lane = super::Lane::new((x, y, w, h), 0.0)
            .glass((x, y, w, h))
            .rect()[3];
        let highest = (cur - pad - big * 0.15 - lane).max(0.0);
        let lift = (cur + tall - room).clamp(0.0, highest);
        let fit = ((room - cur + lift) / tall).clamp(0.3, 1.0);
        let (lift, k) = (lift * coming, 1.0 - (1.0 - fit) * coming);
        let head = cur - lift;
        let head_bottom = head + tall * k;
        let slot = |kind: LineKind| -> Option<(f32, f32, f32)> {
            match kind {
                LineKind::Current => Some((cur, 1.0, 1.0)),
                LineKind::Next => Some((next, 0.66, 0.75)),
                LineKind::Previous => Some((cur - (next - cur), 0.66, 0.0)),
                LineKind::Title => Some((head, k, 1.0)),
                LineKind::Artist => Some((head + artist * k, 0.66 * k, 0.75)),
                LineKind::Note => Some((head + third * k, 0.45 * k, 0.75)),
                LineKind::Warning => Some((head + third * k, 0.42 * k, 1.0)),
                LineKind::Pause => None,
            }
        }; // Whether a line shows in its place (the line before does not).
        let shown = |kind: LineKind| slot(kind).map_or(0.0, |s| f32::from(s.2 > 0.0));
        let moved = picture.moved.clamp(0.0, 1.0) as f32;
        let lerp = |a: f32, b: f32| a + (b - a) * moved;
        let mut placed: Vec<Placed> = Vec::new();
        let (now, before) = (drawn(&picture.lines), drawn(&picture.before));
        let (was, gone) = super::lyrics::moved(&now, &before);
        for (i, &line) in now.iter().enumerate() {
            let Some((top, scale, alpha)) = slot(line.kind) else {
                continue;
            };
            // From where it was; a new one rising into its place.
            let from = was[i].map(|j| before[j].kind);
            let at = (from.and_then(slot)).unwrap_or((top + (next - cur), scale, 0.0));
            placed.push(Placed {
                line,
                top: lerp(at.0, top),
                scale: lerp(at.1, scale),
                alpha: lerp(at.2, alpha),
                shows: lerp(from.map_or(0.0, shown), shown(line.kind)),
            });
        }
        if moved < 1.0 {
            for line in gone.into_iter().map(|j| before[j]) {
                let Some(from) = slot(line.kind) else {
                    continue;
                };
                // A lyric gone rises into the line before's place as it
                // fades; the heading fades where it is, gone in the first
                // quarter of the move (the lyrics rising into its rows).
                let (top, scale, alpha) = if line.kind.heading() {
                    (from.0, from.1, from.2 * (1.0 - 4.0 * moved).max(0.0))
                } else {
                    let to = slot(LineKind::Previous).unwrap_or(from);
                    (lerp(from.0, to.0), lerp(from.1, to.1), lerp(from.2, to.2))
                };
                let shows = lerp(shown(line.kind), 0.0);
                placed.push(Placed {
                    line,
                    top,
                    scale,
                    alpha,
                    shows,
                });
            }
        }
        // Each line's size and place, then the soft pill of felt they lie
        // on, as wide as the widest shown (as far as it shows), as solid as
        // the line most in its place, round the lyrics' band or the
        // heading's rows (between the two as one gives way to the other).
        // A line too long for the room wraps onto rows of about even
        // length, the panel growing by as much (as far as it shows): down
        // into the room over the progress, then up to the lane's glass;
        // past that the lyrics are made smaller to fit, and so is a row still
        // too long (one long word). A row is never wider than the atlas
        // holds at its size, so none is made smaller to go into it.
        // The room under the lines: over the progress's ring, or as the
        // controls' bar comes up, over it.
        let floor = super::meter::ring_top((x, y, w, h)) - big * 0.2;
        let floor = floor + (room + pad - floor).min(0.0) * coming;
        let spare = (floor - pad - band((x, y, w, h)).1).max(0.0) + highest;
        let room = (w * ROOM).min((super::gpu::ATLAS - 16) as f32);
        // The rows' growth goes as their size: made smaller by as much as
        // it is too tall (again where that leaves it a row more), never
        // below [`LEAST_FIT`] (the rest then reaching down).
        let mut fit = 1.0;
        let mut laid = self.wrap(&placed, big, room, fit);
        for _ in 0..3 {
            if laid.more <= spare + 0.5 || fit <= LEAST_FIT {
                break;
            }
            fit = (fit * spare / laid.more).max(LEAST_FIT);
            laid = self.wrap(&placed, big, room, fit);
        }
        let Laid {
            mut runs,
            more,
            widest,
            lyric,
            heading,
            ..
        } = laid;
        if runs.is_empty() {
            return;
        }
        // Down into the room over the progress first, then up.
        let lift = (more - (spare - highest)).clamp(0.0, highest);
        for run in runs.iter_mut().filter(|r| !r.line.kind.heading()) {
            run.top -= lift;
        }
        let band = band((x, y, w, h));
        let band = (band.0 - lift, band.1 + more - lift);
        let t = heading / (heading + lyric).max(1e-6);
        let (top, bottom) = (
            band.0 + (head - band.0) * t,
            band.1 + (head_bottom - band.1) * t,
        );
        let most = heading.max(lyric);
        let ui = &effects.theme.ui;
        let unit = super::shapes::made::unit(h);
        let (middle, round) = ((top + bottom) / 2.0, (bottom - top) / 2.0 + pad);
        let ground = Color {
            a: 0.84 * most.min(1.0),
            ..ui.ground
        };
        let pill = |reach: f32| {
            let felt = super::shapes::made::felt_at(
                (x + w / 2.0, middle),
                (reach.min(w * 0.49), round),
                round,
                ground,
                unit,
            );
            let felt = felt.height(0.35).seed(super::shapes::made::role::LYRICS);
            super::shapes::made::instance(&felt.piece(), unit)
        };
        // The felt goes under the rows; how wide, once they are laid.
        let felt = out.len();
        out.push(pill(widest / 2.0 + big * 1.3));
        let ink = |c: Color, a: f32| [c.r, c.g, c.b, a];
        for Run {
            line,
            row,
            top: ty,
            scale,
            alpha,
            ..
        } in runs
        {
            let lw = row.width * scale;
            let lx = x + (w - lw) / 2.0;
            // Where Edit Mode takes a press on it (the line sung and the
            // next, as they stand: each of its rows).
            if let (Some(id), LineKind::Current | LineKind::Next) = (line.id, line.kind) {
                if alpha > 0.5 {
                    let high = big * scale * 1.3;
                    self.edit_line(id, [lx - pad, ty - pad * 0.25, lx + lw + pad, ty + high]);
                }
            }
            // A line running right to left is sung from its right; a row
            // fills as far as the line's fill reaches into it.
            let rtl = crate::gui::bidi::rtl_line(&line.text);
            let text = &row.text;
            let split = if line.kind == LineKind::Current {
                let n = line.text.chars().count();
                let at = line.fill.clamp(0.0, 1.0) * n as f64;
                let at = (at - row.from as f64).clamp(0.0, text.chars().count() as f64);
                let whole = at.floor() as usize;
                let before: String = text.chars().take(whole).collect();
                let mut sx = self.measure(Face::LINE, &before, big);
                if let Some(c) = text.chars().nth(whole) {
                    let wide = self.measure(Face::LINE, &c.to_string(), big);
                    sx += (at - whole as f64) as f32 * wide;
                }
                lx + if rtl { lw - sx * scale } else { sx * scale }
            } else {
                f32::NEG_INFINITY
            };
            // Plain on its pill: the line coming dimmer, the part sung in
            // the accent; the line sung then dressed for its treatment.
            let rest = match line.kind {
                LineKind::Current | LineKind::Title => ink(ui.ink, 0.97 * alpha),
                LineKind::Warning => {
                    let [r, g, b] = crate::view::palette::WARN;
                    ink(Color::from_rgb8(r, g, b), alpha)
                }
                _ => ink(ui.dim_ink, alpha),
            };
            let run = self.text(
                out,
                Face::LINE,
                text,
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
        // As wide as each row's letters need where they lie in the pill's
        // round ends (a tall pill's ends reach far in), as far as it shows.
        let cover = crate::gui::big_text::COVER_PAD as f32;
        let reach = (out[felt + 1..].iter())
            .filter(|i| i.is(super::gpu::Shape::Text))
            .map(|t| {
                let size = t.quad[3] - t.quad[1] - 2.0 * cover;
                let ink = (
                    t.quad[1] + cover + size * INK.0,
                    t.quad[3] - cover - size * INK.1,
                );
                let dy = (ink.0 - middle).abs().max((ink.1 - middle).abs());
                let inward = round - (round * round - dy * dy).max(0.0).sqrt();
                let centre = x + w / 2.0;
                let wide = (t.quad[0] + cover - centre)
                    .abs()
                    .max((t.quad[2] - cover - centre).abs());
                // (The line coming is drawn at three quarters: all there.)
                (wide + big * 0.5 + inward) * (t.color[3] / 0.75).clamp(0.0, 1.0).sqrt()
            })
            .fold(widest / 2.0 + big * 1.3, f32::max);
        out[felt] = pill(reach);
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
    /// A line too long for the window wraps onto rows at its size (none
    /// made smaller), at any window size: each row inside the window, the
    /// line coming under its last row, the felt round them all; the part
    /// sung fills its first row before its second. A line that fits stays
    /// one row.
    #[test]
    fn a_long_line_wraps_at_any_window_size() {
        let long =
            "Only hall of fame I'll be inducted in is the alcohol of fame on the wall of (shame)";
        let next = "You fags think it's all a game 'til I walk a flock of flames";
        for (w, h) in [
            (1280.0, 720.0),
            (1920.0, 1080.0),
            (2560.0, 1440.0),
            (3840.0, 2160.0),
        ] {
            let area = (0.0, 0.0, w, h);
            let texts = |out: &[Instance]| -> Vec<Instance> {
                out.iter().filter(|i| i.is(Shape::Text)).copied().collect()
            };
            let short = vec![line("Shine on tonight", LineKind::Current, 0.25, 0)];
            let one = texts(&drawn_of((&short, &short), 1.0, area));
            assert_eq!(one.len(), 1, "{w}x{h}");
            let lines = vec![
                line(long, LineKind::Current, 0.25, 1),
                line(next, LineKind::Next, 0.0, 2),
            ];
            let out = drawn_of((&lines, &lines), 1.0, area);
            let runs = texts(&out);
            let high = |i: &Instance| i.quad[3] - i.quad[1];
            let sung: Vec<&Instance> = runs.iter().filter(|i| i.params[1].is_finite()).collect();
            assert!(sung.len() >= 2, "{w}x{h}: wrapped: {runs:?}");
            for r in &sung {
                assert!(
                    high(r) >= LEAST_FIT * high(&one[0]) - 1.0,
                    "{w}x{h}: near its size"
                );
                assert!(r.quad[0] >= 0.0 && r.quad[2] <= w, "{w}x{h}: inside: {r:?}");
            }
            // The part sung (a quarter) in the first row only.
            assert!(sung[0].params[1] > sung[0].quad[0], "{w}x{h}");
            assert!(sung[1].params[1] <= sung[1].quad[0] + 4.0, "{w}x{h}");
            let coming = runs.iter().filter(|i| i.params[1] == f32::NEG_INFINITY);
            let last = sung.iter().map(|i| i.quad[3]).fold(0.0, f32::max);
            let lowest = coming.map(|i| i.quad[3]).fold(0.0, f32::max);
            assert!(
                coming_below(&runs, last),
                "{w}x{h}: the next under the last row"
            );
            let felt = out.iter().find(|i| !i.is(Shape::Text)).expect("the felt");
            assert!(felt.quad[3] >= lowest, "{w}x{h}: the felt round them");
            // Grown short of the lane's glass and of the progress under it.
            let bottom = felt.shape[1] + felt.shape[3];
            let ring = super::super::meter::ring_top(area);
            assert!(
                bottom <= ring,
                "{w}x{h}: {felt:?} over the progress at {ring}"
            );
            let glass = super::super::Lane::new(area, 0.0).glass(area).rect()[3];
            assert!(sung[0].quad[1] >= glass, "{w}x{h}: under the lane");
        }
    }

    /// A wrapped line with a long line coming under it (Rap God's): no row
    /// wider than the room, and every row's letters lie inside the pill (its round ends
    /// too), at any window size.
    #[test]
    fn every_row_lies_inside_the_pill() {
        let sung = "Packin' a MAC in the back of the Ac', backpack rap crap, yap-yap, yackity-yack";
        let next = "And at the exact same time, I attempt these lyrical acrobat stunts while I'm practicin' that";
        for (w, h) in [
            (1280.0, 720.0),
            (1920.0, 1080.0),
            (2560.0, 1440.0),
            (3840.0, 2160.0),
        ] {
            let area = (0.0, 0.0, w, h);
            let lines = vec![
                line(sung, LineKind::Current, 0.6, 1),
                line(next, LineKind::Next, 0.0, 2),
            ];
            let out = drawn_of((&lines, &lines), 1.0, area);
            let texts: Vec<&Instance> = out.iter().filter(|i| i.is(Shape::Text)).collect();
            let pad = crate::gui::big_text::COVER_PAD as f32;
            for t in &texts {
                let wide = t.quad[2] - t.quad[0] - 2.0 * pad;
                assert!(wide <= w * ROOM + 1.0, "{w}x{h}: a row {wide} wide");
            }
            let felt = out.iter().find(|i| i.is(Shape::Felt)).expect("the felt");
            let [cx, cy, hx, hy] = felt.shape;
            for t in &texts {
                let size = t.quad[3] - t.quad[1] - 2.0 * pad;
                let top = t.quad[1] + pad + size * 0.15;
                let bottom = t.quad[3] - pad - size * 0.1;
                for (x, y) in [t.quad[0] + pad, t.quad[2] - pad]
                    .into_iter()
                    .flat_map(|x| [(x, top), (x, bottom)])
                {
                    let dy = (y - cy).abs();
                    let across = (hx - hy) + (hy * hy - dy * dy).max(0.0).sqrt();
                    assert!(
                        dy <= hy && (x - cx).abs() <= across,
                        "{w}x{h}: ({x}, {y}) outside the pill {:?}",
                        felt.shape
                    );
                }
            }
        }
    }

    /// Whether every line coming in `runs` starts below `y`.
    fn coming_below(runs: &[Instance], y: f32) -> bool {
        (runs.iter())
            .filter(|i| i.params[1] == f32::NEG_INFINITY)
            .all(|i| i.quad[1] >= y - 1.0)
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

    /// The song's lines around line `i` as the view gives them: the line
    /// before, the line sung, the two coming.
    fn around(i: usize) -> Vec<LyricLine> {
        vec![
            line(
                &format!("the line {}", i - 1),
                LineKind::Previous,
                1.0,
                i - 1,
            ),
            line(&format!("the line sung {i}"), LineKind::Current, 0.3, i),
            line(&format!("next {}", i + 1), LineKind::Next, 0.0, i + 1),
            line(&format!("then {}", i + 2), LineKind::Next, 0.0, i + 2),
        ]
    }

    /// A line that is no lyric, of `kind`.
    fn info(text: &str, kind: LineKind) -> LyricLine {
        LyricLine {
            id: None,
            ..line(text, kind, 0.0, 0)
        }
    }

    /// The song's heading with `under` it (a note or the warning).
    fn heading(under: LyricLine) -> Vec<LyricLine> {
        vec![
            info("A Song", LineKind::Title),
            info("Its Singer", LineKind::Artist),
            under,
        ]
    }

    /// What the panel draws of `now`, `moved` of the way from `before`, in
    /// `area`.
    fn drawn_of(
        (now, before): (&[LyricLine], &[LyricLine]),
        moved: f64,
        area: (f32, f32, f32, f32),
    ) -> Vec<Instance> {
        let frame = Board::default().frame_of(
            std::iter::empty(),
            &crate::gui::streak::Step::default(),
            &Music::NEUTRAL,
            2.0,
        );
        let picture = KaraokePicture {
            bar: 0.2,
            reach: 0.0,
            lines: now.to_vec(),
            count: None,
            cue: None,
            controls: None,
            next: None,
            before: before.to_vec(),
            moved,
            score: None,
            result: None,
        };
        let mut out = Vec::new();
        Stage::default().lines(&mut out, &picture, area, &frame);
        out
    }

    /// Through a handover, into a long pause and out of it, as the song
    /// starts (its heading) and its first line comes: the panel is one
    /// piece of felt every frame, as solid as the line most in its place
    /// (never more than its own), and no two lines that show lie over each
    /// other (the second line coming, not drawn, rises in as a new one:
    /// it never shows at once over the first as that moves up). The
    /// pause's note is never drawn; the heading's three rows are.
    #[test]
    fn the_panel_is_one_piece_and_its_lines_never_overlap() {
        let pause = vec![
            line("the line 7", LineKind::Previous, 1.0, 7),
            info("♪", LineKind::Pause),
            line("next 8", LineKind::Next, 0.0, 8),
            line("then 9", LineKind::Next, 0.0, 9),
        ];
        let first = vec![
            line("the first line", LineKind::Current, 0.0, 0),
            line("the second", LineKind::Next, 0.0, 1),
        ];
        let warned = heading(info(crate::core::karaoke::HEARD_WARNING, LineKind::Warning));
        let preparing = heading(info("⠋ Being prepared: the stems", LineKind::Note));
        let changes = [
            (around(9), around(8)),
            (pause.clone(), around(7)),
            (around(8), pause.clone()),
            (first.clone(), warned.clone()),
            (first, preparing.clone()),
            (warned.clone(), Vec::new()),
        ];
        for area in [(0.0, 0.0, 1600.0, 900.0), (0.0, 0.0, 640.0, 800.0)] {
            for (now, before) in &changes {
                for step in 0..=10 {
                    let moved = f64::from(step) / 10.0;
                    let out = drawn_of((now, before), moved, area);
                    let what = format!("{:?} at {moved}", now[1].text);
                    let felt: Vec<&Instance> = out.iter().filter(|i| i.is(Shape::Felt)).collect();
                    // One piece while any line shows (none before a line
                    // has faded in at all).
                    let any = out.iter().any(|i| i.is(Shape::Text));
                    assert_eq!(felt.len(), usize::from(any), "{what}");
                    if let Some(f) = felt.first() {
                        assert!(f.color[3] <= 0.84 + 1e-4, "{what}: {f:?}");
                    }
                    let shown: Vec<&Instance> = (out.iter())
                        .filter(|i| i.is(Shape::Text) && i.color[3] > 0.2)
                        .collect();
                    for (k, a) in shown.iter().enumerate() {
                        for b in &shown[k + 1..] {
                            let across = a.quad[0] < b.quad[2] && b.quad[0] < a.quad[2];
                            let tall = (a.quad[3] - a.quad[1]).min(b.quad[3] - b.quad[1]);
                            let down = a.quad[3].min(b.quad[3]) - a.quad[1].max(b.quad[1]);
                            assert!(!across || down < tall * 0.5, "{what}: {a:?} {b:?}");
                        }
                    }
                }
            }
            // Settled: the pause's note never, the felt full; the heading's
            // three rows, all on the felt, the warning in its colour.
            for (lines, runs) in [(&pause, 1), (&warned, 3), (&preparing, 3)] {
                let out = drawn_of((lines, &[]), 1.0, area);
                let texts: Vec<&Instance> = out.iter().filter(|i| i.is(Shape::Text)).collect();
                assert_eq!(texts.len(), runs, "{lines:?}");
                let felt = out.iter().find(|i| i.is(Shape::Felt)).expect("the felt");
                assert!((felt.color[3] - 0.84).abs() < 1e-4, "{felt:?}");
                let bottom = felt.shape[1] + felt.shape[3];
                let pad = crate::gui::big_text::COVER_PAD as f32 * 2.0;
                assert!(texts.iter().all(|t| t.quad[3] - pad <= bottom), "{texts:?}");
            }
            let out = drawn_of((&warned, &[]), 1.0, area);
            let [r, g, b] = crate::view::palette::WARN;
            let warn = Color::from_rgb8(r, g, b);
            assert!(out
                .iter()
                .any(|i| i.is(Shape::Text) && i.color[..3] == [warn.r, warn.g, warn.b]));
        }
    }

    /// The heading fading (the title's time running out): the felt fades
    /// with it; and a seek away while it shows lets it fade out quickly
    /// where it is, not vanish.
    #[test]
    fn the_heading_fades_out_with_its_felt() {
        let area = (0.0, 0.0, 1600.0, 900.0);
        let shown = heading(info("⠋ Being prepared: the stems", LineKind::Note));
        let mut fading = shown.clone();
        for l in &mut fading {
            l.alpha = 0.5;
        }
        let out = drawn_of((&fading, &[]), 1.0, area);
        let felt = out.iter().find(|i| i.is(Shape::Felt)).expect("the felt");
        assert!((felt.color[3] - 0.42).abs() < 1e-3, "{felt:?}");
        // A seek into the song while the heading shows: it fades away.
        let first = vec![line("the first line", LineKind::Current, 0.0, 0)];
        let out = drawn_of((&first, &shown), 0.1, area);
        let texts = (out.iter())
            .filter(|i| i.is(Shape::Text) && i.color[3] > 0.3)
            .count();
        assert!(texts >= 2, "{out:?}");
    }

    /// With the controls' bar up over the stage's bottom, in windows as
    /// small as Karaoke mode is used in: the heading (its third row too) is
    /// lifted clear of the bar (made smaller where there is not room),
    /// its felt as well, and its felt stays off the lane's glass.
    #[test]
    fn the_heading_keeps_clear_of_the_controls_bar() {
        let frame = Board::default().frame_of(
            std::iter::empty(),
            &crate::gui::streak::Step::default(),
            &Music::NEUTRAL,
            2.0,
        );
        let warned = heading(info(crate::core::karaoke::HEARD_WARNING, LineKind::Warning));
        let preparing = heading(info("⠋ Being prepared: the stems", LineKind::Note));
        for (w, h) in [(1024.0, 768.0), (800.0, 480.0), (1600.0, 900.0)] {
            let area = (0.0, 0.0, w, h);
            let bar = crate::gui::screens::karaoke::mode::bar_share(h);
            let bar_top = h * (1.0 - bar);
            let glass = crate::gui::stage::Lane::new(area, 0.0).glass(area).rect();
            for lines in [&warned, &preparing] {
                let picture = KaraokePicture {
                    bar,
                    reach: 0.0,
                    lines: lines.clone(),
                    count: None,
                    cue: None,
                    controls: Some(1.0),
                    next: None,
                    before: Vec::new(),
                    moved: 1.0,
                    score: None,
                    result: None,
                };
                let mut out = Vec::new();
                Stage::default().lines(&mut out, &picture, area, &frame);
                let pad = crate::gui::big_text::COVER_PAD as f32;
                let texts: Vec<&Instance> = out.iter().filter(|i| i.is(Shape::Text)).collect();
                assert_eq!(texts.len(), 3, "{w}x{h}");
                for t in &texts {
                    let (top, bottom) = (t.quad[1] + pad, t.quad[3] - pad);
                    assert!(
                        bottom <= bar_top,
                        "{w}x{h}: {t:?} under the bar at {bar_top}"
                    );
                    assert!(
                        top >= glass[3],
                        "{w}x{h}: {t:?} over the lane to {}",
                        glass[3]
                    );
                }
                let felt = out.iter().find(|i| i.is(Shape::Felt)).expect("the felt");
                let felt_bottom = felt.shape[1] + felt.shape[3];
                assert!(
                    felt_bottom <= bar_top + 1.0,
                    "{w}x{h}: {felt_bottom} {bar_top}"
                );
                let felt_top = felt.shape[1] - felt.shape[3];
                assert!(felt_top >= glass[3], "{w}x{h}: {felt_top} {glass:?}");
            }
        }
    }
}
