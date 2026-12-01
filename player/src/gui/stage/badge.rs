//! The multiplier's badge over the playhead, in the HUD's band over the
//! lane ([`Lane::hud`], over the marquee bulbs: made smaller where the
//! band is lower than it): its × pressed into a disc of the accent's matte
//! clay (popping as it goes up a rung, glowing more up the rungs, in the
//! shouts' treatment, the rainbow while the singing shines), and before it
//! on a patch of dark felt of their own, stitched round in the tier's
//! colour (to read over the flames), the rung's name in its tier's colour
//! over the streak ("Amazing" over "82 in a row", then "×16"): narrow, so
//! it reads in a narrow or upright window too. The patch is sized from
//! its text, its stitches' inset and their thread, so the stitches keep
//! clear of the text all round, round its ends too ([`Place::patch`]).
//! Felt and clay
//! ([`super::shapes::made`]), never both in one piece.
//! Right of it is the meter ([`Stage::meter_spot`]): the pill keeps left
//! of the ×, made smaller where the screen's edge is near, never past it.
//! It is laid out by the widest it can be (the top rung's ×, the longest
//! name, [`WIDEST`]), so nothing moves or changes size as the rung or the
//! streak does, and the box that holds it at its widest
//! ([`Stage::badge_box`]) is clear of the effects round it (over the
//! bulbs' light, the edges on fire keeping it clear, the word slammed down
//! landing in the lane under it). It is drawn over everything, the bursts
//! too, so it always reads.

use super::gpu::Instance;
use super::palette::{rgb_color, ui_rgba};
use super::shapes::made;
use super::{rgba, Lane, Stage, GOLD, WHITE};
use crate::core::singing::{multiplier, Singing};
use crate::gui::big_text::{Face, COVER_PAD};
use crate::gui::fx::{self, Text};
use crate::gui::look::{self, radius};
use crate::gui::widgets::plate::{Clay, Felt};
use crate::tiers::Tier;
use iced::Color;

/// The widest streak the pill makes room for.
const WIDEST: &str = "888 in a row";
/// How long the badge takes to come in or go, about (seconds).
const EASE: f32 = 0.12;
/// How tall a capital is, a share of its text's size.
const CAP: f32 = 0.72;
/// How much larger the badge is as it pops in (its pop falling away this
/// fast, a second).
const POP: f32 = 0.45;
const POP_FALL: f32 = 7.0;
/// The ×'s size, in the badge's units ([`times_px`]), and half its height
/// either side of its middle, a share of its size.
const TIMES_SCALE: f32 = 1.05;
const HALF_TALL: f32 = 0.62;
/// The air between the patch and the stage's left edge, a share of the
/// streak's size.
const EDGE: f32 = 0.45;
/// The air between the name and the streak under it, a share of the
/// streak's size.
const LEADING: f32 = 0.4;
/// How far the name's ink reaches over its capitals (Good's d) and under
/// its line (Amazing's g), a share of its size.
const RISE: f32 = 0.06;
const DROP: f32 = 0.22;
/// The patch's stitches' line, in from its edge (points: narrow, so the
/// short patch keeps its room for the text).
const INSET: f32 = 2.5;
/// How far the thread reaches either side of its line, in points: half
/// its width (the shader's 0.85) and the outline's wobble its line follows
/// (0.4 by up to 1.05); half a pixel more for its soft edge.
const THREAD: f32 = 1.3;
/// The air between the thread and the text, a share of the streak's size.
const AIR: f32 = 0.12;
/// The patch's corners, a share of its half height (1: a pill, its round
/// ends taking the room they need beside the text).
const CORNER: f32 = 1.0;
/// The clay disc's half height round the ×, a share of its size, and the
/// room either side of a wide × (×16), a share of its size.
const DISC: f32 = 0.7;
const DISC_SIDE: f32 = 0.3;
/// The air between the patch and the disc at its widest, in the badge's
/// units.
const GAP: f32 = 0.1;

/// The multiplier's badge as shown: the rung (the last reached, kept
/// while it fades), how much it shows, and how long since it went up
/// (the widths it is laid out by are the stage's, kept whatever is sung).
#[derive(Debug, Default)]
pub(super) struct Badge {
    rung: Option<Tier>,
    shown: f32,
    since: f32,
}

/// The badge as a frame shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Showing {
    /// The rung.
    tier: Tier,
    /// How much it shows, 0 to 1.
    alpha: f32,
    /// How much bigger the × is than at rest (popping as it goes up).
    pop: f32,
}

impl Badge {
    /// A frame `dt` on, the multiplier at `rung` (none: ×1): it eases in
    /// while there is one (popping when the rung changes), out while
    /// there is none (as the last rung); none once gone.
    fn step(&mut self, rung: Option<Tier>, dt: f32) -> Option<Showing> {
        if let Some(t) = rung {
            if self.rung != Some(t) {
                self.since = 0.0;
            }
            self.rung = Some(t);
        }
        let target = if rung.is_some() { 1.0 } else { 0.0 };
        self.shown += (target - self.shown) * (1.0 - (-dt / EASE).exp());
        self.since += dt;
        let tier = self.rung?;
        (self.shown > 0.01).then(|| Showing {
            tier,
            alpha: self.shown,
            pop: 1.0 + POP * (-self.since * POP_FALL).exp(),
        })
    }
}

/// What the badge is laid out by at a unit `p`, measured once a size:
/// the widest × (the top rung's) and the widest the pill's text can be
/// (the longest name or [`WIDEST`], the one over the other), at their
/// sizes in full.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Widths {
    p: f32,
    label: f32,
    pill: f32,
}

/// Where the pill's text goes: its sizes (the name's, the streak's) and
/// the right end of the pill's text.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    named: f32,
    small: f32,
    right: f32,
}

impl Place {
    /// How far the name's and the streak's middles are from the pill's,
    /// down, the one over the other (their ink in its middle, the name's
    /// rise over its capitals with it), and half their ink's height.
    fn lines(&self) -> (f32, f32, f32) {
        let (name, streak) = (self.named * CAP, self.small * CAP);
        let rise = self.named * RISE;
        let half = (rise + name + self.small * LEADING + streak) / 2.0;
        (rise + name / 2.0 - half, half - streak / 2.0, half)
    }

    /// The furthest left its patch goes, the stage's left edge at `left`.
    fn edge(&self, left: f32) -> f32 {
        left + self.small * EDGE
    }

    /// Half the name's ink's height either side of its middle, alone (no
    /// streak): its capitals and the drop under them.
    fn alone(&self) -> f32 {
        self.named * (CAP / 2.0 + DROP)
    }

    /// How far the thread's line keeps from the text, in pixels at
    /// `scale` a point: the thread's reach and the air.
    fn clear(&self, scale: f32) -> f32 {
        THREAD * scale + 0.5 + AIR * self.small
    }

    /// The patch round text `wide` across and `tall` either side of its
    /// middle, at `scale` pixels a point: as tall as the name over the
    /// streak whatever it holds, its thread's line [`Place::clear`] of the
    /// text all round, round its ends too.
    fn patch(&self, wide: f32, tall: f32, scale: f32) -> Patch {
        let (clear, inset) = (self.clear(scale), INSET * scale);
        let line = self.lines().2 + clear;
        let high = line + inset;
        let radius = CORNER * high;
        let across = sewn((wide / 2.0, tall), (line, (radius - inset).max(0.0)), clear);
        Patch {
            half: (across + inset, high),
            radius,
            inset,
        }
    }
}

/// The patch of felt under the name and the streak, in pixels: half its
/// size, its corners, and how far in from its edge its stitches run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Patch {
    half: (f32, f32),
    radius: f32,
    inset: f32,
}

impl Patch {
    /// How far it reaches past text `wide` across, either side.
    fn beyond(&self, wide: f32) -> f32 {
        self.half.0 - wide / 2.0
    }

    /// Its felt round `at`, stitched in `thread`, at `scale` pixels a
    /// point.
    fn felt(&self, at: (f32, f32), (fill, thread): (Color, Color), scale: f32) -> Felt {
        Felt::new(made::rect(at, self.half, scale), self.radius / scale, fill)
            .inset(self.inset / scale)
            .height(0.5)
            .stitch(thread)
            .seed(made::role::NAME)
            .shade_in(Color::BLACK)
    }
}

/// How far either side of its middle a line of stitches `line` high
/// either side, its corners `round`, reaches across to keep `clear` from
/// text `text` (half across, half high) in its middle: past the text's
/// corners where the corners' arcs come in.
fn sewn(text: (f32, f32), (line, round): (f32, f32), clear: f32) -> f32 {
    // The text's corner inside the line's arc, `clear` in from it.
    let (inner, dy) = (round - clear, text.1 - (line - round));
    if inner <= 0.0 || dy <= 0.0 {
        return text.0 + clear;
    }
    text.0 + round - (inner * inner - dy * dy).max(0.0).sqrt()
}

/// Where the badge stands over a lane: the ×'s size and its middle's
/// height, its pill's text ([`place`]), and the box that holds it all at
/// its widest (left, top, right, bottom: the widest pill and the widest ×
/// at rest).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Spot {
    px: f32,
    cy: f32,
    place: Place,
    rect: [f32; 4],
}

/// How tall the badge is at rest, in its units: its × (the tallest of
/// it: [`times_px`], [`HALF_TALL`] of that either side of its middle).
const TALL: f32 = TIMES_SCALE * (2.0 * HALF_TALL);

/// The ×'s size at a unit `p`.
fn times_px(p: f32) -> f32 {
    (p * TIMES_SCALE).floor()
}

/// The badge's unit over `lane` in the window's `area`: a pill's height,
/// smaller where the HUD's band ([`Lane::hud`]) is lower than the badge
/// would be at that.
fn unit(lane: &Lane, area: (f32, f32, f32, f32)) -> f32 {
    let (top, bottom) = lane.hud(area);
    lane.pill.min((bottom - top) / TALL).floor().max(1.0)
}

/// Where the badge stands over the playhead of `lane` in the window's
/// `area` (laid out by `w`, at its unit: [`unit`]), in the middle of the
/// HUD's band ([`Spot`]).
fn spot(lane: &Lane, area: (f32, f32, f32, f32), w: &Widths) -> Spot {
    let px = times_px(w.p);
    let (top, bottom) = lane.hud(area);
    let cy = (top + bottom) / 2.0;
    let scale = made::unit(area.3);
    let place = place(lane.head, area.0, w, (scale, px * HALF_TALL));
    let (wide, patch) = widest(&place, w, scale);
    let beyond = patch.beyond(wide);
    let half = (px * HALF_TALL).max(patch.half.1);
    Spot {
        px,
        cy,
        place,
        rect: [
            text_left(place.right, wide, beyond, place.edge(area.0)) - beyond,
            cy - half,
            lane.head + w.label / 2.0,
            cy + half,
        ],
    }
}

/// The widest the pill's text can be placed as `place` (laid out by `w`)
/// and the patch round it, at `scale` pixels a point.
fn widest(place: &Place, w: &Widths, scale: f32) -> (f32, Patch) {
    let (named, small) = sizes(w.p);
    let wide = w.pill * (place.named / named).max(place.small / small);
    (wide, place.patch(wide, place.lines().2, scale))
}

/// Half the clay disc's width round a × `label` across at its size `px`
/// (at rest).
fn disc_half(label: f32, px: f32) -> f32 {
    (label / 2.0 + px * DISC_SIDE).max(px * DISC)
}

/// The full sizes of the name and the streak, at a unit `p`.
fn sizes(p: f32) -> (f32, f32) {
    (p * 0.575, p * 0.414)
}

/// The pill's text placed before the × at `head` (laid out by `w`), the
/// stage's left edge at `left`, at `scale` pixels a point: in full where
/// its patch fits (across, and no more than `high` either side of its
/// middle), else smaller (to 0.4 of it), in whole pixels.
fn place(head: f32, left: f32, w: &Widths, (scale, high): (f32, f32)) -> Place {
    let (named, small) = sizes(w.p);
    let right = head - disc_half(w.label, times_px(w.p)) - w.p * GAP;
    let full = Place {
        named,
        small,
        right,
    };
    let patch = full.patch(w.pill, full.lines().2, scale);
    let room = right - full.edge(left) - 2.0 * patch.beyond(w.pill);
    // The patch's height is the text's and its air (as large as the
    // text), its thread and its inset (in points, whatever its size).
    let fixed = THREAD * scale + 0.5 + INSET * scale;
    let tall = (high - fixed) / (patch.half.1 - fixed);
    let k = (room / w.pill).min(tall).clamp(0.4, 1.0);
    let sized = |whole: fn(f32) -> f32| Place {
        named: whole(named * k).max(8.0),
        small: whole(small * k).max(7.0),
        right,
    };
    // To the nearest pixel where its patch still fits, else down.
    let near = sized(f32::round);
    if near.patch(w.pill, near.lines().2, scale).half.1 <= high {
        near
    } else {
        sized(f32::floor)
    }
}

/// Where the pill's text `wide` across starts, its patch reaching
/// `beyond` it either side: its patch ending at `right`, never past
/// `edge` (the furthest left it goes).
fn text_left(right: f32, wide: f32, beyond: f32, edge: f32) -> f32 {
    (right - beyond - wide).max(edge + beyond)
}

impl Stage {
    /// The widths the badge is laid out by at `p` ([`Widths`]), measured
    /// once a size.
    fn badge_widths(&mut self, p: f32) -> Widths {
        if let Some(w) = self.badge_laid.filter(|w| w.p == p) {
            return w;
        }
        let (named, small) = sizes(p);
        let top = format!("×{}", multiplier(u32::MAX));
        let label = self.measure(Face::SHOUT, &top, times_px(p));
        let name = (Tier::ALL.into_iter())
            .map(|t| self.measure(Face::SHOUT, t.name(), named))
            .fold(0.0, f32::max);
        let pill = name.max(self.measure(Face::NUMBER, WIDEST, small));
        let w = Widths { p, label, pill };
        self.badge_laid = Some(w);
        w
    }

    /// The box the multiplier's badge over the playhead of `lane` in the
    /// window's `area` keeps to at its widest (left, top, right, bottom):
    /// what the effects round it keep clear.
    pub(super) fn badge_box(&mut self, lane: &Lane, area: (f32, f32, f32, f32)) -> [f32; 4] {
        let widths = self.badge_widths(unit(lane, area));
        spot(lane, area, &widths).rect
    }

    /// The multiplier over the playhead of `lane` in the window's `area`,
    /// `dt` the frame's step: its ×, the rung's name and the streak of
    /// `singing` (with the game on, `game`) into `out`, to go over
    /// everything.
    pub(super) fn draw_badge(
        &mut self,
        out: &mut Vec<Instance>,
        (singing, game): (&Singing, bool),
        (lane, area): (&Lane, (f32, f32, f32, f32)),
        dt: f32,
        effects: &fx::Frame,
    ) {
        let rung = if game { singing.rung() } else { None };
        let Some(Showing { tier, alpha, pop }) = self.run.badge.step(rung, dt) else {
            return;
        };
        let left = area.0;
        let p = unit(lane, area);
        let widths = self.badge_widths(p);
        let Spot { px, cy, place, .. } = spot(lane, area, &widths);
        let label = format!("×{}", tier.multiplier());
        let tw = self.measure(Face::SHOUT, &label, px) * pop;
        // Its disc of clay, glowing more up the rungs; the × pressed in.
        let ui = &effects.theme.ui;
        let up = (tier.index() + 1) as f32 / Tier::COUNT as f32;
        let scale = made::unit(area.3);
        let tall = px * DISC * pop;
        let half = (disc_half(tw, px * pop), tall);
        let disc = Clay::new(
            made::rect((lane.head, cy), half, scale),
            radius::PILL,
            ui.accent,
        )
        .glow(rgb_color(GOLD, 0.25 + 0.45 * up))
        .seed(made::role::BADGE)
        .shade_in(Color::BLACK);
        out.push(made::instance(&disc.piece().faded(alpha), scale));
        let ink = ui_rgba(ui.accent_ink, 0.92 * alpha);
        let at = (lane.head - tw / 2.0, cy - px * HALF_TALL * pop);
        let number = self.text(
            out,
            Face::SHOUT,
            &label,
            (px, pop),
            at,
            f32::NEG_INFINITY,
            (ink, ink),
        );
        if let (Some(n), Some(t)) = (number, fx::treatment(Text::Shout, effects)) {
            t.apply(n);
        }
        // The name over the streak, each in the middle of the pill (the
        // name alone in its middle without a streak, the pill as tall).
        let (named, small) = (place.named, place.small);
        let streak = (game && singing.tally.streak > 0)
            .then(|| format!("{} in a row", singing.tally.streak));
        let nw = self.measure(Face::SHOUT, tier.name(), named);
        let sw = (streak.as_ref()).map_or(0.0, |s| self.measure(Face::NUMBER, s, small));
        let (name_dy, streak_dy, both) = place.lines();
        let (name_dy, tall) = match streak {
            Some(_) => (name_dy, both),
            None => (0.0, place.alone()),
        };
        let wide = nw.max(sw);
        let patch = place.patch(wide, tall, scale);
        let mid = text_left(place.right, wide, patch.beyond(wide), place.edge(left)) + wide / 2.0;
        let ink = rgba(effects.theme.color(tier), alpha);
        let colors = (
            look::alpha(ui.ground, 0.88),
            rgb_color(effects.theme.color(tier), 0.75),
        );
        let felt = patch.felt((mid, cy), colors, scale);
        out.push(made::instance(&felt.piece().faded(alpha), scale));
        let ny = cy + name_dy - self.cap_middle(Face::SHOUT, named) + COVER_PAD as f32;
        self.text(
            out,
            Face::SHOUT,
            tier.name(),
            (named, 1.0),
            (mid - nw / 2.0, ny),
            f32::NEG_INFINITY,
            (ink, ink),
        );
        if let Some(streak) = streak {
            let white = rgba(WHITE, 0.8 * alpha);
            let ty = cy + streak_dy - self.cap_middle(Face::NUMBER, small) + COVER_PAD as f32;
            self.text(
                out,
                Face::NUMBER,
                &streak,
                (small, 1.0),
                (mid - sw / 2.0, ty),
                f32::NEG_INFINITY,
                (white, white),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// It comes in with a rung, popping; pops again a rung up; with none
    /// it fades as the rung it was, and is gone.
    #[test]
    fn the_badge_comes_pops_and_goes_with_the_rung() {
        let mut b = Badge::default();
        assert_eq!(b.step(None, 0.016), None);
        let (first, second) = (Tier::ALL[0], Tier::ALL[1]);
        let came = b.step(Some(first), 0.016).unwrap();
        assert_eq!(came.tier, first);
        assert!(came.alpha < 0.5 && came.pop > 1.4);
        for _ in 0..60 {
            b.step(Some(first), 0.016);
        }
        let held = b.step(Some(first), 0.016).unwrap();
        assert!(held.alpha > 0.99 && held.pop < 1.01);
        let up = b.step(Some(second), 0.016).unwrap();
        assert_eq!(up.tier, second);
        assert!(up.pop > 1.4, "popping a rung up");
        let fading = b.step(None, 0.05).unwrap();
        assert_eq!(fading.tier, second);
        assert!(fading.alpha < 1.0);
        let gone = (0..60).map(|_| b.step(None, 0.016)).last().unwrap();
        assert_eq!(gone, None);
    }

    /// Laid out in full where there is room, the pill's text ending before
    /// the widest ×, the name over the streak, no taller than the × and
    /// its lines apart; smaller where the edge is near; never past it.
    #[test]
    fn the_pill_fits_before_the_times_and_inside_the_stage() {
        let w = Widths {
            p: 50.0,
            label: 80.0,
            pill: 140.0,
        };
        let high = times_px(w.p) * HALF_TALL;
        let wide = place(450.0, 0.0, &w, (1.0, high));
        assert_eq!((wide.named, wide.small), (29.0, 21.0));
        assert!(wide.right < 450.0 - 40.0);
        let (name, streak, _) = wide.lines();
        let patch = wide.patch(w.pill, wide.lines().2, 1.0);
        assert!(patch.half.1 <= high, "{patch:?}");
        assert!(
            streak - name >= (wide.named + wide.small) * CAP / 2.0,
            "{name} {streak}"
        );
        // Where the band is low, smaller to keep inside it.
        let low = place(450.0, 0.0, &w, (1.0, high * 0.8));
        assert!(low.named < wide.named);
        assert!(low.patch(w.pill, low.lines().2, 1.0).half.1 <= high * 0.8);
        let narrow = place(160.0, 0.0, &w, (1.0, high));
        assert!(narrow.named < wide.named && narrow.small < wide.small);
        assert!((narrow.right - (wide.right - 290.0)).abs() < 1e-3);
        // As wide as it may be, it ends before the × and starts in the
        // stage.
        let x = text_left(narrow.right, 60.0, 4.0, 0.0);
        assert!(x >= 4.0 && x + 60.0 + 4.0 <= narrow.right + 1e-3);
        // Wider than the room left: kept inside the stage.
        assert_eq!(text_left(100.0, 300.0, 4.0, 10.0), 14.0);
    }

    /// The patch's stitches keep clear of the text, with air, round the
    /// pill's ends too: the longest name over the widest streak, and the
    /// longest name alone, at every size the stage draws at (a wide
    /// screen's, a laptop's, a small window's, an upright one's). The
    /// stitches' line is the shader's own (the felt's body, corners and
    /// inset as the piece has them); the patch stays inside the ×'s box,
    /// before the disc and inside the stage.
    #[test]
    fn the_stitches_keep_clear_of_the_text() {
        use crate::gui::widgets::plate::shape::round_box;
        let mut stage = Stage::default();
        let sizes = [
            (3024.0, 1964.0),
            (2560.0, 1440.0),
            (1920.0, 1080.0),
            (1280.0, 720.0),
            (800.0, 500.0),
            (700.0, 1100.0),
        ];
        for (w, h) in sizes {
            let area = (0.0, 0.0, w, h);
            let lane = Lane::new(area, 0.0);
            let widths = stage.badge_widths(unit(&lane, area));
            let Spot { px, place, .. } = spot(&lane, area, &widths);
            let scale = made::unit(h);
            let (wide, _) = widest(&place, &widths, scale);
            let name = (Tier::ALL.into_iter())
                .map(|t| stage.measure(Face::SHOUT, t.name(), place.named))
                .fold(0.0, f32::max);
            for (text, tall) in [(wide, place.lines().2), (name, place.alone())] {
                let patch = place.patch(text, tall, scale);
                let felt = patch.felt((0.0, 0.0), (Color::WHITE, Color::WHITE), scale);
                let n = felt.piece().numbers();
                let (inset, round) = (n.inset * scale, n.radius * scale);
                let line = [
                    (n.body.width / 2.0 * scale - inset).max(1.0),
                    (n.body.height / 2.0 * scale - inset).max(1.0),
                ];
                let reach = 0.85 * scale + n.wobble * 1.05 * scale + 0.5;
                let air = 0.1 * place.small;
                let corners = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 0.0)];
                for (sx, sy) in corners {
                    let at = [sx * text / 2.0, sy * tall];
                    let d = round_box(at, line, (round - inset).max(1.0));
                    assert!(
                        d <= -(reach + air),
                        "{w}x{h}: {text}x{tall} {at:?}: {d} from the stitches ({patch:?})"
                    );
                }
                // Inside the ×'s box, unless the text is as small as it goes.
                let least = place.named <= 8.0 || place.small <= 7.0;
                assert!(
                    least || patch.half.1 <= px * HALF_TALL + 1e-3,
                    "{w}x{h}: {patch:?}"
                );
                // Its edge before the disc, with air; inside the stage.
                let x = text_left(place.right, text, patch.beyond(text), place.edge(0.0));
                let disc = lane.head - disc_half(widths.label, px);
                let ends = x + text / 2.0 + patch.half.0 + n.wobble * scale;
                assert!(ends < disc, "{w}x{h}: {ends} into the disc at {disc}");
                assert!(x - patch.beyond(text) >= 0.0, "{w}x{h}: past the edge");
            }
        }
    }
}
