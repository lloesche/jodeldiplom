//! The multiplier's badge over the playhead, in the HUD's band over the
//! lane ([`Lane::hud`], over the marquee bulbs: made smaller where the
//! band is lower than it): its × pressed into a disc of the accent's matte
//! clay (popping as it goes up a rung, glowing more up the rungs, in the
//! shouts' treatment, the rainbow while the singing shines), and before it
//! on a patch of dark felt of their own, stitched round in the tier's
//! colour (to read over the flames), the rung's name in its tier's colour
//! over the streak ("Amazing" over "82 in a row", then "×16"): narrow, so
//! it reads in a narrow or upright window too. Felt and clay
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
/// The pill's padding round its text, a share of the streak's size.
const PAD: f32 = 0.45;
/// The air between the name and the streak under it, a share of the
/// streak's size.
const LEADING: f32 = 0.4;
/// The clay disc's half height round the ×, a share of its size, and the
/// room either side of a wide × (×16), a share of its size.
const DISC: f32 = 0.7;
const DISC_SIDE: f32 = 0.3;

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
    /// down, the one over the other, and half the pill's height (its
    /// padding round them).
    fn lines(&self) -> (f32, f32, f32) {
        let (name, streak) = (self.named * CAP, self.small * CAP);
        let (half, pad) = (
            (name + self.small * LEADING + streak) / 2.0,
            self.small * PAD,
        );
        (name / 2.0 - half, half - streak / 2.0, half + pad)
    }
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
    let left = area.0;
    let px = times_px(w.p);
    let (top, bottom) = lane.hud(area);
    let cy = (top + bottom) / 2.0;
    let place = place(lane.head, left, w);
    let (named, small) = sizes(w.p);
    let wide = w.pill * (place.named / named).max(place.small / small);
    let pad = place.small * PAD;
    let half = (px * HALF_TALL).max(place.lines().2);
    Spot {
        px,
        cy,
        place,
        rect: [
            text_left(place.right, wide, pad, left) - pad,
            cy - half,
            lane.head + w.label / 2.0,
            cy + half,
        ],
    }
}

/// The full sizes of the name and the streak, at a unit `p`.
fn sizes(p: f32) -> (f32, f32) {
    (p * 0.575, p * 0.414)
}

/// The pill's text placed before the × at `head` (laid out by `w`), the
/// stage's left edge at `left`: in full where it fits, else smaller (to
/// 0.4 of it), in whole pixels.
fn place(head: f32, left: f32, w: &Widths) -> Place {
    let (named, small) = sizes(w.p);
    let right = head - w.label / 2.0 - w.p * 0.3;
    let room = right - left - small;
    let k = (room / w.pill).clamp(0.4, 1.0);
    Place {
        named: (named * k).round().max(8.0),
        small: (small * k).round().max(7.0),
        right,
    }
}

/// Where the pill's text `wide` across starts, padded `pad` either side:
/// just before `right`, never past the stage's `left` edge.
fn text_left(right: f32, wide: f32, pad: f32, left: f32) -> f32 {
    (right - pad - wide).max(left + 2.0 * pad)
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
        let half = ((tw / 2.0 + px * DISC_SIDE * pop).max(tall), tall);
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
        let pad = small * PAD;
        let nw = self.measure(Face::SHOUT, tier.name(), named);
        let sw = (streak.as_ref()).map_or(0.0, |s| self.measure(Face::NUMBER, s, small));
        let (name_dy, streak_dy, half) = place.lines();
        let name_dy = if streak.is_some() { name_dy } else { 0.0 };
        let wide = nw.max(sw);
        let mid = text_left(place.right, wide, pad, left) + wide / 2.0;
        let ink = rgba(effects.theme.color(tier), alpha);
        let patch = Felt::new(
            made::rect((mid, cy), (wide / 2.0 + pad, half), scale),
            radius::PILL,
            look::alpha(ui.ground, 0.88),
        )
        .height(0.5)
        .stitch(rgb_color(effects.theme.color(tier), 0.75))
        .seed(made::role::NAME)
        .shade_in(Color::BLACK);
        out.push(made::instance(&patch.piece().faded(alpha), scale));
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
        let wide = place(450.0, 0.0, &w);
        assert_eq!((wide.named, wide.small), (29.0, 21.0));
        assert!(wide.right < 450.0 - 40.0);
        let (name, streak, half) = wide.lines();
        assert!(half <= times_px(w.p) * HALF_TALL, "{half}");
        assert!(
            streak - name >= (wide.named + wide.small) * CAP / 2.0,
            "{name} {streak}"
        );
        let narrow = place(160.0, 0.0, &w);
        assert!(narrow.named < wide.named && narrow.small < wide.small);
        assert_eq!(narrow.right, wide.right - 290.0);
        // As wide as it may be, it ends before the × and starts in the
        // stage.
        let x = text_left(narrow.right, 60.0, 4.0, 0.0);
        assert!(x >= 8.0 && x + 60.0 <= narrow.right);
        // Wider than the room left: kept inside the stage.
        assert_eq!(text_left(100.0, 300.0, 4.0, 10.0), 18.0);
    }
}
