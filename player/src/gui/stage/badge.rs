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
use super::shapes::made::{self, Sewn, Stitching};
use super::{rgba, Lane, Stage, GOLD, WHITE};
use crate::core::singing::{multiplier, Singing};
use crate::gui::big_text::{Face, COVER_PAD};
use crate::gui::fx::{self, Text};
use crate::gui::look::{self, radius};
use crate::gui::widgets::plate::{inset, Clay};
use crate::tiers::Tier;
use iced::Color;

/// The widest streak the pill makes room for.
const WIDEST: u32 = 888;
/// What follows the streak's count under the name.
const IN_A_ROW: &str = " in a row";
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
/// How the patch is sewn round the name and the streak: the air a share
/// of their half height, its stitches close to its edge (so the short
/// patch keeps its room for the text).
const SEWN: Stitching = Stitching {
    air: 0.11,
    inset: inset::CLOSE,
};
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
/// the widest × (the top rung's), the widest the pill's text can be (the
/// longest name or [`WIDEST`]'s streak, the one over the other), at their sizes in
/// full, and how far their ink reaches ([`Ink`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Widths {
    p: f32,
    label: f32,
    pill: f32,
    ink: Ink,
}

/// How far the pill's text's ink reaches over and under the middle of its
/// capitals, shares of its size: the name's (the furthest of all the
/// tiers' names: Good's d over, Amazing's g under) and the streak's (any
/// figures, [`IN_A_ROW`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ink {
    name: (f32, f32),
    streak: (f32, f32),
}

/// Where the pill's text goes: its sizes (the name's, the streak's), the
/// right end of the pill, and how far its ink reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    named: f32,
    small: f32,
    right: f32,
    ink: Ink,
}

impl Place {
    /// How far the name's and the streak's middles are from the pill's,
    /// down, the one over the other (their capitals [`LEADING`] apart,
    /// their ink in the pill's middle), and half their ink's height.
    fn lines(&self) -> (f32, f32, f32) {
        let apart = (self.named + self.small) * CAP / 2.0 + self.small * LEADING;
        let top = -self.ink.name.0 * self.named;
        let bottom = apart + self.ink.streak.1 * self.small;
        let name = -(top + bottom) / 2.0;
        (name, name + apart, (bottom - top) / 2.0)
    }

    /// Half the name's ink's height either side of its middle, alone (no
    /// streak): the further of its reach over and under.
    fn alone(&self) -> f32 {
        self.ink.name.0.max(self.ink.name.1) * self.named
    }

    /// The furthest left its patch goes, the stage's left edge at `left`.
    fn edge(&self, left: f32) -> f32 {
        left + self.small * EDGE
    }

    /// The patch round text `wide` across and `tall` either side of its
    /// middle, at `scale` pixels a point: a pill as tall as the name over
    /// the streak whatever it holds ([`Sewn::pill`]).
    fn patch(&self, wide: f32, tall: f32, scale: f32) -> Sewn {
        Sewn::pill((wide / 2.0, tall), self.lines().2, &SEWN, scale)
    }

    /// The patch round the name over the streak, `wide` across.
    fn both_patch(&self, wide: f32, scale: f32) -> Sewn {
        self.patch(wide, self.lines().2, scale)
    }

    /// Half the patch's height at `scale` pixels a point, as it goes with
    /// the text's sizes: so much a share of these sizes (`per`, as large
    /// as the text) and so much whatever they are (`fixed`: its thread and
    /// inset, in points).
    fn patch_height(&self, scale: f32) -> (f32, f32) {
        let fixed = SEWN.height(0.0, scale);
        (SEWN.height(self.lines().2, scale) - fixed, fixed)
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
    let px = times_px(w.p);
    let (top, bottom) = lane.hud(area);
    let cy = (top + bottom) / 2.0;
    let scale = made::unit(area.3);
    let place = place(lane.head, area.0, w, (scale, px * HALF_TALL));
    let (named, small) = sizes(w.p);
    let wide = w.pill * (place.named / named).max(place.small / small);
    let patch = place.both_patch(wide, scale);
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

/// Half the clay disc's width round a × `label` across at its size `px`
/// (at rest).
fn disc_half(label: f32, px: f32) -> f32 {
    (label / 2.0 + px * DISC_SIDE).max(px * DISC)
}

/// The streak of `n` words hit in a row, as the badge writes it.
fn streak_text(n: u32) -> String {
    format!("{n}{IN_A_ROW}")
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
        ink: w.ink,
    };
    let beyond = full.both_patch(w.pill, scale).beyond(w.pill);
    let room = right - full.edge(left) - 2.0 * beyond;
    // Its height is `per` times the share of the full sizes, and `fixed`.
    let (per, fixed) = full.patch_height(scale);
    let k = (room / w.pill).min((high - fixed) / per).clamp(0.4, 1.0);
    let sized = |whole: fn(f32) -> f32| Place {
        named: whole(named * k).max(8.0),
        small: whole(small * k).max(7.0),
        ..full
    };
    // To the nearest pixel where its patch still fits, else down.
    let near = sized(f32::round);
    let (per, fixed) = near.patch_height(scale);
    if per + fixed <= high {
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
        let pill = name.max(self.measure(Face::NUMBER, &streak_text(WIDEST), small));
        let names: String = Tier::ALL.into_iter().map(|t| t.name()).collect();
        let ink = Ink {
            name: self.ink_reach(Face::SHOUT, &names, named),
            streak: self.ink_reach(Face::NUMBER, &format!("0123456789{IN_A_ROW}"), small),
        };
        let w = Widths {
            p,
            label,
            pill,
            ink,
        };
        self.badge_laid = Some(w);
        w
    }

    /// How far the ink of `chars` in `face` at `px` reaches over and under
    /// the middle of its capitals, shares of `px`.
    fn ink_reach(&mut self, face: Face, chars: &str, px: f32) -> (f32, f32) {
        let middle = self.cap_middle(face, px) - COVER_PAD as f32;
        let (top, bottom) = self.faces.get(face).ink_band(chars, px);
        ((middle - top) / px, (bottom - middle) / px)
    }

    /// The box the multiplier's badge over the playhead of `lane` in the
    /// window's `area` keeps to at its widest (left, top, right, bottom):
    /// what the effects round it keep clear (also for examples).
    pub fn badge_box(&mut self, lane: &Lane, area: (f32, f32, f32, f32)) -> [f32; 4] {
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
            // All of it the filled side: the side a treatment goes on.
            f32::INFINITY,
            (ink, ink),
        );
        if let (Some(n), Some(t)) = (number, fx::treatment(Text::Shout, effects)) {
            t.apply(n);
        }
        // The name over the streak, each in the middle of the pill (the
        // name alone in its middle without a streak, the pill as tall).
        let (named, small) = (place.named, place.small);
        let streak = (game && singing.tally.streak > 0).then(|| streak_text(singing.tally.streak));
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
        let felt = (patch.felt((mid, cy), look::alpha(ui.ground, 0.88), scale))
            .height(0.5)
            .stitch(rgb_color(effects.theme.color(tier), 0.75))
            .seed(made::role::NAME)
            .shade_in(Color::BLACK);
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

    /// Ink reaching as far as Fredoka's, about.
    const INK: Ink = Ink {
        name: (0.4, 0.58),
        streak: (0.36, 0.36),
    };

    /// Laid out in full where there is room, the pill's text ending before
    /// the widest ×, the name over the streak, no taller than the × and
    /// its lines apart; smaller where the band is low or the edge is near;
    /// never past it.
    #[test]
    fn the_pill_fits_before_the_times_and_inside_the_stage() {
        let w = Widths {
            p: 50.0,
            label: 80.0,
            pill: 140.0,
            ink: INK,
        };
        let high = times_px(w.p) * HALF_TALL;
        let wide = place(450.0, 0.0, &w, (1.0, high));
        assert_eq!((wide.named, wide.small), (29.0, 21.0));
        assert!(wide.right < 450.0 - 40.0);
        let (name, streak, _) = wide.lines();
        assert!(wide.both_patch(w.pill, 1.0).half.1 <= high);
        assert!(
            streak - name >= (wide.named + wide.small) * CAP / 2.0,
            "{name} {streak}"
        );
        // Its height as the solve has it.
        let (per, fixed) = wide.patch_height(1.0);
        assert!((per + fixed - wide.both_patch(w.pill, 1.0).half.1).abs() < 1e-3);
        // Where the band is low, smaller to keep inside it.
        let low = place(450.0, 0.0, &w, (1.0, high * 0.8));
        assert!(low.named < wide.named);
        assert!(low.both_patch(w.pill, 1.0).half.1 <= high * 0.8);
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

    /// The badge as the stage draws it: its patch's stitches keep clear of
    /// the text, with air, round the pill's ends too, at every rung (its
    /// name over its streaks, the shortest and the longest each reaches,
    /// and its name alone as the streak is lost), at every size the stage
    /// draws at ([`crate::gui::stage::SIZES`]). The patch stays inside
    /// the ×'s box, before the disc and inside the stage.
    #[test]
    fn the_stitches_keep_clear_of_the_text() {
        use crate::gui::stage::gpu::Shape;
        use crate::gui::stage::{Song, Tint};
        let picture = crate::gui::stage::picture(Vec::new(), Vec::new(), 1.0);
        let streaks = [8, 19, 20, 39, 40, 74, 75, 119, 120, 888];
        for (w, h) in crate::gui::stage::SIZES {
            let area = (0.0, 0.0, w, h);
            for (streak, alone) in streaks.into_iter().flat_map(|s| [(s, false), (s, true)]) {
                let mut stage = Stage::default();
                let mut singing = Singing::default();
                let draw = |stage: &mut Stage, singing: &Singing| {
                    let song = Song::new(singing, Vec::new(), None);
                    let step = (0.0, 1.0 / 60.0);
                    stage.scene((&song, true), &picture, area, step, &Tint::STAGE)
                };
                singing.tally.streak = streak;
                let mut frame = draw(&mut stage, &singing);
                if alone {
                    singing.tally.streak = 0;
                    frame = draw(&mut stage, &singing);
                }
                let frame = frame.expect("a stage");
                let name = made::role::NAME as f32;
                let felt = (frame.instances.iter().chain(&frame.top))
                    .find(|i| i.is(Shape::Felt) && i.params[3] == name)
                    .expect("the badge's patch");
                // The text as the badge lays it out round the patch's
                // middle.
                let lane = Lane::new(area, 0.0);
                let widths = stage.badge_widths(unit(&lane, area));
                let Spot { px, place, .. } = spot(&lane, area, &widths);
                let tier = crate::core::singing::rung(streak).unwrap();
                let nw = stage.measure(Face::SHOUT, tier.name(), place.named);
                let line = streak_text(streak);
                let (wide, tall) = if alone {
                    (nw, place.alone())
                } else {
                    let sw = stage.measure(Face::NUMBER, &line, place.small);
                    (nw.max(sw), place.lines().2)
                };
                let [cx, cy, hx, hy] = felt.shape;
                let text = [cx - wide / 2.0, cy - tall, cx + wide / 2.0, cy + tall];
                let clear = made::clear_of_stitches(felt, text);
                let what = format!("{w}x{h} {streak} {alone}");
                assert!(
                    clear >= 0.08 * tall,
                    "{what}: {clear} clear of the stitches"
                );
                // Inside the ×'s box, unless the text is as small as it goes.
                let least = place.named <= 8.0 || place.small <= 7.0;
                assert!(least || hy <= px * HALF_TALL + 1e-3, "{what}: {hy}");
                // Its edge before the disc, with air; inside the stage.
                let disc = lane.head - disc_half(widths.label, px);
                let ends = cx + hx + felt.uv[0];
                assert!(ends < disc, "{what}: {ends} into the disc at {disc}");
                assert!(cx - hx >= 0.0, "{what}: past the edge");
            }
        }
    }
}
