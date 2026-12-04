//! The diploma's sheet: cream felt unrolling from its top (a roll of it
//! lying across under its front), stitched round its edge in the theme's
//! thread and again inside it in a second thread (a double border); printed
//! on it as it shows, the heading (plain bold letters in a clay colour on
//! a soft shade, a clay button popping on either side of it), the lines
//! round the song's title (which lands on its beat, a sparkle off each
//! end), its entries' names and the rules to write on, sewn as running
//! stitches (a form waiting to be filled in), and under the signature's and
//! the date's rules what they are; at the end the examiner signs it, the
//! signature sewn in one running stitch, and writes the day.

use iced::Color;

use super::super::palette::rgb_color;
use super::super::{disc, rgba, Face, Rgb, Stage, GOLD_TOP};
use super::sewn::{self, Stitch};
use super::{burst, fade, land, sat, Pen, ResultShown, Room, Tint, Written, PRINT};
use crate::core::karaoke::result::signature::{signature_point, PEN};
use crate::core::karaoke::result::{signed, unrolled, Beat, Side, DATE_FROM, DATING};
use crate::gui::look::{self, radius};
use crate::gui::particles::Kind;
use crate::gui::stage::gpu::{Instance, StageFrame};
use crate::gui::stage::shapes::made::{self, role};
use crate::gui::widgets::plate::Felt;
use crate::theme::Theme;
use crate::view::karaoke::DIPLOMA;
use jodel_looks::math::mix3;

/// Where the entries' rules are down the sheet, and where they run across
/// (their names right of the first).
pub(super) const ENTRIES: [f32; 3] = [0.43, 0.505, 0.575];
pub(super) const LINE_FROM: f32 = 0.42;
pub(super) const LINE_TO: f32 = 0.8;
/// The most of the sheet's width the heading takes.
pub(super) const HEADING_WIDE: f32 = 0.62;
/// Where the signature and the date are written, down the sheet, and
/// across.
const SIGNED_Y: f32 = 0.87;
const SIGNATURE_X: f32 = 0.25;
const DATE_X: f32 = 0.56;
/// The heading's clay: a deep clay red, bold on the cream felt.
const HEADING: Rgb = [0.62, 0.27, 0.2];
/// The sheet's corners, how far in its edge's stitches run, and how far in
/// its inner border is sewn and how round its corners are (its units).
const CORNER: f32 = 4.4;
const EDGE_INSET: f32 = 1.5;
pub(super) const BORDER_IN: f32 = 3.6;
const BORDER_ROUND: f32 = 2.8;
/// The roll's radius at its start (its units).
const ROLL: f32 = 3.2;
/// The running stitches (stitch and gap, its units; the thread is the
/// felt's own, [`Stitch::of`]): the inner border's, the rules', the
/// signature's.
const BORDER_STITCH: (f32, f32) = (1.0, 0.7);
const RULE_STITCH: (f32, f32) = (1.2, 0.85);
const SIGNATURE_STITCH: (f32, f32) = (0.85, 0.5);
/// The sheet's felt: cream, in every theme (the menus' light felt as it
/// is made, #F1E2C2), warmed a little by the tint as the paper was.
pub(super) const CREAM: Rgb = [0.945, 0.886, 0.761];

/// The diploma's colours: its felt ([`CREAM`], warmed a little by the
/// tint), its printed ink, its heading's clay, the pen's
/// (what is written in), the gold ink (the points), and its two threads
/// (its edge's stitches and its rules; its inner border).
#[derive(Clone, Copy, Debug)]
pub(super) struct Inks {
    pub(super) felt: Rgb,
    pub(super) ink: Rgb,
    pub(super) heading: Rgb,
    pub(super) pen: Rgb,
    pub(super) gold: Rgb,
    pub(super) thread: (Rgb, Rgb),
}

/// One of the menus' colours as the stage's.
fn rgb(c: Color) -> Rgb {
    [c.r, c.g, c.b]
}

impl Inks {
    /// The inks in `tint` on the cream felt, its threads `theme`'s
    /// diploma's where it gives its own
    /// ([`crate::theme::Diploma::border`]), else its menus' panel felt's
    /// and accent's.
    pub(super) fn of(tint: &Tint, theme: &Theme) -> Inks {
        let deep = |c: Rgb, k: f32| c.map(|v| v * k);
        let ui = &theme.ui;
        Inks {
            felt: mix3(CREAM, tint.glow, 0.05),
            ink: tint.ink,
            heading: HEADING,
            pen: mix3(deep(tint.ribbon.1, 0.45), [0.08, 0.12, 0.42], 0.55),
            gold: [0.74, 0.44, 0.04],
            thread: (theme.diploma.border).unwrap_or((rgb(ui.panel), rgb(ui.accent))),
        }
    }
}

/// The heading's size in `room`: as large as the sheet's unit makes it,
/// smaller where it would take more than [`HEADING_WIDE`] of the sheet.
pub(super) fn heading_px(stage: &mut Stage, room: &Room) -> f32 {
    let px = (10.5 * room.s).round().max(16.0);
    let wide = stage.measure(Face::SHOUT, DIPLOMA.heading, px).max(1.0);
    (px * (room.across(HEADING_WIDE) / wide).min(1.0)).floor()
}

/// A rule to write on from `from` to `to` (pixels): a running stitch in
/// `thread`.
fn rule(d: &mut StageFrame, room: &Room, (from, to): ((f32, f32), (f32, f32)), thread: [f32; 4]) {
    let stitch = Stitch::of(room.s, room.unit, RULE_STITCH);
    sewn::running(&mut d.instances, &[from, to], stitch, thread);
}

impl Stage {
    /// The sheet unrolling (its first [`UNROLL`] seconds) and what is
    /// printed on it, each line once the front has passed it; the title
    /// landing on its beat.
    pub(super) fn sheet(&mut self, d: &mut StageFrame, room: &Room, shown: &ResultShown) {
        let t = shown.t;
        let (_, _, _, sh) = room.sheet;
        let s = room.s;
        let inks = room.inks;
        let open = unrolled(shown.shown.reveal.age(Beat::Paper, t).unwrap_or(0.0)) as f32;
        felt(d, room, open);
        // What shows of something printed `fy` down the sheet.
        let printed = |fy: f32| sat((open - fy) * sh / (3.0 * s));
        let ink = |a: f32| rgba(inks.ink, a);
        // The heading, a clay button popping on beside it: one word, whole
        // (smaller where the sheet is narrow, never cut short), plain bold
        // in its clay on a soft shade.
        let hp = heading_px(self, room);
        let at = room.at(0.5, 0.135);
        let head = rgba(inks.heading, printed(0.135));
        let text = (Face::SHOUT, DIPLOMA.heading);
        let hw = self.written(
            &mut d.instances,
            text,
            (hp, 1.0),
            (at, 0.5),
            head,
            Pen::SHADED,
        );
        let accent = room.theme.ui.accent;
        for (k, star) in [Side::Left, Side::Right].into_iter().enumerate() {
            let side = match star {
                Side::Left => -1.0f32,
                Side::Right => 1.0,
            };
            let age = shown.shown.reveal.age(Beat::Heading(star), t);
            let (scale, shows) = land(age);
            let c = (at.0 + side * (hw / 2.0 + hp * 0.55), at.1);
            let r = hp * 0.3 * scale;
            if r < 0.5 {
                continue;
            }
            let shine = sewn::glinting(-1.6 + fade(age, 0.7) * 3.4);
            let button = sewn::disc(room, c, r, rgb(accent), role::HEADING)
                .salt(k as u32)
                .glow(look::alpha(accent, 0.2))
                .emit(0.05 + 0.35 * shine);
            sewn::put(&mut d.instances, room, &button.piece().faded(shows));
        }
        // The lines round the title (the one under it as the verdict has
        // it: yodelled duly, or very quietly).
        let px = (3.0 * s).round().max(10.0);
        let width = room.across(0.84);
        for (text, fy) in [(DIPLOMA.certify, 0.225), (room.look.yodelled, 0.36)] {
            let (text, px) = self.fitted(PRINT, text, px, width);
            let a = 0.78 * printed(fy);
            let text = (PRINT, &*text);
            let at = (room.at(0.5, fy), 0.5);
            self.written(&mut d.instances, text, (px, 1.0), at, ink(a), Pen::FLAT);
        }
        self.title(d, room, shown);
        // The entries' names and rules.
        let lp = (3.1 * s).round().max(10.0);
        for (name, fy) in DIPLOMA.entries.into_iter().zip(ENTRIES) {
            let a = printed(fy);
            let at = (room.at(LINE_FROM - 0.025, fy), 1.0);
            self.written(
                &mut d.instances,
                (PRINT, name),
                (lp, 1.0),
                at,
                ink(0.82 * a),
                Pen::FLAT,
            );
            let base = fy + 2.0 * s / sh;
            let ends = (room.at(LINE_FROM, base), room.at(LINE_TO, base));
            rule(d, room, ends, rgba(inks.thread.0, 0.7 * a));
        }
        // Under the signature's rule and the date's, what they are.
        let cp = (2.1 * s).round().max(8.0);
        for (text, fx, wide) in [
            (DIPLOMA.signed.0, SIGNATURE_X, 0.13),
            (DIPLOMA.signed.1, DATE_X, 0.12),
        ] {
            let a = printed(SIGNED_Y + 0.05);
            let base = SIGNED_Y + 0.03;
            let ends = (room.at(fx - wide, base), room.at(fx + wide, base));
            rule(d, room, ends, rgba(inks.thread.0, 0.65 * a));
            let (text, cp) = self.fitted(PRINT, text, cp, room.across(wide * 2.0));
            let at = (room.at(fx, base + 2.4 * s / sh), 0.5);
            let text = (PRINT, &*text);
            self.written(
                &mut d.instances,
                text,
                (cp, 1.0),
                at,
                ink(0.7 * a),
                Pen::FLAT,
            );
        }
    }

    /// The song's title, landing on its beat (growing past its size and
    /// back), a sparkle off each end as it lands.
    fn title(&mut self, d: &mut StageFrame, room: &Room, shown: &ResultShown) {
        let (t, r) = (shown.t, &shown.shown.result);
        let Some(at) = shown.shown.reveal.when(Beat::Title).filter(|&at| t >= at) else {
            return;
        };
        let s = room.s;
        let px = (6.0 * s).round().max(14.0);
        let (title, px) = self.fitted(Face::LINE, &r.title, px, room.across(0.8));
        let (scale, shows) = land(Some(t - at));
        let c = room.at(0.5, 0.293);
        let ink = rgba(room.inks.ink, shows);
        let text = (Face::LINE, &*title);
        let tw = self.written(
            &mut d.instances,
            text,
            (px, scale),
            (c, 0.5),
            ink,
            Pen::FLAT,
        );
        for (k, side) in [-1.0f32, 1.0].into_iter().enumerate() {
            let end = (c.0 + side * (tw / 2.0 + px * 0.4), c.1);
            let seed = (11 + k as u32, GOLD_TOP);
            d.sprays
                .push(burst(end, at + 0.3, px * 0.45, seed, Kind::Scored));
        }
    }

    /// At the end, the examiner's signature sewn in one running stitch,
    /// as far as it is written, the needle at its front; then the day the
    /// result was first drawn on written beside it (`words`' date; none
    /// where the system has none).
    pub(super) fn signed(
        &mut self,
        d: &mut StageFrame,
        room: &Room,
        shown: &ResultShown,
        words: &Written,
    ) {
        let (t, reveal) = (shown.t, &shown.shown.reveal);
        let Some(a) = reveal.age(Beat::End, t).map(|a| a as f32) else {
            return;
        };
        let s = room.s;
        let pen = rgba(room.inks.pen, 0.92);
        let drawn = signed(f64::from(a)) as f32;
        let size = (12.0 * s).min(room.across(0.13));
        let c = room.at(SIGNATURE_X, SIGNED_Y - 0.004);
        // Through the signature's own points, as far as it is written (so
        // what is sewn stays put as the rest follows).
        let to = |(x, y): (f32, f32)| (c.0 + x * size, c.1 + y * size);
        let whole = (drawn * PEN as f32).floor() as u32;
        let mut path: Vec<(f32, f32)> = (0..=whole)
            .map(|i| to(signature_point(i as f32 / PEN as f32)))
            .collect();
        let nib = to(signature_point(drawn));
        path.push(nib);
        sewn::running(
            &mut d.instances,
            &path,
            Stitch::of(s, room.unit, SIGNATURE_STITCH),
            pen,
        );
        if drawn < 1.0 {
            // The needle, where it is.
            d.instances.push(disc(nib, 0.35 * s, pen, [0.0; 4], 0.0));
        }
        let Some(date) = &words.date else {
            return;
        };
        let px = (3.2 * s).round().max(10.0);
        let (date, px) = self.fitted(Face::NUMBER, date, px, room.across(0.28));
        let share = sat((a - DATE_FROM as f32) / DATING as f32);
        let at = (room.at(DATE_X, SIGNED_Y), 0.5);
        let text = (Face::NUMBER, &*date);
        self.written(
            &mut d.instances,
            text,
            (px, 1.0),
            at,
            pen,
            Pen::writing(share),
        );
    }
}

/// The sheet of cream felt `open` of the way unrolled (from its top): the
/// felt as far as it has come, floating over the picture, stitched round
/// its edge in the first thread and its inner border sewn in the second
/// ([`border`]); while it unrolls, the roll it comes off lying across its
/// front.
fn felt(d: &mut StageFrame, room: &Room, open: f32) {
    let (_, _, sw, sh) = room.sheet;
    let (s, unit) = (room.s, room.unit);
    let inks = room.inks;
    let (left, top) = room.at(0.0, 0.0);
    let down = sh * open;
    if down >= 1.0 {
        let c = (left + sw / 2.0, top + down / 2.0);
        let sheet = Felt::new(
            made::rect(c, (sw / 2.0, down / 2.0), unit),
            CORNER * s / unit,
            rgb_color(inks.felt, 1.0),
        )
        .floating(1.0)
        .stitch(rgb_color(inks.thread.0, 0.85))
        .inset(EDGE_INSET * s / unit)
        .seed(role::SHEET)
        .shade_in(Color::BLACK);
        sewn::put(&mut d.instances, room, &sheet.piece());
        border(&mut d.instances, room, open);
    }
    let r = roll(room.s, open);
    if r >= 1.0 {
        let c = (left + sw / 2.0, top + down);
        let fill = look::lit(rgb_color(inks.felt, 1.0), -0.06);
        let roll = Felt::new(
            made::rect(c, (sw / 2.0 + 0.6 * s, r), unit),
            radius::PILL,
            fill,
        )
        .height(1.0)
        .seed(role::ROLL)
        .shade_in(Color::BLACK);
        sewn::put(&mut d.instances, room, &roll.piece());
    }
}

/// The roll's radius in the sheet's unit `s` when it is `open` of the way
/// unrolled: none once it is open.
fn roll(s: f32, open: f32) -> f32 {
    ROLL * s * (1.0 - open).max(0.0).sqrt()
}

/// The sheet's inner border, `open` of the way unrolled: sewn round the
/// whole sheet in the second thread, each stitch where it is for good,
/// those the front has passed showing (none under the roll lying there).
fn border(out: &mut Vec<Instance>, room: &Room, open: f32) {
    let (_, _, sw, sh) = room.sheet;
    let s = room.s;
    let (left, top) = room.at(0.0, 0.0);
    let m = BORDER_IN * s;
    let inner = [left + m, top + m, left + sw - m, top + sh - m];
    let path = sewn::round_box_path(inner, BORDER_ROUND * s);
    let stitch = Stitch::of(s, room.unit, BORDER_STITCH);
    let front = top + sh * open - roll(s, open);
    sewn::running_round(out, &path, stitch, (rgba(room.inks.thread.1, 0.9), front));
}

#[cfg(test)]
mod tests {
    use super::super::seal;
    use super::super::tests::room_in;
    use super::*;
    use crate::core::karaoke::result::Verdict;

    /// Unrolled, the inner border is whole: as many stitches as round the
    /// whole path, uncut; half unrolled, fewer, none below the front.
    #[test]
    fn the_inner_border_is_whole_once_unrolled() {
        let look = seal::look(Verdict::Cheer, &Tint::STAGE);
        let room = room_in(&mut Stage::default(), (0.0, 0.0, 1600.0, 900.0), look);
        let (s, (left, top), (_, _, sw, sh)) = (room.s, room.at(0.0, 0.0), room.sheet);
        let m = BORDER_IN * s;
        let path = sewn::round_box_path(
            [left + m, top + m, left + sw - m, top + sh - m],
            BORDER_ROUND * s,
        );
        let mut uncut = Vec::new();
        let stitch = Stitch::of(s, room.unit, BORDER_STITCH);
        let thread = (rgba(room.inks.thread.1, 0.9), f32::INFINITY);
        sewn::running_round(&mut uncut, &path, stitch, thread);
        let (mut whole, mut half) = (Vec::new(), Vec::new());
        border(&mut whole, &room, 1.0);
        border(&mut half, &room, 0.5);
        assert!(!uncut.is_empty());
        assert_eq!(whole.len(), uncut.len());
        assert!(!half.is_empty() && half.len() < whole.len());
        let front = top + sh * 0.5 - roll(s, 0.5);
        assert!(half
            .iter()
            .all(|i| i.shape[1].max(i.shape[3]) <= front + 2.0));
    }
}
