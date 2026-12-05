//! The diploma's verdict ([`Verdict`]), each looking as [`look`] says:
//! the grade written in under the stickers (the medal as a grade, in its
//! metal's colour; a kind line without one; else the verdict's own name),
//! its remark under it; and in the sheet's corner a wax seal on two felt
//! ribbons, its wax the verdict's colour ([`Look::wax`]): gold, silver or
//! bronze for a medal, red for a cheer, blue for a song not sung from its
//! start, a dull grey-lilac where nothing was scored ("Zzz…" slapped on at
//! a slant beside it). The seal is a blob of sealing wax pressed flat, an
//! edelweiss stamped into it (the stage's seal bit,
//! [`crate::gui::stage::shapes::bits::Outline::Seal`]), the same stamp
//! for every verdict so its colour carries the meaning. A medal's is
//! stamped down on its beat (falling from large for the last [`DROP`]
//! before it; the sheet shaking, a ring of dust going out, sparkles, coins
//! for Gold), its name on a felt band across its foot, rays turning out
//! from behind the sheet, catching the light now and then while the
//! screen twinkles; any other pops on. Until then its place is marked,
//! faintly, by a ring of stitches.

use iced::Color;

use super::super::palette::rgb_color;
use super::super::{disc, pill, rgba, Face, Rgb, Stage, GOLD, GOLD_TOP, WHITE};
use super::sewn::{self, Stitch};
use super::{burst, fade, land, sat, shape, sparkle, Pen, ResultShown, Room, Tint, Written, PRINT};
use crate::core::karaoke::result::{ease_out, verdict_words, Medal, Verdict, DROP, GRADE_WRITE};
use crate::gui::look;
use crate::gui::particles::Kind;
use crate::gui::stage::gpu::{Shape, StageFrame};
use crate::gui::stage::shapes::bits::{self, Outline};
use crate::gui::stage::shapes::made::{self, role};
use crate::gui::widgets::plate::Felt;
use crate::view::karaoke::DIPLOMA;

/// How long a seal falls, as the scene takes it.
const FALL: f32 = DROP as f32;
/// Where the seal goes (its middle, shares of the sheet's width and
/// height), and the grade and its remark (down the sheet).
const SEAL_AT: (f32, f32) = (0.865, 0.8);
const GRADE_Y: f32 = 0.765;
const REMARK_Y: f32 = 0.815;
/// The stitches of the ring marking the medal's place while it waits
/// (stitch and gap; the sheet's units).
const SLOT_STITCH: (f32, f32) = (0.7, 0.5);

/// The seal's wax, light and deep, by verdict (sRGB): gold, silver and
/// bronze for the medals; red for a cheer; blue for a song not sung from
/// its start; a dull grey-lilac where nothing was scored. The same in
/// every theme, each pair clearly apart (OKLab ΔE over 15 as pressed).
pub(super) const GOLD_WAX: (Rgb, Rgb) = ([1.0, 0.86, 0.36], [0.62, 0.36, 0.03]);
pub(super) const SILVER_WAX: (Rgb, Rgb) = ([0.92, 0.93, 0.96], [0.46, 0.49, 0.56]);
pub(super) const BRONZE_WAX: (Rgb, Rgb) = ([0.823, 0.58, 0.258], [0.329, 0.232, 0.103]);
pub(super) const RED_WAX: (Rgb, Rgb) = ([0.95, 0.24, 0.28], [0.52, 0.02, 0.1]);
pub(super) const BLUE_WAX: (Rgb, Rgb) = ([0.48, 0.64, 1.0], [0.1, 0.2, 0.56]);
pub(super) const SLEEPY_WAX: (Rgb, Rgb) = ([0.544, 0.468, 0.582], [0.218, 0.187, 0.233]);

/// The seal's half size, a share of its radius (its round of wax a little
/// less; its drips reach the rest), and how far it is turned (radians):
/// pressed by hand, not quite straight.
pub(super) const WAX_HALF: f32 = 1.12;
const WAX_TURN: f32 = -0.12;
/// Which lumps and drips the seal's wax has
/// ([`Outline::Seal`]'s `shape`).
const WAX_SHAPE: u8 = 5;

/// How a verdict looks on the diploma.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Look {
    /// The medal its seal is stamped down for, if it has one (none: the
    /// seal pops on).
    pub(super) medal: Option<Medal>,
    /// The seal's wax, light and deep.
    light: Rgb,
    deep: Rgb,
    /// How far the seal's ribbons are dulled towards its wax (0: the
    /// tint's own colours).
    ribbon_dull: f32,
    /// How strong the rays behind the sheet are (0: none).
    rays: f32,
    /// How hard the sheet shakes as the seal is stamped down, in its units.
    shake: f32,
    /// The grade's ink (none: the pen's) and its size, in units (its words
    /// the verdict's, [`Verdict::grade`]).
    ink: Option<Rgb>,
    grade_px: f32,
    /// The line under the song's title.
    pub(super) yodelled: &'static str,
    /// Words slapped on at a slant with the verdict: its words and its
    /// clay colour.
    slant: Option<(&'static str, Rgb)>,
}

impl Look {
    /// The seal's wax as it is pressed: its light and deep mixed.
    pub(super) fn wax(&self) -> Rgb {
        jodel_looks::math::mix3(self.light, self.deep, 0.35)
    }

    /// The seal's two ribbons, from the tint's two `colours`: dulled
    /// towards its wax as far as the look says.
    fn ribbons(&self, (a, b): (Rgb, Rgb)) -> (Rgb, Rgb) {
        let dull = |c: Rgb| jodel_looks::math::mix3(c, self.light, self.ribbon_dull);
        (dull(a), dull(b))
    }
}

/// How `verdict` looks: a medal's seal in its metal's wax, rays and
/// Latin; a cheer's seal in red wax; a calm blue one for a song not sung
/// from its start; a sleepy grey-lilac one, its ribbons dulled, "Zzz…"
/// slapped on beside it and the song yodelled very quietly, where nothing
/// was scored. The wax is the verdict's in every theme: its colour carries
/// the meaning.
pub(super) fn look(verdict: Verdict) -> Look {
    let medal = |m, (light, deep), (rays, shake), ink| Look {
        medal: Some(m),
        light,
        deep,
        ribbon_dull: 0.0,
        rays,
        shake,
        ink: Some(ink),
        grade_px: 6.0,
        yodelled: DIPLOMA.yodelled.0,
        slant: None,
    };
    let calm = |(light, deep)| Look {
        medal: None,
        light,
        deep,
        ribbon_dull: 0.0,
        rays: 0.0,
        shake: 0.0,
        ink: None,
        grade_px: 4.6,
        yodelled: DIPLOMA.yodelled.0,
        slant: None,
    };
    match verdict {
        Verdict::Medal(Medal::Gold) => medal(Medal::Gold, GOLD_WAX, (0.6, 1.1), [0.7, 0.42, 0.03]),
        Verdict::Medal(Medal::Silver) => {
            medal(Medal::Silver, SILVER_WAX, (0.45, 0.85), [0.36, 0.4, 0.52])
        }
        Verdict::Medal(Medal::Bronze) => {
            medal(Medal::Bronze, BRONZE_WAX, (0.35, 0.7), [0.55, 0.27, 0.1])
        }
        Verdict::Cheer => calm(RED_WAX),
        Verdict::Whole => calm(BLUE_WAX),
        Verdict::Silent => Look {
            yodelled: DIPLOMA.yodelled.1,
            slant: Some((DIPLOMA.asleep, [0.45, 0.4, 0.68])),
            ribbon_dull: 0.6,
            ..calm(SLEEPY_WAX)
        },
    }
}

/// The sheet's shake `hit` seconds after the verdict's beat (before it:
/// less than none), `s` its unit: a seal stamped down, the bigger the
/// medal the harder; a button none. In whole pixels: everything on the
/// sheet moves with it, its felt read from its bake as it was drawn
/// (`stage_gpu::bake`).
pub(super) fn shake(look: &Look, hit: Option<f32>, s: f32) -> (f32, f32) {
    let Some(a) = hit.filter(|a| (0.0..0.45).contains(a)) else {
        return (0.0, 0.0);
    };
    let k = look.shake * s * (-a * 10.0).exp();
    let (dx, dy) = (k * (a * 95.0).sin(), 0.6 * k * (a * 80.0).cos());
    (dx.round(), dy.round())
}

/// The rays turning out from behind the sheet once a medal is stamped
/// (`hit` seconds after its beat), `t` the reveal's time: light.
pub(super) fn rays(d: &mut StageFrame, room: &Room, hit: Option<f32>, t: f64) {
    let look = &room.look;
    let Some(hit) = hit.filter(|&h| h >= 0.0 && look.rays > 0.0) else {
        return;
    };
    let (_, _, sw, sh) = room.sheet;
    let c = room.at(0.5, 0.5);
    let reach = sw.max(sh) * 0.62;
    let mut rays = shape(Shape::Rays, c, reach * 1.6, [c.0, c.1, reach, 16.0]);
    rays.params[1] = t as f32 * 0.3;
    rays.color = rgba(look.light, look.rays * fade(Some(f64::from(hit)), 0.6));
    d.instances.push(rays);
}

impl Stage {
    /// The verdict, `hit` seconds after its beat (before it: less than
    /// none): the seal's place marked while it waits; then the grade
    /// written in, and a medal's seal stamped down or any other popping on
    /// (and its words slapped on at a slant, if it has any).
    pub(super) fn verdict(
        &mut self,
        d: &mut StageFrame,
        room: &Room,
        shown: &ResultShown,
        tint: &Tint,
        (hit, words): (Option<f32>, &Written),
    ) {
        let t = shown.t;
        let look = room.look;
        let radius = (8.5 * room.s).min(room.across(0.11));
        let c = room.at(SEAL_AT.0, SEAL_AT.1);
        // A seal shows from its fall.
        let shown_from = if look.medal.is_some() { -FALL } else { 0.0 };
        let waiting = hit.map_or(1.0, |h| 1.0 - sat((h - shown_from) / 0.12));
        self.slot(d, room, (c, radius), t, waiting);
        let Some(hit) = hit.filter(|&h| h >= shown_from) else {
            return;
        };
        self.grade(d, room, shown, hit);
        self.seal(d, room, shown, tint, (c, radius), hit);
        if let Some(slant) = look.slant.filter(|_| hit >= 0.0) {
            self.slanted(d, room, words, slant, (t, hit));
        }
    }

    /// The medal's place while it waits: a faint ring of stitches, "L.S."
    /// in it, `shows` of it.
    fn slot(
        &mut self,
        d: &mut StageFrame,
        room: &Room,
        (c, radius): ((f32, f32), f32),
        t: f64,
        shows: f32,
    ) {
        let shows = 0.3 * shows * fade(Some(t - 0.45), 0.6);
        if shows <= 0.0 {
            return;
        }
        let ink = rgba(room.inks.ink, shows);
        let ring = sewn::circle_path(c, radius * 0.8);
        let stitch = Stitch::of(room.s, room.unit, SLOT_STITCH);
        let thread = (rgba(room.inks.thread.0, shows), f32::INFINITY);
        sewn::running_round(&mut d.instances, &ring, stitch, thread);
        let px = (2.6 * room.s).round().max(9.0);
        let ls = (PRINT, DIPLOMA.seal);
        self.written(&mut d.instances, ls, (px, 1.0), (c, 0.5), ink, Pen::FLAT);
    }

    /// The grade written in from its beat (`hit` seconds ago) in its ink,
    /// the pen's nib at its front, its remark fading in under it.
    fn grade(&mut self, d: &mut StageFrame, room: &Room, shown: &ResultShown, hit: f32) {
        let r = &shown.shown.result;
        let (s, look) = (room.s, room.look);
        let (_, remark) = verdict_words(r);
        let grade = r.verdict().grade();
        let px = (look.grade_px * s).round().max(12.0);
        let (grade, px) = self.fitted(Face::NUMBER, grade, px, room.across(0.6));
        let share = sat(hit / GRADE_WRITE as f32);
        let c = room.at(0.5, GRADE_Y);
        let pen = rgba(look.ink.unwrap_or(room.inks.pen), 0.95);
        let text = (Face::NUMBER, &*grade);
        let w = self.written(
            &mut d.instances,
            text,
            (px, 1.0),
            (c, 0.5),
            pen,
            Pen::writing(share),
        );
        if (0.0..1.0).contains(&share) {
            let nib = (c.0 - w / 2.0 + w * share, c.1 + 0.3 * px);
            d.instances.push(disc(nib, 0.32 * s, pen, [0.0; 4], 0.0));
        }
        if look.medal == Some(Medal::Gold) {
            let lit = rgba(GOLD, 0.25 * fade(Some(f64::from(hit)), 0.4));
            d.lights.push(disc(c, 0.0, [0.0; 4], lit, px * 1.6));
        }
        let rp = (2.8 * s).round().max(9.0);
        let (remark, rp) = self.fitted(PRINT, remark, rp, room.across(0.6));
        let soft = rgba(room.inks.ink, 0.8 * fade(Some(f64::from(hit) - 0.45), 0.4));
        let at = room.at(0.5, REMARK_Y);
        let text = (PRINT, &*remark);
        self.written(
            &mut d.instances,
            text,
            (rp, 1.0),
            (at, 0.5),
            soft,
            Pen::FLAT,
        );
    }

    /// The seal at `c` (`radius` a medal's size), `hit` seconds after its
    /// beat, on its felt ribbons, its wax catching the light as it lands
    /// and now and then after ([`glint`]), sparkles as it lands and
    /// twinkling round its rim. A medal's falls for the last [`FALL`]
    /// before its beat and is stamped down on it ([`arriving`]): a light
    /// round it, its name on a felt band across its foot, its dust, coins
    /// and stars, and the theme's trim over it; any other pops on, a
    /// little smaller.
    fn seal(
        &mut self,
        d: &mut StageFrame,
        room: &Room,
        shown: &ResultShown,
        tint: &Tint,
        (c, radius): ((f32, f32), f32),
        hit: f32,
    ) {
        let (t, look) = (shown.t, room.look);
        let light = look.light;
        let (scale, shows) = arriving(&look, hit);
        let r_now = radius * scale;
        ribbons(d, room, (c, r_now), look.ribbons(tint.ribbon), shows);
        let glint = glint(room, hit);
        let (glow, emit) = match look.medal {
            Some(_) => (rgb_color(light, 0.55), 0.06 + 0.3 * glint),
            None => (rgb_color(light, 0.3), 0.25 * glint),
        };
        wax(d, room, (c, r_now), (glow, emit), shows);
        if look.medal.is_some() {
            let lit = rgba(light, 0.2 * shows);
            d.lights.push(disc(c, 0.0, [0.0; 4], lit, r_now * 1.8));
            self.band(d, room, shown, tint, (c, radius), (scale, shows));
        }
        let stamp = t - f64::from(hit);
        let spread = radius * if look.medal.is_some() { 0.7 } else { CALM };
        d.sprays
            .push(burst(c, stamp, spread, (301, light), Kind::Scored));
        if let Some(m) = look.medal {
            stamped(d, room, (c, radius), m, (stamp, hit));
        }
        twinkle(d, room, (c, r_now), (t, hit));
        if look.medal.is_some() {
            super::trim::on_seal(d, room, (c, r_now), shows);
        }
    }

    /// A medal's name on a felt band across its seal's foot at `c`
    /// (`radius` its size, drawn at `scale`, `shows` of it), over the
    /// ribbons, clear of the stamp's edelweiss.
    fn band(
        &mut self,
        d: &mut StageFrame,
        room: &Room,
        shown: &ResultShown,
        tint: &Tint,
        (c, radius): ((f32, f32), f32),
        (scale, shows): (f32, f32),
    ) {
        let r_now = radius * scale;
        let band = (c.0, c.1 + BAND_DOWN * r_now);
        let half = (0.82 * r_now, 0.24 * r_now);
        let cloth = rgb_color(tint.ribbon.0.map(|k| k * 0.8), 1.0);
        let felt = Felt::new(
            made::rect(band, half, room.unit),
            half.1 * 0.5 / room.unit,
            cloth,
        )
        .height(0.7)
        .seed(role::BAND)
        .shade_in(Color::BLACK);
        sewn::put(&mut d.instances, room, &felt.piece().faded(shows));
        let (name, _) = verdict_words(&shown.shown.result);
        let px = (0.27 * radius).round().max(8.0);
        let (name, px) = self.fitted(Face::SHOUT, name, px, 0.82 * radius * 1.7);
        let white = rgba(WHITE, shows);
        let pen = Pen {
            shadow: 0.6,
            ..Pen::FLAT
        };
        let text = (Face::SHOUT, &*name);
        self.written(&mut d.instances, text, (px, scale), (band, 0.5), white, pen);
    }
}

/// How far down a medal's band is, its seal's radii: across its foot.
const BAND_DOWN: f32 = 0.92;
/// A calm seal's size (a cheer's, a song not sung from its start, a
/// sleepy one), a share of a medal's.
const CALM: f32 = 0.9;

/// How large the seal of `look` is `hit` seconds after its beat (a share
/// of a medal's size) and how much of it shows: a medal's falling from
/// large for the last [`FALL`] before it and stamped down on it, bouncing
/// a little; any other popping on, a little smaller.
fn arriving(look: &Look, hit: f32) -> (f32, f32) {
    if look.medal.is_none() {
        let (scale, shows) = land(Some(f64::from(hit)));
        return (CALM * scale, shows);
    }
    let scale = if hit < 0.0 {
        let falling = sat((hit + FALL) / FALL);
        2.2 - 1.2 * falling * falling
    } else {
        1.0 + 0.1 * (-hit * 10.0).exp() * (hit * 28.0).cos()
    };
    (scale, sat((hit + FALL) / 0.08))
}

/// How much light the seal catches `hit` seconds after its beat: a glint
/// passing over it as it lands, then every few seconds while the screen
/// twinkles.
fn glint(room: &Room, hit: f32) -> f32 {
    let at = match (hit < 1.0, room.calm > 0.5) {
        (true, _) => -1.6 + hit.max(0.0) * 3.2,
        (false, true) => -1.6 + ((hit + 1.0) % 3.4) * 2.4,
        (false, false) => 9.0,
    };
    sewn::glinting(at)
}

/// The seal's wax at `c` (`r` its radius as it is now) in the look's
/// colour, turned a little as pressed by hand, `glow` round it and giving
/// off `emit` of its light, `shows` of it: the stage's seal bit (an
/// edelweiss stamped into it) in satin clay, as sealing wax is.
fn wax(
    d: &mut StageFrame,
    room: &Room,
    (c, r): ((f32, f32), f32),
    (glow, emit): (Color, f32),
    shows: f32,
) {
    if r < 0.5 {
        return;
    }
    let fill = rgb_color(room.look.wax(), 1.0);
    let clay = made::clay_at(c, (r * WAX_HALF, r * WAX_HALF), fill, room.unit)
        .seed(role::MEDAL)
        .satin()
        .glow(glow)
        .emit(emit);
    let outline = Outline::Seal { shape: WAX_SHAPE };
    let piece = clay.piece().faded(shows);
    if piece.numbers().fill.a > 0.004 {
        d.instances
            .push(bits::bit(&piece, outline, WAX_TURN, room.unit));
    }
}

/// A few sparkles twinkling round `c` (`r` out), light, from `hit`
/// seconds after the verdict, while the screen twinkles.
fn twinkle(d: &mut StageFrame, room: &Room, (c, r): ((f32, f32), f32), (t, hit): (f64, f32)) {
    let after = fade(Some(f64::from(hit)), 0.3);
    for k in 0..3 {
        let turn = k as f32 * 2.1 + 0.6;
        let tw = 0.5 + 0.5 * (t as f32 * 3.0 + k as f32 * 1.7).sin();
        let at = (c.0 + turn.cos() * r * 0.95, c.1 + turn.sin() * r * 0.95);
        let shine = rgba(GOLD_TOP, tw * after * room.calm);
        d.lights.push(sparkle(at, r * 0.3 * tw, t as f32, shine));
    }
}

/// The seal's ribbons at `c` (it `r` across): two strips of felt hanging
/// from behind it, in `colours` (the tint's two), each stitched round in
/// a paler thread of its own colour.
fn ribbons(
    d: &mut StageFrame,
    room: &Room,
    (c, r): ((f32, f32), f32),
    colours: (Rgb, Rgb),
    shows: f32,
) {
    for (k, (side, col)) in [(-1.0f32, colours.0), (1.0, colours.1)]
        .into_iter()
        .enumerate()
    {
        let mid = (c.0 + side * 0.4 * r, c.1 + 0.96 * r);
        let half = (0.24 * r, 0.72 * r);
        let unit = room.unit;
        let fill = rgb_color(col, 1.0);
        let felt = Felt::new(made::rect(mid, half, unit), 0.16 * r / unit, fill)
            .height(0.8)
            .stitch(look::alpha(look::lit(fill, 0.5), 0.9))
            .inset((0.06 * r / unit).max(1.0))
            .seed(role::RIBBON)
            .salt(k as u32)
            .shade_in(Color::BLACK);
        sewn::put(&mut d.instances, room, &felt.piece().faded(shows));
    }
}

/// Medal `m`'s seal at `c` stamped down at `stamp` (the reveal's clock:
/// its beat), `hit` seconds ago: a ring of dust going out over the sheet;
/// coins for Gold, stars and notes for Gold and Silver.
fn stamped(
    d: &mut StageFrame,
    room: &Room,
    (c, radius): ((f32, f32), f32),
    m: Medal,
    (stamp, hit): (f64, f32),
) {
    if (0.0..0.55).contains(&hit) {
        let k = hit / 0.55;
        let ring = radius * (1.05 + 1.0 * ease_out(f64::from(k)) as f32);
        let line = rgba(room.inks.ink, 0.4 * (1.0 - k) * (1.0 - k));
        let width = radius * 0.05 * (1.0 - k) + 1.0;
        d.instances
            .push(pill(c, (ring, ring), [0.0; 4], line, 0.0, width, 0.0));
    }
    if m == Medal::Gold {
        let coins = burst(
            c,
            stamp,
            2.2 * room.u,
            (307, [1.0, 0.8, 0.3]),
            Kind::Jackpot,
        );
        d.light_sprays.push(coins);
    }
    if matches!(m, Medal::Gold | Medal::Silver) {
        let top = (c.0, c.1 - radius);
        d.sprays
            .push(burst(top, stamp, radius * 0.5, (311, WHITE), Kind::StepUp));
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{frame_at, of_role, result};
    use super::*;
    use crate::core::karaoke::result::Beat;
    use crate::core::karaoke::result::SongResult;

    const GOLD_BEAT: Beat = Beat::Verdict(Verdict::Medal(Medal::Gold));

    /// The seal falls in large before its beat and is stamped down on it
    /// at its size, the sheet shaking only from then, and not for a star.
    #[test]
    fn the_seal_is_stamped_down_on_its_beat() {
        let r = result(Some(Medal::Gold), true, None);
        let reveal = crate::core::karaoke::result::Reveal::of(&r);
        let at = reveal.when(GOLD_BEAT).unwrap();
        let radius = |t: f64| of_role(&frame_at(&r, t), role::MEDAL).map(|i| i.shape[2]);
        assert_eq!(radius(at - DROP - 0.05), None);
        let falling = radius(at - DROP * 0.8).unwrap();
        let (stamped, landed) = (radius(at).unwrap(), radius(at + 2.0).unwrap());
        assert!(falling > landed * 1.5, "{falling} {landed}");
        assert!(
            (stamped - landed).abs() < landed * 0.11 && landed > 40.0,
            "{landed}"
        );
        let gold = look(Verdict::Medal(Medal::Gold));
        assert_eq!(shake(&gold, Some(-0.1), 9.0), (0.0, 0.0));
        let (dx, dy) = shake(&gold, Some(0.02), 9.0);
        assert!(dx.abs() + dy.abs() > 0.5);
        assert_eq!((dx.fract(), dy.fract()), (0.0, 0.0), "whole pixels");
        assert_eq!(shake(&gold, Some(3.0), 9.0), (0.0, 0.0));
        for v in [Verdict::Cheer, Verdict::Whole, Verdict::Silent] {
            assert_eq!(shake(&look(v), Some(0.02), 9.0), (0.0, 0.0));
        }
    }

    /// Each verdict's look: a medal's seal, rays and Latin; a calm seal
    /// for the rest; the song yodelled very quietly, a "Zzz" stamp and the
    /// verdict's own name where nothing was scored.
    #[test]
    fn each_verdict_looks_its_own() {
        let of = look;
        let gold = of(Verdict::Medal(Medal::Gold));
        assert_eq!(Verdict::Medal(Medal::Gold).grade(), "summa cum laude");
        assert!(gold.medal == Some(Medal::Gold) && gold.rays > 0.0 && gold.slant.is_none());
        assert_eq!(Verdict::Medal(Medal::Bronze).grade(), "cum laude");
        for v in [Verdict::Cheer, Verdict::Whole, Verdict::Silent] {
            let l = of(v);
            assert!(
                l.medal.is_none() && l.rays == 0.0 && l.shake == 0.0,
                "{v:?}"
            );
        }
        let silent = of(Verdict::Silent);
        assert_eq!(Verdict::Silent.grade(), "Silent night?");
        assert_eq!(silent.yodelled, DIPLOMA.yodelled.1);
        assert!(silent.yodelled.contains("quietly") && silent.slant.is_some());
        // Its ribbons dulled; the others' the tint's own.
        let tint = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert_ne!(silent.ribbons(tint), tint);
        assert_eq!(of(Verdict::Cheer).ribbons(tint), tint);
        assert_eq!(of(Verdict::Medal(Medal::Gold)).ribbons(tint), tint);
        assert_eq!(of(Verdict::Cheer).yodelled, DIPLOMA.yodelled.0);
    }

    /// Each verdict's seal is its own wax: gold, silver and bronze for the
    /// medals, red for a cheer, blue for a song not sung from its start, a
    /// dull grey-lilac where nothing was scored; no two alike.
    #[test]
    fn each_verdict_s_seal_is_its_wax() {
        let wax = |v| look(v).wax();
        let spread = |c: Rgb| {
            c.iter().fold(0.0f32, |a, &k| a.max(k)) - c.iter().fold(1.0f32, |a, &k| a.min(k))
        };
        let gold = wax(Verdict::Medal(Medal::Gold));
        assert!(
            gold[0] > gold[1] && gold[1] > 0.55 && gold[1] > 2.0 * gold[2],
            "{gold:?}"
        );
        let silver = wax(Verdict::Medal(Medal::Silver));
        assert!(spread(silver) < 0.12 && silver[1] > 0.7, "{silver:?}");
        let bronze = wax(Verdict::Medal(Medal::Bronze));
        assert!(
            bronze[0] > bronze[1] && bronze[1] > bronze[2] && bronze[1] < gold[1],
            "{bronze:?}"
        );
        let red = wax(Verdict::Cheer);
        assert!(red[0] > 0.6 && red[0] > 3.0 * red[1], "{red:?}");
        let blue = wax(Verdict::Whole);
        assert!(blue[2] > 0.7 && blue[2] > 1.5 * blue[0], "{blue:?}");
        let sleepy = wax(Verdict::Silent);
        assert!(
            sleepy[2] > sleepy[1] && sleepy[0] > sleepy[1] && spread(sleepy) < 0.15,
            "{sleepy:?}"
        );
    }

    /// In every shipped theme the six verdicts' seals are pressed in six
    /// waxes clearly apart (OKLab ΔE over 15 between any two, as the
    /// diploma draws them): the colour carries the meaning, no theme
    /// makes a medal look like a cheer.
    #[test]
    fn every_theme_keeps_the_verdicts_waxes_apart() {
        use super::super::tests::{picture, stage};
        use super::super::Place;
        use crate::dough::colour::{delta_e, srgb};
        let silent = SongResult {
            points: 0,
            hit: 0,
            words: 0,
            streak: 0,
            phrases: Vec::new(),
            ..result(None, false, None)
        };
        let all = [
            result(Some(Medal::Gold), true, None),
            result(Some(Medal::Silver), true, None),
            result(Some(Medal::Bronze), true, None),
            result(None, true, None),
            result(None, false, None),
            silent,
        ];
        let area = (0.0, 0.0, 1600.0, 900.0);
        for theme in crate::theme::THEMES.iter().copied() {
            let waxes: Vec<(Verdict, Rgb)> = (all.iter())
                .map(|r| {
                    let mut stage = stage();
                    let button = Place::of(&mut stage, area, 0.15, "Next");
                    let pic = picture(r, 1, 30.0);
                    let (f, _) = (stage.result(&pic, (&Tint::STAGE, theme), area, &button))
                        .expect("a diploma");
                    let seal = of_role(&f, role::MEDAL).expect("a seal");
                    (
                        r.verdict(),
                        srgb([seal.color[0], seal.color[1], seal.color[2]]),
                    )
                })
                .collect();
            for (i, (va, a)) in waxes.iter().enumerate() {
                for (vb, b) in &waxes[i + 1..] {
                    let apart = delta_e(*a, *b);
                    assert!(apart > 15.0, "{}: {va:?} {vb:?} {apart}", theme.name);
                }
            }
        }
    }

    /// Every verdict ends as a wax seal (the stage's seal bit, its role's
    /// hand) in its own wax, with no thread over it:
    /// no cross, nothing that reads as a close button.
    #[test]
    fn every_verdict_is_a_wax_seal_without_a_cross() {
        use super::super::tests::linear;
        let silent = SongResult {
            points: 0,
            hit: 0,
            words: 0,
            streak: 0,
            phrases: Vec::new(),
            ..result(None, false, None)
        };
        let all = [
            result(Some(Medal::Gold), true, None),
            result(Some(Medal::Bronze), true, None),
            result(None, true, None),
            result(None, false, None),
            silent,
        ];
        for r in all {
            let v = r.verdict();
            let reveal = crate::core::karaoke::result::Reveal::of(&r);
            let f = frame_at(&r, reveal.end() + 2.0);
            let seal = of_role(&f, role::MEDAL).expect("a seal");
            assert!(seal.is(Shape::ClayBit), "{v:?}");
            assert_eq!(bits::outline_code(seal), 4, "{v:?}: the seal outline");
            assert!(bits::is_satin(seal), "{v:?}: satin wax");
            assert_eq!(seal.color[..3], linear(look(v).wax()), "{v:?}");
            let [cx, cy, half, _] = seal.shape;
            let over = (f.instances.iter().chain(&f.top))
                .filter(|i| i.is(Shape::Segment))
                .filter(|i| {
                    let mid = (
                        (i.shape[0] + i.shape[2]) / 2.0,
                        (i.shape[1] + i.shape[3]) / 2.0,
                    );
                    (mid.0 - cx).hypot(mid.1 - cy) < half
                })
                .count();
            assert_eq!(over, 0, "{v:?}: thread over the seal");
        }
    }
}
