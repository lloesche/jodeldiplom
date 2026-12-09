//! The shine on the stage ([`super::Stage::shine`]): the meter at the top
//! (filling as the phrase is sung, its words hit, then springing to the
//! shine the phrase reached, its tier's name popping under it, in what the
//! shouts are in, unless an effect the phrase fired shouts it itself:
//! [`crate::gui::fx::Frame::shouts_verdict`]; "Saved!" pops there the same
//! way as a rescuing shot lands, the later of the two showing), in the
//! HUD's band over the
//! lane right of the multiplier's badge and left of the score's corner
//! (made smaller where they leave it less room: [`Stage::meter_spot`],
//! whose box the effects keep clear),
//! the tiers' effects round the lane and over the screen
//! (each row's glow round the lane and flames off its edges, the angels,
//! the jackpot from the meter as a phrase reaches the top: their slots,
//! [`crate::gui::fx::At`]), and the song's progress along the bottom: its
//! sung stretches, the part sung coloured phrase by phrase by the tier
//! each reached, a mark a phrase (its tier's size) popping as its tier is
//! decided (a little jackpot at the top), and the time left in a ring that
//! drains as the song goes, in the rainbow while the singing shines;
//! sinking away before the controls' bar fades in where it is (its seek
//! bar and times stand for it then), so the two never show at once. The
//! processor gives the GPU only where each is and when it changed
//! ([`super::shapes::glory`], [`crate::gui::fx`]).

use iced::Color;

use super::gpu::StageFrame;
use super::shade::Shade;
use super::shapes::glory::{meter_fill, position, MARKS};
use super::shapes::made;
use super::{rgba, Face, Lane, Stage, BREAK, PROGRESS};
use crate::core::shine::{Shone, Tier};
use crate::core::singing::{Cue, Singing};
use crate::gui::fx::{self, At, Frame, Text};
use crate::gui::shine::Glow;
use crate::gui::streak::Step;
use crate::gui::widgets::plate;
use crate::theme::Theme;

/// How long a tier's name shows under the meter, in seconds.
const VERDICT: f32 = 1.8;
/// How far a tier's name over the meter is tilted (radians, a little
/// up to the right).
const TILT: f32 = -0.07;
/// How far the progress sinks as the controls come up, a share of the
/// height.
const SINK: f32 = 0.03;
/// A phrase with no tier's colour: a cool grey.
const NONE: [f32; 3] = [0.55, 0.6, 0.7];
/// How many clay LEDs ring the time left.
const CLOCK_LEDS: usize = 24;

/// `c` (sRGB) as a colour `a` opaque.
fn colour(c: [f32; 3], a: f32) -> Color {
    Color::from_rgba(c[0], c[1], c[2], a)
}

/// The clay colour a shout in `tier`'s colour `c` is lettered in: a little
/// deeper and richer than the light, as clay is.
pub(super) fn shout_clay(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| (v * 0.92).powf(1.08))
}

/// A tier's colour in `theme` (sRGB; [`crate::theme::Theme::color`]);
/// none's a cool grey.
pub fn tier_color(theme: &Theme, tier: Option<Tier>) -> [f32; 3] {
    tier.map_or(NONE, |t| theme.color(t))
}

/// The meter between frames: where its fill springs from and to, and
/// since when (the singing's clock); the last phrase shown, and when;
/// whether an effect it fired shouts its verdict (none shown then). Where
/// it stands is the stage's, kept whatever is sung.
#[derive(Debug, Default)]
pub struct Meter {
    from: f32,
    to: f32,
    since: f32,
    shown: Option<(Shone, f32)>,
    shouted: bool,
}

/// Where the meter stands on a stage: its middle, half its groove's size,
/// the room round the groove (its felt strip), the box its strip keeps to
/// in the HUD's band (left, top, right, bottom: what the effects keep
/// clear), and its shout: where its middle is down and how large it is,
/// under the strip and over the lane's felt (over the bulbs' light: it is
/// drawn over everything, so nothing need keep clear of it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Spot {
    at: (f32, f32),
    half: (f32, f32),
    pad: f32,
    /// The strip's box.
    pub(super) rect: [f32; 4],
    shout: (f32, f32),
}

/// How much of the room round the groove its felt strip takes.
const STRIP: f32 = 0.8;

/// The room round the meter's capsule (its glow), in its half heights.
const PAD: f32 = 1.6;

/// The verdict a phrase at `tier` shows.
fn verdict(tier: Tier) -> String {
    format!("{}!", tier.name())
}

/// What a rescuing shot shows as it lands, as a tier's verdict is shown.
const SAVED: &str = "Saved!";

/// A word shown under the meter: a phrase's tier, or a word saved.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Said {
    Tier(Tier),
    Saved,
}

impl Said {
    /// Its letters.
    fn label(self) -> String {
        match self {
            Said::Tier(t) => verdict(t),
            Said::Saved => SAVED.to_owned(),
        }
    }

    /// The colour of its clay in `theme` (sRGB): a tier's own; a word
    /// saved, the shot's (the accent lightened).
    fn color(self, theme: &Theme) -> [f32; 3] {
        let c = match self {
            Said::Tier(t) => tier_color(theme, Some(t)),
            Said::Saved => {
                let c = crate::gui::style::mix(theme.ui.accent, Color::WHITE, 0.35);
                [c.r, c.g, c.b]
            }
        };
        shout_clay(c)
    }
}

impl Meter {
    /// The fill to spring to `to` at `clock`, from where it shows now.
    fn aim(&mut self, to: f32, clock: f32) {
        if (to - self.to).abs() > 1e-4 {
            self.from = meter_fill(self.from, self.to, self.since, clock);
            self.to = to;
            self.since = clock;
        }
    }
}

/// How the line being sung at `clock` (the singing's time) is going: its
/// words hit so far over all its words (a rough share of what it will
/// shine, for the meter while it is sung).
fn sung_so_far(singing: &Singing, clock: f64) -> Option<f32> {
    let line = singing.notes.lines.iter().position(|l| {
        l.notes.first().is_some_and(|n| n.start <= clock)
            && l.notes.last().is_some_and(|n| n.end >= clock)
    })?;
    let words = {
        let mut w: Vec<usize> = singing.notes.lines[line]
            .notes
            .iter()
            .map(|n| n.word)
            .collect();
        w.dedup();
        w.len().max(1)
    };
    let start = singing.notes.lines[line].notes.first()?.start;
    let hit = singing
        .happenings()
        .iter()
        .rev()
        .take_while(|m| m.at >= start)
        .filter(|m| match m.cue {
            Cue::Word { end, hit, .. } => hit && end >= start,
            Cue::Shot { to, .. } => to.0 == line,
            _ => false,
        })
        .count();
    Some(hit as f32 / words as f32)
}

/// What the shine needs of the stage: the area, the lane, the
/// pills' height, the song's time and the singing's clock, and how much
/// the progress has gone for the controls' bar (0 to 1,
/// [`crate::core::karaoke::controls::handover`]).
pub struct Where {
    pub area: (f32, f32, f32, f32),
    pub lane: Lane,
    pub now: f64,
    pub clock: f64,
    pub gone: f32,
}

impl Stage {
    /// Where the meter stands on a stage in the window's `area` over
    /// `lane` ([`Spot`]): across its middle (or, where the multiplier's
    /// badge and the score's corner leave too little room there, in the
    /// middle of what they leave), in the middle of the HUD's band
    /// ([`Lane::hud`]), its groove a third of the width long; its shout
    /// under its strip, over the lane's top, 7 % of the height, smaller
    /// where the room between the strip and the lane's felt is lower or
    /// the room between the badge and the score's corner narrower. Worked
    /// out once an area.
    pub(super) fn meter_spot(&mut self, area: (f32, f32, f32, f32), lane: &Lane) -> Spot {
        if let Some((_, spot)) = self.meter_placed.filter(|(a, _)| *a == area) {
            return spot;
        }
        let (x, _, w, h) = area;
        let (top, bottom) = lane.hud(area);
        let tall = bottom - top;
        let badge = self.badge_box(lane, area);
        let score = super::score::corner(area);
        let air = h * super::AIR;
        let hy = (h * 0.016).max(5.0).min(tall / (2.0 * (1.0 + PAD)));
        let pad = hy * PAD;
        // Across the middle where it has the room, else in the middle of
        // what the badge and the score's corner leave; half that room
        // across, short of them.
        let (from, to) = (badge[2] + air, score[0] - air);
        let want = (w * 0.17 + pad).min((to - from) / 2.0);
        let mx = if from + want <= to - want {
            (x + w * 0.5).clamp(from + want, to - want)
        } else {
            (from + to) / 2.0
        };
        let my = (top + bottom) / 2.0;
        let room = (mx - from).min(to - mx).max(1.0);
        let hx = (w * 0.17).min(room - pad).max(hy);
        // The shout: from the strip's foot down to the lane's felt, as wide
        // as the room across.
        let foot = my + hy + pad * STRIP;
        let below = (lane.glass(area).rect()[1] - foot).max(air);
        let mut px = (h * 0.07)
            .clamp(12.0, 140.0)
            .min(below / 1.1)
            .floor()
            .max(1.0);
        let mut wide = self.widest_shout(px);
        while wide / 2.0 > room && px > 1.0 {
            px = (px * 2.0 * room / wide).floor().min(px - 1.0).max(1.0);
            wide = self.widest_shout(px);
        }
        let cy = foot + px * 0.5;
        let (rx, ry) = (hx + pad, hy + pad);
        let spot = Spot {
            at: (mx, my),
            half: (hx, hy),
            pad,
            rect: [mx - rx, my - ry, mx + rx, my + ry],
            shout: (cy, px),
        };
        self.meter_placed = Some((area, spot));
        spot
    }

    /// How wide the widest of the words shown under the meter is at `px`
    /// (the tiers' verdicts, a word saved).
    fn widest_shout(&mut self, px: f32) -> f32 {
        (Tier::ALL.map(Said::Tier).into_iter())
            .chain([Said::Saved])
            .map(|s| self.measure(Face::SHOUT, &s.label(), px))
            .fold(0.0, f32::max)
    }

    /// What shows under the meter at `clock` (the singing's time), and
    /// since when: the last phrase's verdict (none where an effect it fired
    /// shouted it, or it reached no tier) or a word saved as its shot
    /// lands, whichever came later; for [`VERDICT`] from then.
    fn said(&self, singing: &Singing, clock: f32) -> Option<(Said, f32)> {
        let m = &self.run.meter;
        let phrase = (m.shown).map(|(p, t)| (t, p.tier.filter(|_| !m.shouted).map(Said::Tier)));
        let saved = (singing.rescues())
            .map(|(_, r)| r.lands() as f32)
            .filter(|&at| at <= clock)
            .max_by(f32::total_cmp)
            .map(|at| (at, Some(Said::Saved)));
        let (since, said) = [phrase, saved]
            .into_iter()
            .flatten()
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        (clock - since < VERDICT).then_some((said?, since))
    }

    /// The shine for `singing` (the game on: `game`) at `at`, its streak's
    /// `step` this frame and the `effects` as strong as it holds them, into
    /// `d`; the song `length` seconds long.
    pub(super) fn shine(
        &mut self,
        d: &mut StageFrame,
        (singing, game, length): (&Singing, bool, Option<f64>),
        at: &Where,
        (step, effects): (&Step, &Frame),
    ) {
        if game && singing.reference().is_some() {
            self.meter_and_verdict(d, singing, at, (step, effects));
        }
        // The effects' light round the lane (the rows' glow and flames),
        // then the flights come, each figure's layer decided
        // ([`crate::gui::fx::flight::Flights`]).
        let lane = Stage::lane_at(at.area, &at.lane);
        self.effects_at(&lane, effects, (&mut d.lights, &mut Vec::new()));
        let sky = At::Sky { area: at.area };
        let mut flights = Vec::new();
        self.effects_at(&sky, effects, (&mut Vec::new(), &mut flights));
        flights.into_iter().for_each(|s| self.run.flights.add(s));
        self.progress(d, (singing, length), at, (&step.glow, step.phrase), effects);
    }
    /// The meter, its fill, and the tier's name under it as a phrase is
    /// decided (the effects' bursts from it: a jackpot at the top tier).
    fn meter_and_verdict(
        &mut self,
        d: &mut StageFrame,
        singing: &Singing,
        at: &Where,
        (step, effects): (&Step, &Frame),
    ) {
        let clock = at.clock as f32;
        let Spot {
            at: (mx, my),
            half,
            pad,
            shout: (cy, px),
            ..
        } = self.meter_spot(at.area, &at.lane);
        if let Some(p) = step.phrase {
            self.run.meter.shown = Some((p, clock));
            self.run.meter.shouted = effects.shouts_verdict();
            // Within the tier reached (a shine past a bar with the pitch short
            // of the next's shows short of it).
            let next = p.tier.map_or(0, |t| t.index() + 1);
            let cap = MARKS.get(next).map_or(1.0, |m| m - 0.025);
            self.run.meter.aim(position(p.of_top()).min(cap), clock);
            let meter = At::Meter {
                at: (mx + half.0, my),
                size: half.1 * 2.2,
            };
            self.effects_at(&meter, effects, (&mut Vec::new(), &mut d.light_sprays));
        }
        let verdict_on = self
            .run
            .meter
            .shown
            .is_some_and(|(_, t)| clock - t < VERDICT);
        if !verdict_on {
            if let Some(live) = sung_so_far(singing, at.clock) {
                self.run.meter.aim(position(live), clock);
            }
        }
        // Over everything (the bursts falling through it, the light's bloom),
        // so it always reads: a strip of felt, a groove sunk into it, the
        // clay pressed into the groove as far as the fill, the tiers' marks
        // as clay LEDs lit as the fill passes them.
        let m = &self.run.meter;
        let fill = meter_fill(m.from, m.to, m.since, clock).clamp(0.0, 1.0);
        let theme = effects.theme;
        let ui = &theme.ui;
        let unit = made::unit(at.area.3);
        let strip = made::felt_at(
            (mx, my),
            (half.0 + pad * STRIP, half.1 + pad * STRIP),
            pad + half.1,
            ui.panel,
            unit,
        )
        .height(0.8)
        .stitch(ui.stitch)
        .seed(made::role::METER);
        d.top.push(made::instance(&strip.piece(), unit));
        let groove = made::felt_at((mx, my), half, half.1, ui.ground, unit)
            .height(-0.8)
            .seed(made::role::METER_GROOVE);
        d.top.push(made::instance(&groove.piece(), unit));
        let reached = MARKS
            .iter()
            .rposition(|&mk| fill + 1e-4 >= mk)
            .map(|i| Tier::ALL[i]);
        let inner = half.1 * 0.8;
        let long = (2.0 * half.0 * fill).max(2.0 * inner);
        if fill > 0.002 {
            let c = (mx - half.0 + long / 2.0, my);
            let clay = match reached {
                Some(t) => made::clay_at(c, (long / 2.0, inner), colour(theme.color(t), 1.0), unit)
                    .glow(colour(theme.color(t), 0.6))
                    .emit(0.3),
                None => made::clay_at(c, (long / 2.0, inner), ui.clay, unit),
            }
            .height(0.6)
            .seed(made::role::METER_FILL);
            d.top.push(made::instance(&clay.piece(), unit));
        }
        for (i, &mk) in MARKS.iter().enumerate() {
            let c = (mx - half.0 + 2.0 * half.0 * mk, my);
            let r = (half.1 * 0.42).max(1.5);
            let lit = if fill + 1e-4 >= mk { 1.0 } else { 0.0 };
            let led = plate::led_clay(
                made::rect(c, (r, r), unit),
                colour(theme.color(Tier::ALL[i]), 1.0),
                lit,
            )
            .seed(made::role::MARK + i as u32)
            .shade_in(Color::BLACK)
            .piece();
            d.top.push(made::instance(&led, unit));
        }
        // The tier's name (unless shouted) or a word saved, popping and
        // fading: plain bold letters in its clay colour, a soft shade under
        // them, tilted a little (lettering B).
        let Some((said, t)) = self.said(singing, clock) else {
            return;
        };
        let label = said.label();
        let tw = self.measure(Face::SHOUT, &label, px);
        // Under the meter's strip, over the lane's top ([`Spot::shout`]).
        let ty = cy - self.cap_middle(Face::SHOUT, px) + super::COVER_PAD as f32;
        let c = said.color(theme);
        let from = d.top.len();
        let at = ((mx - tw / 2.0, ty), f32::INFINITY);
        self.shade(
            &mut d.top,
            (Face::SHOUT, &label),
            (px, 1.0),
            at,
            (Shade::DROP, 1.0),
        );
        let letters = d.top.len();
        self.text(
            &mut d.top,
            Face::SHOUT,
            &label,
            (px, 1.0),
            (mx - tw / 2.0, ty),
            // All of it the filled side: the side a treatment goes on.
            f32::INFINITY,
            (rgba(c, 1.0), rgba(c, 1.0)),
        );
        // Each copy and the letters popping round their middle and fading
        // as the shader times them ([`super::shapes::glory::label_pop`]).
        for i in &mut d.top[from..] {
            i.shape = [mx, cy, t, VERDICT];
            i.params[2] = TILT;
        }
        // The letters (not their shade) in the shouts' lyric treatment
        // where the effects have one (the rainbow's), as before.
        if let (Some(text), Some(treat)) =
            (d.top.get_mut(letters), fx::treatment(Text::Shout, effects))
        {
            treat.apply(text);
        }
    }
    /// The song's progress along the bottom: a felt ribbon, stitched, a
    /// groove sunk along it, the song's sung stretches a little raised in
    /// it, each phrase decided pressed in as clay in its tier's colour,
    /// the thumb a bead of pale clay where the song is; the time left on a
    /// felt patch ringed by clay LEDs that drain as the song goes (in the
    /// tiers' colours round the ring while the singing shines); sunk and
    /// faded as far as it has gone for the controls (none once gone); the
    /// effects' bursts from a phrase the moment it is decided (a little
    /// jackpot at the top).
    fn progress(
        &mut self,
        d: &mut StageFrame,
        (singing, length): (&Singing, Option<f64>),
        at: &Where,
        (shine, fresh): (&Glow, Option<Shone>),
        effects: &Frame,
    ) {
        let Some(length) = length.filter(|_| at.gone < 1.0) else {
            return;
        };
        let (x, y, w, h) = at.area;
        let now = at.now;
        let theme = effects.theme;
        let ui = &theme.ui;
        let unit = made::unit(h);
        let shows = 1.0 - at.gone;
        // The ring at the right, inside the window however narrow (the bar
        // ends short of it).
        let px = (h * 0.024).round().clamp(10.0, 44.0);
        let (radius, thick) = (px * 1.75, (px * 0.22).max(2.5));
        let ring_x = (x + w * 0.905 + radius).min(x + w - radius - thick * 3.0);
        let bh = (h * 0.0045).max(2.5);
        // The ribbon, its felt round the groove, ends short of the time
        // left's patch.
        let (bx0, bx1) = (
            x + w * 0.06,
            (x + w * 0.88).min(ring_x - radius - thick * 1.6 - bh * 2.6 - w * 0.015),
        );
        let by = y + h * (PROGRESS + SINK * at.gone);
        let bx = |t: f64| bx0 + (bx1 - bx0) * (t / length).clamp(0.0, 1.0) as f32;
        let put = |d: &mut StageFrame, piece: plate::Piece| {
            d.instances.push(made::instance(&piece.faded(shows), unit));
        };
        let mid = ((bx0 + bx1) / 2.0, by);
        let half = ((bx1 - bx0) / 2.0, bh);
        let ribbon = made::felt_at(mid, (half.0 + bh * 2.6, bh * 3.4), bh * 3.4, ui.panel, unit)
            .height(0.7)
            .stitch(ui.stitch)
            .inset(plate::inset::CLOSE)
            .seed(made::role::RIBBON_STRIP);
        put(d, ribbon.piece());
        let groove = made::felt_at(mid, half, bh, ui.ground, unit)
            .height(-0.8)
            .seed(made::role::PROGRESS_GROOVE);
        put(d, groove.piece());
        let mut stretches: Vec<(f64, f64)> = Vec::new();
        for n in singing.notes.lines.iter().flat_map(|l| l.notes.iter()) {
            match stretches.last_mut() {
                Some(s) if n.start - s.1 < BREAK => s.1 = s.1.max(n.end),
                _ => stretches.push((n.start, n.end)),
            }
        }
        stretches.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (k, (a, b)) in stretches.iter().enumerate() {
            let (xa, xb) = (bx(*a), bx(*b));
            let stretch = made::felt_at(
                ((xa + xb) / 2.0, by),
                (((xb - xa) / 2.0).max(bh * 0.7), bh * 0.7),
                bh * 0.7,
                ui.raised,
                unit,
            )
            .height(-0.3)
            .seed(made::role::STRETCH)
            .salt(k as u32);
            put(d, stretch.piece());
        }
        let decided: Vec<(Shone, f64)> = singing
            .happenings()
            .iter()
            .filter_map(|m| match m.cue {
                Cue::Phrase(p) => Some((p, m.at)),
                _ => None,
            })
            .collect();
        for (l, line) in singing.notes.lines.iter().enumerate() {
            let (Some(first), Some(last)) = (line.notes.first(), line.notes.last()) else {
                continue;
            };
            let Some((p, _)) = decided.iter().find(|(p, _)| p.line == l) else {
                continue;
            };
            let (xa, xb) = (bx(first.start), bx(last.end));
            let tone = match p.tier {
                Some(t) => colour(theme.color(t), 1.0),
                None => colour(NONE, 1.0),
            };
            let phrase = made::clay_at(
                ((xa + xb) / 2.0, by),
                (((xb - xa) / 2.0 - bh * 0.3).max(bh * 0.8), bh * 0.8),
                tone,
                unit,
            )
            .height(0.5)
            .seed(made::role::PHRASE)
            .salt(l as u32);
            put(d, phrase.piece());
        }
        // The effects' bursts from a phrase the moment it is decided.
        if let Some(p) = fresh.filter(|_| at.gone < 0.5) {
            let mark = At::Mark {
                at: (bx(p.end), by),
                size: bh * 3.0,
                line: p.line as u32,
            };
            self.effects_at(&mark, effects, (&mut Vec::new(), &mut d.light_sprays));
        }
        // The thumb where the song is.
        let r = bh * 2.4;
        let thumb = made::clay_at((bx(now), by), (r, r), ui.thumb, unit).seed(made::role::THUMB);
        put(d, thumb.piece());
        // The time left: a felt patch ringed by LEDs draining.
        let left = (length - now.max(0.0)).max(0.0);
        let share = (left / length).clamp(0.0, 1.0) as f32;
        let rc = (ring_x, by);
        let patch = made::felt_at(
            rc,
            (radius + thick * 1.6, radius + thick * 1.6),
            radius * 2.0,
            ui.raised,
            unit,
        )
        .height(0.9)
        .stitch(ui.stitch)
        .inset(plate::inset::CLOSE)
        .seed(made::role::CLOCK);
        put(d, patch.piece());
        let shining = shine.level > 0.0;
        for i in 0..CLOCK_LEDS {
            let ang =
                i as f32 / CLOCK_LEDS as f32 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
            let c = (rc.0 + ang.cos() * radius, rc.1 + ang.sin() * radius);
            let lit = ((share * CLOCK_LEDS as f32) - i as f32).clamp(0.0, 1.0);
            let tone = if shining {
                colour(theme.color(Tier::ALL[i % Tier::COUNT]), 1.0)
            } else {
                ui.accent
            };
            let r = (thick * 0.62).max(1.2);
            let led = plate::led_clay(made::rect(c, (r, r), unit), tone, lit)
                .seed(made::role::CLOCK_LED + i as u32)
                .shade_in(Color::BLACK)
                .piece();
            put(d, led);
        }
        let secs = left.ceil() as u64;
        let label = format!("{}:{:02}", secs / 60, secs % 60);
        let tw = self.measure(Face::NUMBER, &label, px);
        let ty = rc.1 - self.cap_middle(Face::NUMBER, px) + super::COVER_PAD as f32;
        let ink = ui.ink;
        self.text(
            &mut d.instances,
            Face::NUMBER,
            &label,
            (px, 1.0),
            (rc.0 - tw / 2.0, ty),
            f32::NEG_INFINITY,
            (
                [ink.r, ink.g, ink.b, 0.95 * shows],
                [ink.r, ink.g, ink.b, 0.95 * shows],
            ),
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::karaoke::controls::handover;
    use crate::core::singing::Singing;
    use crate::gui::stage::gpu::{Instance, Shape, StageFrame};
    use crate::gui::stage::Song;
    use crate::view::karaoke::KaraokePicture;

    /// A song of two words a second each from 1 s, its singing ready.
    fn singing() -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        let word = |text: &str, s: f64| jodel_lyrics::Word {
            start: Some(s),
            end: Some(s + 1.0),
            confidence: 0.9,
            ..jodel_lyrics::Word::new(text)
        };
        let line = jodel_lyrics::Line {
            words: vec![word("la", 1.0), word("lo", 2.0)],
            ..jodel_lyrics::Line::default()
        };
        let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
            lines: vec![line],
            source: jodel_lyrics::Source::Unknown,
            timing: jodel_lyrics::Timing::default(),
        });
        let mut melody = jodel_rhythm::waveform::Melody {
            cents: vec![0; 400],
            sure: vec![0; 400],
        };
        for i in 100..300 {
            melody.cents[i] = 6000;
            melody.sure[i] = 255;
        }
        let mut singing = Singing::default();
        let notes = crate::core::singing::melodic(&melody);
        singing.prepare(std::path::Path::new("a"), &lyrics, &notes);
        (singing, lyrics)
    }

    /// The stage at 1.2 s into the song in a window `w` × `h` (24 rows),
    /// the controls faded in as far as `fade`: its shapes and those over
    /// everything.
    fn frame(song: &Song, size: (f32, f32), fade: Option<f64>) -> Vec<Instance> {
        let f = stage_frame(song, size, fade);
        f.instances.iter().chain(&f.top).copied().collect()
    }

    /// The stage at 1.2 s into the song in a window `w` × `h` (24 rows),
    /// the controls faded in as far as `fade`.
    fn stage_frame(song: &Song, (w, h): (f32, f32), fade: Option<f64>) -> StageFrame {
        let picture = KaraokePicture {
            bar: 5.0 / 24.0,
            reach: 0.0,
            lines: Vec::new(),
            count: None,
            cue: None,
            controls: fade,
            next: None,
            before: Vec::new(),
            moved: 1.0,
            score: None,
            result: None,
        };
        Stage::default().frame(song, &picture, (0.0, 0.0, w, h), 1.2, 1.0 / 60.0)
    }

    /// With no tier, nothing of the effects library shows: none of its
    /// shapes, no screen pass, no text in a treatment, none of its bursts.
    #[test]
    fn nothing_of_the_library_shows_at_no_tier() {
        use crate::gui::fx::{Fx, Treat};
        let (singing, lyrics) = singing();
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let f = stage_frame(&song, (800.0, 450.0), None);
        let mut all = f.instances.iter().chain(&f.top).chain(&f.lights);
        assert!(all.all(|i| Fx::of_kind(i.params[0]).is_none() && Treat::of(i).is_none()));
        assert!(f.screen.is_empty() && f.light_sprays.is_empty());
        assert!(f.instances.iter().any(|i| i.is(Shape::Text)));
    }

    /// The song's progress along the stage's bottom and the controls' bar
    /// never show at once: in the fade's first half the progress (its
    /// bar, marks and ring) sinks and fades, gone at its middle, when the
    /// bar has not begun to show; back as the bar goes. Nothing else on the
    /// stage moves for it (the lane and the lines stay where they are).
    #[test]
    fn the_progress_gives_way_to_the_controls_bar() {
        let (singing, lyrics) = singing();
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let (w, h) = (800.0, 450.0);
        let bar_top = h * 19.0 / 24.0;
        let in_bar = |i: &Instance| i.quad[3] > bar_top && i.color[3] > 0.0;
        let low = |i: &Instance| (i.quad[1] + i.quad[3]) / 2.0 > h * 0.85;
        let alone = frame(&song, (w, h), None);
        let hidden = frame(&song, (w, h), Some(0.0));
        assert!(alone.iter().any(in_bar), "the progress, low on the stage");
        assert_eq!(alone, hidden, "a bar that does not show changes nothing");
        // A quarter in: the progress half gone, the bar not yet there.
        let quarter = frame(&song, (w, h), Some(0.25));
        let alpha = |f: &[Instance]| f.iter().filter(|i| low(i)).map(|i| i.color[3]).sum::<f32>();
        assert!(alpha(&quarter) < alpha(&hidden) * 0.6 && alpha(&quarter) > 0.0);
        assert_eq!(handover(0.25).1, 0.0);
        // At the middle and after: the progress gone; only then the bar.
        for fade in [0.5, 0.75, 1.0] {
            let f = frame(&song, (w, h), Some(fade));
            assert!(!f.iter().any(in_bar), "{fade}: nothing where the bar is");
        }
        assert_eq!(handover(0.5), (1.0, 0.0));
        // The rest exactly as it was.
        let rest =
            |f: &[Instance]| -> Vec<Instance> { f.iter().filter(|i| !low(i)).copied().collect() };
        assert_eq!(rest(&frame(&song, (w, h), Some(1.0))), rest(&hidden));
    }

    /// A phrase whose row fires an effect that shouts its verdict itself
    /// (the word slam) shows no verdict under the meter: one at a time. A
    /// row that does not, its verdict.
    #[test]
    fn a_row_that_shouts_owns_the_verdict() {
        use crate::gui::fx::{Effects, Fx, Music, Use};
        static SLAM: [Use; 1] = [Use::of(Fx::Slam, 1.0)];
        let (singing, _) = singing();
        let slams = Effects {
            on_phrase: &SLAM,
            ..Effects::NONE
        };
        let tier = Tier::TOP;
        for (effects, shown) in [(&slams, false), (&Effects::NONE, true)] {
            let rows: Vec<(f32, &Effects)> = (Tier::ALL.into_iter())
                .map(|t| (1.0, if t == tier { effects } else { &Effects::NONE }))
                .collect();
            let phrase = Shone {
                line: 0,
                end: 1.0,
                value: 1.0,
                top: 0.9,
                tier: Some(tier),
            };
            let step = Step {
                phrase: Some(phrase),
                tier: Some(tier),
                ..Step::default()
            };
            let mut stage = Stage::default();
            let frame =
                (stage.run.board).frame_of(rows.iter().copied(), &step, &Music::NEUTRAL, 1.2);
            assert_eq!(frame.shouts_verdict(), !shown);
            let area = (0.0, 0.0, 1600.0, 900.0);
            let lane = Lane::new(area, 1.2);
            let at = Where {
                area,
                lane,
                now: 1.2,
                clock: 1.2,
                gone: 0.0,
            };
            let mut d = StageFrame::default();
            stage.meter_and_verdict(&mut d, &singing, &at, (&step, &frame));
            // Its letters (and their shade) popping over the meter.
            let verdict = (d.top.iter()).any(|i| i.is(Shape::Text) && i.shape[3] == VERDICT);
            assert_eq!(verdict, shown);
            let made = |role: u32| (d.top.iter()).any(|i| i.params[3] == role as f32);
            assert!(made(made::role::METER) && made(made::role::METER_GROOVE));
        }
    }

    /// The tier's shout keeps the effects' treatment of the shouts (the
    /// rainbow's, while the singing shines) on its letters, as before it
    /// was lettered in clay: its soft shade stays dark.
    #[test]
    fn the_shout_takes_the_rainbow_while_the_singing_shines() {
        use crate::gui::fx::{Effects, Fx, Music, Use};
        static RAINBOW: [Use; 1] = [Use::of(Fx::Rainbow, 1.0)];
        let (singing, _) = singing();
        let row = Effects {
            held: &RAINBOW,
            ..Effects::NONE
        };
        let tier = Tier::ALL[2];
        let phrase = Shone {
            line: 0,
            end: 1.0,
            value: 1.0,
            top: 0.85,
            tier: Some(tier),
        };
        let step = Step {
            phrase: Some(phrase),
            tier: Some(tier),
            glow: crate::gui::shine::Glow {
                level: 1.0,
                from: 1.0,
                since: -10.0,
            },
            ..Step::default()
        };
        let mut stage = Stage::default();
        let frame =
            (stage.run.board).frame_of([(1.0, &row)].into_iter(), &step, &Music::NEUTRAL, 1.2);
        assert!(fx::treatment(Text::Shout, &frame).is_some());
        let area = (0.0, 0.0, 1600.0, 900.0);
        let at = Where {
            area,
            lane: Lane::new(area, 1.2),
            now: 1.2,
            clock: 1.2,
            gone: 0.0,
        };
        let mut d = StageFrame::default();
        stage.meter_and_verdict(&mut d, &singing, &at, (&step, &frame));
        let shout: Vec<&Instance> = (d.top.iter())
            .filter(|i| i.is(Shape::Text) && i.shape[3] == VERDICT)
            .collect();
        let (copies, letters): (Vec<&Instance>, Vec<&Instance>) =
            shout.iter().partition(|i| i.color == [0.0; 4]);
        let rainbow = Fx::Rainbow.treatment_code();
        assert!(letters.len() == 1 && letters[0].params[3] == rainbow);
        assert!(!copies.is_empty() && copies.iter().all(|i| i.params[3] != rainbow));
    }

    /// A rescuing shot landing shows "Saved!" under the meter as a tier's
    /// verdict shows (the same letters, popping from when it lands, for as
    /// long), in the shot's colour; of it and a phrase's verdict the later
    /// shows.
    #[test]
    fn a_word_saved_shows_under_the_meter() {
        use crate::gui::fx::{Effects, Music};
        let mut s = crate::core::singing::tests::fourteen(&[4]);
        s.finish();
        let lands = (s.rescues())
            .map(|(_, r)| r.lands())
            .next()
            .expect("a rescue") as f32;
        let mut stage = Stage::default();
        assert_eq!(stage.said(&s, lands - 0.01), None, "not before it lands");
        assert_eq!(stage.said(&s, lands + 0.5), Some((Said::Saved, lands)));
        assert_eq!(stage.said(&s, lands + VERDICT), None, "gone as a verdict");
        let good = Tier::ALL[0];
        let phrase = Shone {
            line: 0,
            end: 1.0,
            value: 1.0,
            top: 0.7,
            tier: Some(good),
        };
        stage.run.meter.shown = Some((phrase, lands + 0.3));
        let later = Some((Said::Tier(good), lands + 0.3));
        assert_eq!(stage.said(&s, lands + 0.5), later, "a verdict after it");
        stage.run.meter.shown = Some((phrase, lands - 0.3));
        assert_eq!(stage.said(&s, lands + 0.5), Some((Said::Saved, lands)));
        // A verdict shouted after it (the slam): none under the meter.
        stage.run.meter.shown = Some((phrase, lands + 0.3));
        stage.run.meter.shouted = true;
        assert_eq!(stage.said(&s, lands + 0.5), None);
        // Drawn, alone: its letters and their shade popping from when it
        // lands, the letters in the shot's clay.
        stage.run.meter.shown = None;
        let clock = f64::from(lands) + 0.4;
        let step = Step::default();
        let rows = [(1.0, &Effects::NONE)];
        let frame = (stage.run.board).frame_of(rows.into_iter(), &step, &Music::NEUTRAL, clock);
        let area = (0.0, 0.0, 1600.0, 900.0);
        let at = Where {
            area,
            lane: Lane::new(area, clock),
            now: clock,
            clock,
            gone: 0.0,
        };
        let mut d = StageFrame::default();
        stage.meter_and_verdict(&mut d, &s, &at, (&step, &frame));
        let shout: Vec<&Instance> = (d.top.iter())
            .filter(|i| i.is(Shape::Text) && i.shape[2] == lands && i.shape[3] == VERDICT)
            .collect();
        let c = Said::Saved.color(frame.theme);
        assert!(shout.len() >= 2, "letters and shade");
        assert!(shout.iter().any(|i| i.color == rgba(c, 1.0)));
        assert_ne!(c, Said::Tier(good).color(frame.theme));
        assert_eq!(Said::Saved.label(), "Saved!");
    }

    /// The tier's shout sits under the meter's strip, within the room
    /// across the meter has, over the lane's felt.
    #[test]
    fn the_shout_sits_under_the_strip_over_the_lane() {
        for (w, h) in crate::gui::stage::SIZES {
            let area = (0.0, 0.0, w, h);
            let lane = Lane::new(area, 1.0);
            let mut stage = Stage::default();
            let spot = stage.meter_spot(area, &lane);
            let (cy, px) = spot.shout;
            let wide = stage.widest_shout(px);
            let mx = spot.at.0;
            let [l, t, r, b] = [
                mx - wide / 2.0,
                cy - px * 0.5,
                mx + wide / 2.0,
                cy + px * 0.6,
            ];
            let under = cy > spot.at.1 + spot.half.1 && t >= spot.at.1;
            assert!(under, "{w}x{h}: under the strip");
            assert!(l >= 0.0 && r <= w && l < r, "{w}x{h}: {l} {r}");
            let felt = lane.glass(area).rect()[1];
            assert!(b <= felt + 1.0, "{w}x{h}: over the lane {b} {felt}");
        }
    }
    /// In a tall, narrow window the ring of the time left stays inside it,
    /// the bar ending short of the ring.
    #[test]
    fn the_ring_stays_inside_a_tall_window() {
        let (singing, lyrics) = singing();
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let (w, h) = (900.0, 1400.0);
        let f = frame(&song, (w, h), None);
        let clock = (f.iter())
            .find(|i| i.is(Shape::Felt) && i.params[3] == made::role::CLOCK as f32)
            .expect("the time left's patch");
        let [cx, _, half, _] = clock.shape;
        assert!(cx + half <= w, "{cx} {half}");
        // The bar's track: what starts at its left, low down.
        let track = |i: &&Instance| i.shape[1] > h * 0.85 && i.shape[0] - i.shape[2] < w * 0.1;
        let bar_end = f
            .iter()
            .filter(|i| i.is(Shape::Felt))
            .filter(track)
            .map(|i| i.shape[0] + i.shape[2])
            .fold(0.0, f32::max);
        assert!(bar_end < cx - half, "{bar_end} {cx}");
    }
}
