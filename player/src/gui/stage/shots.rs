//! The rescuing shots on the stage ([`crate::core::singing::Rescue`]): a
//! glowing bead of clay flying from the word that fired it to the word
//! missed before it, in an arc, a dotted arc of clay beads behind it;
//! where it lands, a flash and a burst of sparks (the word then fills and
//! bursts as any word, [`super::words`]). A word missed
//! long gone off the lane's left: the shot flies off the edge after it. Both
//! words go by with the lane, the shot's way with them. Made afresh each frame
//! from the singing's rescues, by the singing's clock.

use iced::Color;

use super::super::particles::{Kind, Spray, ALL};
use super::gpu::Instance;
use super::shapes::made::{self, role};
use super::words::Words;
use super::{disc, rgba, Lane, Song, GOLD, GOLD_TOP};
use crate::core::bubbles::FLIGHT;
use crate::core::singing::Rescue;
use crate::theme::Ui;

/// How long after it lands a shot's flash shows, in seconds.
const FLASH: f64 = 0.18;
/// The beads of a shot's dotted arc.
const ARC: usize = 10;

/// What a frame of shots draws: over the stage, as light, and the bursts
/// where they land.
#[derive(Default)]
pub(super) struct Shots {
    pub out: Vec<Instance>,
    pub lights: Vec<Instance>,
    pub sprays: Vec<Spray>,
}

/// Where line `l`'s word `w` is on the lane: its bubble's middle where it is
/// laid, else where its sung time and height put it (off the lane, gone
/// by or to come).
fn place(song: &Song, lane: &Lane, words: &Words, (l, w): (usize, usize)) -> Option<(f32, f32)> {
    if let Some(word) = words.get(l, w) {
        return Some(word.centre());
    }
    let notes = song.singing.notes.lines.get(l)?;
    let of: Vec<usize> = (0..notes.notes.len())
        .filter(|&k| notes.notes[k].word == w)
        .collect();
    let (&a, &z) = (of.first()?, of.last()?);
    let mid = (notes.notes[a].start + notes.notes[z].end) / 2.0;
    Some((lane.x(mid), lane.y(notes.word_height(a..z + 1))))
}

/// Where shot `r` is `f` of its way (0 fired, 1 landed) from `from` to
/// `to`: an arc over the straight way, higher the further it goes.
fn along(from: (f32, f32), to: (f32, f32), f: f32, px: f32) -> (f32, f32) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let arc = px * 0.9 + (0.18 * (dx * dx + dy * dy).sqrt()).min(px * 3.0);
    let f = f.clamp(0.0, 1.0);
    (from.0 + dx * f, from.1 + dy * f - arc * 4.0 * f * (1.0 - f))
}

/// The shots of `song` in flight (or just landed) at `clock`, the words
/// `words` laid on `lane`, the stage `unit` pixels a point.
pub(super) fn shots(song: &Song, lane: &Lane, words: &Words, (clock, unit): (f64, f32)) -> Shots {
    let mut out = Shots::default();
    if !song.game {
        return out;
    }
    let p = lane.pill;
    let mut rescues: Vec<((usize, usize), Rescue)> = (song.singing.rescues())
        .filter(|(_, r)| clock >= r.fired && clock < r.lands() + FLASH)
        .map(|(w, r)| (w, *r))
        .collect();
    rescues.sort_by(|a, b| a.1.fired.total_cmp(&b.1.fired));
    for (to, r) in rescues {
        let (Some(a), Some(b)) = (
            place(song, lane, words, r.from),
            place(song, lane, words, to),
        ) else {
            continue;
        };
        let f = ((clock - r.fired) / FLIGHT) as f32;
        if f < 1.0 {
            flying(&mut out, (a, b), f, (p, unit), &song.theme.ui);
        } else {
            landed(
                &mut out,
                b,
                ((clock - r.lands()) / FLASH) as f32,
                (p, unit),
                &song.theme.ui,
            );
            // Its sparks, from where it landed (gone by with the lane since).
            let back = lane.moved(clock - r.lands());
            out.sprays.push(Spray {
                at: (lane.on(b.0, back), b.1),
                half: (0.0, 0.0),
                start: r.lands() as f32,
                drift: lane.drift(clock - r.lands()),
                size: p * 0.8,
                seed: (r.lands() * 1000.0) as u32,
                rgb: GOLD,
                kind: Kind::Scored,
                dress: 0,
                shows: ALL,
            });
        }
    }
    out
}

/// A shot `f` of its way from `ends.0` to `ends.1`, the words `p` thick,
/// in `ui`'s accent and glow at `unit` pixels a point: a dotted arc of
/// clay beads behind it, growing toward its head, a glowing bead of clay,
/// soft light round it.
fn flying(out: &mut Shots, ends: ((f32, f32), (f32, f32)), f: f32, (p, unit): (f32, f32), ui: &Ui) {
    let (a, b) = ends;
    let head = along(a, b, f, p);
    let dots = crate::gui::style::mix(ui.accent, Color::WHITE, 0.5);
    for k in 0..ARC {
        let share = k as f32 / ARC as f32;
        let at = along(a, b, f * share, p);
        let r = p * (0.05 + 0.08 * share);
        let bead = made::clay_at(at, (r, r), dots, unit)
            .bead()
            .emit(0.8)
            .seed(role::ARC)
            .salt(k as u32);
        out.out.push(made::instance(&bead.piece(), unit));
    }
    let r = p * 0.3;
    let tone = crate::gui::style::mix(ui.accent, Color::WHITE, 0.35);
    let bead = made::clay_at(head, (r, r), tone, unit)
        .emit(1.0)
        .glow(ui.glow)
        .seed(role::SHOT);
    out.out.push(made::instance(&bead.piece(), unit));
    out.lights.push(disc(
        head,
        p * 0.12,
        rgba(GOLD_TOP, 0.0),
        rgba(GOLD, 0.6),
        p * 0.9,
    ));
}

/// A shot landed at `at`, `g` (0 to 1) through its flash, the words `p`
/// thick, in `ui`'s accent at `unit` pixels a point: a ring of light
/// opening and fading, its bead shrinking into the word.
fn landed(out: &mut Shots, at: (f32, f32), g: f32, (p, unit): (f32, f32), ui: &Ui) {
    let g = g.clamp(0.0, 1.0);
    let fade = (1.0 - g) * (1.0 - g);
    let r = p * (0.3 + 1.1 * g);
    out.lights.push(disc(
        at,
        r,
        rgba(GOLD_TOP, 0.0),
        rgba(GOLD_TOP, 0.9 * fade),
        p * 0.8,
    ));
    let r = p * 0.3 * (1.0 - g);
    if r > 0.5 {
        let tone = crate::gui::style::mix(ui.accent, Color::WHITE, 0.35);
        let bead = made::clay_at(at, (r, r), tone, unit)
            .emit(fade)
            .seed(role::SHOT);
        out.out
            .push(made::instance(&bead.piece().faded(fade), unit));
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// A shot leaves where it is fired and lands on what it rescues,
    /// rising over the way between.
    #[test]
    fn a_shot_arcs_from_its_bubble_onto_the_word_missed() {
        let (a, b) = ((500.0, 300.0), (200.0, 320.0));
        assert_eq!(along(a, b, 0.0, 40.0), a);
        assert_eq!(along(a, b, 1.0, 40.0), b);
        let mid = along(a, b, 0.5, 40.0);
        assert!((mid.0 - 350.0).abs() < 1e-3 && mid.1 < 270.0, "{mid:?}");
    }
}
