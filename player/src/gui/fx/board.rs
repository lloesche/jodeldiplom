//! How strong each effect is, frame by frame (the effects' envelopes):
//! one clock for every held
//! effect, the singing's glow as it eases ([`crate::gui::shine::Glow`]):
//! an effect a row holds while at its tier is held at that row's strength
//! at the row's glow, the straight line between rows as the glow eases
//! ([`crate::tiers::held_through`]), none below the first row that has it.
//! A row's phrase fires its `on_phrase` effects once (at their strength);
//! reaching a rung of the multiplier fires that rung's row's `on_rung` and
//! holds its `at_rung` (eased in and out as the glow is). The music moves
//! what a row holds by its [`super::Mod`]s ([`Music::get`]): its strength
//! and its look ([`Looks`], which the shaders read every frame).
//!
//! All of it in a theme ([`Theme`]): what the theme holds throughout is
//! held at its strength whatever the singing (how it dresses the effects
//! the shaders read from it apart: [`Theme::uniform`]).

use super::music::Music;
use super::{strength, At, By, Effects, Fx, Looks, Out, Param, Slot, Use};
use crate::gui::shine::Glow;
use crate::gui::streak::Step;
use crate::theme::Theme;
use crate::tiers::{held_through, Tier, TIERS};

/// Every effect's strength in a frame, and what goes with it: the
/// singing's clock and glow, each effect's strength now (eased, or as it
/// fired), the strength it is going to (its aim), the strength its rows
/// list where the glow comes from or goes to, the more (what it is eased
/// within), what fired this frame (and how many tiers the phrase rose),
/// the looks, the music, and the theme.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The singing's clock.
    pub clock: f64,
    /// The singing's glow.
    pub glow: Glow,
    now: [f32; Fx::COUNT],
    aim: [f32; Fx::COUNT],
    listed: [f32; Fx::COUNT],
    fired: [bool; Fx::COUNT],
    by: [Option<By>; Fx::COUNT],
    rose: u32,
    looks: Looks,
    /// The music.
    pub music: Music,
    /// The theme.
    pub theme: &'static Theme,
}

/// An effect in a frame, as it draws: the singing's clock, its strength
/// now (as it fired, if it did) and every other effect's ([`Live::of`]),
/// the strength it is going to, the strength its rows list for the glow's
/// change, whether it fired this frame (and what fired it), the tiers the
/// phrase rose, the singing's glow, the music, its look and the theme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Live {
    /// The singing's clock.
    pub clock: f64,
    /// Its strength now.
    pub strength: f32,
    /// Every effect's strength now.
    strengths: [f32; Fx::COUNT],
    /// The strength it is going to.
    pub aim: f32,
    /// The strength listed where the glow comes from or goes to, the more:
    /// how strong an effect that eases by the glow itself (the rainbow)
    /// shows.
    pub listed: f32,
    /// Whether it fired.
    pub fired: bool,
    /// What fired it, if it did.
    pub by: Option<By>,
    /// The tiers the phrase rose.
    pub rose: u32,
    /// The singing's glow.
    pub glow: Glow,
    /// The music.
    pub music: Music,
    /// Its look, as the music moved it.
    pub look: [f32; 4],
    /// The theme.
    pub theme: &'static Theme,
}

impl Frame {
    /// `fx` in it.
    pub fn live(&self, fx: Fx) -> Live {
        let i = fx.index();
        Live {
            clock: self.clock,
            strength: self.now[i],
            strengths: self.now,
            aim: self.aim[i],
            listed: self.listed[i],
            fired: self.fired[i],
            by: self.by[i],
            rose: self.rose,
            glow: self.glow,
            music: self.music,
            look: self.looks.0[i],
            theme: self.theme,
        }
    }

    /// The effects' looks, as the music moved them.
    pub fn looks(&self) -> Looks {
        self.looks
    }

    /// Whether an effect the phrase fired this frame shouts its verdict
    /// itself ([`super::Spec::shouts`]).
    pub fn shouts_verdict(&self) -> bool {
        Fx::ALL.into_iter().any(|fx| {
            let i = fx.index();
            self.fired[i] && matches!(self.by[i], Some(By::Phrase(_))) && fx.spec().shouts
        })
    }

    /// `to` drawn in `from`'s place (a theme's, [`Theme::instead`]): as
    /// strong, aimed at, listed and fired as either is, fired by whichever
    /// fired it; `from` not at all. Its look is its own.
    fn instead(&mut self, from: Fx, to: Fx) {
        let (a, b) = (from.index(), to.index());
        self.now[b] = self.now[b].max(self.now[a]);
        self.aim[b] = self.aim[b].max(self.aim[a]);
        self.listed[b] = self.listed[b].max(self.listed[a]);
        self.fired[b] |= self.fired[a];
        self.by[b] = self.by[b].or(self.by[a]);
        (self.now[a], self.aim[a], self.listed[a]) = (0.0, 0.0, 0.0);
        (self.fired[a], self.by[a]) = (false, None);
    }
}

impl Live {
    /// How strong `fx` is now in its frame: what one effect that goes
    /// with another reads of it (the flames, how much the bulbs show).
    pub fn of(&self, fx: Fx) -> f32 {
        self.strengths[fx.index()]
    }
}

/// What the effects keep between frames: each its own [`Slot`], the
/// strength each is held at by the rung (eased), the rung, and the theme
/// they are in.
#[derive(Clone, Debug, Default)]
pub struct Board {
    slots: [Slot; Fx::COUNT],
    rungs: [Glow; Fx::COUNT],
    rung: Option<Tier>,
    theme: &'static Theme,
}

impl Board {
    /// The frame of the singing's `step` by the tiers' rows in `theme`, the
    /// `music` at `clock` (the singing's time).
    pub fn frame(
        &mut self,
        theme: &'static Theme,
        step: &Step,
        music: &Music,
        clock: f64,
    ) -> Frame {
        self.theme = theme;
        self.frame_of(TIERS.iter().map(|t| (t.glow, &t.fx)), step, music, clock)
    }

    /// The frame of `step` by `rows` (each a glow and its effects, Good
    /// first) in the theme last given ([`Board::frame`]; classic to begin
    /// with), the `music` at `clock`. Sought back before what an effect
    /// keeps, it is as long ago as can be; the rung changed, its effects
    /// ease to the new rung's (a rung reached or lost) or snap there (no
    /// moment with it: a seek).
    pub fn frame_of<'a>(
        &mut self,
        rows: impl Iterator<Item = (f32, &'a Effects)> + Clone,
        step: &Step,
        music: &Music,
        clock: f64,
    ) -> Frame {
        let t = clock as f32;
        for s in &mut self.slots {
            if t < s.last {
                s.last = f32::NEG_INFINITY;
            }
            if s.playing.is_some_and(|p| t < p.at) {
                s.playing = None;
            }
        }
        // A newer phrase decided supersedes any earlier phrase's unlanded slam
        // (e.g. a deferred DIVA! waiting for a downbeat when the next phrase
        // already finished at a lower tier or missed).
        if step.phrase.is_some() {
            let slam = &mut self.slots[Fx::Slam.index()];
            if slam
                .playing
                .is_some_and(|p| matches!(p.by, By::Phrase(_)) && t < p.next)
            {
                slam.playing = None;
            }
        }
        let row = |t: Option<Tier>| t.and_then(|t| rows.clone().nth(t.index()).map(|(_, e)| e));
        if step.at_rung != self.rung {
            let to = row(step.at_rung);
            for fx in Fx::ALL {
                let g = &mut self.rungs[fx.index()];
                let level = to.map_or(0.0, |r| strength(r.at_rung, fx));
                *g = match step.rung {
                    Some(_) => Glow {
                        level,
                        from: g.at(t).0,
                        since: t,
                    },
                    None => Glow {
                        level,
                        from: level,
                        since: t - 10.0,
                    },
                };
            }
            self.rung = step.at_rung;
        }
        let k = step.glow.at(t).0;
        let mut frame = Frame {
            clock,
            glow: step.glow,
            now: [0.0; Fx::COUNT],
            aim: [0.0; Fx::COUNT],
            listed: [0.0; Fx::COUNT],
            fired: [false; Fx::COUNT],
            by: [None; Fx::COUNT],
            rose: 0,
            looks: Looks::SPECS,
            music: *music,
            theme: self.theme,
        };
        let peak = step.glow.level.max(step.glow.from);
        for fx in Fx::ALL {
            let i = fx.index();
            let held = |glow: f32| {
                held_through(glow, rows.clone().map(|(g, e)| (g, strength(e.held, fx))))
            };
            let rung = &self.rungs[i];
            frame.now[i] = held(k).max(rung.at(t).0);
            frame.aim[i] = held(step.glow.level).max(rung.level);
            frame.listed[i] = held(peak).max(rung.level.max(rung.from));
        }
        for u in self.theme.always {
            let i = u.fx.index();
            frame.now[i] = frame.now[i].max(u.strength);
            frame.aim[i] = frame.aim[i].max(u.strength);
            frame.listed[i] = frame.listed[i].max(u.strength);
        }
        let mut fired: Vec<(&Use, By)> = Vec::new();
        if let Some(t) = step.phrase.and_then(|p| p.tier) {
            if let Some(r) = row(Some(t)) {
                fired.extend(r.on_phrase.iter().map(|u| (u, By::Phrase(t.index()))));
                frame.rose = step.ups;
            }
        }
        let up = step.rung.filter(|(a, b)| b > a).and_then(|(_, b)| b);
        if let (Some(t), Some(r)) = (up, row(up)) {
            fired.extend(r.on_rung.iter().map(|u| (u, By::Rung(t.index()))));
        }
        for &(u, by) in &fired {
            let i = u.fx.index();
            frame.fired[i] = true;
            // The phrase's first: fired by both, it is the phrase's.
            frame.by[i].get_or_insert(by);
            frame.now[i] = frame.now[i].max(u.strength);
        }
        let held = row(step.tier).map(|r| r.held).into_iter();
        let at_rung = row(self.rung).map(|r| r.at_rung);
        for u in (held.chain(at_rung).flatten()).chain(self.theme.always) {
            modulate(&mut frame, u, false);
        }
        for (u, _) in fired {
            modulate(&mut frame, u, true);
        }
        for &(from, to) in self.theme.instead {
            frame.instead(from, to);
        }
        frame
    }

    /// Asks the effects drawing at `at`'s slot to draw there (in their
    /// order: [`Fx::ALL`]), those with any strength or aim, that fired in
    /// `frame` or still play out a firing, into `out` ([`Out`]: the slot's
    /// shapes or bursts, the words, the shake added).
    pub fn draw(&mut self, at: &At, frame: &Frame, out: &mut Out) {
        let layer = at.layer();
        for fx in Fx::ALL {
            let spec = fx.spec();
            if !spec.at.contains(&layer) {
                continue;
            }
            let live = frame.live(fx);
            let slot = &mut self.slots[fx.index()];
            let idle = live.strength == 0.0 && live.aim == 0.0 && !live.fired;
            if idle && slot.playing.is_none() {
                continue;
            }
            (spec.draw)(at, &live, slot, out);
        }
    }
}

/// `u`'s mods applied to `frame`: a held effect's strength by as much
/// again as each mod says (never below none), its look's numbers moved by
/// as much. A fired effect fires as its row lists it: its strength is not
/// moved.
fn modulate(frame: &mut Frame, u: &Use, fired: bool) {
    let i = u.fx.index();
    for m in u.mods {
        let by = m.amount * frame.music.get(m.by);
        match m.param {
            Param::Strength => {
                debug_assert!(!fired, "{:?} fired with its strength moved", u.fx);
                if !fired {
                    frame.now[i] = (frame.now[i] * (1.0 + by)).max(0.0);
                }
            }
            Param::Look(n) => frame.looks.0[i][usize::from(n.min(3))] += by,
        }
    }
}

#[cfg(test)]
mod tests;
