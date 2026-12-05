//! The words on the stage's lane: each a string of dough through its
//! notes ([`super::shapes::snake::Snake`], [`super::shapes::dough`]: a
//! one-note word a straight piece of clay), laid out in time one after
//! another (no two meet: each starts when it is sung, or just after the
//! one before ends where that is later, and lasts as long as it is sung,
//! or as its text, made smaller to fit before the next word down to
//! [`SMALLEST_TEXT`] of its size, or a circle, whichever is longest), its
//! label on its flattest stretch. With the game on each shows as its
//! bubble ([`super::shapes::pop`]) has it ([`Stage::shown_words`]): the
//! singing pushing the song's pushed dough in as it fills, the playhead
//! pushing it on just ahead of itself ([`push`]: a thumb pressing on,
//! leaning as the voice is off its note), held full thicker and glowing, swelling as it overfills, bursting into
//! clay beads and felt confetti ([`super::crumbs`]), grey and squashed
//! once missed.

use std::collections::HashMap;
use std::sync::Arc;

use iced::Color;

use super::super::big_text::Face;
use super::gpu::{Instance, StageFrame};
use super::shapes::dough::{Make, Piece};
use super::shapes::pop::{self, Laid};
use super::shapes::snake::Snake;
use super::{clip, Lane, LaneBox, Song, Stage};
use crate::core::singing::Heard;
use crate::dough::Pair;
use crate::tiers::Tier;

/// The least a word's text is made, a share of its size, to fit before
/// the next word.
const SMALLEST_TEXT: f32 = 0.75;

/// A word laid on the lane: its line and word, when it is sung (from, to),
/// where it is across (its left and right), its middle line, its text's size and
/// width, and where its text sits along it (from its left: [`text_on`]).
pub(super) struct Word {
    pub line: usize,
    pub word: usize,
    pub time: (f64, f64),
    pub x: (f32, f32),
    pub snake: Snake,
    pub px: f32,
    pub text_at: f32,
}

impl Word {
    /// Where across `t` (seconds into the song) is along it: its sung time
    /// over all of it.
    pub fn across(&self, t: f64) -> f32 {
        self.x.0 + self.share(t) * (self.x.1 - self.x.0)
    }

    /// How much of its sung time is gone at `t`.
    fn share(&self, t: f64) -> f32 {
        let (start, end) = self.time;
        ((t - start) / (end - start).max(1e-3)) as f32
    }

    /// Its middle line's middle.
    pub fn centre(&self) -> (f32, f32) {
        self.snake.centre()
    }
}

/// The words laid out, by line and word.
pub(super) struct Words {
    pub laid: Vec<Word>,
    pub at: HashMap<(usize, usize), usize>,
}

/// How far the singer is drawn towards the note's string when the
/// voice is right on it.
const PULL: f32 = 0.5;
/// How far off the note (hundredths of a semitone) the pull is gone.
const PULL_REACH: f64 = 200.0;

impl Words {
    /// Line `l`'s word `w`, where laid.
    pub fn get(&self, l: usize, w: usize) -> Option<&Word> {
        self.at.get(&(l, w)).map(|&k| &self.laid[k])
    }

    /// Where the singer's frame `h` is drawn down the lane: at the voice's
    /// own pitch, drawn towards its word's string the nearer it is to the
    /// note ([`PULL`] of the way when right on it, none [`PULL_REACH`] off
    /// or more); none off the notes or the words laid.
    pub fn y_of(&self, song: &Song, lane: &Lane, h: &Heard) -> Option<f32> {
        let l = h.line?;
        let notes = song.singing.notes.lines.get(l)?;
        let n = notes.notes.iter().find(|n| h.t >= n.start && h.t < n.end)?;
        let word = self.get(l, n.word)?;
        // A hit's pitch is drawn on its note: the voice is the note and how
        // far off it was.
        let off = h.off.unwrap_or(0.0);
        let voice = if h.hit { h.cents + off } else { h.cents };
        let own = lane.y(notes.height(voice));
        let string = word.snake.y_at(word.across(h.t));
        let near = (1.0 - off.abs() / PULL_REACH).clamp(0.0, 1.0) as f32;
        let near = if h.off.is_some() { near } else { 0.0 };
        Some(own + (string - own) * PULL * near)
    }
}

/// What a word was sung at, kept once its singing is over: how dense its
/// sparkles are and how much confetti (by the tier and the streak as it
/// was sung: the theme's mix-ins, [`crate::dough::Look`]) and the tier
/// (its glow's colour and strength).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Mix {
    pub sparkle: f32,
    pub confetti: f32,
    pub tier: Option<Tier>,
}

/// How strongly a word sung at `tier` glows (none: not at all): the tier
/// shows by its glow, its sparkles and its confetti, never by the pushed
/// dough's colour.
pub(super) fn tier_glow(tier: Option<Tier>) -> f32 {
    tier.map_or(0.0, |t| 0.18 + 0.16 * t.index() as f32)
}

/// A word's glow in `theme`, sung at `tier`, `strength` of its tier's
/// (none at no tier): the tier's colour.
fn glow(theme: &crate::theme::Theme, tier: Option<Tier>, strength: f32) -> Color {
    tier.map_or(Color::TRANSPARENT, |t| {
        let [r, g, b] = theme.color(t);
        Color::from_rgba(r, g, b, (strength * tier_glow(Some(t))).clamp(0.0, 1.0))
    })
}

/// Which pair of doughs a word shows in: the song's, or a missed word's
/// grey ([`missed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dough {
    Song,
    Missed,
}

/// A word laid as it shows this frame, for its string of dough
/// ([`Stage::dough_words`]): which word of the layout, its key and seed
/// (the same every frame), its half width as drawn (held full, thicker;
/// overfilling, swelling; missed, thinner), its pair, how far and how well
/// it is sung, what it was sung at, its glow and the light it gives off,
/// how far it is squashed (a word missed) and how hard the voice presses
/// it where it is pushed now, and to which side.
pub(super) struct Shown {
    pub word: usize,
    pub key: u64,
    pub seed: u32,
    pub radius: f32,
    pub dough: Dough,
    pub progress: f32,
    pub quality: f32,
    pub mix: Mix,
    pub glow: Color,
    pub emit: f32,
    pub press: f32,
    pub thumb: f32,
    pub lean: f32,
}

/// A word's burst under way: when it began (the singing's clock), which
/// word of the layout (its middle line where it is now), how big it bursts
/// (0 to 1), what it was sung at and its own number ([`super::crumbs`]).
pub(super) struct Burst {
    pub start: f64,
    pub word: usize,
    pub size: f32,
    pub mix: Mix,
    pub seed: u32,
}

/// The words on the lane as a frame draws them ([`Stage::lane_words`]):
/// their strings, labels and crumbs, the strings' middle lines and records,
/// and the light their bursts give.
pub(super) struct LaneWords {
    pub instances: Vec<Instance>,
    pub paths: Vec<[f32; 4]>,
    pub doughs: Vec<Piece>,
    pub light: Vec<Instance>,
}

/// How many of a word's frames heard so far are counted before any is
/// ([`quality`]), and as how well sung.
const PRIOR: (f32, f32) = (6.0, 0.6);

/// How well line `l`'s word sung over `time` is sung up to `clock`: the
/// share of its frames heard that hit, a running mean over the word so far
/// (starting from [`PRIOR`], so it moves smoothly from its first frame:
/// the kneading's folds take it column by column).
fn quality(song: &Song, l: usize, (start, end): (f64, f64), clock: f64) -> f32 {
    let (mut hits, mut all) = (0.0f32, 0.0f32);
    for h in song.singing.heard_on(l, start, end.min(clock)) {
        all += 1.0;
        hits += f32::from(u8::from(h.hit));
    }
    (hits + PRIOR.0 * PRIOR.1) / (all + PRIOR.0)
}

/// How slowly the push's front eases after the playhead (seconds: the time
/// constant of its easing, from rest at the word's start).
const EASE: f64 = 0.1;
/// Where the push's front rests once under way: this far ahead of the
/// playhead (half widths of the string, about a third of its width), as
/// if the playhead pushed the dough on in front of it.
pub(super) const REST: f32 = 0.6;
/// How far a surge squishes the front on past where it rests at its
/// height (half widths of the string).
const SURGE_AHEAD: f32 = 0.3;
/// How long from one surge to the next (seconds: each word its own,
/// between these).
const SURGE_EVERY: (f64, f64) = (0.7, 1.1);
/// The share of a surge spent squishing forward; the rest settles back.
const SURGE_RISE: f64 = 0.3;
/// How long a word's surges take to come in (seconds from its start).
const SURGE_IN: f64 = 0.3;
/// The longest a surge may run the lane's time on (seconds), whatever the
/// lane's speed and the string's width make of [`SURGE_AHEAD`].
const SURGE_MOST: f64 = 0.16;
/// How far the push's front may lead the playhead (half widths of the
/// string, a little over half its width): where it rests and a surge's
/// squish on top, with room to spare, so it holds only near the word's
/// end. The pushed dough, its sparkles and chips reach
/// [`crate::dough::push::BAND`] past it at most.
pub(super) const LEAD: f32 = 1.25;

// A surge runs the lane's time on before the front is eased after it, so
// the front never goes back as long as that time never does: a settle's
// steepest slope (a smoothstep's 1.5 over its share of the shortest
// surge) times the most a surge runs on stays under 1.
const _: () = assert!(SURGE_MOST * 1.5 / ((1.0 - SURGE_RISE) * SURGE_EVERY.0) < 1.0);
// The surge is sized across, so where the string bends it runs further
// along it: room under the cap for a squish twice as long as on the flat.
const _: () = assert!(REST + 2.0 * SURGE_AHEAD < LEAD);

/// How far a word's push surges at `u` seconds since the playhead met its
/// left (0 to 1): now and then a quick squish forward ([`SURGE_RISE`] of
/// it), then a slower settle, as a thumb pressing the dough on; each word
/// (`seed`) its own pace ([`SURGE_EVERY`]), coming in over its first
/// moments ([`SURGE_IN`]). Smooth in time.
fn surge(u: f64, seed: u32) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    let pick = |k: i32| f64::from(jodel_looks::math::hash2(seed as i32, k, 91));
    let period = SURGE_EVERY.0 + (SURGE_EVERY.1 - SURGE_EVERY.0) * pick(0);
    let f = (u / period + pick(1)).rem_euclid(1.0);
    let ease = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let shape = if f < SURGE_RISE {
        ease(f / SURGE_RISE)
    } else {
        1.0 - ease((f - SURGE_RISE) / (1.0 - SURGE_RISE))
    };
    shape * (u / SURGE_IN).min(1.0)
}

/// A word's push as a frame shows it ([`push`]): its front (half widths
/// along its string), how far its dough is pushed for that (its
/// [`crate::dough::push::Stir`] progress) and how far it surges now (0 to
/// 1).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code, reason = "the front is the tests'"))]
struct Push {
    front: f32,
    progress: f32,
    surge: f32,
}

/// `word`'s push, the playhead at `head` across, the lane going by at
/// `pps`, its bubble's fill reaching `fill` across (none: full, the word
/// counted): the front eased after the playhead from rest ([`EASE`]) to
/// [`REST`] ahead of it, surging now and then ([`surge`]: a run of the
/// lane's time [`SURGE_AHEAD`] long in this word's half widths, so where
/// it rests and how far it squishes are the same at any size and speed),
/// never more than [`LEAD`] past the playhead (less near the word's end,
/// reached only once the playhead is there) nor past the fill; along the
/// string's bends. Past the word's end it goes on (the folds done), eased
/// as before: no pop. Worked out afresh each frame from where the
/// playhead is, so a seek leaves nothing behind.
fn push(word: &Word, (head, pps): (f32, f32), fill: Option<f32>, seed: u32) -> Push {
    let snake = &word.snake;
    let r = snake.radius.max(0.5);
    let last = snake.points[snake.points.len() - 1].0;
    let length = (snake.along(last) / r).max(1e-3);
    let x0 = word.x.0;
    let pps = pps.max(1e-3);
    let u = f64::from((head - x0) / pps);
    // Time on the lane's way: aimed ahead by the easing's lag (coming in
    // as it starts), a surge running it on a little more; then eased.
    let rise = if u > 0.0 {
        1.0 - (-u / EASE).exp()
    } else {
        0.0
    };
    let surge = surge(u, seed);
    let run = f64::from(SURGE_AHEAD * r / pps).min(SURGE_MOST);
    let v = u + EASE * rise + run * surge;
    let eased = if v > 0.0 {
        v - EASE * (1.0 - (-v / EASE).exp())
    } else {
        0.0
    };
    let to = x0 + pps * eased as f32;
    // Its lead shrinks to nothing at the word's end, and grows back past
    // it: the end is reached only once the playhead has.
    let at = snake.along(head) / r;
    let lead = LEAD.min(0.5 * (length - at).abs());
    // Then on along the string to rest ahead of the playhead.
    let rest = REST * (rise * rise) as f32;
    let mut front = (snake.along(to) / r + rest).min(at + lead);
    if let Some(fill) = fill {
        front = front.min(snake.along(fill) / r);
    }
    Push {
        front,
        progress: crate::dough::push::Stir::progress_at(length, front),
        surge: surge as f32,
    }
}

/// How long a moment of the voice the press at the push's front follows
/// (seconds): its frames weighed most at its middle, none at its ends, so
/// it eases in and out with no step.
const PRESS: f64 = 0.2;
/// How far off its note the voice leans the press all the way to one side
/// (hundredths of a semitone): a semitone and a half, past what a sung
/// note wavers by (a vibrato's half a semitone or so), so the lean shows
/// how well the voice follows the note without pinning at a side.
const LEAN_REACH: f64 = 150.0;

/// How the voice presses line `l`'s word sung over `time` at `clock`, over
/// the last moment ([`PRESS`]) of it: how hard (the share of its frames
/// that hit, 0 to 1) and to which side (-1 the lower to 1 the upper: how
/// far above its note the voice is, a mean of each frame's
/// [`LEAN_REACH`]-wide share). A moment not heard, sung silently or
/// over the word's end counts as none: no voice, no press, no lean.
fn press(song: &Song, l: usize, (start, end): (f64, f64), clock: f64) -> (f32, f32) {
    let (mut hits, mut lean) = (0.0, 0.0);
    let from = (clock - PRESS).max(start);
    for h in song.singing.heard_on(l, from, clock.min(end)) {
        let age = (clock - h.t) / PRESS;
        let w = (1.0 - (2.0 * age - 1.0).abs()).max(0.0);
        hits += w * f64::from(u8::from(h.hit));
        if let Some(off) = h.off {
            lean += w * (off / LEAN_REACH).clamp(-1.0, 1.0);
        }
    }
    // The weights of a whole moment's frames (a hundred a second).
    let all = 100.0 * PRESS / 2.0;
    (
        (hits / all).min(1.0) as f32,
        (lean / all).clamp(-1.0, 1.0) as f32,
    )
}

/// A missed word's grey pair in `ui`'s felt: the muted clay sunk toward
/// the felt it lies on, what was sung of it a little lighter; no chips.
pub(super) fn missed(ui: &crate::theme::Ui) -> Pair {
    let srgb = |c: Color| [c.r, c.g, c.b];
    let grey = crate::gui::style::mix(ui.clay, ui.ground, 0.55);
    let sung = crate::gui::style::mix(ui.clay, ui.ground, 0.35);
    Pair {
        unsung: srgb(grey),
        pushed: srgb(sung),
        chips: Vec::new(),
    }
}
impl Stage {
    /// The words of `song`'s lines about now (`from` to `to`, seconds into
    /// the song) laid out on `lane`, their strings `p` thick.
    pub(super) fn lay_words(&mut self, song: &Song, lane: &Lane, (from, to): (f64, f64)) -> Words {
        let p = lane.pill;
        let text_px = (p * 0.56).round().max(9.0);
        let pad = p * 0.34;
        let singing = song.singing;
        // Each word with notes about now: its line, word and sung time.
        let mut words: Vec<(usize, usize, f64, f64)> = Vec::new();
        for (l, notes) in singing.notes.lines.iter().enumerate() {
            let (Some(first), Some(last)) = (notes.notes.first(), notes.notes.last()) else {
                continue;
            };
            if last.end < from || first.start > to {
                continue;
            }
            for n in &notes.notes {
                match words.last_mut() {
                    Some(wd) if wd.0 == l && wd.1 == n.word => wd.3 = wd.3.max(n.end),
                    _ => words.push((l, n.word, n.start, n.end)),
                }
            }
        }
        let gap = f64::from(p * 0.15 / lane.pps);
        let mut out = Words {
            laid: Vec::with_capacity(words.len()),
            at: HashMap::new(),
        };
        let mut last_end = f64::NEG_INFINITY;
        for (k, &(l, w, start, end)) in words.iter().enumerate() {
            let text = word_text(song, l, w);
            let t0 = start.max(last_end + gap);
            let room = words.get(k + 1).map_or(f32::INFINITY, |next| {
                ((next.2 - t0) as f32) * lane.pps - p * 0.15
            });
            let mut px = text_px;
            let mut width = self.measure(Face::BUBBLE, text, px);
            if width + 2.0 * pad > room {
                let fit = ((room - 2.0 * pad) / width.max(1.0)).clamp(SMALLEST_TEXT, 1.0);
                // In steps of two pixels, so that the atlas keeps few sizes.
                px = ((text_px * fit) / 2.0).floor().max(4.0) * 2.0;
                width = self.measure(Face::BUBBLE, text, px);
            }
            let least = (width + 2.0 * pad).max(p);
            let t1 = end.max(t0 + f64::from(least / lane.pps));
            last_end = t1;
            // As long as its times say, whatever its place in the window.
            let long = ((t1 - t0) as f32) * lane.pps;
            let x = (lane.x(t0), lane.x(t0) + long);
            let mut word = Word {
                line: l,
                word: w,
                time: (start, end),
                x,
                snake: Snake {
                    points: Vec::new(),
                    radius: p / 2.0,
                },
                px,
                text_at: 0.0,
            };
            // Through its notes, each at its own height: made from its own
            // left, its text placed on it there, then moved to where it
            // is. So both come out the same every frame as it scrolls: on
            // the window's pixels, rounding alone would choose between two
            // stretches as flat (a glide's two ends) and its text jump
            // from one to the other and back.
            let notes = &singing.notes.lines[l].notes;
            let mut through: Vec<(f32, f32, f32)> = (notes.iter().filter(|n| n.word == w))
                .map(|n| {
                    let (a, b) = (word.share(n.start), word.share(n.end));
                    (a * long, b * long, lane.y(n.height))
                })
                .collect();
            if let Some(first) = through.first_mut() {
                first.0 = 0.0;
            }
            if let Some(last) = through.last_mut() {
                last.1 = long;
            }
            let shape = Snake::through(&through, (0.0, long), p / 2.0);
            word.text_at = text_on(&shape, (long, width));
            word.snake = shape.moved(x.0);
            out.at.insert((l, w), out.laid.len());
            out.laid.push(word);
        }
        out
    }

    /// The words of `words` on `lane` (its felt over `glass`, the window
    /// `(x, w)` across) at `clock` (the singing's time), the singing at
    /// `tier`, at `unit` pixels a point: each word's string of dough and
    /// its label in the song's pair ([`Stage::pair`]; a missed word's
    /// grey), cut where the lane's felt ends, and the crumbs of the words
    /// bursting.
    pub(super) fn lane_words(
        &mut self,
        song: &Song,
        (lane, glass, window): (&Lane, &LaneBox, (f32, f32)),
        words: &Words,
        (clock, tier, unit): (f64, Option<Tier>, f32),
    ) -> LaneWords {
        let pair = self.pair(song);
        let grey = self.missed_pair(song.theme);
        let (shown, bursts) = self.shown_words(song, (lane, window), words, (clock, tier));
        let makes: Vec<(Make, &str, f32)> = (shown.iter())
            .map(|s| {
                let word = &words.laid[s.word];
                let make = Make {
                    key: s.key,
                    snake: &word.snake,
                    radius: s.radius,
                    pair: match s.dough {
                        Dough::Song => &pair,
                        Dough::Missed => &grey,
                    },
                    progress: s.progress,
                    quality: s.quality,
                    seek: song.singing.starts() as u32,
                    seed: s.seed,
                    look: song.look,
                    sparkle: s.mix.sparkle,
                    confetti: s.mix.confetti,
                    glow: s.glow,
                    emit: s.emit,
                    unit,
                    press: s.press,
                    thumb: s.thumb,
                    lean: s.lean,
                    label: Some(word.x.0 + word.text_at),
                };
                (make, word_text(song, word.line, word.word), word.px)
            })
            .collect();
        let mut frame = StageFrame::default();
        self.dough_words(&mut frame, &makes);
        let (left, right) = Stage::lane_inside(lane, glass);
        clip(
            &mut frame.instances,
            0,
            [left, f32::NEG_INFINITY, right, f32::INFINITY],
        );
        self.atlas.uploads.append(&mut frame.uploads);
        let mut light = Vec::new();
        for b in &bursts {
            let snake = &words.laid[b.word].snake;
            super::crumbs::burst(
                (&mut frame.instances, &mut light),
                b,
                (snake, &pair, song.theme),
                (clock, unit),
            );
        }
        LaneWords {
            instances: frame.instances,
            paths: frame.paths,
            doughs: frame.doughs,
            light,
        }
    }

    /// A missed word's grey pair in `theme`'s felt ([`missed`]): made once
    /// a theme.
    fn missed_pair(&mut self, theme: &'static crate::theme::Theme) -> Arc<Pair> {
        match &self.missed {
            Some((name, pair)) if *name == theme.name => pair.clone(),
            _ => {
                let pair = Arc::new(missed(&theme.ui));
                self.missed = Some((theme.name, pair.clone()));
                pair
            }
        }
    }

    /// The `words` showing in the window `(x, w)` across at `clock` (the
    /// singing's time), each as it shows for its string of dough, the
    /// singing at `tier` this frame: coming (its background dough), being
    /// sung (the pushed dough following the voice, pushed on just ahead of
    /// the playhead and pressed in there, how well it is sung smoothed),
    /// held full (thicker, glowing more), overfilling (swelling, giving off
    /// light), missed (grey, squashed); gone once torn, its burst under way
    /// said apart. A word shows until its right end leaves the window on
    /// the left.
    fn shown_words(
        &mut self,
        song: &Song,
        (lane, (x, w)): (&Lane, (f32, f32)),
        words: &Words,
        (clock, tier): (f64, Option<Tier>),
    ) -> (Vec<Shown>, Vec<Burst>) {
        let p = lane.pill;
        let mut bubbles = pop::Bubbles::new(song.singing, clock);
        let (mut shown, mut bursts) = (Vec::new(), Vec::new());
        let streak = if song.game {
            song.singing.tally.streak
        } else {
            0
        };
        for (k, word) in words.laid.iter().enumerate() {
            let (x0, x1) = word.x;
            if x1 < x - p || x0 > x + w + p {
                continue;
            }
            let (start, end) = word.time;
            let id = (word.line, word.word);
            // What it is sung at, taken while it is sung, kept after.
            if song.game && start <= clock && clock <= end {
                let mix = Mix {
                    sparkle: song.look.sparkle.at(tier),
                    confetti: song.look.confetti.at(streak),
                    tier,
                };
                self.run.mixes.insert(id, mix);
            }
            let mix = if start <= clock {
                self.run.mixes.get(&id).copied().unwrap_or_default()
            } else {
                Mix::default()
            };
            let seed = crate::view::bubbles::seed(word.line, word.word);
            let mut s = Shown {
                word: k,
                key: (word.line as u64) << 24 | word.word as u64,
                seed,
                radius: word.snake.radius,
                dough: Dough::Song,
                progress: 0.0,
                quality: PRIOR.1,
                mix,
                glow: Color::TRANSPARENT,
                emit: 0.0,
                press: 0.0,
                thumb: 0.0,
                lean: 0.0,
            };
            let Some(b) = bubbles.liquid(song.game, word.line, word.word) else {
                shown.push(s);
                continue;
            };
            if let Some(start) = b.pops_at.filter(|_| b.bursting().is_some()) {
                bursts.push(Burst {
                    start,
                    word: k,
                    size: b.size() as f32,
                    mix,
                    seed,
                });
            }
            if b.torn() {
                continue;
            }
            let across = |t: f64| word.across(t);
            let at = Laid {
                snake: &word.snake,
                ends: word.x,
                across: &across,
            };
            // The bubble's fill holds the push back until the word counts
            // (then it is full: the playhead alone leads).
            let fill = (!b.full()).then(|| pop::front(&b, &at));
            let pushed = push(word, (lane.head, lane.pps), fill, seed);
            s.progress = pushed.progress;
            s.quality = quality(song, word.line, word.time, clock);
            let swell = b.swelling().unwrap_or(0.0) as f32;
            s.radius *= b.pump() as f32 * (1.0 + 0.14 * swell);
            if b.pops_at.is_none() && end <= clock {
                // Missed: grey, squashed clay.
                s.dough = Dough::Missed;
                s.mix = Mix::default();
                s.press = 1.0;
                s.radius *= 0.9;
            } else if start <= clock {
                let sung = if clock <= end || b.pumped.is_some() || b.swelling().is_some() {
                    1.0 + b.glow() as f32 + swell
                } else {
                    0.45
                };
                s.glow = glow(song.theme, mix.tier, sung);
                s.emit = (0.12 * b.glow() as f32 + 0.45 * swell).min(0.6);
                // The thumb: pressing as the voice hits, harder as the
                // dough surges, leaning to the side the voice is off its
                // note.
                let (hits, lean) = press(song, word.line, word.time, clock);
                s.thumb = hits * (0.5 + 0.5 * pushed.surge);
                s.lean = lean;
            }
            shown.push(s);
        }
        (shown, bursts)
    }
}

/// Where text `width` across sits on a word's middle line `shape` (made from its
/// left, at 0, `long` across): its left, on the flattest stretch
/// ([`Snake::flattest`], half a radius in from the ends).
fn text_on(shape: &Snake, (long, width): (f32, f32)) -> f32 {
    let inset = shape.radius * 0.5;
    shape.flattest(width, (inset, long - inset))
}

/// Line `l`'s word `w`'s text in `song` (none where it has none).
pub(super) fn word_text<'a>(song: &Song<'a>, l: usize, w: usize) -> &'a str {
    song.sung
        .get(l)
        .and_then(|line| line.words.get(w))
        .map_or("", |w| w.text.as_str())
}

#[cfg(test)]
mod tests {
    use crate::core::singing::Singing;
    use crate::gui::stage::gpu::{Shape, StageFrame};
    use crate::gui::stage::{Song, Stage};
    use crate::view::karaoke::KaraokePicture;

    /// A song of one short word, "my", gliding up from one note to
    /// another as long, its singing ready.
    fn glide() -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        let line = jodel_lyrics::Line {
            words: vec![jodel_lyrics::Word {
                start: Some(1.0),
                end: Some(1.4),
                confidence: 0.9,
                ..jodel_lyrics::Word::new("my")
            }],
            ..jodel_lyrics::Line::default()
        };
        let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
            lines: vec![line],
            source: jodel_lyrics::Source::Unknown,
            timing: jodel_lyrics::Timing::default(),
        });
        let mut melody = jodel_rhythm::waveform::Melody {
            cents: vec![0; 300],
            sure: vec![0; 300],
        };
        for i in 100..140 {
            melody.cents[i] = if i < 120 { 6000 } else { 6700 };
            melody.sure[i] = 255;
        }
        let mut singing = Singing::default();
        let notes = crate::core::singing::melodic(&melody);
        singing.prepare(std::path::Path::new("a"), &lyrics, &notes);
        (singing, lyrics)
    }

    /// The word's label in `frame`, each glyph where it is from its
    /// string's left (across) and down.
    fn text_in_string(frame: &StageFrame) -> Vec<(f32, f32)> {
        let strings: Vec<_> = (frame.instances.iter())
            .filter(|i| i.is(Shape::Dough))
            .collect();
        let [string] = strings[..] else {
            panic!("one string: {}", strings.len());
        };
        let left = string.quad[0];
        (frame.instances.iter())
            .filter(|i| i.is(Shape::DoughInk) && i.shape[3] == 1.0)
            .map(|i| (i.quad[0] - left, i.quad[1]))
            .collect()
    }
    /// A word's text sits in the same place in its string every frame as
    /// the string scrolls across the window, at any frame rate: a glide (the
    /// word's two notes as long) is as flat at its two ends, and where its
    /// text goes is not left to how the window's pixels round, frame by
    /// frame (it jumped from one end to the other and back).
    #[test]
    fn a_word_s_text_stays_put_in_its_string_as_it_scrolls() {
        let (singing, lyrics) = glide();
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(3.0));
        let picture = KaraokePicture {
            bar: 5.0 / 24.0,
            reach: 0.0,
            lines: Vec::new(),
            count: None,
            cue: None,
            controls: None,
            next: None,
            before: Vec::new(),
            moved: 1.0,
            score: None,
            result: None,
        };
        for (w, h, fps) in [(1600.0, 900.0, 60.0), (1512.0, 982.0, 120.0)] {
            let mut stage = Stage::default();
            let mut first: Option<Vec<(f32, f32)>> = None;
            // From coming in on the right to the playhead.
            let frames = (3.0 * fps) as usize;
            for f in 0..frames {
                let now = -2.0 + f as f64 / fps;
                let frame = stage.frame(&song, &picture, (0.0, 0.0, w, h), now, 1.0 / fps as f32);
                let text = text_in_string(&frame);
                assert!(!text.is_empty(), "{w}x{h} at {now:.3}: its text");
                let first = first.get_or_insert_with(|| text.clone());
                let moved = (first.iter().zip(&text))
                    .map(|(a, b)| (a.0 - b.0).abs().max((a.1 - b.1).abs()))
                    .fold(0.0, f32::max);
                assert!(
                    text.len() == first.len() && moved < 0.01,
                    "{w}x{h} at {now:.3}: its text moved {moved} px in its string, \
                     {first:?} then {text:?}"
                );
            }
        }
    }

    /// A song of one long word, "streeetch", sung from 1 s to 5 s over two
    /// notes (C4 then D4), its singing ready.
    fn stretch() -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        let line = jodel_lyrics::Line {
            words: vec![jodel_lyrics::Word {
                start: Some(1.0),
                end: Some(5.0),
                confidence: 0.9,
                ..jodel_lyrics::Word::new("streeetch")
            }],
            ..jodel_lyrics::Line::default()
        };
        let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
            lines: vec![line],
            source: jodel_lyrics::Source::Unknown,
            timing: jodel_lyrics::Timing::default(),
        });
        let mut melody = jodel_rhythm::waveform::Melody {
            cents: vec![0; 800],
            sure: vec![0; 800],
        };
        for i in 100..500 {
            melody.cents[i] = if i < 300 { 6000 } else { 6200 };
            melody.sure[i] = 255;
        }
        let mut singing = Singing::default();
        let notes = crate::core::singing::melodic(&melody);
        singing.prepare(std::path::Path::new("a"), &lyrics, &notes);
        (singing, lyrics)
    }

    /// A long word sung on its note from its start counts early, but its
    /// push follows the playhead, eased: never more than [`super::LEAD`]
    /// ahead of it and never going back; once it counts and is under way,
    /// resting [`super::REST`] ahead of the playhead with a surge's squish
    /// on top, the cap hardly ever holding it; reaching the word's end only
    /// once the playhead has; seeking back starts it over from where the
    /// playhead is, nothing left ahead.
    #[test]
    fn a_long_word_is_pushed_just_ahead_of_the_playhead() {
        use super::{push, LEAD, REST, SURGE_AHEAD};
        use crate::dough::push::Stir;
        use crate::gui::stage::Lane;
        let (mut singing, lyrics) = stretch();
        let area = (0.0, 0.0, 1600.0, 900.0);
        let mut stage = Stage::default();
        let (mut heard, mut last) = (0u32, 0.0f32);
        let (mut counted, mut middle, mut full) = (false, false, false);
        let (mut steady, mut resting, mut capped) = (0, 0, 0);
        // Sung through, then from a seek back to 2.5 s on to its end.
        let first = 30..=320;
        let seek_at = first.clone().count();
        let times = first.chain(150..=320).map(|f| f as f64 / 60.0);
        for (k, now) in times.enumerate() {
            if k == seek_at {
                // The seek back: heard again from there.
                heard = (now * 100.0).floor() as u32;
                last = 0.0;
            }
            while f64::from(heard) / 100.0 <= now {
                let t = f64::from(heard) / 100.0;
                singing.hear(t, singing.word_at(t).map(|(_, c)| c as f32));
                heard += 1;
            }
            let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(8.0));
            let lane = Lane::new(area, now);
            let words = stage.lay_words(&song, &lane, (now - 10.0, now + 10.0));
            let (shown, _) = stage.shown_words(&song, (&lane, (0.0, area.2)), &words, (now, None));
            let Some(s) = shown.first() else {
                assert!(now > 5.0, "{now:.3}: it shows until it bursts");
                continue;
            };
            let word = &words.laid[s.word];
            let snake = &word.snake;
            let r = snake.radius;
            let length = snake.along(snake.points[snake.points.len() - 1].0) / r;
            let head = snake.along(lane.head) / r;
            let at = |front: f32| Stir::progress_at(length, front);
            let p = s.progress;
            assert!(p >= last - 1e-6, "{now:.3}: it went back, {last} to {p}");
            last = p;
            assert!(p <= at(head + LEAD) + 1e-5, "{now:.3}: ahead");
            let mut bubbles = crate::gui::stage::shapes::pop::Bubbles::new(&singing, now);
            let b = bubbles.liquid(true, 0, 0).expect("its bubble");
            counted |= b.pops_at.is_some() && now < 1.6;
            if head > 0.0 && head < length {
                assert!(p < at(length), "{now:.3}: at its end early");
                middle |= (head / length - 0.5).abs() < 0.05;
            }
            // Counted, under way and clear of the word's end: where it
            // rests, give or take a surge.
            let u = (lane.head - word.x.0) / lane.pps;
            if b.full() && u > 6.0 * super::EASE as f32 && head < length - 3.0 {
                let seed = crate::view::bubbles::seed(0, 0);
                let pushed = push(word, (lane.head, lane.pps), None, seed);
                assert!((pushed.progress - p).abs() < 1e-6, "{now:.3}: as shown");
                let ahead = pushed.front - head;
                assert!(
                    ahead > REST - 0.1 && ahead < REST + 2.0 * SURGE_AHEAD,
                    "{now:.3}: {ahead:.3} ahead"
                );
                if pushed.surge < 0.02 {
                    assert!((ahead - REST).abs() < 0.1, "{now:.3}: resting {ahead:.3}");
                    resting += 1;
                }
                capped += usize::from(ahead >= LEAD - 1e-4);
                steady += 1;
            }
            if head > length + 1.0 {
                full |= p >= at(length);
            }
        }
        assert!(counted && middle && full, "{counted} {middle} {full}");
        assert!(
            steady > 200 && resting > 5,
            "{steady} frames, {resting} resting"
        );
        assert!(capped == 0, "the cap held {capped} of {steady} frames");
    }

    /// The press follows the voice over the last moment: sung above the
    /// note it leans up, below it down, on it hardly at all; far off it
    /// leans all the way and no further; silent, no press and no lean.
    #[test]
    fn the_press_leans_to_the_side_the_voice_is_off() {
        let (_, lyrics) = stretch();
        let pressed = |off: Option<f32>| {
            let (mut singing, _) = stretch();
            // On the note, then off it for the last moment (held off for
            // long, the singing takes it for the singer's key).
            for f in 100..=200 {
                let t = f64::from(f) / 100.0;
                let c = singing.word_at(t).map(|(_, c)| c as f32);
                let off = if f < 180 { Some(0.0) } else { off };
                singing.hear(t, c.zip(off).map(|(c, o)| c + o));
            }
            let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(8.0));
            super::press(&song, 0, (1.0, 5.0), 2.0)
        };
        let (hits, on) = pressed(Some(0.0));
        assert!(hits > 0.9 && on.abs() < 0.05, "on the note: {hits} {on}");
        let (_, up) = pressed(Some(80.0));
        assert!((0.2..0.7).contains(&up), "above: {up}");
        let (_, down) = pressed(Some(-80.0));
        assert!((-0.7..-0.2).contains(&down), "below: {down}");
        let (_, far) = pressed(Some(250.0));
        assert!((0.95..=1.0).contains(&far), "far above: {far}");
        assert_eq!(pressed(None), (0.0, 0.0), "silent");
    }

    /// A word sung seven seconds, longer than the lane behind the
    /// playhead: its string is seen to its end, cut where the lane's felt
    /// ends on the left (its left long gone past it), until its right end
    /// too has gone off the window.
    #[test]
    fn a_word_longer_than_the_lane_behind_is_seen_to_its_end() {
        let line = jodel_lyrics::Line {
            words: vec![jodel_lyrics::Word {
                start: Some(1.0),
                end: Some(8.0),
                confidence: 0.9,
                ..jodel_lyrics::Word::new("caaa")
            }],
            ..jodel_lyrics::Line::default()
        };
        let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
            lines: vec![line],
            source: jodel_lyrics::Source::Unknown,
            timing: jodel_lyrics::Timing::default(),
        });
        let mut melody = jodel_rhythm::waveform::Melody {
            cents: vec![0; 1000],
            sure: vec![0; 1000],
        };
        // Two notes (a line has two at least).
        for i in 100..800 {
            melody.cents[i] = if i < 450 { 6000 } else { 6200 };
            melody.sure[i] = 255;
        }
        let mut singing = Singing::default();
        let notes = crate::core::singing::melodic(&melody);
        singing.prepare(std::path::Path::new("a"), &lyrics, &notes);
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(10.0));
        let picture = KaraokePicture {
            bar: 5.0 / 24.0,
            reach: 0.0,
            lines: Vec::new(),
            count: None,
            cue: None,
            controls: None,
            next: None,
            before: Vec::new(),
            moved: 1.0,
            score: None,
            result: None,
        };
        let strings = |now: f64| {
            let area = (0.0, 0.0, 1600.0, 900.0);
            let frame = Stage::default().frame(&song, &picture, area, now, 1.0 / 60.0);
            (frame.instances.iter())
                .filter(|i| i.is(Shape::Dough))
                .map(|t| t.quad[0])
                .collect::<Vec<f32>>()
        };
        let [left] = strings(7.9)[..] else {
            panic!("its string near its end: {:?}", strings(7.9));
        };
        assert!((20.0..80.0).contains(&left), "cut at its left: {left}");
        assert!(strings(20.0).is_empty(), "gone once its end is");
    }
}
