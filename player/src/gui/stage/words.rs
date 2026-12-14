//! The words on the stage's lane: each a string of dough through its
//! notes ([`super::shapes::snake::Snake`], [`super::shapes::dough`]: a
//! one-note word a straight piece of clay), laid out once for the whole
//! song ([`Layout`]: only the lane moves under them as it plays), in time
//! one after another (each starts when it is sung, a tiny word given room
//! by its neighbours, whichever line each is in, none more than
//! [`room::SHIFT_MOST`] off wherever the lane is fast enough for that, and
//! lasts as long as it is sung, up to a little before the next word
//! starts, or as its text, made smaller to fit before the next word down
//! to [`SMALLEST_TEXT`] of its size, or a circle, whichever is longest),
//! its label on its flattest stretch. The lane runs at its usual speed
//! where the pills fit so, and through a section of the song too dense for
//! that at the one speed the section needs, never more than
//! [`room::FASTEST`] times the usual, ramping up before it and down after
//! it ([`room`]): the song's [`LaneMap`], made once with its layout
//! ([`Stage::song_lane`]). With the game on each shows as its
//! bubble ([`super::shapes::pop`]) has it ([`Stage::shown_words`]): the
//! singing pushing the song's pushed dough in as it fills, the playhead
//! pushing a wave of it on ahead of the singer's bead ([`front`]: a thumb
//! pressing on, leaning as the voice is off its note), held full thicker
//! and glowing, swelling as it overfills, bursting into clay beads and
//! felt confetti ([`super::crumbs`]), grey and squashed once missed.

mod front;
mod room;

use std::collections::HashMap;
use std::sync::Arc;

use iced::Color;

use super::super::big_text::Face;
use super::gpu::{Instance, StageFrame};
use super::shapes::dough::{Make, Piece};
use super::shapes::pop::{self, Laid};
use super::shapes::snake::Snake;
use super::{clip, Lane, LaneBox, LaneMap, Song, Stage};
use crate::core::singing::Heard;
use crate::dough::Pair;
use crate::tiers::Tier;
use front::{push, voice_press};

/// A plain segment leaves the text
/// treatment slot zero at every zoom and for either lane direction.
fn interval_marker(x0: f32, x1: f32, y: f32, r: f32, colour: [f32; 4]) -> Instance {
    let mid = (x0 + x1) * 0.5;
    let half = ((x1 - x0).abs() * 0.5 - r).max(0.5);
    super::segment((mid - half, y), (mid + half, y), r, colour, [0.; 4], 0.)
}

/// The least a word's text is made, a share of its size, to fit before
/// the next word.
const SMALLEST_TEXT: f32 = 0.75;

/// The air left between a pill and the next word's, a share of a pill's
/// height.
const GAP: f32 = 0.15;

/// A word laid on the lane: its line and word, when it is sung (from, to:
/// its fill, notes and scoring keep to these), when its left is on the
/// lane (its pill's start, near its singing ([`room`]):
/// the playhead meets it then, the push runs on from it), where it is
/// across (its start and end: its left and right, its right and left on a
/// lane running right to left), its middle line, its text's size and
/// width, and where its text sits along it (from its start: [`text_on`]).
pub(super) struct Word {
    pub line: usize,
    pub word: usize,
    pub time: (f64, f64),
    pub left: f64,
    pub x: (f32, f32),
    pub snake: Snake,
    pub px: f32,
    pub text_at: f32,
    pub text_wide: f32,
}

impl Word {
    /// Where across `t` (seconds into the song) is along it on `lane` (the
    /// song's): its share of its sung time on the lane over all of it.
    pub fn across(&self, lane: &Lane, t: f64) -> f32 {
        self.x.0 + lane.map.share(self.time, t) * (self.x.1 - self.x.0)
    }

    /// Where its label's left is across: [`Word::text_at`] on from its
    /// start, the way the lane runs.
    pub fn label_left(&self) -> f32 {
        if self.x.1 < self.x.0 {
            self.x.0 - self.text_at - self.text_wide
        } else {
            self.x.0 + self.text_at
        }
    }

    /// Its middle line's middle.
    pub fn centre(&self) -> (f32, f32) {
        self.snake.centre()
    }

    /// Its own number in the song: its line's and its word's.
    pub fn key(&self) -> u64 {
        (self.line as u64) << 24 | self.word as u64
    }
}

/// The words laid out, by line and word: the song's whole [`Layout`] where
/// the lane is this frame.
#[derive(Default)]
pub(super) struct Words {
    pub laid: Vec<Word>,
    pub at: Arc<HashMap<(usize, usize), usize>>,
}

/// A word's pill as the song's [`Layout`] lays it, once: its line and
/// word, when it is sung, when its left is on the lane (seconds into the
/// song), how long it is across, its middle line from its own left, its
/// text's size and where its text sits along it.
struct Pill {
    line: usize,
    word: usize,
    time: (f64, f64),
    left: f64,
    long: f32,
    shape: Snake,
    px: f32,
    text_at: f32,
    text_wide: f32,
}

/// A song's words laid out once, all of them, for a lane's size and zoom:
/// what they were laid from ([`fingerprint`]), where each moment of the
/// song lies on the lane ([`LaneMap`]: zoomed, and at the zoom of none),
/// and each word's pill, in the order they are sung. While the song plays
/// only the lane moves under them ([`Layout::place`]).
pub(super) struct Layout {
    of: Option<u64>,
    map: LaneMap,
    song_map: LaneMap,
    /// Whether the song runs right to left ([`crate::gui::bidi::rtl_song`]).
    rtl: bool,
    pills: Vec<Pill>,
    at: Arc<HashMap<(usize, usize), usize>>,
}

impl Default for Layout {
    fn default() -> Layout {
        Layout {
            of: None,
            map: LaneMap::steady(1.0),
            song_map: LaneMap::steady(1.0),
            rtl: false,
            pills: Vec::new(),
            at: Arc::default(),
        }
    }
}

impl Layout {
    /// Whether its song runs right to left.
    pub(super) fn rtl(&self) -> bool {
        self.rtl
    }

    /// What it was laid out from ([`fingerprint`]; none: nothing yet).
    pub(super) fn of(&self) -> Option<u64> {
        self.of
    }

    /// Every pill where `lane` (the song's: [`Stage::song_lane`]) is now,
    /// into `out` (its buffers kept).
    fn place(&self, lane: &Lane, out: &mut Words) {
        debug_assert!(lane.map == self.map, "the song's lane");
        out.at = Arc::clone(&self.at);
        out.laid.truncate(self.pills.len());
        for (k, pill) in self.pills.iter().enumerate() {
            let x0 = lane.x(pill.left);
            if out.laid.len() == k {
                out.laid.push(Word {
                    line: 0,
                    word: 0,
                    time: (0.0, 0.0),
                    left: 0.0,
                    x: (0.0, 0.0),
                    snake: Snake {
                        points: Vec::with_capacity(pill.shape.points.len()),
                        radius: 0.0,
                    },
                    px: 0.0,
                    text_at: 0.0,
                    text_wide: 0.0,
                });
            }
            let word = &mut out.laid[k];
            (word.line, word.word, word.time, word.left) =
                (pill.line, pill.word, pill.time, pill.left);
            word.x = (x0, lane.on(x0, pill.long));
            word.snake.points.clear();
            let down = lane.down;
            (word.snake.points).extend(
                pill.shape
                    .points
                    .iter()
                    .map(|&(x, y)| (lane.on(x0, x), y + down)),
            );
            word.snake.radius = pill.shape.radius;
            (word.px, word.text_at, word.text_wide) = (pill.px, pill.text_at, pill.text_wide);
        }
    }
}

/// Whether `word` is a guide Edit Mode lays for a word the aligner left
/// out ([`crate::core::lyric_edit::guide`]): its times only a place to
/// drag it from.
fn guide_word(song: &Song, word: &Word) -> bool {
    song.sung
        .get(word.line)
        .and_then(|l| l.words.get(word.word))
        .is_some_and(|w| w.omitted)
}

/// What `song`'s words are laid from on `lane`: every note (its line,
/// word, times and height) and every word's text, and the lane's size
/// (its usual pixels a second, a pill's height, the band), its `zoom`, and
/// whether Edit Mode lays its guides; not where the lane is.
fn fingerprint(song: &Song, lane: &Lane, zoom: f64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in [lane.map.base(), lane.pill, lane.band.0, lane.band.1] {
        v.to_bits().hash(&mut h);
    }
    zoom.to_bits().hash(&mut h);
    for (l, notes) in song.singing.notes.lines.iter().enumerate() {
        l.hash(&mut h);
        for n in &notes.notes {
            (
                n.word,
                n.start.to_bits(),
                n.end.to_bits(),
                n.height.to_bits(),
            )
                .hash(&mut h);
        }
    }
    let editing = song.editing().is_some();
    editing.hash(&mut h);
    for line in &song.sung {
        line.words.len().hash(&mut h);
        for (k, w) in line.words.iter().enumerate() {
            if editing {
                crate::core::lyric_edit::guide(line, k)
                    .map(|(a, b)| (a.to_bits(), b.to_bits()))
                    .hash(&mut h);
            }
            w.text.hash(&mut h);
        }
    }
    h.finish()
}

/// How far a word's dough reaches from its middle line at most, a share of
/// its string's radius: swollen its most ([`super::shapes::dough::SWOLLEN`]),
/// held full, pumped its most ([`crate::view::bubbles::pump`]) and
/// overfilling, squashed onto the lane ([`super::crumbs::SQUASH`]).
const SWELLS: f32 = super::shapes::dough::SWOLLEN
    * (1.0 + (crate::view::bubbles::PUMP + crate::view::bubbles::BREATH) as f32)
    * (1.0 + super::crumbs::SQUASH.0);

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

    /// The pills as the flights keep off them ([`crate::gui::fx::flight::Pills`]):
    /// each word's box (its string's, as thick as it swells at most) where
    /// `lane` is now, showing from `inside.0` to `inside.1` across, laid
    /// out from `layout` ([`Layout::of`]).
    pub fn pills(
        &self,
        lane: &Lane,
        inside: (f32, f32),
        layout: Option<u64>,
    ) -> crate::gui::fx::flight::Pills {
        use crate::gui::fx::flight::{Pills, LONGEST};
        let each = self.laid.iter().map(|w| {
            let [x0, y0, x1, y1] = w.snake.bounds();
            let r = w.snake.radius * SWELLS;
            (w.key(), [x0 - r, y0 - r, x1 + r, y1 + r])
        });
        Pills::new((lane, inside, layout.unwrap_or(0)), LONGEST, each)
    }

    /// Where the singer's frame `h` is drawn down the lane: at the voice's
    /// own pitch, drawn towards its word's string the nearer it is to the
    /// note ([`PULL`] of the way when right on it, none [`PULL_REACH`] off
    /// or more); none off the notes or the words laid.
    pub fn y_of(&self, song: &Song, lane: &Lane, h: &Heard) -> Option<f32> {
        let l = h.line?;
        let notes = song.singing.notes.lines.get(l)?;
        let k = (notes.notes.iter()).position(|n| h.t >= n.start && h.t < n.end)?;
        let n = &notes.notes[k];
        let word = self.get(l, n.word)?;
        // A hit's pitch is drawn on its note: the voice is the note and how
        // far off it was.
        let off = h.off.unwrap_or(0.0);
        let voice = if h.hit { h.cents + off } else { h.cents };
        let own = lane.y(song.singing.notes.lane_height(l, k, voice)?);
        let string = word.snake.y_at(word.across(lane, h.t));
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
/// Text `px` high made `fit` of its size, in steps of two pixels (so
/// that the atlas keeps few sizes).
fn text_size(px: f32, fit: f32) -> f32 {
    ((px * fit) / 2.0).floor().max(4.0) * 2.0
}

impl Stage {
    /// The lane for `song` in the window's `area` at `now` (seconds into
    /// the song): the one every part of the stage goes by, its moments
    /// where the song's [`LaneMap`] lays them, made once with its words'
    /// layout ([`Stage::lay_song`]), laid again only when its notes, its
    /// words' text, the lane's size or its zoom change; never as it plays
    /// or seeks. Edit Mode's lane is this one, zoomed by Inspect about the
    /// time it holds at the playhead ([`Song::editing`], [`super::Axis`]): at
    /// 1×, following the playhead, Karaoke mode's exactly. In Edit Mode
    /// its glass reaches further down for the labels' band
    /// ([`super::edit::label_foot`]), the words' band as it is; while
    /// Inspect is open the whole lane is moved down under its panels
    /// ([`Song::under`], [`Lane::lowered`]), laid and sized as it is.
    pub(super) fn song_lane(&mut self, song: &Song, area: (f32, f32, f32, f32), now: f64) -> Lane {
        let usual = Lane::new(area, now);
        let zoom = song.editing().unwrap_or(super::Zoom {
            by: 1.0,
            held: None,
        });
        let of = fingerprint(song, &usual, zoom.by);
        if self.layout.of != Some(of) {
            self.layout = self.lay_song(song, &usual, zoom.by);
            self.layout.of = Some(of);
        }
        let lane = Lane {
            map: self.layout.map.clone(),
            ..usual
        }
        .facing(self.layout.rtl, area);
        let song_map = super::SongMap {
            map: self.layout.song_map.clone(),
            head: lane.head,
            dir: lane.dir,
        };
        let head = super::Axis::of(&song_map, zoom, now).x(now);
        self.song_map = Some(song_map);
        let lane = Lane { head, ..lane };
        // While Inspect is open, moved down under its panels: the same lane.
        let lane = match song.under {
            Some(top) => lane.lowered(top),
            None => lane,
        };
        Lane {
            foot: super::edit::label_foot(song, &lane, area),
            ..lane
        }
    }

    /// `song`'s lane laid for the window's `area` at `now`, as the next
    /// frame lays it ([`Stage::song_lane`]): for what goes by it before the
    /// stage is drawn ([`Stage::song_map`]).
    pub fn lay_lane(&mut self, song: &Song, area: (f32, f32, f32, f32), now: f64) {
        self.song_lane(song, area, now);
    }

    /// The song's lane as the last frame laid it, unzoomed: what Edit
    /// Mode's time map is made from ([`super::Axis`]); none before.
    pub fn song_map(&self) -> Option<&super::SongMap> {
        self.song_map.as_ref()
    }

    /// The song's words where `lane` (its own: [`Stage::song_lane`]) is
    /// now: laid out once for the whole song, this frame only moving them
    /// with the lane (into the buffers the frame before gave back:
    /// [`Stage::keep_words`]).
    pub(super) fn lay_words(&mut self, lane: &Lane) -> Words {
        let mut out = std::mem::take(&mut self.placed);
        self.layout.place(lane, &mut out);
        out
    }

    /// The least a pill of `text` is long with its text `px` high, its
    /// ends `pad` round, `p` high: never shorter than a circle.
    fn least(&mut self, text: &str, px: f32, pad: f32, p: f32) -> f32 {
        (self.measure(Face::BUBBLE, text, px) + 2.0 * pad).max(p)
    }

    /// `words` given back once the frame is done with them: their buffers
    /// taken again by the next frame.
    pub(super) fn keep_words(&mut self, words: Words) {
        self.placed = words;
    }

    /// All of `song`'s words laid out on `lane`'s size, their strings `p`
    /// thick, in the order they start (whichever line each is in), each
    /// starting when it is sung or as near as its neighbours' room for its
    /// pill, its text at its smallest, and [`GAP`] lets it
    /// ([`room::make_room`]), as long as it is sung (up to [`GAP`] before
    /// the next word) or as its text needs, its text made smaller to fit
    /// before the next word: the whole song in view, so no word's place,
    /// length, bends or label ever depend on which words show. The lane
    /// runs at its usual speed where the pills fit so; through a section
    /// that cannot, at the least speed at which it does, up to
    /// [`room::FASTEST`] times the usual: the song's [`LaneMap`]. Zoomed
    /// `zoom` times (Edit Mode's Inspect: 1 else), the pills are laid on
    /// that map `zoom` times as wide, from the same starts. In Edit Mode a
    /// guide for each word the aligner left out is laid after, from its own
    /// time on that map, moving none of the song's pills.
    fn lay_song(&mut self, song: &Song, lane: &Lane, zoom: f64) -> Layout {
        let p = lane.pill;
        let text_px = (p * 0.56).round().max(9.0);
        let smallest = text_size(text_px, SMALLEST_TEXT);
        let pad = p * 0.34;
        let gap = p * GAP;
        let singing = song.singing;
        // Each word with notes: its line, word and sung time.
        let mut words: Vec<(usize, usize, f64, f64)> = Vec::new();
        for (l, notes) in singing.notes.lines.iter().enumerate() {
            for n in &notes.notes {
                match words.last_mut() {
                    Some(wd) if wd.0 == l && wd.1 == n.word => wd.3 = wd.3.max(n.end),
                    _ => words.push((l, n.word, n.start, n.end)),
                }
            }
        }
        words.sort_by(|a, b| a.2.total_cmp(&b.2));
        // Where each pill starts, a tiny word given room by its
        // neighbours, and where the lane must run faster ([`room`]).
        let base = lane.map.base();
        let needs: Vec<(f64, f32)> = (words.iter())
            .map(|&(l, w, start, _)| {
                (
                    start,
                    self.least(pill_text(song, l, w), smallest, pad, p) + gap,
                )
            })
            .collect();
        let room = room::make_room(&needs, base);
        let song_map = LaneMap::new(base, &room.stretches);
        // Zoomed (Edit Mode's Inspect), the same room and stretches, every
        // point of the lane `zoom` times as far.
        let map = song_map.scaled(zoom as f32);
        let mut words: Vec<(usize, usize, f64, f64, f64)> = (words.iter().zip(&room.starts))
            .map(|(&(l, w, start, end), &left)| (l, w, start, end, left))
            .collect();
        words.sort_by(|a, b| a.4.total_cmp(&b.4));
        // In Edit Mode, a guide for each word the aligner left out, laid
        // after the song's words on the map they made, from its own time:
        // given no room and taking none (it may overlap them), so the
        // song's pills are Karaoke mode's whatever is left out.
        let sung = words.len();
        if song.editing().is_some() {
            for (l, line) in song.sung.iter().enumerate() {
                for w in 0..line.words.len() {
                    if let Some((a, b)) = crate::core::lyric_edit::guide(line, w) {
                        words.push((l, w, a, b, a));
                    }
                }
            }
        }
        let lefts: Vec<f64> = words[..sung].iter().map(|w| w.4).collect();
        let mut pills = Vec::with_capacity(words.len());
        let mut at = HashMap::with_capacity(words.len());
        for (k, &(l, w, start, end, left)) in words.iter().enumerate() {
            let text = pill_text(song, l, w);
            // The next of the song's words (a guide's: the first after it).
            let next = match k {
                k if k < sung => lefts.get(k + 1).copied(),
                _ => lefts.get(lefts.partition_point(|&x| x <= left)).copied(),
            }
            .unwrap_or(f64::INFINITY);
            let room = map.span(left, next) - gap;
            let mut px = text_px;
            let mut width = self.measure(Face::BUBBLE, text, px);
            if width + 2.0 * pad > room {
                let fit = ((room - 2.0 * pad) / width.max(1.0)).clamp(SMALLEST_TEXT, 1.0);
                px = text_size(text_px, fit);
                width = self.measure(Face::BUBBLE, text, px);
                // The size's rounding may leave it a little long: smaller,
                // in the same steps, down to the smallest.
                while width + 2.0 * pad > room && px > smallest {
                    px -= 2.0;
                    width = self.measure(Face::BUBBLE, text, px);
                }
            }
            let least = (width + 2.0 * pad).max(p);
            // Its end: when sung, but a gap before the next word starts on
            // the lane, and at least as far on as its text needs.
            let before_next = if next.is_finite() {
                next - map.took(next, gap)
            } else {
                next
            };
            let t1 = (left + (end - start))
                .min(before_next)
                .max(left - map.took(left, -least));
            // As long as its times say, on the lane.
            let long = map.span(left, t1);
            // Through its notes, each at its own height: made from its own
            // left, its text placed on it there; each frame moves it to
            // where it is. So both come out the same every frame as it
            // scrolls: on the window's pixels, rounding alone would choose
            // between two stretches as flat (a glide's two ends) and its
            // text jump from one to the other and back.
            let share = |t: f64| map.share((start, end), t);
            let notes = &singing.notes.lines[l].notes;
            // Each at its section's scale ([`Notes::lane_height`]).
            let height = |k: usize, c: f64| singing.notes.lane_height(l, k, c).unwrap_or(0.0);
            let mut through: Vec<(f32, f32, f32)> = (notes.iter().enumerate())
                .filter(|(_, n)| n.word == w)
                .map(|(k, n)| {
                    let (a, b) = (share(n.start), share(n.end));
                    (a * long, b * long, lane.y(height(k, n.cents)))
                })
                .collect();
            if through.is_empty() {
                through.push((0., long, lane.y(0.)));
            }
            if let Some(first) = through.first_mut() {
                first.0 = 0.0;
            }
            if let Some(last) = through.last_mut() {
                last.1 = long;
            }
            let shape = Snake::through(&through, (0.0, long), p / 2.0);
            at.insert((l, w), pills.len());
            pills.push(Pill {
                line: l,
                word: w,
                time: (start, end),
                left,
                long,
                text_at: text_on(&shape, (long, width)),
                text_wide: width,
                shape,
                px,
            });
        }
        Layout {
            of: None,
            map,
            song_map,
            rtl: crate::gui::bidi::rtl_song(
                song.sung
                    .iter()
                    .flat_map(|l| &l.words)
                    .map(|w| w.text.as_str()),
            ),
            pills,
            at: Arc::new(at),
        }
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
                    label: Some(word.label_left()),
                };
                let label = if word.px > 0. {
                    pill_text(song, word.line, word.word)
                } else {
                    ""
                };
                (make, label, word.px.max(1.))
            })
            .collect();
        let mut frame = StageFrame::default();
        self.dough_words(&mut frame, &makes);
        if song.editing().is_some() {
            self.timing_rail(song, (lane, window), words, (clock, &pair), &mut frame);
        }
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

    /// Edit Mode's timing rail along the foot of the words' band, over its
    /// labels' ([`super::edit::label_band`]): under
    /// each word of `words` whose pill does not show its sung time (a guide
    /// for a word left out, or a pill its text made longer than it is
    /// sung), that time, on the lane's map (the word sung at `clock` in the
    /// pushed dough of `pair`, else in its unsung), into `frame`. Culled by
    /// the sung time, never the pill, in the window `(x, w)` across.
    fn timing_rail(
        &self,
        song: &Song,
        (lane, window): (&Lane, (f32, f32)),
        words: &Words,
        (clock, pair): (f64, &Pair),
        frame: &mut StageFrame,
    ) {
        let y = super::edit::label_band(lane).0 - lane.pill * 0.16;
        let r = (lane.pill * 0.027).max(0.75);
        for word in &words.laid {
            let (a, b) = word.time;
            let (x0, x1) = (lane.x(a), lane.x(b));
            if x0.max(x1) < window.0 || x0.min(x1) > window.0 + window.1 {
                continue;
            }
            let true_to_time = (word.left - a).abs() < 0.05
                && (word.x.1 - x1).abs() < (lane.x(b + 0.1) - x1).abs();
            if !guide_word(song, word) && true_to_time {
                continue;
            }
            let now = (a..b).contains(&clock);
            let [red, green, blue] = if now { pair.pushed } else { pair.unsung };
            let colour = [red, green, blue, if now { 1. } else { 0.72 }];
            frame.instances.push(interval_marker(x0, x1, y, r, colour));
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
            let (x0, x1) = (word.x.0.min(word.x.1), word.x.0.max(word.x.1));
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
                key: word.key(),
                seed,
                radius: word.snake.radius,
                dough: if guide_word(song, word) {
                    Dough::Missed
                } else {
                    Dough::Song
                },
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
            let across = |t: f64| word.across(lane, t);
            let at = Laid {
                snake: &word.snake,
                ends: word.x,
                across: &across,
            };
            // The bubble's fill holds the push back until the word counts
            // (then it is full: the playhead alone leads).
            let fill = (!b.full()).then(|| pop::front(&b, &at));
            let pushed = push(word, lane, fill, seed);
            s.progress = pushed.progress;
            s.quality = quality(song, word.line, word.time, clock);
            // Overfilling, it swells and squashes onto the lane (wider,
            // its clay pressed lower), as its burst's splat starts.
            let swell = b.swelling().unwrap_or(0.0) as f32;
            s.radius *= b.pump() as f32 * (1.0 + super::crumbs::SQUASH.0 * swell);
            s.press = super::crumbs::SQUASH.1 * swell;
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
                let voice = voice_press(song, word.line, word.time, clock);
                s.thumb = voice.hits * (0.5 + 0.5 * pushed.surge);
                s.lean = voice.lean;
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

/// Line `l`'s word `w`'s label on its pill: [`pill_label`] of its text.
fn pill_text<'a>(song: &Song<'a>, l: usize, w: usize) -> &'a str {
    pill_label(word_text(song, l, w))
}

/// A word's `text` as its pill shows it: the punctuation at its start and
/// end taken off (quotes, commas, stops, brackets, dashes and the like, in
/// any script), everything inside kept (contractions, hyphens, dashes,
/// letters and digits of every script). An apostrophe ending it straight
/// after a letter stays, as it marks a letter left out ("singin'"), unless
/// the word opened with a single quote, which it then closes ("'word'").
/// A word of punctuation alone keeps its text, so no pill is empty.
pub(super) fn pill_label(text: &str) -> &str {
    let inner = text.trim_start_matches(is_punctuation);
    let opened_single = text[..text.len() - inner.len()].contains(['\'', '\u{2018}']);
    let core = inner.trim_end_matches(is_punctuation);
    if core.is_empty() {
        return text;
    }
    let after = &inner[core.len()..];
    let elided = !opened_single
        && after.starts_with(['\'', '\u{2019}'])
        && core.chars().next_back().is_some_and(char::is_alphabetic);
    match after.chars().next() {
        Some(c) if elided => &inner[..core.len() + c.len_utf8()],
        _ => core,
    }
}

/// Whether `c` is in one of Unicode's punctuation categories (Pc, Pd, Ps,
/// Pe, Pi, Pf, Po), for the blocks lyrics are written in: ASCII, Latin-1,
/// Greek, Armenian, Hebrew, Arabic, Devanagari, Thai, General Punctuation,
/// the bracket blocks, CJK, the small and the full-width forms. Symbols
/// (`$`, `+`, `~`) and letter-like marks (the katakana long vowel `ー`)
/// are not.
fn is_punctuation(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation() && !"$+<=>^`|~".contains(c);
    }
    const RANGES: &[(u32, u32)] = &[
        (0xA1, 0xA1),
        (0xA7, 0xA7),
        (0xAB, 0xAB),
        (0xB6, 0xB7),
        (0xBB, 0xBB),
        (0xBF, 0xBF),
        (0x37E, 0x37E),
        (0x387, 0x387),
        (0x55A, 0x55F),
        (0x589, 0x58A),
        (0x5BE, 0x5BE),
        (0x5C0, 0x5C0),
        (0x5C3, 0x5C3),
        (0x5C6, 0x5C6),
        (0x5F3, 0x5F4),
        (0x60C, 0x60D),
        (0x61B, 0x61B),
        (0x61D, 0x61F),
        (0x66A, 0x66D),
        (0x6D4, 0x6D4),
        (0x964, 0x965),
        (0x970, 0x970),
        (0xE4F, 0xE4F),
        (0xE5A, 0xE5B),
        (0x2010, 0x2027),
        (0x2030, 0x2043),
        (0x2045, 0x2051),
        (0x2053, 0x205E),
        (0x207D, 0x207E),
        (0x208D, 0x208E),
        (0x2308, 0x230B),
        (0x2329, 0x232A),
        (0x2768, 0x2775),
        (0x27C5, 0x27C6),
        (0x27E6, 0x27EF),
        (0x2983, 0x2998),
        (0x29D8, 0x29DB),
        (0x29FC, 0x29FD),
        (0x2CF9, 0x2CFC),
        (0x2CFE, 0x2CFF),
        (0x2E00, 0x2E2E),
        (0x2E30, 0x2E4F),
        (0x2E52, 0x2E5D),
        (0x3001, 0x3003),
        (0x3008, 0x3011),
        (0x3014, 0x301F),
        (0x3030, 0x3030),
        (0x303D, 0x303D),
        (0x30A0, 0x30A0),
        (0x30FB, 0x30FB),
        (0xFE10, 0xFE19),
        (0xFE30, 0xFE52),
        (0xFE54, 0xFE61),
        (0xFE63, 0xFE63),
        (0xFE68, 0xFE68),
        (0xFE6A, 0xFE6B),
        (0xFF01, 0xFF03),
        (0xFF05, 0xFF0A),
        (0xFF0C, 0xFF0F),
        (0xFF1A, 0xFF1B),
        (0xFF1F, 0xFF20),
        (0xFF3B, 0xFF3D),
        (0xFF3F, 0xFF3F),
        (0xFF5B, 0xFF5B),
        (0xFF5D, 0xFF5D),
        (0xFF5F, 0xFF65),
    ];
    let c = c as u32;
    RANGES.iter().any(|&(a, b)| (a..=b).contains(&c))
}

#[cfg(test)]
mod tests {
    use super::{Snake, Word};

    #[test]
    fn interval_markers_are_plain_in_both_directions() {
        use crate::gui::fx::{Fx, Treat};
        for r in [0.75, 1., 2., 3., 5.] {
            for (a, b) in [(12., 80.), (80., 12.), (12., 12.)] {
                let m = super::interval_marker(a, b, 10., r, [1.; 4]);
                assert!(Fx::of_kind(m.params[0]).is_none() && Treat::of(&m).is_none());
                assert!(m.quad[0] < m.quad[2]);
            }
        }
    }
    use crate::core::singing::Singing;
    use crate::gui::stage::gpu::{Instance, Shape, StageFrame};
    use crate::gui::stage::{Lane, LaneMap, Song, Stage, Zoom};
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

    /// A pill's label loses the punctuation at its word's ends, everything
    /// inside kept, whatever the script; a word of punctuation alone keeps
    /// its text.
    #[test]
    fn a_pill_s_label_drops_the_punctuation_at_its_ends() {
        for (text, label) in [
            ("\"word\"", "word"),
            ("word,", "word"),
            ("\"word,\"", "word"),
            ("(word)", "word"),
            ("[word]!", "word"),
            ("«word»", "word"),
            ("\u{201c}word\u{201d}", "word"),
            ("\u{2018}word\u{2019}", "word"),
            ("'word'", "word"),
            ("word...", "word"),
            ("word?!", "word"),
            ("word:", "word"),
            ("word;", "word"),
            ("-word-", "word"),
            ("\u{2014}word\u{2014}", "word"),
            ("don't", "don't"),
            ("rock'n'roll,", "rock'n'roll"),
            ("Un-break", "Un-break"),
            ("G-Unit.", "G-Unit"),
            ("bub'", "bub'"),
            ("singin\u{2019},", "singin\u{2019}"),
            ("'cause", "cause"),
            ("1999!", "1999"),
            ("\u{300c}你好\u{300d}", "你好"),
            ("\u{300e}世界\u{300f}\u{3002}", "世界"),
            ("\u{ff08}ラーメン\u{ff09}\u{ff01}", "ラーメン"),
            ("スーパー", "スーパー"),
            ("Jean\u{2013}Luc,", "Jean\u{2013}Luc"),
            ("\u{201e}Grüße\u{201c}", "Grüße"),
            ("\u{201e}Häuser,\u{201c}", "Häuser"),
            ("\u{2014}", "\u{2014}"),
            ("...", "..."),
            ("\"!\"", "\"!\""),
            ("", ""),
        ] {
            assert_eq!(super::pill_label(text), label, "{text:?}");
        }
    }

    /// A word's pill shows it without its punctuation, laid out as the
    /// bare word would be, while the stage's lyric line keeps it.
    #[test]
    fn a_pill_drops_the_punctuation_its_lyric_line_keeps() {
        let picture = |lines| KaraokePicture {
            bar: 5.0 / 24.0,
            reach: 0.0,
            lines,
            count: None,
            cue: None,
            controls: None,
            next: None,
            before: Vec::new(),
            moved: 1.0,
            score: None,
            result: None,
        };
        let glyphs = |text: &str| {
            let (singing, lyrics) = sung(vec![vec![(text, 1.0, 1.6)]]);
            let lines: Vec<_> = lyrics.lines.iter().collect();
            let shown = crate::view::karaoke::timed_lines(&lines, 1.2).unwrap_or_default();
            let line = shown
                .iter()
                .find(|l| l.id == Some(0))
                .map(|l| l.text.clone());
            let song = Song::new(&singing, lines, Some(3.0));
            let mut stage = Stage::default();
            let frame = stage.frame(
                &song,
                &picture(shown),
                (0.0, 0.0, 1600.0, 900.0),
                0.5,
                1.0 / 60.0,
            );
            (text_in_string(&frame), stage.layout.pills[0].long, line)
        };
        let (bare, bare_long, _) = glyphs("Hey");
        let (marked, marked_long, line) = glyphs("\u{201e}Hey,\u{201c}");
        assert!(!bare.is_empty());
        assert!(
            marked == bare && marked_long == bare_long,
            "{marked:?} vs {bare:?}"
        );
        assert_eq!(line.as_deref(), Some("\u{201e}Hey,\u{201c}"));
    }

    /// A song of `lines` of words, each its text, start and end (seconds),
    /// its melody a new pitch every 80 ms, its singing ready.
    fn sung(lines: Vec<Vec<(&str, f64, f64)>>) -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        sung_but(lines, None)
    }

    /// [`sung`], line `l`'s word `w` (where given) left out by the aligner:
    /// untimed, so it has no notes.
    fn sung_but(
        lines: Vec<Vec<(&str, f64, f64)>>,
        omit: Option<(usize, usize)>,
    ) -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        let last = lines.iter().flatten().map(|w| w.2).fold(0.0, f64::max);
        let lines = (lines.into_iter())
            .map(|words| jodel_lyrics::Line {
                words: (words.into_iter())
                    .map(|(text, start, end)| jodel_lyrics::Word {
                        start: Some(start),
                        end: Some(end),
                        confidence: 0.9,
                        ..jodel_lyrics::Word::new(text)
                    })
                    .collect(),
                ..jodel_lyrics::Line::default()
            })
            .collect();
        let mut lyrics = jodel_lyrics::Lyrics {
            lines,
            source: jodel_lyrics::Source::Unknown,
            timing: jodel_lyrics::Timing::default(),
        };
        if let Some((l, w)) = omit {
            let word = &mut lyrics.lines[l].words[w];
            (word.start, word.end, word.omitted) = (None, None, true);
        }
        let lyrics = std::sync::Arc::new(lyrics);
        let frames = (last * 100.0) as usize + 200;
        let mut melody = jodel_rhythm::waveform::Melody {
            cents: vec![0; frames],
            sure: vec![0; frames],
        };
        for i in 90..frames - 100 {
            melody.cents[i] = 5500 + 150 * ((i / 8 * 5) % 11) as u16;
            melody.sure[i] = 255;
        }
        let mut singing = Singing::default();
        let notes = crate::core::singing::melodic(&melody);
        singing.prepare(std::path::Path::new("a"), &lyrics, &notes);
        (singing, lyrics)
    }

    /// Words of every length, from one letter to many.
    const TEXTS: [&str; 7] = ["a", "yo", "rap", "flow", "spitting", "unstoppable", "x"];

    /// Four lines of eight words, back to back, a word every `step`
    /// seconds, each sung `long`, the long words most.
    fn even(step: f64, long: f64) -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        const LONG: [&str; 3] = ["unstoppable", "spitting", "flow"];
        let lines = (0..4)
            .map(|l| {
                (0..8)
                    .map(|k| {
                        let start = 1.0 + f64::from(l * 8 + k) * step;
                        (LONG[(l + k) as usize % LONG.len()], start, start + long)
                    })
                    .collect()
            })
            .collect();
        sung(lines)
    }

    /// A dense song, as a fast rap: 16 lines back to back, each 14 words
    /// of every length from one letter to many, most short (60 to 220 ms),
    /// some running into the next and each line's first word starting
    /// before the line before ends (some before its last word).
    fn dense() -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        dense_in(&TEXTS, None)
    }

    /// [`dense`], line `l`'s word `w` (where given) left out by the aligner
    /// ([`sung_but`]).
    fn dense_but(omit: Option<(usize, usize)>) -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        dense_in(&TEXTS, omit)
    }

    /// [`dense`] with its words of `texts`, line `l`'s word `w` (where
    /// given) left out by the aligner ([`sung_but`]).
    fn dense_in(
        texts: &[&'static str],
        omit: Option<(usize, usize)>,
    ) -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        let mut lines = Vec::new();
        let mut t = 1.0;
        for l in 0..16 {
            let mut words = Vec::new();
            for k in 0..14 {
                let long = 0.06 + 0.16 * f64::from(((l * 7 + k * 5) % 9) as u8) / 8.0;
                // Every third word runs into the next.
                let over = if k % 3 == 2 { 0.05 } else { 0.0 };
                words.push((texts[(l + k * 3) % texts.len()], t, t + long + over));
                t += long + 0.01;
            }
            // The next line starts before this one's last word ends.
            t -= 0.08;
            lines.push(words);
        }
        sung_but(lines, omit)
    }

    /// The window the songs play in.
    const AREA: (f32, f32, f32, f32) = (0.0, 0.0, 1600.0, 900.0);

    /// `song` played through at 30 frames a second, then from a seek back
    /// to a third in: the lane's map the same in every frame, and every
    /// word shown (all of them) at the same place on the lane each frame
    /// (where it is less the scroll), its left exactly where the map puts
    /// its time, the same length, bends, label size and label place. The
    /// song's map and the usual speed.
    fn played(stage: &mut Stage, song: &Song) -> (LaneMap, f32) {
        use std::collections::HashMap;
        /// How far apart two frames' places may be (pixels): the scroll's
        /// own rounding.
        const SAME: f64 = 1e-2;
        let usual = crate::gui::stage::Lane::new(AREA, 0.0).map.base();
        let map = stage.song_lane(song, AREA, 0.0).map;
        let all = stage.layout.pills.len();
        let length = (stage.layout.pills.iter())
            .map(|p| p.left - map.took(p.left, -p.long))
            .fold(0.0, f64::max);
        // Each word as first shown: its left and right on the lane, its
        // label's size and place, its middle line from its left.
        type Seen = (f64, f64, f32, f32, Vec<(f32, f32)>);
        let mut seen: HashMap<(usize, usize), Seen> = HashMap::new();
        let fps = 30.0;
        let through = (0..((length + 3.0) * fps) as usize).map(|f| f as f64 / fps - 1.0);
        let back = (0..(length * fps / 3.0) as usize).map(|f| length / 3.0 + f as f64 / fps);
        let mut checked = 0usize;
        for now in through.chain(back) {
            let lane = stage.song_lane(song, AREA, now);
            assert!(lane.map == map, "at {now:.3}: the map changed");
            let words = stage.lay_words(&lane);
            let (shown, _) =
                stage.shown_words(song, (&lane, (AREA.0, AREA.2)), &words, (now, None));
            // Where across is on the lane, the way it runs.
            let on_lane = |x: f32| map.at(now) - f64::from(lane.behind_by(x));
            for s in &shown {
                let w = &words.laid[s.word];
                let left = w.snake.points[0].0;
                let bends: Vec<(f32, f32)> = (w.snake.points.iter())
                    .map(|&(x, y)| (lane.dir * (x - left), y))
                    .collect();
                let now_seen = (on_lane(w.x.0), on_lane(w.x.1), w.px, w.text_at, bends);
                let late = now_seen.0 - map.at(w.left);
                // Off its singing by the shift at most, wherever the lane
                // is not already at its fastest.
                let capped = f64::from(map.speed(w.left))
                    >= f64::from(usual) * super::room::FASTEST * (1.0 - 1e-3);
                assert!(capped || (w.left - w.time.0).abs() <= super::room::SHIFT_MOST);
                assert!(
                    late.abs() < SAME,
                    "line {} word {} laid {late:.3} px off its time",
                    w.line,
                    w.word
                );
                let first = seen
                    .entry((w.line, w.word))
                    .or_insert_with(|| now_seen.clone());
                let moved = (first.0 - now_seen.0)
                    .abs()
                    .max((first.1 - now_seen.1).abs());
                let bent = first.4.len() != now_seen.4.len()
                    || (first.4.iter().zip(&now_seen.4))
                        .any(|(a, b)| (a.0 - b.0).abs() > 1e-3 || (a.1 - b.1).abs() > 1e-3);
                assert!(
                    moved < SAME && first.2 == now_seen.2 && first.3 == now_seen.3 && !bent,
                    "at {now:.3}: line {} word {} moved {moved:.3} px on the lane, its label \
                     {} px at {} then {} px at {}, bends changed: {bent}",
                    w.line,
                    w.word,
                    first.2,
                    first.3,
                    now_seen.2,
                    now_seen.3,
                );
                checked += 1;
            }
            // Given back, as a frame does: the next frame moves them on.
            stage.keep_words(words);
        }
        assert!(
            seen.len() == all && checked > 20 * all,
            "{} of {all} seen, {checked}",
            seen.len()
        );
        (map, usual)
    }

    /// Where `stage`'s layout's pills overlap, each pill and the next one
    /// sung: those starting less than [`super::GAP`] after it ends.
    fn overlaps(stage: &Stage, p: f32) -> Vec<usize> {
        let (pills, map) = (&stage.layout.pills, &stage.layout.map);
        (0..pills.len().saturating_sub(1))
            .filter(|&k| {
                let end = map.at(pills[k].left) + f64::from(pills[k].long);
                map.at(pills[k + 1].left) - end < f64::from(p * super::GAP) - 1e-3
            })
            .collect()
    }

    /// The speed each of `stage`'s layout's pills needs from its start to
    /// the next's to fit before it, its text at its smallest.
    fn needs(stage: &Stage, song: &Song, p: f32) -> Vec<f64> {
        let smallest = super::text_size((p * 0.56).round().max(9.0), super::SMALLEST_TEXT);
        let pills = &stage.layout.pills;
        let mut measure = Stage::default();
        (0..pills.len() - 1)
            .map(|k| {
                let text = super::pill_text(song, pills[k].line, pills[k].word);
                let least = measure.least(text, smallest, p * 0.34, p);
                f64::from(least + p * super::GAP) / (pills[k + 1].left - pills[k].left)
            })
            .collect()
    }

    /// Karaoke mode on `lyrics`' song, Edit Mode on.
    fn editing(lyrics: &std::sync::Arc<jodel_lyrics::Lyrics>) -> crate::core::State {
        use crate::core::{karaoke::SongLyrics, keymap::Op, update, Action, Screen, State};
        let mut state = State::new("/m".into(), Default::default());
        state.screen = Screen::Karaoke;
        state.queue.paths.push("/m/song.flac".into());
        state.karaoke.lyrics.insert(
            state.queue.paths[0].clone(),
            SongLyrics::Found {
                lyrics: lyrics.clone(),
                shown: lyrics.clone(),
                found: None,
            },
        );
        update(&mut state, Action::Op(Op::KaraokeEdit));
        state
    }

    /// What of a frame is the words' pills: their strings of dough and
    /// their labels' glyphs, their middle lines and their records.
    fn pills_of(frame: &StageFrame) -> (Vec<crate::gui::stage::gpu::Instance>, StageFrame) {
        let pills = (frame.instances.iter())
            .filter(|i| i.is(Shape::Dough) || i.is(Shape::DoughInk))
            .copied()
            .collect();
        let rest = StageFrame {
            paths: frame.paths.clone(),
            doughs: frame.doughs.clone(),
            ..StageFrame::default()
        };
        (pills, rest)
    }

    /// Edit Mode at 1× following the playhead lays and draws the words'
    /// pills exactly as Karaoke mode does, by the same code: frame by frame
    /// as the song plays through a passage dense enough for the lane to run
    /// faster (each pill's place, size, shape, label and dough the same),
    /// the lane the same but for its glass reaching down for the labels;
    /// every word where both lanes put it as it goes by.
    #[test]
    fn edit_mode_lays_and_plays_karaoke_mode_s_pills_exactly() {
        let (singing, lyrics) = dense();
        plays_as_karaoke_mode(&singing, &lyrics, None);
    }

    /// A word the aligner left out, shown in Edit Mode as a guide, moves
    /// none of the song's pills: they are Karaoke mode's exactly, the
    /// guide laid after them over the lane they made.
    #[test]
    fn a_guide_for_a_word_left_out_moves_no_pill() {
        let (line, word) = (1, 4);
        let (singing, lyrics) = dense_but(Some((line, word)));
        let key = (line as u64) << 24 | word as u64;
        plays_as_karaoke_mode(&singing, &lyrics, Some(key));
    }

    /// [`edit_mode_lays_and_plays_karaoke_mode_s_pills_exactly`] for
    /// `lyrics`, the word `guide` (its key) shown in Edit Mode alone.
    fn plays_as_karaoke_mode(
        singing: &Singing,
        lyrics: &std::sync::Arc<jodel_lyrics::Lyrics>,
        guide: Option<u64>,
    ) {
        use crate::core::karaoke::edit;
        let state = editing(lyrics);
        let game = Song::new(singing, lyrics.lines.iter().collect(), Some(60.0));
        let mut editing = Song::new(singing, lyrics.lines.iter().collect(), Some(60.0));
        editing.edit = edit::view(&state);
        assert!(editing.edit.as_ref().is_some_and(|e| e.on));
        let picture = crate::gui::stage::picture(Vec::new(), Vec::new(), 1.0);
        let (mut karaoke, mut edit) = (Stage::default(), Stage::default());
        let map = karaoke.song_lane(&game, AREA, 0.0).map;
        assert!(!map.is_steady(), "it runs faster where it is dense");
        // Played through the dense passage at 30 frames a second, a
        // seek back on the way.
        let times = (0..90).map(|f| 2.0 + f64::from(f) / 30.0);
        let (mut faster, mut guided) = (0, 0);
        for now in times.chain([2.5, 2.0 + 1.0 / 30.0]) {
            let a = karaoke.frame(&game, &picture, AREA, now, 1.0 / 30.0);
            let b = edit.frame(&editing, &picture, AREA, now, 1.0 / 30.0);
            let (ka, kr) = pills_of(&a);
            let (ea, mut er) = pills_of(&b);
            assert!(!ka.is_empty(), "{now:.3}: pills drawn");
            match guide {
                None => assert_eq!(ka, ea, "{now:.3}: the pills' instances"),
                Some(key) => {
                    // The guide's string and glyphs among them besides,
                    // drawn last; its label's glyphs may lie elsewhere in
                    // the atlas.
                    let shown = er.doughs.len();
                    er.doughs.retain(|d| d.key != key);
                    guided += usize::from(er.doughs.len() < shown);
                    er.paths.truncate(kr.paths.len());
                    let strings = |v: &[Instance]| -> Vec<Instance> {
                        v.iter().filter(|i| i.is(Shape::Dough)).copied().collect()
                    };
                    let (ks, es) = (strings(&ka), strings(&ea));
                    assert_eq!(ks, es[..ks.len()], "{now:.3}: the strings");
                    let ink = |v: &[Instance]| -> Vec<Instance> {
                        (v.iter().filter(|i| i.is(Shape::DoughInk)))
                            .map(|i| Instance { uv: [0.0; 4], ..*i })
                            .collect()
                    };
                    let mut rest = ink(&ea).into_iter();
                    for glyph in ink(&ka) {
                        assert!(rest.any(|g| g == glyph), "{now:.3}: a label's glyph");
                    }
                }
            }
            assert_eq!(kr, er, "{now:.3}: their middle lines and doughs");
            let lane = karaoke.song_lane(&game, AREA, now);
            let edited = edit.song_lane(&editing, AREA, now);
            assert!(edited.foot > 0.0, "the labels' band");
            assert_eq!(
                Lane {
                    foot: 0.0,
                    ..edited.clone()
                },
                lane,
                "{now:.3}"
            );
            let (kw, ew) = (karaoke.lay_words(&lane), edit.lay_words(&edited));
            assert_eq!(ew.laid.len(), kw.laid.len() + usize::from(guide.is_some()));
            for (k, e) in kw.laid.iter().zip(&ew.laid) {
                assert_eq!((k.x, k.left, k.key()), (e.x, e.left, e.key()), "{now:.3}");
            }
            faster += usize::from(lane.speed(0.0) > lane.map.base());
            karaoke.keep_words(kw);
            edit.keep_words(ew);
        }
        assert!(faster > 10, "through a stretch: {faster} frames");
        assert!(
            guide.is_none() || guided > 10,
            "the guide shown: {guided} frames"
        );
    }
    /// Zoomed 2×, Edit Mode's lane is Karaoke mode's map twice as wide about
    /// the time held at the playhead: each word's pill starts where the one
    /// time map ([`super::super::Axis`]) puts its time, inside a stretch
    /// too, the waveform's and Inspect's grid ([`super::super::Axis::grid`],
    /// laid by its warp) the same; a press on a pill takes it.
    #[test]
    fn zoomed_the_pills_waveform_and_rows_share_the_one_time_map() {
        use crate::core::karaoke::edit;
        use crate::gui::stage::edit::Hit;
        let (singing, lyrics) = dense();
        let state = editing(&lyrics);
        let mut song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let mut stage = Stage::default();
        let (now, at) = (3.0, 3.2);
        let usual = stage.song_lane(&song, AREA, now);
        song.edit = edit::view(&state);
        let zoom = Zoom {
            by: 2.0,
            held: Some(at),
        };
        song.edit.as_mut().unwrap().zoom = Some(zoom);
        let lane = stage.song_lane(&song, AREA, now);
        let axis = super::super::Axis::of(stage.song_map().unwrap(), zoom, now);
        assert!(
            (axis.x(at) - usual.head).abs() < 1e-3,
            "held at the playhead"
        );
        let warp = axis.warp().expect("a lane that runs faster");
        let (u0, u1) = axis.grid((AREA.0, AREA.0 + AREA.2));
        let words = stage.lay_words(&lane);
        let mut inside = 0;
        for w in &words.laid {
            let x = axis.x(w.left);
            assert!((w.x.0 - x).abs() < 0.01, "{}: {} vs {x}", w.left, w.x.0);
            let on = ((warp.on(w.left) - u0) / (u1 - u0)) as f32 * AREA.2;
            assert!((on - x).abs() < 0.01, "{}: {on} vs {x}", w.left);
            assert!((axis.time(x) - w.left).abs() < 1e-4);
            let span = lane.map.span(w.left, w.left + 0.01);
            let k = usual.map.span(w.left, w.left + 0.01);
            assert!((span - 2.0 * k).abs() < 1e-3, "twice as wide");
            inside += usize::from(usual.map.speed(w.left) > usual.map.base());
        }
        assert!(inside > 10, "inside a stretch: {inside}");
        stage.edit_words(&song, (&lane, &lane.glass(AREA)), &words, &mut vec![]);
        let shown = (words.laid.iter())
            .find(|w| (AREA.0..AREA.2).contains(&w.x.0))
            .unwrap();
        let x = (shown.x.0 + shown.x.1) * 0.5;
        let hit = stage.edit_targets().hit((x, shown.snake.y_at(x)));
        assert!(
            matches!(hit, Some(Hit::Word { line, word, .. }) if (line, word) == (shown.line, shown.word)),
            "{hit:?}"
        );
        stage.keep_words(words);
        // Out of Edit Mode, the game's lane as it was.
        song.edit = None;
        assert_eq!(stage.song_lane(&song, AREA, now), usual);
    }

    /// On a right-to-left song's lane Edit Mode's waveform and rows run as
    /// the pills do: each pill's start lies where the one time map puts its
    /// time, and where the waveform's and the rows' grid ([`super::super::Axis::grid`],
    /// laid by its warp, left to right) has it, inside a stretch too; later
    /// further left on both.
    #[test]
    fn a_right_to_left_song_s_waveform_and_rows_run_as_its_pills() {
        use crate::core::karaoke::edit;
        const HEBREW: [&str; 7] = ["א", "בו", "שיר", "שלום", "מתמתחחח", "אהבהאהבה", "ת"];
        let (singing, lyrics) = dense_in(&HEBREW, None);
        let state = editing(&lyrics);
        let mut song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        song.edit = edit::view(&state);
        let mut stage = Stage::default();
        for by in [1.0, 2.0] {
            let (now, at) = (3.0, 3.1);
            let zoom = Zoom { by, held: Some(at) };
            song.edit.as_mut().unwrap().zoom = Some(zoom);
            let lane = stage.song_lane(&song, AREA, now);
            assert_eq!(lane.dir, -1.0);
            let axis = super::super::Axis::of(stage.song_map().unwrap(), zoom, now);
            let warp = axis.warp().expect("a grid laid by the lane");
            let (u0, u1) = axis.grid((AREA.0, AREA.0 + AREA.2));
            assert!(axis.x(at + 1.0) < axis.x(at), "later further left");
            let words = stage.lay_words(&lane);
            let mut inside = 0;
            for w in &words.laid {
                let x = axis.x(w.left);
                assert!((w.x.0 - x).abs() < 0.01, "{}: {} vs {x}", w.left, w.x.0);
                let on = ((warp.on(w.left) - u0) / (u1 - u0)) as f32 * AREA.2;
                assert!((on - x).abs() < 0.01, "{}: {on} vs {x}", w.left);
                inside += usize::from(lane.map.speed(w.left) > lane.map.base());
            }
            assert!(inside > 10, "inside a stretch: {inside}");
            stage.keep_words(words);
        }
    }
    /// While Inspect is open the lane is Karaoke mode's moved down under
    /// its panels: the same layout (no relayout: the same song map), each
    /// pill across where it was and lower by the one distance (its placed
    /// shape exactly; what is drawn of it as near as the drawing's own
    /// rounding), the one time map still on the pills, its glass and labels'
    /// band over the progress bar; the lyric lines not drawn, back once it
    /// closes.
    #[test]
    fn inspect_moves_the_lane_down_and_hides_the_lines() {
        use crate::core::karaoke::edit;
        let (singing, lyrics) = dense();
        let state = editing(&lyrics);
        let lines: Vec<_> = lyrics.lines.iter().collect();
        let now = 3.0;
        let shown = crate::view::karaoke::timed_lines(&lines, now).unwrap_or_default();
        let picture = crate::gui::stage::picture(shown, Vec::new(), 1.0);
        let mut song = Song::new(&singing, lines.clone(), Some(60.0));
        song.edit = edit::view(&state);
        let mut stage = Stage::default();
        let mut draw = |under: Option<f32>| {
            song.under = under;
            stage.edit = Default::default();
            let frame = stage.frame(&song, &picture, AREA, now, 1.0 / 30.0);
            let lane = stage.song_lane(&song, AREA, now);
            let words = stage.lay_words(&lane);
            let laid: Vec<_> = (words.laid.iter())
                .map(|w| (w.x, w.left, w.snake.points.clone()))
                .collect();
            stage.keep_words(words);
            let quads: Vec<[f32; 4]> = (frame.instances.iter())
                .filter(|i| i.is(Shape::Dough) || i.is(Shape::DoughInk))
                .map(|i| i.quad)
                .collect();
            let kept = (stage.layout.of(), stage.song_map().cloned());
            let lines = stage.edit.lines.len();
            (lane, laid, quads, kept, lines)
        };
        let closed = draw(None);
        let top = closed.0.glass_top() + 199.5;
        let open = draw(Some(top));
        let again = draw(None);
        let dy = open.0.down;
        assert_eq!(dy, 200.0);
        assert_eq!(open.0.glass_top(), closed.0.glass_top() + dy);
        assert!(open.0.glass_top() >= top);
        assert_eq!(open.3, closed.3, "no relayout on opening");
        assert_eq!(again.3, closed.3, "nor on closing");
        assert_eq!(
            Lane {
                band: (closed.0.band.0 + dy, closed.0.band.1 + dy),
                down: dy,
                foot: open.0.foot,
                ..closed.0.clone()
            },
            open.0
        );
        assert_eq!(again.0, closed.0);
        assert!(!closed.1.is_empty());
        for (c, o) in closed.1.iter().zip(&open.1) {
            let lowered: Vec<(f32, f32)> = c.2.iter().map(|&(x, y)| (x, y + dy)).collect();
            assert_eq!((c.0, c.1, lowered), (o.0, o.1, o.2.clone()));
        }
        assert!(!closed.2.is_empty() && closed.2.len() == open.2.len());
        for (c, o) in closed.2.iter().zip(&open.2) {
            assert_eq!((c[0], c[2]), (o[0], o[2]), "across where it was");
            let lower = ((o[1] - c[1] - dy).abs()).max((o[3] - c[3] - dy).abs());
            assert!(lower < 1e-3, "{c:?} {o:?}");
        }
        assert!(closed.4 > 0 && open.4 == 0 && again.4 > 0, "the lines");
        assert!(open.0.glass(AREA).rect()[3] <= super::super::meter::ring_top(AREA));
        let zoom = song.editing().unwrap();
        let lane_map = closed.3 .1.clone().unwrap();
        let axis = super::super::Axis::of(&lane_map, zoom, now);
        for (x, left, _) in &open.1 {
            assert!((axis.x(*left) - x.0).abs() < 0.01, "{left}");
        }
    }

    /// With Inspect open in a window of each of [`super::super::SIZES`], the
    /// lane moved down under its panels keeps its size and its glass and
    /// labels' band end over the progress bar, but in the shortest (it keeps
    /// its size there, and reaches onto the bar).
    #[test]
    fn inspect_s_lane_fits_over_the_progress_bar() {
        use crate::core::karaoke::edit::{inspect::Act, EditAct};
        use crate::core::{update, Action};
        use crate::gui::screens::karaoke::edit::inspect::reserved;
        let (_, lyrics) = dense();
        let mut state = editing(&lyrics);
        update(
            &mut state,
            Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)),
        );
        let mut misfits = Vec::new();
        for (w, h) in super::super::SIZES {
            let area = (0.0, 0.0, w, h);
            let top = reserved(&state, iced::Size::new(w, h)).expect("Inspect open");
            let song = Song {
                under: Some(top),
                ..Song::of(&state, None, jodel_looks::Signals::QUIET, None)
            };
            let lane = Stage::default().song_lane(&song, area, 0.0);
            assert_eq!(lane.pill, Lane::new(area, 0.0).pill, "{w}x{h}");
            assert!(lane.glass_top() >= top, "{w}x{h}");
            let bottom = lane.glass(area).rect()[3];
            if lane.foot <= 0.0 || bottom > super::super::meter::ring_top(area) {
                misfits.push((w, h));
            }
        }
        // 500 high is too short for the band, the waveform, Inspect's least
        // rows, the palette and the lane over the progress bar: the lane
        // stays its size and reaches onto the bar there.
        assert_eq!(misfits, [(800.0, 500.0)]);
    }

    /// Edit Mode's timing rail (a word's sung time under a pill its text
    /// made longer) is drawn in Edit Mode only, never on the game's lane;
    /// what is drawn is the same whether the player traces or not.
    #[test]
    fn the_timing_rail_shows_only_in_edit_mode() {
        use crate::core::{karaoke::edit, keymap::Op, update, Action, Screen, State};
        use crate::gui::stage::gpu::Shape;
        let (singing, lyrics) = sung(vec![vec![
            ("tired", 28.48, 28.54),
            ("and", 28.54, 29.48),
            ("I", 29.48, 29.74),
        ]]);
        let mut state = State::new("/m".into(), Default::default());
        state.screen = Screen::Karaoke;
        state.queue.paths.push("/m/song.flac".into());
        state.karaoke.lyrics.insert(
            state.queue.paths[0].clone(),
            crate::core::karaoke::SongLyrics::Found {
                lyrics: lyrics.clone(),
                shown: lyrics.clone(),
                found: None,
            },
        );
        update(&mut state, Action::Op(Op::KaraokeEdit));
        let mut song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.));
        let mut stage = Stage::default();
        let mut rail = |song: &Song| {
            let lane = stage.song_lane(song, AREA, 28.5);
            let glass = lane.glass(AREA);
            let words = stage.lay_words(&lane);
            let y = super::super::edit::label_band(&lane).0 - lane.pill * 0.16;
            let window = (AREA.0, AREA.2);
            let drawn = stage.lane_words(song, (&lane, &glass, window), &words, (28.5, None, 1.0));
            stage.keep_words(words);
            (drawn.instances.iter())
                .filter(|i| i.is(Shape::Segment) && (i.quad[1]..=i.quad[3]).contains(&y))
                .count()
        };
        assert_eq!(rail(&song), 0, "not on the game's lane");
        song.edit = edit::view(&state);
        assert!(rail(&song) > 0, "under the pill longer than it is sung");
    }

    /// A song whose pills fit at the lane's usual speed scrolls at exactly
    /// that all through, and each pill is as it always was: from its
    /// word's time, as long as it is sung or as its full-size text needs.
    #[test]
    fn a_song_that_fits_keeps_the_usual_speed_and_layout() {
        let (singing, lyrics) = even(1.5, 1.0);
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let mut stage = Stage::default();
        let (map, usual) = played(&mut stage, &song);
        assert!(
            map == LaneMap::steady(usual),
            "{map:?}, not the usual {usual}"
        );
        let lane = crate::gui::stage::Lane::new(AREA, 7.0);
        for t in [0.0, 3.3, 7.0, 21.9] {
            let today = lane.head + ((t - 7.0) as f32) * usual;
            assert!(
                Lane {
                    map: map.clone(),
                    ..lane.clone()
                }
                .x(t)
                    == today
            );
        }
        let p = lane.pill;
        let text_px = (p * 0.56).round().max(9.0);
        assert!(stage.layout.pills.len() == 32 && overlaps(&stage, p).is_empty());
        for k in 0..stage.layout.pills.len() {
            let pill = &stage.layout.pills[k];
            let (time, left, long, px) = (pill.time, pill.left, pill.long, pill.px);
            let text = super::pill_text(&song, pill.line, pill.word);
            let least = stage.least(text, text_px, p * 0.34, p);
            let t1 = time.1.max(time.0 + f64::from(least / usual));
            assert!(
                left == time.0 && px == text_px,
                "pill {k}: from {left}, {px} px"
            );
            assert!(
                long == ((t1 - time.0) as f32) * usual,
                "pill {k}: {long} long"
            );
        }
    }

    /// A song too dense for the usual speed runs faster where it is dense:
    /// through each stretch from a word's start to the next's at least as
    /// fast as its pill needs and no faster than it or its neighbours do,
    /// so every pill starts exactly at its word's time and ends before the
    /// next starts, in every frame and after a seek.
    #[test]
    fn a_dense_song_runs_faster_where_it_must_and_its_pills_fit() {
        let (singing, lyrics) = even(0.4, 0.3);
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let mut stage = Stage::default();
        let (map, usual) = played(&mut stage, &song);
        let p = crate::gui::stage::Lane::new(AREA, 0.0).pill;
        let over = overlaps(&stage, p);
        assert!(over.is_empty(), "overlapping: {over:?}");
        let need = needs(&stage, &song, p);
        assert!(need.iter().any(|&n| n > f64::from(usual)), "it is dense");
        let pills = &stage.layout.pills;
        let b = f64::from(usual);
        for k in 0..need.len() {
            let (from, to) = (pills[k].left, pills[k + 1].left);
            let near = (need[k.saturating_sub(1)..(k + 2).min(need.len())].iter())
                .fold(b, |a, &n| a.max(n));
            for j in 0..=20 {
                let v = f64::from(map.speed(from + (to - from) * f64::from(j) / 20.0));
                assert!(need[k] <= b || v >= need[k] * (1.0 - 1e-6), "{k}: {v}");
                assert!(v <= near * 1.001 + 1e-6, "{k}: {v} past {near}");
            }
        }
    }

    /// A song far too dense for twice the usual speed runs at twice it,
    /// never faster: still not one pill overlaps the next, each laid once
    /// near its word's time, never moving on the lane.
    #[test]
    fn a_very_dense_song_s_pills_fit_and_never_move_on_the_lane() {
        let (singing, lyrics) = dense();
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        assert!(singing.notes.lines.len() == 16, "its lines have notes");
        let mut stage = Stage::default();
        let (map, usual) = played(&mut stage, &song);
        let p = crate::gui::stage::Lane::new(AREA, 0.0).pill;
        let over = overlaps(&stage, p);
        assert!(over.is_empty(), "overlapping: {over:?}");
        let fastest = (0..60_000)
            .map(|k| map.speed(f64::from(k) * 1e-3))
            .fold(0.0, f32::max);
        let cap = f64::from(usual) * super::room::FASTEST;
        assert!(
            (f64::from(fastest) - cap).abs() <= cap * 1e-3,
            "{fastest} for {cap}"
        );
    }

    /// A line as the aligner gives a real one: words 0.35 s long, 0.15 s
    /// apart, a one-letter "I" at its shortest (20 ms) and the next word
    /// right after it. The "I" borrows time from its neighbours: the lane
    /// keeps its usual speed all through, no pill overlaps the next, and
    /// none starts more than [`super::room::SHIFT_MOST`] off its singing.
    #[test]
    fn a_tiny_word_keeps_the_usual_speed() {
        let line = vec![
            ("yo", 1.0, 1.35),
            ("rap", 1.5, 1.85),
            ("yo", 2.0, 2.35),
            ("I", 2.5, 2.52),
            ("am", 2.52, 2.87),
            ("yo", 3.02, 3.37),
            ("rap", 3.52, 3.87),
        ];
        let (singing, lyrics) = sung(vec![line]);
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let mut stage = Stage::default();
        let (map, usual) = played(&mut stage, &song);
        assert!(stage.layout.at.contains_key(&(0, 3)), "the I is laid");
        assert!(map == LaneMap::steady(usual), "{map:?}");
        let p = crate::gui::stage::Lane::new(AREA, 0.0).pill;
        let over = overlaps(&stage, p);
        assert!(over.is_empty(), "overlapping: {over:?}");
        let moved = (stage.layout.pills.iter())
            .map(|pill| (pill.left - pill.time.0).abs())
            .fold(0.0, f64::max);
        assert!(moved > 0.0 && moved <= super::room::SHIFT_MOST, "{moved}");
    }

    /// On a lane whose speed ramps up and down, a long word's push keeps
    /// to the lane's map: the playhead meets its left when it is sung, and
    /// once under way its front rests [`super::front::REST`] ahead of the
    /// playhead along its string, give or take a surge.
    #[test]
    fn the_push_keeps_to_the_lane_s_map_through_a_ramp() {
        use super::front::{push, EASE, REST, SURGE_AHEAD};
        let map = LaneMap::new(300.0, &[(2.0, 2.5, 2500.0)]);
        let usual = crate::gui::stage::Lane::new(AREA, 0.0);
        let at = |now: f64| Lane {
            map: map.clone(),
            now,
            ..usual.clone()
        };
        let (start, end) = (0.2, 5.0);
        let (r, y) = (usual.pill / 2.0, usual.y(0.0));
        let (mut resting, mut surging) = (0, 0);
        for k in 0..=210 {
            let now = 0.9 + f64::from(k) / 60.0;
            let lane = at(now);
            let x0 = lane.x(start);
            let long = lane.x(end) - x0;
            let mut snake = Snake::through(&[(0.0, long, y)], (0.0, long), r);
            snake.points.iter_mut().for_each(|q| q.0 += x0);
            let word = Word {
                line: 0,
                word: 0,
                time: (start, end),
                left: start,
                x: (x0, x0 + long),
                snake,
                px: 12.0,
                text_at: 0.0,
                text_wide: 0.0,
            };
            assert!((lane.took(lane.head - x0) - (now - start)).abs() < 1e-6);
            let pushed = push(&word, &lane, None, 7);
            let ahead = pushed.front - word.snake.along(lane.head) / r;
            assert!(now - start > 6.0 * EASE);
            assert!(
                ahead > REST - 0.1 && ahead < REST + 2.0 * SURGE_AHEAD,
                "{now:.3}: {ahead:.3} ahead"
            );
            if pushed.surge < 0.02 {
                assert!((ahead - REST).abs() < 0.1, "{now:.3}: resting {ahead:.3}");
                resting += 1;
            } else {
                surging += 1;
            }
        }
        assert!(resting > 10 && surging > 10, "{resting} {surging}");
    }

    /// A song of one long word, "streeetch", sung from 1 s to 5 s over two
    /// notes (C4 then D4), its singing ready.
    fn stretch() -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        stretch_as("streeetch")
    }

    /// [`stretch`] with its word `text`.
    fn stretch_as(text: &str) -> (Singing, std::sync::Arc<jodel_lyrics::Lyrics>) {
        let line = jodel_lyrics::Line {
            words: vec![jodel_lyrics::Word {
                start: Some(1.0),
                end: Some(5.0),
                confidence: 0.9,
                ..jodel_lyrics::Word::new(text)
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
    /// push follows the playhead, eased: never more than
    /// [`super::front::LEAD`] ahead of it and never going back; once it
    /// counts and is under way, resting [`super::front::REST`] ahead of the
    /// playhead (past the bead) with a surge's squish on top, the cap never
    /// holding it; reaching the word's end only once the playhead has;
    /// seeking back starts it over from where the playhead is, nothing left
    /// ahead.
    #[test]
    fn a_long_word_is_pushed_on_ahead_of_the_playhead() {
        pushed_on_ahead("streeetch", false);
    }

    /// On a lane running right to left (a Hebrew song's) the word runs from
    /// its right, and its push goes on ahead of the playhead the same way:
    /// leftwards.
    #[test]
    fn a_right_to_left_word_is_pushed_on_leftwards() {
        pushed_on_ahead("מתמתחחח", true);
    }

    /// [`a_long_word_is_pushed_on_ahead_of_the_playhead`] for a word of
    /// `text`, its lane running right to left if `rtl`.
    fn pushed_on_ahead(text: &str, rtl: bool) {
        use super::front::{push, EASE, LEAD, REST, SOFT, SURGE_AHEAD};
        use crate::dough::push::Stir;
        let (mut singing, lyrics) = stretch_as(text);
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
            let lane = stage.song_lane(&song, area, now);
            let words = stage.lay_words(&lane);
            let (shown, _) = stage.shown_words(&song, (&lane, (0.0, area.2)), &words, (now, None));
            let Some(s) = shown.first() else {
                assert!(now > 5.0, "{now:.3}: it shows until it bursts");
                continue;
            };
            let word = &words.laid[s.word];
            let snake = &word.snake;
            // The way the lane runs: the word from its start, along it
            // the way the song goes.
            assert_eq!(lane.dir, if rtl { -1.0 } else { 1.0 });
            assert_eq!(snake.dir(), lane.dir, "{now:.3}");
            assert!(lane.dir * (word.x.1 - word.x.0) > 0.0);
            assert!(snake.along(lane.on(lane.head, 10.0)) > snake.along(lane.head));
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
            let u = lane.took(lane.behind_by(word.x.0));
            if b.full() && u > 6.0 * EASE && head < length - 2.0 * LEAD - 1.0 {
                let seed = crate::view::bubbles::seed(0, 0);
                let pushed = push(word, &lane, None, seed);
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
                capped += usize::from(ahead >= LEAD - SOFT - 1e-4);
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
            super::front::voice_press(&song, 0, (1.0, 5.0), 2.0)
        };
        let on = pressed(Some(0.0));
        assert!(on.hits > 0.9 && on.lean.abs() < 0.05, "on the note: {on:?}");
        let up = pressed(Some(80.0)).lean;
        assert!((0.2..0.7).contains(&up), "above: {up}");
        let down = pressed(Some(-80.0)).lean;
        assert!((-0.7..-0.2).contains(&down), "below: {down}");
        let far = pressed(Some(250.0)).lean;
        assert!((0.95..=1.0).contains(&far), "far above: {far}");
        // On the note but for one frame heard six semitones off at the
        // moment's middle: it moves the lean no more than its weight.
        let (mut singing, _) = stretch();
        for f in 100..=200 {
            let t = f64::from(f) / 100.0;
            let c = singing.word_at(t).map(|(_, c)| c as f32);
            singing.hear(t, c.map(|c| if f == 190 { c + 600.0 } else { c }));
        }
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(8.0));
        let once = super::front::voice_press(&song, 0, (1.0, 5.0), 2.0).lean;
        assert!(once.abs() <= 0.11, "one frame far off: {once}");
        let silent = pressed(None);
        assert!(
            silent.hits == 0.0 && silent.lean == 0.0,
            "silent: {silent:?}"
        );
    }

    /// A right-to-left song's lane is mirrored: its playhead as far from
    /// the window's right as a left-to-right song's is from its left, the
    /// moments to come left of it; each pill runs from its start on the
    /// right, its label within it; and none ever moves on the lane as the
    /// song plays and seeks ([`played`]).
    #[test]
    fn a_right_to_left_song_s_lane_is_mirrored_and_its_pills_never_move() {
        const HEBREW: [&str; 3] = ["שלום", "עולם", "אהבה"];
        let lines = (0..4)
            .map(|l| {
                (0..8)
                    .map(|k| {
                        let start = 1.0 + f64::from(l * 8 + k) * 1.5;
                        (HEBREW[(l + k) as usize % HEBREW.len()], start, start + 1.0)
                    })
                    .collect()
            })
            .collect();
        let (singing, lyrics) = sung(lines);
        let song = Song::new(&singing, lyrics.lines.iter().collect(), Some(60.0));
        let mut stage = Stage::default();
        played(&mut stage, &song);
        let ltr = crate::gui::stage::Lane::new(AREA, 7.0);
        let lane = stage.song_lane(&song, AREA, 7.0);
        assert_eq!(lane.dir, -1.0);
        assert!((lane.head - (AREA.0 + AREA.2 - (ltr.head - AREA.0))).abs() < 1e-3);
        assert!(lane.x(8.0) < lane.head && lane.x(6.0) > lane.head);
        assert!((lane.x(8.0) - lane.head + (ltr.x(8.0) - ltr.head)).abs() < 1e-3);
        let words = stage.lay_words(&lane);
        assert_eq!(words.laid.len(), 32);
        for w in &words.laid {
            assert!(w.x.1 < w.x.0, "from its right: {:?}", w.x);
            assert!((w.x.0 - lane.x(w.left)).abs() < 1e-3);
            let label = w.label_left();
            assert!(label >= w.x.1 - 1e-3 && label + w.text_wide <= w.x.0 + 1e-3);
        }
    }

    /// A word sung seven seconds, longer than the lane behind the    /// playhead: its string is seen to its end, cut where the lane's felt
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
