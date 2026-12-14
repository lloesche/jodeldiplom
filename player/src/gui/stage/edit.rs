//! The stage in Karaoke mode's Edit Mode ([`crate::core::karaoke::edit`]):
//! a fog over the backdrop (under the lane, the words and the lines), the
//! word selected ringed in the accent (held: brighter), the labels in their
//! band under the words ([`labels`]), and what the pointer can take as
//! drawn last ([`Targets`]): each word's bubble on the lane and each label,
//! by its start, its middle or its end alike ([`Targets::hit`]), and the
//! line sung and the next under it.

use super::gpu::Instance;
use super::palette::ui_rgba;
use super::shapes::snake::Snake;
use super::words::Words;
use super::{pill, Lane, LaneBox, Song, Stage};
use crate::core::karaoke::edit::{Clip, EditShown};
use crate::core::lyric_edit::Part;

/// How dark the fog over the backdrop is at its fullest: the theme's
/// ground at this much of itself.
pub const FOG: f32 = 0.6;
/// How far round a bubble a press still takes it, a share of its string's
/// half width beyond it.
const REACH: f32 = 0.35;
/// The most of a bubble's length an end takes, a share of it: the rest is
/// its middle.
const END_SHARE: f32 = 0.3;

/// A word's bubble as it can be pressed: its line among those with words
/// and its place there, where its start and its end are across, its middle
/// line (its string's), how thick it is each way, and how fast the lane runs
/// under it (seconds a pixel, back on a lane running right to left).
#[derive(Clone, Debug, PartialEq)]
pub struct WordTarget {
    /// Its line, among those with words.
    pub line: usize,
    /// Its place in it.
    pub word: usize,
    /// Its start and its end across (its start right of its end on a lane
    /// running right to left).
    pub x: (f32, f32),
    /// Its middle line.
    pub snake: Snake,
    /// Its string's half width.
    pub radius: f32,
    /// Seconds a pixel across where it starts.
    pub secs: f32,
}

/// What a press on the stage in Edit Mode is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// A word's bubble: its line among those with words, its place there,
    /// and what of it.
    Word {
        /// Its line.
        line: usize,
        /// Its place in it.
        word: usize,
        /// What of it.
        part: Part,
        /// Seconds a pixel across under it.
        secs: f32,
        /// Pixels from the lane's middle pitch to its top.
        high: f32,
    },
    /// The labels' band: a label there, by its place among the song's, and
    /// what of it; none: off every label.
    Label(Option<(usize, Part)>),
    /// A line under the lane: its place among those with words.
    Line(usize),
    /// The lane's glass, off every word.
    Lane,
}

/// What the pointer can take on the stage in Edit Mode, as drawn last
/// (none while Edit Mode is off, or not on the song shown).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Targets {
    /// Whether Edit Mode takes the pointer.
    pub on: bool,
    /// The lane's glass: only what shows in it is pressed.
    pub glass: [f32; 4],
    /// Pixels from the lane's middle pitch to its top.
    pub high: f32,
    /// The words showing.
    pub words: Vec<WordTarget>,
    /// The labels' band under the words (left, top, right, bottom), while
    /// it takes presses.
    pub band: Option<[f32; 4]>,
    /// The labels showing.
    pub labels: Vec<labels::LabelTarget>,
    /// How the labels' rows scroll.
    pub scroll: labels::Scroll,
    /// The lines under the lane, each its place among those with words and
    /// its box.
    pub lines: Vec<(usize, [f32; 4])>,
}

impl Hit {
    /// What of a word's bubble or a label it is on, if either.
    pub fn part(self) -> Option<Part> {
        match self {
            Hit::Word { part, .. } | Hit::Label(Some((_, part))) => Some(part),
            Hit::Label(None) | Hit::Line(_) | Hit::Lane => None,
        }
    }

    /// The word or the label it is on, as a right-click hears it, if
    /// either.
    pub fn clip(self) -> Option<Clip> {
        match self {
            Hit::Word { line, word, .. } => Some(Clip::Word(line, word)),
            Hit::Label(Some((label, _))) => Some(Clip::Label(label)),
            Hit::Label(None) | Hit::Line(_) | Hit::Lane => None,
        }
    }
}

impl WordTarget {
    /// The box it is pressed in: its middle line's, its string's half width
    /// and a little more round it.
    pub fn bounds(&self) -> [f32; 4] {
        let [x0, y0, x1, y1] = self.snake.bounds();
        let r = self.radius * (1.0 + REACH);
        [x0 - r, y0 - r, x1 + r, y1 + r]
    }

    /// What of it is at `(x, y)` (pixels), if it is there: an end within
    /// its string's half width of it (no more than [`END_SHARE`] of it),
    /// else its middle.
    fn part_at(&self, (x, y): (f32, f32)) -> Option<Part> {
        let [x0, _, x1, _] = self.bounds();
        if x < x0 || x > x1 {
            return None;
        }
        let r = self.radius * (1.0 + REACH);
        if (y - self.snake.y_at(x)).abs() > r {
            return None;
        }
        Some(part_along(x, self.x, self.radius))
    }
}

/// What of a pill from `ends.0` to `ends.1` across, `radius` thick each way,
/// is at `x` (on it): an end within its radius of it (no more than
/// [`END_SHARE`] of its length), else its middle. A word's bubble and a
/// label are taken alike.
fn part_along(x: f32, ends: (f32, f32), radius: f32) -> Part {
    let long = (ends.1 - ends.0).abs();
    let end = radius.min(END_SHARE * long);
    if (x - ends.0).abs() <= end {
        Part::Start
    } else if (x - ends.1).abs() <= end {
        Part::End
    } else {
        Part::Middle
    }
}

impl Targets {
    /// What a press at `at` (pixels) is on: in the lane's glass, a label
    /// in the labels' band (else the band itself), or a word's bubble (the
    /// actual pill before its extended reach, then nearest middle line where
    /// two reach it), else the glass itself; else a line under it; none off
    /// them.
    pub fn hit(&self, (x, y): (f32, f32)) -> Option<Hit> {
        if !self.on {
            return None;
        }
        let [gx0, gy0, gx1, gy1] = self.glass;
        if (gx0..=gx1).contains(&x) && (gy0..=gy1).contains(&y) {
            if (self.band).is_some_and(|[_, top, _, bottom]| (top..=bottom).contains(&y)) {
                return Some(labels::hit(&self.labels, (x, y)));
            }
            let near = (self.words.iter())
                .filter_map(|w| Some((w, w.part_at((x, y))?)))
                .min_by(|a, b| {
                    let d = |w: &WordTarget| (y - w.snake.y_at(x)).abs();
                    // Adjacent pills share an edge. Give it to the onset,
                    // including when the timeline runs right to left.
                    let distance = |w: &WordTarget| {
                        let (start, end) = w.x;
                        let dx = x - x.clamp(start.min(end), start.max(end));
                        dx.hypot((d(w) - w.radius).max(0.))
                    };
                    distance(a.0)
                        .total_cmp(&distance(b.0))
                        .then_with(|| (x == b.0.x.0).cmp(&(x == a.0.x.0)))
                        .then_with(|| d(a.0).total_cmp(&d(b.0)))
                });
            return Some(match near {
                Some((w, part)) => Hit::Word {
                    line: w.line,
                    word: w.word,
                    part,
                    secs: w.secs,
                    high: self.high,
                },
                None => Hit::Lane,
            });
        }
        let inside = |[x0, y0, x1, y1]: [f32; 4]| (x0..=x1).contains(&x) && (y0..=y1).contains(&y);
        (self.lines.iter())
            .find(|(_, b)| inside(*b))
            .map(|&(line, _)| Hit::Line(line))
    }

    /// The box of the `word`th word of the `line`th line with words, or
    /// (none) of that whole line under the lane, as drawn last (pixels).
    pub fn rect(&self, line: usize, word: Option<usize>) -> Option<[f32; 4]> {
        match word {
            Some(word) => (self.words.iter())
                .find(|w| (w.line, w.word) == (line, word))
                .map(WordTarget::bounds),
            None => (self.lines.iter()).find(|l| l.0 == line).map(|l| l.1),
        }
    }
}

impl Stage {
    /// What the pointer can take in Edit Mode as drawn last.
    pub fn edit_targets(&self) -> &Targets {
        &self.edit
    }

    /// The fog over the backdrop in the window's `area` while Edit Mode
    /// shows (`edit`, as far as it is in), in `song`'s theme: its ground,
    /// [`FOG`] of the way.
    pub(super) fn fog(
        edit: &EditShown,
        song: &Song,
        (x, y, w, h): (f32, f32, f32, f32),
    ) -> Instance {
        let ground = ui_rgba(song.theme.ui.ground, FOG * edit.shown);
        let none = [0.0; 4];
        pill(
            (x + w / 2.0, y + h / 2.0),
            (w / 2.0 + 2.0, h / 2.0 + 2.0),
            ground,
            none,
            0.0,
            0.0,
            1.0,
        )
    }

    /// In Edit Mode, the words of `words` showing in the lane's `glass`
    /// kept for the pointer, and the word selected ringed in the accent
    /// (held: brighter) into `out`; out of it, nothing kept.
    pub(super) fn edit_words(
        &mut self,
        song: &Song,
        (lane, glass): (&Lane, &LaneBox),
        words: &Words,
        out: &mut Vec<Instance>,
    ) {
        self.edit.words.clear();
        self.edit.on = song.editing().is_some();
        let Some(edit) = song.edit.as_ref().filter(|_| self.edit.on) else {
            return;
        };
        let rect = glass.rect();
        self.edit.glass = rect;
        self.edit.high = (lane.band.1 - lane.band.0) / 2.0 - lane.pill / 2.0;
        for w in &words.laid {
            let [x0, _, x1, _] = w.snake.bounds();
            if x1 < rect[0] || x0 > rect[2] {
                continue;
            }
            let speed = lane.map.speed(w.time.0).max(1.0);
            self.edit.words.push(WordTarget {
                line: w.line,
                word: w.word,
                x: w.x,
                snake: w.snake.clone(),
                radius: w.snake.radius,
                secs: lane.dir / speed,
            });
        }
        let ui = &song.theme.ui;
        let held = edit.held.map(|h| h.word);
        for (at, bright) in [(edit.selected, false), (held, true)] {
            let Some(target) = at.and_then(|w| self.edit.rect(w.line, Some(w.word))) else {
                continue;
            };
            let [x0, y0, x1, y1] = target;
            let c = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
            let half = ((x1 - x0) / 2.0, (y1 - y0) / 2.0);
            let glow = if bright { 0.9 } else { 0.55 };
            let ring = ui_rgba(ui.accent, glow * edit.shown);
            let thick = (lane.pill * 0.07).max(2.0);
            // Its corners as round as the string's ends, so a word on one
            // pitch is ringed as a capsule and a slide as a box round it.
            let corner = (lane.pill / 2.0 * (1.0 + REACH)).min(half.0).min(half.1);
            out.push(pill(c, half, [0.0; 4], ring, 0.0, thick, corner));
        }
    }

    /// The line drawn under the lane, its place among those with words
    /// (`id`), in the box `rect` (pixels): kept for a press in Edit Mode.
    pub(super) fn edit_line(&mut self, id: usize, rect: [f32; 4]) {
        self.edit.lines.push((id, rect));
    }
}

mod labels;
pub use labels::{label_band, label_foot, rail_y, LabelTarget, Scroll, LABEL_AIR, LABEL_ROOM};

#[cfg(test)]
mod tests {
    use super::*;

    /// A word from x 100 to 300 at y 50, 20 pixels thick each way.
    fn word() -> WordTarget {
        WordTarget {
            line: 2,
            word: 1,
            x: (100.0, 300.0),
            snake: Snake::through(&[(0.0, 200.0, 50.0)], (0.0, 200.0), 20.0).moved(100.0),
            radius: 20.0,
            secs: 0.01,
        }
    }

    fn targets() -> Targets {
        Targets {
            on: true,
            glass: [0.0, 0.0, 1000.0, 400.0],
            high: 150.0,
            words: vec![word()],
            lines: vec![(4, [200.0, 500.0, 800.0, 560.0])],
            ..Targets::default()
        }
    }

    /// A press on a bubble's ends takes that end, between them its
    /// middle; above or below it, or past it, nothing; a line's box its
    /// line; off, or Edit Mode not taking the pointer, nothing.
    #[test]
    fn a_press_takes_a_bubble_s_end_or_middle_or_a_line() {
        let t = targets();
        let part = |x: f32, y: f32| match t.hit((x, y)) {
            Some(Hit::Word {
                part, line, word, ..
            }) => {
                assert_eq!((line, word), (2, 1));
                Some(part)
            }
            _ => None,
        };
        assert_eq!(part(105.0, 50.0), Some(Part::Start));
        assert_eq!(part(96.0, 55.0), Some(Part::Start), "just before its start");
        assert_eq!(part(200.0, 40.0), Some(Part::Middle));
        assert_eq!(part(296.0, 60.0), Some(Part::End));
        assert_eq!(part(200.0, 90.0), None, "below it");
        assert_eq!(part(340.0, 50.0), None, "past it");
        assert_eq!(t.hit((340.0, 50.0)), Some(Hit::Lane), "the glass off it");
        assert_eq!(t.hit((300.0, 530.0)), Some(Hit::Line(4)));
        assert_eq!(t.hit((100.0, 530.0)), None);
        let off = Targets { on: false, ..t };
        assert_eq!(off.hit((200.0, 50.0)), None);
    }

    /// In the labels' band at the glass's foot a press takes a label (by
    /// its end, as a bubble's) or the band, never a word over it.
    #[test]
    fn the_label_band_takes_labels_not_words() {
        let mut t = targets();
        t.band = Some([0.0, 300.0, 1000.0, 400.0]);
        t.labels = vec![labels::LabelTarget {
            label: 5,
            x: (150.0, 250.0),
            y: 320.0,
            radius: 10.0,
        }];
        assert_eq!(
            t.hit((248.0, 322.0)),
            Some(Hit::Label(Some((5, Part::End))))
        );
        assert_eq!(t.hit((600.0, 380.0)), Some(Hit::Label(None)));
        assert!(matches!(t.hit((200.0, 50.0)), Some(Hit::Word { .. })));
    }

    #[test]
    fn reach_does_not_take_a_neighbours_start_or_middle() {
        let mut t = targets();
        t.words.push(WordTarget {
            word: 2,
            x: (300., 306.),
            radius: 3.,
            snake: Snake::through(&[(0., 6., 50.)], (0., 6.), 3.).moved(300.),
            ..word()
        });
        for dir in [1., -1.] {
            if dir < 0. {
                t.words[0].x = (500., 300.);
                t.words[0].snake = word().snake.moved(200.);
                t.words[1].x = (300., 294.);
                t.words[1].snake = t.words[1].snake.clone().moved(-6.);
            }
            for (offset, expected, part) in [
                (-1., 1, Part::End),
                (0., 2, Part::Start),
                (1., 2, Part::Start),
                (3., 2, Part::Middle),
                (6., 2, Part::End),
                (7., 2, Part::End),
            ] {
                assert!(
                    matches!(t.hit((300. + dir * offset, 50.)), Some(Hit::Word { word, part: got, .. })
                    if word == expected && got == part),
                    "dir={dir} offset={offset}"
                );
            }
        }
    }

    /// A short bubble keeps a middle between its ends.
    #[test]
    fn a_short_bubble_keeps_a_middle() {
        let mut t = targets();
        let mut short = word();
        short.x = (100.0, 130.0);
        short.snake = Snake::through(&[(0.0, 30.0, 50.0)], (0.0, 30.0), 20.0).moved(100.0);
        t.words = vec![short];
        let part = |x: f32| match t.hit((x, 50.0)) {
            Some(Hit::Word { part, .. }) => Some(part),
            _ => None,
        };
        assert_eq!(part(101.0), Some(Part::Start));
        assert_eq!(part(115.0), Some(Part::Middle));
        assert_eq!(part(129.0), Some(Part::End));
        assert_eq!(t.rect(2, Some(1)).map(|r| r[0] < 100.0), Some(true));
        assert_eq!(t.rect(4, None), Some([200.0, 500.0, 800.0, 560.0]));
    }
}
