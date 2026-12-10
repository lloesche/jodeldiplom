//! A word as a string of dough on the stage (`docs/felt-plan.md`): one
//! flattened string of matte clay, even in width and rounded at its ends,
//! bent along the word's notes (its middle line a [`Snake`]: each note's
//! pitch joined to the next by an eased S), drawn by the menus' clay
//! maths, its colour the word's dough as the singing has kneaded it
//! (`crate::gui::stage::gpu::knead`), with its sparkles and confetti, and
//! its label, a glyph at a time, each inked by the dough under it
//! (`dough.wgsl`).
//!
//! A word's numbers go to the GPU as a record of their own ([`DoughWord`],
//! in the frame's [`crate::gui::stage::gpu::StageFrame::doughs`]); its
//! instances ([`Shape::Dough`], [`Shape::DoughInk`]) say only which
//! record is theirs. [`make`] puts a word together,
//! [`crate::gui::stage::Stage::dough_words`] words and their labels.

use iced::Color;

use super::snake::Snake;
use crate::dough::colour;
use crate::dough::push::{Stir, CAP};
use crate::dough::{Look, Pair, Srgb, CHIPS};
use crate::gui::big_text::{Face, COVER_PAD};
use crate::gui::look::depth;
use crate::gui::stage::gpu::knead::{self, Worked};
use crate::gui::stage::gpu::{Instance, Shape, StageFrame};

/// How much the string swells where it is pushed (a share of its width):
/// part of it stays.
pub const SWELL: f32 = 0.12;
/// How much more the string swells where the voice presses the new dough
/// in at most (a share of its swell there): the thumb at the playhead.
pub const THUMB: f32 = 0.8;
/// How far the press leans to one side at most (a share of its swell
/// there): the upper side swells this much more and the lower this much
/// less where the voice is all the way above its note, and the other way
/// below it; as much on both on the note.
pub const LEAN: f32 = 0.8;
/// How strong a label's halo in the other ink is (its alpha); solid
/// wherever the cross-over greys the ink.
pub const HALO: f32 = 0.65;
/// How far a label's halo grows round its letter (points): `.0` as a
/// rule, `.1` wherever the cross-over greys the ink.
pub const HALO_GROW: (f32, f32) = (1.5, 2.25);
/// The band of a letter's grey round the ink's split (a share of the
/// split either way) over which its halo's ink crosses from dark to
/// light: narrow, so the halo stands apart from the letter, but never a
/// flip from one frame to the next.
pub const HALO_BAND: f32 = 0.05;
/// A word's dough string as the shaders read it (`struct DoughWord`, field
/// by field, in this order): its two doughs (linear light) with the light
/// the pushed dough gives off and the clay's height in pixels; its
/// confetti chips (linear, the fourth 1 where there is one); its middle
/// line (where its points start in the path buffer, how many, its half
/// width in pixels, its length now in half widths); its dough on the GPU
/// (its slot, -1 for none; the layer; its seed; its strip's length, half
/// widths: the middle line's as it was stirred and its round ends,
/// [`crate::dough::push::strip`]); where it is sung (the source along the
/// strip, the progress, the sparkles' density, the confetti's amount); its
/// look (pixels a point, how dark its shade, the shade's blur and drop in
/// pixels); its glow (linear) and how strong; its mix-ins (the sparkles'
/// tint toward the dough, the share that twinkles, the share of chips
/// under the dough, the swell); their sizes (a speck's radius and a
/// chip's half side in pixels, how many chips); how much more the string
/// swells where the voice presses it now (its thumb: [`THUMB`]) and to
/// which side (-1 the lower to 1 the upper: [`LEAN`]); room to a whole
/// sixteen bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DoughWord {
    unsung: [f32; 3],
    emit: f32,
    pushed: [f32; 3],
    height: f32,
    chips: [[f32; 4]; CHIPS],
    first: u32,
    count: u32,
    radius: f32,
    length: f32,
    slot: i32,
    layer: u32,
    seed: u32,
    strip: f32,
    source: f32,
    progress: f32,
    sparkle: f32,
    confetti: f32,
    unit: f32,
    shade: f32,
    blur: f32,
    drop: f32,
    glow: [f32; 3],
    glow_strength: f32,
    tint: f32,
    twinkle: f32,
    under: f32,
    swell: f32,
    speck: f32,
    chip_side: f32,
    chip_count: u32,
    thumb: f32,
    lean: f32,
    pad: [f32; 3],
}

/// [`DoughWord`]'s fields as `struct DoughWord` declares them.
const FIELDS: [(&str, &str); 35] = [
    ("unsung", "vec3<f32>"),
    ("emit", "f32"),
    ("pushed", "vec3<f32>"),
    ("height", "f32"),
    ("chips", "array<vec4<f32>, DOUGH_CHIPS>"),
    ("first", "u32"),
    ("count", "u32"),
    ("radius", "f32"),
    ("length", "f32"),
    ("slot", "i32"),
    ("layer", "u32"),
    ("seed", "u32"),
    ("strip", "f32"),
    ("source", "f32"),
    ("progress", "f32"),
    ("sparkle", "f32"),
    ("confetti", "f32"),
    ("unit", "f32"),
    ("shade", "f32"),
    ("blur", "f32"),
    ("drop", "f32"),
    ("glow", "vec3<f32>"),
    ("glow_strength", "f32"),
    ("tint", "f32"),
    ("twinkle", "f32"),
    ("under", "f32"),
    ("swell", "f32"),
    ("speck", "f32"),
    ("chip_side", "f32"),
    ("chip_count", "u32"),
    ("thumb", "f32"),
    ("lean", "f32"),
    ("pad0", "f32"),
    ("pad1", "f32"),
    ("pad2", "f32"),
];

/// How many bytes a record is.
pub const WORD_BYTES: u64 = std::mem::size_of::<DoughWord>() as u64;

impl DoughWord {
    /// How far it is sung (0 to 1).
    pub fn progress(&self) -> f32 {
        self.progress
    }

    /// The light its pushed dough gives off (0 to 1).
    pub fn emit(&self) -> f32 {
        self.emit
    }

    /// Its half width, pixels.
    pub fn radius(&self) -> f32 {
        self.radius
    }

    /// Its middle line's points among the frame's paths
    /// ([`crate::gui::stage::gpu::StageFrame::paths`]).
    pub fn line(&self) -> std::ops::Range<usize> {
        self.first as usize..(self.first + self.count) as usize
    }

    /// Its dough as the kneading left it for this frame (`worked`; none:
    /// drawn all the background dough), the word stirred as `stir`: where
    /// its strip is, and the source's place along it, at the length the
    /// strip was stirred at.
    pub fn worked(&mut self, worked: Option<Worked>, stir: &Stir) {
        let Some(w) = worked else {
            self.slot = -1;
            return;
        };
        self.slot = w.slot as i32;
        self.layer = w.layer;
        let at = Stir {
            length: w.length,
            ..*stir
        };
        self.strip = at.strip();
        self.source = at.source(at.progress)[0];
    }
}

/// [`DoughWord`] as the shaders declare it, the numbers they share, and
/// `dough.wgsl`.
pub fn wgsl() -> String {
    let lin = |c: Srgb| {
        let [r, g, b] = colour::linear(c);
        format!("vec3<f32>({r:?}, {g:?}, {b:?})")
    };
    let fields: String = (FIELDS.iter())
        .map(|(name, ty)| format!("    {name}: {ty},\n"))
        .collect();
    format!(
        "{}const DOUGH_CHIPS: u32 = {CHIPS}u;
const DOUGH_LEAST_LIGHT: f32 = {:?};
const DOUGH_INK_DARK: vec3<f32> = {};
const DOUGH_INK_LIGHT: vec3<f32> = {};
const DOUGH_INK_SPLIT: f32 = {:?};
const DOUGH_INK_EASE: f32 = {:?};
const DOUGH_HALO: f32 = {HALO:?};
const DOUGH_HALO_BAND: f32 = {HALO_BAND:?};
const DOUGH_HALO_GROW: vec2<f32> = vec2<f32>({:?}, {:?});
const DOUGH_LEAN: f32 = {LEAN:?};
const DOUGH_SWOLLEN: f32 = {SWOLLEN:?};
const DOUGH_CAP: f32 = {CAP:?};
struct DoughWord {{
{fields}}};
{}",
        knead::constants(),
        colour::LEAST_LIGHT,
        lin(colour::INK_DARK),
        lin(colour::INK_LIGHT),
        colour::ink_split(),
        colour::INK_EASE,
        HALO_GROW.0,
        HALO_GROW.1,
        include_str!("dough.wgsl")
    )
}

/// A word's dough string, as the frame hands it on: the key its dough is
/// kept by on the GPU (the word's own, the same each frame), how it is
/// stirred, and its record (its dough filled in as it is worked:
/// [`DoughWord::worked`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    /// Its key.
    pub key: u64,
    /// How it is stirred.
    pub stir: Stir,
    /// Its record.
    pub word: DoughWord,
}

/// What a word's string is made of: its key, its middle line, its pair,
/// how far and how well it is sung (the quality smoothed: [`Stir`]), the
/// seeks back so far, its seed, the theme's dough (its mix-ins' tuning),
/// how dense its sparkles are and how much confetti (0 to 1: by the tier
/// and the streak), its glow, the light it gives off and the stage's
/// pixels a point.
#[derive(Clone, Copy, Debug)]
pub struct Make<'a> {
    /// Its key.
    pub key: u64,
    /// Its middle line (pixels).
    pub snake: &'a Snake,
    /// Its half width (pixels; its line's own, or as the word is drawn
    /// now: held full, thicker).
    pub radius: f32,
    /// Its doughs and chips.
    pub pair: &'a Pair,
    /// How far it is sung (0 to 1).
    pub progress: f32,
    /// How well (0 shakily to 1 well), smoothed.
    pub quality: f32,
    /// How many seeks back the singing has had.
    pub seek: u32,
    /// Its seed.
    pub seed: u32,
    /// The theme's dough.
    pub look: &'a Look,
    /// Its sparkles' density.
    pub sparkle: f32,
    /// Its confetti's amount.
    pub confetti: f32,
    /// Its glow (its alpha how strong).
    pub glow: Color,
    /// The light the pushed dough gives off (0 to 1).
    pub emit: f32,
    /// Pixels a point.
    pub unit: f32,
    /// How far it is squashed flat (0 standing as made to 1 pressed down:
    /// a word missed), its clay lower.
    pub press: f32,
    /// How hard the voice presses the new dough in where it is pushed now
    /// (0 not at all to 1 its hardest: [`THUMB`]).
    pub thumb: f32,
    /// To which side the voice presses it (-1 the lower to 1 the upper:
    /// how far above its note the voice is; [`LEAN`]).
    pub lean: f32,
    /// Where its label's left lies across (pixels), as its layout keeps it
    /// from frame to frame; none: on its flattest stretch.
    pub label: Option<f32>,
}

/// The farthest a string reaches past its middle line, in half widths:
/// its swell at most (all of the push pressed its hardest, leaning all
/// the way, and the most of it kept).
pub const SWOLLEN: f32 = 1.0 + SWELL * ((1.0 + THUMB) * (1.0 + LEAN) + 0.4 * 1.4);

/// The thinnest string's half width (pixels: the lane's narrowest pill is
/// 16 across) and the most pixels a point it is drawn at.
const THINNEST: (f32, f32) = (8.0, 4.0);

// Every pixel of a string reads its dough at its own place along it,
// round ends and all: its strip reaches past each end of its middle line
// ([`CAP`]) further than any of its pixels does, at its most swollen with
// its edge's wobble (0.6 pixels a point) and its soft pixel (half a pixel)
// on top (`dough.wgsl`'s `dough_place` holds a place to the strip only for
// pixels past that, which no string has). So no pixel ahead of the push's
// front reads dough pushed behind it.
const _: () = assert!(CAP >= SWOLLEN + (0.6 * THINNEST.1 + 0.5) / THINNEST.0);

/// `word`'s string: its middle line put into `paths`, its piece (the
/// record, `at` its place among the frame's), and its instance.
pub fn make(word: &Make, paths: &mut Vec<[f32; 4]>, at: usize) -> (Piece, Instance) {
    let snake = word.snake;
    let r = word.radius.max(0.5);
    let unit = word.unit.max(0.5);
    let first = snake.put(paths);
    let length = (paths.last().map_or(0.0, |p| p[2]) / r).max(1e-3);
    let (drop, blur) = (depth::AMBIENT.0 * unit, depth::AMBIENT.1 * unit);
    let mut chips = [[0.0; 4]; CHIPS];
    for (slot, &c) in chips.iter_mut().zip(&word.pair.chips) {
        let [r, g, b] = colour::linear(c);
        *slot = [r, g, b, 1.0];
    }
    let stir = Stir {
        seed: word.seed % 65_521,
        length,
        quality: word.quality.clamp(0.0, 1.0),
        progress: word.progress.clamp(0.0, 1.0),
        seek: word.seek,
    };
    let glow = word.glow.into_linear();
    // A speck and a chip within the bits' grid's reach round a pixel (a
    // cell either way).
    let cell = 2.0 * r / knead::BITS_T as f32;
    let record = DoughWord {
        unsung: colour::linear(word.pair.unsung),
        emit: word.emit.clamp(0.0, 1.0),
        pushed: colour::linear(word.pair.pushed),
        height: depth::CLAY * unit * (1.0 - 0.6 * word.press.clamp(0.0, 1.0)),
        chips,
        first,
        count: snake.points.len() as u32,
        radius: r,
        length,
        slot: -1,
        layer: 0,
        seed: stir.seed,
        strip: stir.strip(),
        source: stir.source(stir.progress)[0],
        progress: stir.progress,
        sparkle: word.sparkle.clamp(0.0, 1.0),
        confetti: word.confetti.clamp(0.0, 1.0),
        unit,
        shade: 0.5,
        blur,
        drop,
        glow: [glow[0], glow[1], glow[2]],
        glow_strength: glow[3],
        tint: word.look.sparkle.tint,
        twinkle: word.look.sparkle.twinkle,
        under: word.look.confetti.under,
        swell: SWELL,
        speck: (word.look.sparkle.size * unit).min(0.9 * cell),
        chip_side: (word.look.confetti.size * r)
            .max(1.2 * unit)
            .min(0.9 * cell),
        chip_count: word.pair.chips.len().min(CHIPS) as u32,
        thumb: THUMB * word.thumb.clamp(0.0, 1.0),
        lean: word.lean.clamp(-1.0, 1.0),
        pad: [0.0; 3],
    };
    let margin = r * SWOLLEN + 0.6 * unit + 2.0 * blur + drop + 10.0 * unit + 2.0;
    let [x0, y0, x1, y1] = snake.bounds();
    let quad = [x0 - margin, y0 - margin, x1 + margin, y1 + margin];
    let instance = Instance::of(Shape::Dough, quad, [at as f32, 0.0, 0.0, 0.0]);
    let piece = Piece {
        key: word.key,
        stir,
        word: record,
    };
    (piece, instance)
}

/// A glyph of a word's label as the shader takes it: its quad (pixels,
/// room round its letter for its halo) at the atlas's `texels`, its own
/// letter's texels across (`own`: a neighbour's letter in the quad is
/// none of its), the label's run's texels in the atlas (nothing outside
/// read), the stretch `s0` to `s1` of its word (half widths along it),
/// the record at `at` whose dough inks it; drawn as its halo alone or
/// its letter alone (`letter`: every halo of a label goes under every
/// letter) ([`Shape::DoughInk`]).
#[derive(Clone, Copy, Debug)]
pub struct Glyph {
    /// Its quad.
    pub quad: [f32; 4],
    /// Its texels.
    pub texels: [f32; 4],
    /// Its own letter's texels across.
    pub own: [f32; 2],
    /// The run's texels.
    pub run: [f32; 4],
    /// Its stretch of the word.
    pub along: (f32, f32),
}

impl Glyph {
    /// Its instance for the record at `at`, its halo or its letter.
    pub fn instance(&self, at: usize, letter: bool) -> Instance {
        let mode = if letter { 1.0 } else { 0.0 };
        let own = [self.own[0], self.own[1], 0.0, 0.0];
        Instance::of(
            Shape::DoughInk,
            self.quad,
            [at as f32, self.along.0, self.along.1, mode],
        )
        .uv(self.texels)
        .colors(own, self.run)
    }
}

/// How far along the line `points` (its points with how far along each
/// lies, as [`Snake::put`] puts them) the place `x` across lies.
fn arc_at(points: &[[f32; 4]], x: f32) -> f32 {
    // Across the way the line runs (falling on a lane running right to
    // left).
    let d = match (points.first(), points.last()) {
        (Some(a), Some(b)) if b[0] < a[0] => -1.0,
        _ => 1.0,
    };
    let x = d * x;
    let i = points.partition_point(|p| d * p[0] < x);
    match (i.checked_sub(1).and_then(|k| points.get(k)), points.get(i)) {
        (Some(a), Some(b)) => {
            let f = ((x - d * a[0]) / (d * (b[0] - a[0])).max(1e-6)).clamp(0.0, 1.0);
            a[2] + (b[2] - a[2]) * f
        }
        (None, Some(b)) => b[2] - (d * b[0] - x),
        (Some(a), None) => a[2] + (x - d * a[0]),
        (None, None) => 0.0,
    }
}

/// Where each glyph of a label starts from the run's left (its byte's
/// place in the text, its advance), then the run's end.
pub type Edges = std::sync::Arc<[(usize, f32)]>;

/// Labels' glyph edges, by face and size (its bits: measured at the size
/// it is drawn at), then by text ([`crate::gui::stage::Stage::glyph_edges`]).
pub type EdgesKept =
    std::collections::HashMap<(Face, u32), std::collections::HashMap<Box<str>, Edges>>;

/// The most labels' glyph edges kept ([`crate::gui::stage::Stage::glyph_edges`]):
/// past it they are measured afresh.
const EDGES_KEPT: usize = 2048;

impl crate::gui::stage::Stage {
    /// Where each glyph of `text` in `face` at `px` starts from the run's
    /// left (its byte's place in `text` and its advance there), then the
    /// run's end: measured once a text and size, kept after.
    fn glyph_edges(&mut self, face: Face, text: &str, px: f32) -> Edges {
        let size = (face, px.to_bits());
        if let Some(e) = self.edges.get(&size).and_then(|by| by.get(text)) {
            return e.clone();
        }
        // Right-to-left text is one piece: its glyphs, shaped and joined,
        // lie in another order than its characters.
        let mut edges: Vec<(usize, f32)> = match crate::gui::bidi::has_rtl(text) {
            true => vec![(0, 0.0)],
            false => (text.char_indices())
                .map(|(i, _)| (i, self.measure(face, &text[..i], px)))
                .collect(),
        };
        edges.push((text.len(), self.measure(face, text, px)));
        let kept: usize = self.edges.values().map(|by| by.len()).sum();
        if kept >= EDGES_KEPT {
            self.edges.clear();
        }
        let edges: Edges = edges.into();
        (self.edges.entry(size).or_default()).insert(text.into(), edges.clone());
        edges
    }

    /// `words` put into `frame`, each its string made as it says and its
    /// label (its text at its size in pixels) over its flattest stretch,
    /// a glyph at a time, each glyph inked by the dough under it: every
    /// string first, then every label over them (a string's shade never
    /// falls over another's label).
    pub fn dough_words(&mut self, frame: &mut StageFrame, words: &[(Make, &str, f32)]) {
        let first = frame.doughs.len();
        let mut lines = Vec::with_capacity(words.len());
        for (k, (word, _, _)) in words.iter().enumerate() {
            let from = frame.paths.len();
            let (piece, string) = make(word, &mut frame.paths, first + k);
            lines.push(from..frame.paths.len());
            frame.doughs.push(piece);
            frame.instances.push(string);
        }
        let face = Face::BUBBLE;
        let mut glyphs: Vec<(usize, Glyph)> = Vec::new();
        for (k, (word, text, px)) in words.iter().enumerate() {
            if text.trim().is_empty() {
                continue;
            }
            let snake = word.snake;
            let (Some(a), Some(b)) = (snake.points.first(), snake.points.last()) else {
                continue;
            };
            let edges = self.glyph_edges(face, text, *px);
            let wide = edges.last().map_or(0.0, |e| e.1);
            let r = word.radius.max(0.5);
            let x = word.label.unwrap_or_else(|| {
                snake.flattest(wide, (a.0.min(b.0) - 0.4 * r, a.0.max(b.0) + 0.4 * r))
            });
            let cap = self.cap_middle(face, *px) - COVER_PAD as f32;
            let y = snake.y_at(x + wide / 2.0) - cap;
            let Some(placed) = self.atlas.place(self.faces.get(face), text, *px) else {
                continue;
            };
            let (u, v, w, h) = placed.rect;
            let scale = 1.0 / placed.made;
            let pad = COVER_PAD as f32 * scale;
            let (x0, y0) = (x - pad, y - pad);
            let (x1, y1) = (x0 + w as f32 * scale, y0 + h as f32 * scale);
            // Each glyph between its advances (the first from the run's
            // left edge, the last to its right).
            let points = &frame.paths[lines[k].clone()];
            let n = edges.len() - 1;
            // The room round a letter for its halo.
            let room = HALO_GROW.1 * word.unit.max(1.0) + 1.0;
            let tex = |px: f32| u as f32 + (px - x0) / scale;
            let run = [u as f32, v as f32, (u + w) as f32, (v + h) as f32];
            for g in 0..n {
                let (i, left) = (edges[g].0, x + edges[g].1);
                let (next, right) = (edges[g + 1].0, x + edges[g + 1].1);
                if text[i..next].trim().is_empty() {
                    continue;
                }
                let gx0 = if g == 0 { x0 } else { left };
                let gx1 = if g + 1 == n { x1 } else { right };
                let quad = [gx0 - room, y0 - room, gx1 + room, y1 + room];
                let texels = [
                    tex(quad[0]),
                    v as f32 - room / scale,
                    tex(quad[2]),
                    (v + h) as f32 + room / scale,
                ];
                let along = (arc_at(points, left) / r, arc_at(points, right) / r);
                let own = [tex(gx0), tex(gx1)];
                glyphs.push((
                    first + k,
                    Glyph {
                        quad,
                        texels,
                        own,
                        run,
                        along,
                    },
                ));
            }
        }
        for letter in [false, true] {
            for (at, g) in &glyphs {
                frame.instances.push(g.instance(*at, letter));
            }
        }
        frame.uploads.append(&mut self.atlas.uploads);
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The record lies where the shaders read it: each field at the offset
    /// WGSL's layout gives it (a vec3 on 16 bytes, an f32 or u32 on 4, the
    /// chips' array on 16), in the order `struct DoughWord` declares them,
    /// the whole a multiple of 16.
    #[test]
    fn the_record_lies_where_the_shaders_read_it() {
        let declared = wgsl();
        let mut at = 0usize;
        for (name, ty) in FIELDS {
            assert!(declared.contains(&format!("    {name}: {ty},")), "{name}");
            let (align, size) = match ty {
                "vec3<f32>" => (16, 12),
                "f32" | "u32" | "i32" => (4, 4),
                _ => (16, 16 * CHIPS),
            };
            at = at.next_multiple_of(align) + size;
        }
        assert_eq!(WORD_BYTES as usize, at.next_multiple_of(16));
        use std::mem::offset_of;
        assert_eq!(offset_of!(DoughWord, first), 32 + 16 * CHIPS);
        assert_eq!(offset_of!(DoughWord, glow), 32 + 16 * CHIPS + 64);
    }

    fn snake() -> Snake {
        let notes = [(100.0, 220.0, 300.0), (220.0, 400.0, 260.0)];
        Snake::through(&notes, (100.0, 400.0), 18.0)
    }

    fn make_it<'a>(snake: &'a Snake, look: &'a Look) -> Make<'a> {
        Make {
            key: 9,
            snake,
            radius: snake.radius,
            pair: look.default_pair(),
            progress: 0.4,
            quality: 0.8,
            seek: 0,
            seed: 3,
            look,
            sparkle: 0.5,
            confetti: 0.25,
            glow: Color::TRANSPARENT,
            emit: 0.0,
            unit: 1.0,
            press: 0.0,
            thumb: 1.0,
            lean: 1.0,
            label: None,
        }
    }

    /// A word's string covers its middle line and all it reaches: its
    /// swell, its shade, its glow; its record names its line in the path
    /// buffer, measured, and has no dough on the GPU until it is worked;
    /// worked, it takes the strip's slot, layer and length (the middle line
    /// it was stirred at and the round ends), and the source is placed
    /// along the strip at that length.
    #[test]
    fn a_word_s_string_covers_what_it_reaches() {
        let snake = snake();
        let look = crate::themes::dough::built_in("classic");
        let mut paths = vec![[0.0; 4]; 3];
        let (piece, instance) = make(&make_it(&snake, look), &mut paths, 2);
        assert_eq!(instance.shape[0], 2.0);
        assert!(instance.is(Shape::Dough));
        let w = piece.word;
        assert_eq!((w.first, w.count as usize), (3, snake.points.len()));
        assert!(instance.quad[0] < 100.0 - 18.0 * SWOLLEN && instance.quad[2] > 400.0);
        assert!(instance.quad[1] < 260.0 - 18.0 && instance.quad[3] > 300.0 + 18.0);
        assert_eq!(w.slot, -1);
        let length = paths.last().unwrap()[2] / 18.0;
        assert!((w.length - length).abs() < 1e-4);
        assert_eq!(w.chip_count as usize, look.default_pair().chips.len());
        assert_eq!(w.strip, length + 2.0 * CAP);
        let mut worked = w;
        let first = 0.9 * length;
        let stirred = Worked {
            slot: 4,
            layer: 1,
            length: first,
        };
        worked.worked(Some(stirred), &piece.stir);
        let strip = first + 2.0 * CAP;
        assert_eq!((worked.slot, worked.layer, worked.strip), (4, 1, strip));
        let at = Stir {
            length: first,
            ..piece.stir
        };
        assert_eq!(worked.source, at.source(at.progress)[0]);
        worked.worked(None, &piece.stir);
        assert_eq!(worked.slot, -1);
    }

    /// A label is a glyph an instance, each over its own stretch of the
    /// word (in order, between the word's ends), its quads side by side
    /// over the whole run's; a space has none.
    #[test]
    fn a_label_is_a_glyph_an_instance() {
        let snake = snake();
        let look = crate::themes::dough::built_in("classic");
        let mut stage = crate::gui::stage::Stage::default();
        let mut frame = StageFrame::bare(0.0, &crate::theme::CLASSIC);
        stage.dough_words(&mut frame, &[(make_it(&snake, look), "oh no", 22.0)]);
        let glyphs: Vec<&Instance> = (frame.instances.iter())
            .filter(|i| i.is(Shape::DoughInk) && i.shape[3] == 1.0)
            .collect();
        let halos = (frame.instances.iter())
            .position(|i| i.is(Shape::DoughInk) && i.shape[3] == 1.0)
            .unwrap();
        assert!(frame.instances[halos - 4..halos]
            .iter()
            .all(|i| i.shape[3] == 0.0));
        assert_eq!(glyphs.len(), 4);
        let length = frame.doughs[0].word.length;
        for pair in glyphs.windows(2) {
            // Their own letters side by side.
            assert!(pair[0].color[1] <= pair[1].color[0] + 1e-3);
            assert!(pair[0].shape[2] <= pair[1].shape[1] + 1e-3);
        }
        for g in &glyphs {
            assert!(g.shape[1] < g.shape[2] && g.shape[1] >= 0.0 && g.shape[2] <= length);
            assert!(
                g.uv[0] < g.color[0] && g.color[1] < g.uv[2],
                "room round its letter"
            );
        }
    }
}
