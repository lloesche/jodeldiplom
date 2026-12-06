//! Text with letters running right to left, laid out as the Unicode
//! bidirectional algorithm orders it (each paragraph's direction from its
//! first strong letter; runs of numbers and embedded left-to-right words
//! each their own way) and shaped by HarfRust run by run, font by font (a
//! run in the fonts [`BigText`] picks for its characters): Arabic in its
//! joined forms, Hebrew's first letter rightmost. Each text and size laid
//! out once ([`Kept`]).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use harfrust::{
    Direction, ShapeOptions, ShaperData, ShaperInstance, Tag, UnicodeBuffer, Variation,
};
use unicode_bidi::BidiInfo;

use super::{BigText, Face, Glyph};

/// The most texts kept laid out before they are laid out again.
const KEPT: usize = 512;

/// A glyph of shaped text: its glyph, where its pen is across from the
/// text's left and how far down it is moved (pixels at its size).
pub(super) struct Laid {
    pub glyph: Arc<Glyph>,
    pub x: f32,
    pub y: f32,
}

/// A text laid out: the text, its size (a quarter pixel's steps), its
/// glyphs left to right and its width.
struct Shaped {
    text: Box<str>,
    size: u32,
    laid: Arc<[Laid]>,
    width: f32,
}

/// Texts laid out, by their text's and size's hash: found again with no
/// allocation.
#[derive(Default)]
pub(super) struct Kept(HashMap<u64, Shaped>);

/// The hash `text` at `size` is kept by.
fn key(text: &str, size: u32) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (text, size).hash(&mut h);
    h.finish()
}

impl BigText {
    /// `text` at `px` laid out and shaped (kept): its glyphs left to right
    /// and its width.
    pub(super) fn shape(&mut self, text: &str, px: f32) -> (Arc<[Laid]>, f32) {
        let size = (px * 4.0).round() as u32;
        let k = key(text, size);
        if let Some(s) = self
            .shaped
            .0
            .get(&k)
            .filter(|s| s.size == size && *s.text == *text)
        {
            return (Arc::clone(&s.laid), s.width);
        }
        let mut laid = Vec::new();
        let width = self.lay(text, px, &mut laid);
        let laid: Arc<[Laid]> = laid.into();
        if self.shaped.0.len() >= KEPT {
            self.shaped.0.clear();
        }
        let kept = Shaped {
            text: text.into(),
            size,
            laid: Arc::clone(&laid),
            width,
        };
        self.shaped.0.insert(k, kept);
        (laid, width)
    }

    /// `text`'s glyphs at `px` into `out`, left to right: each paragraph's
    /// runs in their visual order, a run going right to left shaped that
    /// way, its pieces in another font in their order from its right.
    /// Returns where the pen ends.
    fn lay(&mut self, text: &str, px: f32, out: &mut Vec<Laid>) -> f32 {
        let info = BidiInfo::new(text, None);
        let mut pen = 0.0;
        for para in &info.paragraphs {
            let (levels, runs) = info.visual_runs(para, para.range.clone());
            for run in runs {
                let rtl = levels[run.start].is_rtl();
                let mut pieces = self.pieces(text, run);
                if rtl {
                    pieces.reverse();
                }
                for (range, font) in pieces {
                    pen = self.shape_piece(&text[range], &font, (rtl, px), pen, out);
                }
            }
        }
        pen
    }

    /// The pieces of `text` over `run`, each in one font: the one
    /// [`BigText`] picks for its characters.
    fn pieces(&mut self, text: &str, run: Range<usize>) -> Vec<(Range<usize>, FontRef<'static>)> {
        let mut pieces: Vec<(Range<usize>, FontRef<'static>)> = Vec::new();
        for (i, c) in text[run.clone()].char_indices() {
            let (from, to) = (run.start + i, run.start + i + c.len_utf8());
            let Some(font) = self.font_for(c) else {
                continue;
            };
            match pieces.last_mut() {
                Some((r, f)) if r.end == from && same(f, &font) => r.end = to,
                _ => pieces.push((from..to, font)),
            }
        }
        pieces
    }

    /// `piece` shaped in `font` at `px` (right to left if `rtl`), its
    /// glyphs into `out` from `pen` on; where the pen ends.
    fn shape_piece(
        &mut self,
        piece: &str,
        font: &FontRef<'static>,
        (rtl, px): (bool, f32),
        pen: f32,
        out: &mut Vec<Laid>,
    ) -> f32 {
        let Ok(face) = harfrust::FontRef::from_index(font.font_data(), 0) else {
            return pen;
        };
        let data = ShaperData::new(&face);
        // The face's weight where the font is its own (a variable one).
        let own = self.own_font().is_some_and(|f| same(&f, font));
        let weight = match self.face {
            Face::Words(w) | Face::Shout(w) if own => Some(f32::from(w)),
            _ => None,
        };
        let instance = weight.map(|w| {
            let wght = Variation {
                tag: Tag::new(b"wght"),
                value: w,
            };
            ShaperInstance::from_variations(&face, [wght])
        });
        let shaper = data.shaper(&face).instance(instance.as_ref()).build();
        let mut buffer = UnicodeBuffer::new();
        buffer.push_str(piece);
        buffer.guess_segment_properties();
        buffer.set_direction(if rtl {
            Direction::RightToLeft
        } else {
            Direction::LeftToRight
        });
        let shaped = shaper.shape(buffer, ShapeOptions::new());
        // Font units to pixels as the glyphs are made at `px`.
        let units = font.as_scaled(PxScale::from(px)).h_scale_factor();
        let mut pen = pen;
        for (info, at) in shaped.glyph_infos().iter().zip(shaped.glyph_positions()) {
            let id = u16::try_from(info.glyph_id).unwrap_or(0);
            if let Some(glyph) = self.glyph_of(font, id, px) {
                out.push(Laid {
                    glyph,
                    x: pen + at.x_offset as f32 * units,
                    y: -(at.y_offset as f32) * units,
                });
            }
            pen += at.x_advance as f32 * units;
        }
        pen
    }

    /// Its face's own font, read once.
    fn own_font(&mut self) -> Option<FontRef<'static>> {
        let face = self.face;
        (self
            .fonts
            .get_or_insert_with(|| (face.font(), face.second()))
            .0)
            .clone()
    }
}

/// Whether `a` and `b` are the same font (the same data).
fn same(a: &FontRef<'static>, b: &FontRef<'static>) -> bool {
    std::ptr::eq(a.font_data().as_ptr(), b.font_data().as_ptr())
}

#[cfg(test)]
mod tests {
    use super::super::BigText;
    use super::*;

    /// The font a test's letters are drawn in, where this system has one
    /// that holds them (none: the test has nothing to check).
    fn font_for(c: char) -> Option<FontRef<'static>> {
        let font = BigText::of(Face::BUBBLE).font_for(c);
        let font = font.filter(|f| f.glyph_id(c).0 != 0);
        // Windows always has one (Segoe UI).
        assert!(font.is_some() || !cfg!(windows), "no font for {c}");
        font
    }

    /// A Hebrew word's first letter is drawn rightmost: its glyphs lie
    /// left to right from its last letter to its first.
    #[test]
    fn a_hebrew_word_starts_at_its_right() {
        let word = "שלום";
        let Some(font) = font_for('ש') else {
            return;
        };
        let mut text = BigText::of(Face::BUBBLE);
        let (laid, width) = text.shape(word, 40.0);
        assert_eq!(laid.len(), 4, "a glyph a letter");
        assert!(width > 0.0);
        let first = text.glyph_of(&font, font.glyph_id('ש').0, 40.0).unwrap();
        let last = laid.last().unwrap();
        assert!(Arc::ptr_eq(&last.glyph, &first), "ש rightmost");
        let xs: Vec<f32> = laid.iter().map(|l| l.x).collect();
        assert!(xs.windows(2).all(|w| w[0] < w[1]), "{xs:?}");
    }

    /// An Arabic word's glyphs come out right to left in their joined
    /// forms: none of them its letter's form alone, the first letter's
    /// glyph rightmost.
    #[test]
    fn an_arabic_word_is_joined_and_starts_at_its_right() {
        let word = "حبيبي";
        let Some(font) = font_for('ح') else {
            return;
        };
        let mut text = BigText::of(Face::BUBBLE);
        let (laid, _) = text.shape(word, 40.0);
        assert!(!laid.is_empty());
        let alone: Vec<Arc<Glyph>> = (word.chars())
            .filter_map(|c| text.glyph_of(&font, font.glyph_id(c).0, 40.0))
            .collect();
        // The hah (initial form) and the last yeh (final form) are joined:
        // neither is its isolated glyph.
        let rightmost = &laid.last().unwrap().glyph;
        assert!(!Arc::ptr_eq(rightmost, &alone[0]), "ح joined");
        let leftmost = &laid[0].glyph;
        assert!(!Arc::ptr_eq(leftmost, &alone[4]), "ي joined");
        let xs: Vec<f32> = laid.iter().map(|l| l.x).collect();
        assert!(xs.windows(2).all(|w| w[0] <= w[1]), "{xs:?}");
    }

    /// A right-to-left line keeps an English word and a number inside it
    /// in their own order: the line's first word rightmost, the English
    /// word's letters left to right.
    #[test]
    fn a_mixed_line_keeps_each_run_its_way() {
        if font_for('ש').is_none() {
            return;
        }
        let mut text = BigText::of(Face::LINE);
        let line = "שלום hello 42";
        let (laid, width) = text.shape(line, 40.0);
        let hello = text.measure("hello", 40.0);
        let shalom = text.shape("שלום", 40.0).1;
        assert!((width - text.shape(line, 40.0).1).abs() < 1e-3);
        // Rightmost is the Hebrew word: the last glyphs past the English.
        assert!(laid.last().unwrap().x > width - shalom - 1.0);
        assert!(hello > 0.0 && width > hello + shalom);
    }
}
