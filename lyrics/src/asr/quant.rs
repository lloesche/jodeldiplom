//! Weights quantised ([`Format`]: 4, 5, 6 or 8 bits, or halves): each
//! row's values (an output's inputs) in groups of [`GROUP`]; at 4 to 6 bits
//! each group is `bits + 1` u32s ([`Format::group_words`]; 8 bits: a byte a
//! value, then the scale and offset):
//!
//! - four of nibbles (each value's low four bits), value `j` of the group
//!   in word `j / 8`, bits `4·(j % 8)` up;
//! - at 5 and 6 bits, `bits - 4` words of each value's high bits, value
//!   `j`'s at bit `(bits - 4)·j` of them (word `4 + (bits - 4)·j / 32`);
//! - one with the group's scale (low half) and offset (high half), each an
//!   IEEE half.
//!
//! A value is `offset + level · scale` (a level of `2^bits` levels: the
//! nibble and the high bits above it). Symmetric rounding (the offset half
//! the levels' scales below zero) and rounding to the group's range (the
//! offset its minimum) both fit; a GPU's kernel reads them the same way.
//! The 4-bit layout is what the player always had (5 words a group); a
//! matrix's format says which it is held in ([`Format`]).

use jodel_tensors::half::{f16_to_f32, f32_to_f16};
use jodel_tensors::kernels::processors;

/// Values a group.
pub const GROUP: usize = 32;
/// u32s a group at 8 bits: eight of bytes (value `j` in word `j / 4`, bits
/// `8·(j % 4)` up), then the scale and offset as at 4 bits.
const GROUP_WORDS_8: usize = 9;

/// How a matrix of the packed file is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// Groups of 32 at 4 bits, a half scale and offset each.
    Q4,
    /// The same at 5 bits.
    Q5,
    /// The same at 6 bits.
    Q6,
    /// The same at 8 bits, a byte a value ([`GROUP_WORDS_8`]).
    Q8,
    /// Halves, two a word.
    F16,
}

impl Format {
    /// Every format, in the order of their bits.
    pub const ALL: [Format; 5] = [Format::Q4, Format::Q5, Format::Q6, Format::Q8, Format::F16];

    /// Its bits a value.
    pub fn bits(self) -> u32 {
        match self {
            Format::Q4 => 4,
            Format::Q5 => 5,
            Format::Q6 => 6,
            Format::Q8 => 8,
            Format::F16 => 16,
        }
    }

    /// The format of `bits` a value (4, 5, 6, 8 or 16).
    pub fn of_bits(bits: u32) -> Option<Format> {
        Format::ALL.into_iter().find(|f| f.bits() == bits)
    }

    /// u32s a group of [`GROUP`] values: at 4 to 6 bits `bits + 1` (the
    /// nibbles, the high bits, the scale and offset).
    pub fn group_words(self) -> usize {
        match self {
            Format::Q8 => GROUP_WORDS_8,
            Format::F16 => 16,
            low => low.bits() as usize + 1,
        }
    }

    /// The high bits a value of a format of nibbles (4 to 6 bits), above
    /// the nibble; none at 8 bits (bytes) and 16.
    fn high_bits(self) -> usize {
        match self {
            Format::Q5 => 1,
            Format::Q6 => 2,
            _ => 0,
        }
    }

    /// `values` (`rows × cols`, `cols` a multiple of [`GROUP`]) held so,
    /// each group fitted to its least squared error (weighted by
    /// `importance`, `cols` long, where given: [`Statistics::mean_squares`],
    /// so the columns that matter most are rounded best): `rows × cols /
    /// GROUP` groups of [`Format::group_words`].
    pub fn hold(
        self,
        values: &[f32],
        shape: (usize, usize),
        importance: Option<&[f32]>,
    ) -> Vec<u32> {
        self.hold_with(values, shape, false, importance)
    }

    /// [`Format::hold`], each group symmetric about zero if asked (half the
    /// levels below it) instead of fitted.
    fn hold_with(
        self,
        values: &[f32],
        (rows, cols): (usize, usize),
        symmetric: bool,
        importance: Option<&[f32]>,
    ) -> Vec<u32> {
        assert_eq!(values.len(), rows * cols);
        assert_eq!(cols % GROUP, 0, "{cols} inputs are not whole groups");
        if let Some(imp) = importance {
            assert_eq!(imp.len(), cols, "an importance a column");
        }
        match self {
            Format::F16 => to_halves(values),
            quantised => quantize_with(values, cols, quantised, symmetric, importance),
        }
    }

    /// The values of row `row` (`cols` wide) of a matrix held so.
    pub fn row(self, q: &[u32], cols: usize, row: usize, out: &mut [f32]) {
        let (groups, n) = (cols / GROUP, self.group_words());
        for g in 0..groups {
            let words = &q[(row * groups + g) * n..][..n];
            let out = &mut out[g * GROUP..][..GROUP];
            if self == Format::F16 {
                for (pair, w) in out.as_chunks_mut::<2>().0.iter_mut().zip(words) {
                    *pair = [f16_to_f32(*w as u16), f16_to_f32((*w >> 16) as u16)];
                }
                continue;
            }
            let scale = f16_to_f32(words[n - 1] as u16);
            let offset = f16_to_f32((words[n - 1] >> 16) as u16);
            let high = self.high_bits();
            for (j, v) in out.iter_mut().enumerate() {
                let level = if self == Format::Q8 {
                    (words[j / 4] >> (8 * (j % 4))) & 0xff
                } else {
                    let at = high * j;
                    let above = (words[4 + at / 32] >> (at % 32)) & ((1 << high) - 1);
                    ((words[j / 8] >> (4 * (j % 8))) & 0xf) | (above << 4)
                };
                *v = offset + level as f32 * scale;
            }
        }
    }
}

/// The groups of `values` held as `format` (not halves), shared out over
/// the processor's threads.
fn quantize_with(
    values: &[f32],
    cols: usize,
    format: Format,
    symmetric: bool,
    importance: Option<&[f32]>,
) -> Vec<u32> {
    let groups = values.len() / GROUP;
    let threads = processors().min(groups.div_ceil(4096)).max(1);
    let per = groups.div_ceil(threads) * GROUP;
    let parts: Vec<Vec<u32>> = std::thread::scope(|s| {
        let handles: Vec<_> = values
            .chunks(per)
            .enumerate()
            .map(|(i, part)| {
                s.spawn(move || {
                    quantize_groups(
                        part,
                        (i * per) % cols,
                        cols,
                        (format, symmetric),
                        importance,
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.concat()
}

/// Whole groups of `values` held as `format` (4, 5, 6 or 8 bits), the
/// first at column `col` of rows `cols` wide.
fn quantize_groups(
    values: &[f32],
    mut col: usize,
    cols: usize,
    (format, symmetric): (Format, bool),
    importance: Option<&[f32]>,
) -> Vec<u32> {
    let (n, high) = (format.group_words(), format.high_bits());
    let levels = ((1u32 << format.bits()) - 1) as f32;
    let mut out = Vec::with_capacity(values.len() / GROUP * n);
    let ones = [1.0f32; GROUP];
    for g in values.as_chunks::<GROUP>().0 {
        let w = importance.map_or(&ones[..], |imp| &imp[col..col + GROUP]);
        col = (col + GROUP) % cols;
        let (scale, offset) = if symmetric {
            // Half the levels below zero: -8 to 7 at 4 bits.
            let below = (levels + 1.0) / 2.0;
            let peak = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = f16_to_f32(f32_to_f16(peak / (below - 1.0)));
            (scale, -below * scale)
        } else {
            fit(g, w, levels)
        };
        let mut words = [0u32; GROUP_WORDS_8];
        for (j, &v) in g.iter().enumerate() {
            let q = if scale > 0.0 {
                ((v - offset) / scale).round().clamp(0.0, levels) as u32
            } else {
                0
            };
            if format == Format::Q8 {
                words[j / 4] |= q << (8 * (j % 4));
            } else {
                words[j / 8] |= (q & 15) << (4 * (j % 8));
                if high > 0 {
                    let at = high * j;
                    words[4 + at / 32] |= (q >> 4) << (at % 32);
                }
            }
        }
        words[n - 1] = u32::from(f32_to_f16(scale)) | (u32::from(f32_to_f16(offset)) << 16);
        out.extend_from_slice(&words[..n]);
    }
    out
}
/// The squared error of `g` held as `offset + level · scale` (levels up to
/// `levels`), each value's weighted by `w`.
fn error_of(g: &[f32], w: &[f32], scale: f32, offset: f32, levels: f32) -> f64 {
    g.iter()
        .zip(w)
        .map(|(&v, &w)| {
            let q = if scale > 0.0 {
                ((v - offset) / scale).round().clamp(0.0, levels)
            } else {
                0.0
            };
            f64::from(w) * f64::from(offset + q * scale - v).powi(2)
        })
        .sum()
}

/// A group's scale and offset (as halves) with the least squared error,
/// levels up to `levels`, each value's weighted by `w`: the range's, or for
/// each of a spread of scales around it, the levels it gives and the scale
/// and offset fitted to them by weighted least squares.
fn fit(g: &[f32], w: &[f32], levels: f32) -> (f32, f32) {
    let half = |x: f32| f16_to_f32(f32_to_f16(x));
    let lo = g.iter().copied().fold(f32::MAX, f32::min);
    let hi = g.iter().copied().fold(f32::MIN, f32::max);
    let offset = half(lo);
    let mut best = (half((hi - offset) / levels), offset);
    if hi <= lo {
        return best;
    }
    let mut least = error_of(g, w, best.0, best.1, levels);
    let n: f64 = w.iter().map(|&w| f64::from(w)).sum();
    for step in 0..=20 {
        let inverse = (levels - 1.0 + 0.1 * step as f32) / (hi - lo);
        let (mut sq, mut sqq, mut sx, mut sqx) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&v, &w) in g.iter().zip(w) {
            let (q, w) = (
                f64::from(((v - lo) * inverse).round().clamp(0.0, levels)),
                f64::from(w),
            );
            sq += w * q;
            sqq += w * q * q;
            sx += w * f64::from(v);
            sqx += w * q * f64::from(v);
        }
        let d = n * sqq - sq * sq;
        if d <= 0.0 {
            continue;
        }
        let scale = half(((n * sqx - sq * sx) / d) as f32);
        let offset = half(((sqq * sx - sq * sqx) / d) as f32);
        if scale <= 0.0 {
            continue;
        }
        let e = error_of(g, w, scale, offset, levels);
        if e < least {
            least = e;
            best = (scale, offset);
        }
    }
    best
}

/// `values` as halves, two a word (nothing lost for a checkpoint kept as
/// bf16 within the halves' range).
fn to_halves(values: &[f32]) -> Vec<u32> {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u32::from(f32_to_f16(p[0])) | (u32::from(f32_to_f16(p[1])) << 16))
        .collect()
}
/// Calibration statistics: for each matrix (by its name in a
/// [`super::packed::PackedModel`]), how many input rows it was seen with
/// and each input column's sum of squares over them. The columns with the
/// most energy are the ones whose weights' rounding matters most
/// ([`Format::hold`]). Sums of any number of runs add up
/// ([`Statistics::add`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Statistics {
    /// Each matrix: its name, its rows, its columns' sums of squares.
    pub matrices: Vec<(String, u64, Vec<f32>)>,
}

const STATS_MAGIC: &[u8; 8] = b"JDLSTAT1";

impl Statistics {
    /// `other`'s added in (a matrix new to these taken as it is).
    pub fn add(&mut self, other: &Statistics) {
        for (name, rows, sums) in &other.matrices {
            match self.matrices.iter_mut().find(|m| &m.0 == name) {
                Some(m) if m.2.len() == sums.len() => {
                    m.1 += rows;
                    for (a, b) in m.2.iter_mut().zip(sums) {
                        *a += b;
                    }
                }
                Some(_) => {}
                None => self.matrices.push((name.clone(), *rows, sums.clone())),
            }
        }
    }

    /// Matrix `name`'s columns' mean squares (`None` when not seen).
    pub fn mean_squares(&self, name: &str) -> Option<Vec<f32>> {
        let (_, rows, sums) = self.matrices.iter().find(|m| m.0 == name)?;
        (*rows > 0).then(|| sums.iter().map(|s| s / *rows as f32).collect())
    }

    /// As a file's bytes: `JDLSTAT1`, then each matrix's name (u16 length,
    /// UTF-8), rows (u64), columns (u32) and sums (f32), little-endian.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = STATS_MAGIC.to_vec();
        for (name, rows, sums) in &self.matrices {
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&(sums.len() as u32).to_le_bytes());
            for s in sums {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out
    }

    /// The statistics built in for a recogniser of sizes `d`: of those
    /// whose every matrix is one of its own, at its columns, and that know
    /// its last layers. The 1.7B's (`models/asr-calibration-1.7b.stats`):
    /// its inputs over the voices of 63 songs (voice-train's, none of the
    /// songs it was measured on), see [`shipped_bits`]. `None` for sizes of
    /// another recogniser.
    pub fn built_in(d: &super::Dims) -> Option<Statistics> {
        if d.enc_layers == 0 || d.layers == 0 {
            return None;
        }
        let shapes = super::packed::recogniser_shapes(d);
        let fits = |s: &Statistics| {
            let cols = |name: &str| {
                shapes.iter().find_map(|(n, shape)| match shape {
                    super::packed::Shape::Matrix(_, cols) if n == name => Some(*cols),
                    _ => None,
                })
            };
            let last = [
                format!("enc{}.qkv.w", d.enc_layers - 1),
                format!("dec{}.qkv.w", d.layers - 1),
            ];
            s.matrices
                .iter()
                .all(|(name, _, sums)| cols(name) == Some(sums.len()))
                && last
                    .iter()
                    .all(|name| s.matrices.iter().any(|m| &m.0 == name))
        };
        let stats =
            Statistics::from_bytes(include_bytes!("../../models/asr-calibration-1.7b.stats"))
                .expect("the built-in calibration statistics");
        fits(&stats).then_some(stats)
    }

    /// From [`Statistics::to_bytes`]'s.
    pub fn from_bytes(data: &[u8]) -> Result<Statistics, String> {
        let broken = || "not calibration statistics, or broken ones".to_owned();
        if data.get(..8) != Some(&STATS_MAGIC[..]) {
            return Err(broken());
        }
        let mut at = 8usize;
        let mut matrices = Vec::new();
        while at < data.len() {
            let mut take = |n: usize| -> Result<&[u8], String> {
                let end = at.checked_add(n).ok_or_else(broken)?;
                let s = data.get(at..end).ok_or_else(broken)?;
                at = end;
                Ok(s)
            };
            let len = take(2)?;
            let len = usize::from(u16::from_le_bytes([len[0], len[1]]));
            let name = String::from_utf8(take(len)?.to_vec()).map_err(|_| broken())?;
            let rows = u64::from_le_bytes(take(8)?.try_into().unwrap());
            let cols = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let bytes = cols.checked_mul(4).ok_or_else(broken)?;
            let sums = take(bytes)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            matrices.push((name, rows, sums));
        }
        Ok(Statistics { matrices })
    }
}

/// The bits each matrix of the player's recogniser (Qwen3-ASR-1.7B) is
/// held at when setup packs it, weighted by its built-in statistics
/// ([`Statistics::built_in`]): 5 bits, the head (tied to the embeddings,
/// kept once) 4; 1.49 GB against the checkpoint's 4.7 GB.
///
/// Measured on the 39 queue songs with the bf16 reference's transcripts
/// (the Python model) and on 142 of the bake-off's (median word error rate
/// against LRCLIB's text): all at 6 bits (1.78 GB) is the reference's, all
/// at 5 too; 4 bits for the head changes 1 % of the words 6 bits write
/// (the head and embeddings are the least sensitive), 4 for the encoder
/// as well raised the bake-off's mean by 2.6 points, while 4 for the
/// decoder's feed-forward or
/// attention, or all at 4 (1.27 GB), turns German singing into English in
/// whole parts (the 1.7B does so now and then in bf16 too: quantising the
/// decoder tips it), its German songs' mean error rate doubling. The
/// statistics: the 1.7B's own inputs over the voices of 63 other songs,
/// gathered by the GPU's engine.
pub fn shipped_bits(name: &str) -> u32 {
    if name == "head" {
        4
    } else {
        5
    }
}

/// The bits a matrix is held at by a spec: `"4"` (or `"16"`, …) for all,
/// or a comma-separated list of `PREFIX:BITS` (the first whose prefix the
/// name starts with), 4 for the rest.
pub fn bits_by(spec: &str) -> impl Fn(&str) -> u32 + '_ {
    move |name| {
        let spec = spec.trim();
        if let Ok(all) = spec.parse::<u32>() {
            return all;
        }
        spec.split(',')
            .filter_map(|part| part.split_once(':'))
            .find(|(prefix, _)| !prefix.trim().is_empty() && name.starts_with(prefix.trim()))
            .and_then(|(_, bits)| bits.trim().parse().ok())
            .unwrap_or(4)
    }
}

/// Each `group` of `values` rounded to `bits` a value: a scale a group
/// (from the largest magnitude when `symmetric`, else from the range, with
/// its minimum).
pub fn round_groups(values: &mut [f32], bits: u32, group: usize, symmetric: bool) {
    let whole = group == GROUP && values.len().is_multiple_of(group);
    let format = Format::of_bits(bits).filter(|f| whole && !(symmetric && *f == Format::F16));
    if let Some(f) = format {
        // Exactly as the format holds them (scales as halves).
        let rows = values.len() / group;
        let q = f.hold_with(values, (rows, group), symmetric, None);
        for (r, row) in values.chunks_exact_mut(group).enumerate() {
            f.row(&q, group, r, row);
        }
        return;
    }
    for g in values.chunks_mut(group) {
        if symmetric {
            let top = (1i32 << (bits - 1)) - 1;
            let peak = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if peak == 0.0 {
                continue;
            }
            let scale = peak / top as f32;
            for v in g.iter_mut() {
                *v = (*v / scale).round().clamp(-(top as f32) - 1.0, top as f32) * scale;
            }
        } else {
            let top = ((1u32 << bits) - 1) as f32;
            let lo = g.iter().copied().fold(f32::MAX, f32::min);
            let hi = g.iter().copied().fold(f32::MIN, f32::max);
            if hi <= lo {
                continue;
            }
            let scale = (hi - lo) / top;
            for v in g.iter_mut() {
                *v = lo + ((*v - lo) / scale).round().clamp(0.0, top) * scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `values` at 4 bits (fitted, or symmetric).
    fn quantize(values: &[f32], rows: usize, cols: usize, symmetric: bool) -> Vec<u32> {
        Format::Q4.hold_with(values, (rows, cols), symmetric, None)
    }

    /// `values` at 4 bits, weighted by `importance`.
    fn quantize_weighted(values: &[f32], rows: usize, cols: usize, importance: &[f32]) -> Vec<u32> {
        Format::Q4.hold(values, (rows, cols), Some(importance))
    }

    /// Row `row` of a 4-bit matrix.
    fn dequantize_row(q: &[u32], cols: usize, row: usize, out: &mut [f32]) {
        Format::Q4.row(q, cols, row, out);
    }

    /// The packed file is the same on every machine, however many threads
    /// pack it: each group is fitted on its own, so however the threads
    /// share the groups out, the words are the same.
    #[test]
    fn packing_does_not_depend_on_how_the_threads_share_it() {
        let (rows, cols) = (96, 256);
        let mut state = 0x2545_f491u32;
        let values: Vec<f32> = (0..rows * cols)
            .map(|_| (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0 - 0.5)
            .collect();
        let importance: Vec<f32> = (0..cols).map(|c| 0.1 + (c % 7) as f32).collect();
        for (imp, format) in [
            (None, Format::Q4),
            (Some(&importance[..]), Format::Q4),
            (Some(&importance[..]), Format::Q6),
            (Some(&importance[..]), Format::Q8),
        ] {
            let whole = quantize_groups(&values, 0, cols, (format, false), imp);
            for per_groups in [1usize, 3, 8, 50, 700] {
                let per = per_groups * GROUP;
                let split: Vec<u32> = values
                    .chunks(per)
                    .enumerate()
                    .flat_map(|(i, part)| {
                        quantize_groups(part, (i * per) % cols, cols, (format, false), imp)
                    })
                    .collect();
                assert_eq!(split, whole, "split every {per_groups} groups");
            }
            assert_eq!(quantize_with(&values, cols, format, false, imp), whole);
        }
    }

    /// Known matrices (even, with outliers, flat, tiny) quantised and read
    /// back group by group: each group's error within the 4-bit bound (its
    /// root mean square at most half the range's step, with the halves'
    /// rounding), and the fitted words, plain or weighted, never further off
    /// than the range's own fit under the same weights.
    #[test]
    fn quantised_groups_come_back_within_the_bound_and_no_worse_than_the_range() {
        let (rows, cols) = (16, 128);
        let mut state = 0x6d2b_79f5u32;
        let mut next = || (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0;
        let even: Vec<f32> = (0..rows * cols).map(|_| next() - 0.5).collect();
        let spiky: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let v = (next() + next() + next() - 1.5) * 0.02;
                if i % 37 == 0 {
                    v * 60.0
                } else {
                    v
                }
            })
            .collect();
        let flat: Vec<f32> = (0..rows * cols)
            .map(|i| if i % 64 < 32 { 0.25 } else { -1e-3 })
            .collect();
        let tiny: Vec<f32> = (0..rows * cols).map(|_| (next() - 0.5) * 1e-4).collect();
        let importance: Vec<f32> = (0..cols).map(|_| 1e-3 + next() * next() * 10.0).collect();
        let half = |x: f32| f16_to_f32(f32_to_f16(x));
        for values in [&even, &spiky, &flat, &tiny] {
            for weights in [None, Some(&importance)] {
                let q = match weights {
                    None => quantize(values, rows, cols, false),
                    Some(imp) => quantize_weighted(values, rows, cols, imp),
                };
                let mut back = vec![0.0f32; cols];
                for row in 0..rows {
                    dequantize_row(&q, cols, row, &mut back);
                    for start in (0..cols).step_by(GROUP) {
                        let g = &values[row * cols + start..][..GROUP];
                        let b = &back[start..start + GROUP];
                        let w =
                            weights.map_or(&[1.0f32; GROUP][..], |imp| &imp[start..start + GROUP]);
                        let lo = g.iter().copied().fold(f32::MAX, f32::min);
                        let hi = g.iter().copied().fold(f32::MIN, f32::max);
                        let (offset, step) = (half(lo), half((hi - half(lo)) / 15.0));
                        let range = error_of(g, w, step, offset, 15.0);
                        let got: f64 = (g.iter().zip(b).zip(w))
                            .map(|((&v, &r), &w)| f64::from(w) * f64::from(r - v).powi(2))
                            .sum();
                        assert!(got <= range * (1.0 + 1e-6) + 1e-18, "{got} > {range}");
                        let plain: f64 = (g.iter().zip(b))
                            .map(|(&v, &r)| f64::from(r - v).powi(2))
                            .sum();
                        let rms = (plain / GROUP as f64).sqrt();
                        let bound =
                            f64::from(step) * 0.5 * 1.01 + f64::from((lo - offset).abs()) + 1e-7;
                        if weights.is_none() {
                            assert!(rms <= bound, "{rms} > {bound}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn statistics_add_up_and_read_back() {
        let mut a = Statistics {
            matrices: vec![("x.w".into(), 2, vec![1.0, 4.0])],
        };
        let b = Statistics {
            matrices: vec![
                ("x.w".into(), 1, vec![2.0, 2.0]),
                ("y.w".into(), 5, vec![5.0]),
            ],
        };
        a.add(&b);
        assert_eq!(a.mean_squares("x.w"), Some(vec![1.0, 2.0]));
        assert_eq!(a.mean_squares("y.w"), Some(vec![1.0]));
        assert_eq!(Statistics::from_bytes(&a.to_bytes()), Ok(a));
        assert!(Statistics::from_bytes(b"nope").is_err());
        let mut trailing = b.to_bytes();
        trailing.push(0x42);
        assert!(Statistics::from_bytes(&trailing).is_err());
        // Huge column count is rejected without overflowing.
        let mut huge = STATS_MAGIC.to_vec();
        huge.extend_from_slice(&1u16.to_le_bytes());
        huge.push(b'a');
        huge.extend_from_slice(&1u64.to_le_bytes());
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Statistics::from_bytes(&huge).is_err());
    }

    #[test]
    fn bits_are_given_by_prefix() {
        let all = bits_by("16");
        assert_eq!(all("dec3.qkv.w"), 16);
        let some = bits_by("dec:8, enc:16");
        assert_eq!(some("dec3.qkv.w"), 8);
        assert_eq!(some("enc0.up.w"), 16);
        assert_eq!(some("embed"), 4);
    }

    #[test]
    fn halves_round_trip() {
        for x in [0.0f32, 1.0, -2.5, 0.1, 65504.0, 6.1e-5, 3.0e-7, -1e-3] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() <= x.abs() * 1e-3 + 6e-8, "{x} -> {back}");
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
    }

    #[test]
    fn the_fitted_group_errs_no_more_than_its_range() {
        // A group with one outlier: the range wastes most steps on it.
        let mut g: Vec<f32> = (0..32)
            .map(|i| ((i * 13 % 32) as f32 - 16.0) / 100.0)
            .collect();
        g[5] = 1.5;
        let lo = g.iter().copied().fold(f32::MAX, f32::min);
        let hi = g.iter().copied().fold(f32::MIN, f32::max);
        let ones = [1.0; 32];
        let range = error_of(
            &g,
            &ones,
            f16_to_f32(f32_to_f16((hi - lo) / 15.0)),
            f16_to_f32(f32_to_f16(lo)),
            15.0,
        );
        let (s, o) = fit(&g, &ones, 15.0);
        assert!(error_of(&g, &ones, s, o, 15.0) <= range);
    }

    #[test]
    fn weighted_rounding_favours_the_columns_that_matter() {
        // Two rows of a group: the first column carries all the signal.
        let values: Vec<f32> = (0..64)
            .map(|i| ((i * 29 % 64) as f32 - 31.5) / 40.0)
            .collect();
        let mut importance = vec![1e-3f32; 32];
        importance[0] = 1.0;
        importance[1] = 1.0;
        let plain = quantize(&values, 2, 32, false);
        let weighted = quantize_weighted(&values, 2, 32, &importance);
        let err = |q: &[u32]| {
            let mut sum = 0.0f64;
            for row in 0..2 {
                let mut back = [0.0f32; 32];
                dequantize_row(q, 32, row, &mut back);
                for j in 0..32 {
                    let d = f64::from(back[j] - values[row * 32 + j]);
                    sum += f64::from(importance[j]) * d * d;
                }
            }
            sum
        };
        assert!(err(&weighted) <= err(&plain) + 1e-12);
        // All columns alike: the same as without weights.
        assert_eq!(quantize_weighted(&values, 2, 32, &[1.0; 32]), plain);
    }

    /// Each format's words come back through [`Format::row`]: within half
    /// a step of each group's range at 4, 5 and 6 bits (the step halving
    /// with each bit), within an 8-bit step, and as halves give them.
    #[test]
    fn every_format_comes_back_within_its_step() {
        let (rows, cols) = (8, 96);
        let mut state = 0x1234_5679u32;
        let values: Vec<f32> = (0..rows * cols)
            .map(|_| (jodel_dsp::xorshift32(&mut state) >> 8) as f32 / 16_777_216.0 - 0.5)
            .collect();
        let mut worst = Vec::new();
        for f in Format::ALL {
            let q = f.hold(&values, (rows, cols), None);
            assert_eq!(q.len(), rows * cols / GROUP * f.group_words(), "{f:?}");
            let mut back = vec![0.0f32; cols];
            let mut most = 0.0f64;
            for row in 0..rows {
                f.row(&q, cols, row, &mut back);
                for (start, g) in values[row * cols..][..cols].chunks(GROUP).enumerate() {
                    let lo = g.iter().copied().fold(f32::MAX, f32::min);
                    let hi = g.iter().copied().fold(f32::MIN, f32::max);
                    let step = f64::from((hi - lo) / ((1u64 << f.bits().min(8)) - 1) as f32);
                    let squares: f64 = (g.iter().zip(&back[start * GROUP..]))
                        .map(|(&a, &b)| f64::from(a - b).powi(2))
                        .sum();
                    let rms = (squares / GROUP as f64).sqrt();
                    // Half a step's rounding, the halves' scale and offset's.
                    assert!(
                        rms <= step * 0.5 + 1e-3 * f64::from(hi.abs().max(lo.abs())),
                        "{f:?}: {rms} of {step}"
                    );
                    most = most.max(rms);
                }
            }
            worst.push(most);
        }
        // More bits, less error: 4, 5, 6, 8 and 16.
        assert!(worst.windows(2).all(|w| w[1] < w[0]), "{worst:?}");
        assert_eq!(Format::of_bits(6), Some(Format::Q6));
        assert_eq!(Format::of_bits(7), None);
        // At 4 bits, the layout the player always had.
        assert_eq!(
            Format::Q4.hold(&values, (rows, cols), None),
            quantize(&values, rows, cols, false)
        );
    }

    #[test]
    fn a_group_comes_back_within_half_a_step() {
        let values: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 64) as f32 - 31.0) / 50.0)
            .collect();
        for symmetric in [false, true] {
            let q = quantize(&values, 2, 32, symmetric);
            assert_eq!(q.len(), 2 * Format::Q4.group_words());
            for row in 0..2 {
                let mut back = [0.0f32; 32];
                dequantize_row(&q, 32, row, &mut back);
                let g = &values[row * 32..][..32];
                // A step is at most a seventh of the largest magnitude.
                let step = g.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 7.0;
                for (a, b) in g.iter().zip(&back) {
                    assert!((a - b).abs() <= step * 0.501 + 1e-4, "{a} {b} {symmetric}");
                }
            }
        }
    }
}
