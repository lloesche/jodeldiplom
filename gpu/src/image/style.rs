//! A house style for the transformer ([`Style`]): a LoRA (low-rank changes
//! to its matrices, as ostris' ai-toolkit saves one: `diffusion_model.<the
//! matrix>.lora_A.weight` `[rank][k]` and `.lora_B.weight` `[n][rank]`, its
//! alpha the rank, so a matrix's change is B · A) merged into BFL's FP8
//! matrices as they are loaded, at strength 1. Each matrix it names is
//! turned to numbers (its FP8 values times the checkpoint's scale), changed,
//! and rounded to FP8 again (E4M3, to nearest, held at ±448) with a scale of
//! its own for each 64 rows and 128 values, the blocks the GPU's FP8
//! matrices are read in: one scale for the whole matrix would keep only
//! some 40 % of the change, one per block nearly all of it.

use std::cell::Cell;
use std::collections::BTreeMap;

use jodel_tensors::kernels::{par_chunks, threads};
use jodel_tensors::{DType, SafeTensors};

use super::weights::{Fp8, Later, Source};

/// The largest E4M3 value (`0x7e`; `0x7f` is not a number).
const E4M3_MAX: f32 = 448.0;

/// The rows and the values of a row that share a scale.
const ROWS: usize = 64;
const VALUES: usize = 128;

/// One FP8 (E4M3) byte's value.
pub(crate) fn e4m3(b: u8) -> f32 {
    let e = i32::from((b >> 3) & 15);
    let m = f32::from(b & 7);
    let v = if e == 0 {
        m * 2f32.powi(-9)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// `x` as an FP8 (E4M3) byte: held at ±448, rounded to the nearest value
/// (a tie to the even one), as PyTorch rounds to `float8_e4m3fn`.
pub(crate) fn to_e4m3(x: f32) -> u8 {
    let bits = x.clamp(-E4M3_MAX, E4M3_MAX).to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7fff_ffff;
    let magnitude = if abs < 121 << 23 {
        // Under 2^-6, the least normal value: steps of 2^-9, rounded by
        // adding 2^14 in f32 (whose last place there is 2^-9).
        let lift = 141u32 << 23;
        (f32::from_bits(abs) + f32::from_bits(lift)).to_bits() - lift
    } else {
        // The exponent rebased from 127 to 7, the mantissa's 20 lowest
        // bits rounded away, a tie to an even mantissa.
        let odd = (abs >> 20) & 1;
        (abs.wrapping_sub(120 << 23) + 0x7_ffff + odd) >> 20
    };
    sign | magnitude as u8
}

/// A matrix a style changes: its LoRA's pair (`lora_A`, `lora_B`), and
/// whether the transformer has asked for it yet.
struct Pair {
    a: String,
    b: String,
    used: Cell<bool>,
}

/// A house style for the transformer's FP8 matrices: its LoRA and the
/// matrices it changes, each checked as the transformer's packing asks for
/// it ([`Style::fp8`]) and merged as it goes up ([`Later`]), so the
/// processor holds one merged matrix at a time; none without a style
/// ([`Style::default`]).
#[derive(Default)]
pub(crate) struct Style {
    lora: Option<SafeTensors>,
    pairs: BTreeMap<String, Pair>,
}

impl Style {
    /// The style of `lora`: every tensor of it must be one of a pair, each
    /// pair a matrix's `lora_A` and `lora_B`; an error names the first that
    /// is not.
    pub(crate) fn new(lora: SafeTensors) -> Result<Style, String> {
        let mut halves: BTreeMap<&str, [Option<&str>; 2]> = BTreeMap::new();
        for key in lora.names() {
            let module = key.strip_prefix("diffusion_model.").and_then(|k| {
                (k.strip_suffix(".lora_A.weight").map(|m| (m, 0)))
                    .or_else(|| k.strip_suffix(".lora_B.weight").map(|m| (m, 1)))
            });
            let Some((module, i)) = module else {
                return Err(format!(
                    "the style's {key} is not a LoRA's diffusion_model.<matrix>.lora_A or lora_B"
                ));
            };
            halves.entry(module).or_default()[i] = Some(key);
        }
        let mut pairs = BTreeMap::new();
        for (module, half) in halves {
            let [Some(a), Some(b)] = half else {
                return Err(format!(
                    "the style's {module} has not both lora_A and lora_B"
                ));
            };
            let pair = Pair {
                a: a.to_owned(),
                b: b.to_owned(),
                used: Cell::new(false),
            };
            pairs.insert(module.to_owned(), pair);
        }
        Ok(Style {
            lora: Some(lora),
            pairs,
        })
    }

    /// The FP8 matrix `name` (`n × k`) from the checkpoint `src`: as BFL's
    /// checkpoint holds it ([`Fp8::per_tensor`]) where the style does not
    /// change it; else with its change merged into it as it goes up ([`Later`]:
    /// on the processor, a group of rows at a time on each of [`threads`]).
    /// An error says what does not fit: the checkpoint's matrix missing,
    /// not FP8, of another shape, or not in blocks of 64 rows and 128
    /// values; the pair of another shape; a value of it NaN or infinite.
    pub(crate) fn fp8<'a>(
        &'a self,
        src: Source<'a>,
        name: &str,
        (n, k): (usize, usize),
    ) -> Result<Fp8<'a>, String> {
        let Some(pair) = self.pairs.get(name) else {
            return Fp8::per_tensor(src, name, (n, k));
        };
        pair.used.set(true);
        if !n.is_multiple_of(ROWS) || !k.is_multiple_of(VALUES) {
            return Err(format!(
                "the style changes {name}, {n} × {k}: not in blocks of {ROWS} rows and {VALUES} \
                 values"
            ));
        }
        let weight = src.bytes(&format!("{name}.weight"), DType::F8E4M3, &[n, k]);
        let w = weight.map_err(|e| format!("the style changes {name}: {e}"))?;
        let scale = src.scalar(&format!("{name}.weight_scale"))?;
        let (Some(w), Some(lora)) = (w, &self.lora) else {
            // Shapes alone: the merged matrix's scales, none read.
            let scales = vec![0.0; n / ROWS * (k / VALUES)];
            return Ok(Fp8 {
                bytes: None,
                n,
                k,
                scales,
            });
        };
        let (a, b) = (pair.a.as_str(), pair.b.as_str());
        let rank = match lora.raw(a)?.1 {
            &[rank, ka] if ka == k && rank > 0 => rank,
            s => return Err(format!("the style's {a} is {s:?}, not [rank, {k}]")),
        };
        if lora.raw(b)?.1 != [n, rank] {
            let s = lora.raw(b)?.1;
            return Err(format!("the style's {b} is {s:?}, not [{n}, {rank}]"));
        }
        for (t, shape) in [(a, [rank, k]), (b, [n, rank])] {
            if !lora.get(t, &shape)?.iter().all(|x| x.is_finite()) {
                return Err(format!("the style's {t} holds NaN or infinity"));
            }
        }
        Ok(Later::fp8((n, k), move || {
            let get = |t: &str, shape: &[usize]| lora.get(t, shape).expect("read as checked");
            merged_matrix(w, scale, &get(a, &[rank, k]), &get(b, &[n, rank]), (n, k))
        }))
    }

    /// Whether the transformer has asked for every matrix the style
    /// changes ([`Style::fp8`]): an error names those it has not (a style
    /// for another model, or a matrix it does not take as FP8).
    pub(crate) fn all_used(&self) -> Result<(), String> {
        let unused: Vec<&str> = (self.pairs.iter())
            .filter(|(_, p)| !p.used.get())
            .map(|(m, _)| m.as_str())
            .collect();
        match unused.is_empty() {
            true => Ok(()),
            false => Err(format!(
                "the style changes {}, which the transformer has not as FP8 matrices",
                unused.join(", ")
            )),
        }
    }
}

/// The FP8 matrix `w` (`n × k`, times `scale`) with `b · a` added, rounded
/// to FP8 with a scale per block (`n / 64 × k / 128`), a group of 64 rows
/// at a time on each thread: its bytes and scales.
fn merged_matrix(
    w: &[u8],
    scale: f32,
    a: &[f32],
    b: &[f32],
    (n, k): (usize, usize),
) -> (Vec<u8>, Vec<f32>) {
    let rank = a.len() / k;
    let mut bytes = vec![0u8; n * k];
    let mut scales = vec![0f32; n / ROWS * (k / VALUES)];
    let mut groups: Vec<(&mut [u8], &mut [f32])> = (bytes.chunks_mut(ROWS * k))
        .zip(scales.chunks_mut(k / VALUES))
        .collect();
    let values: [f32; 256] = std::array::from_fn(|q| e4m3(q as u8) * scale);
    par_chunks(&mut groups, 1, threads(), |g, group| {
        let (out, scales) = &mut group[0];
        let rows = g * ROWS..(g + 1) * ROWS;
        let w = &w[rows.start * k..rows.end * k];
        let b = &b[rows.start * rank..rows.end * rank];
        merged_rows(w, &values, a, b, out, scales);
    });
    (bytes, scales)
}

jodel_tensors::fast! {
    /// 64 rows of FP8 bytes `w` (their values `values`) with `b · a` added
    /// (`b` their 64 rows of the change's `rank`, `a` its `rank` rows), as
    /// FP8 into `out`, each block of 128 values its scale in `scales`. In
    /// f32, as PyTorch adds them: the change summed over its rank in order,
    /// then added to the weight; a block's scale its largest magnitude over
    /// 448 (at least 10⁻¹² over it), its values divided by it.
    fn merged_rows(
        w: &[u8],
        values: &[f32; 256],
        a: &[f32],
        b: &[f32],
        out: &mut [u8],
        scales: &mut [f32],
    ) {
        let k = w.len() / ROWS;
        let rank = b.len() / ROWS;
        let mut x = vec![0f32; ROWS * k];
        for (i, row) in x.chunks_exact_mut(k).enumerate() {
            for (r, &br) in b[i * rank..(i + 1) * rank].iter().enumerate() {
                for (d, &ar) in row.iter_mut().zip(&a[r * k..(r + 1) * k]) {
                    *d += br * ar;
                }
            }
            for (d, &q) in row.iter_mut().zip(&w[i * k..(i + 1) * k]) {
                *d += values[usize::from(q)];
            }
        }
        for (c, s) in scales.iter_mut().enumerate() {
            let cols = c * VALUES..(c + 1) * VALUES;
            let most = (x.chunks_exact(k))
                .flat_map(|row| &row[cols.clone()])
                .fold(0f32, |m, v| m.max(v.abs()));
            *s = most.max(1e-12) / E4M3_MAX;
            for (row, q) in x.chunks_exact(k).zip(out.chunks_exact_mut(k)) {
                for (q, v) in q[cols.clone()].iter_mut().zip(&row[cols.clone()]) {
                    *q = to_e4m3(v / *s);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::safetensors;
    use super::super::weights::Bytes;
    use super::*;

    /// bf16 bytes of `values` (each one bf16 holds).
    fn bf16(values: &[f32]) -> Vec<u8> {
        (values.iter())
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// A checkpoint of one FP8 matrix `m` (`n × k`, its bytes `w`, its
    /// scale 1) and another, `u`, that no style changes.
    fn checkpoint(w: Vec<u8>, (n, k): (usize, usize)) -> SafeTensors {
        let one = 1f32.to_le_bytes().to_vec();
        SafeTensors::parse(safetensors(&[
            ("m.weight", "F8_E4M3", &[n, k], w),
            ("m.weight_scale", "F32", &[], one.clone()),
            ("u.weight", "F8_E4M3", &[64, 128], vec![0x38; 64 * 128]),
            ("u.weight_scale", "F32", &[], one),
        ]))
        .unwrap()
    }

    /// A LoRA of `module`: `a` (`rank × k`) and `b` (`n × rank`).
    fn lora(module: &str, (a, ka): (&[f32], usize), (b, nb): (&[f32], usize)) -> SafeTensors {
        let rank = a.len() / ka;
        let (a_name, b_name) = (
            format!("diffusion_model.{module}.lora_A.weight"),
            format!("diffusion_model.{module}.lora_B.weight"),
        );
        SafeTensors::parse(safetensors(&[
            (&a_name, "BF16", &[rank, ka], bf16(a)),
            (&b_name, "BF16", &[nb, rank], bf16(b)),
        ]))
        .unwrap()
    }

    /// E4M3 to the nearest value, a tie to the even mantissa, held at
    /// ±448 (never `0x7f`, not a number), its subnormals in steps of 2^-9;
    /// every byte but the two not-numbers comes back as itself.
    #[test]
    fn values_round_to_the_nearest_e4m3() {
        for (x, want) in [
            (1.0, 0x38),
            (1.0625, 0x38),
            (1.1875, 0x3a),
            (-1.1875, 0xba),
            (448.0, 0x7e),
            (460.0, 0x7e),
            (1e9, 0x7e),
            (-1e9, 0xfe),
            (2f32.powi(-10), 0x00),
            (3.0 * 2f32.powi(-10), 0x02),
            (7.5 * 2f32.powi(-9), 0x08),
            (0.0, 0x00),
        ] {
            assert_eq!(to_e4m3(x), want, "{x}");
        }
        for b in (0..=255u8).filter(|b| b & 0x7f != 0x7f) {
            assert_eq!(to_e4m3(e4m3(b)), b, "{b:#04x}");
        }
    }

    /// A matrix of 128 × 256 merged, by hand: in the first block (scale
    /// 1, all 1.0) the change makes 3.5 its largest, so its scale is
    /// 3.5 / 448 = 2^-7 and 1.0 is 128 (`0x70`); 1.0625 is 136, a tie
    /// rounded down to 128, 1.1875 is 152, a tie rounded up to 160
    /// (`0x72`), -1 is -128 (`0xf0`), 0 is 0. The second block, unchanged
    /// (2.0, one 7.0), takes 7 / 448 = 2^-6: 2.0 is again 128, 7.0 is 448.
    /// The last 64 rows, zeros, take the least scale (10⁻¹² / 448).
    #[test]
    fn a_matrix_merges_as_reckoned_by_hand() {
        let (n, k) = (128, 256);
        let mut w = vec![0u8; n * k];
        for row in w[..64 * k].chunks_exact_mut(k) {
            row[..128].fill(0x38);
            row[128..].fill(0x40);
        }
        w[5 * k + 200] = 0x4e;
        let t = checkpoint(w, (n, k));
        // A: e0, and e1 with half of e0; B: the rows' changes.
        let mut a = vec![0f32; 2 * k];
        a[0] = 1.0;
        (a[k], a[k + 1]) = (0.5, 1.0);
        let mut b = vec![0f32; n * 2];
        b[..6].copy_from_slice(&[2.5, 0.0, -0.03125, 0.1875, -1.5, -1.0]);
        let style = Style::new(lora("m", (&a, k), (&b, n))).unwrap();
        let m = style.fp8(Source::Checkpoint(&t), "m", (n, k)).unwrap();
        let Some(Bytes::Later(merged, rows)) = &m.bytes else {
            panic!("merged as it goes up");
        };
        assert_eq!(*rows, 0..n * k);
        let (bytes, scales) = merged.made();
        let least = 1e-12f32 / 448.0;
        assert_eq!(scales, [2f32.powi(-7), 2f32.powi(-6), least, least]);
        let mut want = vec![0u8; n * k];
        for row in want[..64 * k].chunks_exact_mut(k) {
            row[..128].fill(0x70);
            row[128..].fill(0x70);
        }
        want[5 * k + 200] = 0x7e;
        // Row 0: 1 + 2.5; row 1: 1 - 0.03125 + 0.1875 · 0.5 (1.0625), 1 +
        // 0.1875; row 2: 1 - 1.5 - 1 · 0.5, 1 - 1.
        (want[0], want[k], want[k + 1]) = (0x7e, 0x70, 0x72);
        (want[2 * k], want[2 * k + 1]) = (0xf0, 0x00);
        assert_eq!(bytes, &want[..]);
        // A matrix the style does not name is the checkpoint's own.
        let u = style.fp8(Source::Checkpoint(&t), "u", (64, 128)).unwrap();
        let own = t.raw("u.weight").unwrap().2;
        let Some(Bytes::Borrowed(u_bytes)) = u.bytes else {
            panic!("borrowed");
        };
        assert!(std::ptr::eq(u_bytes, own));
        assert_eq!(u.scales, [1.0]);
        let short = style.fp8(Source::Checkpoint(&t), "m", (64, k)).err();
        assert!(short.is_some_and(|e| e.contains("m.weight is F8E4M3 [128, 256]")));
        style.all_used().unwrap();
    }

    /// A style that changes a matrix the transformer never asks for (a
    /// style for another model) is refused once the transformer is
    /// packed, naming each such matrix and none it asked for.
    #[test]
    fn a_style_s_matrices_the_transformer_does_not_ask_for_are_refused() {
        let t = checkpoint(vec![0x38; 64 * 128], (64, 128));
        let (a, b) = (bf16(&[0.0; 2 * 128]), bf16(&[0.0; 64 * 2]));
        let names = ["m", "nothing", "other"].map(|m| {
            let pair = |half: &str| format!("diffusion_model.{m}.lora_{half}.weight");
            (pair("A"), pair("B"))
        });
        let tensors: Vec<(&str, &str, &[usize], Vec<u8>)> = (names.iter())
            .flat_map(|(an, bn)| {
                [
                    (an.as_str(), "BF16", &[2, 128][..], a.clone()),
                    (bn.as_str(), "BF16", &[64, 2][..], b.clone()),
                ]
            })
            .collect();
        let style = Style::new(SafeTensors::parse(safetensors(&tensors)).unwrap()).unwrap();
        let src = Source::Checkpoint(&t);
        style.fp8(src, "m", (64, 128)).unwrap();
        style.fp8(src, "u", (64, 128)).unwrap();
        let unused = style.all_used().expect_err("refused");
        assert_eq!(
            unused,
            "the style changes nothing, other, which the transformer has not as FP8 matrices"
        );
    }

    /// A style whose pair does not fit its matrix (of another shape, not
    /// in whole blocks, NaN or infinite), whose matrix the checkpoint does
    /// not have as FP8, or with a tensor that is not a LoRA's pair, is
    /// refused, saying what is wrong and naming it.
    #[test]
    fn a_style_that_does_not_fit_is_refused() {
        let t = checkpoint(vec![0x38; 64 * 128], (64, 128));
        let a = vec![0.0; 2 * 128];
        let b = vec![0.0; 64 * 2];
        let src = Source::Checkpoint(&t);
        let err = |style: SafeTensors, name: &str, shape| {
            let style = Style::new(style).unwrap();
            style.fp8(src, name, shape).err().expect("refused")
        };
        let wide = err(lora("m", (&a[..2 * 64], 64), (&b, 64)), "m", (64, 128));
        assert!(
            wide.contains("m.lora_A.weight is [2, 64], not [rank, 128]"),
            "{wide}"
        );
        let tall = err(lora("m", (&a, 128), (&b[..2 * 32], 32)), "m", (64, 128));
        assert!(
            tall.contains("m.lora_B.weight is [32, 2], not [64, 2]"),
            "{tall}"
        );
        let blocks = err(lora("m", (&a, 128), (&b, 64)), "m", (64, 96));
        assert!(
            blocks.contains("m, 64 × 96: not in blocks of 64 rows and 128 values"),
            "{blocks}"
        );
        let missing = err(lora("x", (&a, 128), (&b, 64)), "x", (64, 128));
        assert!(
            missing.contains("the style changes x: no tensor x.weight"),
            "{missing}"
        );
        let shaped = err(lora("m", (&a, 128), (&b, 64)), "m", (128, 128));
        assert!(
            shaped.contains("m.weight is F8E4M3 [64, 128], not F8E4M3 [128, 128]"),
            "{shaped}"
        );
        let mut nan = a.clone();
        nan[7] = f32::NAN;
        let nan = err(lora("m", (&nan, 128), (&b, 64)), "m", (64, 128));
        assert!(
            nan.contains("m.lora_A.weight holds NaN or infinity"),
            "{nan}"
        );
        let mut inf = b.clone();
        inf[3] = f32::NEG_INFINITY;
        let inf = err(lora("m", (&a, 128), (&inf, 64)), "m", (64, 128));
        assert!(
            inf.contains("m.lora_B.weight holds NaN or infinity"),
            "{inf}"
        );
        let bf = SafeTensors::parse(safetensors(&[
            ("f.weight", "BF16", &[64, 128], vec![0; 64 * 128 * 2]),
            ("f.weight_scale", "F32", &[], 1f32.to_le_bytes().to_vec()),
        ]))
        .unwrap();
        let style = Style::new(lora("f", (&a, 128), (&b, 64))).unwrap();
        let typed = style.fp8(Source::Checkpoint(&bf), "f", (64, 128)).err();
        assert!(
            typed
                .as_ref()
                .is_some_and(|e| e.contains("f.weight is Bf16 [64, 128], not F8E4M3")),
            "{typed:?}"
        );
        let err = |r: Result<Style, String>| r.err().expect("refused");
        let alpha = SafeTensors::parse(safetensors(&[(
            "diffusion_model.m.alpha",
            "F32",
            &[],
            16f32.to_le_bytes().to_vec(),
        )]))
        .unwrap();
        let alpha = err(Style::new(alpha));
        assert!(
            alpha.contains("diffusion_model.m.alpha is not a LoRA's"),
            "{alpha}"
        );
        let half = SafeTensors::parse(safetensors(&[(
            "diffusion_model.m.lora_A.weight",
            "BF16",
            &[2, 128],
            bf16(&a),
        )]))
        .unwrap();
        let half = err(Style::new(half));
        assert!(half.contains("m has not both lora_A and lora_B"), "{half}");
    }
}
