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

use std::collections::{BTreeMap, HashMap};

use jodel_tensors::kernels::{par_chunks, threads};
use jodel_tensors::{DType, SafeTensors, Tensors};

use super::weights::{Fp8, Source};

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

/// A matrix merged: `n` rows of `k` FP8 bytes, a scale for each block of
/// 64 rows and 128 values (`n / 64 × k / 128`).
struct Merged {
    bytes: Vec<u8>,
    scales: Vec<f32>,
    n: usize,
    k: usize,
}

/// The transformer's FP8 matrices a house style changes, merged; none
/// without a style ([`Style::default`]).
#[derive(Default)]
pub(crate) struct Style {
    merged: HashMap<String, Merged>,
}

impl Style {
    /// `lora`'s changes merged into `checkpoint`'s FP8 matrices (on the
    /// processor, a group of rows at a time on each of
    /// [`threads`]). Every tensor of `lora` must be one of a pair, and each
    /// pair change an FP8 matrix of the checkpoint, of its shape: an error
    /// names the first that does not.
    pub(crate) fn merge(lora: &SafeTensors, checkpoint: &dyn Tensors) -> Result<Style, String> {
        let mut pairs: BTreeMap<&str, [Option<&str>; 2]> = BTreeMap::new();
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
            pairs.entry(module).or_default()[i] = Some(key);
        }
        let mut merged = HashMap::new();
        for (module, pair) in pairs {
            let [Some(a), Some(b)] = pair else {
                return Err(format!(
                    "the style's {module} has not both lora_A and lora_B"
                ));
            };
            let name = format!("{module}.weight");
            let (n, k, w) = match checkpoint.raw(&name) {
                Ok((DType::F8E4M3, &[n, k], w))
                    if n.is_multiple_of(ROWS) && k.is_multiple_of(VALUES) =>
                {
                    (n, k, w)
                }
                _ => {
                    return Err(format!(
                        "the style changes {module}, which is no FP8 matrix of the transformer"
                    ))
                }
            };
            let scale = checkpoint.get(&format!("{module}.weight_scale"), &[])?[0];
            let rank = match lora.raw(a)?.1 {
                &[rank, ka] if ka == k && rank > 0 => rank,
                s => return Err(format!("the style's {a} is {s:?}, not [rank, {k}]")),
            };
            if lora.raw(b)?.1 != [n, rank] {
                let s = lora.raw(b)?.1;
                return Err(format!("the style's {b} is {s:?}, not [{n}, {rank}]"));
            }
            let (a, b) = (lora.get(a, &[rank, k])?, lora.get(b, &[n, rank])?);
            merged.insert(module.to_owned(), merged_matrix(w, scale, &a, &b, (n, k)));
        }
        Ok(Style { merged })
    }

    /// The FP8 matrix `name` (`n × k`): as the style merged it, or as the
    /// checkpoint `src` holds it (BFL's: [`Fp8::per_tensor`]).
    pub(crate) fn fp8<'a>(
        &'a self,
        src: Source<'a>,
        name: &str,
        (n, k): (usize, usize),
    ) -> Result<Fp8<'a>, String> {
        let Some(m) = self.merged.get(name) else {
            return Fp8::per_tensor(src, name, (n, k));
        };
        if (m.n, m.k) != (n, k) {
            return Err(format!(
                "the style's {name} is {} × {}, not {n} × {k}",
                m.n, m.k
            ));
        }
        Ok(Fp8 {
            bytes: Some(&m.bytes),
            n,
            k,
            scales: m.scales.clone(),
        })
    }
}

/// The FP8 matrix `w` (`n × k`, times `scale`) with `b · a` added, rounded
/// to FP8 with a scale per block, a group of 64 rows at a time on each
/// thread.
fn merged_matrix(w: &[u8], scale: f32, a: &[f32], b: &[f32], (n, k): (usize, usize)) -> Merged {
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
    Merged {
        bytes,
        scales,
        n,
        k,
    }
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
        let style = Style::merge(&lora("m", (&a, k), (&b, n)), &t).unwrap();
        let m = style.fp8(Source::Checkpoint(&t), "m", (n, k)).unwrap();
        let least = 1e-12f32 / 448.0;
        assert_eq!(m.scales, [2f32.powi(-7), 2f32.powi(-6), least, least]);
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
        assert_eq!(m.bytes.unwrap(), &want[..]);
        // A matrix the style does not name is the checkpoint's own.
        let u = style.fp8(Source::Checkpoint(&t), "u", (64, 128)).unwrap();
        let own = t.raw("u.weight").unwrap().2;
        assert!(std::ptr::eq(u.bytes.unwrap(), own));
        assert_eq!(u.scales, [1.0]);
        assert!(style.fp8(Source::Checkpoint(&t), "m", (64, k)).is_err());
    }

    /// A style that names a matrix the transformer does not have, or one of
    /// another shape, or a tensor that is not a LoRA's pair, is refused,
    /// naming it.
    #[test]
    fn a_style_that_does_not_fit_is_refused() {
        let t = checkpoint(vec![0x38; 64 * 128], (64, 128));
        let a = vec![0.0; 2 * 128];
        let b = vec![0.0; 64 * 2];
        let err = |r: Result<Style, String>| r.err().expect("refused");
        let unknown = err(Style::merge(&lora("nothing", (&a, 128), (&b, 64)), &t));
        assert!(
            unknown.contains("changes nothing, which is no FP8"),
            "{unknown}"
        );
        let wide = err(Style::merge(&lora("m", (&a[..2 * 64], 64), (&b, 64)), &t));
        assert!(
            wide.contains("m.lora_A.weight is [2, 64], not [rank, 128]"),
            "{wide}"
        );
        let tall = err(Style::merge(&lora("m", (&a, 128), (&b[..2 * 32], 32)), &t));
        assert!(
            tall.contains("m.lora_B.weight is [32, 2], not [64, 2]"),
            "{tall}"
        );
        let alpha = SafeTensors::parse(safetensors(&[(
            "diffusion_model.m.alpha",
            "F32",
            &[],
            16f32.to_le_bytes().to_vec(),
        )]))
        .unwrap();
        let alpha = err(Style::merge(&alpha, &t));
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
        let half = err(Style::merge(&half, &t));
        assert!(half.contains("m has not both lora_A and lora_B"), "{half}");
    }
}
