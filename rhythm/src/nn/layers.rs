//! The networks' layers, on token-major `f32` buffers.

use jodel_tensors::fast;
use jodel_tensors::kernels::{par_chunks, transposed};

use super::weights::Weights;

/// The dot product, in eight lanes the compiler can vectorise.
#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let ((a8, ar), (b8, br)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        for k in 0..8 {
            lanes[k] += x[k] * y[k];
        }
    }
    let mut sum = (lanes[0] + lanes[4])
        + (lanes[1] + lanes[5])
        + (lanes[2] + lanes[6])
        + (lanes[3] + lanes[7]);
    for (x, y) in ar.iter().zip(br) {
        sum += x * y;
    }
    sum
}

/// Replaces each value `x` by `e^(x - max)` (all `x <= max`) and
/// returns their sum. The exponential is a polynomial the compiler can
/// vectorise, within about 2e-7 of the exact one.
#[inline(always)]
pub(crate) fn exp_shifted(values: &mut [f32], max: f32) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (chunks, rest) = values.as_chunks_mut::<8>();
    for c in chunks {
        for k in 0..8 {
            c[k] = exp_neg(c[k] - max);
            lanes[k] += c[k];
        }
    }
    let mut sum: f32 = lanes.iter().sum();
    for v in rest {
        *v = exp_neg(*v - max);
        sum += *v;
    }
    sum
}

/// `e^x` for `x <= 0`: `2^n · e^r` with `|r| <= ln 2 / 2` and `e^r` by a
/// degree-6 polynomial; `e^-87` below -87.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E).round();
    // ln 2 in two parts, so r keeps its precision.
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// GELU with the error function, which is taken as Abramowitz and
/// Stegun's 7.1.26 (within 1.5e-7).
#[inline(always)]
fn gelu_one(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_8 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = (1.0 - poly * exp_neg(-z * z)).copysign(x);
    0.5 * x * (1.0 + erf)
}

fast! {
    /// GELU, in place.
    pub(crate) fn gelu(values: &mut [f32]) {
        for v in values {
            *v = gelu_one(*v);
        }
    }
}

/// A fully connected layer: `out = W·x + b`.
pub struct Linear {
    /// The length of a row in.
    pub inputs: usize,
    /// The length of a row out.
    pub outputs: usize,
    /// Transposed: a row of `outputs` per input.
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

fast! {
    /// `out` (whole rows) = the rows of `x` through the layer: tiles of 4
    /// rows by 8 outputs kept in registers.
    fn linear_rows(
        w: &[f32],
        bias: Option<&[f32]>,
        inputs: usize,
        outputs: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let rows = out.len() / outputs;
        let mut r = 0;
        while r < rows {
            let n = (rows - r).min(4);
            // Rows past the end repeat the last one; they are not stored.
            let row = |i: usize| &x[(r + i.min(n - 1)) * inputs..][..inputs];
            let (x0, x1, x2, x3) = (row(0), row(1), row(2), row(3));
            let mut o = 0;
            while o + 8 <= outputs {
                let mut acc = [[0.0f32; 8]; 4];
                for k in 0..inputs {
                    let wk: &[f32; 8] = w[k * outputs + o..][..8].try_into().unwrap();
                    let xs = [x0[k], x1[k], x2[k], x3[k]];
                    for (a, xv) in acc.iter_mut().zip(xs) {
                        for j in 0..8 {
                            a[j] += xv * wk[j];
                        }
                    }
                }
                for (i, a) in acc.iter().enumerate().take(n) {
                    out[(r + i) * outputs + o..][..8].copy_from_slice(a);
                }
                o += 8;
            }
            for o in o..outputs {
                for i in 0..n {
                    let xi = row(i);
                    let mut sum = 0.0f32;
                    for k in 0..inputs {
                        sum += xi[k] * w[k * outputs + o];
                    }
                    out[(r + i) * outputs + o] = sum;
                }
            }
            r += 4;
        }
        if let Some(b) = bias {
            for row in out.chunks_mut(outputs) {
                for (v, b) in row.iter_mut().zip(b) {
                    *v += b;
                }
            }
        }
    }
}

impl Linear {
    /// `NAME.weight` (`[outputs][inputs]`) of `w`, and `NAME.bias` if
    /// `bias`.
    pub fn load(
        w: &mut Weights,
        name: &str,
        inputs: usize,
        outputs: usize,
        bias: bool,
    ) -> Result<Linear, String> {
        let weight = w.take(&format!("{name}.weight"), &[outputs, inputs])?;
        let bias = if bias {
            Some(w.take(&format!("{name}.bias"), &[outputs])?)
        } else {
            None
        };
        Ok(Linear::new(weight, bias, inputs, outputs))
    }

    /// A layer from its weights, a row of `inputs` per output.
    pub fn new(weight: Vec<f32>, bias: Option<Vec<f32>>, inputs: usize, outputs: usize) -> Linear {
        Linear {
            inputs,
            outputs,
            weight: transposed(&weight, outputs, inputs),
            bias,
        }
    }

    /// Its weights for `f`, as it holds them: `NAME.w` (`[inputs][outputs]`)
    /// and, where it has one, `NAME.b`.
    pub fn visit(&self, name: &str, f: &mut dyn FnMut(&str, &[f32])) {
        f(&format!("{name}.w"), &self.weight);
        if let Some(b) = &self.bias {
            f(&format!("{name}.b"), b);
        }
    }

    /// The layer applied to every row of `x` (rows of `inputs`).
    pub fn apply(&self, x: &[f32], threads: usize) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut y = vec![0.0f32; rows * self.outputs];
        let block = 32;
        par_chunks(&mut y, block * self.outputs, threads, |i, out| {
            let first = i * block * self.inputs;
            let n = out.len() / self.outputs;
            linear_rows(
                &self.weight,
                self.bias.as_deref(),
                self.inputs,
                self.outputs,
                &x[first..][..n * self.inputs],
                out,
            );
        });
        y
    }
}

/// Rotary position tables for heads of [`HEAD`] dimensions.
pub(crate) struct Rotary {
    /// Per position, per pair: cosine and sine.
    table: Vec<(f32, f32)>,
}

/// The dimensions of an attention head.
pub const HEAD: usize = 32;

impl Rotary {
    pub fn new(positions: usize) -> Rotary {
        let pairs = HEAD / 2;
        let mut table = Vec::with_capacity(positions * pairs);
        for p in 0..positions {
            for i in 0..pairs {
                // Single precision like the original, so long sequences
                // turn by the same angles.
                let freq = 1.0f32 / 10_000f32.powf((2 * i) as f32 / HEAD as f32);
                let angle = p as f32 * freq;
                table.push((angle.cos(), angle.sin()));
            }
        }
        Rotary { table }
    }

    /// Rotates one head's vector for `position`, its halves paired: value
    /// `i` and value `i + HEAD/2` turn together by pair `i`'s angle.
    pub fn rotate_halves(&self, v: &mut [f32], position: usize) {
        let pairs = HEAD / 2;
        let row = &self.table[position * pairs..][..pairs];
        let (a, b) = v.split_at_mut(pairs);
        for ((x, y), &(c, s)) in a.iter_mut().zip(b.iter_mut()).zip(row) {
            let (p, q) = (*x, *y);
            *x = p * c - q * s;
            *y = q * c + p * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_values() {
        let mut v = [1.0f32, -1.0, 3.0, 0.0, -8.0, 0.25];
        gelu(&mut v);
        let want = [
            0.841_344_7,
            -0.158_655_3,
            2.995_950_3,
            0.0,
            0.0,
            0.149_676_5,
        ];
        for (a, b) in v.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn the_layer_matches_a_plain_product() {
        for (inputs, outputs, rows) in [(5, 3, 7), (32, 96, 9), (64, 2, 33), (12, 16, 4)] {
            let weight: Vec<f32> = (0..inputs * outputs)
                .map(|i| ((i * 7) % 11) as f32 - 5.0)
                .collect();
            let bias: Vec<f32> = (0..outputs).map(|o| o as f32 * 0.5).collect();
            let x: Vec<f32> = (0..rows * inputs)
                .map(|i| ((i * 3) % 7) as f32 * 0.25)
                .collect();
            let layer = Linear::new(weight.clone(), Some(bias.clone()), inputs, outputs);
            let y = layer.apply(&x, 3);
            for r in 0..rows {
                for o in 0..outputs {
                    let want: f32 = (0..inputs)
                        .map(|i| x[r * inputs + i] * weight[o * inputs + i])
                        .sum::<f32>()
                        + bias[o];
                    assert!(
                        (y[r * outputs + o] - want).abs() < 1e-3,
                        "{inputs}x{outputs} row {r} out {o}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_fast_exponential() {
        let mut v: Vec<f32> = (0..190).map(|i| -(i as f32) * 0.45).collect();
        let want: Vec<f32> = v.iter().map(|x| x.exp()).collect();
        let sum = exp_shifted(&mut v, 0.0);
        for (a, b) in v.iter().zip(&want) {
            assert!((a - b).abs() <= 3e-7 * b + 1e-38, "{a} vs {b}");
        }
        assert!((sum - want.iter().sum::<f32>()).abs() < 1e-5);
    }

    #[test]
    fn dot_matches_a_plain_sum() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - i as f32 * 0.01).collect();
        let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - want).abs() < 1e-3);
    }
}
