//! The networks' layers, on token-major `f32` buffers.

use jodel_tensors::fast;
use jodel_tensors::kernels::{par_chunks, transposed};

use super::weights::Weights;

/// The dimensions of an attention head (shared by the beat network and the
/// stem separator).
pub const HEAD: usize = 32;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
