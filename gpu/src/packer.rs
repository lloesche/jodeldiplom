//! A network's weights and constants as one buffer's contents ([`Packer`]),
//! each tensor laid out as the kernels read it, and looked up by name
//! ([`Named`]).

use std::collections::HashMap;

use jodel_tensors::half::f32_to_f16;
use jodel_tensors::kernels::transposed;

/// Values packed one after another, each push's offset (in f32s) given
/// back; offsets count from `origin` (a packer for the part of a buffer
/// after another's). A counting packer ([`Packer::counting`]) keeps no
/// values, only how many there are: what a network's weights take, worked
/// out from its checkpoint's shapes alone. A halving packer
/// ([`Packer::halving`]) keeps the matrices of linear layers and
/// convolutions in f16 ([`Packer::matrix`]).
#[derive(Clone, Debug)]
pub(crate) struct Packer {
    /// Where the first value sits in the buffer.
    pub(crate) origin: usize,
    pub(crate) data: Vec<f32>,
    /// How many values are packed (kept in `data`, or only counted).
    len: usize,
    keeps: bool,
    halves: bool,
}

impl Default for Packer {
    fn default() -> Packer {
        Packer::at(0)
    }
}

impl Packer {
    /// A packer whose values start at `origin` of their buffer.
    pub(crate) fn at(origin: usize) -> Packer {
        Packer {
            origin,
            data: Vec::new(),
            len: 0,
            keeps: true,
            halves: false,
        }
    }

    /// A packer whose matrices are f16 ([`Packer::matrix`]).
    pub(crate) fn halving() -> Packer {
        Packer {
            halves: true,
            ..Packer::at(0)
        }
    }

    /// Whether its matrices are f16.
    pub(crate) fn halves(&self) -> bool {
        self.halves
    }

    /// A packer that only counts what is packed.
    pub(crate) fn counting() -> Packer {
        Packer {
            keeps: false,
            ..Packer::at(0)
        }
    }

    /// How many values are packed.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// `n` values appended (where it keeps them, by `fill`); their offset.
    fn append(&mut self, n: usize, fill: impl FnOnce(&mut Vec<f32>)) -> usize {
        let at = self.origin + self.len;
        if self.keeps {
            fill(&mut self.data);
            debug_assert_eq!(self.data.len(), self.len + n);
        }
        self.len += n;
        at
    }

    /// `values` appended; their offset.
    pub(crate) fn push(&mut self, values: &[f32]) -> usize {
        self.append(values.len(), |d| d.extend_from_slice(values))
    }

    /// A matrix of `k` rows of `n` (`t`, made only where the packer keeps
    /// its values), as the vision networks' multiply reads its weights: in
    /// f32 as it is, or in a halving packer as f16, each value clamped to
    /// f16's range and rounded to the nearest (ties to even), as the
    /// tensor-core multiply rounds its f32 weights (`cm_half`): in blocks
    /// of eight rows of a column (zeros past `k`), each block four f32s of
    /// two f16s (the first in the low half), block (b, c) at 4·(b·n + c).
    pub(crate) fn matrix(&mut self, t: impl FnOnce() -> Vec<f32>, k: usize, n: usize) -> usize {
        if !self.halves {
            return self.append(k * n, |d| d.extend(t()));
        }
        let blocks = k.div_ceil(8);
        self.append(blocks * n * 4, |d| {
            let t = t();
            assert_eq!(t.len(), k * n);
            let half = |i: usize| -> u32 {
                let v = t.get(i).copied().unwrap_or(0.0).clamp(-65504.0, 65504.0);
                u32::from(f32_to_f16(v))
            };
            for b in 0..blocks {
                for c in 0..n {
                    for j in (0..8).step_by(2) {
                        let r = 8 * b + j;
                        let lo = if r < k { half(r * n + c) } else { 0 };
                        let hi = if r + 1 < k { half((r + 1) * n + c) } else { 0 };
                        d.push(f32::from_bits(lo | hi << 16));
                    }
                }
            }
        })
    }

    /// A linear layer's weight (`[out][in]`, as PyTorch keeps it) as
    /// `[in][out]` ([`Packer::matrix`]).
    pub(crate) fn linear(&mut self, w: &[f32], outs: usize, ins: usize) -> usize {
        self.matrix(|| transposed(w, outs, ins), ins, outs)
    }

    /// A convolution's weight (`[out][in][k][k]`) as `[(ky·k + kx)·in +
    /// ci][out]` ([`Packer::matrix`]).
    pub(crate) fn conv(&mut self, w: &[f32], outs: usize, ins: usize, k: usize) -> usize {
        assert_eq!(w.len(), outs * ins * k * k);
        self.matrix(|| conv_rows(w, outs, ins, k), ins * k * k, outs)
    }

    /// A transposed convolution's weight (`[in][out][s][s]`, its stride its
    /// size) as `[in][(dy·s + dx)·out + o]` ([`Packer::matrix`]).
    pub(crate) fn deconv(&mut self, w: &[f32], ins: usize, outs: usize, s: usize) -> usize {
        assert_eq!(w.len(), outs * ins * s * s);
        self.matrix(|| deconv_rows(w, ins, outs, s), ins, s * s * outs)
    }
}

/// A convolution's weight (`[out][in][k][k]`) as `[(ky·k + kx)·in +
/// ci][out]`.
fn conv_rows(w: &[f32], outs: usize, ins: usize, k: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for o in 0..outs {
        for i in 0..ins {
            for ky in 0..k {
                for kx in 0..k {
                    t[((ky * k + kx) * ins + i) * outs + o] = w[((o * ins + i) * k + ky) * k + kx];
                }
            }
        }
    }
    t
}

/// A transposed convolution's weight (`[in][out][s][s]`, its stride its
/// size) as `[in][(dy·s + dx)·out + o]`.
fn deconv_rows(w: &[f32], ins: usize, outs: usize, s: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for i in 0..ins {
        for o in 0..outs {
            for dy in 0..s {
                for dx in 0..s {
                    t[i * (s * s * outs) + (dy * s + dx) * outs + o] =
                        w[((i * outs + o) * s + dy) * s + dx];
                }
            }
        }
    }
    t
}

/// A network's tensors packed ([`Packer`]) by name: each one's offset
/// found by the name it was put under ([`Named::at`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Named {
    pub(crate) packer: Packer,
    names: HashMap<String, usize>,
}

impl Named {
    /// One whose matrices are f16 ([`Packer::halving`]).
    pub(crate) fn halving() -> Named {
        Named {
            packer: Packer::halving(),
            names: HashMap::new(),
        }
    }

    /// One that only counts what is packed ([`Packer::counting`]).
    pub(crate) fn counting() -> Named {
        Named {
            packer: Packer::counting(),
            names: HashMap::new(),
        }
    }

    /// One that only counts what is packed, its matrices as f16
    /// ([`Packer::halving`]).
    pub(crate) fn counting_halved() -> Named {
        Named {
            packer: Packer {
                halves: true,
                ..Packer::counting()
            },
            names: HashMap::new(),
        }
    }

    /// A network's tensors as `visit` gives them (by name, each as the
    /// kernels read it), packed in that order.
    pub(crate) fn visited(visit: impl FnOnce(&mut dyn FnMut(&str, &[f32]))) -> Named {
        let mut named = Named::default();
        visit(&mut |name, values| named.put(name, values));
        named
    }

    /// `values` packed under `name`.
    pub(crate) fn put(&mut self, name: &str, values: &[f32]) {
        let at = self.packer.push(values);
        self.name(name, at);
    }

    /// `name` for what was packed at `at`.
    pub(crate) fn name(&mut self, name: &str, at: usize) {
        self.names.insert(name.to_owned(), at);
    }

    /// Where `name` is.
    pub(crate) fn at(&self, name: &str) -> usize {
        *self.names.get(name).unwrap_or_else(|| panic!("no {name}"))
    }

    /// Whether there is a tensor `name`.
    #[cfg(test)]
    pub(crate) fn has(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// `w` (`[out][in][k][k]`) packed as a convolution's weight under `name`.
    pub(crate) fn put_conv(&mut self, name: &str, w: &[f32], outs: usize, ins: usize, k: usize) {
        let at = self.packer.conv(w, outs, ins, k);
        self.name(name, at);
    }

    /// The values packed, taken out (the names stay, to plan with).
    pub(crate) fn take_values(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.packer.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_count_from_the_origin_and_layers_are_transposed() {
        let mut p = Packer::at(10);
        assert_eq!(p.push(&[1.0, 2.0]), 10);
        // [out 2][in 3] → [in 3][out 2].
        assert_eq!(p.linear(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3), 12);
        assert_eq!(&p.data[2..], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(p.len(), 8);
        // Counted alone: the same offsets, nothing kept.
        let mut c = Packer::counting();
        assert_eq!(c.push(&[1.0, 2.0]), 0);
        assert_eq!(c.conv(&[0.0; 24], 2, 3, 2), 2);
        assert_eq!((c.len(), c.data.len()), (26, 0));
    }
}
