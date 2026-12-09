//! CLAP2-S's text tower on the processor: what makes the table of the
//! mood words' embeddings once (the player needs only the table). A
//! bidirectional transformer, 512 wide, 11 layers of 8 heads of 64: each
//! token's embedding; per layer an RMSNorm, attention (its queries and
//! keys RMSNormed per head, then turned by 1-D rotary positions, pairs of
//! neighbouring values, the first token at 0), an RMSNorm, a SwiGLU MLP;
//! a last RMSNorm; one learned query pooling every token (its queries and
//! keys RMSNormed per head too); a linear projection into the shared
//! space.

use jodel_tensors::kernels::{par_chunks, processors};
use jodel_tensors::Tensors;

use super::DIM;

const C: usize = 512;
const LAYERS: usize = 11;
const HEADS: usize = 8;
const HEAD: usize = 64;
const HIDDEN: usize = 1408;
const VOCAB: usize = 50_260;
const EPS: f32 = 1e-6;

/// A linear layer's weight, `[out][in]` as the checkpoint keeps it.
struct Linear {
    w: Vec<f32>,
    ins: usize,
}

impl Linear {
    fn read(t: &dyn Tensors, name: &str, ins: usize, outs: usize) -> Result<Linear, String> {
        Ok(Linear {
            w: t.get(&format!("{name}.weight"), &[outs, ins])?,
            ins,
        })
    }

    /// `x` (rows of `ins`) through it.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let outs = self.w.len() / self.ins;
        let mut y = Vec::with_capacity(x.len() / self.ins * outs);
        for row in x.chunks(self.ins) {
            y.extend(self.w.chunks(self.ins).map(|w| dot(w, row)));
        }
        y
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight sums side by side: the compiler keeps them in vector lanes.
    let mut acc = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

/// `x` (rows of `w.len()`) RMSNormed by `w`, in place.
fn rmsnorm(x: &mut [f32], w: &[f32]) {
    for row in x.chunks_mut(w.len()) {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
        let inv = 1.0 / (mean + EPS).sqrt();
        for (v, g) in row.iter_mut().zip(w) {
            *v *= inv * g;
        }
    }
}

/// A layer's weights.
struct Layer {
    norm1: Vec<f32>,
    qkv: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    proj: Linear,
    norm2: Vec<f32>,
    w12: Linear,
    w3: Linear,
}

/// The text tower.
pub struct TextTower {
    embedding: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    /// The pool's query, through its linear layer and normed per head.
    query: Vec<f32>,
    pool_kv: Linear,
    pool_k_norm: Vec<f32>,
    projection: Linear,
}

impl TextTower {
    /// The tower from the checkpoint (`open_clip_model.safetensors`).
    pub fn new(t: &dyn Tensors) -> Result<TextTower, String> {
        let layers = (0..LAYERS)
            .map(|l| {
                let n = |s: &str| format!("text.blocks.{l}.{s}");
                Ok(Layer {
                    norm1: t.get(&n("norm1.weight"), &[C])?,
                    qkv: Linear::read(t, &n("attn.qkv"), C, 3 * C)?,
                    q_norm: t.get(&n("attn.q_norm.weight"), &[HEAD])?,
                    k_norm: t.get(&n("attn.k_norm.weight"), &[HEAD])?,
                    proj: Linear::read(t, &n("attn.proj"), C, C)?,
                    norm2: t.get(&n("norm2.weight"), &[C])?,
                    w12: Linear::read(t, &n("mlp.w12"), C, 2 * HIDDEN)?,
                    w3: Linear::read(t, &n("mlp.w3"), HIDDEN, C)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let query = t.get("text.pool.query", &[1, 1, C])?;
        let mut query = Linear::read(t, "text.pool.q", C, C)?.apply(&query);
        rmsnorm(&mut query, &t.get("text.pool.q_norm.weight", &[HEAD])?);
        Ok(TextTower {
            embedding: t.get("text.token_embedding.weight", &[VOCAB, C])?,
            layers,
            final_norm: t.get("text.ln_final.weight", &[C])?,
            query,
            pool_kv: Linear::read(t, "text.pool.kv", C, 2 * C)?,
            pool_k_norm: t.get("text.pool.k_norm.weight", &[HEAD])?,
            projection: Linear::read(t, "text.text_projection", C, DIM)?,
        })
    }

    /// The embedding (not normalised) of one text's tokens (its start and
    /// end tokens included, no padding: [`super::Tokenizer::tokens`]).
    pub fn raw(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let n = tokens.len();
        let mut x = Vec::with_capacity(n * C);
        for &id in tokens {
            let id = id as usize;
            let row = self
                .embedding
                .get(id * C..(id + 1) * C)
                .ok_or_else(|| format!("token {id} past the vocabulary"))?;
            x.extend_from_slice(row);
        }
        let rope = rotary(n);
        for layer in &self.layers {
            let mut h = x.clone();
            rmsnorm(&mut h, &layer.norm1);
            let mut qkv = layer.qkv.apply(&h);
            for t in 0..n {
                for head in 0..HEADS {
                    for which in 0..2 {
                        let at = t * 3 * C + which * C + head * HEAD;
                        let v = &mut qkv[at..at + HEAD];
                        rmsnorm(
                            v,
                            if which == 0 {
                                &layer.q_norm
                            } else {
                                &layer.k_norm
                            },
                        );
                        turn(v, &rope[t * HEAD..(t + 1) * HEAD]);
                    }
                }
            }
            let mut att = vec![0.0; n * C];
            for t in 0..n {
                for head in 0..HEADS {
                    let q = &qkv[t * 3 * C + head * HEAD..][..HEAD];
                    let keys = (0..n).map(|s| &qkv[s * 3 * C + C + head * HEAD..][..HEAD]);
                    let values = (0..n).map(|s| &qkv[s * 3 * C + 2 * C + head * HEAD..][..HEAD]);
                    let out = attend(q, keys, values);
                    att[t * C + head * HEAD..][..HEAD].copy_from_slice(&out);
                }
            }
            for (v, a) in x.iter_mut().zip(layer.proj.apply(&att)) {
                *v += a;
            }
            let mut h = x.clone();
            rmsnorm(&mut h, &layer.norm2);
            let up = layer.w12.apply(&h);
            let gated: Vec<f32> = up
                .chunks(2 * HIDDEN)
                .flat_map(|row| {
                    let (v, gate) = row.split_at(HIDDEN);
                    v.iter()
                        .zip(gate)
                        .map(|(&v, &g)| v * g / (1.0 + (-g).exp()))
                })
                .collect();
            for (v, a) in x.iter_mut().zip(layer.w3.apply(&gated)) {
                *v += a;
            }
        }
        rmsnorm(&mut x, &self.final_norm);
        let mut kv = self.pool_kv.apply(&x);
        for t in 0..n {
            for head in 0..HEADS {
                rmsnorm(
                    &mut kv[t * 2 * C + head * HEAD..][..HEAD],
                    &self.pool_k_norm,
                );
            }
        }
        let mut pooled = vec![0.0; C];
        for head in 0..HEADS {
            let q = &self.query[head * HEAD..][..HEAD];
            let keys = (0..n).map(|s| &kv[s * 2 * C + head * HEAD..][..HEAD]);
            let values = (0..n).map(|s| &kv[s * 2 * C + C + head * HEAD..][..HEAD]);
            pooled[head * HEAD..][..HEAD].copy_from_slice(&attend(q, keys, values));
        }
        Ok(self.projection.apply(&pooled))
    }

    /// The embeddings (each of length one) of texts' tokens, on every
    /// processor.
    pub fn embed(&self, texts: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, String> {
        let mut out: Vec<Result<Vec<f32>, String>> = vec![Ok(Vec::new()); texts.len()];
        par_chunks(&mut out, 1, processors(), |i, slot| {
            slot[0] = self.raw(&texts[i]).map(super::normalised);
        });
        out.into_iter().collect()
    }
}

/// The rotary table for `n` positions: per position, the 32 pairs' cosines
/// then their sines, pair j turning at 10000^(−j/32).
fn rotary(n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * HEAD);
    for t in 0..n {
        let angles: Vec<f32> = (0..HEAD / 2)
            .map(|j| t as f32 * 10_000f32.powf(-((2 * j) as f32) / HEAD as f32))
            .collect();
        out.extend(angles.iter().map(|a| a.cos()));
        out.extend(angles.iter().map(|a| a.sin()));
    }
    out
}

/// `v` (a head) turned by `table` (its position's cosines, then sines):
/// pair j is values 2j and 2j + 1.
fn turn(v: &mut [f32], table: &[f32]) {
    let (cos, sin) = table.split_at(HEAD / 2);
    for j in 0..HEAD / 2 {
        let (a, b) = (v[2 * j], v[2 * j + 1]);
        v[2 * j] = a * cos[j] - b * sin[j];
        v[2 * j + 1] = a * sin[j] + b * cos[j];
    }
}

/// One query's attention over `keys` and their `values` (scaled by
/// 1/√64).
fn attend<'a>(
    q: &[f32],
    keys: impl Iterator<Item = &'a [f32]>,
    values: impl Iterator<Item = &'a [f32]>,
) -> Vec<f32> {
    let scores: Vec<f32> = keys.map(|k| dot(q, k) / (HEAD as f32).sqrt()).collect();
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f32 = weights.iter().sum();
    let mut out = vec![0.0; HEAD];
    for (w, v) in weights.iter().zip(values) {
        for (o, x) in out.iter_mut().zip(v) {
            *o += w / total * x;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turning_keeps_a_heads_length_and_position_zero_stays() {
        let table = rotary(3);
        let mut v: Vec<f32> = (0..HEAD).map(|i| (i as f32 * 0.37).sin()).collect();
        let before = v.clone();
        turn(&mut v, &table[..HEAD]);
        assert_eq!(v, before);
        turn(&mut v, &table[2 * HEAD..]);
        let len = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>();
        assert!((len(&v) - len(&before)).abs() < 1e-4);
        // Pair 0 turns by 2 radians at position 2.
        let (a, b) = (before[0], before[1]);
        assert!((v[0] - (a * 2f32.cos() - b * 2f32.sin())).abs() < 1e-6);
    }
}
