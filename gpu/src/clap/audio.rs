//! CLAP2-S's audio tower on the GPU, on the vision network's kernels: a
//! ViT over the clip's mel patches (`mel.rs`), 512 wide, 12 layers of 8
//! heads of 64, its patches only turned by 2-D rotary positions (their
//! band and their time column), led by one register token; RMSNorms; a
//! SwiGLU MLP in each layer, its layer scales folded into the layers before
//! them. One latent query pools the patches, an MLP after it; then the
//! projection into the shared space (a linear layer, GELU, a linear layer).
//!
//! Several clips of one length go through at once, each attending only
//! within itself.

use jodel_tensors::{DType, SafeTensors, Tensors};

use crate::engine::OnDevice;
use crate::vision::net::{counting, packing, Io, Net, SizedNet, UPLOAD_PIECE};
use crate::vision::ops::{Attend, Grid, Img, Plan, ADD, GELU};
use crate::vision::{Named, Packer};
use crate::{Footprint, Precision};

use super::mel::{Patches, FREQ_ROWS, PATCH_VALUES};
use super::DIM;

/// The tower's width, its layers, its heads (of 64) and its MLP's hidden
/// width.
const C: usize = 512;
const LAYERS: usize = 12;
const HEADS: usize = 8;
const HIDDEN: usize = 1408;
/// Its norms' epsilon.
const EPS: f32 = 1e-6;
/// The tensor names' prefix.
const VIT: &str = "audio.encoder.vit.";

/// The clips that go through at once, at most, and the longest one's time
/// columns (30 s: what the model was trained on at most).
pub const BATCH: usize = 8;
pub const MOST_COLUMNS: usize = 188;

/// The checkpoint's tensors read and packed, and what is worked out of
/// them on the processor (the pool's query does not depend on the clip).
struct Weights {
    named: Named,
    reg: Vec<f32>,
    query: Vec<f32>,
}

/// A checkpoint's tensors by their shapes alone: zeros of the shape asked
/// for, where the checkpoint has it so (what counting needs).
struct Shapes<'a>(&'a SafeTensors);

impl Tensors for Shapes<'_> {
    fn raw(&self, name: &str) -> Result<(&DType, &[usize], &[u8]), String> {
        self.0.raw(name)
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (_, has, _) = self.0.raw(name)?;
        if has != shape {
            return Err(format!("{name}: {has:?}, not {shape:?}"));
        }
        Ok(vec![0.0; shape.iter().product()])
    }
}

/// The weights of `t` packed by `w`.
fn read(t: &dyn Tensors, mut w: Named) -> Result<Weights, String> {
    let n = |s: &str| format!("{VIT}{s}");
    w.put_linear(
        &n("embeds.proj.weight"),
        &t.get(&n("embeds.proj.weight"), &[C, PATCH_VALUES])?,
        C,
        PATCH_VALUES,
    );
    w.vector(t, &n("norm_pre.weight"), C)?;
    for l in 0..LAYERS {
        let b = |s: &str| n(&format!("blocks.{l}.{s}"));
        w.vector(t, &b("norm1.weight"), C)?;
        w.vector(t, &b("norm2.weight"), C)?;
        w.linear(t, &b("attn.qkv"), (C, 3 * C), true, None)?;
        let g1 = t.get(&b("gamma_1"), &[C])?;
        let g2 = t.get(&b("gamma_2"), &[C])?;
        w.linear(t, &b("attn.proj"), (C, C), true, Some(&g1))?;
        w.linear(t, &b("mlp.fc1"), (C, 2 * HIDDEN), true, None)?;
        w.linear(t, &b("mlp.fc2"), (HIDDEN, C), true, Some(&g2))?;
    }
    w.vector(t, &n("norm.weight"), C)?;
    w.linear(t, &n("attn_pool.kv"), (C, 2 * C), true, None)?;
    w.linear(t, &n("attn_pool.proj"), (C, C), true, None)?;
    w.vector(t, &n("attn_pool.norm.weight"), C)?;
    w.linear(t, &n("attn_pool.mlp.fc1"), (C, HIDDEN), true, None)?;
    w.linear(t, &n("attn_pool.mlp.fc2"), (HIDDEN, C), true, None)?;
    w.linear(t, "audio.proj.0", (C, DIM), true, None)?;
    w.linear(t, "audio.proj.2", (DIM, DIM), true, None)?;
    // The pool's query: its latent through its linear layer.
    let latent = t.get(&n("attn_pool.latent"), &[1, 1, C])?;
    let qw = t.get(&n("attn_pool.q.weight"), &[C, C])?;
    let qb = t.get(&n("attn_pool.q.bias"), &[C])?;
    let query = (0..C)
        .map(|o| {
            let row = &qw[o * C..(o + 1) * C];
            let dot: f64 = row
                .iter()
                .zip(&latent)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            (dot + f64::from(qb[o])) as f32
        })
        .collect();
    Ok(Weights {
        reg: t.get(&n("embeds.reg_token"), &[1, 1, C])?,
        query,
        named: w,
    })
}

/// The rotary positions' table: for each of the grid's `rows` bands, then
/// each of its `cols` time columns, 16 pairs of the angle's cosine and
/// sine, pair j turning at 10000^(−j/16).
fn rotary(rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((rows + cols) * 32);
    for pos in (0..rows).chain(0..cols) {
        for j in 0..16 {
            let band = 1.0 / 10_000f32.powf(j as f32 / 16.0);
            let angle = pos as f32 * band;
            out.push(angle.cos());
            out.push(angle.sin());
        }
    }
    out
}

/// The plan for `clips` clips of `cols` time columns, its constants packed
/// into `tail`; the buffer the patches go to (each clip's after a row
/// of zeros: its register token's place) and the one the embeddings come
/// from (`clips × DIM`).
fn plan(w: &Weights, tail: &mut Packer, clips: usize, cols: usize) -> (Plan, usize, usize) {
    let at = |s: &str| w.named.at(&format!("{VIT}{s}"));
    let patches = FREQ_ROWS * cols;
    let n = 1 + patches;
    let rows = clips * n;
    let (reg, query, rope) = (
        tail.push(&w.reg),
        tail.push(&w.query),
        tail.push(&rotary(FREQ_ROWS, cols)),
    );
    let mut p = Plan::new();
    let input = p.buffer(rows * PATCH_VALUES);
    let x = p.buffer(rows * C);
    let xn = p.buffer(rows * C);
    let qkv = p.buffer(rows * 3 * C);
    let att = p.buffer(rows * C);
    let up = p.buffer(rows * 2 * HIDDEN);
    let gated = p.buffer(rows * HIDDEN);
    let all = |buf: usize, c: usize| Img::rows(buf, rows, c);

    // The patches embedded; each clip's register token in front.
    let embed = at("embeds.proj.weight");
    p.linear(all(input, PATCH_VALUES), embed, None, all(x, C), 0);
    for clip in 0..clips {
        p.table(x, clip * n * C, C, reg, C, false);
    }
    p.rmsnorm(all(x, C), all(x, C), at("norm_pre.weight"), EPS);

    for l in 0..LAYERS {
        let b = |s: &str| at(&format!("blocks.{l}.{s}"));
        p.rmsnorm(all(x, C), all(xn, C), b("norm1.weight"), EPS);
        let q = all(qkv, 3 * C);
        p.linear(
            all(xn, C),
            b("attn.qkv.weight"),
            Some(b("attn.qkv.bias")),
            q,
            0,
        );
        for clip in 0..clips {
            let mine = q.tokens(clip * n, n);
            let grid = Grid::Interleaved {
                prefix: 1,
                rows: FREQ_ROWS,
            };
            p.rope(mine, HEADS, cols, grid, rope);
            p.attend(&Attend {
                q: mine,
                k: Img {
                    off: mine.off + C,
                    ..mine
                },
                v: Img {
                    off: mine.off + 2 * C,
                    ..mine
                },
                out: all(att, C).tokens(clip * n, n),
                nq: n,
                nk: n,
                heads: HEADS,
                d: 64,
                scale: 0.125,
            });
        }
        let proj = (b("attn.proj.weight"), Some(b("attn.proj.bias")));
        p.linear(all(att, C), proj.0, proj.1, all(x, C), ADD);
        p.rmsnorm(all(x, C), all(xn, C), b("norm2.weight"), EPS);
        let fc1 = (b("mlp.fc1.weight"), Some(b("mlp.fc1.bias")));
        p.linear(all(xn, C), fc1.0, fc1.1, all(up, 2 * HIDDEN), 0);
        p.glu(all(up, 2 * HIDDEN), all(gated, HIDDEN));
        let fc2 = (b("mlp.fc2.weight"), Some(b("mlp.fc2.bias")));
        p.linear(all(gated, HIDDEN), fc2.0, fc2.1, all(x, C), ADD);
    }
    p.rmsnorm(all(x, C), all(xn, C), at("norm.weight"), EPS);

    // The pool: the one query against each clip's patches (not its
    // register token).
    let kv = p.buffer(rows * 2 * C);
    let kv_rows = all(kv, 2 * C);
    let kvw = (at("attn_pool.kv.weight"), Some(at("attn_pool.kv.bias")));
    p.linear(all(xn, C), kvw.0, kvw.1, kv_rows, 0);
    let q = p.buffer(C);
    p.table(q, 0, C, query, C, false);
    let pooled = p.buffer(clips * C);
    for clip in 0..clips {
        let keys = kv_rows.tokens(clip * n + 1, patches);
        p.attend(&Attend {
            q: Img::rows(q, 1, C),
            k: keys,
            v: Img {
                off: keys.off + C,
                ..keys
            },
            out: Img::rows(pooled, clips, C).tokens(clip, 1),
            nq: 1,
            nk: patches,
            heads: HEADS,
            d: 64,
            scale: 0.125,
        });
    }
    let small = |buf: usize, c: usize| Img::rows(buf, clips, c);
    let (y, yn, hidden) = (
        p.buffer(clips * C),
        p.buffer(clips * C),
        p.buffer(clips * HIDDEN),
    );
    let projw = (at("attn_pool.proj.weight"), Some(at("attn_pool.proj.bias")));
    p.linear(small(pooled, C), projw.0, projw.1, small(y, C), 0);
    p.rmsnorm(small(y, C), small(yn, C), at("attn_pool.norm.weight"), EPS);
    let fc1 = (
        at("attn_pool.mlp.fc1.weight"),
        Some(at("attn_pool.mlp.fc1.bias")),
    );
    p.linear(small(yn, C), fc1.0, fc1.1, small(hidden, HIDDEN), GELU);
    let fc2 = (
        at("attn_pool.mlp.fc2.weight"),
        Some(at("attn_pool.mlp.fc2.bias")),
    );
    p.linear(small(hidden, HIDDEN), fc2.0, fc2.1, small(y, C), ADD);

    // Into the shared space.
    let named = &w.named;
    let out = p.buffer(clips * DIM);
    let p0 = (
        named.at("audio.proj.0.weight"),
        Some(named.at("audio.proj.0.bias")),
    );
    p.linear(small(y, C), p0.0, p0.1, small(yn, DIM), GELU);
    let p2 = (
        named.at("audio.proj.2.weight"),
        Some(named.at("audio.proj.2.bias")),
    );
    p.linear(small(yn, DIM), p2.0, p2.1, small(out, DIM), 0);
    (p, input, out)
}

/// CLAP2-S's audio tower on the GPU.
pub struct GpuClap {
    weights: Weights,
    net: SizedNet<(usize, usize)>,
}

impl GpuClap {
    /// What the tower takes on the GPU at `precision`, from the shapes in
    /// the checkpoint (`open_clip_model.safetensors`): its weights as they
    /// are packed (counted); while it runs, its largest plan's buffers and
    /// read-back ([`BATCH`] clips of 30 s) and, on the run that sets it up,
    /// a piece of its weights while they go up.
    pub fn footprint(checkpoint: &SafeTensors, precision: Precision) -> Result<Footprint, String> {
        let weights = read(&Shapes(checkpoint), counting(precision))?;
        let base = weights.named.packer.len();
        let mut tail = Packer::at(base);
        let (plan, _, _) = plan(&weights, &mut tail, BATCH, MOST_COLUMNS);
        let planned: usize = plan.sizes.iter().sum::<usize>() + BATCH * DIM;
        Ok(Footprint {
            resident: ((base + tail.data.len()) * 4) as u64,
            working: ((planned + base.min(UPLOAD_PIECE)) * 4) as u64,
        })
    }

    /// The tower from the checkpoint (`open_clip_model.safetensors`), its
    /// weights on the GPU (planned when it first runs), its matrix
    /// multiplies on tensor cores where `precision` is fast and the GPU has
    /// them.
    pub fn new(checkpoint: &SafeTensors, precision: Precision) -> Result<GpuClap, String> {
        let mut weights = read(checkpoint, packing(precision))?;
        let values = weights.named.take_values();
        let base = values.len();
        let mut tail = Packer::at(base);
        plan(&weights, &mut tail, BATCH, MOST_COLUMNS);
        let net = Net::new(
            "jodel-gpu clap",
            (&values, weights.named.packer.halves()),
            tail.data.len(),
            precision,
        )?;
        Ok(GpuClap {
            weights,
            net: SizedNet::new("CLAP audio tower", net),
        })
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        self.net.name()
    }

    /// The bytes its weights take on the GPU, and its working buffers while
    /// it runs (the last plan's).
    pub fn gpu_sizes(&self) -> (u64, u64) {
        self.net.sizes()
    }

    /// Lets the plan's buffers go until it runs again (the weights stay).
    pub fn release(&self) {
        self.net.release();
    }

    /// The embeddings (each [`DIM`] values, not normalised) of `clips`, all
    /// of one length ([`BATCH`] at most, [`MOST_COLUMNS`] columns at most).
    pub fn raw(&self, clips: &[Patches]) -> Result<Vec<Vec<f32>>, String> {
        let Some(first) = clips.first() else {
            return Ok(Vec::new());
        };
        let cols = first.columns;
        if clips.len() > BATCH || cols > MOST_COLUMNS || clips.iter().any(|c| c.columns != cols) {
            return Err(format!(
                "{} clips of {cols} columns ({BATCH} of {MOST_COLUMNS} at most, all alike)",
                clips.len()
            ));
        }
        let n = 1 + FREQ_ROWS * cols;
        let mut input = Vec::with_capacity(clips.len() * n * PATCH_VALUES);
        for clip in clips {
            input.resize(input.len() + PATCH_VALUES, 0.0);
            input.extend_from_slice(&clip.values);
        }
        let count = clips.len() * DIM;
        let planned = |tail: &mut Packer| {
            let (p, input, output) = plan(&self.weights, tail, clips.len(), cols);
            let io = Io {
                input,
                output,
                count,
            };
            (p, io)
        };
        let out = self.net.run((clips.len(), cols), planned, &input)?;
        Ok(out.chunks(DIM).map(<[f32]>::to_vec).collect())
    }

    /// The embeddings of `clips` (each [`DIM`] values of length one), any
    /// number of them, of any lengths up to [`MOST_COLUMNS`] columns: those
    /// of one length together, [`BATCH`] at a time.
    pub fn embed(&self, clips: &[Patches]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = vec![Vec::new(); clips.len()];
        let mut order: Vec<usize> = (0..clips.len()).collect();
        order.sort_by_key(|&i| clips[i].columns);
        for group in order.chunk_by(|&a, &b| clips[a].columns == clips[b].columns) {
            for part in group.chunks(BATCH) {
                let these: Vec<Patches> = part.iter().map(|&i| clips[i].clone()).collect();
                for (&i, e) in part.iter().zip(self.raw(&these)?) {
                    out[i] = super::normalised(e);
                }
            }
        }
        Ok(out)
    }
}

impl OnDevice for GpuClap {
    fn lost(&self) -> bool {
        self.net.lost()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rotary_table_turns_bands_then_columns() {
        let t = rotary(8, 3);
        assert_eq!(t.len(), 11 * 32);
        // Position 0 does not turn; band 2's pair 0 turns by 2 radians.
        assert_eq!((t[0], t[1]), (1.0, 0.0));
        assert!((t[2 * 32] - 2f32.cos()).abs() < 1e-6);
        // The columns start again from 0 after the bands.
        assert_eq!((t[8 * 32], t[8 * 32 + 1]), (1.0, 0.0));
        // Pair 15 turns at 10000^(-15/16).
        let slow = 1.0 / 10_000f32.powf(15.0 / 16.0);
        assert!((t[32 + 31] - slow.sin()).abs() < 1e-7);
    }
}
