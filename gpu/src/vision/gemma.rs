//! Gemma 4 E4B's vision tower on the GPU ([`GemmaVision`]): a picture as
//! the language model's soft tokens ([`Picture`]), which take the place of
//! its placeholders in a prompt ([`crate::Gemma::look`]).
//!
//! The network as Hugging Face's `Gemma4VisionModel` and the model's
//! `embed_vision` run it: the picture at its size ([`prep::gemma_input`]:
//! at most 2520 patches of 16 pixels, each side three patches a step),
//! each patch through a linear layer, its column's and its row's position
//! embeddings added; 16 layers of width 768 (12 heads of 64), each
//! RMS-normed before and after its attention and its feed-forward
//! (weighted), the queries and keys RMS-normed per head (weighted, the
//! values without) and turned by 2-D rotary positions (a head's first
//! half by its patch's column, the second by its row, at base 100), the
//! scores not scaled; every linear layer clipped (its input and its
//! product each held to bounds of its own); a GELU-gated feed-forward
//! (3072 wide, tanh's GELU). Then each three by three patches averaged
//! into a soft token, scaled by √768, RMS-normed (no weight) and projected
//! to the decoder's width: 256 soft tokens for a square picture.
//!
//! Its weights are read from llama.cpp's projector file of the model
//! (`mmproj-BF16.gguf`, which holds the audio tower too: not read), kept
//! on the GPU as f32s (586 MiB); it runs on the vision networks' GPU
//! ([`super::net`]), planned for the picture's size when it runs.

use jodel_tensors::gguf::{Gguf, Kind};
use jodel_tensors::half::bf16_to_f32;

use super::net::{Io, Net, SizedNet};
use super::ops::{Attend, ConvW, Grid, Img, Plan};
use super::prep::{self, Rgb, GEMMA_PATCHES};
use super::{Named, Packer};
use crate::engine::{rotary, Angles, Freqs, OnDevice};
use crate::llm::Picture;
use crate::Footprint;

/// The tower's width, heads, layers and feed-forward width.
const C: usize = 768;
const HEADS: usize = 12;
const LAYERS: usize = 16;
const FF: usize = 3072;
/// A patch's side, in pixels.
const PATCH: usize = 16;
/// The patches a soft token averages along each side.
const POOL: usize = 3;
/// The norms' epsilon.
const EPS: f32 = 1e-6;
/// The longest side of patches a picture can have (three patches across
/// the other): each axis's position embeddings kept up to it.
const MOST_SIDE: usize = GEMMA_PATCHES / POOL;
/// The decoder's width, the soft tokens'.
const OUT: usize = crate::llm::DIM;

/// The rotary positions' frequencies: a half head's 16 pairs, turning at
/// 100^(−j/16).
const ROPE: Freqs = Freqs {
    base: 100.0,
    dim: 32,
    turned: 16,
};

/// The clipped linear layers of a layer, as the file names them, and how
/// wide each one's input and output are; each one's place among them.
const LINEARS: [(&str, usize, usize); 7] = [
    ("attn_q", C, C),
    ("attn_k", C, C),
    ("attn_v", C, C),
    ("attn_out", C, C),
    ("ffn_gate", C, FF),
    ("ffn_up", C, FF),
    ("ffn_down", FF, C),
];
const Q: usize = 0;
const K: usize = 1;
const V: usize = 2;
const O: usize = 3;
const GATE: usize = 4;
const UP: usize = 5;
const DOWN: usize = 6;

/// A layer's norms, as the file names them, and their widths.
const NORMS: [(&str, usize); 6] = [
    ("ln1", C),
    ("attn_q_norm", 64),
    ("attn_k_norm", 64),
    ("attn_post_norm", C),
    ("ln2", C),
    ("ffn_post_norm", C),
];

/// How a tensor is laid out for the kernels.
#[derive(Clone, Copy, Debug)]
enum Pack {
    /// As it is.
    Vector,
    /// A linear layer's `[out][in]` as `[in][out]`.
    Linear { outs: usize, ins: usize },
    /// The patches' layer as a convolution's `[out][rgb][16][16]`.
    Patches,
}

/// A tensor the tower reads: its name in the file, its values and how they
/// are packed.
#[derive(Clone, Debug)]
struct Entry {
    name: String,
    len: usize,
    pack: Pack,
}

/// The tensors packed into the weights' buffer, in order.
fn entries() -> Vec<Entry> {
    let entry = |name: String, len: usize, pack: Pack| Entry { name, len, pack };
    let mut all = vec![entry(
        "v.patch_embd.weight".into(),
        C * 3 * PATCH * PATCH,
        Pack::Patches,
    )];
    for l in 0..LAYERS {
        for (name, ins, outs) in LINEARS {
            let pack = Pack::Linear { outs, ins };
            all.push(entry(format!("v.blk.{l}.{name}.weight"), ins * outs, pack));
        }
        for (name, len) in NORMS {
            all.push(entry(format!("v.blk.{l}.{name}.weight"), len, Pack::Vector));
        }
    }
    let pack = Pack::Linear { outs: OUT, ins: C };
    all.push(entry("mm.input_projection.weight".into(), C * OUT, pack));
    all
}

/// What the tower is planned with: where each tensor is in the weights'
/// buffer, each clipped layer's bounds (input low and high, output low and
/// high), and each axis's position embeddings (columns, then rows, each
/// [`MOST_SIDE`] of [`C`]).
struct Layout {
    named: Named,
    /// The weights' f32s.
    len: usize,
    /// Layer by layer, in [`LINEARS`]' order.
    clamps: Vec<[f32; 4]>,
    positions: Vec<f32>,
}

impl Layout {
    /// The layout of the tower in `file` (its small tensors read; the
    /// weights' shapes checked).
    fn read(file: &Gguf) -> Result<Layout, String> {
        let mut named = Named::default();
        let mut len = 0;
        for e in entries() {
            let t = file.header().tensor(&e.name)?;
            let values: usize = t.dims().iter().product();
            if values != e.len || !matches!(t.kind(), Kind::F32 | Kind::Bf16) {
                return Err(format!(
                    "{}: {values} values of {}, {} of F32 or BF16 expected",
                    e.name,
                    t.kind().name(),
                    e.len
                ));
            }
            named.name(&e.name, len);
            len += e.len;
        }
        let mut clamps = Vec::with_capacity(LAYERS * LINEARS.len());
        for l in 0..LAYERS {
            for (name, _, _) in LINEARS {
                let mut bounds = [0.0; 4];
                for (b, end) in
                    bounds
                        .iter_mut()
                        .zip(["input_min", "input_max", "output_min", "output_max"])
                {
                    *b = floats(file, &format!("v.blk.{l}.{name}.{end}"), 1)?[0];
                }
                clamps.push(bounds);
            }
        }
        // Each axis's first rows: the table is [2][10240][C].
        let table = "v.position_embd.weight";
        let tensor = file.header().tensor(table)?;
        let rows = tensor.dims().get(1).copied().unwrap_or(0);
        if rows < MOST_SIDE || tensor.kind() != Kind::F32 {
            return Err(format!(
                "{table}: {rows} positions of F32, {MOST_SIDE} at least"
            ));
        }
        let mut positions = Vec::with_capacity(2 * MOST_SIDE * C);
        for axis in 0..2 {
            let from = axis * rows * C * 4;
            let bytes = file.bytes(table, from..from + MOST_SIDE * C * 4)?;
            positions.extend(f32s(bytes, Kind::F32));
        }
        Ok(Layout {
            named,
            len,
            clamps,
            positions,
        })
    }

    /// The bounds of layer `l`'s clipped layer `k` (its place in
    /// [`LINEARS`]).
    fn clamp(&self, l: usize, k: usize) -> [f32; 4] {
        self.clamps[l * LINEARS.len() + k]
    }

    /// Where tensor `name` is.
    fn at(&self, name: &str) -> usize {
        self.named.at(name)
    }
}

/// The values of `bytes` held as `kind` (F32 or BF16), as f32s.
fn f32s(bytes: &[u8], kind: Kind) -> Vec<f32> {
    match kind {
        Kind::Bf16 => (bytes.chunks_exact(2))
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        _ => (bytes.chunks_exact(4))
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    }
}

/// Tensor `name`'s first `count` values as f32s.
fn floats(file: &Gguf, name: &str, count: usize) -> Result<Vec<f32>, String> {
    let kind = file.header().tensor(name)?.kind();
    let size = if kind == Kind::Bf16 { 2 } else { 4 };
    let values = f32s(file.bytes(name, 0..count * size)?, kind);
    match values.len() == count {
        true => Ok(values),
        false => Err(format!("{name}: fewer than {count} values")),
    }
}

/// The weights of `file`, packed as `layout` places them.
fn load(file: &Gguf) -> Result<Vec<f32>, String> {
    let mut packer = Packer::default();
    for e in entries() {
        let w = floats(file, &e.name, e.len)?;
        match e.pack {
            Pack::Vector => packer.push(&w),
            Pack::Linear { outs, ins } => packer.linear(&w, outs, ins),
            Pack::Patches => packer.conv(&w, C, 3, PATCH),
        };
    }
    Ok(packer.data)
}

/// The constants of a grid `cols × rows` of patches packed into `tail`:
/// each patch's position embedding (its column's and its row's added),
/// and the rotary table; where each is.
fn constants(layout: &Layout, tail: &mut Packer, (cols, rows): (usize, usize)) -> (usize, usize) {
    let (by_col, by_row) = layout.positions.split_at(MOST_SIDE * C);
    let mut sums = Vec::with_capacity(cols * rows * C);
    for y in 0..rows {
        for x in 0..cols {
            let (a, b) = (&by_col[x * C..(x + 1) * C], &by_row[y * C..(y + 1) * C]);
            sums.extend(a.iter().zip(b).map(|(a, b)| a + b));
        }
    }
    let table = rotary(0..cols.max(rows), ROPE, Angles::F32);
    (tail.push(&sums), tail.push(&table))
}

/// The constants' f32s at their most: every patch's positions, and the
/// rotary table of the longest side.
const MOST_TAIL: usize = GEMMA_PATCHES * C + MOST_SIDE * 2 * ROPE.turned;

/// The plan for a `width × height` input (multiples of 48), its size's
/// constants packed into `tail`; where its input goes and its soft tokens
/// come from.
fn plan(layout: &Layout, tail: &mut Packer, (width, height): (usize, usize)) -> (Plan, Io) {
    let (cols, rows) = (width / PATCH, height / PATCH);
    let n = cols * rows;
    let tokens = n / (POOL * POOL);
    let (positions, rope) = constants(layout, tail, (cols, rows));
    let at = |name: String| layout.at(&name);
    let mut p = Plan::new();
    let input = p.buffer(height * width * 3);
    let [x, xn, att, h] = [0; 4].map(|_| p.buffer(n * C));
    let qkv = p.buffer(n * 3 * C);
    let gated = p.buffer(n * 2 * FF);
    let mid = p.buffer(n * FF);
    let tok = |buf: usize, c: usize| Img::rows(buf, n, c);

    // The patches, their positions.
    let patches = ConvW {
        at: at("v.patch_embd.weight".into()),
        bias: None,
        cin: 3,
        cout: C,
        k: PATCH,
        stride: PATCH,
        pad: 0,
        up: 1,
        clamp: None,
    };
    let picture = Img::new(input, 1, height, width, 3);
    p.conv(picture, &patches, Img::new(x, 1, rows, cols, C), 0);
    p.table(x, 0, n * C, positions, n * C, true);

    for l in 0..LAYERS {
        let name = |s: &str| format!("v.blk.{l}.{s}.weight");
        let clipped = |k: usize| (at(name(LINEARS[k].0)), None, Some(layout.clamp(l, k)));
        p.rmsnorm(tok(x, C), tok(xn, C), Some(at(name("ln1"))), EPS, false);
        for (j, k) in [Q, K, V].into_iter().enumerate() {
            let into = tok(qkv, 3 * C).channels(j * C, C);
            p.clipped(tok(xn, C), clipped(k), into, 0);
        }
        // Each head's queries and keys normed (weighted), its values (not).
        let heads = n * HEADS;
        for (k, norm) in [Some("attn_q_norm"), Some("attn_k_norm"), None]
            .iter()
            .enumerate()
        {
            let w = norm.map(|s| at(name(s)));
            let rows = (qkv, k * C, 3 * C, 64);
            let from = (rows.0, rows.1, rows.2, rows.3, HEADS);
            p.rmsnorm_rows(from, rows, (heads, 64), (w, EPS), false);
        }
        p.rope(tok(qkv, 3 * C), HEADS, cols, Grid::ColumnsFirst, rope);
        let all = tok(qkv, 3 * C);
        p.attend(&Attend {
            q: all,
            k: Img { off: C, ..all },
            v: Img { off: 2 * C, ..all },
            out: tok(att, C),
            groups: 1,
            nq: n,
            nk: n,
            heads: HEADS,
            d: 64,
            scale: 1.0,
            swin: None,
        });
        p.clipped(tok(att, C), clipped(O), tok(h, C), 0);
        let post = Some(at(name("attn_post_norm")));
        p.rmsnorm(tok(h, C), tok(x, C), post, EPS, true);
        p.rmsnorm(tok(x, C), tok(xn, C), Some(at(name("ln2"))), EPS, false);
        let both = tok(gated, 2 * FF);
        p.clipped(tok(xn, C), clipped(GATE), both.channels(0, FF), 0);
        p.clipped(tok(xn, C), clipped(UP), both.channels(FF, FF), 0);
        p.glu(both, tok(mid, FF));
        p.clipped(tok(mid, FF), clipped(DOWN), tok(h, C), 0);
        let post = Some(at(name("ffn_post_norm")));
        p.rmsnorm(tok(h, C), tok(x, C), post, EPS, true);
    }

    // Three by three patches averaged, scaled by √C and RMS-normed: the
    // scale taken into the norm's epsilon (x·s / √(s²·m + ε) = x / √(m +
    // ε/s²)), then projected.
    let pooled = Img::new(att, 1, rows / POOL, cols / POOL, C);
    p.pool(Img::new(x, 1, rows, cols, C), pooled);
    let normed = Img::rows(xn, tokens, C);
    p.rmsnorm(
        Img::rows(att, tokens, C),
        normed,
        None,
        EPS / C as f32,
        false,
    );
    let out = p.buffer(tokens * OUT);
    let projection = at("mm.input_projection.weight".into());
    p.linear(normed, projection, None, Img::rows(out, tokens, OUT), 0);
    let io = Io {
        input,
        output: out,
        count: tokens * OUT,
    };
    (p, io)
}

/// Gemma 4 E4B's vision tower on the GPU (see the module's doc).
pub struct GemmaVision {
    layout: Layout,
    net: SizedNet<(usize, usize)>,
}

/// The input of the most patches, for the footprint: 60 × 42 of them.
const MOST: (usize, usize) = (60 * PATCH, 42 * PATCH);
const _: () = assert!(MOST.0 * MOST.1 == GEMMA_PATCHES * PATCH * PATCH);

impl GemmaVision {
    /// What the tower in the projector file `file` takes on the GPU (only
    /// its header and small tensors read): its weights and their constants
    /// while it is set up; while it runs, its largest plan's buffers and
    /// read-back and, on the run that sets it up, its weights once more
    /// while they go up.
    pub fn footprint(file: &Gguf) -> Result<Footprint, String> {
        let layout = Layout::read(file)?;
        let mut tail = Packer::at(layout.len);
        let (plan, io) = plan(&layout, &mut tail, MOST);
        let planned: usize = plan.sizes.iter().sum::<usize>() + io.count;
        Ok(Footprint {
            resident: ((layout.len + MOST_TAIL) * 4) as u64,
            working: ((planned + layout.len) * 4) as u64,
        })
    }

    /// The tower in the projector file `file` (`mmproj-BF16.gguf`), its
    /// weights on the vision networks' GPU (planned when it first runs).
    pub fn new(file: &Gguf) -> Result<GemmaVision, String> {
        let layout = Layout::read(file)?;
        let weights = load(file)?;
        debug_assert_eq!(weights.len(), layout.len);
        let net = Net::new("jodel-gpu gemma vision", &weights, MOST_TAIL)?;
        Ok(GemmaVision {
            layout,
            net: SizedNet::new("vision tower", net),
        })
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        self.net.name()
    }

    /// The bytes it keeps on the GPU now.
    pub fn gpu_bytes(&self) -> u64 {
        self.net.bytes()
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

    /// The soft tokens of an input of `width × height` as
    /// [`prep::gemma_input`] makes it (multiples of 48, within its
    /// patches): `width · height / 2304` rows of the decoder's width.
    pub fn raw(&self, input: &[f32], width: usize, height: usize) -> Result<Vec<f32>, String> {
        let side = PATCH * POOL;
        if input.len() != width * height * 3
            || !width.is_multiple_of(side)
            || !height.is_multiple_of(side)
            || width * height > GEMMA_PATCHES * PATCH * PATCH
        {
            return Err(format!(
                "an input of {} values for {width} × {height}",
                input.len()
            ));
        }
        let size = (width, height);
        let planned = |tail: &mut Packer| plan(&self.layout, tail, size);
        self.net.run(size, planned, input)
    }

    /// `image` as the decoder's soft tokens, at the size the tower takes
    /// it ([`prep::gemma_input`]).
    pub fn look(&self, image: &Rgb) -> Result<Picture, String> {
        let (input, width, height) = prep::gemma_input(image);
        Ok(Picture {
            rows: self.raw(&input, width, height)?,
        })
    }
}

impl OnDevice for GemmaVision {
    fn lost(&self) -> bool {
        self.net.lost()
    }
}
