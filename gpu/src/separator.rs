//! The stem separator of [`jodel_rhythm::stems`] on the GPU
//! ([`GpuSeparator`]): its built-in weights ([`jodel_rhythm::stems::weights`])
//! streamed directly into the GPU buffer without building a CPU model.
//! A chunk runs entirely on the GPU: its STFT
//! goes up, the band split, the 16 transformers and the mask layers run as
//! one list of dispatches of five kernels (`shared.wgsl`'s tiled matrix
//! multiply, which also takes the feed-forward's gated GELU, RMSNorm, the
//! rotary positions and transpose; `separator.wgsl`'s attention with an
//! online softmax), and the masks come back.
//!
//! The process keeps two ([`GpuSeparator::shared`] and
//! [`GpuSeparator::background`]), each set up when first needed and again
//! when its device is lost (`engine::KeptNet`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use jodel_rhythm::nn::layers::HEAD;
use jodel_rhythm::nn::weights::Weights;
use jodel_rhythm::stems::{
    self, Separator, BAND_BINS, DEPTH, DIM, FRAME, HEADS, HIDDEN, KV_HEADS, REGISTERS, STEMS,
};

use crate::engine::{
    self, buffers_footprint, params, rotary, shared_source, spread, Access, Angles, Input, KeptNet,
    Kernels, Model, ModelOp, Output, PackedNet, Program, Tiled, TiledMul, PARAM_WORDS_BYTES,
};
use crate::pace::{self, Pieces};
use crate::packer::Named;
use crate::{Footprint, Resident};

/// The most frames a chunk may have (6 s at 44.1 kHz, hop 512).
pub(crate) const MAX_FRAMES: usize = stems::CHUNK / 512 + 1;
/// The keys' width, and the values'.
pub(crate) const KV: usize = KV_HEADS * HEAD;

/// The kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    Matmul,
    Norm,
    Rope,
    Attention,
    Transpose,
}

impl Kernels for Kernel {
    const ALL: &'static [Kernel] = &[
        Kernel::Matmul,
        Kernel::Norm,
        Kernel::Rope,
        Kernel::Attention,
        Kernel::Transpose,
    ];
    const PARAM_BYTES: u64 = PARAM_WORDS_BYTES;
    const EXTRA: &'static [Access] = &[];

    fn entry(self) -> &'static str {
        match self {
            Kernel::Matmul => "matmul",
            Kernel::Norm => "rmsnorm",
            Kernel::Rope => "rope",
            Kernel::Attention => "attention",
            Kernel::Transpose => "transpose",
        }
    }
}

/// The buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Buf {
    Weights,
    Table,
    Stft,
    Band,
    Grid,
    ByBand,
    Normed,
    Queries,
    KeysValues,
    Attended,
    Gate,
    Final,
    Masks,
}

/// Number of `f32` values in the packed Mini-BS-RoFormer weights buffer,
/// computed directly from the architecture constants so [`footprint`] never
/// needs to unpack [`stems::weights`].
const fn weight_floats() -> usize {
    let mut total = 0;
    let mut b = 0;
    while b < BAND_BINS.len() {
        let width = 4 * BAND_BINS[b];
        // split.{b}: norm + w + b
        total += width + width * DIM + DIM;
        // mask.{0..STEMS}.{b}: w + b
        total += STEMS * (DIM * width + width);
        b += 1;
    }
    // DEPTH layers × 2 blocks (time, band):
    // attention_norm + q + k + v + o + mlp_norm + gate_up + down
    let block =
        DIM + DIM * DIM + DIM * KV + DIM * KV + DIM * DIM + DIM + DIM * (2 * HIDDEN) + HIDDEN * DIM;
    total += DEPTH * 2 * block;
    // registers + final_norm
    total += REGISTERS * REGISTERS * DIM + DIM;
    total
}

/// Exact float count of [`stems::weights`] once packed into `Buf::Weights`.
const WEIGHT_FLOATS: usize = weight_floats();

/// How a tensor from [`stems::weights`] is laid out in `Buf::Weights`.
enum Layout {
    /// Stored as-is (`[len]`).
    Flat(usize),
    /// Stored as-is (`[REGISTERS, REGISTERS, DIM]`).
    Registers,
    /// Linear weight `[outs, ins]` transposed to `[ins][outs]`.
    Linear(usize, usize),
    /// Feed-forward gate (`[HIDDEN, DIM]`), paired with its `Up` into `[DIM][2 · HIDDEN]`.
    Gate,
    /// Feed-forward up (`[HIDDEN, DIM]`), paired with its `Gate` into `[DIM][2 · HIDDEN]`.
    Up,
}

/// Every tensor expected in [`stems::weights`] mapped to its GPU buffer name and layout.
fn expected_tensors() -> HashMap<String, (String, Layout)> {
    let mut spec = HashMap::new();
    for (b, &bins) in BAND_BINS.iter().enumerate() {
        let width = 4 * bins;
        let src = format!("model.band_split.to_features.{b}");
        spec.insert(
            format!("{src}.0.weight"),
            (format!("split.{b}.norm"), Layout::Flat(width)),
        );
        spec.insert(
            format!("{src}.1.weight"),
            (format!("split.{b}.w"), Layout::Linear(DIM, width)),
        );
        spec.insert(
            format!("{src}.1.bias"),
            (format!("split.{b}.b"), Layout::Flat(DIM)),
        );
    }
    for l in 0..DEPTH {
        for t in 0..2 {
            let src = format!("model.layers.{l}.{t}.layers.0");
            let dst = format!("{l}.{t}");
            spec.insert(
                format!("{src}.input_layernorm.weight"),
                (format!("{dst}.attention_norm"), Layout::Flat(DIM)),
            );
            spec.insert(
                format!("{src}.self_attn.q_proj.weight"),
                (format!("{dst}.q.w"), Layout::Linear(DIM, DIM)),
            );
            spec.insert(
                format!("{src}.self_attn.k_proj.weight"),
                (format!("{dst}.k.w"), Layout::Linear(KV, DIM)),
            );
            spec.insert(
                format!("{src}.self_attn.v_proj.weight"),
                (format!("{dst}.v.w"), Layout::Linear(KV, DIM)),
            );
            spec.insert(
                format!("{src}.self_attn.o_proj.weight"),
                (format!("{dst}.o.w"), Layout::Linear(DIM, DIM)),
            );
            spec.insert(
                format!("{src}.post_attention_layernorm.weight"),
                (format!("{dst}.mlp_norm"), Layout::Flat(DIM)),
            );
            spec.insert(
                format!("{src}.mlp.gate_proj.weight"),
                (dst.clone(), Layout::Gate),
            );
            spec.insert(
                format!("{src}.mlp.up_proj.weight"),
                (dst.clone(), Layout::Up),
            );
            spec.insert(
                format!("{src}.mlp.down_proj.weight"),
                (format!("{dst}.down.w"), Layout::Linear(DIM, HIDDEN)),
            );
        }
    }
    spec.insert(
        "model.register_tokens".into(),
        ("registers".into(), Layout::Registers),
    );
    spec.insert(
        "model.final_norm.weight".into(),
        ("final_norm".into(), Layout::Flat(DIM)),
    );
    for s in 0..STEMS {
        for (b, &bins) in BAND_BINS.iter().enumerate() {
            let width = 4 * bins;
            let src = format!("mask_estimators.{s}.to_freq_mlps.{b}");
            spec.insert(
                format!("{src}.weight"),
                (format!("mask.{s}.{b}.w"), Layout::Linear(width, DIM)),
            );
            spec.insert(
                format!("{src}.bias"),
                (format!("mask.{s}.{b}.b"), Layout::Flat(width)),
            );
        }
    }
    spec
}

/// Packs a feed-forward gate (`[HIDDEN, DIM]`) and up (`[HIDDEN, DIM]`)
/// directly into `[DIM][2 · HIDDEN]` with columns interleaved in pairs
/// (`gate j` at `2j`, `up j` at `2j + 1`) for the gated-GELU matmul.
fn pair_gate_up(gate: &[f32], up: &[f32]) -> Vec<f32> {
    let mut paired = vec![0.0f32; DIM * 2 * HIDDEN];
    for i in 0..DIM {
        let row = &mut paired[i * 2 * HIDDEN..(i + 1) * 2 * HIDDEN];
        for j in 0..HIDDEN {
            row[2 * j] = gate[j * DIM + i];
            row[2 * j + 1] = up[j * DIM + i];
        }
    }
    paired
}

/// Streams [`stems::weights`] directly into one GPU buffer's contents, by
/// name, pairing each feed-forward's gate and up into `NAME.gate_up.w`
/// (`[DIM][2 · HIDDEN]`) for the gated-GELU matrix multiply.
fn pack() -> Result<Named, String> {
    let mut spec = expected_tensors();
    let mut named = Named::default();
    named.packer.data.reserve(WEIGHT_FLOATS);
    let mut pending_gate: HashMap<String, Vec<f32>> = HashMap::new();
    let mut pending_up: HashMap<String, Vec<f32>> = HashMap::new();
    Weights::stream(stems::weights(), |name, shape, values| {
        let (gpu_name, layout) = spec
            .remove(name)
            .ok_or_else(|| format!("unexpected tensor {name}"))?;
        match layout {
            Layout::Flat(len) => {
                if shape != [len] {
                    return Err(format!("{name} is {shape:?}, not [{len}]"));
                }
                named.put(&gpu_name, values);
            }
            Layout::Registers => {
                if shape != [REGISTERS, REGISTERS, DIM] {
                    return Err(format!(
                        "{name} is {shape:?}, not [{REGISTERS}, {REGISTERS}, {DIM}]"
                    ));
                }
                named.put(&gpu_name, values);
            }
            Layout::Linear(outs, ins) => {
                if shape != [outs, ins] {
                    return Err(format!("{name} is {shape:?}, not [{outs}, {ins}]"));
                }
                let at = named.packer.linear(values, outs, ins);
                named.name(&gpu_name, at);
            }
            Layout::Gate => {
                if shape != [HIDDEN, DIM] {
                    return Err(format!("{name} is {shape:?}, not [{HIDDEN}, {DIM}]"));
                }
                if let Some(up) = pending_up.remove(&gpu_name) {
                    let paired = pair_gate_up(values, &up);
                    named.put(&format!("{gpu_name}.gate_up.w"), &paired);
                } else {
                    pending_gate.insert(gpu_name, values.to_vec());
                }
            }
            Layout::Up => {
                if shape != [HIDDEN, DIM] {
                    return Err(format!("{name} is {shape:?}, not [{HIDDEN}, {DIM}]"));
                }
                if let Some(gate) = pending_gate.remove(&gpu_name) {
                    let paired = pair_gate_up(&gate, values);
                    named.put(&format!("{gpu_name}.gate_up.w"), &paired);
                } else {
                    pending_up.insert(gpu_name, values.to_vec());
                }
            }
        }
        Ok(())
    })?;
    if !spec.is_empty() {
        let mut missing: Vec<&str> = spec.keys().map(String::as_str).collect();
        missing.sort_unstable();
        return Err(format!("missing tensors: {missing:?}"));
    }
    if !pending_gate.is_empty() || !pending_up.is_empty() {
        return Err("a feed-forward gate without its up".into());
    }
    Ok(named)
}

/// One dispatch.
pub(crate) type Op = ModelOp<Kernel, Buf>;

/// The separator on its device.
pub(crate) type Net = PackedNet<Kernel, Buf>;

/// The dispatches of a chunk of `frames` frames, the weights where `w`
/// says.
fn plan(w: &Named, frames: usize) -> Vec<Op> {
    let bands = BAND_BINS.len();
    let (rows, cols) = (frames + REGISTERS, bands + REGISTERS);
    let tokens = rows * cols;
    let mut ops = Vec::new();
    let matmul = |ops: &mut Vec<Op>, mul: TiledMul<Buf>| {
        ops.push(mul.tiled(Kernel::Matmul, Buf::Weights));
    };
    let norm = |ops: &mut Vec<Op>,
                (x, x_off, ldx): (Buf, usize, usize),
                (y, ldy): (Buf, usize),
                rows: usize,
                dim: usize,
                weight: usize| {
        ops.push(Op {
            kernel: Kernel::Norm,
            buffers: [x, Buf::Weights, y],
            params: params(&[rows, dim, x_off, ldx, weight, 0, ldy]),
            // 32 invocations a row.
            groups: spread(32 * rows),
            cost: crate::pace::Cost::UNESTIMATED,
        });
    };
    // [rows][cols] tokens to [cols][rows].
    let transpose = |ops: &mut Vec<Op>, from: Buf, to: Buf, rows: usize, cols: usize| {
        ops.push(Op {
            kernel: Kernel::Transpose,
            buffers: [from, Buf::Weights, to],
            params: params(&[rows, cols, DIM]),
            groups: spread(rows * cols * DIM),
            cost: crate::pace::Cost::UNESTIMATED,
        });
    };
    // A transformer layer (`name`) on `x`: sequences of `len` tokens, the
    // first `turned` positions turned.
    let block = |ops: &mut Vec<Op>, x: Buf, name: &str, len: usize, turned: usize| {
        let at = |what: &str| w.at(&format!("{name}.{what}"));
        let dense = |from, to, (n, k), what: &str, after| {
            TiledMul::dense(from, to, (tokens, n, k), at(what), None, after)
        };
        norm(
            ops,
            (x, 0, DIM),
            (Buf::Normed, DIM),
            tokens,
            DIM,
            at("attention_norm"),
        );
        matmul(
            ops,
            dense(Buf::Normed, Buf::Queries, (DIM, DIM), "q.w", Tiled::Store),
        );
        // The keys and the values side by side, a token's in a row of DIM.
        for (what, column) in [("k.w", 0), ("v.w", KV)] {
            matmul(
                ops,
                TiledMul {
                    to: (Buf::KeysValues, column, DIM),
                    ..dense(Buf::Normed, Buf::KeysValues, (KV, DIM), what, Tiled::Store)
                },
            );
        }
        for (buf, heads) in [(Buf::Queries, HEADS), (Buf::KeysValues, KV_HEADS)] {
            ops.push(Op {
                kernel: Kernel::Rope,
                buffers: [Buf::Table, Buf::Weights, buf],
                params: params(&[tokens, len, turned, heads, DIM]),
                groups: spread(tokens * heads * 16),
                cost: crate::pace::Cost::UNESTIMATED,
            });
        }
        ops.push(Op {
            kernel: Kernel::Attention,
            buffers: [Buf::Queries, Buf::KeysValues, Buf::Attended],
            params: params(&[len]),
            groups: [len.div_ceil(64) as u32, HEADS as u32, (tokens / len) as u32],
            cost: crate::pace::Cost::UNESTIMATED,
        });
        matmul(ops, dense(Buf::Attended, x, (DIM, DIM), "o.w", Tiled::Add));
        norm(
            ops,
            (x, 0, DIM),
            (Buf::Normed, DIM),
            tokens,
            DIM,
            at("mlp_norm"),
        );
        matmul(
            ops,
            TiledMul {
                to: (Buf::Gate, 0, HIDDEN),
                ..dense(
                    Buf::Normed,
                    Buf::Gate,
                    (2 * HIDDEN, DIM),
                    "gate_up.w",
                    Tiled::GeGlu,
                )
            },
        );
        matmul(
            ops,
            dense(Buf::Gate, x, (DIM, HIDDEN), "down.w", Tiled::Add),
        );
    };
    // The band split, into the grid (cleared, registers copied in before).
    let mut start = 0;
    for (b, &bins) in BAND_BINS.iter().enumerate() {
        let width = 4 * bins;
        norm(
            &mut ops,
            (Buf::Stft, 4 * start, FRAME),
            (Buf::Band, width),
            frames,
            width,
            w.at(&format!("split.{b}.norm")),
        );
        matmul(
            &mut ops,
            TiledMul {
                to: (Buf::Grid, b * DIM, cols * DIM),
                ..TiledMul::dense(
                    Buf::Band,
                    Buf::Grid,
                    (frames, DIM, width),
                    w.at(&format!("split.{b}.w")),
                    Some(w.at(&format!("split.{b}.b"))),
                    Tiled::Store,
                )
            },
        );
        start += bins;
    }
    for l in 0..DEPTH {
        transpose(&mut ops, Buf::Grid, Buf::ByBand, rows, cols);
        block(&mut ops, Buf::ByBand, &format!("{l}.0"), rows, frames);
        transpose(&mut ops, Buf::ByBand, Buf::Grid, cols, rows);
        block(&mut ops, Buf::Grid, &format!("{l}.1"), cols, bands);
    }
    let mut start = 0;
    for (b, &bins) in BAND_BINS.iter().enumerate() {
        norm(
            &mut ops,
            (Buf::Grid, b * DIM, cols * DIM),
            (Buf::Final, DIM),
            frames,
            DIM,
            w.at("final_norm"),
        );
        for s in 0..STEMS {
            matmul(
                &mut ops,
                TiledMul {
                    to: (Buf::Masks, s * frames * FRAME + 4 * start, FRAME),
                    ..TiledMul::dense(
                        Buf::Final,
                        Buf::Masks,
                        (frames, 4 * bins, DIM),
                        w.at(&format!("mask.{s}.{b}.w")),
                        Some(w.at(&format!("mask.{s}.{b}.b"))),
                        Tiled::Store,
                    )
                },
            );
        }
        start += bins;
    }
    ops
}

/// Why `frames` frames of `stft` are not a chunk, if they are not.
pub(crate) fn check(frames: usize, stft: &[f32]) -> Result<(), String> {
    if frames == 0 || frames > MAX_FRAMES || stft.len() != frames * FRAME {
        return Err(format!("{frames} frames, {} values", stft.len()));
    }
    Ok(())
}

/// The separator network on the GPU.
pub struct GpuSeparator {
    net: KeptNet<Kernel, Buf>,
}

/// What sets the separator up on the best GPU (its program labelled
/// `label`), its device's memory taken as `blocks` say, its runs paced as
/// the `Pieces` given.
fn open(
    label: &'static str,
    blocks: wgpu::MemoryHints,
) -> impl Fn(Pieces) -> Result<(Net, String), String> + Send + Sync + 'static {
    move |pieces| {
        let wanted = |_: &wgpu::Adapter| {
            (
                wgpu::Features::empty(),
                wgpu::ExperimentalFeatures::disabled(),
                (),
            )
        };
        crate::device::open_on(
            label,
            blocks.clone(),
            wanted,
            |device, queue, limits, ()| on(device, queue, limits, (label, pieces)),
        )
    }
}

/// The floats of each of the separator's buffers, its weights `weights`
/// of them.
fn sizes(weights: usize) -> [(Buf, usize); 13] {
    let tokens = (MAX_FRAMES + REGISTERS) * (BAND_BINS.len() + REGISTERS);
    let widest = BAND_BINS.iter().copied().max().unwrap_or(0);
    [
        (Buf::Weights, weights),
        (Buf::Table, (MAX_FRAMES + REGISTERS) * 32),
        (Buf::Stft, MAX_FRAMES * FRAME),
        (Buf::Band, MAX_FRAMES * 4 * widest),
        (Buf::Grid, tokens * DIM),
        (Buf::ByBand, tokens * DIM),
        (Buf::Normed, tokens * DIM),
        (Buf::Queries, tokens * DIM),
        (Buf::KeysValues, tokens * DIM),
        (Buf::Attended, tokens * DIM),
        (Buf::Gate, tokens * HIDDEN),
        (Buf::Final, MAX_FRAMES * DIM),
        (Buf::Masks, STEMS * MAX_FRAMES * FRAME),
    ]
}

/// The separators' programs' label.
const LABEL: &str = "jodel-gpu";

/// The floats a chunk's masks are read back through.
const READ: usize = STEMS * MAX_FRAMES * FRAME;

/// How the memory of the track playing's separator is taken: in the
/// allocator's large blocks. Measured on an RTX 5080 against the small
/// ones every other network takes: set up in 1.0 s rather than 1.65 s, a
/// chunk in 84 ms rather than 86 to 88 ms, and 0.84 GB on the card rather
/// than 0.5 GB; no scheduler plans its memory.
const PLAYING: wgpu::MemoryHints = wgpu::MemoryHints::Performance;

/// What the separator takes on the GPU, from its shapes: every buffer it
/// keeps while it is set up (its weights and a chunk's room) and the one
/// it reads back through; and its weights once more while they go up.
/// Computed from the architecture constants without unpacking [`stems::weights`].
fn footprint() -> Option<Footprint> {
    Some(buffers_footprint(
        &sizes(WEIGHT_FLOATS),
        READ,
        WEIGHT_FLOATS as u64 * 4,
    ))
}

impl GpuSeparator {
    /// The separator on the best GPU, set up on first use (and again once
    /// its device is lost); `None` without a usable one (a software
    /// renderer does not count), or while setting it up fails (it is tried
    /// again a while later).
    pub fn shared() -> Option<&'static GpuSeparator> {
        let gpu = GpuSeparator::shared_kept();
        gpu.net.usable().then_some(gpu)
    }

    /// The shared separator, set up or not.
    fn shared_kept() -> &'static GpuSeparator {
        static GPU: OnceLock<GpuSeparator> = OnceLock::new();
        GPU.get_or_init(|| GpuSeparator::kept(Pieces::foreground(), PLAYING))
    }

    /// Whether it is the shared separator (the track playing's), which no
    /// scheduler lets go.
    pub fn plays(&self) -> bool {
        std::ptr::eq(self, GpuSeparator::shared_kept())
    }

    /// A separator of its own for background work (analyses, getting
    /// lyrics timed), so that it never waits for, nor holds up, the stems
    /// of the track playing ([`GpuSeparator::shared`]'s); that one where a
    /// second does not fit on the GPU.
    pub fn background() -> Option<&'static GpuSeparator> {
        let gpu = GpuSeparator::background_kept();
        gpu.net
            .usable()
            .then_some(gpu)
            .or_else(GpuSeparator::shared)
    }

    /// The background separator as a scheduler keeps it (never the track
    /// playing's), set up or not.
    pub fn background_resident() -> Arc<dyn Resident> {
        GpuSeparator::background_kept().resident()
    }

    /// The separator as a scheduler keeps it: its footprint, and its
    /// release.
    pub fn resident(&self) -> Arc<dyn Resident> {
        self.net.resident()
    }

    /// What the separators' GPU work cost so far, the background one's and
    /// the track playing's together (background work goes to the latter
    /// where the former does not fit: [`GpuSeparator::background`]),
    /// without setting either up.
    pub fn tally_all() -> pace::Tally {
        let (background, shared) = (Self::background_kept(), Self::shared_kept());
        background.tally().and(&shared.tally())
    }

    /// The background separator, set up or not.
    fn background_kept() -> &'static GpuSeparator {
        static GPU: OnceLock<GpuSeparator> = OnceLock::new();
        GPU.get_or_init(|| GpuSeparator::kept(Pieces::resting(), wgpu::MemoryHints::MemoryUsage))
    }

    /// The separator for the calling thread's work: the background one
    /// ([`GpuSeparator::background`]) on a thread marked as doing
    /// background work ([`pace::background`]), else the shared one.
    pub fn for_this_thread() -> Option<&'static GpuSeparator> {
        if pace::is_background() {
            GpuSeparator::background()
        } else {
            GpuSeparator::shared()
        }
    }

    /// What its GPU work cost so far ([`pace::Tally::since`] an earlier
    /// tally says what was done between), without waiting for its work.
    pub fn tally(&self) -> pace::Tally {
        self.net.tally()
    }

    /// Sets up a separator of its own on the best GPU, its work not
    /// resting (as [`GpuSeparator::shared`]'s).
    pub fn new() -> Result<GpuSeparator, String> {
        GpuSeparator::labelled(LABEL)
    }

    /// [`GpuSeparator::new`], its program labelled `label` (its kernels
    /// told apart from other separators' in a profile).
    pub(crate) fn labelled(label: &'static str) -> Result<GpuSeparator, String> {
        let net = KeptNet::set_up_now(Pieces::foreground(), footprint, open(label, PLAYING))?;
        Ok(GpuSeparator { net })
    }

    /// A separator whose runs are paced as `pieces` say, its device's
    /// memory taken as `blocks` say, set up when first used.
    fn kept(pieces: Pieces, blocks: wgpu::MemoryHints) -> GpuSeparator {
        GpuSeparator {
            net: KeptNet::new(pieces, footprint, open(LABEL, blocks)),
        }
    }

    /// `work` on the separator on its device ([`KeptNet::run`]).
    pub(crate) fn run<R>(
        &self,
        work: impl FnMut(&mut Net) -> Result<R, String>,
    ) -> Result<R, String> {
        self.net.run(work)
    }
}

/// The separator on a device, its program labelled `label`, its runs paced
/// as `pieces` say.
fn on(
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: &wgpu::Limits,
    (label, pieces): (&'static str, Pieces),
) -> Result<Net, String> {
    let mut weights = pack()?;
    let values = weights.take_values();
    let source = shared_source(&[include_str!("separator.wgsl")]);
    let program = Program::new(device, queue, limits, label, &source);
    let table = rotary(0..MAX_FRAMES + REGISTERS, engine::HEAD_32, Angles::F32);
    let writes = [(Buf::Weights, &values[..]), (Buf::Table, &table[..])];
    let model = Model::new(program, &sizes(values.len()), &writes, READ, pieces)?;
    Ok(PackedNet { model, weights })
}

impl Net {
    /// The masks of a chunk of `frames` frames of `stft`.
    fn masks(&mut self, frames: usize, stft: &[f32]) -> Result<Vec<f32>, String> {
        check(frames, stft)?;
        self.run(frames, stft)
    }

    /// One chunk through its plan (recorded on first use), in short
    /// submissions ([`pace::dispatch`]): the masks.
    pub(crate) fn run(&mut self, frames: usize, stft: &[f32]) -> Result<Vec<f32>, String> {
        let rows = frames + REGISTERS;
        let cols = BAND_BINS.len() + REGISTERS;
        let (weights, registers) = (&self.weights, self.weights.at("registers"));
        self.model.run(
            frames,
            || plan(weights, frames),
            &[Input {
                buf: Buf::Stft,
                at: 0,
                values: stft,
            }],
            |encoder, buffers| {
                let grid = &buffers[&Buf::Grid];
                encoder.clear_buffer(grid, 0, Some((rows * cols * DIM * 4) as u64));
                for i in 0..REGISTERS {
                    let from = (registers + i * REGISTERS * DIM) * 4;
                    let to = ((frames + i) * cols + BAND_BINS.len()) * DIM * 4;
                    encoder.copy_buffer_to_buffer(
                        &buffers[&Buf::Weights],
                        from as u64,
                        grid,
                        to as u64,
                        (REGISTERS * DIM * 4) as u64,
                    );
                }
            },
            Output {
                buf: Buf::Masks,
                first: 0,
                count: STEMS * frames * FRAME,
            },
        )
    }
}

impl Separator for GpuSeparator {
    fn name(&self) -> String {
        self.net.name()
    }

    fn masks(&self, frames: usize, stft: &[f32]) -> Result<Vec<f32>, String> {
        self.run(|inner| inner.masks(frames, stft))
    }
}

impl GpuSeparator {
    /// The separator run for the calling thread's job: each chunk's masks
    /// under its cut ([`pace::Cut::current`]) on whatever thread makes them
    /// (`Splitter::overlapped`'s own).
    pub fn for_job(&'static self) -> Arc<dyn Separator> {
        let cut = pace::Cut::current();
        Arc::new(ForJob {
            separator: self,
            cut,
        })
    }
}

/// The separator run for a job ([`GpuSeparator::for_job`]).
struct ForJob {
    separator: &'static GpuSeparator,
    cut: Option<pace::Cut>,
}

impl Separator for ForJob {
    fn name(&self) -> String {
        self.separator.name()
    }

    fn masks(&self, frames: usize, stft: &[f32]) -> Result<Vec<f32>, String> {
        let _here = self.cut.as_ref().map(pace::Cut::here);
        self.separator.masks(frames, stft)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The static `WEIGHT_FLOATS` constant used by `footprint()` matches the
    /// exact length of the buffer streamed by `pack()`, so `footprint()` never
    /// needs to unpack the ~71 MB built-in weights.
    #[test]
    fn packed_weight_count_matches_static_footprint() {
        let mut packed = pack().unwrap();
        assert_eq!(packed.take_values().len(), WEIGHT_FLOATS);
    }

    /// A separator whose device is lost sets up again and separates as
    /// before; skipped (with a note) where there is no usable GPU.
    #[test]
    fn a_separator_whose_device_is_lost_sets_up_again() {
        let gpu = match GpuSeparator::new() {
            Ok(gpu) => gpu,
            Err(e) => {
                jodel_testkit::needs::no_gpu(e);
                return;
            }
        };
        let frames = 40;
        let stft: Vec<f32> = (0..frames * FRAME)
            .map(|i| ((i % 97) as f32 * 0.37).sin())
            .collect();
        let before = gpu.masks(frames, &stft).unwrap();
        gpu.run(|inner| {
            inner.model.program.device.destroy();
            Ok(())
        })
        .unwrap();
        assert_eq!(gpu.masks(frames, &stft).unwrap(), before);
        assert!(gpu.tally().submissions >= 2);
    }
}
