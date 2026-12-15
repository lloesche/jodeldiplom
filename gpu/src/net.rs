//! The beat network of [`jodel_rhythm::net`] (Beat This!, small) on the
//! GPU, its built-in weights ([`jodel_rhythm::net::WEIGHTS`]) streamed
//! directly into the GPU buffer without building a CPU model:
//! [`GpuNetwork`] is a [`NetRunner`], so the analysis runs a piece's layers
//! here and only the two logits per frame come back.
//!
//! A piece is one list of dispatches: the spectrogram in, the stem's
//! convolution (as patches through the tiled matrix multiply), the three
//! blocks (attention and feed-forward across the bands of each frame, then
//! across the frames of each band, a convolution halving the bands), the
//! projection, six transformer layers, the final RMSNorm and the head.
//! The matrix multiply, RMSNorm, rotary, transpose and GELU kernels are
//! the shared ones (`shared.wgsl`, in the beat network's modes); the rest
//! are in `net.wgsl`. The process keeps one ([`GpuNetwork::shared`]), set
//! up when first needed and again when its device is lost
//! (`engine::KeptNet`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use jodel_rhythm::net::mel::BANDS;
use jodel_rhythm::net::{NetRunner, BLOCKS, DIM, LAYERS, PIECE_FRAMES, STEM, WEIGHTS};
use jodel_rhythm::nn::layers::HEAD;
use jodel_rhythm::nn::weights::Weights;

use crate::engine::{
    self, buffers_footprint, params, rotary, shared_source, spread, Access, Angles, Input, KeptNet,
    Kernels, Model, ModelOp, Output, PackedNet, Program, Tiled, TiledMul, PARAM_WORDS_BYTES,
};
use crate::pace::{self, Pieces};
use crate::packer::Named;
use crate::{Footprint, Resident};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kernel {
    Matmul,
    Norm,
    Rope,
    In,
    Patches,
    AffineGelu,
    Gelu,
    Transpose,
    Flatten,
    Attention,
}

impl Kernels for Kernel {
    const ALL: &'static [Kernel] = &[
        Kernel::Matmul,
        Kernel::Norm,
        Kernel::Rope,
        Kernel::In,
        Kernel::Patches,
        Kernel::AffineGelu,
        Kernel::Gelu,
        Kernel::Transpose,
        Kernel::Flatten,
        Kernel::Attention,
    ];
    const PARAM_BYTES: u64 = PARAM_WORDS_BYTES;
    const EXTRA: &'static [Access] = &[];

    fn entry(self) -> &'static str {
        match self {
            Kernel::Matmul => "matmul",
            Kernel::Norm => "rmsnorm",
            Kernel::Rope => "rope",
            Kernel::In => "net_in",
            Kernel::Patches => "net_patches",
            Kernel::AffineGelu => "net_affine_gelu",
            Kernel::Gelu => "gelu_in_place",
            Kernel::Transpose => "transpose",
            Kernel::Flatten => "net_flatten",
            Kernel::Attention => "net_attention",
        }
    }
}

/// The buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Buf {
    Weights,
    Table,
    Spect,
    X,
    Y,
    Normed,
    Qkv,
    Gates,
    Attended,
    Hidden,
    Patches,
    Logits,
}

/// Number of `f32` values in the packed Beat This! small weights buffer,
/// computed directly from the architecture constants so [`footprint`] never
/// needs to unpack [`WEIGHTS`].
const fn weight_floats() -> usize {
    const fn attn(c: usize) -> usize {
        let heads = c / HEAD;
        // norm + qkv.w + gates.w + gates.b + out.w
        c + (c * 3 * c) + (c * heads) + heads + (c * c)
    }
    const fn ff(c: usize) -> usize {
        // norm + up.w + up.b + down.w + down.b
        c + (c * 4 * c) + (4 * c) + (4 * c * c) + c
    }
    // in.scale, in.shift + stem.w, stem.scale, stem.shift
    let mut total = 2 * BANDS + (4 * 3 * STEM) + 2 * STEM;
    let mut b = 0;
    let mut c = STEM;
    while b < BLOCKS {
        // attn_f + ff_f + attn_t + ff_t + conv.w + conv.scale + conv.shift
        total += 2 * (attn(c) + ff(c)) + (2 * 3 * c * 2 * c) + 2 * (2 * c);
        c *= 2;
        b += 1;
    }
    let bands_out = BANDS / 4 / (1 << BLOCKS);
    // project.w + project.b
    total += (c * bands_out) * DIM + DIM;
    // transformer layers
    total += LAYERS * (attn(DIM) + ff(DIM));
    // final norm + head.w + head.b
    total += DIM + (DIM * 2) + 2;
    total
}

/// Exact float count of [`WEIGHTS`] once packed into `Buf::Weights`.
const WEIGHT_FLOATS: usize = weight_floats();

/// How a tensor from [`WEIGHTS`] is laid out in `Buf::Weights`.
enum Layout {
    /// Stored as-is (`[len]`).
    Flat(usize),
    /// Linear weight `[outs, ins]` transposed to `[ins][outs]`.
    Linear(usize, usize),
    /// 2-D convolution weight `[outs, ins, kf, 3]` reordered and transposed
    /// to `[kf * 3 * ins][outs]` (bands, frames, input channels → outputs).
    ConvFt(usize, usize, usize),
}

fn add_affine(spec: &mut HashMap<String, (String, Layout)>, src: &str, dst: &str, dim: usize) {
    spec.insert(
        format!("{src}.scale"),
        (format!("{dst}.scale"), Layout::Flat(dim)),
    );
    spec.insert(
        format!("{src}.shift"),
        (format!("{dst}.shift"), Layout::Flat(dim)),
    );
}

fn add_linear(
    spec: &mut HashMap<String, (String, Layout)>,
    src: &str,
    dst: &str,
    outs: usize,
    ins: usize,
    bias: bool,
) {
    spec.insert(
        format!("{src}.weight"),
        (format!("{dst}.w"), Layout::Linear(outs, ins)),
    );
    if bias {
        spec.insert(
            format!("{src}.bias"),
            (format!("{dst}.b"), Layout::Flat(outs)),
        );
    }
}

fn add_conv(
    spec: &mut HashMap<String, (String, Layout)>,
    src: &str,
    dst: &str,
    outs: usize,
    ins: usize,
    kf: usize,
) {
    spec.insert(
        format!("{src}.weight"),
        (format!("{dst}.w"), Layout::ConvFt(outs, ins, kf)),
    );
}

fn add_attention(spec: &mut HashMap<String, (String, Layout)>, src: &str, dst: &str, dim: usize) {
    let heads = dim / HEAD;
    spec.insert(
        format!("{src}.norm.gamma"),
        (format!("{dst}.norm"), Layout::Flat(dim)),
    );
    add_linear(
        spec,
        &format!("{src}.to_qkv"),
        &format!("{dst}.qkv"),
        3 * dim,
        dim,
        false,
    );
    add_linear(
        spec,
        &format!("{src}.to_gates"),
        &format!("{dst}.gates"),
        heads,
        dim,
        true,
    );
    add_linear(
        spec,
        &format!("{src}.to_out.0"),
        &format!("{dst}.out"),
        dim,
        dim,
        false,
    );
}

fn add_feed_forward(
    spec: &mut HashMap<String, (String, Layout)>,
    src: &str,
    dst: &str,
    dim: usize,
) {
    spec.insert(
        format!("{src}.net.0.gamma"),
        (format!("{dst}.norm"), Layout::Flat(dim)),
    );
    add_linear(
        spec,
        &format!("{src}.net.1"),
        &format!("{dst}.up"),
        4 * dim,
        dim,
        true,
    );
    add_linear(
        spec,
        &format!("{src}.net.4"),
        &format!("{dst}.down"),
        dim,
        4 * dim,
        true,
    );
}

/// Every tensor expected in [`WEIGHTS`] mapped to its GPU buffer name and layout.
fn expected_tensors() -> HashMap<String, (String, Layout)> {
    let mut spec = HashMap::new();
    add_affine(&mut spec, "frontend.stem.bn1d", "in", BANDS);
    add_conv(&mut spec, "frontend.stem.conv2d", "stem", STEM, 1, 4);
    add_affine(&mut spec, "frontend.stem.bn2d", "stem", STEM);
    let mut c = STEM;
    for b in 0..BLOCKS {
        let n = format!("frontend.blocks.{b}");
        add_attention(
            &mut spec,
            &format!("{n}.partial.attnF"),
            &format!("{b}.attn_f"),
            c,
        );
        add_feed_forward(
            &mut spec,
            &format!("{n}.partial.ffF"),
            &format!("{b}.ff_f"),
            c,
        );
        add_attention(
            &mut spec,
            &format!("{n}.partial.attnT"),
            &format!("{b}.attn_t"),
            c,
        );
        add_feed_forward(
            &mut spec,
            &format!("{n}.partial.ffT"),
            &format!("{b}.ff_t"),
            c,
        );
        add_conv(
            &mut spec,
            &format!("{n}.conv2d"),
            &format!("{b}.conv"),
            2 * c,
            c,
            2,
        );
        add_affine(&mut spec, &format!("{n}.norm"), &format!("{b}.conv"), 2 * c);
        c *= 2;
    }
    let bands_out = BANDS / 4 / (1 << BLOCKS);
    add_linear(
        &mut spec,
        "frontend.linear",
        "project",
        DIM,
        c * bands_out,
        true,
    );
    for l in 0..LAYERS {
        let n = format!("transformer_blocks.layers.{l}");
        add_attention(&mut spec, &format!("{n}.0"), &format!("layer{l}.attn"), DIM);
        add_feed_forward(&mut spec, &format!("{n}.1"), &format!("layer{l}.ff"), DIM);
    }
    spec.insert(
        "transformer_blocks.norm.gamma".into(),
        ("norm".into(), Layout::Flat(DIM)),
    );
    add_linear(
        &mut spec,
        "task_heads.beat_downbeat_lin",
        "head",
        2,
        DIM,
        true,
    );
    spec
}

/// Packs a 2-D convolution weight `[outs][ins][kf][3]` directly into
/// `[kf * 3 * ins][outs]` (a patch's bands, frames, input channels → outputs).
fn pack_conv_ft(
    packer: &mut crate::packer::Packer,
    raw: &[f32],
    outs: usize,
    ins: usize,
    kf: usize,
) -> usize {
    let k = kf * 3 * ins;
    packer.matrix(
        || {
            let mut out = vec![0.0f32; k * outs];
            for o in 0..outs {
                for i in 0..ins {
                    for f in 0..kf {
                        for t in 0..3 {
                            let row = (f * 3 + t) * ins + i;
                            out[row * outs + o] = raw[((o * ins + i) * kf + f) * 3 + t];
                        }
                    }
                }
            }
            out
        },
        k,
        outs,
    )
}

/// Streams [`WEIGHTS`] directly into one GPU buffer's contents, by name.
fn pack() -> Result<Named, String> {
    let mut spec = expected_tensors();
    let mut named = Named::default();
    named.packer.data.reserve(WEIGHT_FLOATS);
    Weights::stream(WEIGHTS, |name, shape, values| {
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
            Layout::Linear(outs, ins) => {
                if shape != [outs, ins] {
                    return Err(format!("{name} is {shape:?}, not [{outs}, {ins}]"));
                }
                let at = named.packer.linear(values, outs, ins);
                named.name(&gpu_name, at);
            }
            Layout::ConvFt(outs, ins, kf) => {
                if shape != [outs, ins, kf, 3] {
                    return Err(format!("{name} is {shape:?}, not [{outs}, {ins}, {kf}, 3]"));
                }
                let at = pack_conv_ft(&mut named.packer, values, outs, ins, kf);
                named.name(&gpu_name, at);
            }
        }
        Ok(())
    })?;
    if !spec.is_empty() {
        let mut missing: Vec<&str> = spec.keys().map(String::as_str).collect();
        missing.sort_unstable();
        return Err(format!("missing tensors: {missing:?}"));
    }
    Ok(named)
}

/// One dispatch.
type Op = ModelOp<Kernel, Buf>;

/// The network on its device.
type Net = PackedNet<Kernel, Buf>;

/// `dst` (+)= `from` · the weights `w` (+ the bias `bias`), `m` rows of `k`
/// to `n`, each matrix whole.
fn matmul(
    ops: &mut Vec<Op>,
    (from, to): (Buf, Buf),
    (m, n, k): (usize, usize, usize),
    (w, bias): (usize, Option<usize>),
    after: Tiled,
) {
    ops.push(
        TiledMul::dense(from, to, (m, n, k), w, bias, after).tiled(Kernel::Matmul, Buf::Weights),
    );
}

/// The network's RMSNorm (its mode 1) of `rows` rows of `dim` from `x` to
/// `y`, its gamma at `w`.
fn norm(ops: &mut Vec<Op>, x: Buf, y: Buf, rows: usize, dim: usize, w: usize) {
    ops.push(Op {
        kernel: Kernel::Norm,
        buffers: [x, Buf::Weights, y],
        params: params(&[rows, dim, 0, dim, w, 0, dim, 1]),
        // 32 invocations a row.
        groups: spread(32 * rows),
        cost: crate::pace::Cost::UNESTIMATED,
    });
}

/// The attention `name` over sequences of `len` tokens of `dim`, added to
/// `x`.
fn attention(
    ops: &mut Vec<Op>,
    w: &Named,
    name: &str,
    x: Buf,
    (tokens, len, dim): (usize, usize, usize),
) {
    let at = |what: &str| w.at(&format!("{name}.{what}"));
    let heads = dim / HEAD;
    norm(ops, x, Buf::Normed, tokens, dim, at("norm"));
    matmul(
        ops,
        (Buf::Normed, Buf::Qkv),
        (tokens, 3 * dim, dim),
        (at("qkv.w"), None),
        Tiled::Store,
    );
    matmul(
        ops,
        (Buf::Normed, Buf::Gates),
        (tokens, heads, dim),
        (at("gates.w"), Some(at("gates.b"))),
        Tiled::Store,
    );
    for col in [0, dim] {
        ops.push(Op {
            kernel: Kernel::Rope,
            buffers: [Buf::Table, Buf::Weights, Buf::Qkv],
            params: params(&[tokens, len, len, heads, 3 * dim, col, 1]),
            groups: spread(tokens * heads * 16),
            cost: crate::pace::Cost::UNESTIMATED,
        });
    }
    ops.push(Op {
        kernel: Kernel::Attention,
        buffers: [Buf::Qkv, Buf::Gates, Buf::Attended],
        params: params(&[len, dim, heads]),
        groups: [len.div_ceil(64) as u32, heads as u32, (tokens / len) as u32],
        cost: crate::pace::Cost::UNESTIMATED,
    });
    matmul(
        ops,
        (Buf::Attended, x),
        (tokens, dim, dim),
        (at("out.w"), None),
        Tiled::Add,
    );
}

/// The feed-forward step `name` on `tokens` tokens of `dim`, added to `x`.
fn feed_forward(ops: &mut Vec<Op>, w: &Named, name: &str, x: Buf, (tokens, dim): (usize, usize)) {
    let at = |what: &str| w.at(&format!("{name}.{what}"));
    norm(ops, x, Buf::Normed, tokens, dim, at("norm"));
    matmul(
        ops,
        (Buf::Normed, Buf::Hidden),
        (tokens, 4 * dim, dim),
        (at("up.w"), Some(at("up.b"))),
        Tiled::Store,
    );
    let count = tokens * 4 * dim;
    ops.push(Op {
        kernel: Kernel::Gelu,
        buffers: [Buf::Table, Buf::Weights, Buf::Hidden],
        params: params(&[count]),
        groups: spread(count),
        cost: crate::pace::Cost::UNESTIMATED,
    });
    matmul(
        ops,
        (Buf::Hidden, x),
        (tokens, dim, 4 * dim),
        (at("down.w"), Some(at("down.b"))),
        Tiled::Add,
    );
}

/// The dispatches of a piece of `frames` frames, the weights where `w`
/// says.
fn plan(w: &Named, frames: usize) -> Vec<Op> {
    let f = frames;
    let mut ops: Vec<Op> = Vec::new();
    let elementwise = |ops: &mut Vec<Op>, kernel, buffers, p: &[usize], count: usize| {
        ops.push(Op {
            kernel,
            buffers,
            params: params(p),
            groups: spread(count),
            cost: crate::pace::Cost::UNESTIMATED,
        });
    };
    // The stem: each band scaled, patches of 4 bands by 3 frames, to 32
    // channels, scaled, GELU.
    elementwise(
        &mut ops,
        Kernel::In,
        [Buf::Spect, Buf::Weights, Buf::X],
        &[f, BANDS, w.at("in.scale"), w.at("in.shift")],
        f * BANDS,
    );
    let mut bands = BANDS / 4;
    elementwise(
        &mut ops,
        Kernel::Patches,
        [Buf::X, Buf::Weights, Buf::Patches],
        &[f, 1, 4, bands],
        bands * f * 12,
    );
    matmul(
        &mut ops,
        (Buf::Patches, Buf::Y),
        (bands * f, STEM, 12),
        (w.at("stem.w"), None),
        Tiled::Store,
    );
    elementwise(
        &mut ops,
        Kernel::AffineGelu,
        [Buf::Table, Buf::Weights, Buf::Y],
        &[
            bands * f * STEM,
            STEM,
            w.at("stem.scale"),
            w.at("stem.shift"),
        ],
        bands * f * STEM,
    );
    // The blocks, the activations in `cur` as [band][frame][channel].
    let (mut cur, mut other) = (Buf::Y, Buf::X);
    let mut c = STEM;
    for b in 0..BLOCKS {
        let tokens = bands * f;
        // Across the bands of each frame: [frame][band][channel].
        elementwise(
            &mut ops,
            Kernel::Transpose,
            [cur, Buf::Weights, other],
            &[bands, f, c],
            tokens * c,
        );
        attention(
            &mut ops,
            w,
            &format!("{b}.attn_f"),
            other,
            (tokens, bands, c),
        );
        feed_forward(&mut ops, w, &format!("{b}.ff_f"), other, (tokens, c));
        // Across the frames of each band: back to [band][frame][channel].
        elementwise(
            &mut ops,
            Kernel::Transpose,
            [other, Buf::Weights, cur],
            &[f, bands, c],
            tokens * c,
        );
        attention(&mut ops, w, &format!("{b}.attn_t"), cur, (tokens, f, c));
        feed_forward(&mut ops, w, &format!("{b}.ff_t"), cur, (tokens, c));
        // Patches of 2 bands by 3 frames, to twice the channels.
        let out_bands = bands / 2;
        elementwise(
            &mut ops,
            Kernel::Patches,
            [cur, Buf::Weights, Buf::Patches],
            &[f, c, 2, out_bands],
            out_bands * f * 6 * c,
        );
        matmul(
            &mut ops,
            (Buf::Patches, other),
            (out_bands * f, 2 * c, 6 * c),
            (w.at(&format!("{b}.conv.w")), None),
            Tiled::Store,
        );
        let count = out_bands * f * 2 * c;
        elementwise(
            &mut ops,
            Kernel::AffineGelu,
            [Buf::Table, Buf::Weights, other],
            &[
                count,
                2 * c,
                w.at(&format!("{b}.conv.scale")),
                w.at(&format!("{b}.conv.shift")),
            ],
            count,
        );
        std::mem::swap(&mut cur, &mut other);
        bands = out_bands;
        c *= 2;
    }
    // Each frame's channels × bands, channel-major, to the width.
    elementwise(
        &mut ops,
        Kernel::Flatten,
        [cur, Buf::Weights, Buf::Patches],
        &[f, bands, c],
        f * c * bands,
    );
    matmul(
        &mut ops,
        (Buf::Patches, other),
        (f, DIM, c * bands),
        (w.at("project.w"), Some(w.at("project.b"))),
        Tiled::Store,
    );
    for l in 0..LAYERS {
        attention(&mut ops, w, &format!("layer{l}.attn"), other, (f, f, DIM));
        feed_forward(&mut ops, w, &format!("layer{l}.ff"), other, (f, DIM));
    }
    norm(&mut ops, other, Buf::Normed, f, DIM, w.at("norm"));
    matmul(
        &mut ops,
        (Buf::Normed, Buf::Logits),
        (f, 2, DIM),
        (w.at("head.w"), Some(w.at("head.b"))),
        Tiled::Store,
    );
    ops
}

/// The beat network on the GPU.
pub struct GpuNetwork {
    net: KeptNet<Kernel, Buf>,
}

/// The network set up on the best GPU (with its name), its runs paced as
/// `pieces` say.
fn open(pieces: Pieces) -> Result<(Net, String), String> {
    crate::device::open("jodel-gpu network", |device, queue, limits| {
        on(device, queue, limits, pieces)
    })
}

/// The floats of each of the network's buffers, its weights `weights` of
/// them.
fn sizes(weights: usize) -> [(Buf, usize); 12] {
    let f = PIECE_FRAMES;
    let wide = 4 * STEM * BANDS / 4 * f;
    [
        (Buf::Weights, weights),
        (Buf::Table, f * 32),
        (Buf::Spect, f * BANDS),
        (Buf::X, wide / 4),
        (Buf::Y, wide / 4),
        (Buf::Normed, wide / 4),
        (Buf::Qkv, 3 * wide / 4),
        (Buf::Gates, BANDS / 4 * f),
        (Buf::Attended, wide / 4),
        (Buf::Hidden, wide),
        (Buf::Patches, 3 * wide / 4),
        (Buf::Logits, 2 * f),
    ]
}

/// The floats a piece's logits are read back through.
const READ: usize = 2 * PIECE_FRAMES;

/// What the network takes on the GPU, from its shapes: every buffer it
/// keeps while it is set up and the one it reads back through; and its
/// weights once more while they go up. Computed from architecture
/// constants without unpacking [`WEIGHTS`].
fn footprint() -> Option<Footprint> {
    Some(buffers_footprint(
        &sizes(WEIGHT_FLOATS),
        READ,
        WEIGHT_FLOATS as u64 * 4,
    ))
}

impl GpuNetwork {
    /// The network on the best GPU, set up on first use (and again once
    /// its device is lost); `None` without a usable one, or while setting
    /// it up fails (it is tried again a while later).
    pub fn shared() -> Option<&'static GpuNetwork> {
        let net = GpuNetwork::kept_shared();
        net.net.usable().then_some(net)
    }

    /// The shared network as a scheduler keeps it, set up or not.
    pub fn shared_resident() -> Arc<dyn Resident> {
        GpuNetwork::kept_shared().resident()
    }

    /// The network as a scheduler keeps it: its footprint, and its
    /// release.
    pub fn resident(&self) -> Arc<dyn Resident> {
        self.net.resident()
    }

    /// The shared network, set up or not.
    fn kept_shared() -> &'static GpuNetwork {
        static NET: OnceLock<GpuNetwork> = OnceLock::new();
        NET.get_or_init(|| GpuNetwork {
            net: KeptNet::new(Pieces::resting(), footprint, open),
        })
    }

    /// What its GPU work cost so far ([`pace::Tally::since`] an earlier
    /// tally says what was done between), without waiting for its work.
    pub fn tally(&self) -> pace::Tally {
        self.net.tally()
    }

    /// Sets up a network of its own on the best GPU.
    pub fn new() -> Result<GpuNetwork, String> {
        Ok(GpuNetwork {
            net: KeptNet::set_up_now(Pieces::resting(), footprint, open)?,
        })
    }
}

/// Lines for a diagnostic report: whether the network sets up on the GPU
/// (a network of its own, not [`GpuNetwork::shared`]'s), and how long a
/// 30 s piece takes on it.
pub(crate) fn report() -> Vec<String> {
    let started = std::time::Instant::now();
    let network = match std::panic::catch_unwind(GpuNetwork::new) {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => return vec![format!("beat network set up: failed: {e}")],
        Err(_) => return vec!["beat network set up: panicked".into()],
    };
    let mut lines = vec![format!(
        "beat network set up: yes, in {} ms",
        started.elapsed().as_millis()
    )];
    // A 30 s piece of a quiet spectrogram.
    let spect = vec![-5.0f32; PIECE_FRAMES * BANDS];
    let mut times = Vec::new();
    for _ in 0..2 {
        let started = std::time::Instant::now();
        if let Err(e) = network.forward(&spect, PIECE_FRAMES) {
            lines.push(format!("a 30 s piece of the beat network: failed: {e}"));
            return lines;
        }
        times.push(started.elapsed().as_millis());
    }
    lines.push(format!(
        "a 30 s piece of the beat network: {} ms, then {} ms",
        times[0], times[1]
    ));
    lines
}

impl NetRunner for GpuNetwork {
    fn name(&self) -> String {
        self.net.name()
    }

    fn forward(&self, spect: &[f32], frames: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        if frames == 0 || frames > PIECE_FRAMES || spect.len() != frames * BANDS {
            return Err(format!("{frames} frames, {} values", spect.len()));
        }
        self.net.run(|net| net.run(frames, spect))
    }
}

impl GpuNetwork {
    /// The network run for the calling thread's job: each piece under its
    /// cut ([`pace::Cut::current`]) on whatever thread the analysis runs it,
    /// and stopped once the job is ([`NetRunner::stopped`]: the pieces left
    /// run nowhere).
    pub fn for_job(&'static self) -> Arc<dyn NetRunner> {
        let cut = pace::Cut::current();
        Arc::new(ForJob { net: self, cut })
    }
}

/// The network run for a job ([`GpuNetwork::for_job`]).
struct ForJob {
    net: &'static GpuNetwork,
    cut: Option<pace::Cut>,
}

impl NetRunner for ForJob {
    fn name(&self) -> String {
        self.net.name()
    }

    fn forward(&self, spect: &[f32], frames: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let _here = self.cut.as_ref().map(pace::Cut::here);
        self.net.forward(spect, frames)
    }

    fn stopped(&self) -> bool {
        self.cut.as_ref().is_some_and(pace::Cut::refused)
    }
}

/// The network on a device, its runs paced as `pieces` say.
fn on(
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: &wgpu::Limits,
    pieces: Pieces,
) -> Result<Net, String> {
    let mut weights = pack()?;
    let values = weights.take_values();
    let f = PIECE_FRAMES;
    let program = Program::new(
        device,
        queue,
        limits,
        "jodel-gpu network",
        &shared_source(&[include_str!("net.wgsl")]),
    );
    let table = rotary(0..f, engine::HEAD_32, Angles::F32);
    let writes = [(Buf::Weights, &values[..]), (Buf::Table, &table[..])];
    let model = Model::new(program, &sizes(values.len()), &writes, READ, pieces)?;
    Ok(PackedNet { model, weights })
}

impl Net {
    /// One piece through its plan (recorded on first use): the beat and
    /// downbeat logits.
    fn run(&mut self, frames: usize, spect: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let weights = &self.weights;
        let out = self.model.run(
            frames,
            || plan(weights, frames),
            &[Input {
                buf: Buf::Spect,
                at: 0,
                values: spect,
            }],
            |_, _| {},
            Output {
                buf: Buf::Logits,
                first: 0,
                count: 2 * frames,
            },
        )?;
        let downbeat: Vec<f32> = out.chunks(2).map(|o| o[1]).collect();
        let beat = out.chunks(2).map(|o| o[0] + o[1]).collect();
        Ok((beat, downbeat))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Streaming [`WEIGHTS`] directly into `Named` matches the static
    /// [`WEIGHT_FLOATS`] count used by [`footprint`] and resolves every
    /// weight lookup in [`plan`].
    #[test]
    fn weights_pack_directly_and_match_static_footprint() {
        let named = pack().expect("built-in weights pack directly");
        assert_eq!(named.packer.len(), WEIGHT_FLOATS);
        assert_eq!(named.packer.data.len(), WEIGHT_FLOATS);
        let fp = footprint().expect("static footprint");
        assert_eq!(
            fp,
            buffers_footprint(&sizes(named.packer.len()), READ, WEIGHT_FLOATS as u64 * 4)
        );
        let ops = plan(&named, 300);
        assert!(!ops.is_empty());
    }

    /// A network whose device is lost sets up again and gives the same
    /// logits; skipped (with a note) where there is no usable GPU.
    #[test]
    fn a_network_whose_device_is_lost_sets_up_again() {
        let network = match GpuNetwork::new() {
            Ok(network) => network,
            Err(e) => {
                jodel_testkit::needs::no_gpu(e);
                return;
            }
        };
        let spect: Vec<f32> = (0..300 * BANDS)
            .map(|i| -5.0 + (i % 13) as f32 * 0.4)
            .collect();
        let before = network.forward(&spect, 300).unwrap();
        network
            .net
            .run(|net| {
                net.model.program.device.destroy();
                Ok(())
            })
            .unwrap();
        assert_eq!(network.forward(&spect, 300).unwrap(), before);
    }
}
